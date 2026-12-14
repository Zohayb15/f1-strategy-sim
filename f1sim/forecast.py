"""Forecast a race's best tyre strategy from its practice sessions, before the race.

Every other tool fits its tyre model on the race itself: hindsight. Teams pick
a strategy from practice. This module does the same with what was known on
Saturday evening:

1. **Long runs.** In each practice session (FP1-FP3; a sprint weekend has only
   FP1) a run is a driver's stint on one set of dry tyres. Its out-lap and its
   last lap (the in-lap, or the lap the session ended on) are dropped, and so
   are laps with rain falling. A run counts as a long run when at least
   ``LONG_RUN_MIN_LAPS`` of its laps are within ``LONG_RUN_BAND`` of the run's
   median lap, and those are at least ``LONG_RUN_SHARE`` of its laps: that
   keeps race-pace runs and drops qualifying runs (push lap, cool-down lap).

2. **Wear.** Each lap time is corrected for fuel burnt since the start of the
   run, at the race's assumed burn (``tyres.assumed_fuel_per_lap``: about
   0.03 s/kg x 110 kg over the race distance). Fuel loads differ between runs
   and are not published, so each run gets its own level, and a compound's
   wear is the pooled slope of lap time on tyre age inside its runs. Laps
   more than 3.5 robust SDs off that line are dropped once and the slope is
   refitted.

3. **Pace on new tyres.** Each run's level (its pace on new tyres at the start
   of the run, from step 2) = driver + session + compound offset. The session
   term takes up track evolution between sessions; the fuel each team carried
   on each run does not go anywhere, so offsets are rough.

4. **The race.** The practice model goes into the same simulator and optimizer
   as the hindsight tools. What practice cannot give is **borrowed from the
   same circuit's race the year before** (labelled as such): the race
   distance, the pit loss, the start loss, and the longest stint per compound
   (oldest tyre age on a clean lap there, plus one). A circuit with no race
   the year before in OpenF1 (2023 is its first year) is not forecast.

Then the forecast is compared with what happened: the winner's real
strategy, the race-fitted model's wear rates and its best strategy.

Usage:
    from f1sim.forecast import build_forecast
    fc = build_forecast(2024, "Monza")
    fc.result.best.strategy.label()

Command line:
    python -m f1sim.forecast 2024 Monza          # forecast, then what happened
    python -m f1sim.forecast 2024 Monza LEC      # the same, with LEC's long runs
    python -m f1sim.forecast --check 2024        # every race of the year
    python -m f1sim.forecast --check 2024 --temp  # also: wear vs track temperature
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field

from f1sim.data import OpenF1Client, OpenF1Error, Race, _fold, find_race
from f1sim.optimize import Entry, Limits, OptimizeResult, StintCap, at_cap, optimize, \
    short_label, strategy_time
from f1sim.sim import (PitLoss, RaceStart, Simulator, StartLoss, Strategy, _ascii, _who,
                       completed_laps, estimate_pit_loss, estimate_start_loss, find_driver,
                       real_strategy)
from f1sim.tyres import (DRY_COMPOUNDS, MIN_COMPOUND_LAPS, CompoundFit, TyreModel, _invert,
                         _linked, _median, _parse_time, assumed_fuel_per_lap, clean_laps,
                         fit_tyre_model)

LONG_RUN_MIN_LAPS = 5     # laps in a long run, at least (after the filters)
LONG_RUN_BAND = 0.03      # a lap within 3 % of the run's median lap is a race-pace lap
LONG_RUN_SHARE = 0.7      # ... and such laps are at least 70 % of the run's laps
MIN_RUNS = 2              # long runs per compound, at least, to fit it
OUTLIER_MADS = 3.5        # laps further than this many robust SDs off the line are dropped

BORROWED = "borrowed from {}"


# --------------------------------------------------------------------------
# Loading practice
# --------------------------------------------------------------------------

def practice_sessions(race_session: dict, client: OpenF1Client) -> list[dict]:
    """The practice sessions (FP1-FP3) of the race's meeting, in order. One
    download per year (``sessions?year=``), cached."""
    rows = client.get("sessions", year=race_session["year"])
    found = [s for s in rows
             if s.get("meeting_key") == race_session.get("meeting_key")
             and s.get("session_type") == "Practice"
             and str(s.get("session_name") or "").startswith("Practice")
             and not s.get("is_cancelled")]
    return sorted(found, key=lambda s: str(s.get("date_start") or ""))


def load_practice(session: dict, client: OpenF1Client, drivers=()) -> Race:
    """One practice session as a ``Race`` (laps, stints and weather only; 3
    downloads, cached). ``drivers`` (e.g. the race's) gives names."""
    key = session["session_key"]
    return Race(session=session, drivers=list(drivers), session_result=[],
                laps=client.get("laps", session_key=key),
                stints=client.get("stints", session_key=key), pit=[], race_control=[],
                weather=client.get("weather", session_key=key))


def _load_race_session(session: dict, client: OpenF1Client) -> Race:
    from f1sim.weather import _load_session
    return _load_session(session, client)


def previous_race(race_session: dict, client: OpenF1Client) -> dict | None:
    """The same circuit's race the year before (by circuit key), or None."""
    year = race_session.get("year")
    if not isinstance(year, int):
        return None
    rows = client.get("sessions", year=year - 1, session_name="Race")
    found = [s for s in rows if s.get("session_name", "Race") == "Race"
             and not s.get("is_cancelled")
             and s.get("circuit_key") == race_session.get("circuit_key")]
    return found[0] if found else None


# --------------------------------------------------------------------------
# Long runs
# --------------------------------------------------------------------------

@dataclass
class LongRun:
    session: str                     # e.g. "Practice 2"
    driver_number: int
    compound: str
    laps: list[tuple[int, int, float]]   # (lap number, tyre age, lap time) kept
    dropped: int = 0                 # laps of the run outside the band
    track_temp: float | None = None  # mean track temperature over the kept laps

    @property
    def first_lap(self) -> int:
        return self.laps[0][0]


def _track_temps(practice: Race):
    from f1sim.weather import _readings, _track_temp_at
    readings = _readings(practice)
    return lambda t: _track_temp_at(readings, t) if readings and t is not None else None


def long_runs(practice: Race, counts: dict[str, int] | None = None) -> list[LongRun]:
    """Long runs of one practice session (see the module docstring).

    ``counts`` (if given) gets the number of runs looked at and why the
    others were not used."""
    from f1sim.weather import rain_laps
    counts = {} if counts is None else counts

    def count(reason: str) -> None:
        counts[reason] = counts.get(reason, 0) + 1

    rain = rain_laps(practice)
    temp_at = _track_temps(practice)
    name = str(practice.session.get("session_name") or "Practice")
    runs: list[LongRun] = []
    drivers = sorted({lap["driver_number"] for lap in practice.laps
                      if lap.get("driver_number") is not None})
    for d in drivers:
        by_lap: dict[int, dict] = {}
        for lap in practice.laps_for(d):
            n = lap.get("lap_number")
            if n is not None and n not in by_lap:
                by_lap[n] = lap
        last_lap = max(by_lap, default=0)
        stints = sorted((s for s in practice.stints_for(d) if s.get("lap_start") is not None),
                        key=lambda s: s["lap_start"])
        for k, s in enumerate(stints):
            count("runs")
            compound = str(s.get("compound") or "").upper()
            if compound not in DRY_COMPOUNDS:
                count("wet, intermediate or unknown tyre")
                continue
            start = s["lap_start"]
            end = s.get("lap_end")
            if end is None:
                end = stints[k + 1]["lap_start"] - 1 if k + 1 < len(stints) else last_lap
            age0 = s.get("tyre_age_at_start") or 0
            cand = []
            for n in range(start + 1, end):          # no out-lap, no in-lap / last lap
                lap = by_lap.get(n)
                dur = lap.get("lap_duration") if lap else None
                if not dur or dur <= 0 or lap.get("is_pit_out_lap") or (d, n) in rain:
                    continue
                cand.append((n, age0 + n - start, float(dur)))
            if len(cand) < LONG_RUN_MIN_LAPS:
                count("too short")
                continue
            mid = _median([c[2] for c in cand])
            kept = [c for c in cand if abs(c[2] / mid - 1.0) <= LONG_RUN_BAND]
            if len(kept) < LONG_RUN_MIN_LAPS or len(kept) < LONG_RUN_SHARE * len(cand):
                count("not race pace (push and cool-down laps)")
                continue
            temps = [temp_at(_parse_time(by_lap[n].get("date_start"))) for n, _, _ in kept]
            temps = [t for t in temps if t is not None]
            runs.append(LongRun(name, d, compound, kept, len(cand) - len(kept),
                                sum(temps) / len(temps) if temps else None))
            count("long runs")
    return runs


# --------------------------------------------------------------------------
# Fitting the practice model
# --------------------------------------------------------------------------

@dataclass
class WearFit:
    deg: dict[str, float]
    stderr: dict[str, float]
    residuals: dict[int, list[float]]        # run index -> residuals of its kept laps
    rmse: float


def _fuel_corrected(run: LongRun, fuel: float) -> list[tuple[int, float]]:
    """(tyre age, lap time + fuel burnt since the run's first lap x fuel)."""
    n0 = run.first_lap
    return [(age, t + fuel * (n - n0)) for n, age, t in run.laps]


def _fit_wear(runs: list[LongRun], fuel: float) -> WearFit:
    """Pooled within-run slope of lap time on tyre age, per compound. The
    standard error is the larger of the classic one and one clustered by run."""
    deg: dict[str, float] = {}
    stderr: dict[str, float] = {}
    residuals: dict[int, list[float]] = {}
    ssr, n_all = 0.0, 0
    for c in DRY_COMPOUNDS:
        idx = [i for i, r in enumerate(runs) if r.compound == c]
        if not idx:
            continue
        sxx = sxy = 0.0
        centred: dict[int, list[tuple[float, float]]] = {}
        for i in idx:
            pts = _fuel_corrected(runs[i], fuel)
            mx = sum(a for a, _ in pts) / len(pts)
            my = sum(y for _, y in pts) / len(pts)
            centred[i] = [(a - mx, y - my) for a, y in pts]
            sxx += sum(x * x for x, _ in centred[i])
            sxy += sum(x * y for x, y in centred[i])
        if sxx <= 0:
            continue
        b = sxy / sxx
        n = sum(len(v) for v in centred.values())
        sse, scores = 0.0, []
        for i, pts in centred.items():
            res = [y - b * x for x, y in pts]
            residuals[i] = res
            sse += sum(e * e for e in res)
            scores.append(sum(x * e for (x, _), e in zip(pts, res)))
        dof = max(n - len(idx) - 1, 1)
        classic = sse / dof / sxx
        g = len(idx)
        robust = (g / max(g - 1, 1)) * sum(s * s for s in scores) / (sxx * sxx)
        deg[c], stderr[c] = b, math.sqrt(max(classic, robust, 0.0))
        ssr += sse
        n_all += n
    rmse = math.sqrt(ssr / n_all) if n_all else 0.0
    return WearFit(deg, stderr, residuals, rmse)


def _usable_runs(runs: list[LongRun]) -> tuple[list[LongRun], list[str]]:
    """Runs on compounds with at least MIN_RUNS runs and MIN_COMPOUND_LAPS laps."""
    notes = []
    keep = []
    for c in DRY_COMPOUNDS:
        rs = [r for r in runs if r.compound == c]
        laps = sum(len(r.laps) for r in rs)
        if not rs:
            continue
        if len(rs) < MIN_RUNS or laps < MIN_COMPOUND_LAPS:
            notes.append(f"{c}: {len(rs)} long run(s), {laps} laps in practice; not fitted.")
            continue
        keep += rs
    return keep, notes


def _fit_levels(runs: list[LongRun], wear: WearFit, fuel: float, ref_session: str):
    """OLS of each run's level on driver + session + compound offset.
    Returns (params, stderr, rows used)."""
    rows = []
    for r in runs:
        pts = _fuel_corrected(r, fuel)
        level = sum(y - wear.deg[r.compound] * a for a, y in pts) / len(pts)
        rows.append({"driver_number": r.driver_number, "compound": r.compound,
                     "session": r.session, "level": level})
    rows = _linked(rows)
    compounds = [c for c in DRY_COMPOUNDS if any(x["compound"] == c for x in rows)]
    ref = "MEDIUM" if "MEDIUM" in compounds else max(
        compounds, key=lambda c: sum(x["compound"] == c for x in rows))
    sessions = sorted({x["session"] for x in rows} - {ref_session})
    if not any(x["session"] == ref_session for x in rows):
        ref_session = sessions.pop() if sessions else ref_session
    for with_sessions in (True, False):
        names = [("driver", d) for d in sorted({x["driver_number"] for x in rows})]
        names += [("offset", c) for c in compounds if c != ref]
        if with_sessions:
            names += [("session", s) for s in sessions if s != ref_session]
        index = {n: i for i, n in enumerate(names)}
        k = len(names)

        def feats(x):
            f = [index[("driver", x["driver_number"])]]
            if x["compound"] != ref:
                f.append(index[("offset", x["compound"])])
            if with_sessions and x["session"] != ref_session:
                f.append(index[("session", x["session"])])
            return f

        xtx = [[0.0] * k for _ in range(k)]
        xty = [0.0] * k
        for x in rows:
            f = feats(x)
            for i in f:
                xty[i] += x["level"]
                for j in f:
                    xtx[i][j] += 1.0
        try:
            inv = _invert(xtx)
        except ValueError:
            continue
        beta = [sum(inv[i][j] * xty[j] for j in range(k)) for i in range(k)]
        res = [x["level"] - sum(beta[i] for i in feats(x)) for x in rows]
        sigma2 = sum(e * e for e in res) / max(len(rows) - k, 1)
        params = {n: beta[i] for n, i in index.items()}
        stderr = {n: math.sqrt(max(sigma2 * inv[i][i], 0.0)) for n, i in index.items()}
        return params, stderr, rows, ref
    raise ValueError("the compound offsets cannot be separated from driver pace in the "
                     "practice long runs")


def fit_practice_model(practices: list[Race], total_laps: int, race_name: str = "",
                       runs: list[LongRun] | None = None) -> tuple[TyreModel, list[LongRun]]:
    """Fit a ``TyreModel`` from practice long runs (see the module docstring).

    ``total_laps`` is the race distance (it sets the assumed fuel burn per
    lap). ``driver_pace`` holds each driver's practice pace on new reference
    tyres at the start of a run, with whatever fuel the team carried, so it
    is not a race lap time; it adds the same to every strategy. Returns the
    model and the long runs it used. Raises ValueError if fewer than one dry
    compound can be fitted."""
    counts: dict[str, int] = {}
    if runs is None:
        runs = []
        for p in practices:
            runs += long_runs(p, counts)
    fuel = assumed_fuel_per_lap(total_laps)
    runs, warnings = _usable_runs(runs)
    if not runs:
        raise ValueError(f"{race_name}: no practice long runs to fit "
                         f"({', '.join(f'{k} {v}' for k, v in counts.items()) or 'no laps'})")

    # Wear, then drop outlier laps once and refit.
    wear = _fit_wear(runs, fuel)
    allres = [e for res in wear.residuals.values() for e in res]
    outliers = 0
    if allres:
        med = _median(allres)
        limit = OUTLIER_MADS * 1.4826 * _median([abs(e - med) for e in allres])
        trimmed = []
        for i, r in enumerate(runs):
            res = wear.residuals.get(i)
            if res is None:
                continue
            laps = [lap for lap, e in zip(r.laps, res) if abs(e - med) <= limit or limit == 0]
            outliers += len(r.laps) - len(laps)
            if len(laps) >= LONG_RUN_MIN_LAPS:
                trimmed.append(LongRun(r.session, r.driver_number, r.compound, laps,
                                       r.dropped + len(r.laps) - len(laps), r.track_temp))
        runs, more = _usable_runs(trimmed)
        warnings += [w for w in more if w not in warnings]
        if not runs:
            raise ValueError(f"{race_name}: no practice long runs left after the outlier "
                             "filter")
        wear = _fit_wear(runs, fuel)

    ref_session = max(r.session for r in runs)          # the last session run
    params, stderr, used, ref = _fit_levels(runs, wear, fuel, ref_session)
    fitted = sorted({x["compound"] for x in used}, key=DRY_COMPOUNDS.index)
    dropped = sorted({r.compound for r in runs} - set(fitted), key=DRY_COMPOUNDS.index)
    for c in dropped:
        warnings.append(f"{c}: run only by drivers with no long run on another compound, so "
                        "its pace cannot be told apart from theirs; not fitted.")
    runs = [r for r in runs if r.compound in fitted]
    compounds = {}
    for c in fitted:
        rs = [r for r in runs if r.compound == c]
        compounds[c] = CompoundFit(
            compound=c, offset=params.get(("offset", c), 0.0),
            offset_stderr=stderr.get(("offset", c), 0.0),
            deg_per_lap=wear.deg[c], deg_stderr=wear.stderr[c],
            laps_used=sum(len(r.laps) for r in rs), stints_used=len(rs),
            curve_note="practice: straight line")
        if wear.deg[c] < 0:
            warnings.append(f"{c} wear from practice is negative ({wear.deg[c]:+.3f} s/lap): "
                            "track evolution or tyre management hides it.")
    pace = {k[1]: v for k, v in params.items() if k[0] == "driver"}
    laps_used = sum(len(r.laps) for r in runs)
    warnings.append(f"Fuel: ASSUMED {fuel:.3f} s/lap burnt (0.03 s/kg x 110 kg / {total_laps} "
                    "laps); practice fuel loads are not published.")
    model = TyreModel(
        race_name=f"{race_name} practice".strip(), total_laps=total_laps, reference=ref,
        compounds=compounds, driver_pace=pace, fuel_per_lap=fuel, fuel_source="assumed",
        fuel_fitted=None, fuel_fitted_stderr=None, rmse=wear.rmse, r_squared=0.0,
        r_squared_within=0.0, laps_used=laps_used,
        laps_total=sum(len(p.laps) for p in practices),
        excluded={k: v for k, v in counts.items() if k not in ("runs", "long runs")}
        | ({"outlier laps": outliers} if outliers else {}),
        warnings=warnings)
    return model, runs


# --------------------------------------------------------------------------
# The forecast
# --------------------------------------------------------------------------

@dataclass
class Borrowed:
    """What practice cannot give, from the same circuit's race the year before."""

    race_name: str
    laps: int
    pit_loss: PitLoss
    start_loss: StartLoss
    oldest_age: dict[str, int]          # compound -> oldest clean-lap tyre age there
    model: TyreModel | None = None      # last year's race-fitted model (a baseline)
    race: Race | None = None


def borrow(prev: Race) -> Borrowed:
    """Race distance, pit and start loss and tyre ages from last year's race.
    Raises ValueError if they cannot be measured."""
    model = fit_tyre_model(prev)
    oldest: dict[str, int] = {}
    for row in clean_laps(prev)[0]:
        oldest[row["compound"]] = max(oldest.get(row["compound"], -1), row["tyre_age"])
    return Borrowed(prev.name, prev.total_laps or model.total_laps,
                    estimate_pit_loss(prev, model), estimate_start_loss(prev, model),
                    oldest, model, prev)


def borrowed_caps(model: TyreModel, borrowed: Borrowed, runs: list[LongRun],
                  limits: Limits = Limits()) -> tuple[dict[str, StintCap], list[str]]:
    """Longest stint per compound: last year's oldest clean-lap age + 1 (+
    stretch); a compound with no clean lap last year falls back to its oldest
    age in the practice long runs + 1."""
    caps, notes = {}, []
    for c in model.compounds:
        if c in borrowed.oldest_age:
            age = borrowed.oldest_age[c]
            caps[c] = StintCap(c, age + 1 + limits.stretch, age, (borrowed.race_name,))
        else:
            age = max((a for r in runs if r.compound == c for _, a, _ in r.laps), default=0)
            caps[c] = StintCap(c, age + 1 + limits.stretch, age, ("practice",))
            notes.append(f"{c} had no clean lap in {borrowed.race_name}; its longest stint "
                         f"comes from practice ({age + 1} laps).")
    return caps, notes


def pre_race(session: dict, drivers=()) -> Race:
    """The race as known before it starts: the session and the entry list,
    no laps, results or race control."""
    return Race(session=session, drivers=list(drivers), session_result=[], laps=[], stints=[],
                pit=[], race_control=[], weather=[])


@dataclass
class Forecast:
    race_name: str
    sessions: list[str]
    sprint_weekend: bool
    model: TyreModel
    runs: list[LongRun]
    borrowed: Borrowed
    caps: dict[str, StintCap]
    result: OptimizeResult
    driver_number: int            # whose pace the totals use (ranking is the same for all)
    notes: list[str] = field(default_factory=list)
    filled: list[str] = field(default_factory=list)   # compounds borrowed from last year

    @property
    def best(self) -> Entry | None:
        return self.result.best


def fill_from_last_year(model: TyreModel, borrowed: Borrowed) -> list[str]:
    """Give ``model`` (in place) each dry compound it lacks but last year's
    race fitted: last year's wear, and last year's new-tyre pace relative to
    the practice reference compound. Returns the compounds filled."""
    prev = borrowed.model
    if prev is None or model.reference not in prev.compounds:
        return []
    filled = []
    base = prev.compounds[model.reference].offset
    for c in DRY_COMPOUNDS:
        if c in model.compounds or c not in prev.compounds:
            continue
        f = prev.compounds[c]
        model.compounds[c] = CompoundFit(
            compound=c, offset=f.offset - base,
            offset_stderr=math.hypot(f.offset_stderr,
                                     prev.compounds[model.reference].offset_stderr),
            deg_per_lap=f.deg_per_lap, deg_stderr=f.deg_stderr, laps_used=0, stints_used=0,
            curve_note=BORROWED.format(borrowed.race_name))
        filled.append(c)
    model.compounds = {c: model.compounds[c] for c in DRY_COMPOUNDS if c in model.compounds}
    return filled


def forecast_from(race_session: dict, practices: list[Race], borrowed: Borrowed,
                  drivers=(), driver: int | None = None, limits: Limits = Limits(),
                  laps: int | None = None, fill: bool = True,
                  wear_scale: float | None = None) -> Forecast:
    """Forecast from practice sessions already loaded and what was borrowed.

    ``laps``: the race distance (published before the race); default last
    year's. ``fill``: give a compound with no practice long run last year's
    race-fitted numbers (``fill_from_last_year``); False = practice only.
    ``wear_scale``: multiply the practice wear rates by this (the check's
    calibration from earlier races); None = as measured.
    Raises ValueError when there is nothing to forecast with."""
    name = f"{race_session.get('location', '?')} {race_session.get('year', '')}".strip()
    notes: list[str] = []
    if not laps:
        laps = borrowed.laps
        notes.append(f"Race distance {laps} laps, borrowed from {borrowed.race_name}.")
    model, runs = fit_practice_model(practices, laps, name)
    if wear_scale is not None:
        for f in model.compounds.values():
            f.deg_per_lap *= wear_scale
            f.deg_stderr *= abs(wear_scale)
        notes.append(f"Practice wear rates scaled by {wear_scale:.2f} (race / practice wear "
                     "over earlier races).")
    filled = fill_from_last_year(model, borrowed) if fill else []
    for c in filled:
        f = model.compounds[c]
        notes.append(f"{c} had no practice long run fitted; its pace ({f.offset:+.2f} s vs "
                     f"{model.reference}) and wear ({f.deg_per_lap:+.3f} s/lap) are borrowed "
                     f"from {borrowed.race_name}.")
    if len(model.compounds) < 2:
        raise ValueError(f"{name}: practice long runs fit only "
                         f"{', '.join(model.compounds) or 'no compound'}; a dry race needs two")
    caps, more = borrowed_caps(model, borrowed, runs, limits)
    notes += more
    sim = Simulator(pre_race(race_session, drivers), model, borrowed.pit_loss,
                    borrowed.start_loss, start=RaceStart())
    if driver is None or driver not in model.driver_pace:
        if driver is not None:
            notes.append(f"{driver} has no practice long run; the ranking is the same for "
                         "every driver, so another car's pace is used.")
        runs_by = {}
        for r in runs:
            runs_by[r.driver_number] = runs_by.get(r.driver_number, 0) + len(r.laps)
        driver = max(sorted(model.driver_pace), key=lambda d: runs_by.get(d, 0))
    result = optimize(sim, driver, limits, laps=laps, caps=caps)
    sessions = [str(p.session.get("session_name")) for p in practices]
    sprint = len(practices) == 1
    if sprint:
        notes.append("Sprint weekend: one 60-minute practice session, so few long runs. The "
                     "sprint itself is not used.")
    return Forecast(name, sessions, sprint, model, runs, borrowed, caps, result, driver, notes,
                    filled)


def build_forecast(year: int, place: str, client: OpenF1Client | None = None,
                   driver: str | None = None, limits: Limits = Limits()):
    """Load practice and last year's race, and forecast. Returns (forecast,
    the race as run, for the comparison; driver number or None)."""
    client = client or OpenF1Client()
    session = find_race(year, place, client)
    race = _load_race_session(session, client)
    d = find_driver(race, driver) if driver else None
    prev_session = previous_race(session, client)
    if prev_session is None:
        raise ValueError(f"{race.name}: no race at this circuit in {year - 1} in OpenF1, so "
                         "there is no pit loss or race distance to borrow")
    borrowed = borrow(_load_race_session(prev_session, client))
    practices = [load_practice(s, client, race.drivers)
                 for s in practice_sessions(session, client)]
    if not practices:
        raise ValueError(f"{race.name}: no practice sessions in OpenF1")
    fc = forecast_from(session, practices, borrowed, race.drivers, d, limits,
                       laps=race.total_laps or None)
    return fc, race, d


# --------------------------------------------------------------------------
# Against what happened
# --------------------------------------------------------------------------

@dataclass
class Outcome:
    """The forecast against the race as run (hindsight, never used above)."""

    winner: int | None
    winner_strategy: Strategy | None
    podium: list[tuple[int, Strategy]]
    wet: bool
    race_model: TyreModel | None
    race_error: str | None
    hindsight: Entry | None          # race-fitted optimizer's best, for the winner's laps
    regret: float | None             # forecast best in the race-fitted model, minus that best
    deg: list[tuple[str, float, float, float | None]]   # (compound, practice, race, last year)
    offsets: list[tuple[str, float, float]]             # (compound, practice, race) vs MEDIUM
    last_year: Entry | None          # last year's race-fitted model, run like the forecast
    last_year_winner: Strategy | None
    laps_differ: bool = False
    sim: Simulator | None = field(default=None, repr=False)   # the race-fitted simulator
    hindsight_laps: int = 0

    def regret_of(self, entry: Entry | None) -> float | None:
        """``entry``'s strategy costed in the race-fitted model (for the
        winner), minus that model's best; None if it cannot be costed."""
        if entry is None or self.sim is None or self.hindsight is None or self.wet:
            return None
        s = entry.strategy
        model = self.sim.model
        laps = self.hindsight_laps
        if any(c not in model.compounds for c in s.compounds):
            return None
        try:
            return strategy_time(self.sim, self.winner, s, laps) - self.hindsight.total_time
        except ValueError:
            return None

    def stops_match(self, entry: Entry | Strategy | None) -> bool | None:
        if entry is None or self.winner_strategy is None or self.wet:
            return None
        s = entry.strategy if isinstance(entry, Entry) else entry
        return len(s.pit_laps) == len(self.winner_strategy.pit_laps)

    def order_match(self, entry: Entry | Strategy | None) -> bool | None:
        if entry is None or self.winner_strategy is None or self.wet:
            return None
        s = entry.strategy if isinstance(entry, Entry) else entry
        return tuple(s.compounds) == tuple(self.winner_strategy.compounds)

    def podium_match(self, entry: Entry | Strategy | None) -> bool | None:
        if entry is None or not self.podium or self.wet:
            return None
        s = entry.strategy if isinstance(entry, Entry) else entry
        return any(tuple(s.compounds) == tuple(p.compounds) for _, p in self.podium)


def _strategy_of(race: Race, d: int) -> Strategy | None:
    try:
        return real_strategy(race, d)
    except ValueError:
        return None


def compare_with_race(fc: Forecast, race: Race) -> Outcome:
    order = sorted((r for r in race.session_result if r.get("position")),
                   key=lambda r: r["position"])
    podium = []
    for r in order[:3]:
        s = _strategy_of(race, r["driver_number"])
        if s is not None:
            podium.append((r["driver_number"], s))
    winner = order[0]["driver_number"] if order else None
    win_s = _strategy_of(race, winner) if winner is not None else None
    wet = any(c not in DRY_COMPOUNDS for _, s in podium for c in s.compounds)

    race_model = hindsight = race_sim = None
    regret = None
    race_error = None
    hindsight_laps = 0
    try:
        race_model = fit_tyre_model(race)
    except ValueError as error:
        race_error = str(error)
    if race_model is not None and winner is not None and winner in race_model.driver_pace:
        try:
            sim = Simulator(race, race_model)
            res = optimize(sim, winner, Limits())
            hindsight, race_sim, hindsight_laps = res.best, sim, res.laps
            best = fc.best
            if best is not None and hindsight is not None and \
                    all(c in race_model.compounds for c in best.strategy.compounds) and \
                    res.laps == fc.result.laps:
                regret = strategy_time(sim, winner, best.strategy, res.laps) - hindsight.total_time
        except ValueError as error:
            race_error = str(error)

    deg, offsets = [], []
    prev = fc.borrowed.model
    if race_model is not None:
        for c, f in fc.model.compounds.items():
            if c in race_model.compounds and c not in fc.filled:
                last = prev.compounds[c].deg_per_lap if prev and c in prev.compounds else None
                deg.append((c, f.deg_per_lap, race_model.compounds[c].deg_per_lap, last))
        if race_model.reference == fc.model.reference == "MEDIUM":
            for c in fc.model.compounds:
                if c != "MEDIUM" and c in race_model.compounds and c not in fc.filled:
                    offsets.append((c, fc.model.compounds[c].offset,
                                    race_model.compounds[c].offset))

    last_entry = None
    if prev is not None and len(prev.compounds) >= 2 and prev.driver_pace:
        try:
            caps = {c: StintCap(c, fc.borrowed.oldest_age.get(c, 0) + 1,
                                fc.borrowed.oldest_age.get(c))
                    for c in prev.compounds if c in fc.borrowed.oldest_age}
            sim = Simulator(pre_race(race.session), prev, fc.borrowed.pit_loss,
                            fc.borrowed.start_loss, start=RaceStart())
            last_entry = optimize(sim, sorted(prev.driver_pace)[0], Limits(),
                                  laps=fc.result.laps, caps=caps).best
        except ValueError:
            last_entry = None
    last_winner = None
    prev_race = fc.borrowed.race
    if prev_race is not None:
        prev_order = sorted((r for r in prev_race.session_result if r.get("position")),
                            key=lambda r: r["position"])
        if prev_order:
            last_winner = _strategy_of(prev_race, prev_order[0]["driver_number"])
    return Outcome(winner, win_s, podium, wet, race_model, race_error, hindsight, regret, deg,
                   offsets, last_entry, last_winner,
                   laps_differ=bool(race.total_laps) and race.total_laps != fc.result.laps,
                   sim=race_sim, hindsight_laps=hindsight_laps)


# --------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------

def _fp(session_name: str) -> str:
    """'Practice 2' -> 'FP2'."""
    return "FP" + session_name[-1] if session_name[-1:].isdigit() else session_name


def _yes(v: bool | None) -> str:
    return "-" if v is None else ("yes" if v else "no")


def format_forecast(fc: Forecast, race: Race | None = None, outcome: Outcome | None = None,
                    driver: int | None = None, top: int = 8) -> str:
    m, b = fc.model, fc.borrowed
    sessions = ", ".join(_fp(x) for x in fc.sessions)
    lines = [f"Forecast: {fc.race_name}, from practice ({sessions}) and the race here the "
             "year before"]
    by_c: dict[str, list[LongRun]] = {}
    for r in fc.runs:
        by_c.setdefault(r.compound, []).append(r)
    lines.append(f"Long runs: {len(fc.runs)} runs, {m.laps_used} laps, "
                 f"{len({r.driver_number for r in fc.runs})} drivers")
    lines.append(f"Practice tyre model (reference {m.reference}; fuel assumed "
                 f"{m.fuel_per_lap:.3f} s/lap):")
    for c, f in m.compounds.items():
        where = (f"BORROWED from {b.race_name}" if c in fc.filled
                 else f"{f.stints_used} runs, {f.laps_used} laps")
        lines.append(f"  {c:<6} new-tyre pace {f.offset:+.2f} +- {f.offset_stderr:.2f} s, "
                     f"wear {f.deg_per_lap:+.3f} +- {f.deg_stderr:.3f} s/lap ({where})")
    lines.append(f"Borrowed from {b.race_name} (the race here the year before): "
                 f"pit loss {b.pit_loss.total:.1f} s ({b.pit_loss.stops_used} "
                 f"stops); start loss {b.start_loss.seconds:.1f} s; longest stint "
                 + ", ".join(f"{c} {cap.laps}" for c, cap in fc.caps.items()) + " laps.")
    if driver is not None:
        mine = [r for r in fc.runs if r.driver_number == driver]
        who = _who(race, driver) if race else f"#{driver}"
        if mine:
            lines.append(f"{who}'s long runs: " + "; ".join(
                f"{_fp(r.session)} {r.compound} {len(r.laps)} laps" for r in mine))
        else:
            lines.append(f"{who}: no practice long run.")
    res = fc.result
    best = res.best
    lines += ["", f"Forecast best strategies over {res.laps} laps (pace adds the same to every "
              "strategy, so this is every driver's ranking):"]
    if best is None:
        lines.append("  none inside the limits")
    else:
        for fam in res.best_by_family[:top]:
            e = fam.best
            lines.append(f"  {short_label(e.strategy):<16} {e.stops} stop"
                         f"{'s' if e.stops > 1 else ' '}  +{e.total_time - best.total_time:5.1f} s")
        capped = at_cap(best, res)
        if capped:
            lines.append("  the best runs to the longest stint: "
                         + ", ".join(f"{c} {n} laps" for c, n in capped))
    for note in fc.notes + m.warnings:
        lines.append(f"Note: {_ascii(note)}")

    if outcome is not None and race is not None:
        o = outcome
        lines += ["", "What happened (hindsight; none of it was used above):"]
        if o.winner_strategy is not None:
            lines.append(f"  Winner {_who(race, o.winner)}: {short_label(o.winner_strategy)} "
                         f"({len(o.winner_strategy.pit_laps)} stop(s))")
        for d, s in o.podium[1:]:
            lines.append(f"  P{[x for x, _ in o.podium].index(d) + 1} {_who(race, d)}: "
                         f"{short_label(s)}")
        if driver is not None and driver not in (d for d, _ in o.podium):
            s = _strategy_of(race, driver)
            if s is not None:
                lines.append(f"  {_who(race, driver)}: {short_label(s)}")
        if o.wet:
            lines.append("  Wet race: the dry forecast is not compared.")
        else:
            lines.append(f"  Forecast best vs winner: same stops {_yes(o.stops_match(best))}, "
                         f"same compounds in order {_yes(o.order_match(best))}, "
                         f"a podium car's compounds {_yes(o.podium_match(best))}")
        if o.hindsight is not None:
            lines.append(f"  Race-fitted (hindsight) optimizer's best: "
                         f"{short_label(o.hindsight.strategy)}")
        if o.regret is not None:
            lines.append(f"  The forecast's best costs {o.regret:+.1f} s against it, in the "
                         "race-fitted model")
        if o.deg:
            lines.append("  Wear, s/lap: " + "; ".join(
                f"{c} practice {p:+.3f}, race {r:+.3f}"
                + (f", last year {ly:+.3f}" if ly is not None else "")
                for c, p, r, ly in o.deg))
        if o.offsets:
            lines.append("  New-tyre pace vs MEDIUM, s: " + "; ".join(
                f"{c} practice {p:+.2f}, race {r:+.2f}" for c, p, r in o.offsets))
        if o.race_error:
            lines.append(f"  Race model: {_ascii(o.race_error)}")
        if o.laps_differ:
            lines.append(f"  The race ran {race.total_laps} laps, not the {res.laps} forecast.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Across races
# --------------------------------------------------------------------------

@dataclass
class CheckRow:
    race_name: str
    sprint: bool
    forecast: Forecast
    outcome: Outcome
    practice_only: Entry | None = None    # best with no compound filled from last year
    practice_only_error: str | None = None
    wear_scale: float | None = None       # race / practice wear over earlier races
    calibrated: Entry | None = None       # best with practice wear x wear_scale


def check_year(year: int, client: OpenF1Client | None = None, progress=None,
               places: list[str] | None = None) -> tuple[list[CheckRow], list[str]]:
    """Forecast every race of ``year`` from its practice and compare. Returns
    (rows, notes on races left out)."""
    client = client or OpenF1Client()
    sessions = client.get("sessions", year=year, session_name="Race")
    sessions = sorted((s for s in sessions if s.get("session_name", "Race") == "Race"
                       and not s.get("is_cancelled")),
                      key=lambda s: str(s.get("date_start") or ""))
    if places:
        wanted = [_fold(p) for p in places]
        sessions = [s for s in sessions if any(w in _fold(str(s.get("location", "")))
                                               for w in wanted)]
    rows, notes = [], []
    earlier: list[tuple[float, float]] = []      # (practice, race) wear of races run so far
    for s in sessions:
        name = f"{s.get('location', '?')} {year}"
        if progress:
            progress(name)
        try:
            prev_s = previous_race(s, client)
            if prev_s is None:
                notes.append(f"{name}: no race here in {year - 1} to borrow pit loss from.")
                continue
            race = _load_race_session(s, client)
            borrowed = borrow(_load_race_session(prev_s, client))
            practices = [load_practice(p, client, race.drivers)
                         for p in practice_sessions(s, client)]
            if not practices:
                notes.append(f"{name}: no practice sessions.")
                continue
            fc = forecast_from(s, practices, borrowed, race.drivers, laps=race.total_laps or None)
            if fc.best is None:
                notes.append(f"{name}: no strategy inside the limits.")
                continue
            row = CheckRow(name, fc.sprint_weekend, fc, compare_with_race(fc, race))
            row.practice_only = fc.best
            if fc.filled:
                try:
                    row.practice_only = forecast_from(s, practices, borrowed, race.drivers,
                                                      laps=race.total_laps or None,
                                                      fill=False).best
                except ValueError as error:
                    row.practice_only, row.practice_only_error = None, str(error)
            row.wear_scale = wear_scale(earlier)
            if row.wear_scale is not None:
                try:
                    row.calibrated = forecast_from(s, practices, borrowed, race.drivers,
                                                   laps=race.total_laps or None,
                                                   wear_scale=row.wear_scale).best
                except ValueError:
                    row.calibrated = None
            earlier += [(p, q) for _, p, q, _ in row.outcome.deg]
            rows.append(row)
        except (ValueError, OpenF1Error) as error:
            notes.append(f"{name}: {_ascii(str(error))}")
    return rows, notes


MIN_SCALE_PAIRS = 5   # compound-races needed before the calibration is used


def wear_scale(pairs: list[tuple[float, float]]) -> float | None:
    """Least squares k in race wear = k x practice wear (no intercept), over
    (practice, race) pairs from races already run; None with fewer than
    MIN_SCALE_PAIRS pairs or no positive answer."""
    if len(pairs) < MIN_SCALE_PAIRS:
        return None
    spp = sum(p * p for p, _ in pairs)
    if spp <= 0:
        return None
    k = sum(p * q for p, q in pairs) / spp
    return k if k > 0 else None


def _corr(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sxx * syy)


def summarize(rows: list[CheckRow]) -> dict:
    """The numbers the check reports (also used by the tests)."""
    dry = [r for r in rows if not r.outcome.wet and r.outcome.winner_strategy is not None]

    def rate(fn) -> tuple[int, int]:
        vals = [fn(r) for r in dry]
        vals = [v for v in vals if v is not None]
        return sum(vals), len(vals)

    out = {"races": len(rows), "dry": len(dry),
           "practice_only_failed": sum(1 for r in dry if r.practice_only is None),
           "filled": sum(1 for r in rows if r.forecast.filled),
           "sprint": sum(1 for r in rows if r.sprint)}
    for key, pick in (("forecast", lambda r: r.forecast.best),
                      ("practice_only", lambda r: r.practice_only),
                      ("calibrated", lambda r: r.calibrated),
                      ("hindsight", lambda r: r.outcome.hindsight),
                      ("last_year_model", lambda r: r.outcome.last_year),
                      ("last_year_winner", lambda r: r.outcome.last_year_winner)):
        out[key] = {"stops": rate(lambda r: r.outcome.stops_match(pick(r))),
                    "order": rate(lambda r: r.outcome.order_match(pick(r))),
                    "podium": rate(lambda r: r.outcome.podium_match(pick(r)))}
    regrets = [r.outcome.regret for r in dry if r.outcome.regret is not None]
    out["regret"] = (_median(regrets), len(regrets)) if regrets else (None, 0)
    # Regret of each strategy source, on the races where all of them can be costed.
    sources = {"forecast": lambda r: r.forecast.best, "calibrated": lambda r: r.calibrated,
               "last_year_model": lambda r: r.outcome.last_year,
               "last_year_winner": lambda r: (Entry(r.outcome.last_year_winner, 0.0)
                                              if r.outcome.last_year_winner else None)}
    costed = []
    for r in dry:
        vals = {k: r.outcome.regret_of(f(r)) for k, f in sources.items()}
        if all(v is not None for v in vals.values()):
            costed.append(vals)
    out["regret_common"] = {k: _median([v[k] for v in costed]) if costed else None
                            for k in sources}
    out["regret_common_n"] = len(costed)
    cal = [(p * r.wear_scale, q) for r in rows if r.wear_scale is not None
           for _, p, q, _ in r.outcome.deg]
    raw = [(p, q) for r in rows if r.wear_scale is not None for _, p, q, _ in r.outcome.deg]
    out["calibrated_pairs"] = len(cal)
    if cal:
        out["deg_mae_raw_cal_races"] = sum(abs(p - q) for p, q in raw) / len(raw)
        out["deg_mae_calibrated"] = sum(abs(p - q) for p, q in cal) / len(cal)
    scales = [r.wear_scale for r in rows if r.wear_scale is not None]
    out["scales"] = (min(scales), max(scales), scales[-1]) if scales else None
    pairs = [(p, q, ly) for r in rows for _, p, q, ly in r.outcome.deg]
    out["deg_pairs"] = len(pairs)
    if pairs:
        out["deg_mae"] = sum(abs(p - q) for p, q, _ in pairs) / len(pairs)
        out["deg_bias"] = sum(p - q for p, q, _ in pairs) / len(pairs)
        out["deg_corr"] = _corr([p for p, _, _ in pairs], [q for _, q, _ in pairs])
        out["deg_mean_race"] = sum(abs(q) for _, q, _ in pairs) / len(pairs)
        both = [(p, q, ly) for p, q, ly in pairs if ly is not None]
        out["deg_both"] = len(both)
        if both:
            out["deg_mae_both"] = sum(abs(p - q) for p, q, _ in both) / len(both)
            out["deg_mae_last_year"] = sum(abs(ly - q) for _, q, ly in both) / len(both)
            out["deg_corr_both"] = _corr([p for p, _, _ in both], [q for _, q, _ in both])
            out["deg_corr_last_year"] = _corr([ly for _, _, ly in both],
                                              [q for _, q, _ in both])
    offs = [(p, q) for r in rows for _, p, q in r.outcome.offsets]
    out["offset_pairs"] = len(offs)
    if offs:
        out["offset_mae"] = sum(abs(p - q) for p, q in offs) / len(offs)
        out["offset_corr"] = _corr([p for p, _ in offs], [q for _, q in offs])
    return out


def _wet_short(label: str) -> str:
    return label.replace("INTERMEDIATE", "I").replace("WET", "W")


def _frac(pair: tuple[int, int]) -> str:
    return f"{pair[0]}/{pair[1]}"


def _f(v, spec=".3f") -> str:
    return "-" if v is None else format(v, spec)


def format_check(rows: list[CheckRow], notes: list[str], year: int,
                 requests: int | None = None) -> str:
    lines = [f"Forecast from practice, every {year} race: the forecast's best strategy and "
             "wear against the race"]
    lines.append(f"{'Race':<24} {'FP':>2}  {'Forecast':<16} {'Filled':<6} {'Winner':<16} "
                 f"{'Hindsight':<16} {'Stops':>5} {'Order':>5} {'Regret s':>8}")
    for r in rows:
        o = r.outcome
        win = _wet_short(short_label(o.winner_strategy)) if o.winner_strategy else "?"
        hind = short_label(o.hindsight.strategy) if o.hindsight else "-"
        lines.append(f"{_ascii(r.race_name):<24} {len(r.forecast.sessions):>2}  "
                     f"{short_label(r.forecast.best.strategy):<16} "
                     f"{''.join(c[0] for c in r.forecast.filled) or '-':<6} {win:<16} {hind:<16} "
                     f"{'wet' if o.wet else _yes(o.stops_match(r.forecast.best)):>5} "
                     f"{'' if o.wet else _yes(o.order_match(r.forecast.best)):>5} "
                     f"{'' if o.wet else _f(o.regret, '+.1f'):>8}")
    lines.append("S, M, H, I, W = soft, medium, hard, intermediate, wet, with each stop's "
                 "in-lap between. Filled: compounds taken from last year's race. Regret: the "
                 "forecast's best in the race-fitted model minus that model's best (- = it "
                 "cannot be costed there).")
    s = summarize(rows)
    lines += ["", f"{s['races']} races forecast ({s['sprint']} sprint weekends with one "
              f"practice); {s['dry']} dry (a podium car on wet tyres makes a race wet; it is "
              f"left out of the matches). In {s['filled']} races a compound had no practice long "
              "run and was filled from last year's race (fill-ins); without them practice "
              f"alone cannot forecast {s['practice_only_failed']} of the dry races (one "
              "compound)."]
    lines.append("Matches with the winner's real strategy (same stop count / same compounds "
                 "in order / compounds of any podium car):")
    for key, label in (("forecast", "Forecast (practice + fill-ins)"),
                       ("practice_only", "Practice only, no fill-ins"),
                       ("calibrated", "Forecast, wear calibrated"),
                       ("hindsight", "Hindsight: race-fitted optimizer"),
                       ("last_year_model", "Last year's race-fitted model"),
                       ("last_year_winner", "Last year's winner's strategy")):
        x = s[key]
        lines.append(f"  {label:<34} stops {_frac(x['stops']):>5}  order "
                     f"{_frac(x['order']):>5}  podium {_frac(x['podium']):>5}")
    med, n = s["regret"]
    if n:
        lines.append(f"Regret: the forecast's best, costed in the race-fitted model, is "
                     f"{med:.1f} s slower than that model's best (median of {n} races).")
    rc = s["regret_common"]
    if s["regret_common_n"]:
        lines.append(f"  On the {s['regret_common_n']} races where every source can be costed "
                     f"(median s): forecast {rc['forecast']:.1f}, calibrated "
                     f"{rc['calibrated']:.1f}, last year's model {rc['last_year_model']:.1f}, "
                     f"last year's winner's strategy {rc['last_year_winner']:.1f}.")
    if s["scales"]:
        lo, hi, last = s["scales"]
        lines.append(f"Calibration: practice wear x k, k = race / practice wear by least "
                     f"squares over the races already run (from the race with "
                     f"{MIN_SCALE_PAIRS} compound pairs before it); k ran {lo:.2f} to {hi:.2f}, "
                     f"{last:.2f} at the end. Wear error on those races: "
                     f"{s['deg_mae_raw_cal_races']:.3f} s/lap raw, "
                     f"{s['deg_mae_calibrated']:.3f} calibrated ({s['calibrated_pairs']} pairs).")
    if s["deg_pairs"]:
        lines.append(f"Wear, practice vs race-fitted, {s['deg_pairs']} compound-races: mean "
                     f"absolute difference {s['deg_mae']:.3f} s/lap (race wear averages "
                     f"{s['deg_mean_race']:.3f}); practice minus race {s['deg_bias']:+.3f}; "
                     f"correlation {_f(s['deg_corr'], '.2f')}.")
        if s.get("deg_both"):
            lines.append(f"  Where last year's race fitted the same compound name "
                         f"({s['deg_both']}): practice {s['deg_mae_both']:.3f} s/lap off "
                         f"(correlation {_f(s['deg_corr_both'], '.2f')}), last year's race "
                         f"{s['deg_mae_last_year']:.3f} (correlation "
                         f"{_f(s['deg_corr_last_year'], '.2f')}).")
    if s["offset_pairs"]:
        lines.append(f"New-tyre pace vs MEDIUM, {s['offset_pairs']} compound-races: mean "
                     f"absolute difference {s['offset_mae']:.2f} s; correlation "
                     f"{_f(s.get('offset_corr'), '.2f')}.")
    if notes:
        lines.append("Left out:")
        lines += [f"  {_ascii(n)}" for n in notes]
    if requests is not None:
        lines.append(f"{requests} downloads this run (the rest came from the cache).")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Optional: wear against track temperature inside a weekend
# --------------------------------------------------------------------------

def temperature_study(rows: list[CheckRow], fuel_laps: int | None = None) -> dict:
    """Does a hotter practice session wear tyres faster? Within each weekend
    and compound, each long run's slope is compared with its mean track
    temperature: pooled slope of (run wear - weekend-compound mean wear) on
    (run temp - its mean), weighted by each run's age spread. Report only.

    Returns the pooled answer in s/lap per 10 C, its standard error, the
    number of runs and groups, and the spread of temperatures used."""
    xs, ys, ws, groups = [], [], [], 0
    spreads = []
    for row in rows:
        fuel = row.forecast.model.fuel_per_lap
        by: dict[str, list[tuple[float, float, float]]] = {}
        for r in row.forecast.runs:
            if r.track_temp is None:
                continue
            pts = _fuel_corrected(r, fuel)
            mx = sum(a for a, _ in pts) / len(pts)
            sxx = sum((a - mx) ** 2 for a, _ in pts)
            if sxx <= 0:
                continue
            my = sum(y for _, y in pts) / len(pts)
            slope = sum((a - mx) * (y - my) for a, y in pts) / sxx
            by.setdefault(r.compound, []).append((r.track_temp, slope, sxx))
        for pts in by.values():
            temps = [t for t, _, _ in pts]
            if len(pts) < 2 or max(temps) - min(temps) < 1.0:
                continue
            groups += 1
            spreads.append(max(temps) - min(temps))
            w = sum(p[2] for p in pts)
            mt = sum(t * s for t, _, s in pts) / w
            ms = sum(b * s for _, b, s in pts) / w
            for t, b, s in pts:
                xs.append(t - mt)
                ys.append(b - ms)
                ws.append(s)
    sxx = sum(w * x * x for x, w in zip(xs, ws))
    if sxx <= 0:
        return {"runs": len(xs), "groups": groups}
    beta = sum(w * x * y for x, y, w in zip(xs, ys, ws)) / sxx
    res = [y - beta * x for x, y in zip(xs, ys)]
    # Robust (heteroskedasticity-consistent) standard error.
    var = sum((w * x * e) ** 2 for x, e, w in zip(xs, res, ws)) / (sxx * sxx)
    return {"per_10c": 10 * beta, "stderr_10c": 10 * math.sqrt(var), "runs": len(xs),
            "groups": groups, "median_spread": _median(spreads) if spreads else None}


def format_temperature(t: dict) -> str:
    if "per_10c" not in t:
        return f"Temperature: not enough runs ({t['runs']} runs in {t['groups']} groups)."
    return (f"Wear vs track temperature inside a weekend (report only; defaults unchanged): "
            f"{t['per_10c']:+.3f} +- {t['stderr_10c']:.3f} s/lap per 10 C hotter, from "
            f"{t['runs']} long runs in {t['groups']} weekend-compound groups (median "
            f"temperature spread {_f(t['median_spread'], '.1f')} C).")


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m f1sim.forecast",
        description="Forecast a race's best strategy from its practice sessions, then "
                    "compare with what happened.")
    parser.add_argument("year", type=int)
    parser.add_argument("place", nargs="?", help="e.g. Monza (not with --check)")
    parser.add_argument("driver", nargs="?", help="e.g. LEC: show their long runs")
    parser.add_argument("--check", action="store_true",
                        help="forecast every race of the year and compare")
    parser.add_argument("--only", nargs="*", help="with --check: only these places")
    parser.add_argument("--temp", action="store_true",
                        help="with --check: also wear vs track temperature (report only)")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    client = OpenF1Client()
    if args.check:
        def progress(name: str) -> None:
            print(f"  {_ascii(name)}...", file=sys.stderr, flush=True)
        rows, notes = check_year(args.year, client, progress, args.only)
        print(format_check(rows, notes, args.year, client.network_calls))
        if args.temp:
            print(format_temperature(temperature_study(rows)))
        return 0
    if not args.place:
        parser.print_usage()
        return 2
    try:
        fc, race, d = build_forecast(args.year, args.place, client, args.driver)
    except (LookupError, ValueError, OpenF1Error) as error:
        print(_ascii(str(error)))
        return 1
    print(format_forecast(fc, race, compare_with_race(fc, race), d))
    print(f"({client.network_calls} downloads; the rest from the cache)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
