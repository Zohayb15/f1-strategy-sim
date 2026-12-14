"""Weather: rain laps, track temperature, and a temperature what-if.

What this module does:

* ``rain_laps``: laps run while OpenF1 reported rain falling. The tyre model
  leaves them out (``tyres.RAIN``).
* ``summarize``: track and air temperature during the race, and rain.
* ``temperature_check``: tries to fit the effect of track temperature on lap
  time and on tyre wear from the race's own laps, and reports it. It is NOT
  used in the model: inside one race the track usually cools steadily from
  start to finish, so temperature moves with lap number, and the fit cannot
  tell it apart from fuel burning off and the track gaining grip. On the races
  tried so far the fitted effects disagree in size and even in sign.
* ``collect_across`` and ``fit_across``: measure the effect on tyre wear
  ACROSS races instead, from the same circuits raced at different temperatures
  in different years. The result is ``MEASURED_WEAR_PCT``.
* ``adjust_for_temperature``: a what-if. You choose a track temperature change
  (default 0: nothing changes); every compound's wear (the straight-line rate
  and, where the model has one, the curvature) is scaled by
  ``1 + wear_pct / 100 * delta / 10``, with wear_pct the measured value unless
  you set your own. Pace on new tyres is not changed.

Command line:
    python -m f1sim.weather 2024 Monza
    python -m f1sim.weather --across          # downloads every race 2023 to now once
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import math
import sys
from dataclasses import dataclass

from f1sim.data import OpenF1Error, Race, load_race

RAIN_MARGIN = 30.0      # s: a rain reading this close to a lap counts for it
WEAR_PCT_LIMIT = 100.0  # --wear-per-10c must be within +-100 %
TEMP_DELTA_LIMIT = 30.0  # --track-temp must be within +-30 deg C
Z95 = 1.96               # 95 % range, normal approximation

# Tyre wear per 10 deg C hotter track, MEASURED across races (not inside one):
# the "%: circuit x compound + year" fit of ``python -m f1sim.weather --across``
# on every dry race of 2023-2026. To regenerate, run that command and copy the
# line for that variant (effect, +-) and the race count here.
MEASURED_WEAR_PCT = 18.9        # % more wear per 10 C hotter
MEASURED_WEAR_STDERR = 10.3     # %; 95 % range = +-1.96 x this
MEASURED_WEAR_RACES = 82
MEASURED_WEAR_YEARS = "2023-2026"


def _parse_time(value):
    from f1sim.tyres import _parse_time as parse  # tyres imports this module
    return parse(value)


def _readings(race: Race) -> list[tuple[float, dict]]:
    out = []
    for r in race.weather:
        t = _parse_time(r.get("date"))
        if t is not None:
            out.append((t, r))
    out.sort(key=lambda x: x[0])
    return out


def _lap_windows(race: Race):
    """(driver, lap number, start s, end s) for every timed lap."""
    for lap in race.laps:
        t0 = _parse_time(lap.get("date_start"))
        dur = lap.get("lap_duration")
        n, d = lap.get("lap_number"), lap.get("driver_number")
        if t0 is None or not dur or n is None or d is None:
            continue
        yield d, n, t0, t0 + float(dur)


# --------------------------------------------------------------------------
# Rain
# --------------------------------------------------------------------------

def rain_laps(race: Race) -> set[tuple[int, int]]:
    """(driver, lap number) for laps with a rain reading during the lap, or
    within ``RAIN_MARGIN`` seconds of it (OpenF1 reports weather once a minute)."""
    rainy = [t for t, r in _readings(race) if r.get("rainfall")]
    if not rainy:
        return set()
    out = set()
    for d, n, start, end in _lap_windows(race):
        i = bisect.bisect_left(rainy, start - RAIN_MARGIN)
        if i < len(rainy) and rainy[i] <= end + RAIN_MARGIN:
            out.add((d, n))
    return out


# --------------------------------------------------------------------------
# Temperatures
# --------------------------------------------------------------------------

def _track_temp(r: dict) -> float | None:
    """A reading's track temperature; None if missing. OpenF1 sometimes reports
    0.0 for a missing reading (seen at Las Vegas, Lusail and Yas Marina 2026)."""
    v = r.get("track_temperature")
    return None if v is None or v == 0 else v


def _track_temp_at(readings: list[tuple[float, dict]], t: float) -> float | None:
    pts = [(rt, _track_temp(r)) for rt, r in readings if _track_temp(r) is not None]
    if not pts:
        return None
    times = [p[0] for p in pts]
    i = bisect.bisect_left(times, t)
    if i == 0:
        return pts[0][1]
    if i == len(pts):
        return pts[-1][1]
    (t0, v0), (t1, v1) = pts[i - 1], pts[i]
    return v0 if t1 == t0 else v0 + (v1 - v0) * (t - t0) / (t1 - t0)


@dataclass
class WeatherSummary:
    race_name: str
    readings: int               # weather readings while the race ran
    track_min: float | None
    track_max: float | None
    track_start: float | None   # at the first lap's start
    track_end: float | None     # at the last lap's end
    air_min: float | None
    air_max: float | None
    rain_readings: int
    rain_laps: int              # (driver, lap) pairs with rain
    rain_lap_numbers: list[int]  # distinct lap numbers with rain, sorted


def summarize(race: Race) -> WeatherSummary:
    readings = _readings(race)
    windows = list(_lap_windows(race))
    if windows:
        first, last = min(w[2] for w in windows), max(w[3] for w in windows)
        during = [(t, r) for t, r in readings if first - 60 <= t <= last + 60]
    else:
        first = last = None
        during = readings

    def span(key):
        get = _track_temp if key == "track_temperature" else (lambda r: r.get(key))
        vals = [get(r) for _, r in during if get(r) is not None]
        return (min(vals), max(vals)) if vals else (None, None)

    track = span("track_temperature")
    air = span("air_temperature")
    rain = rain_laps(race)
    return WeatherSummary(
        race_name=race.name,
        readings=len(during),
        track_min=track[0], track_max=track[1],
        track_start=_track_temp_at(during, first) if first is not None else None,
        track_end=_track_temp_at(during, last) if last is not None else None,
        air_min=air[0], air_max=air[1],
        rain_readings=sum(1 for _, r in during if r.get("rainfall")),
        rain_laps=len(rain),
        rain_lap_numbers=sorted({n for _, n in rain}),
    )


# --------------------------------------------------------------------------
# Temperature check (reported, not used)
# --------------------------------------------------------------------------

@dataclass
class TemperatureCheck:
    laps: int
    temp_min: float
    temp_max: float
    corr_with_lap: float       # correlation of lap temperature with lap number
    pace_per_c: float          # s per lap, per deg C hotter
    pace_stderr: float
    wear_per_c: float          # extra s per lap of tyre age, per deg C hotter
    wear_stderr: float
    rmse_without: float
    rmse_with: float
    reason: str                # why it is not used


def _ols(rows: list[dict], columns: dict) -> tuple[dict, float]:
    from f1sim.tyres import _invert
    names = list(columns)
    k = len(names)
    xtx = [[0.0] * k for _ in range(k)]
    xty = [0.0] * k
    design = [[columns[n](r) for n in names] for r in rows]
    for x, r in zip(design, rows):
        for i in range(k):
            if x[i] == 0.0:
                continue
            xty[i] += x[i] * r["lap_duration"]
            for j in range(k):
                xtx[i][j] += x[i] * x[j]
    inv = _invert(xtx)
    beta = [sum(inv[i][j] * xty[j] for j in range(k)) for i in range(k)]
    res = [r["lap_duration"] - sum(b * v for b, v in zip(beta, x)) for x, r in zip(design, rows)]
    ssr = sum(e * e for e in res)
    s2 = ssr / max(len(rows) - k, 1)
    params = {n: (beta[i], math.sqrt(max(s2 * inv[i][i], 0.0))) for i, n in enumerate(names)}
    return params, math.sqrt(ssr / len(rows))


def _corr(a: list[float], b: list[float]) -> float:
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    if sa == 0 or sb == 0:
        return 0.0
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def _clean_laps_with_temp(race: Race, model) -> list[dict]:
    """The tyre model's clean laps (drivers and compounds it fitted), each with
    ``temp``: the track temperature at the middle of the lap. Empty if the race
    has no temperature readings."""
    from f1sim.tyres import clean_laps
    readings = _readings(race)
    if not any(_track_temp(r) is not None for _, r in readings):
        return []
    starts = {(lap["driver_number"], lap["lap_number"]): _parse_time(lap.get("date_start"))
              for lap in race.laps if lap.get("driver_number") is not None}
    rows = []
    for r in clean_laps(race)[0]:
        if r["driver_number"] not in model.driver_pace or r["compound"] not in model.compounds:
            continue
        t0 = starts.get((r["driver_number"], r["lap_number"]))
        if t0 is None:
            continue
        temp = _track_temp_at(readings, t0 + r["lap_duration"] / 2)
        if temp is None:
            continue
        rows.append(dict(r, temp=temp))
    return rows


def temperature_check(race: Race, model) -> TemperatureCheck | None:
    """Refit the tyre model's formula on its clean laps with two more terms,
    ``pace_per_c * (T - mean T)`` and ``wear_per_c * (T - mean T) * tyre_age``,
    where T is the track temperature at the middle of the lap. A compound
    whose wear the model curves gets its tyre_age^2 term here too. None if the race
    has no temperature readings or the fit cannot be made.

    The progress term is always fitted here (not the tyre model's assumed one),
    and the standard errors are the classic ones, which understate the real
    uncertainty. The result is for reading only; the model does not use it.
    """
    model = model.unadjusted()
    rows = _clean_laps_with_temp(race, model)
    if len(rows) < 30:
        return None
    mean_t = sum(r["temp"] for r in rows) / len(rows)
    ref = model.reference
    drivers = sorted({r["driver_number"] for r in rows})
    compounds = sorted({r["compound"] for r in rows})

    def base_columns() -> dict:
        cols: dict = {}
        for d in drivers:
            cols[("driver", d)] = lambda r, d=d: 1.0 if r["driver_number"] == d else 0.0
        for c in compounds:
            if c != ref:
                cols[("offset", c)] = lambda r, c=c: 1.0 if r["compound"] == c else 0.0
            cols[("deg", c)] = lambda r, c=c: float(r["tyre_age"]) if r["compound"] == c else 0.0
            if model.compounds[c].curved:
                cols[("deg2", c)] = (lambda r, c=c: r["tyre_age"] ** 2 / 100.0
                                     if r["compound"] == c else 0.0)
        cols["progress"] = lambda r: -float(r["lap_number"])
        return cols

    try:
        _, rmse_without = _ols(rows, base_columns())
        cols = base_columns()
        cols["pace"] = lambda r: r["temp"] - mean_t
        cols["wear"] = lambda r: (r["temp"] - mean_t) * r["tyre_age"]
        params, rmse_with = _ols(rows, cols)
    except ValueError:
        return None
    corr = _corr([r["temp"] for r in rows], [float(r["lap_number"]) for r in rows])
    if abs(corr) >= 0.7:
        reason = (f"track temperature moves with lap number (correlation {corr:+.2f}), so its "
                  "effect cannot be told apart from fuel burning off and the track gaining "
                  "grip")
    else:
        reason = ("one race cannot pin it down: the temperature range is small and the fitted "
                  "effects disagree between races, in size and sign")
    temps = [r["temp"] for r in rows]
    return TemperatureCheck(
        laps=len(rows), temp_min=min(temps), temp_max=max(temps), corr_with_lap=corr,
        pace_per_c=params["pace"][0], pace_stderr=params["pace"][1],
        wear_per_c=params["wear"][0], wear_stderr=params["wear"][1],
        rmse_without=rmse_without, rmse_with=rmse_with, reason=reason)


# --------------------------------------------------------------------------
# Temperature what-if
# --------------------------------------------------------------------------

def wear_factor(track_temp_delta: float, wear_pct_per_10c: float) -> float:
    """Multiplier on every compound's wear (both wear terms)."""
    return 1.0 + wear_pct_per_10c / 100.0 * track_temp_delta / 10.0


def adjust_for_temperature(model, track_temp_delta: float, wear_pct_per_10c: float):
    """A copy of ``model`` with every compound's wear scaled by ``wear_factor``:
    the straight-line rate and the curvature, with their standard errors.
    Adjusting an adjusted model starts again from the fitted one. Returns the
    fitted model itself when the factor is 1.
    Raises ValueError if the factor would be below 0 (tyres gaining grip with age).
    """
    fitted = model.unadjusted()
    if abs(track_temp_delta) > TEMP_DELTA_LIMIT:
        raise ValueError(f"track temperature change must be within +-{TEMP_DELTA_LIMIT:g} C, "
                         f"got {track_temp_delta:+g}")
    if abs(wear_pct_per_10c) > WEAR_PCT_LIMIT:
        raise ValueError(f"wear change must be within +-{WEAR_PCT_LIMIT:g} % per 10 C, "
                         f"got {wear_pct_per_10c:+g}")
    factor = wear_factor(track_temp_delta, wear_pct_per_10c)
    if factor < 0:
        raise ValueError(f"{wear_pct_per_10c:+g} % per 10 C over {track_temp_delta:+g} C scales "
                         f"wear by {factor:.2f}: below 0, tyres would gain grip with age")
    if factor == 1.0:
        return fitted
    compounds = {
        c: dataclasses.replace(f, deg_per_lap=f.deg_per_lap * factor,
                               deg_stderr=f.deg_stderr * factor,
                               deg2=f.deg2 * factor, deg2_stderr=f.deg2_stderr * factor)
        for c, f in fitted.compounds.items()
    }
    note = what_if_text(track_temp_delta, wear_pct_per_10c)
    extra = [downhill_text(c, factor) for c, f in fitted.compounds.items() if f.deg_per_lap < 0]
    return dataclasses.replace(fitted, compounds=compounds, track_temp_delta=track_temp_delta,
                               wear_pct_per_10c=wear_pct_per_10c, base=fitted,
                               warnings=fitted.warnings + [note] + extra)


def downhill_text(compound: str, factor: float) -> str:
    """Warning for a compound whose fitted wear starts downhill: scaling it
    makes that compound gain time when wear goes up."""
    way = "faster" if factor > 1 else "slower"
    return (f"{compound}'s fitted wear starts downhill (new tyres gaining time), so scaling "
            f"its wear by x{factor:.2f} makes its early laps {way}; read {compound} results "
            f"under this what-if with care.")


def measured_wear_label() -> str:
    lo = MEASURED_WEAR_PCT - Z95 * MEASURED_WEAR_STDERR
    hi = MEASURED_WEAR_PCT + Z95 * MEASURED_WEAR_STDERR
    return (f"measured across {MEASURED_WEAR_RACES} races ({MEASURED_WEAR_YEARS}), "
            f"+-{MEASURED_WEAR_STDERR:g} %, 95 % range {lo:+.0f} to {hi:+.0f} %")


def wear_source(wear_pct_per_10c: float) -> str:
    """Where a wear setting comes from, for printing."""
    if wear_pct_per_10c == MEASURED_WEAR_PCT:
        return measured_wear_label()
    return "set by you, not measured"


def what_if_text(track_temp_delta: float, wear_pct_per_10c: float, real: str | None = None) -> str:
    """One line about a temperature what-if: the change is the user's setting;
    the wear rate is measured, or set by the user. ``real``: the real race's
    track temperatures, e.g. "43.5-51.7 C"."""
    ran = f" (which ran {real})" if real else ""
    return (f"Weather what-if, your setting: track {track_temp_delta:+g} C vs the real "
            f"race{ran}. Tyre wear {wear_pct_per_10c:+g} % per 10 C, "
            f"{wear_source(wear_pct_per_10c)}; so all tyre wear x"
            f"{wear_factor(track_temp_delta, wear_pct_per_10c):.2f}.")


def add_temperature_args(parser: argparse.ArgumentParser) -> None:
    """Add --track-temp and --wear-per-10c to a command."""
    parser.add_argument("--track-temp", type=float, default=0.0, metavar="C",
                        help="what-if: track this many deg C hotter (+) or cooler (-) than the "
                             "real race (default 0: the real race)")
    wear_help = (f"percent more tyre wear per 10 deg C hotter, used with --track-temp (default "
                 f"{MEASURED_WEAR_PCT:+g}: {measured_wear_label()}; python -m f1sim.weather "
                 "--across shows how)")
    parser.add_argument("--wear-per-10c", type=float, default=MEASURED_WEAR_PCT, metavar="PCT",
                        help=wear_help.replace("%", "%%"))   # argparse formats help with %


def apply_temperature_args(race: Race, model, args) -> tuple[object, list[str]]:
    """(model to use, lines to print). No lines when neither flag is set."""
    delta = getattr(args, "track_temp", 0.0) or 0.0
    pct = getattr(args, "wear_per_10c", MEASURED_WEAR_PCT)
    pct = MEASURED_WEAR_PCT if pct is None else pct
    lines = []
    if delta == 0.0:
        if pct != MEASURED_WEAR_PCT:
            lines.append("--wear-per-10c has no effect while --track-temp is 0.")
        return model, lines
    if pct == 0.0:
        lines.append("--track-temp has no effect while --wear-per-10c is 0.")
        return model, lines
    adjusted = adjust_for_temperature(model, delta, pct)
    s = summarize(race)
    real = (f"{s.track_min:.1f}-{s.track_max:.1f} C" if s.track_min is not None
            else "unknown")
    lines.append(what_if_text(delta, pct, real) + " Pace on new tyres, pit loss and start "
                 "loss are unchanged.")
    return adjusted, lines


# --------------------------------------------------------------------------
# Across races: does a hotter race wear tyres faster?
# --------------------------------------------------------------------------
#
# Inside one race temperature moves with lap number, so the check above cannot
# work. Across races it can, in principle: the same circuit ran at different
# track temperatures in different years. ``collect_across`` fits the tyre model
# on every dry race and keeps each compound's degradation with its standard
# error; ``fit_across`` then fits
#
#     degradation = circuit effect + year effect + compound effect + beta x T
#
# (T: the race's mean track temperature over its clean laps), weighted by
# 1 / stderr^2, in several variants (``VARIANTS``). Only circuits raced in more
# than one year tell beta anything; the rest only help pin down the other
# effects.

WET_SHARE_LIMIT = 0.10   # races with more laps than this on wet tyres or in rain are left out
REL_MIN_DEG = 0.02       # s/lap: relative variants need a positive mean wear to divide by


@dataclass
class CompoundPoint:
    """One fitted compound in one race."""
    year: int
    circuit: str
    compound: str
    temp: float            # the race's mean track temperature, deg C
    deg: float             # s/lap of tyre age
    stderr: float
    laps: int
    stints: int
    fuel_source: str       # "fitted" or "assumed": the degradation depends on it


@dataclass
class RaceRecord:
    name: str
    year: int
    circuit: str
    temp: float            # mean track temperature over the clean laps used
    temp_min: float
    temp_max: float
    laps: int              # clean laps with a temperature
    fuel_source: str
    points: list[CompoundPoint]


def _circuit(session: dict) -> str:
    from f1sim.history import _plain
    return _plain(session.get("circuit_short_name") or session.get("location") or "?")


def study_race(race: Race) -> tuple[RaceRecord | None, str | None]:
    """(record, None), or (None, why the race is left out)."""
    from f1sim.tyres import NOT_DRY, RAIN, clean_laps, fit_tyre_model
    timed = sum(1 for lap in race.laps if lap.get("lap_duration"))
    if not timed:
        return None, "no lap times"
    _, excluded = clean_laps(race)
    wet = excluded[NOT_DRY] + excluded[RAIN]
    if wet > WET_SHARE_LIMIT * timed:
        return None, (f"wet: {wet} of {timed} laps on wet tyres or in rain "
                      f"(limit {WET_SHARE_LIMIT:.0%})")
    try:
        # Straight-line wear for every compound: MEASURED_WEAR_PCT was measured
        # on straight-line degradation rates, one comparable number per race.
        model = fit_tyre_model(race, curvature=False)
    except ValueError as error:
        text = str(error)
        return None, f"tyre model failed: {text.split(': ', 1)[-1]}"
    rows = _clean_laps_with_temp(race, model)
    if len(rows) < 30:
        return None, "no track temperature readings" if not rows else "too few clean laps"
    temps = [r["temp"] for r in rows]
    mean_t = sum(temps) / len(temps)
    year = int(race.session.get("year") or 0)
    circuit = _circuit(race.session)
    points = [CompoundPoint(year=year, circuit=circuit, compound=c, temp=mean_t,
                            deg=f.deg_per_lap, stderr=f.deg_stderr, laps=f.laps_used,
                            stints=f.stints_used, fuel_source=model.fuel_source)
              for c, f in model.compounds.items() if f.deg_stderr > 0]
    if not points:
        return None, "no compound with a standard error"
    return RaceRecord(name=race.name, year=year, circuit=circuit, temp=mean_t,
                      temp_min=min(temps), temp_max=max(temps), laps=len(rows),
                      fuel_source=model.fuel_source, points=points), None


def _load_session(session: dict, client) -> Race:
    from f1sim.data import RACE_ENDPOINTS
    key = session["session_key"]
    return Race(session=session, **{name: client.get(name, session_key=key)
                                    for name in RACE_ENDPOINTS})


def collect_across(years, client=None, now=None, progress=None):
    """Load and study every race of ``years`` (cached; a race not cached costs
    about 7 downloads). Returns (records, notes on races left out)."""
    import time
    from f1sim.data import OpenF1Client
    from f1sim.history import _plain
    client = client or OpenF1Client()
    now = now or time.time
    records: list[RaceRecord] = []
    notes: list[str] = []
    for year in years:
        sessions = client.get("sessions", year=year, session_name="Race")
        sessions = sorted((s for s in sessions if s.get("session_name", "Race") == "Race"),
                          key=lambda s: str(s.get("date_start") or ""))
        for s in sessions:
            name = f"{_plain(s.get('location', '?'))} {year}"
            if s.get("is_cancelled"):
                notes.append(f"{name}: cancelled.")
                continue
            start = _parse_time(s.get("date_start"))
            if start is not None and start > now():
                notes.append(f"{name}: not run yet.")
                continue
            if progress:
                progress(name)
            try:
                record, why = study_race(_load_session(s, client))
            except OpenF1Error as error:
                record, why = None, f"download failed: {error}"
            if record is None:
                notes.append(f"{name}: {why}.")
            else:
                records.append(record)
    return records, notes


@dataclass
class AcrossFit:
    variant: str
    beta: float            # s/lap per deg C, or relative change per deg C
    stderr: float          # larger of the classic and the circuit-clustered one
    relative: bool
    points: int
    races: int
    circuits_repeated: int  # circuits with more than one race in the fit: only they inform beta
    chi2_dof: float         # weighted residual chi-square per degree of freedom

    @property
    def per_10c(self) -> tuple[float, float]:
        """(effect, stderr) per 10 deg C: s/lap, or % of the circuit's mean wear."""
        k = 1000.0 if self.relative else 10.0
        return self.beta * k, self.stderr * k


# name -> (fixed effects, relative, weighted, keep(point))
VARIANTS = {
    "s/lap: circuit + year + compound": (("circuit", "year", "compound"), False, True, None),
    "s/lap: circuit + compound (no year)": (("circuit", "compound"), False, True, None),
    "s/lap: circuit x compound + year": (("cell", "year"), False, True, None),
    "s/lap: circuit + year + compound, unweighted": (("circuit", "year", "compound"), False,
                                                     False, None),
    "s/lap: circuit + year + compound, fitted fuel only": (
        ("circuit", "year", "compound"), False, True, lambda p: p.fuel_source == "fitted"),
    "s/lap: circuit + year + compound, without 2026 (new cars)": (
        ("circuit", "year", "compound"), False, True, lambda p: p.year < 2026),
    "%: circuit x compound + year": (("cell", "year"), True, True, None),
    "%: circuit x compound (no year)": (("cell",), True, True, None),
    "%: circuit x compound + year, without 2026 (new cars)": (("cell", "year"), True, True,
                                                             lambda p: p.year < 2026),
}


def _relative(points: list[CompoundPoint]) -> list[tuple[CompoundPoint, float, float]]:
    """(point, deg / cell mean, stderr / cell mean) for circuit x compound cells
    raced in more than one year with a mean wear of at least REL_MIN_DEG."""
    cells: dict[tuple[str, str], list[CompoundPoint]] = {}
    for p in points:
        cells.setdefault((p.circuit, p.compound), []).append(p)
    out = []
    for ps in cells.values():
        if len({p.year for p in ps}) < 2:
            continue
        w = [1.0 / p.stderr ** 2 for p in ps]
        mean = sum(wi * p.deg for wi, p in zip(w, ps)) / sum(w)
        if mean < REL_MIN_DEG:
            continue
        out += [(p, p.deg / mean, p.stderr / mean) for p in ps]
    return out


def fit_across(points: list[CompoundPoint], effects=("circuit", "year", "compound"),
               relative: bool = False, weighted: bool = True, keep=None,
               variant: str = "") -> AcrossFit:
    """Weighted least squares of degradation on fixed effects plus beta x T.
    ``effects``: any of "circuit", "year", "compound", "cell" (circuit x
    compound). Raises ValueError if beta cannot be identified."""
    from f1sim.tyres import _invert
    points = [p for p in points if keep is None or keep(p)]
    if relative:
        data = _relative(points)
    else:
        data = [(p, p.deg, p.stderr) for p in points]
    if not data:
        raise ValueError("no data points")

    def level(p: CompoundPoint, effect: str):
        return {"circuit": p.circuit, "year": p.year, "compound": p.compound,
                "cell": (p.circuit, p.compound)}[effect]

    columns: list = []
    for i, effect in enumerate(effects):
        levels = sorted({level(p, effect) for p, _, _ in data}, key=str)
        columns += [(effect, v) for v in (levels if i == 0 else levels[1:])]
    columns.append("temp")
    index = {c: i for i, c in enumerate(columns)}
    k = len(columns)

    def features(p: CompoundPoint) -> list[tuple[int, float]]:
        x = [(index[(e, level(p, e))], 1.0) for e in effects if (e, level(p, e)) in index]
        return x + [(index["temp"], p.temp)]

    feats = [features(p) for p, _, _ in data]
    ws = [1.0 / se ** 2 if weighted else 1.0 for _, _, se in data]
    xtx = [[0.0] * k for _ in range(k)]
    xty = [0.0] * k
    for x, (_, y, _), w in zip(feats, data, ws):
        for i, xi in x:
            xty[i] += w * xi * y
            for j, xj in x:
                xtx[i][j] += w * xi * xj
    inv = _invert(xtx)
    beta = [sum(inv[i][j] * xty[j] for j in range(k)) for i in range(k)]
    res = [y - sum(beta[i] * xi for i, xi in x) for x, (_, y, _) in zip(feats, data)]
    n = len(data)
    dof = n - k
    if dof < 1:
        raise ValueError("as many effects as data points")
    t = index["temp"]
    if weighted:
        chi2 = sum(w * e * e for w, e in zip(ws, res)) / dof
        classic = inv[t][t] * max(1.0, chi2)     # inflate when the spread beats the stderrs
    else:
        chi2 = sum((e / se) ** 2 for e, (_, _, se) in zip(res, data)) / dof
        classic = inv[t][t] * sum(e * e for e in res) / dof
    # Clustered by circuit: one circuit's compounds and years share a lot.
    scores: dict[str, list[float]] = {}
    for x, (p, _, _), w, e in zip(feats, data, ws, res):
        s = scores.setdefault(p.circuit, [0.0] * k)
        for i, xi in x:
            s[i] += w * xi * e
    g = len(scores)
    a = [sum(inv[t][i] * s[i] for i in range(k)) for s in scores.values()]
    robust = (g / max(g - 1, 1)) * ((n - 1) / dof) * sum(v * v for v in a)
    years_at: dict[str, set] = {}
    for p, _, _ in data:
        years_at.setdefault(p.circuit, set()).add(p.year)
    return AcrossFit(
        variant=variant, beta=beta[t], stderr=math.sqrt(max(classic, robust, 0.0)),
        relative=relative, points=n, races=len({(p.year, p.circuit) for p, _, _ in data}),
        circuits_repeated=sum(1 for ys in years_at.values() if len(ys) > 1), chi2_dof=chi2)


def fit_variants(points: list[CompoundPoint]) -> list[tuple[str, AcrossFit | None, str]]:
    """(variant, fit or None, why it failed) for every entry of ``VARIANTS``."""
    out = []
    for name, (effects, relative, weighted, keep) in VARIANTS.items():
        try:
            out.append((name, fit_across(points, effects, relative, weighted, keep, name), ""))
        except ValueError as error:
            out.append((name, None, str(error)))
    return out


def leave_one_out(points: list[CompoundPoint], variant: str, by: str):
    """Refit ``variant`` leaving out one circuit (``by="circuit"``) or one year
    at a time. Returns [(left out, effect per 10 C)], for the fits that work."""
    effects, relative, weighted, keep = VARIANTS[variant]
    out = []
    for group in sorted({getattr(p, by) for p in points}, key=str):
        rest = [p for p in points if getattr(p, by) != group]
        try:
            fit = fit_across(rest, effects, relative, weighted, keep, variant)
        except ValueError:
            continue
        out.append((group, fit.per_10c[0]))
    return out


def _years_label(records: list[RaceRecord]) -> str:
    years = sorted({r.year for r in records})
    if not years:
        return "no races"
    return str(years[0]) if len(years) == 1 else f"{years[0]}-{years[-1]}"


def across_report(records: list[RaceRecord], notes: list[str]) -> str:
    from f1sim.history import _plain
    short = {"SOFT": "S", "MEDIUM": "M", "HARD": "H"}
    lines = [f"Tyre wear against track temperature, across races: {len(records)} dry races, "
             f"{_years_label(records)}",
             "",
             f"{'Race':<24} {'Track C':>7} {'Range':>11} {'Laps':>5} {'Fuel':<8} "
             "Degradation s/lap +- stderr (clean laps, stints)"]
    for r in sorted(records, key=lambda r: (r.circuit, r.year)):
        degs = "  ".join(f"{short.get(p.compound, p.compound)} {p.deg:+.3f}+-{p.stderr:.3f} "
                         f"({p.laps},{p.stints})" for p in r.points)
        lines.append(f"{_plain(r.name)[:24]:<24} {r.temp:7.1f} {r.temp_min:5.1f}-{r.temp_max:<5.1f} "
                     f"{r.laps:5d} {r.fuel_source:<8} {degs}")
    if notes:
        lines += ["", f"Left out ({len(notes)}):"] + [f"  {n}" for n in notes]
    points = [p for r in records for p in r.points]
    lines += ["",
              "Fit: degradation = fixed effects + beta x track temperature "
              "(weighted by 1/stderr^2 unless unweighted; +- is the larger of the classic "
              "and the circuit-clustered stderr; 95 % range = +-1.96 stderr)",
              f"{'Variant':<58} {'Per 10 C':>10} {'+-':>7} {'95 % range':>19} "
              f"{'Points':>6} {'Races':>5} {'Rep.':>4} {'chi2/dof':>8}"]
    for name, fit, why in fit_variants(points):
        if fit is None:
            lines.append(f"{name:<58} not fitted: {why}")
            continue
        eff, se = fit.per_10c
        unit = "%" if fit.relative else "s"
        lo, hi = eff - Z95 * se, eff + Z95 * se
        spec = "+.1f" if fit.relative else "+.4f"
        lines.append(f"{name:<58} {format(eff, spec):>9}{unit} {format(se, spec[1:]):>7} "
                     f"{format(lo, spec):>9} to {format(hi, spec):<7} {fit.points:6d} "
                     f"{fit.races:5d} {fit.circuits_repeated:4d} {fit.chi2_dof:8.2f}")
    for name in ("s/lap: circuit + year + compound", "%: circuit x compound + year"):
        unit = "%" if VARIANTS[name][1] else " s/lap"
        spec = "+.1f" if VARIANTS[name][1] else "+.4f"
        for by in ("circuit", "year"):
            runs = leave_one_out(points, name, by)
            if not runs:
                continue
            lo, hi = min(runs, key=lambda x: x[1]), max(runs, key=lambda x: x[1])
            lines.append(f"Leave one {by} out, {name}: {format(lo[1], spec)}{unit} "
                         f"(without {lo[0]}) to {format(hi[1], spec)}{unit} (without {hi[0]})")
    lines += ["",
              "Per 10 C: s/lap of extra wear (s/lap variants) or % of that circuit and "
              "compound's mean wear (% variants). Rep.: circuits raced in more than one year; "
              "only they inform beta.",
              "Confounders: SOFT, MEDIUM and HARD are different Pirelli compounds at different "
              "circuits and years; cars change every year (2026 most); circuits get resurfaced; "
              "each degradation depends on the race's fuel term (fitted or assumed)."]
    return "\n".join(lines)


def _across_main(argv: list[str]) -> int:
    from f1sim.history import default_years
    if any(not a.isdigit() for a in argv):
        print("Usage: python -m f1sim.weather --across [year ...]   (default 2023 to this year)")
        return 2
    years = [int(a) for a in argv] or list(default_years())
    try:
        records, notes = collect_across(
            years, progress=lambda name: print(f"  {name}", file=sys.stderr, flush=True))
    except OpenF1Error as error:
        print(error)
        return 1
    print(across_report(records, notes))
    return 0


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def _fmt(v, spec=".1f"):
    return "?" if v is None else format(v, spec)


def _report(s: WeatherSummary, check: TemperatureCheck | None) -> str:
    lines = [f"Weather: {s.race_name}, {s.readings} readings during the race (one a minute)",
             f"Track temperature: {_fmt(s.track_min)}-{_fmt(s.track_max)} C "
             f"(start {_fmt(s.track_start)}, finish {_fmt(s.track_end)})",
             f"Air temperature:   {_fmt(s.air_min)}-{_fmt(s.air_max)} C"]
    if s.rain_laps:
        laps = s.rain_lap_numbers
        lines.append(f"Rain: {s.rain_readings} readings; rain fell during {s.rain_laps} driver "
                     f"laps (lap numbers {laps[0]}-{laps[-1]}). The tyre model leaves out the "
                     "ones run on dry tyres; laps on intermediates or wets are left out anyway.")
    else:
        lines.append("Rain: none.")
    lines.append("")
    if check is None:
        lines.append("Temperature check: not enough laps or temperature readings to try it.")
    else:
        lines += [
            f"Temperature check (NOT used by the model), {check.laps} clean laps at "
            f"{check.temp_min:.1f}-{check.temp_max:.1f} C:",
            f"  Lap time per C hotter:          {check.pace_per_c:+.3f} +- "
            f"{check.pace_stderr:.3f} s",
            f"  Wear per C hotter, per lap age: {check.wear_per_c:+.4f} +- "
            f"{check.wear_stderr:.4f} s",
            f"  Fit error: {check.rmse_without:.3f} s without temperature, "
            f"{check.rmse_with:.3f} s with it",
            f"  Why it is not used: {check.reason}.",
        ]
    lines += ["",
              "To try a hotter or cooler track, add to compare, optimize or risk:",
              f"  --track-temp +10   (track 10 C hotter; wear {MEASURED_WEAR_PCT:+g} % per 10 C, "
              "measured across races: python -m f1sim.weather --across)",
              "  --track-temp +10 --wear-per-10c 40   (the same with your own wear setting)"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--across"]:
        return _across_main(argv[1:])
    if len(argv) < 2 or not argv[0].isdigit():
        print("Usage: python -m f1sim.weather <year> <place>   e.g. 2024 Monza\n"
              "       python -m f1sim.weather --across [year ...]   wear vs temperature "
              "across races")
        return 2
    from f1sim.tyres import fit_tyre_model
    try:
        race = load_race(int(argv[0]), " ".join(argv[1:]))
        summary = summarize(race)
        try:
            check = temperature_check(race, fit_tyre_model(race))
        except ValueError:
            check = None
    except (LookupError, OpenF1Error) as error:
        print(error)
        return 1
    print(_report(summary, check))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
