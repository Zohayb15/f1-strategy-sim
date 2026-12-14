"""Fit a simple tyre model for one race from its real lap times.

The model, fitted by least squares on clean laps (pure Python):

    lap_time = driver_pace[driver]
             + offset[compound]                 # 0 for the reference compound
             + deg_per_lap[compound] * tyre_age
             + deg2[compound] * tyre_age^2      # 0 unless the data shows a curve
             - fuel_per_lap * lap_number

``fuel_per_lap`` is a "race progress" term: the car gets lighter as fuel burns
and the track rubbers in. Lap times cannot tell those two apart, so the term
holds both. Inside one stint tyre age and lap number rise together, so the
term is only pinned down by the jump in pace after a pit stop. When the data
does not pin it down (see ``FUEL_RULE``), the model uses an assumed fuel
effect instead and says so in ``fuel_source``.

Wear is a straight line in tyre age unless a compound passes ``CURVE_RULE``
(enough laps on old tyres, a curvature more than 3 standard errors above 0,
and a lower error on drivers left out of the fit); then it also gets the
``deg2`` term, so its wear per lap grows as the tyre ages. Each compound's
``curve_note`` says why it is curved or straight.

Usage:
    from f1sim.data import load_race
    from f1sim.tyres import fit_tyre_model

    model = fit_tyre_model(load_race(2024, "Monza"))
    model.compounds["HARD"].deg_per_lap
    model.lap_time(16, "HARD", tyre_age=10, lap_number=30)

Command line:
    python -m f1sim.tyres 2024 Monza
    python -m f1sim.tyres --curve-check       # CURVE_RULE vs straight lines, every
                                              # cached dry race (holdout error)
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone

from f1sim.data import OpenF1Error, Race, load_race

DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")

# Assumed fuel effect, used when the data cannot identify the progress term.
FUEL_SECONDS_PER_KG = 0.03
FUEL_KG_PER_RACE = 110.0

# A fitted progress term is kept only if all of these hold; otherwise the
# assumed fuel effect is used. Chosen before looking at any race.
FUEL_MIN_T = 3.0         # estimate at least 3 standard errors above zero
FUEL_MAX_STDERR = 0.02   # s/lap
FUEL_MAX = 0.20          # s/lap; more than ~10 s over a race is not believable
FUEL_RULE = (
    f"fitted term kept only if it is > {FUEL_MIN_T:g} standard errors above 0, "
    f"its standard error is <= {FUEL_MAX_STDERR} s/lap and it is <= {FUEL_MAX} s/lap"
)

# Curved wear: a compound may add deg2 x tyre_age^2 to its straight line. The
# curve is kept only if all of these hold; otherwise the compound stays a
# straight line. Chosen before looking at any race.
CURVE_OLD_AGE = 15          # laps: a tyre this old or older is "old"
CURVE_MIN_OLD_LAPS = 30     # clean laps on old tyres of that compound, at least
CURVE_MIN_OLD_DRIVERS = 3   # drivers those old-tyre laps come from, at least
CURVE_MIN_T = 3.0           # curvature > 3 standard errors above 0 (the larger of
                            # the classic and the cluster-robust one)
CURVE_FOLDS = 5             # cross-validation by driver: the curve must lower the
                            # error on drivers left out of the fit
CURVE_RULE = (
    f"curve kept only if the compound has >= {CURVE_MIN_OLD_LAPS} clean laps at tyre age "
    f">= {CURVE_OLD_AGE} from >= {CURVE_MIN_OLD_DRIVERS} drivers, the curvature is > "
    f"{CURVE_MIN_T:g} standard errors above 0, and it lowers the error on drivers left out "
    f"of the fit ({CURVE_FOLDS}-fold, by driver)"
)
_CURVE_SCALE = 100.0        # the fit uses (age / 10)^2 to keep the numbers well scaled

SLOW_LAP_FACTOR = 1.05   # coarse filter: laps > 5% slower than the driver's median
# After a red flag later in the race, laps behind the safety car and formation
# laps can follow the restart signal with no message (Monte Carlo 2026: one
# lap behind the safety car from the pit lane, then the formation lap and the
# start in the next). The restart lap is the last of the RESTART_WINDOW laps
# after the signal whose median time over the field is more than
# RESTART_SLOW x the race's median lap; the laps before it are neutral.
RESTART_SLOW = 1.5
RESTART_WINDOW = 3
OUTLIER_MADS = 3.5       # residual filter: |residual - median| > 3.5 robust SDs
MIN_COMPOUND_LAPS = 10   # fewer clean laps than this: compound is not fitted
MIN_DRIVER_LAPS = 5      # fewer clean laps than this: driver is not fitted

# Exclusion reasons, in the order they are checked. A lap is counted once,
# under the first reason that applies.
AFTER_FINISH = "after the finish"
LAP_ONE = "lap 1"
NO_TIME = "no lap time"
RED_FLAG = "red flag (and restart lap)"
SAFETY_CAR = "safety car / VSC (and restart lap)"
PIT_IN = "pit in lap"
PIT_OUT = "pit out lap"
DUPLICATE = "duplicate lap row"
RAIN = "rain falling during the lap (dry tyres)"
STINT_PROBLEM = "no stint, or stints overlap"
NOT_DRY = "wet, intermediate or unknown compound"
SLOW = f"slow lap (> {SLOW_LAP_FACTOR - 1:.0%} over driver's median)"
HELD_OUT = "driver held out of the fit"
FEW_COMPOUND = f"compound with < {MIN_COMPOUND_LAPS} clean laps"
FEW_DRIVER = f"driver with < {MIN_DRIVER_LAPS} clean laps"
UNLINKED = "compound no driver ran with the others"
OUTLIER = f"residual outlier (> {OUTLIER_MADS:g} MADs)"
REASONS = (AFTER_FINISH, LAP_ONE, NO_TIME, RED_FLAG, SAFETY_CAR, PIT_IN, PIT_OUT,
           DUPLICATE, STINT_PROBLEM, NOT_DRY, RAIN, SLOW, HELD_OUT, FEW_COMPOUND, FEW_DRIVER,
           UNLINKED, OUTLIER)


# --------------------------------------------------------------------------
# Safety cars, VSCs and red flags
# --------------------------------------------------------------------------

def _parse_time(value) -> float | None:
    """ISO 8601 string from OpenF1 -> POSIX seconds, or None."""
    if not isinstance(value, str) or not value:
        return None
    text = value.strip().replace("Z", "+00:00")
    # Python 3.10's fromisoformat wants 3 or 6 fraction digits.
    text = re.sub(r"\.(\d+)", lambda m: "." + (m.group(1) + "000000")[:6], text, count=1)
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


@dataclass
class _Period:
    kind: str             # "SC", "VSC" or "RED"
    start_lap: int
    end_lap: int          # last neutralised lap (leader's lap count)
    start_time: float | None
    end_time: float | None  # None: unknown or never ended


def _red_flag_message(category, flag: str, text: str) -> bool:
    """True for a message that starts a red flag: the RED flag itself, the
    session status "SESSION ABORTED" that comes with it, or a "RED FLAG ..."
    note. The 2026 logs give the red flag only as the last two ("RED FLAG -
    RACE SUSPENDED" with no RED flag message: Monza, Monte Carlo, Zandvoort,
    Mexico City 2026). "ABORTED START" (category Other) is not a red flag."""
    return ((category == "Flag" and flag == "RED")
            or (category == "SessionStatus" and "ABORTED" in text)
            or (category == "Other" and text.startswith("RED FLAG")))


def _late_restarts(race: Race, periods: list[_Period]) -> None:
    """Move the end of each red flag after lap 1 to the lap before its real
    restart (``RESTART_SLOW``, ``RESTART_WINDOW``), with any safety car or VSC
    that ended with it. Red flags on lap 1 are left to ``sim.race_start``."""
    reds = [p for p in periods if p.kind == "RED" and p.start_lap > 1 and p.end_time is not None]
    if not reds or not race.laps:
        return
    by_lap: dict[int, list[float]] = {}
    for lap in race.laps:
        n, t = lap.get("lap_number"), lap.get("lap_duration")
        if n is not None and t:
            by_lap.setdefault(n, []).append(float(t))
    if not by_lap:
        return
    typical = _median([t for ts in by_lap.values() for t in ts])
    for red in reds:
        slow = [n for n in range(red.end_lap + 1, red.end_lap + 1 + RESTART_WINDOW)
                if n in by_lap and _median(by_lap[n]) > RESTART_SLOW * typical]
        if not slow or slow[-1] - 1 <= red.end_lap:
            continue
        old = red.end_lap
        for p in periods:
            if p is red or (p.kind != "RED" and p.end_lap == old and p.end_time == red.end_time):
                p.end_lap = slow[-1] - 1


def _neutral_periods(race: Race) -> tuple[list[_Period], list[str]]:
    """Safety car, VSC and red flag periods from race control messages."""
    last_lap = race.total_laps or max((m.get("lap_number") or 0 for m in race.race_control),
                                      default=0)
    messages = sorted(
        race.race_control,
        key=lambda m: (m.get("lap_number") or 0, _parse_time(m.get("date")) or 0.0),
    )
    periods: list[_Period] = []
    warnings: list[str] = []
    open_: dict[str, tuple[int, float | None]] = {}

    def close(kind: str, lap: int, when: float | None) -> None:
        start_lap, start_time = open_.pop(kind)
        periods.append(_Period(kind, start_lap, max(lap, start_lap), start_time, when))

    def red_since(kind: str) -> "_Period | None":
        """The first red flag, already over, shown since ``kind`` was deployed."""
        start_lap = open_[kind][0]
        return next((p for p in periods if p.kind == "RED" and p.start_lap >= start_lap),
                    None)

    def close_at_red(kind: str, red: _Period) -> None:
        # A safety car or VSC with a red flag during it and no end message
        # ended with the red flag: the race restarted from the grid
        # (Melbourne 2023, Mexico City 2023).
        start_lap, start_time = open_.pop(kind)
        periods.append(_Period(kind, start_lap, max(red.end_lap, start_lap), start_time,
                               red.end_time))

    for m in messages:
        lap = m.get("lap_number")
        text = str(m.get("message") or "").upper()
        when = _parse_time(m.get("date"))
        category = m.get("category")
        flag = str(m.get("flag") or "").upper()

        if category == "SafetyCar":
            kind = "VSC" if ("VIRTUAL" in text or "VSC" in text) else "SC"
            if "DEPLOYED" in text:
                is_start = True
            elif "ENDING" in text or "IN THIS LAP" in text or "ENDED" in text:
                is_start = False
            else:
                continue  # e.g. "SAFETY CAR THROUGH THE PIT LANE"
            if lap is None:
                warnings.append(f"Race control message without a lap number ignored: {text}")
                continue
            if is_start:
                if kind == "SC" and "VSC" in open_:   # VSC turned into a full SC
                    close("VSC", lap, when)
                if kind in open_ and red_since(kind) is not None:
                    close_at_red(kind, red_since(kind))
                open_.setdefault(kind, (lap, when))
            elif kind in open_:
                close(kind, lap, when)
            else:
                warnings.append(f"'{text}' on lap {lap} has no matching start; ignored.")
        elif _red_flag_message(category, flag, text):
            if lap is None:
                warnings.append("Red flag without a lap number ignored.")
                continue
            open_.setdefault("RED", (lap, when))
        elif "EXTRA FORMATION LAP" in text and lap is not None:
            # An extra formation lap before a red flag restart is one more lap
            # that is not raced (Monza and Zandvoort 2026): the red flag
            # period runs to it, and the restart lap is the one after.
            red = next((p for p in reversed(periods) if p.kind == "RED"), None)
            if red is not None and red.end_time is not None and when is not None \
                    and when > red.end_time and red.end_lap <= lap <= red.end_lap + 1:
                red.end_lap = lap
        elif "RED" in open_ and (
                (category == "Flag" and flag == "GREEN" and m.get("scope") in (None, "Track"))
                # A restart after a red flag can come with no green flag message,
                # only "SESSION STARTED" (Suzuka 2024, red flag on lap 1).
                or (category == "SessionStatus" and ("STARTED" in text or "RESUMED" in text))):
            close("RED", lap if lap is not None else open_["RED"][0], when)

    _late_restarts(race, periods)
    for kind in ("RED", "SC", "VSC"):   # never ended
        if kind not in open_:
            continue
        red = red_since(kind) if kind != "RED" else None
        if red is not None:
            close_at_red(kind, red)
            continue
        start_lap, start_time = open_.pop(kind)   # neutralised to the flag
        periods.append(_Period(kind, start_lap, max(last_lap, start_lap), start_time, None))
    return periods, warnings


def sc_laps(race: Race, include_restart: bool = False) -> set[int]:
    """Lap numbers run under a safety car, VSC or red flag.

    Laps are counted from deploy to end message (the leader's lap count, as
    race control gives it). With ``include_restart=True`` the lap after each
    period, which starts from low tyre and brake temperatures, is included too.
    """
    laps: set[int] = set()
    for p in _neutral_periods(race)[0]:
        laps.update(range(p.start_lap, p.end_lap + 1 + (1 if include_restart else 0)))
    return laps


def neutral_laps(race: Race, driver_number: int) -> set[int]:
    """One driver's own lap numbers that ran under a safety car, VSC or red
    flag, plus the restart lap after each period.

    The same rule ``clean_laps`` uses: the leader's lap count from race
    control, and the clock (a lap that overlaps a period in time, and the
    first lap that starts after it ends), which catches lapped cars whose own
    lap numbers lag the leader's.
    """
    periods, _ = _neutral_periods(race)
    laps = sc_laps(race, include_restart=True)
    timed = [(_parse_time(lap.get("date_start")), lap) for lap in race.laps_for(driver_number)]
    for p in periods:
        if p.start_time is None:
            continue
        p_end = p.end_time if p.end_time is not None else math.inf
        restart_found = False
        for t0, lap in timed:
            if t0 is None or lap.get("lap_number") is None:
                continue
            dur = lap.get("lap_duration") or 0.0
            if t0 <= p_end and t0 + dur >= p.start_time:
                laps.add(lap["lap_number"])
            elif t0 > p_end and not restart_found:
                laps.add(lap["lap_number"])
                restart_found = True
    return laps


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------

def _median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        raise ValueError("median of nothing")
    mid = n // 2
    return ordered[mid] if n % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


def _stint_for_lap(stints: list[dict], lap: int) -> tuple[dict | None, bool]:
    """(stint, conflict) for one lap. Open-ended stints run to the next one."""
    matches = []
    starts = sorted(s["lap_start"] for s in stints if s.get("lap_start") is not None)
    for s in stints:
        start = s.get("lap_start")
        if start is None:
            continue
        end = s.get("lap_end")
        if end is None:
            later = [x for x in starts if x > start]
            end = later[0] - 1 if later else 10**6
        if start <= lap <= end:
            matches.append(s)
    if len(matches) == 1:
        return matches[0], False
    if not matches:
        return None, False
    return None, True


# --------------------------------------------------------------------------
# Intermediate stints that OpenF1 labels as slicks
# --------------------------------------------------------------------------
# Rule, set before it was run over the cached races. A stint labelled SOFT,
# MEDIUM or HARD is taken to be on intermediates (OpenF1 carried the wrong
# label; Spa 2025, laps 2-12) when all of these hold:
#   1. the same driver's stint before it is INTERMEDIATE or WET;
#   2. no pit record on the lap before it starts or on its first lap (no tyre
#      change at the label switch);
#   3. it ends at a pit stop (a pit record on its last lap) and the driver's
#      next stint is labelled dry;
#   4. its green laps (not lap 1, not under a safety car, VSC or red flag or
#      the restart lap after one, not a pit in- or out-lap), at least
#      WET_LABEL_MIN_LAPS of them, have a median more than WET_LABEL_SLOW x the
#      median of the driver's green laps on the next stint. Inters on a damp
#      track against slicks on a dry one; a slick stint after a slick stint
#      differs by a few per cent at most.
# Its laps are then INTERMEDIATE everywhere the dry tools read stints
# (``stints_for``): left out of the tyre fit as wet, and a driver who ran
# them cannot be simulated by the dry tools.
WET_LABEL_SLOW = 1.07
WET_LABEL_MIN_LAPS = 3


@dataclass(frozen=True)
class Relabel:
    driver_number: int
    stint_number: int | None
    lap_start: int
    lap_end: int
    label: str          # the compound OpenF1 gives
    ratio: float        # median green lap on the stint / on the next stint


def _relabels_for(race: Race, d: int, neutral: set[int] | None = None) -> list[Relabel]:
    """``relabels`` for one driver. ``neutral``: ``sc_laps(race, True)``, if known."""
    stints = sorted((s for s in race.stints_for(d) if s.get("lap_start") is not None),
                    key=lambda s: (s["lap_start"], s.get("stint_number") or 0))
    triples = [(b, s, a) for b, s, a in zip(stints, stints[1:], stints[2:])
               if str(s.get("compound") or "").upper() in DRY_COMPOUNDS
               and s.get("lap_end") is not None
               and str(b.get("compound") or "").upper() in ("INTERMEDIATE", "WET")
               and str(a.get("compound") or "").upper() in DRY_COMPOUNDS]
    if not triples:
        return []
    neutral = sc_laps(race, include_restart=True) if neutral is None else neutral
    pits = {p.get("lap_number") for p in race.pits_for(d)}
    times = {}
    for lap in race.laps_for(d):
        n, t = lap.get("lap_number"), lap.get("lap_duration")
        if n is not None and t and n not in times and not lap.get("is_pit_out_lap"):
            times[n] = float(t)

    def green(first: int, last: int) -> list[float]:
        return [times[n] for n in range(max(first, 2), last + 1)
                if n in times and n not in neutral and n not in pits and n - 1 not in pits]

    out: list[Relabel] = []
    for _, s, after in triples:
        start, end = s["lap_start"], s["lap_end"]
        if start - 1 in pits or start in pits or end not in pits:
            continue
        mine = green(start, end)
        theirs = green(after["lap_start"], after.get("lap_end") or race.total_laps)
        if len(mine) < WET_LABEL_MIN_LAPS or len(theirs) < WET_LABEL_MIN_LAPS:
            continue
        ratio = _median(mine) / _median(theirs)
        if ratio > WET_LABEL_SLOW:
            out.append(Relabel(d, s.get("stint_number"), start, end,
                               str(s.get("compound")).upper(), ratio))
    return out


def relabels(race: Race) -> list[Relabel]:
    """Stints taken to be intermediates that OpenF1 labels as slicks (rule
    above ``WET_LABEL_SLOW``), every driver."""
    neutral: set[int] | None = None
    out: list[Relabel] = []
    for d in sorted({s["driver_number"] for s in race.stints
                     if s.get("driver_number") is not None}):
        found = _relabels_for(race, d, neutral)
        if found and neutral is None:
            neutral = sc_laps(race, include_restart=True)
        out += found
    return out


def stints_for(race: Race, driver_number: int) -> list[dict]:
    """``race.stints_for`` with ``relabels`` applied: a stint taken to be on
    intermediates gets compound INTERMEDIATE (a copy; the race is unchanged)."""
    fixed = {(r.stint_number, r.lap_start) for r in _relabels_for(race, driver_number)}
    if not fixed:
        return race.stints_for(driver_number)
    return [dict(s, compound="INTERMEDIATE")
            if (s.get("stint_number"), s.get("lap_start")) in fixed else s
            for s in race.stints_for(driver_number)]


def clean_laps(race: Race) -> tuple[list[dict], dict[str, int]]:
    """Laps fit for the tyre model, and how many were dropped for each reason.

    Each row: driver_number, lap_number, compound, tyre_age, lap_duration,
    stint_number. ``tyre_age = tyre_age_at_start + (lap_number - lap_start)``.

    Rule-based exclusions only (see ``REASONS``); the residual outlier, compound
    and driver minimum filters happen in ``fit_tyre_model``.
    """
    excluded = {reason: 0 for reason in REASONS}
    periods, _ = _neutral_periods(race)
    total = race.total_laps

    def lap_set(kind_filter) -> set[int]:
        out: set[int] = set()
        for p in periods:
            if kind_filter(p.kind):
                out.update(range(p.start_lap, p.end_lap + 2))  # + restart lap
        return out

    red_laps = lap_set(lambda k: k == "RED")
    sc_set = lap_set(lambda k: k != "RED")
    from f1sim.weather import rain_laps  # weather imports this module
    rain = rain_laps(race)

    candidates: list[dict] = []
    drivers = sorted({lap["driver_number"] for lap in race.laps
                      if lap.get("driver_number") is not None})
    for driver in drivers:
        laps = race.laps_for(driver)
        stints = stints_for(race, driver)
        pit_in = {p["lap_number"] for p in race.pits_for(driver) if p.get("lap_number")}
        pit_out = {n + 1 for n in pit_in}
        # Stint boundaries also mark stops, in case the pit data is missing one.
        starts = sorted(s["lap_start"] for s in stints if s.get("lap_start") is not None)
        for s in stints:
            start, end = s.get("lap_start"), s.get("lap_end")
            if start is not None and start > 1:
                pit_out.add(start)
            if end is not None and any(x > end for x in starts):
                pit_in.add(end)

        # Time-based neutralisation, which also catches lapped cars whose own
        # lap count differs from the leader's.
        neutral_time: dict[int, str] = {}
        timed = [(_parse_time(lap.get("date_start")), lap) for lap in laps]
        for p in periods:
            if p.start_time is None:
                continue
            p_end = p.end_time if p.end_time is not None else math.inf
            restart_found = False
            for t0, lap in timed:
                if t0 is None:
                    continue
                dur = lap.get("lap_duration") or 0.0
                if t0 <= p_end and t0 + dur >= p.start_time:
                    neutral_time.setdefault(lap["lap_number"], p.kind)
                elif t0 > p_end and not restart_found:
                    neutral_time.setdefault(lap["lap_number"], p.kind)
                    restart_found = True

        seen: set[int] = set()
        for lap in laps:
            n = lap.get("lap_number")
            duration = lap.get("lap_duration")
            if n is None:
                excluded[NO_TIME] += 1
                continue
            if total and n > total:
                reason = AFTER_FINISH
            elif n == 1:
                reason = LAP_ONE
            elif duration is None or duration <= 0:
                reason = NO_TIME
            elif n in red_laps or neutral_time.get(n) == "RED":
                reason = RED_FLAG
            elif n in sc_set or n in neutral_time:
                reason = SAFETY_CAR
            elif n in pit_in:
                reason = PIT_IN
            elif lap.get("is_pit_out_lap") or n in pit_out:
                reason = PIT_OUT
            elif n in seen:
                reason = DUPLICATE
            else:
                reason = None
            seen.add(n)
            if reason:
                excluded[reason] += 1
                continue

            stint, conflict = _stint_for_lap(stints, n)
            if stint is None or stint.get("tyre_age_at_start") is None:
                excluded[STINT_PROBLEM] += 1
                continue
            compound = str(stint.get("compound") or "").upper()
            if compound not in DRY_COMPOUNDS:
                excluded[NOT_DRY] += 1
                continue
            if (driver, n) in rain:
                excluded[RAIN] += 1
                continue
            candidates.append({
                "driver_number": driver,
                "lap_number": n,
                "compound": compound,
                "tyre_age": stint["tyre_age_at_start"] + (n - stint["lap_start"]),
                "lap_duration": float(duration),
                "stint_number": stint.get("stint_number"),
            })

    # Coarse filter for laps far off the driver's typical pace (damage,
    # yellow flags, a spin, being lapped), before any model is fitted.
    rows: list[dict] = []
    by_driver: dict[int, list[dict]] = {}
    for row in candidates:
        by_driver.setdefault(row["driver_number"], []).append(row)
    for driver_rows in by_driver.values():
        limit = SLOW_LAP_FACTOR * _median([r["lap_duration"] for r in driver_rows])
        for row in driver_rows:
            if row["lap_duration"] > limit:
                excluded[SLOW] += 1
            else:
                rows.append(row)
    return rows, excluded


# --------------------------------------------------------------------------
# Least squares
# --------------------------------------------------------------------------

def _invert(matrix: list[list[float]]) -> list[list[float]]:
    """Gauss-Jordan inverse with partial pivoting. Raises ValueError if singular."""
    n = len(matrix)
    a = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(matrix)]
    scale = max((abs(matrix[i][i]) for i in range(n)), default=1.0) or 1.0
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-10 * scale:
            raise ValueError("the model is not identifiable from these laps")
        a[col], a[pivot] = a[pivot], a[col]
        p = a[col][col]
        a[col] = [v / p for v in a[col]]
        for r in range(n):
            if r != col and a[r][col] != 0.0:
                f = a[r][col]
                row_c = a[col]
                a[r] = [v - f * w for v, w in zip(a[r], row_c)]
    return [row[n:] for row in a]


@dataclass
class _Fit:
    params: dict            # name -> value
    stderr: dict            # name -> max(OLS, cluster-robust) standard error
    residuals: list[float]
    ssr: float
    corr: dict = field(default_factory=dict)   # compound -> correlation of deg and deg2



def _ols(rows: list[dict], ref: str, fuel_fixed: float | None, curved=()) -> _Fit:
    """Least squares of the tyre model. ``curved``: compounds that also get a
    curvature term, ("deg2", c), fitted on (age / 10)^2 (see ``_CURVE_SCALE``)."""
    drivers = sorted({r["driver_number"] for r in rows})
    compounds = [c for c in DRY_COMPOUNDS if any(r["compound"] == c for r in rows)]
    names: list = [("driver", d) for d in drivers]
    names += [("offset", c) for c in compounds if c != ref]
    names += [("deg", c) for c in compounds]
    names += [("deg2", c) for c in compounds if c in curved]
    if fuel_fixed is None:
        names.append("fuel")
    index = {name: i for i, name in enumerate(names)}
    k = len(names)

    def features(r: dict) -> list[tuple[int, float]]:
        x = [(index[("driver", r["driver_number"])], 1.0)]
        if r["compound"] != ref:
            x.append((index[("offset", r["compound"])], 1.0))
        x.append((index[("deg", r["compound"])], float(r["tyre_age"])))
        if r["compound"] in curved:
            x.append((index[("deg2", r["compound"])], r["tyre_age"] ** 2 / _CURVE_SCALE))
        if fuel_fixed is None:
            x.append((index["fuel"], -float(r["lap_number"])))
        return x

    def target(r: dict) -> float:
        y = r["lap_duration"]
        return y if fuel_fixed is None else y + fuel_fixed * r["lap_number"]

    xtx = [[0.0] * k for _ in range(k)]
    xty = [0.0] * k
    feats = [features(r) for r in rows]
    for x, r in zip(feats, rows):
        y = target(r)
        for i, xi in x:
            xty[i] += xi * y
            for j, xj in x:
                xtx[i][j] += xi * xj
    inv = _invert(xtx)
    beta = [sum(inv[i][j] * xty[j] for j in range(k)) for i in range(k)]

    residuals = [target(r) - sum(beta[i] * xi for i, xi in x) for x, r in zip(feats, rows)]
    ssr = sum(e * e for e in residuals)
    n = len(rows)
    dof = max(n - k, 1)
    sigma2 = ssr / dof

    # Cluster-robust (by driver) covariance: one driver's laps share traffic,
    # car problems and set-up, so their errors are not independent.
    scores: dict[int, list[float]] = {}
    for x, r, e in zip(feats, rows, residuals):
        s = scores.setdefault(r["driver_number"], [0.0] * k)
        for i, xi in x:
            s[i] += xi * e
    groups = len(scores)
    meat = [[0.0] * k for _ in range(k)]
    for s in scores.values():
        nz = [(i, v) for i, v in enumerate(s) if v != 0.0]
        for i, vi in nz:
            for j, vj in nz:
                meat[i][j] += vi * vj
    c = (groups / max(groups - 1, 1)) * ((n - 1) / dof)

    params, stderr = {}, {}
    for name, i in index.items():
        params[name] = beta[i]
        classic = sigma2 * inv[i][i]
        if isinstance(name, tuple) and name[0] == "driver":
            stderr[name] = math.sqrt(max(classic, 0.0))
            continue
        # Reported standard error: the larger of the classic and the
        # cluster-robust one (the i-th diagonal of c * inv @ meat @ inv).
        row = inv[i]
        robust = c * sum(row[a] * sum(meat[a][b] * row[b] for b in range(k)) for a in range(k))
        stderr[name] = math.sqrt(max(classic, robust, 0.0))
    # Correlation of each curved compound's rate and curvature (from the
    # classic covariance): the two move together, so the uncertainty of a
    # stint's wear must use it (f1sim.compare).
    corr = {}
    for c in compounds:
        if ("deg2", c) in index:
            i, j = index[("deg", c)], index[("deg2", c)]
            den = math.sqrt(max(inv[i][i] * inv[j][j], 0.0))
            corr[c] = inv[i][j] / den if den > 0 else 0.0
    return _Fit(params, stderr, residuals, ssr, corr)


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------

@dataclass
class CompoundFit:
    """Fitted numbers for one dry compound."""

    compound: str
    offset: float          # s vs the reference compound, both new (age 0)
    offset_stderr: float
    deg_per_lap: float     # s lost per lap of tyre age (the straight-line part)
    deg_stderr: float
    laps_used: int
    stints_used: int
    # Curvature: s per lap per (tyre age)^2, 0 when the compound is a straight
    # line. ``curve_fitted`` is what the data said when it was tried, even if
    # not kept (None: not tried); ``curve_note`` says why it is or is not used.
    deg2: float = 0.0
    deg2_stderr: float = 0.0
    deg_deg2_corr: float = 0.0     # correlation of the two estimates
    curve_fitted: float | None = None
    curve_fitted_stderr: float | None = None
    curve_note: str = ""

    @property
    def curved(self) -> bool:
        return self.deg2 != 0.0

    def wear(self, tyre_age: float) -> float:
        """Seconds lost to tyre age: deg x age + deg2 x age^2."""
        return self.deg_per_lap * tyre_age + self.deg2 * tyre_age * tyre_age


@dataclass
class TyreModel:
    """Tyre model for one race. See the module docstring for the formula."""

    race_name: str
    total_laps: int
    reference: str                         # compound whose offset is 0
    compounds: dict[str, CompoundFit]      # only compounds that were fitted
    driver_pace: dict[int, float]          # base lap time at lap 0, new reference tyre
    fuel_per_lap: float                    # s gained per lap (fuel burn + track)
    fuel_source: str                       # "fitted" or "assumed"
    fuel_fitted: float | None              # what the data said, even if not used
    fuel_fitted_stderr: float | None
    rmse: float                            # s, sqrt(mean squared residual)
    r_squared: float                       # vs the overall mean lap time
    r_squared_within: float                # vs each driver's own mean lap time
    laps_used: int
    laps_total: int
    excluded: dict[str, int]
    warnings: list[str] = field(default_factory=list)
    # Set only on a copy made by f1sim.weather.adjust_for_temperature: the
    # user's track temperature what-if and how much it changes wear.
    track_temp_delta: float = 0.0          # deg C vs the real race
    wear_pct_per_10c: float = 0.0          # % more degradation per 10 deg C hotter
    base: "TyreModel | None" = field(default=None, repr=False)  # the fitted model

    @property
    def adjusted(self) -> bool:
        return self.base is not None

    def unadjusted(self) -> "TyreModel":
        """The model as fitted from the race, before any assumed adjustment.
        Anything measured against real laps (pit loss, start loss) uses this."""
        return self.base if self.base is not None else self

    @property
    def offset(self) -> dict[str, float]:
        return {c: f.offset for c, f in self.compounds.items()}

    @property
    def deg_per_lap(self) -> dict[str, float]:
        return {c: f.deg_per_lap for c, f in self.compounds.items()}

    def lap_time(self, driver_number: int, compound: str, tyre_age: float,
                 lap_number: int) -> float:
        """Predicted clean-air lap time in seconds.

        Raises KeyError for a driver or compound the model was not fitted on.
        """
        compound = compound.upper()
        if driver_number not in self.driver_pace:
            raise KeyError(f"driver {driver_number} has no fitted pace in {self.race_name}")
        if compound not in self.compounds:
            fitted = ", ".join(self.compounds) or "none"
            raise KeyError(f"{compound} was not fitted for {self.race_name} (fitted: {fitted})")
        fit = self.compounds[compound]
        return (self.driver_pace[driver_number] + fit.offset
                + fit.deg_per_lap * tyre_age + fit.deg2 * tyre_age * tyre_age
                - self.fuel_per_lap * lap_number)


def _linked(rows: list[dict]) -> list[dict]:
    """The rows of the largest group of drivers and compounds linked by
    drivers who ran more than one compound (most laps; then the one with
    MEDIUM). A compound run only by drivers who ran nothing else has a pace
    that cannot be told apart from theirs (Spa 2025: HARD, run on clean laps
    only by drivers who ran nothing else), so the model could not be fitted
    with it."""
    parent: dict = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        a, b = root(("driver", r["driver_number"])), root(("compound", r["compound"]))
        if a != b:
            parent[a] = b
    groups: dict = {}
    for r in rows:
        groups.setdefault(root(("compound", r["compound"])), []).append(r)
    if len(groups) < 2:
        return rows
    return max(groups.values(), key=lambda rs: (len(rs),
                                                 any(r["compound"] == "MEDIUM" for r in rs)))


def _usable(rows: list[dict], excluded: dict[str, int],
            unlinked: set[str] | None = None) -> list[dict]:
    """Drop compounds and drivers with too little data, and compounds no
    driver links to the rest (``_linked``; added to ``unlinked`` if given),
    until stable."""
    while True:
        linked = _linked(rows)
        if len(linked) < len(rows):
            excluded[UNLINKED] += len(rows) - len(linked)
            if unlinked is not None:
                unlinked |= {r["compound"] for r in rows} - {r["compound"] for r in linked}
            rows = linked
        laps_by_compound: dict[str, list[dict]] = {}
        for r in rows:
            laps_by_compound.setdefault(r["compound"], []).append(r)
        thin = {c for c, rs in laps_by_compound.items()
                if len(rs) < MIN_COMPOUND_LAPS or len({r["tyre_age"] for r in rs}) < 2}
        laps_by_driver: dict[int, int] = {}
        for r in rows:
            if r["compound"] not in thin:
                laps_by_driver[r["driver_number"]] = laps_by_driver.get(r["driver_number"], 0) + 1
        few = {d for d, n in laps_by_driver.items() if n < MIN_DRIVER_LAPS}
        if not thin and not few:
            return rows
        kept = []
        for r in rows:
            if r["compound"] in thin:
                excluded[FEW_COMPOUND] += 1
            elif r["driver_number"] in few:
                excluded[FEW_DRIVER] += 1
            else:
                kept.append(r)
        rows = kept


def _stints(rows: list[dict]) -> int:
    return len({(r["driver_number"], r["stint_number"]) for r in rows})


def assumed_fuel_per_lap(total_laps: int) -> float:
    """About 0.03 s/kg times about 110 kg, spread over the race distance."""
    return FUEL_SECONDS_PER_KG * FUEL_KG_PER_RACE / max(total_laps, 1)


def _old_laps(rows: list[dict], compound: str) -> tuple[int, int]:
    """(clean laps, drivers) on ``compound`` at tyre age >= CURVE_OLD_AGE."""
    old = [r for r in rows if r["compound"] == compound and r["tyre_age"] >= CURVE_OLD_AGE]
    return len(old), len({r["driver_number"] for r in old})


def _cv_error(rows: list[dict], ref: str, fuel_fixed: float | None, curved) -> float | None:
    """Mean squared error on drivers left out of the fit, CURVE_FOLDS folds by
    driver (driver k of the sorted list goes to fold k mod CURVE_FOLDS).

    A left-out driver's pace is the mean of their laps minus the rest of the
    model, so the error measures the shape the model gives their laps: tyre
    age, compound and race progress. None if a fold cannot be fitted. Rows
    whose compound the training drivers did not run are left out.
    """
    drivers = sorted({r["driver_number"] for r in rows})
    if len(drivers) < CURVE_FOLDS:
        return None
    fold_of = {d: i % CURVE_FOLDS for i, d in enumerate(drivers)}
    sse, n = 0.0, 0
    for fold in range(CURVE_FOLDS):
        train = [r for r in rows if fold_of[r["driver_number"]] != fold]
        test = [r for r in rows if fold_of[r["driver_number"]] == fold]
        try:
            fit = _ols(train, ref, fuel_fixed, curved)
        except ValueError:
            return None
        p = fit.params
        fuel = p["fuel"] if fuel_fixed is None else fuel_fixed
        by_driver: dict[int, list[float]] = {}
        for r in test:
            c = r["compound"]
            if ("deg", c) not in p:
                continue
            shape = (p.get(("offset", c), 0.0) + p[("deg", c)] * r["tyre_age"]
                     + p.get(("deg2", c), 0.0) * r["tyre_age"] ** 2 / _CURVE_SCALE
                     - fuel * r["lap_number"])
            by_driver.setdefault(r["driver_number"], []).append(r["lap_duration"] - shape)
        for left in by_driver.values():
            mean = sum(left) / len(left)
            sse += sum((e - mean) ** 2 for e in left)
            n += len(left)
    return sse / n if n else None


def _choose_curves(rows: list[dict], ref: str, fuel_fixed: float | None,
                   linear: _Fit) -> tuple[_Fit, dict[str, tuple]]:
    """Apply ``CURVE_RULE``. Returns (final fit, per compound (curvature
    fitted or None, its stderr or None, note)). Curvatures are in s per
    (age)^2."""
    compounds = [c for c in DRY_COMPOUNDS if any(r["compound"] == c for r in rows)]
    info: dict[str, tuple] = {}
    eligible = []
    for c in compounds:
        laps, drivers = _old_laps(rows, c)
        if laps < CURVE_MIN_OLD_LAPS or drivers < CURVE_MIN_OLD_DRIVERS:
            info[c] = (None, None, f"too few old tyres to test a curve ({laps} clean laps at age "
                                   f">= {CURVE_OLD_AGE} from {drivers} driver(s); needs "
                                   f"{CURVE_MIN_OLD_LAPS} from {CURVE_MIN_OLD_DRIVERS})")
        else:
            eligible.append(c)
    if not eligible:
        return linear, info
    try:
        tried = _ols(rows, ref, fuel_fixed, set(eligible))
    except ValueError:
        for c in eligible:
            info[c] = (None, None, "a curve cannot be separated from the rest of the model")
        return linear, info

    def said(fit: _Fit, c: str) -> tuple[float, float]:
        return fit.params[("deg2", c)] / _CURVE_SCALE, fit.stderr[("deg2", c)] / _CURVE_SCALE

    candidates = []
    for c in eligible:
        v, se = said(tried, c)
        if se > 0 and v / se > CURVE_MIN_T:
            candidates.append(c)
            info[c] = (v, se, "")
        else:
            info[c] = (v, se, f"curvature under {CURVE_MIN_T:g} standard errors above 0")
    base_cv = _cv_error(rows, ref, fuel_fixed, ()) if candidates else None
    kept = []
    for c in candidates:
        cv = _cv_error(rows, ref, fuel_fixed, {c})
        if base_cv is None or cv is None:
            info[c] = info[c][:2] + ("the cross-validation could not be run",)
        elif cv < base_cv:
            kept.append(c)
            info[c] = info[c][:2] + (f"kept: error on left-out drivers {math.sqrt(base_cv):.3f} "
                                     f"s -> {math.sqrt(cv):.3f} s",)
        else:
            info[c] = info[c][:2] + (f"does not lower the error on left-out drivers "
                                     f"({math.sqrt(base_cv):.3f} s -> {math.sqrt(cv):.3f} s)",)
    while kept:
        final = _ols(rows, ref, fuel_fixed, set(kept))   # a subset of ``tried``: identifiable
        weak = [c for c in kept if not (said(final, c)[1] > 0
                                        and said(final, c)[0] / said(final, c)[1] > CURVE_MIN_T)]
        if fuel_fixed is None and not _fuel_ok(final.params["fuel"], final.stderr["fuel"]):
            for c in kept:
                info[c] = info[c][:2] + ("with it the race progress term is no longer "
                                         "identified",)
            return linear, info
        if not weak:
            for c in kept:
                v, se = said(final, c)
                info[c] = (v, se, info[c][2])
            return final, info
        for c in weak:
            kept.remove(c)
            info[c] = said(final, c) + (f"curvature under {CURVE_MIN_T:g} standard errors above "
                                        "0 once the other curves are in",)
    return linear, info


def _fuel_ok(value: float, stderr: float) -> bool:
    """``FUEL_RULE``."""
    return stderr > 0 and value / stderr > FUEL_MIN_T and stderr <= FUEL_MAX_STDERR \
        and value <= FUEL_MAX


# Races where OpenF1 labels tyres wrongly in a way the checks above cannot
# see (race -> why). The dry tyre model refuses them, since its answer would
# be wrong. Empty now: Spa 2025 (intermediate laps 2-12 labelled MEDIUM) was
# here until ``relabels`` found those stints from the lap times.
KNOWN_BAD_LABELS: dict[tuple[int, str], str] = {}


CURVE_OFF = "curvature off"


def fit_tyre_model(race: Race, exclude_drivers=(), curvature: bool = False) -> TyreModel:
    """Fit the tyre model for one race. Raises ValueError if nothing can be fitted.

    ``exclude_drivers``: driver numbers whose laps are left out of the fit (for
    a holdout test). Their clean laps are counted under ``HELD_OUT`` and they
    get no ``driver_pace``. ``curvature=False`` (the default): every compound
    a straight line. ``curvature=True`` tries ``CURVE_RULE`` per compound; it
    is off by default because it did not lower the green-lap holdout error
    (``python -m f1sim.tyres --curve-check``).
    """
    bad = KNOWN_BAD_LABELS.get((race.session.get("year"), race.session.get("location")))
    if bad:
        raise ValueError(f"{race.name}: {bad}")
    rows, excluded = clean_laps(race)
    held = set(exclude_drivers)
    if held:
        kept = [r for r in rows if r["driver_number"] not in held]
        excluded[HELD_OUT] += len(rows) - len(kept)
        rows = kept
    warnings = list(_neutral_periods(race)[1])
    if excluded[RAIN]:
        warnings.append(f"Rain fell during {excluded[RAIN]} lap(s) on dry tyres; they are left "
                        "out. Laps on a track still drying after the rain are kept and may look "
                        "slow.")
    before: dict[str, list[dict]] = {}
    for r in rows:
        before.setdefault(r["compound"], []).append(r)
    unlinked: set[str] = set()
    rows = _usable(rows, excluded, unlinked)
    for c, rs in before.items():
        if any(r["compound"] == c for r in rows):
            continue
        if c in unlinked:
            who = len({r["driver_number"] for r in rs})
            warnings.append(f"{c}: {len(rs)} clean lap(s) from {who} driver(s) who ran no other "
                            "fitted compound on clean laps, so its pace cannot be told apart "
                            "from theirs; not fitted.")
        else:
            warnings.append(f"{c}: only {len(rs)} clean lap(s) in {_stints(rs)} stint(s); "
                            "not fitted.")
    if not rows:
        raise ValueError(f"{race.name}: no clean dry laps to fit")

    compounds_present = [c for c in DRY_COMPOUNDS if any(r["compound"] == c for r in rows)]
    ref = "MEDIUM" if "MEDIUM" in compounds_present else max(
        compounds_present, key=lambda c: sum(r["compound"] == c for r in rows))
    total_laps = race.total_laps or max(r["lap_number"] for r in rows)
    assumed = assumed_fuel_per_lap(total_laps)

    # First fit (progress term free if the data allows), then drop residual outliers once.
    try:
        first = _ols(rows, ref, None)
    except ValueError:
        first = _ols(rows, ref, assumed)
    med = _median(first.residuals)
    mad = _median([abs(e - med) for e in first.residuals])
    limit = OUTLIER_MADS * 1.4826 * mad
    kept = [r for r, e in zip(rows, first.residuals) if abs(e - med) <= limit]
    excluded[OUTLIER] += len(rows) - len(kept)
    rows = _usable(kept, excluded)
    if not any(r["compound"] == ref for r in rows):
        raise ValueError(f"{race.name}: reference compound {ref} lost all its laps")

    # Final fit; keep the progress term only if the data really identifies it.
    fuel_fitted = fuel_se = None
    try:
        free = _ols(rows, ref, None)
        fuel_fitted, fuel_se = free.params["fuel"], free.stderr["fuel"]
    except ValueError:
        free = None
    if free is not None and _fuel_ok(fuel_fitted, fuel_se):
        fit, fuel, source = free, fuel_fitted, "fitted"
    else:
        fit, fuel, source = _ols(rows, ref, assumed), assumed, "assumed"
        seen = ("cannot be separated from tyre age at all" if free is None else
                f"not identified by the data (fitted {fuel_fitted:+.3f} +- {fuel_se:.3f} s/lap)")
        warnings.append(
            f"Race progress term {seen}; using an ASSUMED fuel effect of {assumed:.3f} s/lap "
            f"({FUEL_SECONDS_PER_KG} s/kg x {FUEL_KG_PER_RACE:g} kg / {total_laps} laps). "
            "Degradation rates depend on this assumption.")

    # Curved wear, only where the data identifies it (CURVE_RULE).
    curves: dict[str, tuple] = {}
    if curvature:
        fit, curves = _choose_curves(rows, ref, None if source == "fitted" else fuel, fit)
        if source == "fitted":
            fuel = fuel_fitted = fit.params["fuel"]
            fuel_se = fit.stderr["fuel"]
    else:
        curves = {c: (None, None, CURVE_OFF)
                  for c in DRY_COMPOUNDS}

    compounds: dict[str, CompoundFit] = {}
    for c in DRY_COMPOUNDS:
        rs = [r for r in rows if r["compound"] == c]
        if not rs:
            continue
        tried, tried_se, note = curves.get(c, (None, None, ""))
        compounds[c] = CompoundFit(
            compound=c,
            offset=fit.params.get(("offset", c), 0.0),
            offset_stderr=fit.stderr.get(("offset", c), 0.0),
            deg_per_lap=fit.params[("deg", c)],
            deg_stderr=fit.stderr[("deg", c)],
            laps_used=len(rs),
            stints_used=_stints(rs),
            deg2=fit.params.get(("deg2", c), 0.0) / _CURVE_SCALE,
            deg2_stderr=fit.stderr.get(("deg2", c), 0.0) / _CURVE_SCALE,
            deg_deg2_corr=fit.corr.get(c, 0.0),
            curve_fitted=tried,
            curve_fitted_stderr=tried_se,
            curve_note=note,
        )
    driver_pace = {k[1]: v for k, v in fit.params.items()
                   if isinstance(k, tuple) and k[0] == "driver"}

    ys = [r["lap_duration"] for r in rows]
    mean_y = sum(ys) / len(ys)
    sst = sum((y - mean_y) ** 2 for y in ys)
    driver_means: dict[int, list[float]] = {}
    for r in rows:
        driver_means.setdefault(r["driver_number"], []).append(r["lap_duration"])
    sst_within = sum((r["lap_duration"] - sum(driver_means[r["driver_number"]])
                      / len(driver_means[r["driver_number"]])) ** 2 for r in rows)
    rmse = math.sqrt(fit.ssr / len(rows))

    # Plain-English flags for anything implausible.
    for c, f in compounds.items():
        if f.curved and f.deg_per_lap < 0:
            warnings.append(f"{c} wear is curved and starts downhill ({f.deg_per_lap:+.3f} s/lap "
                            f"at age 0, bending up by {f.deg2:+.5f} s per age^2): the model has "
                            f"new {c} tyres gaining time for their first "
                            f"{-f.deg_per_lap / f.deg2 / 2:.0f} laps.")
        elif f.deg_per_lap < 0:
            warnings.append(f"{c} degradation is negative ({f.deg_per_lap:+.3f} s/lap): "
                            "implausible; wear is hidden by fuel/track gains, traffic or tyre "
                            "management.")
        elif f.deg_per_lap > 0.3:
            warnings.append(f"{c} degradation ({f.deg_per_lap:.3f} s/lap) is unusually high.")
        if f.stints_used < 2:
            warnings.append(f"{c} comes from a single stint; its numbers rest on one driver.")
        elif f.laps_used < 50:
            warnings.append(f"{c} has only {f.laps_used} clean laps; treat it as rough.")
    order = [c for c in DRY_COMPOUNDS if c in compounds]
    for softer, harder in zip(order, order[1:]):
        gap = compounds[harder].offset - compounds[softer].offset
        if gap < 0:
            warnings.append(f"{softer} is slower than {harder} when new by {-gap:.2f} s: "
                            "unexpected.")
        elif gap > 2.0:
            warnings.append(f"{softer} is {gap:.2f} s faster than {harder} when new: "
                            "larger than usual.")
    if rmse > 1.0:
        warnings.append(f"RMSE {rmse:.2f} s is high for clean laps.")

    return TyreModel(
        race_name=race.name,
        total_laps=total_laps,
        reference=ref,
        compounds=compounds,
        driver_pace=driver_pace,
        fuel_per_lap=fuel,
        fuel_source=source,
        fuel_fitted=fuel_fitted,
        fuel_fitted_stderr=fuel_se,
        rmse=rmse,
        r_squared=1 - fit.ssr / sst if sst > 0 else 0.0,
        r_squared_within=1 - fit.ssr / sst_within if sst_within > 0 else 0.0,
        laps_used=len(rows),
        laps_total=len(race.laps),
        excluded={k: v for k, v in excluded.items() if v},
        warnings=warnings,
    )


# --------------------------------------------------------------------------
# Curve check: does CURVE_RULE lower the holdout error, across races?
# --------------------------------------------------------------------------
# The adoption condition, set before the first check (README, "Tyre wear
# shape"): the curve is used only if the overall holdout error goes down. Read
# here, as in the first check's headline, as the mean green-lap holdout error
# per lap over races, with the rule vs a straight line for every compound.

SAME_CHANGE = 1e-9   # s/lap: a smaller change in holdout error counts as "same"


@dataclass
class CurveCheckRow:
    """One race: holdout mean absolute error per lap, straight line for every
    compound vs ``CURVE_RULE``, all laps and green laps."""

    name: str
    fitted: tuple[str, ...]     # compounds fitted in the full-race model
    curved: tuple[str, ...]     # of those, curved by the rule
    straight_all: float
    rule_all: float
    straight_green: float
    rule_green: float

    @property
    def change_all(self) -> float:
        return self.rule_all - self.straight_all

    @property
    def change_green(self) -> float:
        return self.rule_green - self.straight_green

    @property
    def changed(self) -> bool:
        return abs(self.change_all) > SAME_CHANGE or abs(self.change_green) > SAME_CHANGE


def curve_check_race(race: Race) -> CurveCheckRow:
    """Holdout (``sim.holdout``) with ``curvature=False`` and ``True``.
    Raises ValueError if the tyre model fails or the holdout predicts nobody."""
    from f1sim.sim import holdout
    try:
        model = fit_tyre_model(race, curvature=True)
    except ValueError as error:
        raise ValueError(f"tyre model refused or failed ({error})") from None
    out = {}
    for curvature in (False, True):
        h = holdout(race, curvature=curvature)
        if not h.rows:
            why = "; ".join(sorted({reason for _, reason in h.skipped})) or "no drivers"
            raise ValueError(f"holdout predicts nobody ({why})")
        out[curvature] = (h.stats()["mean_abs_per_lap"],
                          h.stats(green=True)["mean_abs_per_lap"])
    return CurveCheckRow(
        name=race.name,
        fitted=tuple(model.compounds),
        curved=tuple(c for c, f in model.compounds.items() if f.curved),
        straight_all=out[False][0], rule_all=out[True][0],
        straight_green=out[False][1], rule_green=out[True][1])


def _change_stats(changes: list[float]) -> dict:
    """Mean change, its standard error and their ratio; better / worse / same."""
    n = len(changes)
    mean = sum(changes) / n if n else 0.0
    se = (math.sqrt(sum((x - mean) ** 2 for x in changes) / (n - 1) / n)
          if n > 1 else 0.0)
    return {"mean": mean, "se": se, "ratio": mean / se if se > 0 else 0.0,
            "better": sum(x < -SAME_CHANGE for x in changes),
            "worse": sum(x > SAME_CHANGE for x in changes),
            "same": sum(abs(x) <= SAME_CHANGE for x in changes)}


def curve_check_summary(rows: list[CurveCheckRow]) -> dict:
    """Means over races, change stats for all and green laps, the adoption
    condition, compound fits kept curved (by compound), and the green-lap
    change split into races curved in the full fit and the other changed ones."""
    n = len(rows)
    if not n:
        return {"races": 0}

    def mean(key):
        return sum(key(r) for r in rows) / n

    out = {"races": n,
           "straight_all": mean(lambda r: r.straight_all),
           "rule_all": mean(lambda r: r.rule_all),
           "straight_green": mean(lambda r: r.straight_green),
           "rule_green": mean(lambda r: r.rule_green),
           "all": _change_stats([r.change_all for r in rows]),
           "green": _change_stats([r.change_green for r in rows])}
    out["adopt"] = out["rule_green"] < out["straight_green"]
    out["by_compound"] = {c: (sum(c in r.curved for r in rows), sum(c in r.fitted for r in rows))
                          for c in DRY_COMPOUNDS}
    out["curved_fits"] = sum(len(r.curved) for r in rows)
    out["fits"] = sum(len(r.fitted) for r in rows)
    out["curved_races"] = _change_stats([r.change_green for r in rows if r.curved])
    out["other_changed"] = _change_stats([r.change_green for r in rows
                                          if not r.curved and r.changed])
    return out


def collect_curve_check(years, client=None, progress=None
                        ) -> tuple[list[CurveCheckRow], list[str]]:
    """``curve_check_race`` on every dry race of ``years`` that ``client`` can
    load (default: the local cache only, nothing is downloaded). Races with
    more than ``weather.WET_SHARE_LIMIT`` of their laps wet are left out, as in
    the other across-races studies. Returns (rows, notes on races left out)."""
    import time
    from f1sim.history import _plain
    from f1sim.traffic import cached_client
    from f1sim.weather import WET_SHARE_LIMIT, _load_session
    client = client or cached_client()
    rows, notes = [], []
    now = time.time()
    for year in years:
        try:
            sessions = client.get("sessions", year=year, session_name="Race")
        except OpenF1Error:
            notes.append(f"{year}: season not in the cache.")
            continue
        for s in sorted(sessions, key=lambda s: str(s.get("date_start") or "")):
            name = f"{_plain(s.get('location', '?'))} {year}"
            start = _parse_time(s.get("date_start"))
            if s.get("is_cancelled") or (start is not None and start > now):
                continue
            if progress:
                progress(name)
            try:
                race = _load_session(s, client)
            except OpenF1Error:
                notes.append(f"{name}: not in the cache.")
                continue
            timed = sum(1 for lap in race.laps if lap.get("lap_duration"))
            if not timed:
                notes.append(f"{name}: no lap times.")
                continue
            _, excluded = clean_laps(race)
            wet = excluded[NOT_DRY] + excluded[RAIN]
            if wet > WET_SHARE_LIMIT * timed:
                notes.append(f"{name}: wet ({wet} of {timed} laps).")
                continue
            try:
                rows.append(curve_check_race(race))
            except ValueError as error:
                notes.append(f"{name}: {error}.")
    return rows, notes


def format_curve_check(rows: list[CurveCheckRow], notes: list[str]) -> str:
    from f1sim.history import _plain
    s = curve_check_summary(rows)
    lines = [f"Curve check: holdout error per lap, straight line for every compound vs "
             f"CURVE_RULE, {s['races']} dry races (cache only)",
             f"Rule: {CURVE_RULE}.",
             "Adoption condition, set before the first check: use the rule only if the overall "
             "holdout error goes down (here: the mean green-lap error over races)."]
    if not rows:
        lines.append("No race could be checked.")
    else:
        lines += ["",
                  f"                                   Straight line   With the rule",
                  f"Mean over {s['races']} races, all laps     "
                  f"{s['straight_all']:>9.4f} s/lap  {s['rule_all']:>9.4f} s/lap",
                  f"Mean over {s['races']} races, green laps   "
                  f"{s['straight_green']:>9.4f} s/lap  {s['rule_green']:>9.4f} s/lap",
                  ""]
        for key, label in (("all", "all laps"), ("green", "green laps")):
            c = s[key]
            lines.append(f"{label:<10}: better / worse / same {c['better']} / {c['worse']} / "
                         f"{c['same']}; mean change {c['mean']:+.5f} s/lap, standard error "
                         f"{c['se']:.5f}, ratio {c['ratio']:+.2f}")
        verdict = ("HOLDS: the rule lowers the mean green-lap holdout error" if s["adopt"]
                   else "FAILS: the rule does not lower the mean green-lap holdout error; "
                        "by the condition the curve should be off by default")
        lines.append(f"Adoption condition {verdict}.")
        by = ", ".join(f"{c} {k} of {n}" for c, (k, n) in s["by_compound"].items())
        lines.append(f"Compound fits kept curved (full-race fit): {s['curved_fits']} of "
                     f"{s['fits']} ({by}) in {sum(1 for r in rows if r.curved)} races")
        for key, label in (("curved_races", "Races curved in the full fit"),
                           ("other_changed", "Other races that changed (curve only in some "
                                             "holdout refits)")):
            c = s[key]
            lines.append(f"{label}: green better / worse / same {c['better']} / {c['worse']} / "
                         f"{c['same']}, mean change {c['mean']:+.4f} s/lap")
        changed = sorted((r for r in rows if r.changed),
                         key=lambda r: (not r.curved, r.change_green))
        lines += ["", f"Races that changed ({len(changed)}; the other "
                      f"{len(rows) - len(changed)} are the same), s/lap:",
                  "Race                     Curved in full fit  Green straight  Rule    Change"
                  "   All-laps change"]
        for r in changed:
            lines.append(f"{_plain(r.name):<24} {', '.join(r.curved) or 'none':<19} "
                         f"{r.straight_green:>14.3f}  {r.rule_green:>6.3f}  "
                         f"{r.change_green:>+7.3f}  {r.change_all:>+8.3f}")
    if notes:
        lines += ["", f"Left out ({len(notes)}):"] + [f"  {_plain(n)}" for n in notes]
    return "\n".join(lines)


def _curve_check_main(argv: list[str]) -> int:
    from f1sim.history import default_years
    if any(not a.isdigit() for a in argv):
        print("Usage: python -m f1sim.tyres --curve-check [year ...]   "
              "(default 2023 to this year, cache only)")
        return 2
    years = [int(a) for a in argv] or list(default_years())
    rows, notes = collect_curve_check(
        years, progress=lambda name: print(f"  {name}", file=sys.stderr, flush=True))
    print(format_curve_check(rows, notes))
    return 0


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def _report(model: TyreModel) -> str:
    lines = [f"Tyre model: {model.race_name}, {model.total_laps} laps",
             f"Laps used: {model.laps_used} of {model.laps_total}   "
             f"RMSE {model.rmse:.3f} s   R^2 {model.r_squared:.3f} "
             f"(within driver {model.r_squared_within:.3f})",
             "",
             f"Compound  Laps  Stints  Pace vs {model.reference} new  Degradation s/lap  "
             "Curvature s/lap^2",
             ]
    for f in model.compounds.values():
        pace = "reference" if f.compound == model.reference else \
            f"{f.offset:+.3f} +- {f.offset_stderr:.3f}"
        curve = f"{f.deg2:+.5f} +- {f.deg2_stderr:.5f}" if f.curved else "none (straight)"
        lines.append(f"{f.compound:<8}  {f.laps_used:>4}  {f.stints_used:>6}  "
                     f"{pace:<18}  {f.deg_per_lap:+.3f} +- {f.deg_stderr:.3f}   {curve}")
    lines.append("")
    if all(f.curve_note == CURVE_OFF for f in model.compounds.values()):
        lines.append("Wear shape: a straight line in tyre age for every compound. A curve is "
                     "off by default (it did not lower the green-lap holdout error); --curve "
                     "tries one per compound.")
        lines.append("")
    else:
        lines.append("Wear shape: lap time rises by degradation x age + curvature x age^2.")
        for f in model.compounds.values():
            said = ("" if f.curve_fitted is None or f.curved else
                    f"; data said {f.curve_fitted:+.5f} +- {f.curve_fitted_stderr:.5f}")
            if f.curved:
                lines.append(f"  {f.compound}: curved, {f.deg2:+.5f} +- {f.deg2_stderr:.5f} "
                             f"s/lap^2 ({f.curve_note}); at age 20 it adds "
                             f"{f.deg2 * 400:+.2f} s to the straight line")
            else:
                lines.append(f"  {f.compound}: straight line: {f.curve_note or 'not tried'}"
                             f"{said}")
        lines.append(f"  Rule: {CURVE_RULE}.")
        lines.append("")
    fuel_only = assumed_fuel_per_lap(model.total_laps)
    if model.fuel_source == "fitted":
        lines.append(f"Race progress (fuel + track): {model.fuel_per_lap:.3f} s/lap faster "
                     f"each lap, fitted (+- {model.fuel_fitted_stderr:.3f}); "
                     f"fuel alone would be about {fuel_only:.3f}")
    else:
        seen = ("" if model.fuel_fitted is None else
                f"; data said {model.fuel_fitted:+.3f} +- {model.fuel_fitted_stderr:.3f}")
        lines.append(f"Race progress (fuel + track): {model.fuel_per_lap:.3f} s/lap faster "
                     f"each lap, ASSUMED{seen}")
    lines.append("")
    lines.append("Excluded laps:")
    for reason, count in model.excluded.items():
        lines.append(f"  {count:>4}  {reason}")
    if model.warnings:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"  - {w}" for w in model.warnings)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--curve-check"]:
        return _curve_check_main(argv[1:])
    curve = "--curve" in argv
    argv = [a for a in argv if a != "--curve"]
    if len(argv) < 2 or not argv[0].isdigit():
        print("Usage: python -m f1sim.tyres <year> <place> [--curve]   e.g. 2024 Monza\n"
              "       python -m f1sim.tyres --curve-check [year ...]\n"
              "--curve tries a curved wear term per compound (off by default: it did not "
              "lower the green-lap holdout error; see the README)")
        return 2
    try:
        race = load_race(int(argv[0]), " ".join(argv[1:]))
        model = fit_tyre_model(race, curvature=curve)
    except (LookupError, OpenF1Error, ValueError) as error:
        print(error)
        return 1
    print(_report(model))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
