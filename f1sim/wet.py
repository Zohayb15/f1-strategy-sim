"""Wet races: laps on intermediate and wet tyres, and when to switch.

The dry tyre model (``f1sim.tyres``) leaves out every lap on intermediates or
wets, and every lap on slicks while rain falls, so a wet race cannot be
simulated with it. This module measures the track instead, lap by lap, from
the whole field:

    lap_time[driver, lap] = pace[driver] + condition[lap, tyre type]

Tyre type is SLICK (soft, medium and hard together), INTERMEDIATE or WET. It is
read from the stints as the dry tools read them (``tyres.stints_for``): a stint
OpenF1 labels as slicks that ``tyres.relabels`` takes to be inters counts as
INTERMEDIATE.
``condition`` is the lap time of a typical driver (the median driver's pace)
on that lap on that tyre type; ``pace`` is each driver's own offset from it.
Both are found together by alternating medians, on clean laps only (no start
lap, no pit in- or out-lap, no safety car, VSC or red flag lap). A condition
counts as measured on a lap only if at least ``MIN_CARS`` cars ran a clean lap
on that tyre type.

Where too few cars ran a tyre type on a lap, its condition is filled, in this
order, and every filled lap is labelled:

1. from the same tyre type, if it was measured within ``MAX_GAP`` laps
   (straight line between the laps either side, or the one lap nearby);
2. inters or wets from the SLICK condition on the same lap, with a straight
   line fitted on the laps where both were measured (``Relation``). Only slick
   times stand in for how wet the track is: a slick gets slower steadily as
   the track gets wetter, while an inter is fastest on a damp track and slower
   both drier and wetter, so an inter time cannot say how fast a slick would
   have been;
3. otherwise the lap cannot be simulated, and the tools say so. In particular
   the model never guesses how fast slicks would have been on a lap when
   (almost) nobody ran them.

The crossover is where the intermediate line drops below the slick line.

What-ifs are strict by default: on every lap where a what-if runs a different
tyre type from the real race, the condition must be measured, or the tools
refuse and name the laps. ``--allow-filled`` lets filled laps through, with a
warning, since a filled value can be many seconds off and then decides the
answer.

A first version (v1, chosen before any result) also estimated slicks from
inters and filled gaps of any length. Its switch check failed (0 of 10
switches sensible at Silverstone 2024: it had slicks lapping at 93 s in the
rain), so rules 1 to 3 replaced it, after seeing that result.

Not modelled: tyre age and wear inside a wet race, the slick compounds
(pooled), traffic, and anything a driver does differently in the wet beyond
one pace number. The conditions come from the race itself: hindsight.

Usage:
    from f1sim.data import load_race
    from f1sim.wet import fit_wet_model, WetSimulator

    race = load_race(2024, "Silverstone")
    sim = WetSimulator(race, fit_wet_model(race))
    sim.simulate(44, Strategy(["MEDIUM", "INTERMEDIATE", "SOFT"], [25, 38])).total_time

Command line:
    python -m f1sim.wet --find                          # wet races in 2023 to now
    python -m f1sim.wet 2024 Silverstone                # conditions and accuracy
    python -m f1sim.wet 2024 Silverstone HAM            # switch laps, earlier or later
    python -m f1sim.wet 2024 Silverstone HAM --inters -2 --slicks +1
    python -m f1sim.wet 2024 Silverstone HAM --strategy "M 24 I 38 S"
    python -m f1sim.wet 2024 Silverstone HAM --slicks -2 --allow-filled
    python -m f1sim.wet 2024 Silverstone --html silverstone.html   # page (f1sim.web_wet)
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, field

from f1sim.data import OpenF1Client, OpenF1Error, Race, load_race
from f1sim.sim import (MIN_FIRST_STINT_LAPS, RaceStart, Strategy, _ascii, _by_position,
                       _not_classified, _who, completed_laps, find_driver, race_start,
                       real_strategy, span_lap_times)
from f1sim.tyres import (DRY_COMPOUNDS, MIN_DRIVER_LAPS, _median, _neutral_periods,
                         _stint_for_lap, neutral_laps, stints_for)

SLICK = "SLICK"
INTER = "INTERMEDIATE"
WET = "WET"
GROUPS = (SLICK, INTER, WET)
WET_COMPOUNDS = (INTER, WET)

# Rules, chosen before looking at any wet race result.
MIN_CARS = 3          # clean laps on one tyre type on one lap, to call it measured
MIN_OVERLAP = 5       # laps with both tyre types measured, to fit a straight line
MIN_SPREAD = 2.0      # s: the source tyre type must vary this much over those laps
MIN_NEUTRAL_STOPS = 3  # stops under a safety car / VSC, to measure their cost
# Changed after the v1 result (see the module docstring):
MAX_GAP = 2           # laps: fill a tyre type from itself only this close
WETNESS_SOURCE = SLICK  # the only tyre type that stands in for how wet the track is
MAX_ITERATIONS = 100
TOLERANCE = 0.0005    # s: alternating medians stop when nothing moves more
SHIFT_RANGE = 5       # laps: switch-lap table runs from -5 to +5
TOP_DRIVERS = 5       # switch check: the first five finishers
SENSIBLE_LAPS = 2     # switch check: real lap within 2 laps of the model's best

# Where a lap's condition came from (WetLap.source).
MEASURED = "measured"
ESTIMATED = "estimated"     # from another tyre type on the same lap (a Relation)
INTERPOLATED = "interpolated"  # from the same tyre type on nearby laps
NEUTRAL = "neutral"          # safety car / VSC / red flag lap: the field's median time
START = "start"


def group_of(compound: str | None) -> str | None:
    """SLICK, INTERMEDIATE or WET for an OpenF1 compound; None if unknown."""
    c = str(compound or "").strip().upper()
    if c in DRY_COMPOUNDS:
        return SLICK
    if c in WET_COMPOUNDS:
        return c
    return None


def race_stints(race: Race) -> list[dict]:
    """Every driver's stints with the dry tools' relabel applied
    (``tyres.stints_for``): a stint OpenF1 labels as slicks that is taken to be
    on intermediates (Spa 2025, Kuala Lumpur 2026) is INTERMEDIATE here too.
    Use this, not ``race.stints``, wherever a tyre type is read."""
    drivers = sorted({s["driver_number"] for s in race.stints
                      if s.get("driver_number") is not None})
    return [s for d in drivers for s in stints_for(race, d)]


def wet_tyre_laps(stints: list[dict]) -> int:
    """Laps run on intermediate or wet tyres, from stint rows."""
    total = 0
    for s in stints:
        if group_of(s.get("compound")) not in WET_COMPOUNDS or s.get("lap_start") is None:
            continue
        end = s.get("lap_end") if s.get("lap_end") is not None else s["lap_start"]
        total += max(end - s["lap_start"] + 1, 0)
    return total


# --------------------------------------------------------------------------
# Finding wet races
# --------------------------------------------------------------------------

@dataclass
class WetRaceInfo:
    year: int
    location: str
    session_key: int
    drivers: int        # drivers with at least one stint on inters or wets
    wet_laps: int       # laps on inters or wets, all drivers
    compounds: list[str]
    first_lap: int
    last_lap: int


def find_wet_races(years, client: OpenF1Client | None = None, now=time.time,
                   progress=None) -> list[WetRaceInfo]:
    """Every race of ``years`` with a stint on intermediate or wet tyres.

    Downloads only the session list and each race's stints (cached). It reads
    OpenF1's labels as they are: a race is found by a stint labelled INTERMEDIATE
    or WET, and the laps counted are those labels only. ``tyres.relabels`` needs
    the laps and pit records too, so the counts of Spa 2025 and Kuala Lumpur 2026
    here are short; ``race_report`` and the page count the relabelled laps.
    """
    from f1sim.weather import _parse_time
    client = client or OpenF1Client()
    found = []
    for year in years:
        sessions = client.get("sessions", year=year, session_name="Race")
        for s in sorted(sessions, key=lambda s: str(s.get("date_start") or "")):
            if s.get("is_cancelled"):
                continue
            begin = _parse_time(s.get("date_start"))
            if begin is not None and begin > now():
                continue
            if progress:
                progress(f"{s.get('location')} {year}")
            stints = client.get("stints", session_key=s["session_key"])
            wet = [x for x in stints if group_of(x.get("compound")) in WET_COMPOUNDS
                   and x.get("lap_start") is not None]
            if not wet:
                continue
            ends = [x["lap_end"] if x.get("lap_end") is not None else x["lap_start"]
                    for x in wet]
            found.append(WetRaceInfo(
                year=year, location=str(s.get("location")), session_key=s["session_key"],
                drivers=len({x["driver_number"] for x in wet}), wet_laps=wet_tyre_laps(wet),
                compounds=sorted({str(x["compound"]).upper() for x in wet}),
                first_lap=min(x["lap_start"] for x in wet), last_lap=max(ends)))
    return found


# --------------------------------------------------------------------------
# Laps
# --------------------------------------------------------------------------

@dataclass
class _Lap:
    driver: int
    lap: int
    time: float | None
    group: str | None
    pit_in: bool
    pit_out: bool
    neutral: bool       # the driver's own safety car / VSC / red flag or restart lap
    red: bool           # a red flag lap (leader's count)


def _red_laps(race: Race) -> set[int]:
    out: set[int] = set()
    for p in _neutral_periods(race)[0]:
        if p.kind == "RED":
            out.update(range(p.start_lap, p.end_lap + 1))
    return out


def _prepare(race: Race) -> list[_Lap]:
    """Every timed or untimed lap row once per driver and lap, with its flags."""
    red = _red_laps(race)
    total = race.total_laps
    rows: list[_Lap] = []
    drivers = sorted({lap["driver_number"] for lap in race.laps
                      if lap.get("driver_number") is not None})
    for d in drivers:
        stints = stints_for(race, d)
        pit_in = {p["lap_number"] for p in race.pits_for(d) if p.get("lap_number")}
        pit_out = {n + 1 for n in pit_in}
        starts = sorted(s["lap_start"] for s in stints if s.get("lap_start") is not None)
        for s in stints:
            start, end = s.get("lap_start"), s.get("lap_end")
            if start is not None and start > 1:
                pit_out.add(start)
                pit_in.add(start - 1)
            if end is not None and any(x > end for x in starts):
                pit_in.add(end)
        near = neutral_laps(race, d)
        seen: set[int] = set()
        for lap in race.laps_for(d):
            n = lap.get("lap_number")
            if n is None or n in seen or (total and n > total):
                continue
            seen.add(n)
            dur = lap.get("lap_duration")
            stint, _ = _stint_for_lap(stints, n)
            rows.append(_Lap(
                driver=d, lap=n, time=float(dur) if dur and dur > 0 else None,
                group=group_of(stint.get("compound")) if stint else None,
                pit_in=n in pit_in, pit_out=bool(lap.get("is_pit_out_lap")) or n in pit_out,
                neutral=n in near, red=n in red))
    return rows


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------

@dataclass
class Relation:
    """Condition of tyre type ``target`` from ``source`` on the same lap:
    a + b x source, fitted by least squares on ``laps`` laps where both were
    measured (``kind`` "line"), or the median gap (``kind`` "offset", b = 1)
    when there are fewer than ``MIN_OVERLAP`` such laps, the source varies by
    less than ``MIN_SPREAD`` s over them, or the fitted slope is not positive."""

    target: str
    source: str
    a: float
    b: float
    laps: int
    kind: str

    def predict(self, source_value: float) -> float:
        return self.a + self.b * source_value

    def describe(self) -> str:
        if self.kind == "line":
            return (f"{self.target} = {self.a:+.2f} + {self.b:.3f} x {self.source} "
                    f"(straight line, {self.laps} laps with both)")
        return (f"{self.target} = {self.source} {self.a:+.2f} s (median gap, {self.laps} "
                "lap(s) with both; too few or too alike for a line)")


def _fit_relation(target: str, source: str, xs: list[float], ys: list[float]) -> Relation:
    n = len(xs)
    if n >= MIN_OVERLAP and max(xs) - min(xs) >= MIN_SPREAD:
        mx, my = sum(xs) / n, sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        if b > 0:
            return Relation(target, source, my - b * mx, b, n, "line")
    gap = _median([y - x for x, y in zip(xs, ys)])
    return Relation(target, source, gap, 1.0, n, "offset")


@dataclass
class WetModel:
    """Track condition lap by lap for each tyre type, and each driver's pace.

    ``condition[lap][group]`` is measured only (at least ``MIN_CARS`` clean
    laps); ``value`` fills the rest. ``neutral[lap]`` is the field's median
    real time on a safety car / VSC / red flag lap; ``start_value`` the start
    lap's condition for every tyre type.
    """

    race_name: str
    total_laps: int
    start: RaceStart
    driver_pace: dict[int, float]
    condition: dict[int, dict[str, float]]
    cars: dict[int, dict[str, int]]
    neutral: dict[int, float]
    start_value: float | None
    relations: dict[tuple[str, str], Relation]
    laps_used: int
    iterations: int
    warnings: list[str] = field(default_factory=list)

    @property
    def groups(self) -> list[str]:
        """Tyre types measured on at least one lap."""
        return [g for g in GROUPS if any(g in c for c in self.condition.values())]

    def value(self, lap: int, group: str) -> tuple[float, str]:
        """(condition in s, source) for a green lap, filled as the module
        docstring says. Raises ValueError when it cannot be filled."""
        here = self.condition.get(lap, {})
        if group in here:
            return here[group], MEASURED
        laps = sorted(n for n, c in self.condition.items() if group in c)
        before = [n for n in laps if lap - MAX_GAP <= n < lap]
        after = [n for n in laps if lap < n <= lap + MAX_GAP]
        if before and after:
            n0, n1 = before[-1], after[0]
            v0, v1 = self.condition[n0][group], self.condition[n1][group]
            return v0 + (v1 - v0) * (lap - n0) / (n1 - n0), INTERPOLATED
        if before or after:
            return self.condition[before[-1] if before else after[0]][group], INTERPOLATED
        key = (group, WETNESS_SOURCE)
        if group != WETNESS_SOURCE and WETNESS_SOURCE in here and key in self.relations:
            return self.relations[key].predict(here[WETNESS_SOURCE]), ESTIMATED
        if not laps:
            why = f"no lap with {group} tyres was measured in the race"
        elif group == WETNESS_SOURCE:
            why = ("too few cars ran slicks on or near this lap, and slick times are never "
                   "guessed from wetter tyres")
        elif key not in self.relations:
            why = f"no lap had both {group} and slicks measured, to link them"
        else:
            why = "too few cars ran slicks on this lap to estimate it from"
        raise ValueError(f"{self.race_name}: cannot simulate {group} on lap {lap}: {why} "
                         f"(measured = {MIN_CARS}+ cars on a clean lap)")

    def available(self, lap: int, group: str) -> bool:
        try:
            self.value(lap, group)
        except ValueError:
            return False
        return True

    def gap(self, lap: int, group: str = INTER, base: str = SLICK) -> float | None:
        """Measured ``group`` minus measured ``base`` on a lap, or None."""
        here = self.condition.get(lap, {})
        if group in here and base in here:
            return here[group] - here[base]
        return None

    def crossovers(self, group: str = INTER, base: str = SLICK) -> list[tuple[int, str]]:
        """(lap, direction) where the measured gap changes sign: "faster" on
        the first lap ``group`` beats ``base``, "slower" when it stops."""
        out, last = [], None
        for n in sorted(self.condition):
            g = self.gap(n, group, base)
            if g is None:
                continue
            sign = g < 0
            if last is not None and sign != last:
                out.append((n, "faster" if sign else "slower"))
            last = sign
        return out


def _alternate(rows: list[_Lap]) -> tuple[dict[int, float], dict[int, dict[str, float]],
                                           dict[int, dict[str, int]], int]:
    """Alternating medians: pace[d] and condition[lap][group]."""
    cells: dict[tuple[int, str], list[_Lap]] = {}
    for r in rows:
        cells.setdefault((r.lap, r.group), []).append(r)
    cells = {k: v for k, v in cells.items() if len(v) >= MIN_CARS}
    kept = [r for v in cells.values() for r in v]
    by_driver: dict[int, list[_Lap]] = {}
    for r in kept:
        by_driver.setdefault(r.driver, []).append(r)
    pace = {d: 0.0 for d in by_driver}
    cond: dict[tuple[int, str], float] = {}
    iterations = 0
    for iterations in range(1, MAX_ITERATIONS + 1):
        new_cond = {k: _median([r.time - pace[r.driver] for r in v]) for k, v in cells.items()}
        new_pace = {d: _median([r.time - new_cond[(r.lap, r.group)] for r in v])
                    for d, v in by_driver.items()}
        mid = _median(list(new_pace.values())) if new_pace else 0.0
        new_pace = {d: p - mid for d, p in new_pace.items()}
        new_cond = {k: c + mid for k, c in new_cond.items()}
        moved = max([abs(new_pace[d] - pace[d]) for d in new_pace]
                    + [abs(c - cond.get(k, math.inf)) if k in cond else math.inf
                       for k, c in new_cond.items()] + [0.0])
        pace, cond = new_pace, new_cond
        if moved < TOLERANCE:
            break
    condition: dict[int, dict[str, float]] = {}
    cars: dict[int, dict[str, int]] = {}
    for (n, g), c in cond.items():
        condition.setdefault(n, {})[g] = c
        cars.setdefault(n, {})[g] = len(cells[(n, g)])
    counts = {d: len(v) for d, v in by_driver.items()}
    pace = {d: p for d, p in pace.items() if counts[d] >= MIN_DRIVER_LAPS}
    return pace, condition, cars, iterations


def _clean(rows: list[_Lap], start: RaceStart) -> list[_Lap]:
    return [r for r in rows if r.time is not None and r.lap > start.lap and r.group
            and not (r.pit_in or r.pit_out or r.neutral)]


def fit_wet_model(race: Race, exclude_drivers=(), start: RaceStart | None = None,
                  rows: list[_Lap] | None = None) -> WetModel:
    """Measure the track condition lap by lap for each tyre type, from the
    field. ``exclude_drivers`` are left out (for a holdout test). Raises
    ValueError when there is nothing to fit."""
    start = race_start(race) if start is None else start
    rows = _prepare(race) if rows is None else rows
    held = set(exclude_drivers)
    rows = [r for r in rows if r.driver not in held]
    clean = _clean(rows, start)
    if not clean:
        raise ValueError(f"{race.name}: no clean laps to measure the track from")
    pace, condition, cars, iterations = _alternate(clean)
    if not condition:
        raise ValueError(f"{race.name}: no lap had {MIN_CARS} or more clean laps on one "
                         "tyre type")

    relations: dict[tuple[str, str], Relation] = {}
    h = WETNESS_SOURCE
    for g in GROUPS:
        both = [n for n, c in condition.items() if g in c and h in c]
        if g != h and both:
            relations[(g, h)] = _fit_relation(g, h, [condition[n][h] for n in both],
                                              [condition[n][g] for n in both])

    neutral: dict[int, float] = {}
    by_lap: dict[int, list[float]] = {}
    for r in rows:
        if r.time is not None and r.neutral and r.lap >= start.lap \
                and (r.red or not (r.pit_in or r.pit_out)):
            by_lap.setdefault(r.lap, []).append(r.time)
    for n, ts in by_lap.items():
        neutral[n] = _median(ts)

    first = [r.time - pace[r.driver] for r in rows
             if r.lap == start.lap and r.time is not None and r.driver in pace
             and not r.pit_in and not r.pit_out]
    start_value = _median(first) if first else None

    warnings = []
    used = sum(n_cars for per_lap in cars.values() for n_cars in per_lap.values())
    if iterations >= MAX_ITERATIONS:
        warnings.append(f"Alternating medians did not settle in {MAX_ITERATIONS} rounds.")
    return WetModel(race_name=race.name, total_laps=race.total_laps, start=start,
                    driver_pace=pace, condition=condition, cars=cars, neutral=neutral,
                    start_value=start_value, relations=relations, laps_used=used,
                    iterations=iterations, warnings=warnings)


# --------------------------------------------------------------------------
# Pit loss
# --------------------------------------------------------------------------

FIRST_YEAR = 2023   # OpenF1's first season


@dataclass
class BorrowedPitLoss:
    """A green pit loss BORROWED from a dry race at the same circuit in another
    year, measured there by the dry tools (``f1sim.sim.estimate_pit_loss`` on
    that race's own tyre model). Used only when the wet race has no green-flag
    stop to measure. ``skipped``: (year, reason) for nearer years tried first."""

    race_name: str
    year: int
    in_lap: float
    out_lap: float
    total: float
    stops_used: int
    spread: float
    skipped: list[tuple[int, str]] = field(default_factory=list)

    def describe(self) -> str:
        text = (f"BORROWED, not measured in this race (it has no green-flag stop): the green "
                f"pit loss of {self.race_name}, median of {self.stops_used} green stops there, "
                f"from the dry tools (f1sim.sim on that race's own tyre model): in-lap "
                f"{self.in_lap:+.2f} s, out-lap {self.out_lap:+.2f} s, total {self.total:.2f} s "
                f"(spread {self.spread:.1f} s). Pit lane time is mostly track layout, so it "
                "stands in for this race's; it is not checked against this race")
        if self.skipped:
            text += "; nearer years not usable: " + "; ".join(
                f"{y}: {why}" for y, why in self.skipped)
        return text


def _load_past_race(year: int, place: str) -> Race:
    """``load_race``, refusing a race that has not been run yet (so nothing
    empty is downloaded and cached for it)."""
    from f1sim.data import find_race
    from f1sim.weather import _parse_time
    client = OpenF1Client()
    begin = _parse_time(find_race(year, place, client).get("date_start"))
    if begin is not None and begin > time.time():
        raise LookupError(f"{place} {year} has not been run yet")
    return load_race(year, place, client)


def borrow_green_pit_loss(race: Race, years=None, loader=None) -> BorrowedPitLoss:
    """The green pit loss at the same circuit in another year, for a wet race
    with no green-flag stop. Rule (set before any result): try every other
    year from ``FIRST_YEAR`` to now, nearest first, a tie going to the earlier
    year; skip a year whose race was not run, is at another circuit, had any
    laps on inters or wets (only a dry race is used), cannot be fitted by the
    dry tyre model, has no green-flag stop, or gives 0 s or less. The first
    that works is used. Raises ValueError, naming every year tried, if none.

    ``loader(year, place)`` returns a Race (default: the cached OpenF1 data)."""
    from f1sim.sim import estimate_pit_loss
    from f1sim.tyres import fit_tyre_model
    loader = loader or _load_past_race
    own = int(race.session["year"])
    place = str(race.session["location"])
    if years is None:
        years = range(FIRST_YEAR, time.gmtime().tm_year + 1)
    skipped: list[tuple[int, str]] = []
    for year in sorted((y for y in years if y != own), key=lambda y: (abs(y - own), y)):
        try:
            other = loader(year, place)
            mine, theirs = race.session.get("circuit_key"), other.session.get("circuit_key")
            if mine is not None and theirs is not None and mine != theirs:
                raise ValueError(f"{other.name} is at a different circuit")
            wet = wet_tyre_laps(race_stints(other))
            if wet:
                raise ValueError(f"{wet} laps on inters or wets there; only a dry race is used")
            pl = estimate_pit_loss(other, fit_tyre_model(other))
            if pl.total <= 0:
                raise ValueError(f"its green pit loss is {pl.total:.2f} s, 0 or less")
        except (LookupError, OpenF1Error, ValueError) as error:
            skipped.append((year, str(error).split(": ", 1)[-1]))
            continue
        return BorrowedPitLoss(other.name, year, pl.in_lap, pl.out_lap, pl.total,
                               pl.stops_used, pl.spread, skipped)
    tried = "; ".join(f"{y}: {why}" for y, why in skipped) or "no other year to try"
    raise ValueError(f"{race.name}: no green-flag stop could be measured for the pit loss, and "
                     f"none could be borrowed from {place} in another year ({tried})")


def lazy_borrow(race: Race, years=None, loader=None):
    """A callable for ``estimate_wet_pit_loss(borrow=...)``: borrows once, on
    first call, and then returns (or raises) the same answer."""
    memo: list = []

    def borrow() -> BorrowedPitLoss:
        if not memo:
            try:
                memo.append(borrow_green_pit_loss(race, years, loader))
            except ValueError as error:
                memo.append(error)
        if isinstance(memo[0], ValueError):
            raise memo[0]
        return memo[0]
    return borrow


@dataclass
class WetPitLoss:
    """Seconds a stop adds, measured in this race against the wet model.

    Green stops: in-lap and out-lap both green. If the race has none, and a
    ``borrow`` callable is given, the green numbers are borrowed from the same
    circuit in another year (``borrowed`` says from where; ``stops_used`` and
    ``spread`` are then that race's). Under a safety car or VSC:
    measured if at least ``MIN_NEUTRAL_STOPS`` such stops and the median is
    above 0, else the green total x ``risk.MEASURED_SC_STOP_FRACTION``
    (assumed; ``neutral_rejected`` holds a measured cost of 0 s or less, which
    is not believable: a stop cannot gain time). A tyre change during a red
    flag costs nothing (the field's red flag lap time already holds the
    stoppage)."""

    in_lap: float
    out_lap: float
    total: float
    stops_used: int
    spread: float
    neutral_total: float
    neutral_stops: int
    neutral_source: str     # "measured" or "assumed"
    neutral_rejected: float | None = None
    borrowed: BorrowedPitLoss | None = None

    def green_text(self) -> str:
        """Where the green stop cost came from, in words."""
        if self.borrowed is not None:
            return "Pit loss " + self.borrowed.describe()
        return (f"Pit loss, median of {self.stops_used} green stops: in-lap {self.in_lap:+.2f} s, "
                f"out-lap {self.out_lap:+.2f} s, total {self.total:.2f} s "
                f"(spread {self.spread:.1f} s)")


def _stop_kind(lap: int, near: set[int], red: set[int]) -> str:
    if lap in red or lap + 1 in red:
        return "red"
    if lap in near or lap + 1 in near:
        return "neutral"
    return "green"


def estimate_wet_pit_loss(race: Race, model: WetModel, exclude_drivers=(),
                          rows: list[_Lap] | None = None, borrow=None) -> WetPitLoss:
    """Median in-lap and out-lap loss over the field's stops. If no green stop
    can be measured: the green loss from ``borrow()`` (see ``lazy_borrow``),
    or, without ``borrow``, ValueError."""
    from f1sim.risk import MEASURED_SC_STOP_FRACTION
    rows = _prepare(race) if rows is None else rows
    times = {(r.driver, r.lap): r.time for r in rows if r.time is not None}
    groups = {(r.driver, r.lap): r.group for r in rows}
    red = _red_laps(race)
    held = set(exclude_drivers)
    ins, outs, neutral_totals = [], [], []
    for d in sorted(model.driver_pace):
        if d in held:
            continue
        try:
            strategy = real_strategy(race, d, start=model.start)
        except ValueError:
            continue
        near = neutral_laps(race, d)
        pace = model.driver_pace[d]
        for pit in strategy.pit_laps:
            if pit <= model.start.lap or (d, pit) not in times or (d, pit + 1) not in times:
                continue
            kind = _stop_kind(pit, near, red)
            g_in, g_out = groups.get((d, pit)), groups.get((d, pit + 1))
            if kind == "green":
                cin = model.condition.get(pit, {}).get(g_in)
                cout = model.condition.get(pit + 1, {}).get(g_out)
                if cin is None or cout is None:
                    continue
                ins.append(times[(d, pit)] - pace - cin)
                outs.append(times[(d, pit + 1)] - pace - cout)
            elif kind == "neutral":
                total = 0.0
                for n, g in ((pit, g_in), (pit + 1, g_out)):
                    if n in near and n in model.neutral:
                        total += times[(d, n)] - model.neutral[n]
                    elif g is not None and g in model.condition.get(n, {}):
                        total += times[(d, n)] - pace - model.condition[n][g]
                    else:
                        break
                else:
                    neutral_totals.append(total)
    borrowed = None
    if not ins:
        if borrow is None:
            raise ValueError(f"{race.name}: no green-flag stop could be measured for the pit "
                             "loss (the command line borrows one from the same circuit in "
                             "another year)")
        borrowed = borrow()
        in_lap, out_lap = borrowed.in_lap, borrowed.out_lap
        stops, spread = borrowed.stops_used, borrowed.spread
    else:
        in_lap, out_lap = _median(ins), _median(outs)
        if in_lap + out_lap <= 0:
            raise ValueError(f"{race.name}: the measured green pit loss is "
                             f"{in_lap + out_lap:.2f} s, 0 or less, which is not believable; "
                             "cannot simulate stops")
        totals = [a + b for a, b in zip(ins, outs)]
        mid = _median(totals)
        stops, spread = len(ins), 1.4826 * _median([abs(t - mid) for t in totals])
    rejected = None
    if len(neutral_totals) >= MIN_NEUTRAL_STOPS and _median(neutral_totals) > 0:
        n_total, n_source = _median(neutral_totals), "measured"
    else:
        if len(neutral_totals) >= MIN_NEUTRAL_STOPS:
            rejected = _median(neutral_totals)
        n_total, n_source = (in_lap + out_lap) * MEASURED_SC_STOP_FRACTION, "assumed"
    return WetPitLoss(in_lap, out_lap, in_lap + out_lap, stops, spread, n_total,
                      len(neutral_totals), n_source, rejected, borrowed)


# --------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------

@dataclass
class WetLap:
    lap_number: int
    compound: str
    group: str
    lap_time: float
    kind: str      # "start", "normal", "in", "out", "out+in"
    source: str    # MEASURED, ESTIMATED, INTERPOLATED, NEUTRAL or START


@dataclass
class WetResult:
    driver_number: int
    strategy: Strategy
    n_laps: int
    total_time: float
    laps: list[WetLap]
    first_lap: int

    def count(self, source: str) -> int:
        return sum(1 for row in self.laps if row.source == source)


FILLED = (ESTIMATED, INTERPOLATED)
_PLURAL = {SLICK: "slicks", INTER: "inters", WET: "wets"}


class NotMeasuredError(ValueError):
    """A lap where the strategy's tyre differs from the real one has no
    measured condition. ``laps``: (lap, tyre type) pairs."""

    def __init__(self, message: str, laps: list[tuple[int, str]], short: str = "") -> None:
        super().__init__(message)
        self.laps = laps
        self.short = short or message


def tyre_laps(strategy: Strategy, laps: int, first_lap: int = 1) -> dict[int, str]:
    """lap -> tyre type (SLICK, INTERMEDIATE or WET) for a strategy."""
    out = {}
    for compound, first, last, _ in strategy.stints(laps, first_lap):
        for n in range(first, last + 1):
            out[n] = group_of(compound)
    return out


def tyre_changes(real: Strategy, other: Strategy, laps: int, first_lap: int = 1) -> set[int]:
    """Laps where ``other`` runs a different tyre type from ``real``."""
    a, b = tyre_laps(real, laps, first_lap), tyre_laps(other, laps, first_lap)
    return {n for n, g in b.items() if a.get(n) != g}


def filled_on(result: "WetResult", laps: set[int]) -> int:
    """How many of ``laps`` use a filled (not measured) condition."""
    return sum(1 for row in result.laps if row.lap_number in laps and row.source in FILLED)


class WetSimulator:
    """One wet race's model and pit loss; ``simulate`` is cheap."""

    def __init__(self, race: Race, model: WetModel, pit_loss: WetPitLoss | None = None,
                 exclude_drivers=(), rows: list[_Lap] | None = None, borrow=None) -> None:
        self.race = race
        self.model = model
        self.rows = _prepare(race) if rows is None else rows
        self.pit_loss = pit_loss or estimate_wet_pit_loss(race, model, exclude_drivers,
                                                          self.rows, borrow)
        self._red = _red_laps(race)
        self._near: dict[int, set[int]] = {}

    def neutral_for(self, driver_number: int) -> set[int]:
        if driver_number not in self._near:
            self._near[driver_number] = neutral_laps(self.race, driver_number)
        return self._near[driver_number]

    def simulate(self, driver_number: int, strategy: Strategy, laps: int | None = None,
                 pace: float | None = None, measured_laps=()) -> WetResult:
        """Simulate ``strategy`` from the race start lap to ``laps`` (default
        the full race). ``pace``: the driver's pace (default the fitted one).
        ``measured_laps``: green laps that must use a measured condition (the
        laps where a what-if runs a different tyre type from the real race;
        see ``tyre_changes``); if any is not measured, raises
        ``NotMeasuredError`` naming them all. Raises ValueError for a driver
        with no pace, or a lap that cannot be filled."""
        model = self.model
        n_laps = model.total_laps if laps is None else laps
        first_lap = model.start.lap
        strategy.check_laps(n_laps, first_lap)
        if pace is None:
            if driver_number not in model.driver_pace:
                raise ValueError(f"driver {driver_number} has no fitted pace in "
                                 f"{model.race_name}")
            pace = model.driver_pace[driver_number]
        near = self.neutral_for(driver_number)
        pl = self.pit_loss
        share_in = pl.in_lap / pl.total if pl.total else 0.5
        in_loss: dict[int, float] = {}
        out_loss: dict[int, float] = {}
        for pit in strategy.pit_laps:
            kind = _stop_kind(pit, near, self._red)
            total = {"green": pl.total, "neutral": pl.neutral_total, "red": 0.0}[kind]
            if kind == "green":
                in_loss[pit], out_loss[pit + 1] = pl.in_lap, pl.out_lap
            else:
                in_loss[pit], out_loss[pit + 1] = total * share_in, total * (1 - share_in)

        strict = set(measured_laps)
        missing: list[tuple[int, str]] = []
        rows: list[WetLap] = []
        total_time = 0.0
        for compound, first, last, _ in strategy.stints(n_laps, first_lap):
            group = group_of(compound)
            for n in range(first, last + 1):
                kinds = []
                if n == first_lap and model.start_value is not None:
                    t, source = pace + model.start_value, START
                    kinds.append("start" if first_lap == 1 else "restart")
                elif n in near and n in model.neutral:
                    t, source = model.neutral[n], NEUTRAL
                elif n in strict and group not in model.condition.get(n, {}):
                    missing.append((n, group))
                    continue
                else:
                    c, source = model.value(n, group)
                    t = pace + c
                if n in out_loss:
                    t += out_loss[n]
                    kinds.append("out")
                if n in in_loss:
                    t += in_loss[n]
                    kinds.append("in")
                total_time += t
                rows.append(WetLap(n, compound, group, t, "+".join(kinds) or "normal",
                                   source))
        if missing:
            short = "refused, not measured: " + "; ".join(
                f"{_PLURAL[g]} on lap(s) " + ", ".join(str(n) for n, h in missing if h == g)
                for g in GROUPS if any(h == g for _, h in missing))
            raise NotMeasuredError(self._not_measured_text(missing), missing, short)
        return WetResult(driver_number, strategy, n_laps, total_time, rows, first_lap)

    def _not_measured_text(self, missing: list[tuple[int, str]]) -> str:
        parts = []
        for group in GROUPS:
            laps = [n for n, g in missing if g == group]
            if not laps:
                continue
            cars = "; ".join(
                f"lap {n}: " + ", ".join(f"{_PLURAL[g]} {self.model.cars.get(n, {}).get(g, 0)}"
                                         for g in GROUPS
                                         if g == group or self.model.cars.get(n, {}).get(g))
                for n in laps)
            parts.append(f"{_PLURAL[group]} on lap(s) {', '.join(map(str, laps))} are not "
                         f"measured (cars on a clean lap, {cars}; {MIN_CARS} needed)")
        return (f"{self.model.race_name}: " + "; ".join(parts) + ". The tyre there differs "
                "from the real race, so a filled value would decide the answer; it is refused "
                "(--allow-filled permits it, with a warning)")


# --------------------------------------------------------------------------
# Switches: slicks to inters or wets, and back
# --------------------------------------------------------------------------

TO_WET = "to wet tyres"
TO_SLICKS = "to slicks"


def switches(strategy: Strategy) -> list[tuple[int, str]]:
    """(index into pit_laps, TO_WET or TO_SLICKS) for each stop that changes
    between slicks and inters/wets. Stops inside one kind are not switches."""
    out = []
    for k, pit in enumerate(strategy.pit_laps):
        a, b = group_of(strategy.compounds[k]), group_of(strategy.compounds[k + 1])
        if a == SLICK and b in WET_COMPOUNDS:
            out.append((k, TO_WET))
        elif a in WET_COMPOUNDS and b == SLICK:
            out.append((k, TO_SLICKS))
    return out


def shift_switches(strategy: Strategy, to_wet: int = 0, to_slicks: int = 0) -> Strategy:
    """The strategy with every switch onto inters/wets moved ``to_wet`` laps
    (negative = earlier) and every switch back to slicks moved ``to_slicks``
    laps. Raises ValueError if a shift asks for a switch the driver never
    made, or makes the pit laps out of order."""
    found = switches(strategy)
    if to_wet and not any(kind == TO_WET for _, kind in found):
        raise ValueError("this driver never switched from slicks to inters or wets; use "
                         "--strategy to give a whole strategy")
    if to_slicks and not any(kind == TO_SLICKS for _, kind in found):
        raise ValueError("this driver never switched from inters or wets back to slicks; use "
                         "--strategy to give a whole strategy")
    pits = list(strategy.pit_laps)
    for k, kind in found:
        pits[k] += to_wet if kind == TO_WET else to_slicks
    for a, b in zip(pits, pits[1:]):
        if b <= a:
            raise ValueError(f"the shift puts two stops out of order ({a} then {b}); use "
                             "--strategy to give a whole strategy")
    if pits and pits[0] < 1:
        raise ValueError(f"the shift moves a stop to lap {pits[0]}, before lap 1")
    return Strategy(strategy.compounds, pits, strategy.start_ages)


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def _real(race: Race, d: int, start: RaceStart) -> dict[int, float]:
    return span_lap_times(race, d, start)


def _compare(race: Race, sim: WetSimulator, d: int, result: WetResult, first: int,
             last: int) -> tuple[float, float, int, float]:
    """(real, simulated, green laps, green error) over laps first..last."""
    times = _real(race, d, sim.model.start)
    missing = [n for n in range(first, last + 1) if n not in times]
    if missing:
        raise ValueError(f"no lap time for lap {missing[0]}")
    near = sim.neutral_for(d)
    real = simulated = green_error = 0.0
    green = 0
    for row in result.laps:
        if first <= row.lap_number <= last:
            t = times[row.lap_number]
            real += t
            simulated += row.lap_time
            if row.lap_number not in near:
                green += 1
                green_error += row.lap_time - t
    return real, simulated, green, green_error


@dataclass
class WetReplayRow:
    driver_number: int
    acronym: str
    strategy: Strategy
    laps: int
    real_time: float
    sim_time: float
    green_laps: int
    green_error: float
    filled_laps: int    # laps whose condition was estimated or interpolated

    @property
    def error(self) -> float:
        return self.sim_time - self.real_time


@dataclass
class WetHoldoutRow:
    driver_number: int
    acronym: str
    strategy: Strategy
    first_lap: int
    last_lap: int
    pace_laps: int
    real_time: float
    predicted_time: float
    green_laps: int
    green_error: float

    @property
    def laps(self) -> int:
        return self.last_lap - self.first_lap + 1

    @property
    def error(self) -> float:
        return self.predicted_time - self.real_time

    @property
    def error_per_lap(self) -> float:
        return self.error / self.laps

    @property
    def green_error_per_lap(self) -> float:
        return self.green_error / self.green_laps if self.green_laps else 0.0


def _summary(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    absolute = [abs(v) for v in values]
    return {"n": len(values), "mean_abs": sum(absolute) / len(absolute),
            "median_abs": _median(absolute), "bias": sum(values) / len(values)}


def wet_replay(race: Race, sim: WetSimulator) -> tuple[list[WetReplayRow], list[tuple[str, str]]]:
    """Each classified driver's real strategy, simulated over the laps they
    completed, against their real time. IN-SAMPLE: the conditions were
    measured on this race, these drivers included."""
    start = sim.model.start
    rows, skipped = [], []
    for r in _by_position(race):
        d = r["driver_number"]
        who = _who(race, d)
        reason = _not_classified(race, d)
        if reason:
            skipped.append((who, reason))
            continue
        try:
            laps = completed_laps(race, d)
            strategy = real_strategy(race, d, laps, start=start)
            result = sim.simulate(d, strategy, laps=laps)
            real, simulated, green, green_error = _compare(race, sim, d, result, start.lap,
                                                           laps)
        except ValueError as error:
            skipped.append((who, str(error)))
            continue
        filled = result.count(ESTIMATED) + result.count(INTERPOLATED)
        rows.append(WetReplayRow(d, who, strategy, laps, real, simulated, green, green_error,
                                 filled))
    return rows, skipped


def wet_holdout(race: Race, rows: list[_Lap] | None = None,
                min_first_stint_laps: int = MIN_FIRST_STINT_LAPS, borrow=None
                ) -> tuple[list[WetHoldoutRow], list[tuple[str, str]]]:
    """For each classified driver who stopped: measure the conditions and pit
    loss without them, take their pace from the clean laps before their first
    stop (median of lap time minus the condition, measured laps only), and
    predict from their first in-lap to the flag. ``borrow``: as for
    ``estimate_wet_pit_loss``; a borrowed green loss is the same for every
    driver, so the holdout does not test it."""
    start = race_start(race)
    rows = _prepare(race) if rows is None else rows
    out, skipped = [], []
    for r in _by_position(race):
        d = r["driver_number"]
        who = _who(race, d)
        reason = _not_classified(race, d)
        if reason:
            skipped.append((who, reason))
            continue
        try:
            laps = completed_laps(race, d)
            strategy = real_strategy(race, d, laps, start=start)
            if not strategy.pit_laps:
                raise ValueError("no pit stop, so nothing after the first stint")
            first = strategy.pit_laps[0]
            model = fit_wet_model(race, exclude_drivers={d}, start=start, rows=rows)
            own = [row.time - model.condition[row.lap][row.group]
                   for row in _clean([x for x in rows if x.driver == d], start)
                   if row.lap < first and row.group in model.condition.get(row.lap, {})]
            if len(own) < min_first_stint_laps:
                raise ValueError(f"{len(own)} clean measured lap(s) before the first stop, "
                                 f"fewer than {min_first_stint_laps}")
            sim = WetSimulator(race, model, exclude_drivers={d}, rows=rows, borrow=borrow)
            result = sim.simulate(d, strategy, laps=laps, pace=_median(own))
            real, predicted, green, green_error = _compare(race, sim, d, result, first, laps)
        except ValueError as error:
            skipped.append((who, str(error)))
            continue
        out.append(WetHoldoutRow(d, who, strategy, first, laps, len(own), real, predicted,
                                 green, green_error))
    return out, skipped


def holdout_stats(rows: list[WetHoldoutRow], green: bool = False) -> dict:
    """n, mean_abs, median_abs, bias in s, and the same per lap (``*_per_lap``)."""
    if green:
        out = _summary([r.green_error for r in rows])
        per = _summary([r.green_error_per_lap for r in rows if r.green_laps])
    else:
        out = _summary([r.error for r in rows])
        per = _summary([r.error_per_lap for r in rows])
    out.update({f"{k}_per_lap": v for k, v in per.items() if k != "n"})
    return out


@dataclass
class SwitchCheck:
    acronym: str
    kind: str          # TO_WET or TO_SLICKS
    real_lap: int
    best_lap: int
    lost: float        # s the real lap loses to the model's best, >= 0
    filled_laps: int   # filled laps in the best plan where its tyre differs from the real
    tried: tuple[int, int]   # first and last pit lap the model could simulate

    @property
    def sensible(self) -> bool:
        return abs(self.best_lap - self.real_lap) <= SENSIBLE_LAPS

    @property
    def at_edge(self) -> bool:
        """The best lap is the earliest or latest one that could be simulated,
        so the real best may lie beyond what the model can say."""
        return self.best_lap in self.tried and self.tried[0] != self.tried[1]


def shift_table(sim: WetSimulator, d: int, strategy: Strategy, k: int, laps: int,
                span: int = SHIFT_RANGE, allow_filled: bool = False
                ) -> list[tuple[int, WetResult | str]]:
    """(pit lap, result) for stop ``k`` moved -span..+span, other stops kept.
    Moves that break the order or the race length are left out; a move the
    model cannot simulate gets the reason (a string) instead of a result.
    Strict unless ``allow_filled``: laps whose tyre type differs from
    ``strategy`` must be measured."""
    out: list[tuple[int, WetResult | str]] = []
    first_lap = sim.model.start.lap
    for shift in range(-span, span + 1):
        pits = list(strategy.pit_laps)
        pits[k] += shift
        if any(b <= a for a, b in zip(pits, pits[1:])) or pits[k] < max(first_lap, 1) \
                or pits[k] >= laps:
            continue
        try:
            other = Strategy(strategy.compounds, pits, strategy.start_ages)
            strict = () if allow_filled else tyre_changes(strategy, other, laps, first_lap)
            out.append((pits[k], sim.simulate(d, other, laps=laps, measured_laps=strict)))
        except NotMeasuredError as error:
            out.append((pits[k], error.short))
        except ValueError as error:
            out.append((pits[k], str(error).split(": ", 1)[-1]))
    return out


def switch_check(race: Race, sim: WetSimulator, top: int = TOP_DRIVERS,
                 allow_filled: bool = False
                 ) -> tuple[list[SwitchCheck], list[tuple[str, str]]]:
    """For the first ``top`` finishers, each real switch between slicks and
    inters/wets moved alone by -5..+5 laps: the model's best lap for it,
    among the moves it can simulate. Returns (checks, skipped)."""
    start = sim.model.start
    out, skipped = [], []
    finishers = [r for r in _by_position(race) if not _not_classified(race, r["driver_number"])]
    for r in finishers[:top]:
        d = r["driver_number"]
        who = _who(race, d)
        try:
            laps = completed_laps(race, d)
            strategy = real_strategy(race, d, laps, start=start)
        except ValueError as error:
            skipped.append((who, str(error)))
            continue
        for k, kind in switches(strategy):
            table = [(lap, res) for lap, res in shift_table(sim, d, strategy, k, laps,
                                                            allow_filled=allow_filled)
                     if not isinstance(res, str)]
            real = next((res for lap, res in table if lap == strategy.pit_laps[k]), None)
            if real is None:
                skipped.append((who, f"{kind} on lap {strategy.pit_laps[k]}: the real "
                                     "strategy cannot be simulated"))
                continue
            best_lap, best = min(table, key=lambda x: x[1].total_time)
            tried = (min(lap for lap, _ in table), max(lap for lap, _ in table))
            out.append(SwitchCheck(who, kind, strategy.pit_laps[k], best_lap,
                                   real.total_time - best.total_time,
                                   filled_on(best, tyre_changes(strategy, best.strategy, laps,
                                                                start.lap)), tried))
    return out, skipped


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def _require_wet(race: Race) -> None:
    if not wet_tyre_laps(race_stints(race)):
        raise ValueError(f"{race.name} has no laps on intermediate or wet tyres, so there is "
                         "nothing wet to simulate; use python -m f1sim.compare for a dry race")


def _fmt(value: float | None, spec: str = "7.2f") -> str:
    return format(value, spec) if value is not None else " " * (int(spec.split(".")[0]) - 1) + "-"


def condition_lines(model: WetModel, race: Race) -> list[str]:
    """The lap-by-lap table, from 3 laps before the first wet-tyre lap to 3
    after the last."""
    wet = [s for s in race_stints(race) if group_of(s.get("compound")) in WET_COMPOUNDS
           and s.get("lap_start") is not None]
    first = max(min(s["lap_start"] for s in wet) - 3, model.start.lap)
    last = min(max((s.get("lap_end") or s["lap_start"]) for s in wet) + 3, model.total_laps)
    lines = [f"Track condition: a typical driver's lap time on each tyre type (laps {first}-"
             f"{last}). Cars = clean laps it was measured from; ~ = filled, not measured; "
             "- = cannot be simulated.",
             "",
             "Lap   Slick s  cars   Inter s  cars     Wet s  cars   Inter-slick  Note"]
    for n in range(first, last + 1):
        if n == model.start.lap:
            lines.append(f"{n:>3}   start lap (not a condition)")
            continue
        cells = []
        for g in GROUPS:
            cars = model.cars.get(n, {}).get(g, 0)
            if g in model.condition.get(n, {}):
                cells.append(f"{model.condition[n][g]:8.2f}  {cars:>4}")
            elif g in model.groups:
                try:
                    v, _ = model.value(n, g)
                    cells.append(f"{'~' + format(v, '.2f'):>8}  {cars:>4}")
                except ValueError:
                    cells.append(f"{'-':>8}  {cars:>4}")
            else:
                cells.append(f"{'-':>8}  {cars:>4}")
        gap = model.gap(n)
        note = ""
        if n in model.neutral and not model.condition.get(n):
            note = f"neutral lap, field median {model.neutral[n]:.1f} s"
        elif gap is not None:
            note = "inters faster" if gap < 0 else ""
        gap_text = f"{gap:+11.2f}" if gap is not None else f"{'-':>11}"
        lines.append(f"{n:>3}  {cells[0]}  {cells[1]}  {cells[2]}  {gap_text}  {note}")
    return lines


def race_report(race: Race, allow_filled: bool = False, borrow=None) -> str:
    """``borrow``: see ``estimate_wet_pit_loss`` (default: ``lazy_borrow``)."""
    _require_wet(race)
    began = time.perf_counter()
    borrow = borrow or lazy_borrow(race)
    rows = _prepare(race)
    model = fit_wet_model(race, rows=rows)
    sim = WetSimulator(race, model, rows=rows, borrow=borrow)
    pl = sim.pit_loss
    lines = [f"Wet race model: {race.name}, {model.total_laps} laps, simulated "
             f"{model.start.describe()}",
             f"{wet_tyre_laps(race_stints(race))} laps on inters or wets; {model.laps_used} clean laps "
             f"in measured lap-and-tyre cells; {len(model.driver_pace)} drivers with a pace; "
             f"{model.iterations} rounds of alternating medians",
             ""]
    lines += condition_lines(model, race)
    lines.append("")
    cross = model.crossovers()
    if cross:
        lines.append("Crossover (measured laps, inters vs slicks): " + "; ".join(
            f"inters {'faster' if way == 'faster' else 'slower again'} from lap {n}"
            for n, way in cross))
    else:
        lines.append("Crossover: no lap with both inters and slicks measured changes sign.")
    for key in ((INTER, SLICK), (WET, SLICK)):
        if key in model.relations:
            lines.append("  " + model.relations[key].describe())
    lines.append(_ascii(pl.green_text()))
    lines.append("  " + neutral_stop_text(pl))
    lines += [f"  {w}" for w in model.warnings]

    rep, skipped = wet_replay(race, sim)
    width = max([len(r.strategy.label()) for r in rep] + [8])
    lines += ["",
              "Replay: each driver's real strategy. IN-SAMPLE (the conditions were measured on",
              "this race), so it checks that the pieces add up. Green leaves out each driver's",
              "safety car / VSC / red flag and restart laps. Filled = laps not measured.",
              *([f"The green pit loss is borrowed from {pl.borrowed.race_name}, not measured "
                 "here."] if pl.borrowed else []),
              "",
              f"Drv  {'Strategy':<{width}}  Laps     Real s      Sim s  Error s  Green s  Filled"]
    for r in rep:
        lines.append(f"{r.acronym:<4} {r.strategy.label():<{width}}  {r.laps:>4}  "
                     f"{r.real_time:>9.2f}  {r.sim_time:>9.2f}  {r.error:>+7.2f}  "
                     f"{r.green_error:>+7.2f}  {r.filled_laps:>6}")
    for label, values in (("All laps:  ", [r.error for r in rep]),
                          ("Green laps:", [r.green_error for r in rep])):
        s = _summary(values)
        if s["n"]:
            lines.append(f"{label} mean abs error {s['mean_abs']:.2f} s, median abs "
                         f"{s['median_abs']:.2f} s, mean signed {s['bias']:+.2f} s; "
                         f"{s['n']} drivers")
    if skipped:
        lines.append("Skipped:")
        lines += [f"  {who}: {_ascii(why)}" for who, why in skipped]

    hold, h_skipped = wet_holdout(race, rows, borrow=borrow)
    lines += ["",
              "Holdout: conditions and pit loss measured without the driver, pace from their",
              "clean laps before the first stop only, predicted from the first in-lap on.",
              *([f"The green pit loss is borrowed from {pl.borrowed.race_name} here too: the "
                 "same for every driver, not measured without them, so not tested."]
                if pl.borrowed else []),
              "",
              "Drv  From  Laps     Real s     Pred s  Error s   s/lap  Green s   s/lap"]
    for r in hold:
        lines.append(f"{r.acronym:<4} {r.first_lap:>4}  {r.laps:>4}  {r.real_time:>9.2f}  "
                     f"{r.predicted_time:>9.2f}  {r.error:>+7.2f}  {r.error_per_lap:>+6.3f}  "
                     f"{r.green_error:>+7.2f}  {r.green_error_per_lap:>+6.3f}")
    for label, green in (("All laps:  ", False), ("Green laps:", True)):
        h = holdout_stats(hold, green)
        if h["n"]:
            lines.append(f"{label} mean abs error {h['mean_abs']:.2f} s "
                         f"({h['mean_abs_per_lap']:.3f} s/lap), median abs "
                         f"{h['median_abs']:.2f} s ({h['median_abs_per_lap']:.3f} s/lap), "
                         f"mean signed {h['bias']:+.2f} s; {h['n']} drivers")
    if h_skipped:
        lines.append("Skipped:")
        lines += [f"  {who}: {_ascii(why)}" for who, why in h_skipped]

    checks, c_skipped = switch_check(race, sim, allow_filled=allow_filled)
    rule = ("filled laps allowed (--allow-filled)" if allow_filled else
            "only moves whose changed-tyre laps are all measured")
    lines += ["",
              f"Switch check: the first {TOP_DRIVERS} finishers' real switches, each moved alone "
              f"by -{SHIFT_RANGE} to +{SHIFT_RANGE} laps",
              f"({rule}). Sensible = the real lap is within {SENSIBLE_LAPS} laps of the model's "
              "best."]
    for c in checks:
        lines.append(f"  {c.acronym:<4} {c.kind:<13} real lap {c.real_lap:>3}, model's best "
                     f"{c.best_lap:>3} of {c.tried[0]}-{c.tried[1]}, real loses {c.lost:5.2f} s"
                     + (f", {c.filled_laps} filled laps in the best" if c.filled_laps else "")
                     + (", best at the edge" if c.at_edge else "")
                     + ("" if c.sensible else "  NOT sensible"))
    if checks:
        lines.append(f"  {sum(c.sensible for c in checks)} of {len(checks)} sensible; "
                     f"{sum(c.at_edge for c in checks)} with the best at the edge of what can be "
                     "simulated (the real best may lie beyond it).")
    else:
        lines.append("  No switches between slicks and inters/wets to check.")
    lines += [f"  Skipped {who}: {_ascii(why)}" for who, why in c_skipped]
    lines.append(f"({time.perf_counter() - began:.1f} s)")
    return "\n".join(lines)


def neutral_stop_text(pl: WetPitLoss) -> str:
    """How a stop under a safety car or VSC is costed, in words."""
    if pl.neutral_source == "measured":
        how = f"measured, {pl.neutral_stops} stops"
    elif pl.neutral_rejected is not None:
        how = (f"the measured {pl.neutral_rejected:+.2f} s from {pl.neutral_stops} stops is not "
               "believable (a stop cannot gain time), so the green loss x the safety car "
               "fraction measured in f1sim.risk is used")
    else:
        how = (f"fewer than {MIN_NEUTRAL_STOPS} stops, so the green loss x the safety car "
               "fraction measured in f1sim.risk")
    return (f"Stop under a safety car / VSC: {pl.neutral_total:.2f} s ({how}); under a red "
            "flag: 0 s")


def driver_report(race: Race, driver_number: int, to_wet: int = 0, to_slicks: int = 0,
                  strategy_text: str | None = None, allow_filled: bool = False,
                  borrow=None) -> str:
    """One driver: the real strategy simulated, a switch-lap table, and a
    what-if if asked. Strict unless ``allow_filled``: where the what-if runs a
    different tyre type from the real race, every lap must be measured.
    ``borrow``: see ``estimate_wet_pit_loss`` (default: ``lazy_borrow``)."""
    _require_wet(race)
    borrow = borrow or lazy_borrow(race)
    rows = _prepare(race)
    model = fit_wet_model(race, rows=rows)
    sim = WetSimulator(race, model, rows=rows, borrow=borrow)
    start = model.start
    who = _who(race, driver_number)
    laps = completed_laps(race, driver_number)
    notes: list[str] = []
    real_plan = real_strategy(race, driver_number, laps, notes, start)
    real_sim = sim.simulate(driver_number, real_plan, laps=laps)
    times = _real(race, driver_number, start)
    real_total = sum(times.get(n, 0.0) for n in range(start.lap, laps + 1))
    missing = [n for n in range(start.lap, laps + 1) if n not in times]
    lines = [f"{who} (#{driver_number}), {race.name}: {real_plan.label()}, {laps} laps, "
             f"simulated {start.describe()}",
             f"Real strategy: real {real_total:.2f} s, simulated {real_sim.total_time:.2f} s, "
             f"error {real_sim.total_time - real_total:+.2f} s"
             + (f" (no real time for lap(s) {missing})" if missing else "")]
    lines += [f"  {_ascii(n)}" for n in notes]
    if sim.pit_loss.borrowed is not None:
        lines.append(_ascii(sim.pit_loss.green_text()))
    if sim.pit_loss.neutral_rejected is not None:
        lines.append(neutral_stop_text(sim.pit_loss))

    if strategy_text is None and not to_wet and not to_slicks:
        found = switches(real_plan)
        if not found:
            lines.append("No switch between slicks and inters/wets in this strategy; give "
                         "--strategy to try one.")
        for k, kind in found:
            lines += ["", f"Switch {kind} on lap {real_plan.pit_laps[k]}, moved alone "
                      "(other stops kept). Gain = simulated real minus this; + is faster.",
                      "",
                      "Pit lap  Shift    Total s   Gain s  Filled laps"]
            for lap, res in shift_table(sim, driver_number, real_plan, k, laps,
                                        allow_filled=allow_filled):
                shift = lap - real_plan.pit_laps[k]
                if isinstance(res, str):
                    lines.append(f"{lap:>7}  {shift:>+5}  {_ascii(res)}")
                    continue
                filled = filled_on(res, tyre_changes(real_plan, res.strategy, laps,
                                                     start.lap))
                lines.append(f"{lap:>7}  {shift:>+5}  {res.total_time:>9.2f}  "
                             f"{real_sim.total_time - res.total_time:>+7.2f}  {filled:>11}")
        return "\n".join(lines)

    if strategy_text is not None:
        from f1sim.compare import parse_strategy
        first_age = real_plan.start_ages[0]
        mine = parse_strategy(strategy_text, laps=laps, first_lap=start.lap)
        mine = Strategy(mine.compounds, mine.pit_laps,
                        [first_age] + [0] * (len(mine.compounds) - 1))
    else:
        mine = shift_switches(real_plan, to_wet, to_slicks)
    mine.check_laps(laps, start.lap)
    new_tyre = tyre_changes(real_plan, mine, laps, start.lap)
    result = sim.simulate(driver_number, mine, laps=laps,
                          measured_laps=() if allow_filled else new_tyre)
    gain = real_sim.total_time - result.total_time
    filled = sorted(row.lap_number for row in result.laps
                    if row.lap_number in new_tyre and row.source in FILLED)
    changed = [a.lap_number for a, b in zip(real_sim.laps, result.laps)
               if abs(a.lap_time - b.lap_time) > 1e-9]
    measured_changed = [n for n in changed if n not in filled]
    hold, _ = wet_holdout(race, rows, borrow=borrow)
    per_lap = holdout_stats(hold).get("mean_abs_per_lap")
    lines += ["",
              f"Yours: {mine.label()}, simulated {result.total_time:.2f} s",
              f"Your strategy is {abs(gain):.2f} s {'faster' if gain >= 0 else 'slower'} than "
              f"the real one, both simulated ({len(changed)} laps differ; {len(new_tyre)} on a "
              "different tyre type)."]
    if filled:
        lines.append(f"WARNING: this result rests on {len(filled)} filled lap(s) (not measured: "
                     f"{', '.join(map(str, filled))}) where your tyre differs from the real "
                     "one. Filled values can be off by many seconds a lap; treat the answer "
                     "as a guess.")
    if per_lap is not None:
        scale = per_lap * len(measured_changed)
        text = (f"Rough scale, measured laps only: the holdout misses this race by "
                f"{per_lap:.2f} s per lap (mean abs); over {len(measured_changed)} changed "
                f"measured laps that is about {scale:.1f} s")
        if filled:
            text += f"; the {len(filled)} filled lap(s) have no error figure."
        else:
            text += (", more than the difference: too close to call." if abs(gain) < scale
                     else ".")
        lines.append(text)
    lines += ["",
              "Lap  Real tyre      Yours          Real s  Sim real   Sim yours  Source"]
    for a, b in zip(real_sim.laps, result.laps):
        t = times.get(a.lap_number)
        mark = " *" if abs(a.lap_time - b.lap_time) > 1e-9 else ""
        lines.append(f"{a.lap_number:>3}  {a.compound:<13}  {b.compound:<13} "
                     f"{_fmt(t, '8.2f')}  {a.lap_time:8.2f}  {b.lap_time:9.2f}  "
                     f"{b.source}{mark}")
    lines.append("* = lap differs from the real strategy.")
    return "\n".join(lines)


def find_report(years, client: OpenF1Client | None = None) -> str:
    races = find_wet_races(years, client, progress=lambda name: print(
        f"  {name}", file=sys.stderr))
    lines = [f"Races with laps on intermediate or wet tyres, {years[0]}-{years[-1]}: "
             f"{len(races)}", "",
             "Year  Race                  Drivers  Wet-tyre laps  Laps      Tyres"]
    for r in races:
        lines.append(f"{r.year}  {_ascii(r.location):<20}  {r.drivers:>7}  {r.wet_laps:>13}  "
                     f"{r.first_lap:>2}-{r.last_lap:<5}  {', '.join(r.compounds)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m f1sim.wet",
        description="Wet races: track condition lap by lap, accuracy, and when to switch "
                    "between slicks and inters or wets.")
    parser.add_argument("year", nargs="?", type=int)
    parser.add_argument("place", nargs="?")
    parser.add_argument("driver", nargs="?", help="acronym or car number")
    parser.add_argument("--find", action="store_true",
                        help="list the races with inters or wets, 2023 to now")
    parser.add_argument("--inters", type=int, default=0, metavar="LAPS",
                        help="move every switch onto inters/wets by LAPS (-2 = two laps "
                             "earlier, +2 = later)")
    parser.add_argument("--slicks", type=int, default=0, metavar="LAPS",
                        help="move every switch back to slicks by LAPS")
    parser.add_argument("--strategy", help="a whole strategy, e.g. 'M 24 I 38 S'")
    parser.add_argument("--allow-filled", action="store_true",
                        help="allow filled (not measured) conditions on laps where the tyre "
                             "differs from the real race; the answer can be off by many seconds")
    parser.add_argument("--html", metavar="PATH",
                        help="write one web page to try switch laps for every driver of the "
                             "race (no driver or what-if options; choose them on the page)")
    parser.add_argument("--force", action="store_true", help="let --html overwrite a file")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    try:
        if args.find:
            if args.year is not None or args.place or args.driver or args.inters \
                    or args.slicks or args.strategy or args.allow_filled or args.html:
                print("--find lists every wet race; it takes no year, place, driver or "
                      "other option.")
                return 2
            this_year = time.gmtime().tm_year
            print(find_report(list(range(2023, this_year + 1))))
            return 0
        if args.year is None or args.place is None:
            parser.print_usage()
            print("Give a year and a place, e.g. 2024 Silverstone, or --find.")
            return 2
        if (args.inters or args.slicks or args.strategy) and not args.driver:
            print("--inters, --slicks and --strategy need a driver, e.g. 2024 Silverstone HAM")
            return 2
        if args.strategy and (args.inters or args.slicks):
            print("Give either --strategy or --inters/--slicks, not both.")
            return 2
        if args.force and not args.html:
            print("--force goes with --html.")
            return 2
        if args.html:
            if args.driver or args.inters or args.slicks or args.strategy or args.allow_filled:
                print("--html writes one page for every driver of the race; it takes no "
                      "driver, --inters, --slicks, --strategy or --allow-filled (choose them "
                      "on the page).")
                return 2
            from pathlib import Path
            if Path(args.html).exists() and not args.force:
                print(f"{_ascii(args.html)} already exists; add --force to overwrite it.")
                return 1
        race = load_race(args.year, args.place)
        if args.html:
            from f1sim.web_wet import write_wet_page
            return write_wet_page(race, args.html, force=args.force)
        if args.driver is None:
            print(race_report(race, args.allow_filled))
        else:
            print(driver_report(race, find_driver(race, args.driver), args.inters,
                                args.slicks, args.strategy, args.allow_filled))
    except (LookupError, OpenF1Error, ValueError, OSError) as error:
        print(_ascii(str(error)))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
