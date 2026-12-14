"""Traffic and overtaking: where a driver would come out, not just how fast.

The rest of the simulator is one car against the clock. This module puts that
car back in the field. It has two halves.

Measure (``measure_race``, ``fit_params``), from real races:

    dirty air   how much slower a car's lap is when it starts the lap less
                than ``DIRTY_AIR_GAP`` behind the car ahead, against its own
                laps in free air (``FREE_AIR_GAP`` or more), using the tyre
                model's residuals so tyre age, fuel and driver pace are
                taken out. Only laps where the car ahead is predicted to be
                at least as fast count, so being held up is not mixed in.
    following   the gap a car that is held up keeps at the line.
    passing     every time a car starts a green lap less than
                ``ENCOUNTER_GAP`` behind another on the same lap, did it get
                by before the line? The chance is fitted against how much
                faster it was in free air (a logistic curve), pooled over
                all races, with a per-circuit shift where the circuit has
                ``MIN_CIRCUIT_PASSES`` passes or more. Optional terms
                (``PASS_FEATURES``): the tyre-age gap and a start closer
                than ``DRS_SPLIT``.
    blue flags  the time a car loses on a lap started just behind a car a
                lap down, and the time the lapped car loses letting it by.
    covers      how much more often a car directly ahead of or behind a car
                that pits makes its own next stop within ``COVER_WINDOW``
                laps than cars with no close stop (same tyre age).

All rules here were set before any result was looked at (``RULES``, and
``RULES_V2`` for the later three). Gaps come from the lap start times in
OpenF1's ``laps`` (the moment each car crosses the line), so nothing else is
downloaded.

Simulate (``GhostField``): the other cars run their real race, lap by lap,
at their real line-crossing times and real stops ("ghosts"). Your car runs a
strategy from the tyre model at its free-air pace, loses the dirty-air time
when it starts a lap close behind a car, and when it catches a car it gets by
with the measured chance, else it is held ``follow_gap`` behind it. A ghost
that catches your car is held the same way, and keeps the time it lost.
With ``blue_flags``, lapping or being lapped costs the measured time. With
``covers``, on a stop of yours the driver did not really make, the ghost
directly ahead or behind may bring its next stop forward to the next lap.
Passes and covers are random, so the race is run many times (``runs``) and
the result is a spread of finishing positions.

Usage:
    from f1sim.traffic import what_if
    w = what_if(race, fit_tyre_model(race), 16, Strategy(["MEDIUM", "HARD"], [20]))
    w.yours.most_likely_position, w.yours.positions(), w.yours.rejoin_summary()

Command line:
    python -m f1sim.traffic 2024 Monza LEC "M 20 H"   # your strategy in the field
    python -m f1sim.traffic 2024 Monza --check        # replay every driver, holdout
    python -m f1sim.traffic --measure                 # re-measure from cached races
"""

from __future__ import annotations

import argparse
import bisect
import math
import random
import sys
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Iterable, Mapping, Sequence

from f1sim.data import OpenF1Client, OpenF1Error, Race, load_race
from f1sim.sim import (MIN_FIRST_STINT_LAPS, Simulator, Strategy, _ascii, _not_classified,
                       _who, completed_laps, find_driver, race_start, real_strategy)
from f1sim.tyres import (TyreModel, _median, _parse_time, _stint_for_lap,
                         clean_laps, fit_tyre_model, neutral_laps)

# --------------------------------------------------------------------------
# Rules, set before measuring anything
# --------------------------------------------------------------------------

FREE_AIR_GAP = 3.0         # s: a lap started this far or more behind the car ahead is free air
DIRTY_AIR_GAP = 1.0        # s: a lap started closer than this is run in dirty air
ENCOUNTER_GAP = 1.0        # s: a lap started this close behind is a chance to pass
MIN_FREE_LAPS = 5          # free-air laps a driver needs for their own free-air pace
MIN_RACE_FOLLOW_LAPS = 20  # dirty-air laps a race needs to count in the dirty-air figure
MIN_CIRCUIT_PASSES = 20    # passes a circuit needs for its own passing shift
SIM_RUNS = 200             # races run per strategy (passes are random)
GAP_BINS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0)   # for the report only

# Added later (traffic v2), each set before its numbers were looked at:
DRS_SPLIT = 0.5            # s: a pass chance started closer than this is "close" (pass feature)
PASS_FEATURES_ALL = ("age", "close")   # candidate pass-chance terms beyond the pace gap
BLUE_GAP = 1.0             # s: a car a lap down (or up) this close on track at the line
MIN_RACE_BLUE_LAPS = 5     # blue-flag laps a race needs to count in the blue-flag figures
COVER_GAP = 3.0            # s: a car this close directly ahead/behind on track may cover a stop
COVER_WINDOW = 2           # a cover: the rival's next in-lap is 1 to this many laps later
COVER_AGE_EDGES = (10, 20)  # rival tyre-age bins: 0-9, 10-19, 20+ laps

RULES = (
    f"free air: the lap starts >= {FREE_AIR_GAP:g} s behind the car ahead on the same lap "
    f"(or leading); dirty air: < {DIRTY_AIR_GAP:g} s, with the car ahead predicted at least "
    f"as fast; a pass chance: a green lap started < {ENCOUNTER_GAP:g} s behind, neither car "
    f"on an in- or out-lap; own free-air pace with >= {MIN_FREE_LAPS} free-air laps; a race "
    f"counts for dirty air with >= {MIN_RACE_FOLLOW_LAPS} dirty-air laps; a circuit gets its "
    f"own passing shift with >= {MIN_CIRCUIT_PASSES} passes"
)

RULES_V2 = (
    f"pass terms: tyre-age gap (leader's age minus follower's, laps) and a close start "
    f"(< {DRS_SPLIT:g} s), each kept only if it lowers the leave-one-race-out log loss of the "
    f"pass chances; blue flags: a clean lap started < {BLUE_GAP:g} s behind a car a lap down "
    f"(leader) or < {BLUE_GAP:g} s ahead of a car a lap up that gets by in the lap (lapped), "
    f"with the same-lap car ahead >= {FREE_AIR_GAP:g} s away, minus the race's other free-air "
    f"laps; a race counts with >= {MIN_RACE_BLUE_LAPS} such laps; covers: a car directly "
    f"ahead or behind on track, same lap, < {COVER_GAP:g} s, at the start of another car's "
    f"green in-lap, not pitting itself, with a later stop: did its next in-lap come within "
    f"{COVER_WINDOW} laps? Against the same for laps with no close car pitting, by its tyre "
    f"age ({', '.join(map(str, COVER_AGE_EDGES))}); kept only if that lowers the "
    f"leave-one-race-out log loss"
)

# Switches (defaults set from the measured results; see the README, Traffic).
COVERS_DEFAULT = True
BLUE_FLAGS_DEFAULT = False      # measured, but it made --check place fewer drivers
PASS_FEATURES: tuple[str, ...] = ("age", "close")


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


# --------------------------------------------------------------------------
# Who is where: line crossings, tyres and stops per lap
# --------------------------------------------------------------------------

def lap_crossings(race: Race) -> dict[int, dict[int, float]]:
    """driver -> {lap n: POSIX time the car crossed the line to END lap n}.

    The end of lap n is the start of lap n + 1 (OpenF1 ``date_start``); the
    last lap ends at its start plus its duration. Lap 1 starts at the same
    moment for every car (lights out), so lap 1 ends where lap 2 starts.
    """
    out: dict[int, dict[int, float]] = {}
    rows: dict[int, dict[int, dict]] = {}
    for lap in race.laps:
        d, n = lap.get("driver_number"), lap.get("lap_number")
        if d is None or n is None:
            continue
        rows.setdefault(d, {}).setdefault(n, lap)
    for d, by in rows.items():
        ends: dict[int, float] = {}
        for n, lap in by.items():
            nxt = by.get(n + 1)
            end = _parse_time(nxt.get("date_start")) if nxt else None
            if end is None:
                t0, dur = _parse_time(lap.get("date_start")), lap.get("lap_duration")
                if t0 is None or not dur:
                    continue
                end = t0 + float(dur)
            ends[n] = end
        out[d] = ends
    return out


def pit_laps_of(race: Race, driver_number: int) -> tuple[set[int], set[int]]:
    """(in-laps, out-laps) from the pit rows, the stints and the out-lap flag,
    the same sources ``tyres.clean_laps`` uses."""
    stints = race.stints_for(driver_number)
    ins = {p["lap_number"] for p in race.pits_for(driver_number) if p.get("lap_number")}
    outs = {n + 1 for n in ins}
    starts = sorted(s["lap_start"] for s in stints if s.get("lap_start") is not None)
    for s in stints:
        start, end = s.get("lap_start"), s.get("lap_end")
        if start is not None and start > 1:
            outs.add(start)
            ins.add(start - 1)
        if end is not None and any(x > end for x in starts):
            ins.add(end)
    outs |= {lap["lap_number"] for lap in race.laps_for(driver_number)
             if lap.get("is_pit_out_lap") and lap.get("lap_number") is not None}
    return ins, outs


def _tyre_by_lap(race: Race, driver_number: int, laps: Iterable[int]) -> dict[int, tuple[str, int]]:
    """lap -> (compound, tyre age) from the stints; laps with no clear stint are left out."""
    stints = race.stints_for(driver_number)
    out = {}
    for n in laps:
        stint, _ = _stint_for_lap(stints, n)
        if stint is None or stint.get("tyre_age_at_start") is None:
            continue
        out[n] = (str(stint.get("compound") or "").upper(),
                  int(stint["tyre_age_at_start"]) + n - int(stint["lap_start"]))
    return out


class Field:
    """One race's line crossings, stops, tyres and free-air predictions.

    ``model`` is the tyre model (fitted on this race unless given). Its
    driver pace is fitted on every clean lap, traffic included, so each
    driver also gets a free-air shift: the mean residual of their clean laps
    started ``FREE_AIR_GAP`` or more behind the car ahead (or leading), if
    they have ``MIN_FREE_LAPS`` of them; otherwise the field's mean free-air
    residual. ``predict`` adds it. Means, not medians: the model's pace is a
    least-squares mean and the simulator adds lap times up, and lap times are
    skewed (a few slow laps), so a median would make free air look too fast.
    """

    def __init__(self, race: Race, model: TyreModel | None = None) -> None:
        self.race = race
        self.model = model if model is not None else fit_tyre_model(race)
        self.cross = lap_crossings(race)
        self.drivers = sorted(self.cross)
        self.ins: dict[int, set[int]] = {}
        self.outs: dict[int, set[int]] = {}
        self.neutral: dict[int, set[int]] = {}
        self.tyres: dict[int, dict[int, tuple[str, int]]] = {}
        for d in self.drivers:
            self.ins[d], self.outs[d] = pit_laps_of(race, d)
            self.neutral[d] = neutral_laps(race, d)
            self.tyres[d] = _tyre_by_lap(race, d, self.cross[d])
        # Line order at the end of each lap: lap -> [(time, driver)], sorted.
        self.order: dict[int, list[tuple[float, int]]] = {}
        for d, ends in self.cross.items():
            for n, t in ends.items():
                self.order.setdefault(n, []).append((t, d))
        for rows in self.order.values():
            rows.sort()
        self.clean, _ = clean_laps(race)
        self.residual: dict[tuple[int, int], float] = {}
        for row in self.clean:
            d, c = row["driver_number"], row["compound"]
            if d in self.model.driver_pace and c in self.model.compounds:
                self.residual[(d, row["lap_number"])] = row["lap_duration"] - \
                    self.model.lap_time(d, c, row["tyre_age"], row["lap_number"])
        free: dict[int, list[float]] = {}
        for (d, n), r in self.residual.items():
            gap = self.gap_ahead(d, n)
            if gap is None or gap[1] >= FREE_AIR_GAP:
                free.setdefault(d, []).append(r)
        everyone = [r for rs in free.values() for r in rs]
        self.field_shift = _mean(everyone) if everyone else 0.0
        self.free_laps = {d: len(rs) for d, rs in free.items()}
        self.shift = {d: (_mean(free[d]) if len(free.get(d, ())) >= MIN_FREE_LAPS
                          else self.field_shift) for d in self.model.driver_pace}

    def gap_ahead(self, driver_number: int, lap: int) -> tuple[int, float] | None:
        """(car ahead, seconds) at the START of ``lap``: the car on the same
        lap that crossed the line just before this one, at the end of lap - 1.
        None for the leader on that lap, or with no crossing."""
        t = self.cross.get(driver_number, {}).get(lap - 1)
        if t is None:
            return None
        ahead = None
        for t2, d2 in self.order.get(lap - 1, ()):
            if t2 >= t:
                break
            if d2 != driver_number:
                ahead = (d2, t - t2)
        return ahead

    def predict(self, driver_number: int, lap: int) -> float | None:
        """Free-air lap time for the driver's real tyre on ``lap``, or None
        (unfitted driver or compound, no tyre data)."""
        tyre = self.tyres.get(driver_number, {}).get(lap)
        m = self.model
        if tyre is None or driver_number not in m.driver_pace or tyre[0] not in m.compounds:
            return None
        return m.lap_time(driver_number, tyre[0], tyre[1], lap) + self.shift[driver_number]

    def racing(self, driver_number: int, lap: int) -> bool:
        """True if the lap is green racing for this car: lap 2 or later, not
        under a safety car / VSC / red flag (or the restart lap), not an in-
        or out-lap."""
        return (lap >= 2 and lap not in self.neutral.get(driver_number, ())
                and lap not in self.ins.get(driver_number, ())
                and lap not in self.outs.get(driver_number, ()))


# --------------------------------------------------------------------------
# Measuring one race
# --------------------------------------------------------------------------

@dataclass
class Encounter:
    """A green lap started less than ENCOUNTER_GAP behind a car on the same lap."""
    follower: int
    leader: int
    lap: int
    gap: float          # s at the start of the lap
    advantage: float    # s: leader's free-air lap minus follower's (positive: follower faster)
    passed: bool        # follower crossed the line first at the end of the lap
    age_diff: float = 0.0   # laps: leader's tyre age minus follower's (positive: follower fresher)

    def features(self, names: Sequence[str]) -> list[float]:
        """[1, advantage, then each named pass term] for the logistic fit."""
        extra = {"age": self.age_diff, "close": 1.0 if self.gap < DRS_SPLIT else 0.0}
        return [1.0, self.advantage] + [extra[n] for n in names]


@dataclass
class CoverRow:
    """A racing lap of a car that still has a stop to make (see ``measure_race``)."""
    side: str           # "ahead": the car directly behind it pitted this lap; "behind": the
                        # car directly ahead did; "none": neither close neighbour pitted
    age: int            # its tyre age on this lap
    gap: float | None   # s to the car that pitted, at the start of the lap
    covered: bool       # its next in-lap came within COVER_WINDOW laps


@dataclass
class RaceMeasure:
    """What one race says about traffic."""
    name: str
    year: int
    circuit: str
    laps: list[tuple[float | None, float, bool]]   # clean laps: (gap ahead or None, residual,
                                                   # car ahead predicted at least as fast)
    held_gaps: list[float]          # end-of-lap gaps of cars held up (see ``measure_race``)
    encounters: list[Encounter]
    blue_leader: list[float] = field(default_factory=list)   # lapping: residual minus free air
    blue_lapped: list[float] = field(default_factory=list)   # being lapped: the same
    covers: list[CoverRow] = field(default_factory=list)

    def blue(self, kind: str) -> tuple[float, int] | None:
        """(mean blue-flag loss, laps) for "leader" or "lapped", or None with
        fewer than ``MIN_RACE_BLUE_LAPS`` laps."""
        xs = self.blue_leader if kind == "leader" else self.blue_lapped
        return (_mean(xs), len(xs)) if len(xs) >= MIN_RACE_BLUE_LAPS else None

    def dirty_air(self) -> tuple[float, int, int] | None:
        """(mean residual of dirty-air laps minus mean of free-air laps,
        dirty laps, free laps), or None with too few dirty-air laps."""
        free = [r for g, r, _ in self.laps if g is None or g >= FREE_AIR_GAP]
        dirty = [r for g, r, ok in self.laps if g is not None and g < DIRTY_AIR_GAP and ok]
        if len(dirty) < MIN_RACE_FOLLOW_LAPS or not free:
            return None
        return _mean(dirty) - _mean(free), len(dirty), len(free)


def _circuit(session: dict) -> str:
    from f1sim.history import _plain
    return _plain(session.get("circuit_short_name") or session.get("location") or "?")


def measure_race(race: Race, model: TyreModel | None = None) -> RaceMeasure:
    """Measure dirty air, held-up gaps and passes in one race (see the module
    docstring). Raises ValueError if the tyre model cannot be fitted."""
    f = Field(race, model)
    laps = []
    for (d, n), r in sorted(f.residual.items()):
        gap = f.gap_ahead(d, n)
        if gap is None:
            laps.append((None, r, True))
            continue
        a, g = gap
        mine, theirs = f.predict(d, n), f.predict(a, n)
        not_slower = mine is not None and theirs is not None and theirs <= mine
        laps.append((g, r, not_slower and f.racing(a, n)))
    held, encounters = [], []
    for d in f.drivers:
        for n in sorted(f.cross[d]):
            if not f.racing(d, n) or n not in f.cross[d]:
                continue
            gap = f.gap_ahead(d, n)
            if gap is None or gap[1] >= ENCOUNTER_GAP:
                continue
            a, g = gap
            if not f.racing(a, n) or n not in f.cross.get(a, {}):
                continue
            mine, theirs = f.predict(d, n), f.predict(a, n)
            if mine is None or theirs is None:
                continue
            passed = f.cross[d][n] < f.cross[a][n]
            ages = f.tyres[d].get(n), f.tyres[a].get(n)
            age_diff = float(ages[1][1] - ages[0][1]) if ages[0] and ages[1] else 0.0
            encounters.append(Encounter(d, a, n, g, theirs - mine, passed, age_diff))
            if not passed and theirs > mine and g < DIRTY_AIR_GAP:
                held.append(f.cross[d][n] - f.cross[a][n])
    leader, lapped = _measure_blue(f)
    return RaceMeasure(race.name, int(race.session.get("year") or 0), _circuit(race.session),
                       laps, held, encounters, leader, lapped, _measure_covers(f))


def _measure_blue(f: Field) -> tuple[list[float], list[float]]:
    """Blue flags: residuals of clean laps started < ``BLUE_GAP`` behind a car
    a lap down (the leader's laps), and of clean laps started < ``BLUE_GAP``
    ahead of a car a lap up that crosses the line first at the end of the lap
    (the lapped car's laps), each minus the race's other free-air laps. The
    same-lap car ahead must be ``FREE_AIR_GAP`` or more away (or none), so
    dirty air is not mixed in; the other car must be racing on its lap."""
    crossings = sorted((t, d, n) for d, ends in f.cross.items() for n, t in ends.items())
    times = [c[0] for c in crossings]
    leader: dict[tuple[int, int], float] = {}
    lapped: dict[tuple[int, int], float] = {}
    for (d, n), r in f.residual.items():
        t = f.cross[d].get(n - 1)
        if t is None:
            continue
        gap = f.gap_ahead(d, n)
        if gap is not None and gap[1] < FREE_AIR_GAP:
            continue
        i = bisect.bisect_left(times, t)
        # The crossing just before: the car directly ahead on track.
        for j in range(i - 1, -1, -1):
            t2, d2, n2 = crossings[j]
            if t - t2 >= BLUE_GAP:
                break
            if d2 != d and n2 == n - 2 and f.racing(d2, n - 1):
                leader[(d, n)] = r
                break
        # The crossing just after: a car a lap up, starting its lap n + 1.
        for j in range(i + 1, len(crossings)):
            t2, d2, n2 = crossings[j]
            if t2 - t >= BLUE_GAP:
                break
            if d2 != d and n2 == n and f.racing(d2, n + 1) and n + 1 in f.cross[d2] \
                    and n in f.cross[d] and f.cross[d2][n + 1] < f.cross[d][n]:
                lapped[(d, n)] = r
                break
    free = [r for (d, n), r in f.residual.items()
            if (d, n) not in leader and (d, n) not in lapped
            and ((g := f.gap_ahead(d, n)) is None or g[1] >= FREE_AIR_GAP)]
    if not free:
        return [], []
    level = _mean(free)
    return [r - level for r in leader.values()], [r - level for r in lapped.values()]


def _cover_bin(age: int) -> int:
    return sum(age >= e for e in COVER_AGE_EDGES)


def _measure_covers(f: Field) -> list[CoverRow]:
    """One row per racing lap n of a car that has a later in-lap, with laps
    n to n + ``COVER_WINDOW`` all green for it: did its next in-lap come
    within ``COVER_WINDOW`` laps, and did the car directly behind ("ahead")
    or directly ahead ("behind") on the same lap, < ``COVER_GAP`` away at the
    start of lap n, make a green stop on lap n? Laps where both did are left out."""
    behind_of: dict[tuple[int, int], tuple[int, float]] = {}
    for d in f.drivers:
        for n in f.cross[d]:
            gap = f.gap_ahead(d, n)
            if gap is not None:
                behind_of[(gap[0], n)] = (d, gap[1])
    rows = []
    for d in f.drivers:
        ins = sorted(f.ins[d])
        for n in sorted(f.cross[d]):
            if not f.racing(d, n) or (n - 1) not in f.cross[d] or n not in f.tyres[d]:
                continue
            later = [s for s in ins if s > n]
            if not later or any(k in f.neutral[d] for k in range(n, n + COVER_WINDOW + 1)):
                continue
            covered = later[0] <= n + COVER_WINDOW
            sides = []
            for side, near in (("ahead", behind_of.get((d, n))), ("behind", f.gap_ahead(d, n))):
                if near is None or near[1] >= COVER_GAP:
                    continue
                x = near[0]
                if n in f.ins.get(x, ()) and n not in f.neutral.get(x, ()) \
                        and n not in f.outs.get(x, ()):
                    sides.append((side, near[1]))
            if len(sides) > 1:
                continue
            side, gap = sides[0] if sides else ("none", None)
            rows.append(CoverRow(side, f.tyres[d][n][1], gap, covered))
    return rows


# --------------------------------------------------------------------------
# Many races
# --------------------------------------------------------------------------

def _offline(url: str) -> tuple[int, bytes]:
    raise OpenF1Error(f"not in the local cache: {url}")


def cached_client() -> OpenF1Client:
    """A client that reads the cache and never downloads."""
    return OpenF1Client(fetch=_offline)


def collect_measures(years: Sequence[int], client: OpenF1Client | None = None,
                     progress: Callable[[str], None] | None = None,
                     ) -> tuple[list[RaceMeasure], list[str]]:
    """Measure every dry race of ``years`` that ``client`` can load (default:
    the local cache only, nothing is downloaded). Races with more than
    ``weather.WET_SHARE_LIMIT`` of their laps wet are left out, like the
    across-races temperature fit. Returns (measures, notes on races left out)."""
    from f1sim.history import _plain
    from f1sim.tyres import NOT_DRY, RAIN
    from f1sim.weather import WET_SHARE_LIMIT, _load_session
    client = client or cached_client()
    measures, notes = [], []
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
                measures.append(measure_race(race))
            except ValueError as error:
                notes.append(f"{name}: tyre model failed ({_ascii(str(error))}).")
    return measures, notes


def _logistic(xs: list[float], ys: list[bool], b_fixed: float | None = None,
              a0: float = 0.0, b0: float = 1.0) -> tuple[float, float, float, float]:
    """Fit P(y) = 1 / (1 + exp(-(a + b x))) by Newton's method.

    Returns (a, b, stderr of a, stderr of b). With ``b_fixed`` only a is fitted
    (its stderr given, b's 0). Raises ValueError if it does not converge (e.g.
    every y the same)."""
    if not xs or all(ys) or not any(ys):
        raise ValueError("a logistic fit needs both outcomes")
    a, b = a0, (b_fixed if b_fixed is not None else b0)
    for _ in range(100):
        ga = gb = haa = hab = hbb = 0.0
        for x, y in zip(xs, ys):
            z = max(-35.0, min(35.0, a + b * x))
            p = 1.0 / (1.0 + math.exp(-z))
            w = p * (1.0 - p)
            ga += (1.0 if y else 0.0) - p
            gb += ((1.0 if y else 0.0) - p) * x
            haa += w
            hab += w * x
            hbb += w * x * x
        if b_fixed is not None:
            step_a, step_b = ga / haa, 0.0
        else:
            det = haa * hbb - hab * hab
            if det <= 0:
                raise ValueError("the logistic fit is not identifiable")
            step_a = (hbb * ga - hab * gb) / det
            step_b = (haa * gb - hab * ga) / det
        a, b = a + step_a, b + step_b
        if abs(step_a) < 1e-9 and abs(step_b) < 1e-9:
            break
    else:
        raise ValueError("the logistic fit did not converge")
    if b_fixed is not None:
        return a, b, 1.0 / math.sqrt(haa), 0.0
    det = haa * hbb - hab * hab
    return a, b, math.sqrt(hbb / det), math.sqrt(haa / det)


def _solve(m: list[list[float]], v: list[float]) -> list[float]:
    """Solve m x = v by Gaussian elimination with partial pivoting."""
    k = len(v)
    a = [row[:] + [v[i]] for i, row in enumerate(m)]
    for c in range(k):
        p = max(range(c, k), key=lambda r: abs(a[r][c]))
        if abs(a[p][c]) < 1e-12:
            raise ValueError("the logistic fit is not identifiable")
        a[c], a[p] = a[p], a[c]
        for r in range(k):
            if r != c:
                f = a[r][c] / a[c][c]
                if f:
                    for j in range(c, k + 1):
                        a[r][j] -= f * a[c][j]
    return [a[i][k] / a[i][i] for i in range(k)]


def _fit_logit(xs: Sequence[Sequence[float]], ys: Sequence[bool],
               offsets: Sequence[float] | None = None,
               start: Sequence[float] | None = None) -> tuple[list[float], list[float]]:
    """Fit P(y) = 1 / (1 + exp(-(offset + sum c_j x_j))) by Newton's method.

    Returns (coefficients, standard errors). Raises ValueError if it cannot
    be fitted (e.g. every y the same)."""
    if not xs or all(ys) or not any(ys):
        raise ValueError("a logistic fit needs both outcomes")
    k = len(xs[0])
    c = list(start) if start is not None else [0.0] * k
    offsets = offsets or [0.0] * len(xs)
    for _ in range(100):
        g = [0.0] * k
        h = [[0.0] * k for _ in range(k)]
        for x, y, o in zip(xs, ys, offsets):
            z = max(-35.0, min(35.0, o + sum(ci * xi for ci, xi in zip(c, x))))
            p = 1.0 / (1.0 + math.exp(-z))
            w, r = p * (1.0 - p), (1.0 if y else 0.0) - p
            for i in range(k):
                g[i] += r * x[i]
                wx = w * x[i]
                hi = h[i]
                for j in range(i, k):
                    hi[j] += wx * x[j]
        for i in range(k):
            for j in range(i):
                h[i][j] = h[j][i]
        step = _solve(h, g)
        c = [ci + s for ci, s in zip(c, step)]
        if max(abs(s) for s in step) < 1e-9:
            break
    else:
        raise ValueError("the logistic fit did not converge")
    errs = []
    for i in range(k):
        unit = [1.0 if j == i else 0.0 for j in range(k)]
        errs.append(math.sqrt(max(0.0, _solve(h, unit)[i])))
    return c, errs


def _log_loss(p: float, y: bool) -> float:
    p = min(1 - 1e-12, max(1e-12, p))
    return -math.log(p if y else 1.0 - p)


# --------------------------------------------------------------------------
# The measured numbers
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CircuitPassing:
    """One circuit's passing shift, fitted with the pooled slope."""
    a: float               # logistic intercept at this circuit
    a_stderr: float
    passes: int
    chances: int
    races: int


@dataclass(frozen=True)
class TrafficParams:
    """Dirty air, following gap, passing, blue flags and covers, measured over many races.

    The chance of getting by on a lap started less than ``ENCOUNTER_GAP``
    behind is 1 / (1 + exp(-(a + b x + c t + d k))), x = how much faster the
    car is in free air, s/lap; t = the leader's tyre age minus the follower's,
    laps; k = 1 if the lap started less than ``DRS_SPLIT`` behind. ``a`` is
    the circuit's own (``circuits``) when it has ``MIN_CIRCUIT_PASSES`` passes
    or more, else the pooled ``pass_a``. ``c`` (``pass_age``) and ``d``
    (``pass_close``) are 0 unless those terms were fitted (``PASS_FEATURES``).

    ``blue_leader``: s a car loses on a lap started just behind a car a lap
    down; ``blue_lapped``: s the lapped car loses letting it by.
    ``cover_ahead`` / ``cover_behind``: per tyre-age bin (``COVER_AGE_EDGES``),
    the chance that a car directly ahead of / behind a car that pits brings
    its own next stop forward to the next lap (see ``fit_covers``).
    """

    dirty_loss: float      # s per lap started < DIRTY_AIR_GAP behind (mean over races)
    dirty_stderr: float    # standard error of that mean, across races
    dirty_races: int
    follow_gap: float      # s: median end-of-lap gap of a held-up car
    held_laps: int
    pass_a: float
    pass_a_stderr: float
    pass_b: float          # per s/lap of free-air advantage
    pass_b_stderr: float
    chances: int
    passes: int
    races: int
    years: str             # e.g. "2023-2026"
    circuits: Mapping[str, CircuitPassing] = field(default_factory=dict)
    pass_age: float = 0.0          # per lap of tyre-age gap (leader's minus follower's)
    pass_age_stderr: float = 0.0
    pass_close: float = 0.0        # for a lap started < DRS_SPLIT behind
    pass_close_stderr: float = 0.0
    blue_leader: float = 0.0       # s/lap
    blue_leader_stderr: float = 0.0
    blue_leader_laps: int = 0
    blue_lapped: float = 0.0       # s/lap
    blue_lapped_stderr: float = 0.0
    blue_lapped_laps: int = 0
    blue_races: int = 0            # races with enough laps (the fewer of the two kinds)
    cover_ahead: tuple[float, ...] = ()
    cover_behind: tuple[float, ...] = ()
    cover_events: int = 0          # stops with a close car ahead or behind

    def intercept(self, circuit: str | None) -> tuple[float, str]:
        """(a, where it came from) for ``circuit``."""
        own = self.circuits.get(circuit or "")
        if own is not None and own.passes >= MIN_CIRCUIT_PASSES:
            return own.a, (f"{circuit}: {own.passes} passes in {own.chances} chances, "
                           f"{own.races} race(s)")
        if own is not None:
            why = f"{circuit} has {own.passes} passes, under {MIN_CIRCUIT_PASSES}"
            if own.chances and self.chances:
                rate, pooled = own.passes / own.chances, self.passes / self.chances
                why += (f", in {own.chances} chances: {100 * rate:.1f} % against "
                        f"{100 * pooled:.1f} % at all circuits")
                if rate < pooled / 2:
                    why += "; passing here is much harder than this, so treat any pass as unlikely"
        else:
            why = f"no measured races at {circuit}" if circuit else "no circuit given"
        return self.pass_a, f"all circuits ({why})"

    def pass_chance(self, advantage: float, circuit: str | None = None,
                    age_diff: float = 0.0, close: bool = False) -> float:
        a = self.intercept(circuit)[0]
        z = a + self.pass_b * advantage + self.pass_age * age_diff + \
            (self.pass_close if close else 0.0)
        z = max(-35.0, min(35.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def even_odds(self, circuit: str | None = None) -> float:
        """Free-air advantage, s/lap, that gives a 50 % chance per lap (same
        tyre age, not a close start)."""
        return -self.intercept(circuit)[0] / self.pass_b

    def cover_chance(self, side: str, age: int) -> float:
        """Chance that the car directly ``side`` ("ahead" or "behind") of a car
        that pits on a green lap brings its next stop forward to the next lap."""
        rates = self.cover_ahead if side == "ahead" else self.cover_behind
        i = _cover_bin(age)
        return rates[i] if i < len(rates) else 0.0


def _fit_passing(groups: Sequence[tuple[str, Sequence[Encounter]]],
                 features: Sequence[str]) -> tuple[list[float], list[float],
                                                   dict[str, CircuitPassing]]:
    """Pooled pass-chance coefficients [a, b, *features] (and standard
    errors), then each circuit's intercept with the other terms held."""
    enc = [e for _, es in groups for e in es]
    xs = [e.features(features) for e in enc]
    coef, errs = _fit_logit(xs, [e.passed for e in enc])
    circuits = {}
    for circuit in sorted({c for c, _ in groups}):
        es = [e for c, group in groups if c == circuit for e in group]
        races = sum(1 for c, _ in groups if c == circuit)
        offsets = [sum(ci * xi for ci, xi in zip(coef[1:], e.features(features)[1:]))
                   for e in es]
        try:
            (ac,), (sac,) = _fit_logit([[1.0]] * len(es), [e.passed for e in es], offsets,
                                       start=[coef[0]])
        except ValueError:
            continue
        circuits[circuit] = CircuitPassing(ac, sac, sum(e.passed for e in es), len(es), races)
    return coef, errs, circuits


def _blue(measures: Sequence[RaceMeasure], kind: str) -> tuple[float, float, int, int]:
    """(mean over races, standard error, races, laps) of one blue-flag loss."""
    per = [x for m in measures if (x := m.blue(kind)) is not None]
    if len(per) < 2:
        return 0.0, 0.0, len(per), sum(n for _, n in per)
    xs = [x for x, _ in per]
    mean = _mean(xs)
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (len(xs) - 1))
    return mean, sd / math.sqrt(len(xs)), len(xs), sum(n for _, n in per)


def cover_rates(rows: Iterable[CoverRow]) -> dict[tuple[str, int], tuple[int, int]]:
    """(side, tyre-age bin) -> (laps whose next stop came within COVER_WINDOW laps, laps)."""
    out: dict[tuple[str, int], list[int]] = {}
    for r in rows:
        cell = out.setdefault((r.side, _cover_bin(r.age)), [0, 0])
        cell[0] += r.covered
        cell[1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


def fit_covers(rows: Iterable[CoverRow]) -> tuple[tuple[float, ...], tuple[float, ...], int]:
    """(cover chances for the car ahead, for the car behind, per tyre-age
    bin; events). A car's real stops already happen in the ghost field, so the
    chance is the excess over laps with no close stop: with ``r`` the share
    of close cars that stopped within ``COVER_WINDOW`` laps and ``b`` the
    share of the others, a car that would not have stopped is moved with
    chance (r - b) / (1 - b), never below 0."""
    cells = cover_rates(rows)
    out = []
    for side in ("ahead", "behind"):
        rates = []
        for i in range(len(COVER_AGE_EDGES) + 1):
            k, n = cells.get((side, i), (0, 0))
            k0, n0 = cells.get(("none", i), (0, 0))
            if not n or not n0 or n0 == k0:
                rates.append(0.0)
                continue
            r, b = k / n, k0 / n0
            rates.append(max(0.0, (r - b) / (1.0 - b)))
        out.append(tuple(rates))
    events = sum(n for (side, _), (_, n) in cells.items() if side != "none")
    return out[0], out[1], events


def fit_params(measures: Sequence[RaceMeasure],
               pass_features: Sequence[str] | None = None) -> TrafficParams:
    """Pool ``measures`` into ``TrafficParams``. ``pass_features``: the pass
    terms to fit (default ``PASS_FEATURES``). Raises ValueError with too little data."""
    features = tuple(PASS_FEATURES if pass_features is None else pass_features)
    dirty = [m.dirty_air() for m in measures]
    dirty = [x[0] for x in dirty if x is not None]
    if len(dirty) < 2:
        raise ValueError(f"dirty air needs 2 races with >= {MIN_RACE_FOLLOW_LAPS} dirty-air "
                         f"laps; found {len(dirty)}")
    mean = sum(dirty) / len(dirty)
    sd = math.sqrt(sum((x - mean) ** 2 for x in dirty) / (len(dirty) - 1))
    held = [g for m in measures for g in m.held_gaps]
    if not held:
        raise ValueError("no held-up laps to measure the following gap from")
    enc = [e for m in measures for e in m.encounters]
    coef, errs, circuits = _fit_passing([(m.circuit, m.encounters) for m in measures], features)
    extra = dict(zip(features, zip(coef[2:], errs[2:])))
    age, close = extra.get("age", (0.0, 0.0)), extra.get("close", (0.0, 0.0))
    lead, lapped = _blue(measures, "leader"), _blue(measures, "lapped")
    ahead, behind, events = fit_covers(r for m in measures for r in m.covers)
    years = sorted({m.year for m in measures})
    span = f"{years[0]}-{years[-1]}" if len(years) > 1 else str(years[0])
    return TrafficParams(mean, sd / math.sqrt(len(dirty)), len(dirty), _median(held), len(held),
                         coef[0], errs[0], coef[1], errs[1], len(enc),
                         sum(e.passed for e in enc), len(measures), span, circuits,
                         age[0], age[1], close[0], close[1],
                         lead[0], lead[1], lead[3], lapped[0], lapped[1], lapped[3],
                         min(lead[2], lapped[2]), ahead, behind, events)


# --------------------------------------------------------------------------
# Held-out comparisons (leave one race out), for the switches
# --------------------------------------------------------------------------

def pass_loro(measures: Sequence[RaceMeasure], features: Sequence[str]) -> tuple[float, int]:
    """Leave-one-race-out log loss of the pass chances with ``features``:
    each race's chances are predicted from the other races (their pooled fit
    and, for a circuit with ``MIN_CIRCUIT_PASSES`` passes in them, its own
    intercept). Returns (mean log loss per chance, chances)."""
    total, n = 0.0, 0
    for i, held in enumerate(measures):
        if not held.encounters:
            continue
        rest = [(m.circuit, m.encounters) for j, m in enumerate(measures) if j != i]
        coef, _, circuits = _fit_passing(rest, features)
        own = circuits.get(held.circuit)
        a = own.a if own is not None and own.passes >= MIN_CIRCUIT_PASSES else coef[0]
        for e in held.encounters:
            x = e.features(features)
            z = a + sum(c * v for c, v in zip(coef[1:], x[1:]))
            total += _log_loss(1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z)))), e.passed)
            n += 1
    return total / n, n


def cover_loro(measures: Sequence[RaceMeasure]) -> tuple[float, float, int]:
    """Leave-one-race-out log loss of "next stop within ``COVER_WINDOW`` laps"
    on every cover row, (a) by tyre-age bin only, (b) by tyre-age bin and
    whether the car directly behind / ahead pitted. Rates are smoothed
    (+0.5 / +1). Returns (mean log loss a, mean log loss b, rows)."""
    def rate(cells, key):
        k, n = cells.get(key, (0, 0))
        return (k + 0.5) / (n + 1.0)

    total_a = total_b = 0.0
    n = 0
    for i, held in enumerate(measures):
        if not held.covers:
            continue
        rest = [r for j, m in enumerate(measures) if j != i for r in m.covers]
        by_side = cover_rates(rest)
        by_age = cover_rates(replace(r, side="all") for r in rest)
        for r in held.covers:
            b = _cover_bin(r.age)
            total_a += _log_loss(rate(by_age, ("all", b)), r.covered)
            total_b += _log_loss(rate(by_side, (r.side, b)), r.covered)
            n += 1
    return total_a / n, total_b / n, n


def code_block(params: TrafficParams, when: str) -> str:
    """The ``MEASURED_PARAMS`` block to paste at the bottom of this file."""
    p = params
    lines = [f"# Measured by: python -m f1sim.traffic --measure --code   ({p.years}, run {when})",
             "MEASURED_PARAMS = TrafficParams(",
             f"    dirty_loss={p.dirty_loss:.4f}, dirty_stderr={p.dirty_stderr:.4f}, "
             f"dirty_races={p.dirty_races},",
             f"    follow_gap={p.follow_gap:.3f}, held_laps={p.held_laps},",
             f"    pass_a={p.pass_a:.4f}, pass_a_stderr={p.pass_a_stderr:.4f}, "
             f"pass_b={p.pass_b:.4f}, pass_b_stderr={p.pass_b_stderr:.4f},",
             f"    chances={p.chances}, passes={p.passes}, races={p.races}, years={p.years!r},",
             "    circuits={"]
    for c, cp in p.circuits.items():
        lines.append(f"        {c!r}: CircuitPassing({cp.a:.4f}, {cp.a_stderr:.4f}, {cp.passes}, "
                     f"{cp.chances}, {cp.races}),")

    def rates(xs: tuple[float, ...]) -> str:
        return "(" + ", ".join(f"{x:.4f}" for x in xs) + ("," if len(xs) == 1 else "") + ")"

    lines += ["    },",
              f"    pass_age={p.pass_age:.4f}, pass_age_stderr={p.pass_age_stderr:.4f}, "
              f"pass_close={p.pass_close:.4f}, pass_close_stderr={p.pass_close_stderr:.4f},",
              f"    blue_leader={p.blue_leader:.4f}, blue_leader_stderr={p.blue_leader_stderr:.4f}, "
              f"blue_leader_laps={p.blue_leader_laps},",
              f"    blue_lapped={p.blue_lapped:.4f}, blue_lapped_stderr={p.blue_lapped_stderr:.4f}, "
              f"blue_lapped_laps={p.blue_lapped_laps}, blue_races={p.blue_races},",
              f"    cover_ahead={rates(p.cover_ahead)},",
              f"    cover_behind={rates(p.cover_behind)}, cover_events={p.cover_events},",
              ")"]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# The ghost field
# --------------------------------------------------------------------------

@dataclass
class Ghost:
    """Another car, running its real race."""
    driver_number: int
    acronym: str
    cross: dict[int, float]        # lap -> real end-of-lap time
    pits: set[int]                 # in- and out-laps: no racing with it on those laps
    pred: dict[int, float]         # lap -> free-air lap time, where the model has one
    laps: int                      # laps completed
    classified: bool
    ages: dict[int, int] = field(default_factory=dict)        # lap -> tyre age
    ins: tuple[int, ...] = ()      # real in-laps, sorted
    next_tyre: dict[int, tuple[str, int]] = field(default_factory=dict)
    #                                in-lap -> (compound, tyre age on the out-lap)
    neutral: frozenset[int] = frozenset()    # safety car / VSC / red flag laps
    lap_time: Callable[[str, int, int], float | None] | None = None
    #                                (compound, tyre age, lap) -> free-air lap time


def covered_ghost(g: Ghost, c: int) -> Ghost | None:
    """``g`` with its next real stop brought forward to in-lap ``c`` (a cover),
    or None if it cannot be: no later stop, the stop is already on lap ``c``
    or the lap after, a neutral lap involved, or no model lap time.

    Its laps from ``c`` on are its real ones plus the change the tyre model
    predicts: the new tyres (its real next compound, from its real start age)
    go on a stint ``s - c`` laps longer, the in- and out-lap time it really
    lost on its stop at ``s`` moves to ``c`` and ``c + 1``, and the following
    stint (if any) is the same as its real one. ``s`` is its real in-lap."""
    later = [s for s in g.ins if s >= c]
    if not later or later[0] <= c + 1 or g.lap_time is None:
        return None
    s = later[0]
    s2 = later[1] if len(later) > 1 else None
    if s2 is not None and s2 <= s + 1:
        return None
    if s not in g.next_tyre or {c, c + 1, s, s + 1} & g.neutral:
        return None
    if any(k not in g.cross for k in (c - 1, s - 1, s, s + 1)):
        return None
    compound, age0 = g.next_tyre[s]
    last = s2 if s2 is not None else g.laps
    pred, ages, delta = dict(g.pred), dict(g.ages), {}
    for k in range(c, last + 1):
        if k not in g.cross:
            break
        old = g.pred.get(k)
        if old is None:
            return None
        if k == c:
            delta[k] = 0.0
            continue
        age = age0 + k - c - 1
        new = g.lap_time(compound, age, k)
        if new is None:
            return None
        delta[k], pred[k], ages[k] = new - old, new, age
    if s not in g.pred or s + 1 not in g.pred:
        return None
    e_in = g.cross[s] - g.cross[s - 1] - g.pred[s]
    e_out = g.cross[s + 1] - g.cross[s] - g.pred[s + 1]
    for k, x in ((c, e_in), (c + 1, e_out), (s, -e_in), (s + 1, -e_out)):
        delta[k] = delta.get(k, 0.0) + x
    cross, shift = dict(g.cross), 0.0
    for k in sorted(g.cross):
        if k >= c:
            shift += delta.get(k, 0.0)
            cross[k] = g.cross[k] + shift
    next_tyre = {k: v for k, v in g.next_tyre.items() if k != s}
    next_tyre[c] = (compound, age0)
    return replace(g, cross=cross, pits=(g.pits - {s, s + 1}) | {c, c + 1}, pred=pred,
                   ages=ages, ins=tuple(sorted((set(g.ins) - {s}) | {c})), next_tyre=next_tyre)


@dataclass
class UserPlan:
    """Your car: the real race up to ``anchor_lap``, then the model."""
    driver_number: int
    anchor_lap: int
    anchor_time: float             # POSIX end of the anchor lap
    laps: int                      # last lap
    free: dict[int, float]         # lap -> lap time with no traffic (pit losses included)
    pace: dict[int, float]         # lap -> free-air racing pace (no pit loss), for passing
    pits: set[int]                 # in- and out-laps of this strategy
    neutral: set[int]              # safety car / VSC / red flag laps: nobody passes
    stops: tuple[int, ...] = ()    # in-laps after the anchor, for the rejoin report
    ages: dict[int, int] = field(default_factory=dict)        # lap -> tyre age
    real_stops: frozenset[int] = frozenset()
    #                                the driver's real in-laps: the ghosts' real races already
    #                                hold their reactions to these, so these are not covered


@dataclass
class Rejoin:
    """Where your car was at the end of the out-lap after a stop."""
    pit_lap: int
    position: int                  # among the cars still running
    ahead: tuple[str, float] | None    # (acronym, gap s)
    behind: tuple[str, float] | None


@dataclass
class Run:
    """One race of your car through the field."""
    end_time: float                # POSIX, crossing the line on the last lap
    position: int                  # among classified cars
    lost: float                    # s lost to dirty air and being held up
    passes: int                    # cars passed on track
    passed_by: int                 # times a ghost got by on track
    rejoins: list[Rejoin]
    lap_times: dict[int, float]
    covers: int = 0                # ghosts that brought a stop forward to cover yours


class GhostField:
    """The other cars of one race, replayed at their real crossing times.

    ``field``: the race's ``Field`` (crossings, stops, free-air predictions).
    ``params``: the measured traffic numbers; ``circuit`` picks the passing
    shift (default the race's own circuit). ``covers``: a ghost directly
    ahead or behind may bring its next stop forward to cover a stop of yours
    (default ``COVERS_DEFAULT``); ``blue_flags``: lapping and being lapped
    cost the measured time (default ``BLUE_FLAGS_DEFAULT``).
    """

    def __init__(self, field: Field, params: TrafficParams, circuit: str | None = None,
                 exclude: int | None = None, covers: bool | None = None,
                 blue_flags: bool | None = None) -> None:
        self.field = field
        self.params = params
        self.circuit = _circuit(field.race.session) if circuit is None else circuit
        self.covers = COVERS_DEFAULT if covers is None else covers
        self.blue_flags = BLUE_FLAGS_DEFAULT if blue_flags is None else blue_flags
        self._covered: dict[tuple[int, int], Ghost | None] = {}
        race = field.race
        self.ghosts: list[Ghost] = []
        for d in field.drivers:
            if d == exclude:
                continue
            pred = {n: p for n in field.cross[d] if (p := field.predict(d, n)) is not None}
            tyres = field.tyres[d]
            ins = tuple(sorted(field.ins[d]))
            self.ghosts.append(Ghost(d, _who(race, d), field.cross[d],
                                     field.ins[d] | field.outs[d], pred,
                                     completed_laps(race, d), _not_classified(race, d) is None,
                                     {n: t[1] for n, t in tyres.items()}, ins,
                                     {s: tyres[s + 1] for s in ins if s + 1 in tyres},
                                     frozenset(field.neutral[d]), _free_lap_time(field, d)))

    @classmethod
    def from_ghosts(cls, ghosts: Sequence[Ghost], params: TrafficParams,
                    circuit: str | None = None, covers: bool | None = None,
                    blue_flags: bool | None = None) -> "GhostField":
        """A field of hand-made ghosts, with no race behind it (for tests and
        experiments): ``run`` and ``finish_position`` work, ``make_plan`` and
        ``run_plan`` need a real ``Field``."""
        out = cls.__new__(cls)
        out.field, out.params, out.circuit, out.ghosts = None, params, circuit, list(ghosts)
        out.covers = COVERS_DEFAULT if covers is None else covers
        out.blue_flags = BLUE_FLAGS_DEFAULT if blue_flags is None else blue_flags
        out._covered = {}
        return out

    def field_lap(self, lap: int) -> float | None:
        """Median real lap time on ``lap`` of the cars not pitting on it."""
        times = [g.cross[lap] - g.cross[lap - 1] for g in self.ghosts
                 if lap in g.cross and lap - 1 in g.cross and lap not in g.pits]
        return _median(times) if times else None

    def finish_position(self, laps: int, end_time: float,
                        delays: Mapping[int, float] | None = None,
                        ghosts: Sequence[Ghost] | None = None) -> int:
        """Position among classified cars for a car that crossed the line for
        the last time on lap ``laps`` at ``end_time``."""
        delays = delays or {}
        ahead = 0
        for g in self.ghosts if ghosts is None else ghosts:
            if not g.classified:
                continue
            if g.laps > laps:
                ahead += 1
            elif g.laps == laps:
                end = g.cross.get(laps)
                if end is not None and end + delays.get(g.driver_number, 0.0) < end_time:
                    ahead += 1
        return ahead + 1

    def _cover(self, g: Ghost, lap: int) -> Ghost | None:
        key = (g.driver_number, lap)
        if key not in self._covered:
            self._covered[key] = covered_ghost(g, lap)
        return self._covered[key]

    def run(self, plan: UserPlan, rng: random.Random) -> Run:
        """Race ``plan`` through the ghosts once (see the module docstring)."""
        p = self.params
        follow, dirty = p.follow_gap, p.dirty_loss
        ghosts = list(self.ghosts)
        delay: dict[int, float] = {}
        u = plan.anchor_time
        lost = 0.0
        passes = passed_by = covers = 0
        rejoins: list[Rejoin] = []
        lap_times: dict[int, float] = {}
        stops = set(plan.stops)

        def chance(adv: float, age_a: int | None, age_b: int | None, gap: float) -> float:
            """Follower's free-air advantage, leader's and follower's tyre ages."""
            age_diff = float(age_a - age_b) if age_a is not None and age_b is not None else 0.0
            return p.pass_chance(adv, self.circuit, age_diff, gap < DRS_SPLIT)

        for n in range(plan.anchor_lap + 1, plan.laps + 1):
            running = [g for g in ghosts if n in g.cross and n - 1 in g.cross]
            start = {g.driver_number: g.cross[n - 1] + delay.get(g.driver_number, 0.0)
                     for g in running}
            ahead = sorted((g for g in running if start[g.driver_number] < u),
                           key=lambda g: -start[g.driver_number])
            behind = sorted((g for g in running if start[g.driver_number] >= u),
                            key=lambda g: start[g.driver_number])
            neutral = n in plan.neutral
            mine_pits = n in plan.pits
            my_age = plan.ages.get(n)
            # A stop of yours that was not real: the car directly ahead or
            # behind may bring its own stop forward to the next lap. Its laps
            # up to this one do not change, so this lap's lists still hold.
            if self.covers and n in stops and n not in plan.real_stops and not neutral:
                for side, near in (("ahead", ahead[:1]), ("behind", behind[:1])):
                    for g in near:
                        if abs(start[g.driver_number] - u) >= COVER_GAP or n in g.pits \
                                or n in g.neutral or n not in g.ages:
                            continue
                        if rng.random() < p.cover_chance(side, g.ages[n]):
                            new = self._cover(g, n + 1)
                            if new is not None:
                                i = next(i for i, x in enumerate(ghosts)
                                         if x.driver_number == g.driver_number)
                                ghosts[i] = new
                                covers += 1
            pace = plan.pace.get(n, plan.free[n])
            lap = plan.free[n]
            if ahead and not neutral and not mine_pits and n not in ahead[0].pits \
                    and u - start[ahead[0].driver_number] < DIRTY_AIR_GAP:
                lap += dirty
                lost += dirty
            if self.blue_flags and not neutral and not mine_pits:
                lap, lost = self._blue_flags(ghosts, n, u, lap, lost, delay)
            new_u = u + lap

            def end(g: Ghost) -> float:
                return g.cross[n] + delay.get(g.driver_number, 0.0)

            def their_pace(g: Ghost) -> float:
                return g.pred.get(n, g.cross[n] - g.cross[n - 1])

            if not mine_pits:
                for g in ahead:
                    if n in g.pits:
                        continue
                    e = end(g)
                    if new_u >= e + follow:
                        break
                    if not neutral and rng.random() < chance(
                            their_pace(g) - pace, g.ages.get(n), my_age,
                            u - start[g.driver_number]):
                        passes += 1
                        continue
                    lost += e + follow - new_u
                    new_u = e + follow
                    break
                # Ghosts that catch your car, or a car your car held up:
                # (end of lap, pace, start of lap, tyre age).
                blockers: list[tuple[float, float, float, int | None]] = [(new_u, pace, u, my_age)]
                for g in behind:
                    if n in g.pits:
                        continue
                    e = end(g)
                    s_g = start[g.driver_number]
                    held = False
                    for b_end, b_pace, b_start, b_age in reversed(blockers):
                        if e >= b_end + follow:
                            break
                        if not neutral and rng.random() < chance(
                                b_pace - their_pace(g), b_age, g.ages.get(n), s_g - b_start):
                            if b_end == new_u and e < new_u:
                                passed_by += 1
                            continue
                        shift = b_end + follow - e
                        delay[g.driver_number] = delay.get(g.driver_number, 0.0) + shift
                        e += shift
                        held = True
                        break
                    if held:
                        blockers.append((e, their_pace(g), s_g, g.ages.get(n)))
            lap_times[n] = new_u - u
            u = new_u
            if n - 1 in stops:
                rejoins.append(self._rejoin(n - 1, n, u, delay, ghosts))
        return Run(u, self.finish_position(plan.laps, u, delay, ghosts), lost, passes, passed_by,
                   rejoins, lap_times, covers)

    def _blue_flags(self, ghosts: Sequence[Ghost], n: int, u: float, lap: float, lost: float,
                    delay: dict[int, float]) -> tuple[float, float]:
        """Your racing lap ``n`` starting at ``u``: if it starts less than
        ``BLUE_GAP`` behind a car a lap down, you lose ``blue_leader`` and it
        loses ``blue_lapped``; if a car a lap up starts its lap less than
        ``BLUE_GAP`` behind you and gets by in the lap, you lose
        ``blue_lapped`` and it loses ``blue_leader``. Returns (lap, lost)."""
        p = self.params
        lapping = lapped = False
        for g in ghosts:
            dg = delay.get(g.driver_number, 0.0)
            t = g.cross.get(n - 2)
            if t is not None and n - 1 in g.cross and n - 1 not in g.pits \
                    and n - 1 not in g.neutral and u - BLUE_GAP < t + dg < u:
                lapping = True
                delay[g.driver_number] = dg + p.blue_lapped
                continue
            t = g.cross.get(n)
            if t is not None and n + 1 in g.cross and n + 1 not in g.pits \
                    and n + 1 not in g.neutral and u <= t + dg < u + BLUE_GAP \
                    and g.cross[n + 1] + dg < u + lap + p.blue_lapped:
                lapped = True
                delay[g.driver_number] = dg + p.blue_leader
        extra = (p.blue_leader if lapping else 0.0) + (p.blue_lapped if lapped else 0.0)
        return lap + extra, lost + extra

    def _rejoin(self, pit_lap: int, lap: int, when: float,
                delay: Mapping[int, float], ghosts: Sequence[Ghost] | None = None) -> Rejoin:
        ends = sorted((g.cross[lap] + delay.get(g.driver_number, 0.0), g.acronym)
                      for g in (self.ghosts if ghosts is None else ghosts) if lap in g.cross)
        before = [(t, who) for t, who in ends if t < when]
        after = [(t, who) for t, who in ends if t >= when]
        return Rejoin(pit_lap, len(before) + 1,
                      (before[-1][1], when - before[-1][0]) if before else None,
                      (after[0][1], after[0][0] - when) if after else None)


def _free_lap_time(f: Field, d: int) -> Callable[[str, int, int], float | None] | None:
    """(compound, tyre age, lap) -> the driver's free-air lap time, or None
    for an unfitted compound; None for an unfitted driver."""
    m = f.model
    if d not in m.driver_pace:
        return None

    def lap_time(compound: str, age: int, lap: int) -> float | None:
        if compound not in m.compounds:
            return None
        return m.lap_time(d, compound, age, lap) + f.shift.get(d, f.field_shift)
    return lap_time


# --------------------------------------------------------------------------
# One strategy, many runs
# --------------------------------------------------------------------------

@dataclass
class Outcome:
    """``runs`` races of one strategy through the field, from ``anchor_lap``."""
    driver_number: int
    acronym: str
    strategy: Strategy
    anchor_lap: int
    laps: int
    runs: list[Run]
    no_traffic_end: float          # the same plan with no traffic (free-air pace)
    no_traffic_position: int
    real_end: float | None         # the driver's real crossing on lap ``laps``
    real_position: int | None      # by the same rule (line order among classified cars)

    def positions(self) -> dict[int, int]:
        out: dict[int, int] = {}
        for r in self.runs:
            out[r.position] = out.get(r.position, 0) + 1
        return dict(sorted(out.items()))

    @property
    def most_likely_position(self) -> int:
        counts = self.positions()
        return max(counts, key=lambda p: (counts[p], -p))

    def chance_of(self, position: int) -> float:
        return self.positions().get(position, 0) / len(self.runs)

    @property
    def median_end(self) -> float:
        return _median([r.end_time for r in self.runs])

    @property
    def median_lost(self) -> float:
        return _median([r.lost for r in self.runs])

    def rejoin_summary(self) -> list[tuple[int, int, float, tuple[str, float] | None,
                                           tuple[str, float] | None]]:
        """Per stop: (in-lap, most common position after the out-lap, share
        of runs there, car ahead and car behind in the median such run)."""
        out = []
        stops = sorted({j.pit_lap for r in self.runs for j in r.rejoins})
        for lap in stops:
            seen = [j for r in self.runs for j in r.rejoins if j.pit_lap == lap]
            counts: dict[int, int] = {}
            for j in seen:
                counts[j.position] = counts.get(j.position, 0) + 1
            pos = max(counts, key=lambda p: (counts[p], -p))
            there = sorted((j for j in seen if j.position == pos),
                           key=lambda j: j.ahead[1] if j.ahead else 0.0)
            mid = there[len(there) // 2]
            out.append((lap, pos, counts[pos] / len(seen), mid.ahead, mid.behind))
        return out


def free_air_model(f: Field, model: TyreModel | None = None) -> TyreModel:
    """``model`` (default ``f.model``) with every driver at their free-air pace."""
    model = f.model if model is None else model
    return replace(model, driver_pace={d: p + f.shift.get(d, f.field_shift)
                                       for d, p in model.driver_pace.items()})


def stoppage_times(f: Field, sim: Simulator, driver_number: int, real: Strategy,
                   laps: int) -> dict[int, float]:
    """Lap -> seconds the driver's real lap ran over the model's free-air lap for the
    real strategy, on each lap run during a red flag (``Simulator.free_laps``): the
    stoppage, from the real line crossings. The simulator does not run it (the ghosts
    carry it in their real times), so a plan that skipped it would finish a whole
    stoppage early. ``sim`` is the free-air simulator."""
    cross = f.cross.get(driver_number, {})
    rows = {r.lap_number: r for r in sim.simulate(driver_number, real, laps=laps).laps}
    return {n: cross[n] - cross[n - 1] - rows[n].lap_time
            for n in sorted(sim.free_laps(driver_number))
            if n in rows and n in cross and n - 1 in cross}


def make_plan(ghosts: GhostField, sim: Simulator, driver_number: int, strategy: Strategy,
              laps: int, anchor_lap: int, anchor_time: float,
              real_stops: Iterable[int] = (),
              stoppage: Mapping[int, float] | None = None) -> UserPlan:
    """Your car's plan: ``sim`` (at free-air pace) from ``anchor_lap`` + 1 to
    ``laps``. On a safety car / VSC / red flag lap the car runs at the
    field's median real lap time (plus any pit loss) instead of its racing pace.
    ``real_stops``: the driver's real in-laps (no ghost covers those again).
    ``stoppage``: lap -> seconds of a red flag stoppage (``stoppage_times``), added to
    that lap's model time, so the car is frozen with the field and the gaps hold as in
    the real race; the restart loss comes with ``sim``."""
    if anchor_lap < sim.start_lap:
        raise ValueError(f"the anchor lap {anchor_lap} is before the race start lap "
                         f"{sim.start_lap}")
    if anchor_lap >= laps:
        raise ValueError(f"nothing to simulate after lap {anchor_lap} of {laps}")
    result = sim.simulate(driver_number, strategy, laps=laps)
    rows = {r.lap_number: r for r in result.laps}
    neutral = ghosts.field.neutral.get(driver_number, set())
    free, pace, ages = {}, {}, {}
    for n in range(anchor_lap + 1, laps + 1):
        row = rows[n]
        ages[n] = row.tyre_age
        pace[n] = sim.model.lap_time(driver_number, row.compound, row.tyre_age, n)
        t = row.lap_time
        if stoppage and n in stoppage:
            t = row.lap_time + stoppage[n]
        elif n in neutral:
            slow = ghosts.field_lap(n)
            if slow is not None:
                t = slow + (row.lap_time - pace[n])
        free[n] = t
    pits = set(strategy.pit_laps) | {p + 1 for p in strategy.pit_laps}
    stops = tuple(p for p in strategy.pit_laps if p + 1 > anchor_lap)
    return UserPlan(driver_number, anchor_lap, anchor_time, laps, free, pace, pits,
                    set(neutral), stops, ages, frozenset(real_stops))


def run_plan(ghosts: GhostField, plan: UserPlan, strategy: Strategy, runs: int = SIM_RUNS,
             seed: int = 1) -> Outcome:
    """Race ``plan`` ``runs`` times (seeded, so the same seed gives the same answer)."""
    if runs < 1:
        raise ValueError(f"runs must be at least 1, got {runs}")
    rng = random.Random(seed)
    d = plan.driver_number
    done = [ghosts.run(plan, rng) for _ in range(runs)]
    calm = plan.anchor_time + sum(plan.free.values())
    real_end = ghosts.field.cross.get(d, {}).get(plan.laps)
    real_pos = ghosts.finish_position(plan.laps, real_end) if real_end is not None else None
    return Outcome(d, _who(ghosts.field.race, d), strategy, plan.anchor_lap, plan.laps, done,
                   calm, ghosts.finish_position(plan.laps, calm), real_end, real_pos)


def first_difference(a: Strategy, b: Strategy, laps: int, first_lap: int = 1) -> int | None:
    """First lap on which the two strategies differ (tyre, tyre age or a
    stop), or None if they are the same over ``first_lap`` to ``laps``."""
    def per_lap(s: Strategy) -> dict[int, tuple]:
        out = {}
        for c, lo, hi, age0 in s.stints(laps, first_lap):
            for n in range(lo, hi + 1):
                out[n] = (c, age0 + n - lo, n in s.pit_laps)
        return out
    pa, pb = per_lap(a), per_lap(b)
    return next((n for n in range(first_lap, laps + 1) if pa[n] != pb[n]), None)


@dataclass
class WhatIf:
    """Your strategy and the real one, both raced through the field from the
    lap before they first differ."""
    race_name: str
    circuit: str
    driver_number: int
    acronym: str
    laps: int
    anchor_lap: int
    real: Outcome
    yours: Outcome
    clean_yours_position: int      # the clean-air model (lap-time sums, no traffic)
    clean_yours_end: float
    params: TrafficParams
    passing_source: str


def what_if(race: Race, model: TyreModel, driver_number: int, yours: Strategy,
            params: TrafficParams | None = None, runs: int = SIM_RUNS, seed: int = 1,
            f: Field | None = None, covers: bool | None = None,
            blue_flags: bool | None = None) -> WhatIf:
    """Race ``yours`` and the driver's real strategy through the field.

    Both follow the driver's real race up to the lap before the strategies
    first differ (the anchor), so laps that would be the same are not
    simulated. Raises ValueError if the strategies are the same, or for
    anything ``Simulator.simulate`` rejects.
    """
    params = MEASURED_PARAMS if params is None else params
    f = Field(race, model) if f is None else f
    d = driver_number
    laps = completed_laps(race, d)
    std = Simulator(race, model)
    s = std.start_lap
    real = real_strategy(race, d, laps, start=std.start)
    yours.check_laps(laps, s)
    diff = first_difference(real, yours, laps, s)
    if diff is None:
        raise ValueError("your strategy is the same as the real one")
    anchor = max(s, diff - 1)
    if anchor >= laps:
        raise ValueError(f"the strategies only differ on the last lap ({laps})")
    cross = f.cross.get(d, {})
    if anchor not in cross or laps not in cross:
        raise ValueError(f"{_who(race, d)}: no line crossing for lap {anchor} or {laps}")
    base = std.simulate(d, real, laps=laps)
    mine = std.simulate(d, yours, laps=laps)
    shift = sum(r.lap_time for r in mine.laps if r.lap_number <= anchor) - \
        sum(r.lap_time for r in base.laps if r.lap_number <= anchor)
    free = Simulator(race, free_air_model(f), pit_loss=std.pit_loss,
                     start_loss=std.start_loss, start=std.start,
                     restart_losses=std.restart_losses)
    stoppage = stoppage_times(f, free, d, real, laps)
    ghosts = GhostField(f, params, exclude=d, covers=covers, blue_flags=blue_flags)
    real_plan = make_plan(ghosts, free, d, real, laps, anchor, cross[anchor], real.pit_laps,
                          stoppage)
    your_plan = make_plan(ghosts, free, d, yours, laps, anchor, cross[anchor] + shift,
                          real.pit_laps, stoppage)
    clean_end = cross[anchor] + shift + sum(r.lap_time for r in mine.laps
                                            if r.lap_number > anchor) + \
        sum(x for n, x in stoppage.items() if n > anchor)
    return WhatIf(race.name, ghosts.circuit, d, _who(race, d), laps, anchor,
                  run_plan(ghosts, real_plan, real, runs, seed),
                  run_plan(ghosts, your_plan, yours, runs, seed),
                  ghosts.finish_position(laps, clean_end), clean_end, params,
                  params.intercept(ghosts.circuit)[1])


# --------------------------------------------------------------------------
# Validation: every driver's real strategy, in-sample and holdout
# --------------------------------------------------------------------------

@dataclass
class CheckRow:
    """One driver's real strategy, three ways, against where they really finished.

    clean: the clean-air simulator as it is (lap-time sums, no traffic);
    free: free-air pace, no traffic; ghost: free-air pace in the field.
    Each runs from the end of ``anchor_lap`` at the driver's real crossing.
    Errors are simulated minus real finishing time, s.
    """
    driver_number: int
    acronym: str
    mode: str                      # "replay" (in-sample) or "holdout"
    anchor_lap: int
    laps: int
    real_position: int
    official_position: int | None
    clean_position: int
    clean_error: float
    free_position: int
    free_error: float
    ghost_position: int            # most likely over the runs
    ghost_share: float             # share of runs that put the driver in the real position
    ghost_error: float             # median over the runs
    ghost_lost: float              # median s lost to traffic


@dataclass
class Check:
    race_name: str
    circuit: str
    rows: list[CheckRow]
    skipped: list[tuple[str, str, str]]    # (acronym, mode, reason)
    passing_source: str
    seconds: float = 0.0

    def stats(self, mode: str) -> dict:
        rows = [r for r in self.rows if r.mode == mode]
        if not rows:
            return {"n": 0}
        n = len(rows)
        out = {"n": n, "ghost_share": sum(r.ghost_share for r in rows) / n}
        for k in ("clean", "free", "ghost"):
            pos = [getattr(r, f"{k}_position") for r in rows]
            err = [getattr(r, f"{k}_error") for r in rows]
            out[f"{k}_exact"] = sum(p == r.real_position for p, r in zip(pos, rows))
            out[f"{k}_within1"] = sum(abs(p - r.real_position) <= 1 for p, r in zip(pos, rows))
            out[f"{k}_pos_mae"] = sum(abs(p - r.real_position) for p, r in zip(pos, rows)) / n
            out[f"{k}_time_mae"] = sum(abs(e) for e in err) / n
            out[f"{k}_bias"] = sum(err) / n
        return out


def _official(race: Race, d: int) -> int | None:
    r = next((r for r in race.session_result if r.get("driver_number") == d), None)
    return r.get("position") if r else None


def _check_one(race: Race, f: Field, model: TyreModel, std: Simulator, d: int,
               strategy: Strategy, laps: int, anchor: int, params: TrafficParams, mode: str,
               runs: int, seed: int, covers: bool | None = None,
               blue_flags: bool | None = None) -> CheckRow:
    cross = f.cross.get(d, {})
    if anchor not in cross or laps not in cross:
        raise ValueError(f"no line crossing for lap {anchor} or {laps}")
    ghosts = GhostField(f, params, exclude=d, covers=covers, blue_flags=blue_flags)
    free_sim = Simulator(race, free_air_model(f, model), pit_loss=std.pit_loss,
                         start_loss=std.start_loss, start=std.start,
                         restart_losses=std.restart_losses)
    stoppage = stoppage_times(f, free_sim, d, strategy, laps)
    plan = make_plan(ghosts, free_sim, d, strategy, laps, anchor, cross[anchor],
                     strategy.pit_laps, stoppage)
    out = run_plan(ghosts, plan, strategy, runs, seed)
    clean = std.simulate(d, strategy, laps=laps)
    clean_end = cross[anchor] + sum(r.lap_time for r in clean.laps if r.lap_number > anchor) + \
        sum(x for n, x in stoppage.items() if n > anchor)
    real_end = cross[laps]
    real_pos = out.real_position
    return CheckRow(d, _who(race, d), mode, anchor, laps, real_pos, _official(race, d),
                    ghosts.finish_position(laps, clean_end), clean_end - real_end,
                    out.no_traffic_position, out.no_traffic_end - real_end,
                    out.most_likely_position, out.chance_of(real_pos),
                    out.median_end - real_end, out.median_lost)


def check_race(race: Race, params: TrafficParams, runs: int = SIM_RUNS, seed: int = 1,
               holdout: bool = True,
               progress: Callable[[str], None] | None = None,
               covers: bool | None = None, blue_flags: bool | None = None) -> Check:
    """Replay every classified driver's real strategy in the field.

    replay (in-sample): the tyre model is fitted on this race; each driver
    runs from their real crossing at the end of the race start lap.
    holdout (as in ``sim.holdout``): the tyre model is refitted without the
    driver, their pace comes from their first stint only (their free-air
    shift too, from first-stint laps in free air, else the field's), and the
    run starts at their real crossing before their first in-lap.
    ``params`` should leave this race out for a fair test (``--check`` does).
    """
    began = time.perf_counter()
    model = fit_tyre_model(race)
    f = Field(race, model)
    std = Simulator(race, model)
    start = std.start
    circuit = _circuit(race.session)
    rows, skipped = [], []
    clean_rows, _ = clean_laps(race)
    for r in sorted(race.session_result, key=lambda r: (r.get("position") is None,
                                                         r.get("position") or 0)):
        d = r.get("driver_number")
        who = _who(race, d)
        why = _not_classified(race, d)
        if why:
            skipped.append((who, "both", why))
            continue
        if progress:
            progress(who)
        try:
            laps = completed_laps(race, d)
            strategy = real_strategy(race, d, laps, start=start)
        except ValueError as error:
            skipped.append((who, "both", str(error)))
            continue
        try:
            rows.append(_check_one(race, f, model, std, d, strategy, laps, start.lap, params,
                                   "replay", runs, seed, covers, blue_flags))
        except ValueError as error:
            skipped.append((who, "replay", str(error)))
        if not holdout:
            continue
        try:
            if not strategy.pit_laps:
                raise ValueError("no pit stop, so nothing after the first stint")
            first = strategy.pit_laps[0]
            if first - 1 < start.lap:
                raise ValueError(f"first stop on lap {first}, at the start")
            m_h = fit_tyre_model(race, exclude_drivers={d})
            own = [row for row in clean_rows if row["driver_number"] == d
                   and row["lap_number"] < first and row["compound"] in m_h.compounds]
            if len(own) < MIN_FIRST_STINT_LAPS:
                raise ValueError(f"first stint has {len(own)} clean lap(s), fewer than "
                                 f"{MIN_FIRST_STINT_LAPS}")
            pace = _median([row["lap_duration"] - m_h.compounds[row["compound"]].offset
                            - m_h.compounds[row["compound"]].wear(row["tyre_age"])
                            + m_h.fuel_per_lap * row["lap_number"] for row in own])
            m_hp = replace(m_h, driver_pace={**m_h.driver_pace, d: pace})
            f_h = Field(race, m_h)
            free = [row["lap_duration"] - m_hp.lap_time(d, row["compound"], row["tyre_age"],
                                                         row["lap_number"])
                    for row in own if (g := f_h.gap_ahead(d, row["lap_number"])) is None
                    or g[1] >= FREE_AIR_GAP]
            f_h.shift[d] = _mean(free) if len(free) >= MIN_FREE_LAPS else f_h.field_shift
            std_h = Simulator(race, m_hp, exclude_drivers={d}, start=start)
            rows.append(_check_one(race, f_h, m_hp, std_h, d, strategy, laps, first - 1,
                                   params, "holdout", runs, seed, covers, blue_flags))
        except ValueError as error:
            skipped.append((who, "holdout", str(error)))
    return Check(race.name, circuit, rows, skipped, params.intercept(circuit)[1],
                 time.perf_counter() - began)


# --------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------

def _chances(out: Outcome, top: int = 4) -> str:
    counts = out.positions()
    best = sorted(counts, key=lambda p: (-counts[p], p))[:top]
    return ", ".join(f"P{p} {counts[p] / len(out.runs):.0%}" for p in sorted(best))


def _near(item: tuple[str, float] | None, word: str) -> str | None:
    return None if item is None else f"{item[1]:.1f} s {word} {item[0]}"


def model_text(params: TrafficParams, circuit: str) -> list[str]:
    """How the field is raced, in plain words."""
    return [f"Dirty air: +{params.dirty_loss:.2f} s a lap started within {DIRTY_AIR_GAP:g} s "
            f"of the car ahead (+- {params.dirty_stderr:.2f}, {params.dirty_races} races). "
            f"A car that cannot pass is held {params.follow_gap:.2f} s behind.",
            f"Passing at {circuit}: an even chance a lap when {params.even_odds(circuit):.2f} "
            f"s/lap faster in free air ({params.intercept(circuit)[1]})"
            + (f"; on the same tyre age, starting the lap {DRS_SPLIT:g}-{ENCOUNTER_GAP:g} s behind. "
               f"Each lap fresher tyres: x{math.exp(params.pass_age):.2f} the odds; starting "
               f"under {DRS_SPLIT:g} s behind: x{math.exp(params.pass_close):.1f}."
               if params.pass_age or params.pass_close else ".")]


def format_what_if(w: WhatIf) -> str:
    runs = len(w.yours.runs)
    lines = [f"Traffic: {w.race_name}, {w.acronym} (#{w.driver_number}), {w.laps} laps",
             f"The other cars run their real race (real lap times, real stops). Both strategies "
             f"follow {w.acronym}'s real race to lap {w.anchor_lap}, then run the tyre model at "
             f"free-air pace through the field, {runs} times each (passes are random)."]
    lines += model_text(w.params, w.circuit)
    rows = [("Real", w.real), ("Yours", w.yours)]
    width = max(len(o.strategy.label()) for _, o in rows)
    lines += ["", f"{'':6}{'Strategy':<{width}}  Most likely  Chances{'':22}  At the flag  "
                  "Lost to traffic"]
    for name, o in rows:
        flag = "" if o.real_end is None else f"{o.median_end - o.real_end:+.1f} s"
        lines.append(f"{name:<6}{o.strategy.label():<{width}}  P{o.most_likely_position:<3} "
                     f"{o.chance_of(o.most_likely_position):>4.0%}    {_chances(o):<29}  "
                     f"{flag:>11}  {o.median_lost:.1f} s")
    lines.append("At the flag: median finishing time minus the real one. Lost to traffic: "
                 "median s lost to dirty air and being held up.")
    real = w.real.real_position
    lines += ["", f"Really finished: P{real} (order at the line)." if real else "",
              f"Without traffic (the clean-air model's lap-time sums): yours P"
              f"{w.clean_yours_position}."]
    stops = w.yours.rejoin_summary()
    if stops:
        lines += ["", "Your stops, where you rejoin (end of the out-lap):"]
        for lap, pos, share, ahead, behind in stops:
            near = [x for x in (_near(ahead, "behind"), _near(behind, "ahead of")) if x]
            lines.append(f"  in on lap {lap}: P{pos} in {share:.0%} of runs"
                         + (f", e.g. {', '.join(near)}" if near else ""))
        covered = sum(r.covers > 0 for r in w.yours.runs) / runs
        if covered:
            lines.append(f"  A car directly ahead or behind covered a stop of yours (pitted "
                         f"the next lap) in {covered:.0%} of runs.")
    delta = w.yours.median_end - w.real.median_end
    word = "faster" if delta < 0 else "slower"
    lines += ["", f"Yours vs the real strategy, both in traffic: {abs(delta):.1f} s {word} at the "
                  f"flag (medians); most likely P{w.yours.most_likely_position} vs "
                  f"P{w.real.most_likely_position}.",
              "Checked on real races, this does not place drivers better than the clean-air "
              "model (see README, Traffic): read it as a guide to traffic, not a forecast."]
    return "\n".join(line for line in lines if line is not None)


def format_check(c: Check, measured_races: int) -> str:
    lines = [f"Traffic check: {c.race_name}. Each driver's real strategy, raced through the "
             "field.",
             f"Traffic numbers measured on {measured_races} other races (this one left out); "
             f"passing: {c.passing_source}.",
             "Real = order at the line among classified cars. Clean = the clean-air model as "
             "it is; Free = free-air pace, no traffic; Traffic = free-air pace in the field "
             "(most likely place, and the share of runs in the real place). Times: simulated "
             "minus real finishing time, s.", ""]
    for mode, title in (("replay", "Replay (tyre model fitted on this race), from the end of "
                                   "the start lap"),
                        ("holdout", "Holdout (tyre model without the driver, pace from the "
                                    "first stint), from the first in-lap")):
        rows = [r for r in c.rows if r.mode == mode]
        if not rows:
            continue
        lines += [title + ":",
                  "Drv  From  Real  Clean  Free  Traffic       Clean s   Free s  Traffic s  "
                  "Lost s"]
        for r in rows:
            off = "" if r.official_position in (None, r.real_position) else \
                f"  (officially P{r.official_position})"
            lines.append(f"{r.acronym:<4} {r.anchor_lap:>4}  P{r.real_position:<3}  "
                         f"P{r.clean_position:<4} P{r.free_position:<3}  P{r.ghost_position:<3}"
                         f" {r.ghost_share:>4.0%}  {r.clean_error:>+8.2f} {r.free_error:>+8.2f} "
                         f"{r.ghost_error:>+9.2f}  {r.ghost_lost:>6.1f}{off}")
        s = c.stats(mode)
        n = s["n"]
        lines += [f"  Exact place:      clean {s['clean_exact']}/{n}, free {s['free_exact']}/{n}, "
                  f"traffic {s['ghost_exact']}/{n}",
                  f"  Within 1 place:   clean {s['clean_within1']}/{n}, free "
                  f"{s['free_within1']}/{n}, traffic {s['ghost_within1']}/{n}",
                  f"  Mean abs time error: clean {s['clean_time_mae']:.2f} s, free "
                  f"{s['free_time_mae']:.2f} s, traffic {s['ghost_time_mae']:.2f} s; mean signed "
                  f"{s['clean_bias']:+.2f} / {s['free_bias']:+.2f} / {s['ghost_bias']:+.2f} s", ""]
    if c.skipped:
        lines.append("Skipped:")
        lines += [f"  {who} ({mode}): {_ascii(why)}" for who, mode, why in c.skipped]
    lines.append(f"({c.seconds:.0f} s to run)")
    return "\n".join(lines)


def format_measure(measures: Sequence[RaceMeasure], params: TrafficParams,
                   notes: Sequence[str]) -> str:
    p = params
    lines = [f"Traffic measured from line crossings: {p.races} dry races, {p.years} (cache only)",
             f"Rules, set before measuring: {RULES}.", ""]
    # Residual by gap, against each race's free-air mean.
    bins: dict[str, list[float]] = {}
    keys = ["leading"] + [f"{lo:g}-{hi:g} s" for lo, hi in zip(GAP_BINS, GAP_BINS[1:])] + \
        [f"{GAP_BINS[-1]:g} s +"]
    for m in measures:
        free = [r for g, r, _ in m.laps if g is None or g >= FREE_AIR_GAP]
        if not free:
            continue
        level = _mean(free)
        for g, r, ok in m.laps:
            if g is None:
                k = keys[0]
            else:
                i = max(i for i, lo in enumerate(GAP_BINS) if g >= lo)
                k = keys[i + 1]
            bins.setdefault(k, []).append(r - level)
            if ok and g is not None:
                bins.setdefault(k + " ok", []).append(r - level)
    lines += ["Lap time vs gap to the car ahead at the start of the lap, minus the race's "
              "free-air mean (s):",
              "                All laps         Car ahead at least as fast",
              "Gap             Laps    Mean     Laps    Mean"]
    for k in keys:
        a, o = bins.get(k, []), bins.get(k + " ok", [])
        row = f"{k:<12} {len(a):>7}  " + (f"{_mean(a):+.3f}" if a else "     -")
        if o:
            row += f"  {len(o):>7}  {_mean(o):+.3f}"
        lines.append(row)
    lines += ["",
              f"Dirty air (lap started < {DIRTY_AIR_GAP:g} s behind a car at least as fast, "
              f"minus free air): +{p.dirty_loss:.3f} s/lap, +- {p.dirty_stderr:.3f} (mean over "
              f"{p.dirty_races} races, standard error across races)",
              f"Following gap of a held-up car: {p.follow_gap:.2f} s (median of {p.held_laps} "
              "laps)",
              f"Passing: {p.passes} passes in {p.chances} chances; chance a lap = 1 / (1 + "
              f"exp(-({p.pass_a:.2f} + {p.pass_b:.2f} x advantage))); even chance at "
              f"{p.even_odds():.2f} s/lap",
              "", "Advantage s/lap  Chances  Passed  Fitted"]
    enc = [e for m in measures for e in m.encounters]
    edges = [-math.inf, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, math.inf]
    for lo, hi in zip(edges, edges[1:]):
        es = [e for e in enc if lo <= e.advantage < hi]
        if not es:
            continue
        x = _mean([e.advantage for e in es])
        name = (f"< {hi:g}" if lo == -math.inf else f"{lo:g} +" if hi == math.inf
                else f"{lo:g} to {hi:g}")
        lines.append(f"{name:<15} {len(es):>8}  {sum(e.passed for e in es) / len(es):>6.1%}  "
                     f"{p.pass_chance(x):>6.1%}")
    lines += ["", f"Circuit            Races  Chances  Passes  Even chance s/lap"]
    for c, cp in sorted(p.circuits.items(), key=lambda kv: -kv[1].a / p.pass_b):
        own = cp.passes >= MIN_CIRCUIT_PASSES
        lines.append(f"{c:<18} {cp.races:>5}  {cp.chances:>7}  {cp.passes:>6}  "
                     f"{-cp.a / p.pass_b:>6.2f}" + ("" if own else "  (too few passes: "
                                                     "uses all circuits)"))
    lines += ["", f"Rules for the v2 terms, set before measuring: {RULES_V2}.", ""]
    if p.pass_age or p.pass_close:
        lines.append(f"Pass terms fitted ({', '.join(PASS_FEATURES) or 'none'}): tyre-age gap "
                     f"{p.pass_age:+.4f} per lap (+- {p.pass_age_stderr:.4f}), close start "
                     f"{p.pass_close:+.3f} (+- {p.pass_close_stderr:.3f})")
    close = [e for e in enc if e.gap < DRS_SPLIT]
    far = [e for e in enc if e.gap >= DRS_SPLIT]
    for name, es in ((f"started < {DRS_SPLIT:g} s behind", close),
                     (f"started {DRS_SPLIT:g}-{ENCOUNTER_GAP:g} s behind", far)):
        if es:
            fitted = _mean([p.pass_chance(e.advantage, None, e.age_diff, e.gap < DRS_SPLIT)
                            for e in es])
            lines.append(f"  {name}: {len(es)} chances, {sum(e.passed for e in es) / len(es):.1%}"
                         f" passed, fitted {fitted:.1%}")
    lines += ["", f"Blue flags (lap started < {BLUE_GAP:g} s from a car a lap down / up, "
                  "minus free air; mean over races with enough laps):",
              f"  Lapping (the faster car): {p.blue_leader:+.3f} s/lap +- "
              f"{p.blue_leader_stderr:.3f} ({p.blue_leader_laps} laps)",
              f"  Being lapped:             {p.blue_lapped:+.3f} s/lap +- "
              f"{p.blue_lapped_stderr:.3f} ({p.blue_lapped_laps} laps)",
              f"  (at least {p.blue_races} races with enough laps for each)", "",
              f"Covers: next stop within {COVER_WINDOW} laps, for a car with a stop still to "
              "make:",
              "Tyre age   No close stop       Car behind it pitted   Car ahead of it pitted"]
    cells = cover_rates(r for m in measures for r in m.covers)
    names = [f"{lo}-{hi - 1}" for lo, hi in zip((0,) + COVER_AGE_EDGES, COVER_AGE_EDGES)] + \
        [f"{COVER_AGE_EDGES[-1]}+"]

    def cell(key: tuple[str, int]) -> str:
        k, n = cells.get(key, (0, 0))
        return f"{k:>4}/{n:<6} {k / n:6.1%}" if n else f"{'-':>18}"

    for i, name in enumerate(names):
        lines.append(f"{name:<10} {cell(('none', i))}  {cell(('ahead', i)):>21}  "
                     f"{cell(('behind', i)):>21}")
    rows = [r for m in measures for r in m.covers if r.side != "none"]
    for lo, hi in ((0.0, 1.0), (1.0, 2.0), (2.0, COVER_GAP)):
        es = [r for r in rows if r.gap is not None and lo <= r.gap < hi]
        if es:
            lines.append(f"  gap {lo:g}-{hi:g} s: {sum(r.covered for r in es)}/{len(es)} "
                         f"({sum(r.covered for r in es) / len(es):.1%}) stopped within "
                         f"{COVER_WINDOW} laps")
    lines.append("Cover chance used (excess over no close stop), by tyre age: car ahead of "
                 "the stopper " + ", ".join(f"{x:.1%}" for x in p.cover_ahead) +
                 "; car behind it " + ", ".join(f"{x:.1%}" for x in p.cover_behind) +
                 f" ({p.cover_events} stops with a close car)")
    if notes:
        lines += ["", "Left out:"] + [f"  {_ascii(n)}" for n in notes]
    return "\n".join(lines)


def format_loro(measures: Sequence[RaceMeasure]) -> str:
    """Leave-one-race-out comparisons behind the switches."""
    lines = [f"Leave-one-race-out, {len(measures)} races (rules set before measuring):",
             "Pass chance, mean log loss per chance (lower is better):"]
    for features in ((), ("age",), ("close",), ("age", "close")):
        loss, n = pass_loro(measures, features)
        lines.append(f"  pace gap{''.join(' + ' + f for f in features):<22} {loss:.5f}  "
                     f"({n} chances)")
    a, b, n = cover_loro(measures)
    lines += ["Next stop within the cover window, mean log loss per lap:",
              f"  tyre age only                  {a:.5f}  ({n} laps)",
              f"  tyre age + a close car pitted  {b:.5f}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def _years() -> tuple[int, ...]:
    from f1sim.history import default_years
    return default_years()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m f1sim.traffic",
        description="Race a strategy through the real field: dirty air, passing, rejoins.")
    parser.add_argument("year", nargs="?", type=int)
    parser.add_argument("place", nargs="?")
    parser.add_argument("driver", nargs="?", help="acronym or car number, e.g. LEC")
    parser.add_argument("strategy", nargs="?", help="e.g. \"M 20 H\" or M-20-H")
    parser.add_argument("--check", action="store_true",
                        help="replay every driver's real strategy in the field (replay and "
                             "holdout), with traffic numbers measured without this race")
    parser.add_argument("--measure", action="store_true",
                        help="measure dirty air and passing from every cached dry race")
    parser.add_argument("--code", action="store_true",
                        help="with --measure: print the MEASURED_PARAMS block")
    parser.add_argument("--loro", action="store_true",
                        help="with --measure: leave-one-race-out tests of the pass terms and "
                             "covers (a few minutes)")
    parser.add_argument("--covers", action=argparse.BooleanOptionalAction, default=None,
                        help="the car directly ahead or behind may cover a stop of yours "
                             f"(default {'on' if COVERS_DEFAULT else 'off'})")
    parser.add_argument("--blue-flags", action=argparse.BooleanOptionalAction, default=None,
                        help="lapping and being lapped cost the measured time "
                             f"(default {'on' if BLUE_FLAGS_DEFAULT else 'off'})")
    parser.add_argument("--pass-terms", choices=("none", "age", "close", "both"), default=None,
                        help="pass-chance terms beyond the pace gap (default: "
                             f"{'+'.join(PASS_FEATURES) or 'none'}); a change re-measures "
                             "from the cache")
    parser.add_argument("--runs", type=int, default=SIM_RUNS,
                        help=f"races per strategy (default {SIM_RUNS})")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.runs < 1:
        print("--runs must be at least 1")
        return 2
    terms = None if args.pass_terms is None else \
        {"none": (), "age": ("age",), "close": ("close",), "both": ("age", "close")}[args.pass_terms]
    try:
        if args.measure:
            if args.year is not None:
                print("--measure takes no race: it uses every cached dry race")
                return 2
            measures, notes = collect_measures(_years())
            params = fit_params(measures, terms)
            print(format_measure(measures, params, notes))
            if args.loro:
                print("\n" + format_loro(measures))
            if args.code:
                print("\n" + code_block(params, time.strftime("%Y-%m-%d")))
            return 0
        if args.year is None or args.place is None:
            parser.print_usage()
            print("e.g. python -m f1sim.traffic 2024 Monza LEC \"M 20 H\"  or  "
                  "python -m f1sim.traffic 2024 Monza --check")
            return 2
        race = load_race(args.year, args.place)
        if args.check:
            if args.driver is not None:
                print("--check runs every driver; leave out the driver and strategy")
                return 2
            measures, _ = collect_measures(_years())
            others = [m for m in measures if m.name != race.name]
            params = fit_params(others, terms)
            print(format_check(check_race(race, params, args.runs, args.seed,
                                          covers=args.covers, blue_flags=args.blue_flags),
                               len(others)))
            return 0
        if args.driver is None or args.strategy is None:
            print("Give a driver and a strategy, e.g. 2024 Monza LEC \"M 20 H\" (or --check)")
            return 2
        from f1sim.compare import parse_strategy
        model = fit_tyre_model(race)
        d = find_driver(race, args.driver)
        why = _not_classified(race, d)
        if why:
            raise ValueError(f"{_who(race, d)} {why}; only classified drivers can be raced "
                             "to the flag")
        start = race_start(race)
        yours = parse_strategy(args.strategy, laps=completed_laps(race, d),
                               fitted=model.compounds, first_lap=start.lap)
        params = None
        if terms is not None and tuple(terms) != tuple(PASS_FEATURES):
            params = fit_params(collect_measures(_years())[0], terms)
        print(format_what_if(what_if(race, model, d, yours, params, runs=args.runs,
                                     seed=args.seed, covers=args.covers,
                                     blue_flags=args.blue_flags)))
    except (LookupError, OpenF1Error, ValueError) as error:
        print(_ascii(str(error)))
        return 1
    return 0


# --------------------------------------------------------------------------
# Measured numbers (regenerate with --measure --code and paste over this block)
# --------------------------------------------------------------------------

# Measured by: python -m f1sim.traffic --measure --code   (2023-2026, run 2026-12-14)
MEASURED_PARAMS = TrafficParams(
    dirty_loss=0.1522, dirty_stderr=0.0327, dirty_races=82,
    follow_gap=0.665, held_laps=7932,
    pass_a=-3.2118, pass_a_stderr=0.0445, pass_b=1.0405, pass_b_stderr=0.0366,
    chances=17449, passes=2299, races=82, years='2023-2026',
    circuits={
        'Austin': CircuitPassing(-2.6158, 0.1251, 105, 531, 4),
        'Baku': CircuitPassing(-3.6126, 0.1211, 90, 930, 4),
        'Catalunya': CircuitPassing(-2.5220, 0.1108, 145, 651, 4),
        'Hungaroring': CircuitPassing(-3.5620, 0.1190, 119, 900, 4),
        'Imola': CircuitPassing(-3.5494, 0.1556, 68, 498, 2),
        'Interlagos': CircuitPassing(-3.2335, 0.1524, 64, 421, 2),
        'Jeddah': CircuitPassing(-3.2641, 0.1385, 74, 624, 3),
        'Kuala Lumpur': CircuitPassing(-2.2251, 0.2127, 41, 166, 1),
        'Las Vegas': CircuitPassing(-2.5748, 0.0873, 198, 1042, 4),
        'Lusail': CircuitPassing(-3.2948, 0.1403, 79, 688, 4),
        'Madring': CircuitPassing(-4.9284, 0.3661, 10, 158, 1),
        'Melbourne': CircuitPassing(-3.1761, 0.1625, 56, 478, 3),
        'Mexico City': CircuitPassing(-2.9528, 0.1063, 149, 1041, 4),
        'Miami': CircuitPassing(-2.9718, 0.1208, 101, 756, 4),
        'Monte Carlo': CircuitPassing(-7.3578, 0.3079, 13, 1007, 3),
        'Montreal': CircuitPassing(-3.8090, 0.1410, 67, 751, 3),
        'Monza': CircuitPassing(-2.9508, 0.1064, 137, 965, 4),
        'Sakhir': CircuitPassing(-2.6267, 0.1262, 92, 630, 3),
        'Shanghai': CircuitPassing(-2.6290, 0.1311, 91, 560, 3),
        'Silverstone': CircuitPassing(-2.6602, 0.1762, 43, 386, 2),
        'Singapore': CircuitPassing(-4.1197, 0.1351, 80, 927, 4),
        'Spa-Francorchamps': CircuitPassing(-2.7740, 0.1636, 56, 357, 2),
        'Spielberg': CircuitPassing(-2.9265, 0.1158, 116, 813, 4),
        'Suzuka': CircuitPassing(-2.9561, 0.1206, 107, 745, 4),
        'Yas Marina Circuit': CircuitPassing(-2.4408, 0.1072, 144, 761, 4),
        'Zandvoort': CircuitPassing(-4.0243, 0.1590, 54, 663, 2),
    },
    pass_age=0.0559, pass_age_stderr=0.0036, pass_close=1.6241, pass_close_stderr=0.0520,
    blue_leader=0.1455, blue_leader_stderr=0.0751, blue_leader_laps=157,
    blue_lapped=1.4904, blue_lapped_stderr=0.1166, blue_lapped_laps=113, blue_races=14,
    cover_ahead=(0.1196, 0.2379, 0.2714),
    cover_behind=(0.0667, 0.1138, 0.0000), cover_events=1224,
)


if __name__ == "__main__":
    raise SystemExit(main())
