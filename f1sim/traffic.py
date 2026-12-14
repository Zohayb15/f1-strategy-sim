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
                ``MIN_CIRCUIT_PASSES`` passes or more.

All rules here were set before any result was looked at. Gaps come from the
lap start times in OpenF1's ``laps`` (the moment each car crosses the line),
so nothing else is downloaded.

Simulate (``GhostField``): the other cars run their real race, lap by lap,
at their real line-crossing times and real stops ("ghosts"). Your car runs a
strategy from the tyre model at its free-air pace, loses the dirty-air time
when it starts a lap close behind a car, and when it catches a car it gets by
with the measured chance, else it is held ``follow_gap`` behind it. A ghost
that catches your car is held the same way, and keeps the time it lost.
Passes are random, so the race is run many times (``runs``) and the result
is a spread of finishing positions.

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

RULES = (
    f"free air: the lap starts >= {FREE_AIR_GAP:g} s behind the car ahead on the same lap "
    f"(or leading); dirty air: < {DIRTY_AIR_GAP:g} s, with the car ahead predicted at least "
    f"as fast; a pass chance: a green lap started < {ENCOUNTER_GAP:g} s behind, neither car "
    f"on an in- or out-lap; own free-air pace with >= {MIN_FREE_LAPS} free-air laps; a race "
    f"counts for dirty air with >= {MIN_RACE_FOLLOW_LAPS} dirty-air laps; a circuit gets its "
    f"own passing shift with >= {MIN_CIRCUIT_PASSES} passes"
)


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
            encounters.append(Encounter(d, a, n, g, theirs - mine, passed))
            if not passed and theirs > mine and g < DIRTY_AIR_GAP:
                held.append(f.cross[d][n] - f.cross[a][n])
    return RaceMeasure(race.name, int(race.session.get("year") or 0), _circuit(race.session),
                       laps, held, encounters)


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
    """Dirty air, following gap and passing, measured over many races.

    The chance of getting by on a lap started less than ``ENCOUNTER_GAP``
    behind is 1 / (1 + exp(-(a + b x))), x = how much faster the car is in
    free air, s/lap. ``a`` is the circuit's own (``circuits``) when it has
    ``MIN_CIRCUIT_PASSES`` passes or more, else the pooled ``pass_a``.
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

    def pass_chance(self, advantage: float, circuit: str | None = None) -> float:
        a = self.intercept(circuit)[0]
        z = max(-35.0, min(35.0, a + self.pass_b * advantage))
        return 1.0 / (1.0 + math.exp(-z))

    def even_odds(self, circuit: str | None = None) -> float:
        """Free-air advantage, s/lap, that gives a 50 % chance per lap."""
        return -self.intercept(circuit)[0] / self.pass_b


def fit_params(measures: Sequence[RaceMeasure]) -> TrafficParams:
    """Pool ``measures`` into ``TrafficParams``. Raises ValueError with too little data."""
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
    a, b, sa, sb = _logistic([e.advantage for e in enc], [e.passed for e in enc])
    circuits = {}
    for circuit in sorted({m.circuit for m in measures}):
        es = [e for m in measures if m.circuit == circuit for e in m.encounters]
        races = sum(1 for m in measures if m.circuit == circuit)
        passes = sum(e.passed for e in es)
        try:
            ac, _, sac, _ = _logistic([e.advantage for e in es], [e.passed for e in es],
                                      b_fixed=b, a0=a)
        except ValueError:
            continue
        circuits[circuit] = CircuitPassing(ac, sac, passes, len(es), races)
    years = sorted({m.year for m in measures})
    span = f"{years[0]}-{years[-1]}" if len(years) > 1 else str(years[0])
    return TrafficParams(mean, sd / math.sqrt(len(dirty)), len(dirty), _median(held), len(held),
                         a, sa, b, sb, len(enc), sum(e.passed for e in enc), len(measures), span,
                         circuits)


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
    lines += ["    },", ")"]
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


class GhostField:
    """The other cars of one race, replayed at their real crossing times.

    ``field``: the race's ``Field`` (crossings, stops, free-air predictions).
    ``params``: the measured traffic numbers; ``circuit`` picks the passing
    shift (default the race's own circuit).
    """

    def __init__(self, field: Field, params: TrafficParams, circuit: str | None = None,
                 exclude: int | None = None) -> None:
        self.field = field
        self.params = params
        self.circuit = _circuit(field.race.session) if circuit is None else circuit
        race = field.race
        self.ghosts: list[Ghost] = []
        for d in field.drivers:
            if d == exclude:
                continue
            pred = {n: p for n in field.cross[d] if (p := field.predict(d, n)) is not None}
            self.ghosts.append(Ghost(d, _who(race, d), field.cross[d],
                                     field.ins[d] | field.outs[d], pred,
                                     completed_laps(race, d), _not_classified(race, d) is None))

    @classmethod
    def from_ghosts(cls, ghosts: Sequence[Ghost], params: TrafficParams,
                    circuit: str | None = None) -> "GhostField":
        """A field of hand-made ghosts, with no race behind it (for tests and
        experiments): ``run`` and ``finish_position`` work, ``make_plan`` and
        ``run_plan`` need a real ``Field``."""
        out = cls.__new__(cls)
        out.field, out.params, out.circuit, out.ghosts = None, params, circuit, list(ghosts)
        return out

    def field_lap(self, lap: int) -> float | None:
        """Median real lap time on ``lap`` of the cars not pitting on it."""
        times = [g.cross[lap] - g.cross[lap - 1] for g in self.ghosts
                 if lap in g.cross and lap - 1 in g.cross and lap not in g.pits]
        return _median(times) if times else None

    def finish_position(self, laps: int, end_time: float,
                        delays: Mapping[int, float] | None = None) -> int:
        """Position among classified cars for a car that crossed the line for
        the last time on lap ``laps`` at ``end_time``."""
        delays = delays or {}
        ahead = 0
        for g in self.ghosts:
            if not g.classified:
                continue
            if g.laps > laps:
                ahead += 1
            elif g.laps == laps:
                end = g.cross.get(laps)
                if end is not None and end + delays.get(g.driver_number, 0.0) < end_time:
                    ahead += 1
        return ahead + 1

    def run(self, plan: UserPlan, rng: random.Random) -> Run:
        """Race ``plan`` through the ghosts once (see the module docstring)."""
        p = self.params
        follow, dirty = p.follow_gap, p.dirty_loss
        delay: dict[int, float] = {}
        u = plan.anchor_time
        lost = 0.0
        passes = passed_by = 0
        rejoins: list[Rejoin] = []
        lap_times: dict[int, float] = {}
        stops = set(plan.stops)

        def chance(adv: float) -> float:
            return p.pass_chance(adv, self.circuit)

        for n in range(plan.anchor_lap + 1, plan.laps + 1):
            running = [g for g in self.ghosts if n in g.cross and n - 1 in g.cross]
            start = {g.driver_number: g.cross[n - 1] + delay.get(g.driver_number, 0.0)
                     for g in running}
            ahead = sorted((g for g in running if start[g.driver_number] < u),
                           key=lambda g: -start[g.driver_number])
            behind = sorted((g for g in running if start[g.driver_number] >= u),
                            key=lambda g: start[g.driver_number])
            neutral = n in plan.neutral
            mine_pits = n in plan.pits
            pace = plan.pace.get(n, plan.free[n])
            lap = plan.free[n]
            if ahead and not neutral and not mine_pits and n not in ahead[0].pits \
                    and u - start[ahead[0].driver_number] < DIRTY_AIR_GAP:
                lap += dirty
                lost += dirty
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
                    if not neutral and rng.random() < chance(their_pace(g) - pace):
                        passes += 1
                        continue
                    lost += e + follow - new_u
                    new_u = e + follow
                    break
                # Ghosts that catch your car, or a car your car held up.
                blockers: list[tuple[float, float]] = [(new_u, pace)]
                for g in behind:
                    if n in g.pits:
                        continue
                    e = end(g)
                    held = False
                    for b_end, b_pace in reversed(blockers):
                        if e >= b_end + follow:
                            break
                        if not neutral and rng.random() < chance(b_pace - their_pace(g)):
                            if b_end == new_u and e < new_u:
                                passed_by += 1
                            continue
                        shift = b_end + follow - e
                        delay[g.driver_number] = delay.get(g.driver_number, 0.0) + shift
                        e += shift
                        held = True
                        break
                    if held:
                        blockers.append((e, their_pace(g)))
            lap_times[n] = new_u - u
            u = new_u
            if n - 1 in stops:
                rejoins.append(self._rejoin(n - 1, n, u, delay))
        return Run(u, self.finish_position(plan.laps, u, delay), lost, passes, passed_by,
                   rejoins, lap_times)

    def _rejoin(self, pit_lap: int, lap: int, when: float,
                delay: Mapping[int, float]) -> Rejoin:
        ends = sorted((g.cross[lap] + delay.get(g.driver_number, 0.0), g.acronym)
                      for g in self.ghosts if lap in g.cross)
        before = [(t, who) for t, who in ends if t < when]
        after = [(t, who) for t, who in ends if t >= when]
        return Rejoin(pit_lap, len(before) + 1,
                      (before[-1][1], when - before[-1][0]) if before else None,
                      (after[0][1], after[0][0] - when) if after else None)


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


def make_plan(ghosts: GhostField, sim: Simulator, driver_number: int, strategy: Strategy,
              laps: int, anchor_lap: int, anchor_time: float) -> UserPlan:
    """Your car's plan: ``sim`` (at free-air pace) from ``anchor_lap`` + 1 to
    ``laps``. On a safety car / VSC / red flag lap the car runs at the
    field's median real lap time (plus any pit loss) instead of its racing pace."""
    if anchor_lap < sim.start_lap:
        raise ValueError(f"the anchor lap {anchor_lap} is before the race start lap "
                         f"{sim.start_lap}")
    if anchor_lap >= laps:
        raise ValueError(f"nothing to simulate after lap {anchor_lap} of {laps}")
    result = sim.simulate(driver_number, strategy, laps=laps)
    rows = {r.lap_number: r for r in result.laps}
    neutral = ghosts.field.neutral.get(driver_number, set())
    free, pace = {}, {}
    for n in range(anchor_lap + 1, laps + 1):
        row = rows[n]
        pace[n] = sim.model.lap_time(driver_number, row.compound, row.tyre_age, n)
        t = row.lap_time
        if n in neutral:
            slow = ghosts.field_lap(n)
            if slow is not None:
                t = slow + (row.lap_time - pace[n])
        free[n] = t
    pits = set(strategy.pit_laps) | {p + 1 for p in strategy.pit_laps}
    stops = tuple(p for p in strategy.pit_laps if p + 1 > anchor_lap)
    return UserPlan(driver_number, anchor_lap, anchor_time, laps, free, pace, pits,
                    set(neutral), stops)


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
            f: Field | None = None) -> WhatIf:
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
                     start_loss=std.start_loss, start=std.start)
    ghosts = GhostField(f, params, exclude=d)
    real_plan = make_plan(ghosts, free, d, real, laps, anchor, cross[anchor])
    your_plan = make_plan(ghosts, free, d, yours, laps, anchor, cross[anchor] + shift)
    clean_end = cross[anchor] + shift + sum(r.lap_time for r in mine.laps
                                            if r.lap_number > anchor)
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
               runs: int, seed: int) -> CheckRow:
    cross = f.cross.get(d, {})
    if anchor not in cross or laps not in cross:
        raise ValueError(f"no line crossing for lap {anchor} or {laps}")
    ghosts = GhostField(f, params, exclude=d)
    free_sim = Simulator(race, free_air_model(f, model), pit_loss=std.pit_loss,
                         start_loss=std.start_loss, start=std.start)
    plan = make_plan(ghosts, free_sim, d, strategy, laps, anchor, cross[anchor])
    out = run_plan(ghosts, plan, strategy, runs, seed)
    clean = std.simulate(d, strategy, laps=laps)
    clean_end = cross[anchor] + sum(r.lap_time for r in clean.laps if r.lap_number > anchor)
    real_end = cross[laps]
    real_pos = out.real_position
    return CheckRow(d, _who(race, d), mode, anchor, laps, real_pos, _official(race, d),
                    ghosts.finish_position(laps, clean_end), clean_end - real_end,
                    out.no_traffic_position, out.no_traffic_end - real_end,
                    out.most_likely_position, out.chance_of(real_pos),
                    out.median_end - real_end, out.median_lost)


def check_race(race: Race, params: TrafficParams, runs: int = SIM_RUNS, seed: int = 1,
               holdout: bool = True,
               progress: Callable[[str], None] | None = None) -> Check:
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
                                   "replay", runs, seed))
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
                                   params, "holdout", runs, seed))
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
            f"s/lap faster in free air ({params.intercept(circuit)[1]})."]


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
    if notes:
        lines += ["", "Left out:"] + [f"  {_ascii(n)}" for n in notes]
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
    parser.add_argument("--runs", type=int, default=SIM_RUNS,
                        help=f"races per strategy (default {SIM_RUNS})")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.runs < 1:
        print("--runs must be at least 1")
        return 2
    try:
        if args.measure:
            if args.year is not None:
                print("--measure takes no race: it uses every cached dry race")
                return 2
            measures, notes = collect_measures(_years())
            params = fit_params(measures)
            print(format_measure(measures, params, notes))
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
            params = fit_params(others)
            print(format_check(check_race(race, params, args.runs, args.seed), len(others)))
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
        print(format_what_if(what_if(race, model, d, yours, runs=args.runs, seed=args.seed)))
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
    pass_a=-2.4775, pass_a_stderr=0.0317, pass_b=1.3600, pass_b_stderr=0.0329,
    chances=17449, passes=2299, races=82, years='2023-2026',
    circuits={
        'Austin': CircuitPassing(-2.1421, 0.1182, 105, 531, 4),
        'Baku': CircuitPassing(-2.6562, 0.1150, 90, 930, 4),
        'Catalunya': CircuitPassing(-1.8593, 0.1027, 145, 651, 4),
        'Hungaroring': CircuitPassing(-2.8116, 0.1056, 119, 900, 4),
        'Imola': CircuitPassing(-2.6205, 0.1387, 68, 498, 2),
        'Interlagos': CircuitPassing(-2.1301, 0.1422, 64, 421, 2),
        'Jeddah': CircuitPassing(-2.4377, 0.1304, 74, 624, 3),
        'Kuala Lumpur': CircuitPassing(-1.6391, 0.2012, 41, 166, 1),
        'Las Vegas': CircuitPassing(-1.6445, 0.0848, 198, 1042, 4),
        'Lusail': CircuitPassing(-2.8145, 0.1342, 79, 688, 4),
        'Madring': CircuitPassing(-4.8394, 0.3567, 10, 158, 1),
        'Melbourne': CircuitPassing(-2.4576, 0.1535, 56, 478, 3),
        'Mexico City': CircuitPassing(-2.3271, 0.0947, 149, 1041, 4),
        'Miami': CircuitPassing(-2.1503, 0.1139, 101, 756, 4),
        'Monte Carlo': CircuitPassing(-6.4839, 0.2942, 13, 1007, 3),
        'Montreal': CircuitPassing(-2.7505, 0.1354, 67, 751, 3),
        'Monza': CircuitPassing(-2.1347, 0.0977, 137, 965, 4),
        'Sakhir': CircuitPassing(-2.1145, 0.1187, 92, 630, 3),
        'Shanghai': CircuitPassing(-1.9630, 0.1234, 91, 560, 3),
        'Silverstone': CircuitPassing(-2.2386, 0.1681, 43, 386, 2),
        'Singapore': CircuitPassing(-3.6260, 0.1291, 80, 927, 4),
        'Spa-Francorchamps': CircuitPassing(-2.3255, 0.1558, 56, 357, 2),
        'Spielberg': CircuitPassing(-2.1912, 0.1063, 116, 813, 4),
        'Suzuka': CircuitPassing(-2.2384, 0.1113, 107, 745, 4),
        'Yas Marina Circuit': CircuitPassing(-1.9889, 0.1001, 144, 761, 4),
        'Zandvoort': CircuitPassing(-2.9106, 0.1473, 54, 663, 2),
    },
)


if __name__ == "__main__":
    raise SystemExit(main())
