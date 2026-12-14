"""Rebuild one driver's race from a tyre strategy, and check it against reality.

Each lap is the tyre model's clean-air lap time for that driver, compound,
tyre age and lap number. On top of that:

    lap 1      + start loss  (race-wide median of real lap 1 minus model lap 1)
    in-lap     + in-lap pit loss   (race-wide median over green-flag stops)
    out-lap    + out-lap pit loss

A pit lap is the IN-lap, the lap that ends in the pit lane, as in OpenF1.
There is no traffic, no overtaking and no safety car in here; ``simulate``
takes optional per-lap slowdowns and per-stop pit-loss overrides so a later
safety-car piece can add them.

Usage:
    from f1sim.data import load_race
    from f1sim.tyres import fit_tyre_model
    from f1sim.sim import Simulator, Strategy

    race = load_race(2024, "Monza")
    sim = Simulator(race, fit_tyre_model(race))
    result = sim.simulate(16, Strategy(["MEDIUM", "HARD"], [15]))
    result.total_time

Command line:
    python -m f1sim.sim 2024 Monza          # pit loss, replay and holdout check
    python -m f1sim.sim 2024 Monza LEC      # one driver, lap by lap
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field, replace
from typing import Mapping, Sequence

from f1sim.data import OpenF1Error, Race, load_race
from f1sim.tyres import (DRY_COMPOUNDS, TyreModel, _median, clean_laps, fit_tyre_model,
                         neutral_laps, sc_laps)

KNOWN_COMPOUNDS = DRY_COMPOUNDS + ("INTERMEDIATE", "WET")

# Holdout: the held-out driver's pace comes from at least this many clean laps
# of their first stint.
MIN_FIRST_STINT_LAPS = 5


# --------------------------------------------------------------------------
# Strategy
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Strategy:
    """Tyre compounds in order, and the laps the driver pits on.

    ``pit_laps`` are IN-laps: the stint on ``compounds[k + 1]`` starts on lap
    ``pit_laps[k] + 1``. ``start_ages`` is the tyre age on the first lap of
    each stint (0 = new; default all 0). Lists are stored as tuples.
    """

    compounds: Sequence[str]
    pit_laps: Sequence[int] = ()
    start_ages: Sequence[int] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.compounds, str):
            raise ValueError("compounds must be a list such as ['MEDIUM', 'HARD'], not a string")
        compounds = tuple(str(c).strip().upper() for c in self.compounds)
        if not compounds:
            raise ValueError("a strategy needs at least one compound")
        unknown = [c for c in compounds if c not in KNOWN_COMPOUNDS]
        if unknown:
            raise ValueError(f"unknown compound {unknown[0]!r}; expected one of "
                             + ", ".join(KNOWN_COMPOUNDS))

        pit_laps = tuple(self.pit_laps)
        if len(pit_laps) != len(compounds) - 1:
            raise ValueError(f"{len(compounds)} compound(s) need {len(compounds) - 1} pit "
                             f"lap(s), got {len(pit_laps)}")
        for lap in pit_laps:
            if isinstance(lap, bool) or not isinstance(lap, int):
                raise ValueError(f"pit lap {lap!r} is not a whole lap number")
            if lap < 1:
                raise ValueError(f"pit lap {lap} is before lap 1")
        for a, b in zip(pit_laps, pit_laps[1:]):
            if b <= a:
                raise ValueError(f"pit laps must be strictly increasing, got {a} then {b}")

        ages = (0,) * len(compounds) if self.start_ages is None else tuple(self.start_ages)
        if len(ages) != len(compounds):
            raise ValueError(f"{len(compounds)} compound(s) need {len(compounds)} start "
                             f"age(s), got {len(ages)}")
        for age in ages:
            if isinstance(age, bool) or not isinstance(age, int) or age < 0:
                raise ValueError(f"tyre start age {age!r} must be a whole number >= 0")

        object.__setattr__(self, "compounds", compounds)
        object.__setattr__(self, "pit_laps", pit_laps)
        object.__setattr__(self, "start_ages", ages)

    def check_laps(self, laps: int) -> None:
        """Raise ValueError unless every pit lap fits a race of ``laps`` laps.

        An in-lap needs an out-lap after it, so the last allowed pit lap is
        ``laps - 1``.
        """
        if laps < 1:
            raise ValueError(f"a race needs at least 1 lap, got {laps}")
        for lap in self.pit_laps:
            if lap >= laps:
                raise ValueError(f"pit lap {lap} is not inside a {laps}-lap race "
                                 f"(pit laps must be 1 to {laps - 1})")

    def stints(self, laps: int) -> list[tuple[str, int, int, int]]:
        """(compound, first lap, last lap, start age) for each stint."""
        self.check_laps(laps)
        starts = [1] + [p + 1 for p in self.pit_laps]
        ends = list(self.pit_laps) + [laps]
        return list(zip(self.compounds, starts, ends, self.start_ages))

    def uses_two_dry_compounds(self) -> bool:
        """True if at least two different dry compounds are used (the F1 rule
        for a dry race). The simulator does not enforce it."""
        return len({c for c in self.compounds if c in DRY_COMPOUNDS}) >= 2

    def label(self) -> str:
        """Short text such as 'MEDIUM 15 HARD'."""
        parts = [self.compounds[0]]
        for lap, compound in zip(self.pit_laps, self.compounds[1:]):
            parts += [str(lap), compound]
        return " ".join(parts)


def _who(race: Race, driver_number: int) -> str:
    d = race.driver(driver_number) or {}
    return d.get("name_acronym") or f"#{driver_number}"


def completed_laps(race: Race, driver_number: int) -> int:
    """Laps the driver completed: session_result if present, else lap rows."""
    for r in race.session_result:
        if r.get("driver_number") == driver_number and r.get("number_of_laps") is not None:
            return int(r["number_of_laps"])
    numbers = [lap["lap_number"] for lap in race.laps_for(driver_number)
               if lap.get("lap_number") is not None and lap.get("lap_duration")]
    return max(numbers, default=0)


def real_strategy(race: Race, driver_number: int, laps: int | None = None,
                  notes: list[str] | None = None) -> Strategy:
    """The strategy the driver really ran, from the OpenF1 stints.

    Covers laps 1 to ``laps`` (default: the laps the driver completed). A
    stint boundary is a pit stop on the lap before the new stint starts.
    Messy data is handled where the fix is safe, and each fix is appended to
    ``notes`` if given: gaps between stints, a missing tyre age (taken as 0),
    a stint split with no pit stop and no tyre change (merged), a pit stop
    with no tyre change (not simulated). Raises ValueError when the strategy
    cannot be built (no stints, a stint with no start lap or an unknown
    compound, the first stint not starting on lap 1, two stints on one lap).
    """
    who = _who(race, driver_number)
    notes = [] if notes is None else notes
    laps = completed_laps(race, driver_number) if laps is None else laps
    if laps < 1:
        raise ValueError(f"{who}: completed no laps")
    stints = race.stints_for(driver_number)
    if not stints:
        raise ValueError(f"{who}: no tyre stints in the data")
    for s in stints:
        if s.get("lap_start") is None:
            raise ValueError(f"{who}: stint {s.get('stint_number')} has no start lap")
    stints = sorted(stints, key=lambda s: (s["lap_start"], s.get("stint_number") or 0))
    stints = [s for s in stints if s["lap_start"] <= laps]
    if not stints or stints[0]["lap_start"] != 1:
        first = stints[0]["lap_start"] if stints else None
        raise ValueError(f"{who}: the first stint starts on lap {first}, not lap 1")

    pit_rows = {p["lap_number"] for p in race.pits_for(driver_number)
                if p.get("lap_number") is not None}
    out_laps = {lap["lap_number"] for lap in race.laps_for(driver_number)
                if lap.get("is_pit_out_lap")}

    compounds: list[str] = []
    pit_laps: list[int] = []
    ages: list[int] = []
    prev = None
    for s in stints:
        start, end = s["lap_start"], s.get("lap_end")
        compound = str(s.get("compound") or "").strip().upper()
        if compound not in KNOWN_COMPOUNDS:
            raise ValueError(f"{who}: stint {s.get('stint_number')} (from lap {start}) has "
                             f"compound {compound or 'missing'}; cannot build the strategy")
        age = s.get("tyre_age_at_start")
        if age is None:
            notes.append(f"{who}: stint from lap {start} has no tyre age; taken as 0 (new).")
            age = 0
        if prev is not None:
            if start == prev["lap_start"]:
                raise ValueError(f"{who}: two stints start on lap {start}")
            prev_end = prev.get("lap_end")
            if prev_end is not None and prev_end < start - 1:
                notes.append(f"{who}: laps {prev_end + 1}-{start - 1} are in no stint; "
                             "taken as the earlier tyre.")
            elif prev_end is not None and prev_end >= start:
                notes.append(f"{who}: stints overlap on laps {start}-{prev_end}; the later "
                             "stint starts on its own start lap.")
            pit = start - 1
            stopped = pit in pit_rows or start in out_laps
            if not stopped and compound == compounds[-1]:
                notes.append(f"{who}: stint split on lap {start} with no pit stop and the same "
                             "compound; treated as one stint.")
                prev = s
                continue
            if not stopped:
                notes.append(f"{who}: compound changes on lap {start} but no pit stop is "
                             f"recorded; treated as a stop on lap {pit}.")
            pit_laps.append(pit)
        compounds.append(compound)
        ages.append(int(age))
        prev = s

    for lap in sorted(pit_rows - set(pit_laps)):
        if lap < laps:
            notes.append(f"{who}: pit stop on lap {lap} with no tyre change in the stint data "
                         "(e.g. a penalty or repair); not simulated.")
    return Strategy(compounds, pit_laps, ages)


# --------------------------------------------------------------------------
# Pit loss and start loss
# --------------------------------------------------------------------------

@dataclass
class PitLoss:
    """Extra seconds of a pit stop versus the model's clean laps.

    ``in_lap`` and ``out_lap`` are medians over the field's green-flag stops,
    and ``total`` is their sum (what one stop costs in the simulator).

    ``spread`` is how much one stop varies: 1.4826 x the median absolute
    deviation of the per-stop totals (in-lap + out-lap loss), a robust standard
    deviation. ``total_stderr`` is how well the field's typical stop is known:
    1.2533 x spread / sqrt(stops_used), the large-sample standard error of a
    median for normally spread data. ``total`` is the sum of two medians rather
    than the median of the totals, so this is an approximation. Both are 0
    when not measured (e.g. a ``PitLoss`` built by hand).
    """

    in_lap: float
    out_lap: float
    total: float
    stops_used: int
    excluded: dict[str, int] = field(default_factory=dict)
    spread: float = 0.0
    total_stderr: float = 0.0


@dataclass
class StartLoss:
    """Extra seconds of lap 1 (standing start) versus the model's lap 1."""

    seconds: float
    drivers_used: int


def _lap_times(race: Race, driver_number: int) -> dict[int, float]:
    """lap number -> lap duration, first row per lap, laps with a time only."""
    times: dict[int, float] = {}
    for lap in race.laps_for(driver_number):
        n, t = lap.get("lap_number"), lap.get("lap_duration")
        if n is not None and t and n not in times:
            times[n] = float(t)
    return times


def estimate_pit_loss(race: Race, model: TyreModel, exclude_drivers=()) -> PitLoss:
    """Median in-lap and out-lap time lost to a pit stop, from this race.

    Uses every stop of every driver with a fitted pace, except stops whose in-
    or out-lap ran under a safety car / VSC / red flag or was the restart lap
    (``tyres.neutral_laps``), stops on lap 1, stops whose in- or out-lap has no
    time, and stops onto or off an unfitted compound.

    Always measured against the model as fitted (``model.unadjusted()``), so an
    assumed temperature change does not move the pit loss.
    """
    model = model.unadjusted()
    held = set(exclude_drivers)
    ins: list[float] = []
    outs: list[float] = []
    excluded: dict[str, int] = {}

    def skip(reason: str) -> None:
        excluded[reason] = excluded.get(reason, 0) + 1

    for d in sorted(model.driver_pace):
        if d in held:
            continue
        try:
            strategy = real_strategy(race, d)
        except ValueError:
            continue
        times = _lap_times(race, d)
        near = neutral_laps(race, d)
        stints = strategy.stints(completed_laps(race, d))
        for k, pit in enumerate(strategy.pit_laps):
            c_in, start_in, _, age_in = stints[k]
            c_out, _, _, age_out = stints[k + 1]
            if pit == 1:
                skip("in-lap is lap 1 (start)")
            elif pit in near or pit + 1 in near:
                skip("safety car / VSC nearby")
            elif pit not in times or pit + 1 not in times:
                skip("no lap time")
            elif c_in not in model.compounds or c_out not in model.compounds:
                skip("unfitted compound")
            else:
                ins.append(times[pit] - model.lap_time(d, c_in, age_in + pit - start_in, pit))
                outs.append(times[pit + 1] - model.lap_time(d, c_out, age_out, pit + 1))
    if not ins:
        raise ValueError(f"{race.name}: no green-flag pit stops to measure the pit loss from")
    in_lap, out_lap = _median(ins), _median(outs)
    totals = [a + b for a, b in zip(ins, outs)]
    mid = _median(totals)
    spread = 1.4826 * _median([abs(t - mid) for t in totals])
    stderr = 1.2533 * spread / math.sqrt(len(totals))
    return PitLoss(in_lap, out_lap, in_lap + out_lap, len(ins), excluded, spread, stderr)


def estimate_start_loss(race: Race, model: TyreModel, exclude_drivers=()) -> StartLoss:
    """Median over drivers of real lap 1 minus model lap 1.

    Leaves out drivers with no lap 1 time, who pitted on lap 1, whose lap 1 was
    neutralised, or who started on an unfitted compound. Measured against the
    model as fitted (``model.unadjusted()``).
    """
    model = model.unadjusted()
    if 1 in sc_laps(race):
        raise ValueError(f"{race.name}: lap 1 ran under a safety car / VSC / red flag; "
                         "no standing-start loss can be measured")
    held = set(exclude_drivers)
    losses = []
    for d in sorted(model.driver_pace):
        if d in held:
            continue
        try:
            strategy = real_strategy(race, d)
        except ValueError:
            continue
        lap1 = _lap_times(race, d).get(1)
        if lap1 is None or (strategy.pit_laps and strategy.pit_laps[0] == 1) \
                or 1 in neutral_laps(race, d):
            continue
        compound = strategy.compounds[0]
        if compound not in model.compounds:
            continue
        losses.append(lap1 - model.lap_time(d, compound, strategy.start_ages[0], 1))
    if not losses:
        raise ValueError(f"{race.name}: no usable lap 1 times to measure the start loss from")
    return StartLoss(_median(losses), len(losses))


# --------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------

@dataclass
class SimLap:
    lap_number: int
    compound: str
    tyre_age: int
    lap_time: float
    kind: str           # "start", "normal", "in", "out", or e.g. "start+in", "out+in"


@dataclass
class SimResult:
    driver_number: int
    strategy: Strategy
    n_laps: int
    total_time: float
    laps: list[SimLap]  # empty if simulate(..., keep_laps=False)

    def time_between(self, first: int, last: int) -> float:
        """Sum of simulated lap times from lap ``first`` to ``last``, inclusive."""
        return sum(row.lap_time for row in self.laps if first <= row.lap_number <= last)


class Simulator:
    """Holds one race's model, pit loss and start loss; ``simulate`` is cheap.

    Pass ``pit_loss`` / ``start_loss`` to use your own numbers; otherwise they
    are estimated from the race (leaving out ``exclude_drivers``).
    """

    def __init__(self, race: Race, model: TyreModel, pit_loss: PitLoss | None = None,
                 start_loss: StartLoss | None = None, exclude_drivers=()) -> None:
        self.race = race
        self.model = model
        self.pit_loss = pit_loss or estimate_pit_loss(race, model, exclude_drivers)
        self.start_loss = start_loss or estimate_start_loss(race, model, exclude_drivers)

    def simulate(self, driver_number: int, strategy: Strategy, laps: int | None = None,
                 lap_extra: Mapping[int, float] | None = None,
                 lap_factor: Mapping[int, float] | None = None,
                 pit_loss_override: Mapping[int, float] | None = None,
                 keep_laps: bool = True) -> SimResult:
        """Simulate ``strategy`` for one driver over ``laps`` laps.

        ``laps``: laps to run (default the full race; lapped drivers run fewer).
        Hooks for a safety-car piece, all keyed by lap number:
          ``lap_factor``  multiplies that lap's clean model time (e.g. 1.4 under
                          a safety car), before any start or pit loss is added;
          ``lap_extra``   seconds added to that lap;
          ``pit_loss_override`` total seconds for a stop whose IN-lap is that
                          lap, split between in- and out-lap like the race's
                          estimate. Keys that are not pit laps of this strategy
                          are ignored, so one mapping (e.g. every safety-car
                          lap) can serve every strategy.
        Raises ValueError for an unfitted driver or compound, or pit laps
        outside the race.
        """
        model = self.model
        n_laps = model.total_laps if laps is None else laps
        strategy.check_laps(n_laps)
        if driver_number not in model.driver_pace:
            raise ValueError(f"driver {driver_number} has no fitted pace in {model.race_name}")
        missing = [c for c in strategy.compounds if c not in model.compounds]
        if missing:
            fitted = ", ".join(model.compounds) or "none"
            raise ValueError(f"{missing[0]} was not fitted for {model.race_name} (fitted: "
                             f"{fitted}), so a {missing[0]} stint cannot be simulated")

        pl = self.pit_loss
        share_in = pl.in_lap / pl.total if pl.total else 0.5
        in_loss: dict[int, float] = {}
        out_loss: dict[int, float] = {}
        for pit in strategy.pit_laps:
            if pit_loss_override and pit in pit_loss_override:
                total = float(pit_loss_override[pit])
                a, b = total * share_in, total * (1.0 - share_in)
            else:
                a, b = pl.in_lap, pl.out_lap
            in_loss[pit] = a
            out_loss[pit + 1] = b

        pace = model.driver_pace[driver_number]
        fuel = model.fuel_per_lap
        start = self.start_loss.seconds
        rows: list[SimLap] = []
        total_time = 0.0
        for compound, first, last, age0 in strategy.stints(n_laps):
            fit = model.compounds[compound]
            base, deg = pace + fit.offset, fit.deg_per_lap
            for n in range(first, last + 1):
                age = age0 + n - first
                t = base + deg * age - fuel * n
                if lap_factor:
                    t *= lap_factor.get(n, 1.0)
                kinds = []
                if n == 1:
                    t += start
                    kinds.append("start")
                if n in out_loss:
                    t += out_loss[n]
                    kinds.append("out")
                if n in in_loss:
                    t += in_loss[n]
                    kinds.append("in")
                if lap_extra:
                    t += lap_extra.get(n, 0.0)
                total_time += t
                if keep_laps:
                    rows.append(SimLap(n, compound, age, t, "+".join(kinds) or "normal"))
        return SimResult(driver_number, strategy, n_laps, total_time, rows)


def simulate(race: Race, model: TyreModel, driver_number: int, strategy: Strategy,
             **options) -> SimResult:
    """One-off simulation. For many runs build a ``Simulator`` once instead;
    this estimates the pit and start losses again on every call."""
    return Simulator(race, model).simulate(driver_number, strategy, **options)


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def _result_row(race: Race, driver_number: int) -> dict | None:
    return next((r for r in race.session_result if r.get("driver_number") == driver_number),
                None)


def _not_classified(race: Race, driver_number: int) -> str | None:
    """Why the driver is not a classified finisher, or None if they are."""
    r = _result_row(race, driver_number)
    if r is None:
        return "no result"
    for flag, text in (("dsq", "disqualified"), ("dns", "did not start"),
                       ("dnf", "did not finish")):
        if r.get(flag):
            return text
    if r.get("position") is None:
        return "not classified"
    return None


def _penalties(race: Race, driver_number: int) -> list[str]:
    """Race control messages that give this car a penalty."""
    tag = f"CAR {driver_number} "
    return [_ascii(str(m.get("message"))) for m in race.race_control
            if "PENALTY" in str(m.get("message")) and tag in str(m.get("message"))
            and "UNDER INVESTIGATION" not in str(m.get("message"))
            and "NOTED" not in str(m.get("message"))]


def _ascii(text: str) -> str:
    return text.encode("ascii", "replace").decode("ascii")


def _stats(errors: list[float]) -> dict:
    absolute = [abs(e) for e in errors]
    return {"n": len(errors), "mean_abs": sum(absolute) / len(absolute),
            "median_abs": _median(absolute), "bias": sum(errors) / len(errors)}


def _compare(race: Race, driver_number: int, result: SimResult, first: int,
             last: int) -> tuple[float, float, int, float]:
    """(real time, simulated time, green laps, green error) over laps first..last.

    Green laps leave out the driver's safety car / VSC / red flag laps and the
    restart lap after each (``tyres.neutral_laps``). Raises ValueError if a
    real lap time is missing.
    """
    times = _lap_times(race, driver_number)
    missing = [n for n in range(first, last + 1) if n not in times]
    if missing:
        raise ValueError(f"no lap time for lap {missing[0]}")
    neutral = neutral_laps(race, driver_number)
    real = sim = green_error = 0.0
    green = 0
    for row in result.laps:
        if first <= row.lap_number <= last:
            t = times[row.lap_number]
            real += t
            sim += row.lap_time
            if row.lap_number not in neutral:
                green += 1
                green_error += row.lap_time - t
    return real, sim, green, green_error


@dataclass
class ReplayRow:
    driver_number: int
    acronym: str
    strategy: Strategy
    laps: int
    real_time: float       # sum of the driver's real lap durations
    sim_time: float
    green_laps: int        # laps not under a safety car / VSC / red flag (or restart)
    green_error: float     # simulated minus real over the green laps only
    official_time: float | None   # session_result duration, if given
    notes: list[str] = field(default_factory=list)

    @property
    def error(self) -> float:
        """Simulated minus real, in seconds."""
        return self.sim_time - self.real_time


def _worst(rows, key):
    return max(rows, key=lambda r: abs(key(r)))


@dataclass
class Replay:
    rows: list[ReplayRow]
    skipped: list[tuple[str, str]]   # (acronym, reason)

    def stats(self, green: bool = False) -> dict:
        """n, mean_abs, median_abs, bias (mean signed error) and worst (a row),
        over all laps or (``green=True``) green-flag laps only."""
        if not self.rows:
            return {"n": 0}
        key = (lambda r: r.green_error) if green else (lambda r: r.error)
        out = _stats([key(r) for r in self.rows])
        out["worst"] = _worst(self.rows, key)
        return out


def replay(race: Race, model: TyreModel, sim: Simulator | None = None) -> Replay:
    """Simulate every classified driver's real strategy over the laps they
    completed and compare with their real time (sum of their lap durations).

    In-sample: ``model`` was fitted on this race, so this checks that the
    pieces add up. It is not a prediction test.
    """
    sim = sim or Simulator(race, model)
    rows, skipped = [], []
    for r in _by_position(race):
        d = r["driver_number"]
        who = _who(race, d)
        reason = _not_classified(race, d)
        if reason:
            skipped.append((who, reason))
            continue
        notes: list[str] = []
        try:
            laps = completed_laps(race, d)
            strategy = real_strategy(race, d, laps, notes)
            result = sim.simulate(d, strategy, laps=laps)
            real, simulated, green, green_error = _compare(race, d, result, 1, laps)
        except ValueError as error:
            skipped.append((who, str(error)))
            continue
        official = r.get("duration")
        rows.append(ReplayRow(d, who, strategy, laps, real, simulated, green, green_error,
                              float(official) if official else None, notes))
    return Replay(rows, skipped)


@dataclass
class OfficialCheck:
    """One driver's lap sum against the official race time."""

    driver_number: int
    acronym: str
    lap_sum: float            # sum of the driver's real lap durations
    official: float           # session_result duration
    gap_mismatch: float | None   # (duration - winner's duration) - gap_to_leader
    penalties: list[str]      # race control penalty messages for this car

    @property
    def diff(self) -> float:
        return self.official - self.lap_sum


def official_check(race: Race) -> list[OfficialCheck]:
    """Compare each classified driver's lap sum with their official time.

    Only drivers with a ``duration`` (on the lead lap) and every lap timed.
    A time penalty added after the race shows up as a larger official time.
    """
    results = _by_position(race)
    winner = next((r.get("duration") for r in results if r.get("position") == 1), None)
    out = []
    for r in results:
        d = r["driver_number"]
        official = r.get("duration")
        if _not_classified(race, d) or not official:
            continue
        laps = completed_laps(race, d)
        times = _lap_times(race, d)
        if any(n not in times for n in range(1, laps + 1)):
            continue
        gap = r.get("gap_to_leader")
        mismatch = None
        if winner and isinstance(gap, (int, float)) and not isinstance(gap, bool):
            mismatch = (official - winner) - gap
        out.append(OfficialCheck(d, _who(race, d), sum(times[n] for n in range(1, laps + 1)),
                                 float(official), mismatch, _penalties(race, d)))
    return out


def _by_position(race: Race) -> list[dict]:
    return sorted(race.session_result,
                  key=lambda r: (r.get("position") is None, r.get("position") or 0))


@dataclass
class HoldoutRow:
    driver_number: int
    acronym: str
    strategy: Strategy
    first_lap: int          # first predicted lap: the first in-lap
    last_lap: int
    pace_laps: int          # clean first-stint laps the pace came from
    real_time: float
    predicted_time: float
    green_laps: int
    green_error: float      # predicted minus real over green-flag laps only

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


@dataclass
class Holdout:
    rows: list[HoldoutRow]
    skipped: list[tuple[str, str]]
    seconds: float = 0.0     # runtime

    def stats(self, green: bool = False) -> dict:
        """n, mean_abs, median_abs, bias in seconds, the same per lap
        (``*_per_lap``), and worst (a row); all laps or green laps only."""
        if not self.rows:
            return {"n": 0}
        if green:
            key, per = (lambda r: r.green_error), (lambda r: r.green_error_per_lap)
        else:
            key, per = (lambda r: r.error), (lambda r: r.error_per_lap)
        out = _stats([key(r) for r in self.rows])
        per_lap = _stats([per(r) for r in self.rows])
        out.update({f"{k}_per_lap": v for k, v in per_lap.items() if k != "n"})
        out["worst"] = _worst(self.rows, key)
        return out


def holdout(race: Race, min_first_stint_laps: int = MIN_FIRST_STINT_LAPS) -> Holdout:
    """Predict each driver's race after their first stint, from a model that
    never saw their laps.

    For each classified driver who stopped at least once: refit the tyre model
    without them (compound offsets, degradation, race progress), estimate
    their base pace from the clean laps of their FIRST stint only (median of
    lap time minus the model's tyre and progress terms), re-measure the pit
    and start losses from the other drivers, then predict from their first
    in-lap to the flag and compare with their real time over the same laps.
    """
    began = time.perf_counter()
    clean, _ = clean_laps(race)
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
            strategy = real_strategy(race, d, laps)
            if not strategy.pit_laps:
                raise ValueError("no pit stop, so nothing after the first stint")
            first = strategy.pit_laps[0]
            model = fit_tyre_model(race, exclude_drivers={d})
            own = [row for row in clean if row["driver_number"] == d
                   and row["lap_number"] < first and row["compound"] in model.compounds]
            if len(own) < min_first_stint_laps:
                raise ValueError(f"first stint has {len(own)} clean lap(s), fewer than "
                                 f"{min_first_stint_laps}")
            pace = _median([
                row["lap_duration"] - model.compounds[row["compound"]].offset
                - model.compounds[row["compound"]].deg_per_lap * row["tyre_age"]
                + model.fuel_per_lap * row["lap_number"] for row in own])
            model = replace(model, driver_pace={**model.driver_pace, d: pace})
            sim = Simulator(race, model, exclude_drivers={d})
            result = sim.simulate(d, strategy, laps=laps)
            real, predicted, green, green_error = _compare(race, d, result, first, laps)
        except ValueError as error:
            skipped.append((who, str(error)))
            continue
        rows.append(HoldoutRow(d, who, strategy, first, laps, len(own), real, predicted,
                               green, green_error))
    return Holdout(rows, skipped, time.perf_counter() - began)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def find_driver(race: Race, text: str) -> int:
    """Driver number for a name acronym (any case, e.g. "lec") or a car number
    that has laps in this race. Raises LookupError listing the acronyms."""
    wanted = text.strip().upper()
    for d in race.drivers:
        if str(d.get("name_acronym") or "").upper() == wanted:
            return d["driver_number"]
    if wanted.isdigit():
        number = int(wanted)
        if any(lap["driver_number"] == number for lap in race.laps):
            return number
    known = ", ".join(sorted(str(d.get("name_acronym")) for d in race.drivers)) or "none"
    raise LookupError(f"No driver {text!r} in {race.name}. Drivers: {known}")


_find_driver = find_driver   # old private name, kept for existing callers


def _skipped_lines(skipped: list[tuple[str, str]]) -> list[str]:
    return [f"  {who}: {_ascii(reason)}" for who, reason in skipped]


def _race_report(race: Race, model: TyreModel) -> str:
    sim = Simulator(race, model)
    pl, sl = sim.pit_loss, sim.start_loss
    lines = [f"Race simulator: {model.race_name}, {model.total_laps} laps",
             f"Tyre model: {', '.join(model.compounds)} fitted; race progress "
             f"{model.fuel_per_lap:.3f} s/lap ({model.fuel_source})",
             ""]
    excluded = "; ".join(f"{n} {reason}" for reason, n in pl.excluded.items())
    lines.append(f"Pit loss, median of {pl.stops_used} green-flag stops: in-lap "
                 f"{pl.in_lap:+.2f} s, out-lap {pl.out_lap:+.2f} s, total {pl.total:.2f} s")
    if excluded:
        lines.append(f"  stops left out: {excluded}")
    lines.append(f"Start loss (lap 1), median of {sl.drivers_used} drivers: "
                 f"{sl.seconds:+.2f} s")

    rep = replay(race, model, sim)
    width = max([len(r.strategy.label()) for r in rep.rows] + [8])
    lines += ["",
              "Replay: each driver's real strategy over the laps they completed.",
              "IN-SAMPLE: the tyre model was fitted on this race, so this checks that the",
              "pieces add up; it is not a prediction test.",
              "",
              "Error = simulated minus real. Green = the same, leaving out each driver's",
              "safety car / VSC / red flag laps and restart lap (the simulator has none).",
              "",
              f"Drv  {'Strategy':<{width}}  Laps     Real s      Sim s  Error s  Green s"]
    for r in rep.rows:
        lines.append(f"{r.acronym:<4} {r.strategy.label():<{width}}  {r.laps:>4}  "
                     f"{r.real_time:>9.2f}  {r.sim_time:>9.2f}  {r.error:>+7.2f}  "
                     f"{r.green_error:>+7.2f}")
    for label, green in (("All laps:  ", False), ("Green laps:", True)):
        s = rep.stats(green)
        if s["n"]:
            worst = s["worst"].green_error if green else s["worst"].error
            lines.append(f"{label} mean abs error {s['mean_abs']:.2f} s, median abs "
                         f"{s['median_abs']:.2f} s, mean signed {s['bias']:+.2f} s, worst "
                         f"{worst:+.2f} s ({s['worst'].acronym}); {s['n']} drivers")
    if rep.skipped:
        lines.append("Skipped:")
        lines += _skipped_lines(rep.skipped)
    notes = [n for r in rep.rows for n in r.notes]
    if notes:
        lines.append("Data notes:")
        lines += [f"  {_ascii(n)}" for n in notes]

    # Cross-check: lap sums against the official race time.
    checked = official_check(race)
    if checked:
        typical = _median([c.diff for c in checked])
        lines += ["",
                  f"Official time minus lap sum ({len(checked)} drivers on the lead lap with "
                  f"every lap timed): median {typical:+.2f} s"]
        for c in checked:
            if abs(c.diff - typical) > 1.0:
                said = ("; race control: " + " | ".join(c.penalties)) if c.penalties else ""
                lines.append(f"  {c.acronym}: {c.diff:+.2f} s{said}")
        bad_gaps = [c for c in checked if c.gap_mismatch is not None
                    and abs(c.gap_mismatch) > 0.01]
        for c in bad_gaps:
            lines.append(f"  {c.acronym}: gap_to_leader disagrees with the durations by "
                         f"{c.gap_mismatch:+.3f} s")
        if not bad_gaps:
            lines.append("  gap_to_leader agrees with the durations for all of them.")

    hold = holdout(race)
    lines += ["",
              "Holdout: refit the tyre model without the driver, take their pace from their",
              "first stint only, and predict from their first in-lap to the flag.",
              "",
              "Drv  From  Laps     Real s     Pred s  Error s   s/lap  Green s   s/lap"]
    for r in hold.rows:
        lines.append(f"{r.acronym:<4} {r.first_lap:>4}  {r.laps:>4}  {r.real_time:>9.2f}  "
                     f"{r.predicted_time:>9.2f}  {r.error:>+7.2f}  {r.error_per_lap:>+6.3f}  "
                     f"{r.green_error:>+7.2f}  {r.green_error_per_lap:>+6.3f}")
    for label, green in (("All laps:  ", False), ("Green laps:", True)):
        h = hold.stats(green)
        if h["n"]:
            worst = h["worst"].green_error if green else h["worst"].error
            lines.append(f"{label} mean abs error {h['mean_abs']:.2f} s "
                         f"({h['mean_abs_per_lap']:.3f} s/lap), median abs "
                         f"{h['median_abs']:.2f} s ({h['median_abs_per_lap']:.3f} s/lap), "
                         f"mean signed {h['bias']:+.2f} s, worst {worst:+.2f} s "
                         f"({h['worst'].acronym})")
    if hold.rows:
        lines.append(f"{len(hold.rows)} drivers, {len(hold.rows)} refits, "
                     f"{hold.seconds:.1f} s to run")
    if hold.skipped:
        lines.append("Skipped:")
        lines += _skipped_lines(hold.skipped)
    return "\n".join(lines)


def _driver_report(race: Race, model: TyreModel, driver_number: int) -> str:
    d = race.driver(driver_number) or {}
    who = _who(race, driver_number)
    notes: list[str] = []
    laps = completed_laps(race, driver_number)
    strategy = real_strategy(race, driver_number, laps, notes)
    sim = Simulator(race, model)
    result = sim.simulate(driver_number, strategy, laps=laps)
    real = _lap_times(race, driver_number)
    neutral = neutral_laps(race, driver_number)
    lines = [f"{who} {_ascii(d.get('full_name') or '')} (#{driver_number}), "
             f"{model.race_name}: {strategy.label()}, {laps} laps",
             f"Pit loss {sim.pit_loss.total:.2f} s per stop, start loss "
             f"{sim.start_loss.seconds:+.2f} s",
             "",
             "Lap  Tyre          Age  Kind       Real s    Sim s  Sim-Real"]
    real_sum = 0.0
    for row in result.laps:
        t = real.get(row.lap_number)
        real_sum += t or 0.0
        real_text = f"{t:8.3f}" if t is not None else "       -"
        diff = f"{row.lap_time - t:+8.3f}" if t is not None else "       -"
        flag = "  SC/VSC" if row.lap_number in neutral else ""
        lines.append(f"{row.lap_number:>3}  {row.compound:<12} {row.tyre_age:>4}  "
                     f"{row.kind:<9} {real_text} {row.lap_time:8.3f}  {diff}{flag}")
    missing = [n for n in range(1, laps + 1) if n not in real]
    lines.append("")
    if missing:
        lines.append(f"Total: no real time for lap(s) {missing}; simulated {result.total_time:.2f} s")
    else:
        lines.append(f"Total: real {real_sum:.2f} s, simulated {result.total_time:.2f} s, "
                     f"error {result.total_time - real_sum:+.2f} s")
    lines += [f"  {_ascii(n)}" for n in notes]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) not in (2, 3) or not argv[0].isdigit():
        print("Usage: python -m f1sim.sim <year> <place> [driver]   e.g. 2024 Monza LEC\n"
              "  (quote a place name with spaces; driver = acronym or car number)")
        return 2
    year, place, driver = int(argv[0]), argv[1], (argv[2] if len(argv) > 2 else None)
    try:
        race = load_race(year, place)
        model = fit_tyre_model(race)
        if driver is None:
            print(_race_report(race, model))
        else:
            print(_driver_report(race, model, find_driver(race, driver)))
    except (LookupError, OpenF1Error, ValueError) as error:
        print(_ascii(str(error)))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
