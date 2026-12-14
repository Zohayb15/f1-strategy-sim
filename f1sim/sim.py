"""Rebuild one driver's race from a tyre strategy, and check it against reality.

Each lap is the tyre model's clean-air lap time for that driver, compound,
tyre age and lap number (``TyreModel.lap_time``: wear is a straight line in
tyre age, or a curve for a compound that passed ``tyres.CURVE_RULE``). On top of that:

    lap 1      + start loss  (race-wide median of real lap 1 minus model lap 1)
    in-lap     + in-lap pit loss   (race-wide median over green-flag stops)
    out-lap    + out-lap pit loss

A pit lap is the IN-lap, the lap that ends in the pit lane, as in OpenF1.
There is no traffic, no overtaking and no safety car in here; ``simulate``
takes optional per-lap slowdowns and per-stop pit-loss overrides so a later
safety-car piece can add them.

When lap 1 ran under a red flag, safety car or VSC, the race is simulated and
compared from the restart instead (``race_start``): the start loss goes on
the restart lap, and the laps before it are left out of every total.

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
from functools import lru_cache
from typing import Mapping, Sequence

from f1sim.data import OpenF1Error, Race, load_race
from f1sim.tyres import (DRY_COMPOUNDS, TyreModel, _median, _neutral_periods, _parse_time,
                         clean_laps, fit_tyre_model, neutral_laps, stints_for)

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

    def check_laps(self, laps: int, first_lap: int = 1) -> None:
        """Raise ValueError unless every pit lap fits a race of ``laps`` laps
        that is simulated from ``first_lap`` (1, or the restart lap of a race
        whose lap 1 was neutralised; see ``race_start``).

        An in-lap needs an out-lap after it, so the last allowed pit lap is
        ``laps - 1``.
        """
        if laps < 1:
            raise ValueError(f"a race needs at least 1 lap, got {laps}")
        if laps < first_lap:
            raise ValueError(f"a race simulated from lap {first_lap} needs at least "
                             f"{first_lap} laps, got {laps}")
        for lap in self.pit_laps:
            if lap < first_lap:
                raise ValueError(f"pit lap {lap} is before lap {first_lap}, where the "
                                 f"simulation starts (the restart); pit laps must be "
                                 f"{first_lap} to {laps - 1}")
            if lap >= laps:
                raise ValueError(f"pit lap {lap} is not inside a {laps}-lap race "
                                 f"(pit laps must be {first_lap} to {laps - 1})")

    def stints(self, laps: int, first_lap: int = 1) -> list[tuple[str, int, int, int]]:
        """(compound, first lap, last lap, start age) for each stint. The first
        stint starts on ``first_lap``; its start age is the age on that lap."""
        self.check_laps(laps, first_lap)
        starts = [first_lap] + [p + 1 for p in self.pit_laps]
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


# --------------------------------------------------------------------------
# Where the race starts: lap 1, or the restart after a neutralised lap 1
# --------------------------------------------------------------------------

STANDING_START = "standing start"
STANDING_RESTART = "standing restart"
ROLLING_RESTART = "rolling restart"


@dataclass(frozen=True)
class RaceStart:
    """The first lap the simulator runs, and every real-vs-simulated total
    starts from.

    ``lap`` is 1 for a normal race. When lap 1 ran under a red flag, safety
    car or VSC (and any period that followed straight on), it is the first lap
    after that opening period: the restart lap. The laps before it are not
    simulated and not compared, because what happens there is set by the
    neutralisation (the safety car's speed, a driver's place in the queue, a
    stoppage), not by tyres and pace.

    ``kind``: ``STANDING_START`` (lap 1), ``STANDING_RESTART`` (a red flag
    with a standing restart; every real restart lap is timed from
    ``reference_time``, when the grid was complete) or ``ROLLING_RESTART``
    (after a safety car or VSC, or a red flag restarted behind the safety car;
    each driver's restart lap is their own lap time, and ``reference_time`` is
    when the first car began it). ``cause`` says what neutralised the opening
    laps.
    """

    lap: int = 1
    kind: str = STANDING_START
    cause: str = ""
    reference_time: float | None = None   # POSIX seconds; None for lap 1 or if unknown

    @property
    def restarted(self) -> bool:
        return self.lap > 1

    def describe(self) -> str:
        """e.g. 'from the restart on lap 3 (red flag on lap 1; standing restart)'."""
        if not self.restarted:
            return "from the start"
        return f"from the restart on lap {self.lap} ({self.cause}; {self.kind})"

    def loss_name(self) -> str:
        return "Start loss" if not self.restarted else "Restart loss"


def _period_text(kind: str, first: int, last: int) -> str:
    name = {"RED": "red flag", "SC": "safety car", "VSC": "VSC"}.get(kind, kind)
    return f"{name} on lap {first}" if first == last else f"{name} on laps {first}-{last}"


def _lap_end_times(race: Race, driver_number: int) -> dict[int, tuple[float, float]]:
    """lap number -> (start, end) in POSIX seconds, for timed laps.

    The end is the next lap's ``date_start`` when there is one (OpenF1's own
    ``date_start`` of a lap after a stoppage can be wrong; the next lap's is
    the crossing that ended it), else ``date_start`` + duration. The start is
    end - duration, so the two always agree with the lap time.
    """
    rows = {}
    for lap in race.laps_for(driver_number):
        n = lap.get("lap_number")
        if n is not None and n not in rows:
            rows[n] = lap
    out: dict[int, tuple[float, float]] = {}
    for n, lap in rows.items():
        dur = lap.get("lap_duration")
        if not dur:
            continue
        nxt = rows.get(n + 1)
        end = _parse_time(nxt.get("date_start")) if nxt else None
        if end is None:
            t0 = _parse_time(lap.get("date_start"))
            if t0 is None:
                continue
            end = t0 + float(dur)
        out[n] = (end - float(dur), end)
    return out


def race_start(race: Race) -> RaceStart:
    """Find the lap the race is simulated and compared from.

    Lap 1 unless a red flag, safety car or VSC period covers lap 1; then the
    lap after that period, following any period that starts before the
    restart (e.g. a safety car that turns into a red flag). Periods come from
    race control (``tyres._neutral_periods``), counted on the leader's laps.

    A red flag restart is standing unless race control announces a rolling
    start. For a standing restart, ``reference_time`` is when the last car
    crossed the line before the restart, i.e. when the grid was complete (the
    latest start of the restart lap over all drivers): the cars that formed
    up first waited longer on the grid, and their restart-lap times hold that
    wait. Timing every car's restart lap from the same moment removes it. The
    reference sits a few seconds before the lights go out (not in the data);
    that common gap is absorbed by the measured restart loss.
    """
    periods = sorted(_neutral_periods(race)[0], key=lambda p: (p.start_lap, p.end_lap))
    lap, chain = 1, []
    grew = True
    while grew:
        grew = False
        for i, p in enumerate(periods):
            # Starts on or before the current restart lap and runs up to it.
            if i not in chain and p.start_lap <= lap <= p.end_lap + 1:
                lap = max(lap, p.end_lap + 1)
                chain.append(i)
                grew = True
    chain = [periods[i] for i in chain]
    if not chain:
        return RaceStart()
    last = max(chain, key=lambda p: (p.end_lap, p.kind == "RED"))
    cause = " then ".join(_period_text(p.kind, p.start_lap, p.end_lap)
                          for p in sorted(chain, key=lambda p: (p.start_lap, p.end_lap)))
    rolling = last.kind != "RED" or any(
        "ROLLING START" in str(m.get("message") or "").upper()
        and last.start_lap <= (m.get("lap_number") or 0) <= last.end_lap + 1
        for m in race.race_control)
    starts = []
    for d in sorted({row["driver_number"] for row in race.laps
                     if row.get("driver_number") is not None}):
        timed = _lap_end_times(race, d)
        if lap in timed:
            starts.append(timed[lap][0])
    if rolling:
        return RaceStart(lap, ROLLING_RESTART, cause, min(starts) if starts else None)
    return RaceStart(lap, STANDING_RESTART, cause, max(starts) if starts else None)


def span_lap_times(race: Race, driver_number: int,
                   start: RaceStart | None = None) -> dict[int, float]:
    """The driver's real lap times from the race start lap on (lap number ->
    seconds), the laps every real-vs-simulated comparison adds up.

    For a standing restart the restart lap runs from ``start.reference_time``
    to the end of the driver's lap, not from the driver's own crossing of the
    line (see ``race_start``). Laps before the start lap are left out.
    """
    start = race_start(race) if start is None else start
    times = {n: t for n, t in _lap_times(race, driver_number).items() if n >= start.lap}
    if start.kind == STANDING_RESTART and start.reference_time is not None \
            and start.lap in times:
        timed = _lap_end_times(race, driver_number).get(start.lap)
        if timed is not None and timed[1] > start.reference_time:
            times[start.lap] = timed[1] - start.reference_time
    return times


def span_offset(race: Race, driver_number: int, start: RaceStart | None = None) -> float:
    """Seconds after the field's first car that this driver began the compared
    span: 0 from a standing start or restart (one moment for every car);
    after a rolling restart, how far back in the queue the driver crossed the
    line to start the restart lap. Add it to a span total to rank drivers."""
    start = race_start(race) if start is None else start
    if start.kind != ROLLING_RESTART or start.reference_time is None:
        return 0.0
    own = _lap_end_times(race, driver_number).get(start.lap)
    return 0.0 if own is None else max(0.0, own[0] - start.reference_time)


def tyres_before_restart(race: Race, driver_number: int,
                         start: RaceStart | None = None) -> list[str]:
    """Compounds the driver ran before the restart (in stint order), for a
    race whose lap 1 was neutralised; [] otherwise."""
    start = race_start(race) if start is None else start
    if not start.restarted:
        return []
    stints = sorted((s for s in stints_for(race, driver_number)
                     if s.get("lap_start") is not None),
                    key=lambda s: (s["lap_start"], s.get("stint_number") or 0))
    before = [s for s in stints if s["lap_start"] <= start.lap]
    return [str(s.get("compound") or "").strip().upper() for s in before]


def red_flag_laps(race: Race, driver_number: int, periods=None) -> set[int]:
    """In-laps on which a stop is a tyre change during a red flag, and free.

    During a red flag the cars wait in the pit lane and teams may change
    tyres there, so the tyre change costs no time beyond the stoppage itself.
    These are the driver's own laps that overlap a red flag in time (from the
    red flag to the restart signal), which covers lapped cars whose lap count
    lags the leader's; with no lap times there, the red flag's laps as race
    control counts them. ``periods``: ``tyres._neutral_periods(race)[0]``, if
    already parsed. Red flags before the race start lap do not matter (no
    stop can be there).
    """
    periods = _neutral_periods(race)[0] if periods is None else periods
    laps: set[int] = set()
    timed = None
    for p in periods:
        if p.kind != "RED":
            continue
        own: set[int] = set()
        if p.start_time is not None:
            if timed is None:
                timed = _lap_end_times(race, driver_number)
            end = p.end_time if p.end_time is not None else math.inf
            own = {n for n, (t0, t1) in timed.items() if t0 < end and t1 > p.start_time}
        laps |= own or set(range(p.start_lap, p.end_lap + 1))
    return laps


def completed_laps(race: Race, driver_number: int) -> int:
    """Laps the driver completed: session_result if present, else lap rows."""
    for r in race.session_result:
        if r.get("driver_number") == driver_number and r.get("number_of_laps") is not None:
            return int(r["number_of_laps"])
    numbers = [lap["lap_number"] for lap in race.laps_for(driver_number)
               if lap.get("lap_number") is not None and lap.get("lap_duration")]
    return max(numbers, default=0)


def match_stops(starts: Sequence[int], pit_rows: set[int], out_laps: set[int],
                carry: Sequence[bool] | None = None) -> list[int | None]:
    """Pair each stint boundary with the lap of its pit stop.

    ``starts`` are the start laps of the stints after the first. A stint that
    starts on lap ``s`` follows a stop on lap ``s - 1`` (a pit record on that
    lap, or the new stint's first lap is a pit-out lap). OpenF1 sometimes
    starts the new tyre one lap early, on the in-lap: then the pit record is on
    lap ``s`` and the pit-out lap is ``s + 1``.

    ``carry[i]`` is True where the stint is the same compound with its tyre age
    carrying on, so the tyres were not changed: a pass through the pit lane,
    which needs no pit record of its own and may share one with its
    neighbour. The boundaries that changed tyres get a pit record each, used
    once: as many as can be paired, and among those as many exact readings as
    possible. So a one-lap stint cannot take the pit record of the stint after
    it, and two changes on consecutive laps with an early start each keep their
    own. Returns the lap for each boundary, None where no pit record or
    pit-out lap fits.
    """
    carry = [False] * len(starts) if carry is None else list(carry)
    stops: list[int | None] = [None] * len(starts)

    def options(s: int) -> list[tuple[int, bool]]:
        found = []
        if s - 1 in pit_rows or s in out_laps:
            found.append((s - 1, True))
        if s in pit_rows and (s + 1) in out_laps:
            found.append((s, False))
        return found

    changes = [i for i in range(len(starts)) if not carry[i]]

    @lru_cache(maxsize=None)
    def best(k: int, last: int) -> tuple[tuple[int, int], tuple[int | None, ...]]:
        # Best pairing of changes[k:], given the latest pit record already used.
        if k == len(changes):
            return (0, 0), ()
        s = starts[changes[k]]
        skip_score, skip_rest = best(k + 1, last)
        top, plan = skip_score, (None,) + skip_rest
        for lap, exact in options(s):
            if lap == last:
                continue
            score, rest = best(k + 1, max(last, lap))
            score = (score[0] + 1, score[1] + exact)
            if score > top:
                top, plan = score, (lap,) + rest
        return top, plan

    for i, lap in zip(changes, best(0, -1)[1]):
        stops[i] = lap
    for i in range(len(starts)):
        if carry[i]:
            found = options(starts[i])
            stops[i] = found[0][0] if found else None
    return stops


def _carries_on(stints: Sequence[dict]) -> list[bool]:
    """For each stint after the first: same compound as the one before, and
    its tyre age is the earlier one's plus the laps between their starts."""
    def key(st):
        age = st.get("tyre_age_at_start")
        return (str(st.get("compound") or "").strip().upper(),
                0 if age is None else int(age), st["lap_start"])
    out = []
    for prev, cur in zip(stints, stints[1:]):
        c0, a0, s0 = key(prev)
        c1, a1, s1 = key(cur)
        out.append(c1 == c0 and a1 == a0 + s1 - s0)
    return out


def real_strategy(race: Race, driver_number: int, laps: int | None = None,
                  notes: list[str] | None = None, start: RaceStart | None = None) -> Strategy:
    """The strategy the driver really ran, from the OpenF1 stints.

    Covers the race start lap (``race_start``; 1 unless lap 1 was
    neutralised) to ``laps`` (default: the laps the driver completed). A
    stint boundary is a pit stop on the lap before the new stint starts.

    When the race is simulated from a restart, the strategy starts on the
    tyres the driver had at the restart, at their age on the restart lap.
    Tyre changes before it are not stops: under a red flag they are free,
    and a stop under an opening safety car falls before the compared span.
    A change of compound before the restart is noted.

    A stint boundary during a later red flag (its in-lap is in
    ``red_flag_laps``) is a tyre change in the pit lane while the race is
    stopped: the simulator charges nothing for it. If the new stint is the
    same compound and its tyre age carries on from the old one, the tyres were
    not changed and it is not a stop at all.

    Each stint change is paired with a pit record or pit-out lap by
    ``match_stops`` (a record is used once). A stint that splits on the same
    compound with the tyre age carrying on, on a lap under a safety car, VSC or
    red flag, is a pass through the pit lane, not a stop. Two tyre changes that
    land on one lap are refused (ValueError), not guessed.

    Messy data is handled where the fix is safe, and each fix is appended to
    ``notes`` if given: gaps between stints, a missing tyre age (taken as 0),
    a stint that ends before it starts (left out), a stint split with no pit
    stop and no tyre change (merged), a pit stop with no tyre change (not
    simulated). In a race with no pit records at all (Melbourne 2023), the
    pit-out laps place each stop: on the lap before the first pit-out lap, not
    used by an earlier stop, among the new stint's first lap and the next one.
    Raises ValueError when the strategy cannot be built (no stints, a stint
    with no start lap or an unknown compound, the first stint not starting on
    lap 1, two stints on one lap).
    """
    who = _who(race, driver_number)
    notes = [] if notes is None else notes
    laps = completed_laps(race, driver_number) if laps is None else laps
    if laps < 1:
        raise ValueError(f"{who}: completed no laps")
    stints = stints_for(race, driver_number)
    if not stints:
        raise ValueError(f"{who}: no tyre stints in the data")
    for s in stints:
        if s.get("lap_start") is None:
            raise ValueError(f"{who}: stint {s.get('stint_number')} has no start lap")
    stints = sorted(stints, key=lambda s: (s["lap_start"], s.get("stint_number") or 0))
    empty = [s for s in stints if s.get("lap_end") is not None and s["lap_end"] < s["lap_start"]]
    for s in empty:
        notes.append(f"{who}: stint {s.get('stint_number')} ends on lap {s['lap_end']}, before "
                     f"it starts (lap {s['lap_start']}); it covers no laps and is left out.")
    stints = [s for s in stints if s not in empty and s["lap_start"] <= laps]
    begin = race_start(race) if start is None else start
    first_lap = begin.lap
    if first_lap > 1:
        if laps < first_lap:
            raise ValueError(f"{who}: completed {laps} lap(s), so did not reach the restart "
                             f"on lap {first_lap}")
        before = [s for s in stints if s["lap_start"] <= first_lap]
        if not before:
            first = stints[0]["lap_start"] if stints else None
            raise ValueError(f"{who}: the first stint starts on lap {first}, after the "
                             f"restart on lap {first_lap}")
        was = [str(s.get("compound") or "").strip().upper() for s in before]
        if was[-1] != was[0]:
            free = " (free during a red flag)" if begin.kind == STANDING_RESTART else ""
            notes.append(f"{who}: changed {was[0]} to {was[-1]} before the restart on lap "
                         f"{first_lap}{free}; not counted as a stop.")
        stints = before[-1:] + [s for s in stints if s["lap_start"] > first_lap]
    elif not stints or stints[0]["lap_start"] != 1:
        first = stints[0]["lap_start"] if stints else None
        raise ValueError(f"{who}: the first stint starts on lap {first}, not lap 1")

    pit_rows = {p["lap_number"] for p in race.pits_for(driver_number)
                if p.get("lap_number") is not None and p["lap_number"] >= first_lap}
    out_laps = {lap["lap_number"] for lap in race.laps_for(driver_number)
                if lap.get("is_pit_out_lap")}
    red = red_flag_laps(race, driver_number)
    neutral = neutral_laps(race, driver_number)
    no_pit_data = not race.pit
    used_outs: set[int] = set()
    same_tyres: set[int] = set()    # in-laps where the stint data splits, same tyres
    matched = match_stops([s["lap_start"] for s in stints[1:]], pit_rows, out_laps,
                          _carries_on(stints))
    index = 0                       # position in ``stints`` of the stint being read

    compounds: list[str] = []
    pit_laps: list[int] = []
    ages: list[int] = []
    kept_first = first_lap     # the lap the last stint kept in the strategy starts on
    prev = None
    for s in stints:
        index += 1
        start, end = s["lap_start"], s.get("lap_end")
        compound = str(s.get("compound") or "").strip().upper()
        if compound not in KNOWN_COMPOUNDS:
            raise ValueError(f"{who}: stint {s.get('stint_number')} (from lap {start}) has "
                             f"compound {compound or 'missing'}; cannot build the strategy")
        age = s.get("tyre_age_at_start")
        if age is None:
            notes.append(f"{who}: stint from lap {start} has no tyre age; taken as 0 (new).")
            age = 0
        if prev is None and start < first_lap:
            age += first_lap - start      # its age on the restart lap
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
            early_note = None
            if no_pit_data:
                # Only the pit-out laps say where a stop was.
                outs = [o for o in (start, start + 1) if o in out_laps and o not in used_outs]
                stopped = bool(outs)
                if outs:
                    used_outs.add(outs[0])
                    if outs[0] != start:
                        notes.append(f"{who}: stint data starts the new tyre on lap {start}, "
                                     f"but the pit-out lap is {outs[0]} (no pit records in "
                                     f"this race); the stop is taken on lap {outs[0] - 1}.")
                    pit = outs[0] - 1
            else:
                stopped = matched[index - 2] is not None
                if stopped:
                    pit = matched[index - 2]
                if stopped and pit == start:
                    # The stint data starts the new tyre one lap early: the pit
                    # record and the pit-out lap agree the stop was a lap later.
                    early_note = (f"{who}: stint data puts the new tyre on from lap {start}, "
                                  f"but lap {start} is the in-lap (pit-out lap {start + 1}); "
                                  f"the new tyre is taken from lap {start + 1}.")
            same_set = compound == compounds[-1] and int(age) == ages[-1] + start - kept_first
            if same_set and (pit in red or (stopped and pit in neutral)):
                # A pass through the pit lane: same compound, tyre age carries on.
                where = (" during the red flag" if pit in red
                         else " under the safety car / VSC")
                notes.append(f"{who}: stint split on lap {start}{where}, on the same tyres "
                             "(same compound, tyre age carries on); a pass through the pit "
                             "lane, not a stop.")
                same_tyres.update({pit, start} & pit_rows)
                prev = s
                continue
            if early_note:
                notes.append(early_note)
            if pit in red:
                change = (f"{compounds[-1]} to {compound}" if compound != compounds[-1]
                          else f"to another {compound} set")
                notes.append(f"{who}: changed {change} during the red flag (in-lap {pit}); a "
                             "tyre change while the race is stopped is free, so no pit loss "
                             "is charged.")
                stopped = True
            if not stopped and compound == compounds[-1]:
                notes.append(f"{who}: stint split on lap {start} with no pit stop and the same "
                             "compound; treated as one stint.")
                prev = s
                continue
            if not stopped:
                notes.append(f"{who}: compound changes on lap {start} but no pit stop is "
                             f"recorded; treated as a stop on lap {pit}.")
            pit_laps.append(pit)
            kept_first = start
        compounds.append(compound)
        ages.append(int(age))
        prev = s

    for a, b in zip(pit_laps, pit_laps[1:]):
        if b <= a:
            raise ValueError(f"{who}: the stint data and pit records put two tyre changes on "
                             f"lap {b} and cannot be told apart, so the strategy cannot be "
                             "built")
    for lap in sorted(pit_rows - set(pit_laps)):
        if lap in same_tyres:
            continue
        if lap < laps and lap in red:
            notes.append(f"{who}: in the pit lane during the red flag (lap {lap}) and kept the "
                         "same tyres; not a stop.")
        elif lap < laps:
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
    """Extra seconds of the start lap versus the model's lap: lap 1 from a
    standing start, or the restart lap when lap 1 was neutralised (``lap``)."""

    seconds: float
    drivers_used: int
    lap: int = 1


def _lap_times(race: Race, driver_number: int) -> dict[int, float]:
    """lap number -> lap duration, first row per lap, laps with a time only."""
    times: dict[int, float] = {}
    for lap in race.laps_for(driver_number):
        n, t = lap.get("lap_number"), lap.get("lap_duration")
        if n is not None and t and n not in times:
            times[n] = float(t)
    return times


def estimate_pit_loss(race: Race, model: TyreModel, exclude_drivers=(),
                      start: RaceStart | None = None) -> PitLoss:
    """Median in-lap and out-lap time lost to a pit stop, from this race.

    Uses every stop of every driver with a fitted pace, except tyre changes
    during a red flag (free, ``red_flag_laps``), stops whose in- or out-lap
    ran under a safety car / VSC / red flag or was the restart lap
    (``tyres.neutral_laps``), stops whose in- or out-lap is the first racing lap
    after a red flag later in the race (``RestartLoss``), stops on lap 1, stops
    whose in- or out-lap has no time, and stops onto or off an unfitted compound.

    Always measured against the model as fitted (``model.unadjusted()``), so an
    assumed temperature change does not move the pit loss.
    """
    model = model.unadjusted()
    start = race_start(race) if start is None else start
    held = set(exclude_drivers)
    ins: list[float] = []
    outs: list[float] = []
    excluded: dict[str, int] = {}

    def skip(reason: str) -> None:
        excluded[reason] = excluded.get(reason, 0) + 1

    restarts = [r for r in _restart_laps(race, start) if not r.reason]
    for d in sorted(model.driver_pace):
        if d in held:
            continue
        try:
            strategy = real_strategy(race, d, start=start)
        except ValueError:
            continue
        times = _lap_times(race, d)
        near = neutral_laps(race, d)
        red = red_flag_laps(race, d)
        after_red = {r.lap_for(d) for r in restarts}
        stints = strategy.stints(completed_laps(race, d), start.lap)
        for k, pit in enumerate(strategy.pit_laps):
            c_in, start_in, _, age_in = stints[k]
            c_out, _, _, age_out = stints[k + 1]
            if pit == 1:
                skip("in-lap is lap 1 (start)")
            elif pit in red:
                skip("tyre change during a red flag (free)")
            elif pit in near or pit + 1 in near:
                skip("safety car / VSC nearby")
            elif pit in after_red or pit + 1 in after_red:
                skip("first lap after a red flag restart")
            elif pit not in times or pit + 1 not in times:
                skip("no lap time")
            elif c_in not in model.compounds or c_out not in model.compounds:
                skip("unfitted compound")
            else:
                ins.append(times[pit] - model.lap_time(d, c_in, age_in + pit - start_in, pit))
                outs.append(times[pit + 1] - model.lap_time(d, c_out, age_out, pit + 1))
    if not ins:
        why = "; ".join(f"{n} {reason}" for reason, n in excluded.items())
        raise ValueError(f"{race.name}: no green-flag pit stops to measure the pit loss from"
                         + (f" (stops left out: {why})" if why else ""))
    in_lap, out_lap = _median(ins), _median(outs)
    totals = [a + b for a, b in zip(ins, outs)]
    mid = _median(totals)
    spread = 1.4826 * _median([abs(t - mid) for t in totals])
    stderr = 1.2533 * spread / math.sqrt(len(totals))
    return PitLoss(in_lap, out_lap, in_lap + out_lap, len(ins), excluded, spread, stderr)


def estimate_start_loss(race: Race, model: TyreModel, exclude_drivers=(),
                        start: RaceStart | None = None) -> StartLoss:
    """Median over drivers of the real start lap minus the model's.

    The start lap is lap 1, or the restart lap when lap 1 was neutralised
    (``race_start``; a standing restart's lap is timed from the moment the
    grid was complete, see ``span_lap_times``). Leaves out drivers with no
    time for it, who pitted on it, who came out of the pits on it after a
    stop under the opening safety car, who started on an unfitted compound,
    and on lap 1 those whose own lap 1 was neutralised. Measured against the
    model as fitted (``model.unadjusted()``).
    """
    model = model.unadjusted()
    start = race_start(race) if start is None else start
    lap = start.lap
    held = set(exclude_drivers)
    losses = []
    for d in sorted(model.driver_pace):
        if d in held:
            continue
        try:
            strategy = real_strategy(race, d, start=start)
        except ValueError:
            continue
        real = span_lap_times(race, d, start).get(lap)
        if real is None or (strategy.pit_laps and strategy.pit_laps[0] == lap):
            continue
        if lap == 1 and 1 in neutral_laps(race, d):
            continue
        if start.kind == ROLLING_RESTART and _out_lap_at_restart(race, d, lap):
            continue
        compound = strategy.compounds[0]
        if compound not in model.compounds:
            continue
        losses.append(real - model.lap_time(d, compound, strategy.start_ages[0], lap))
    if not losses:
        which = "lap 1" if lap == 1 else f"restart lap ({lap})"
        raise ValueError(f"{race.name}: no usable {which} times to measure the start loss from")
    return StartLoss(_median(losses), len(losses), lap)


# --------------------------------------------------------------------------
# Restart loss: the first racing lap after a red flag later in the race
# --------------------------------------------------------------------------
# Rule, set before the replay and holdout numbers were looked at. For each red
# flag that starts on or after the race start lap, has a restart signal, and
# ends at least 2 laps before the flag: the red flag's laps and its restart
# lap (the leader's end_lap + 1, which holds the laps behind the safety car,
# the formation lap and often the launch) are neutral; the loss lap is the
# next one, end_lap + 2, in the leader's count. Each car's own loss lap is its
# first lap that starts at or after the moment the first car began that lap
# (less RESTART_SLACK x a typical lap, for timing noise), and within one
# typical lap of it: the field restarts in one queue, so a lapped car's own
# lap number there can be one lower. The
# loss is the median over the field of real minus model on that lap, leaving
# out drivers who pitted on it or on the lap before, or ran an unfitted
# compound. It is used only when at least RESTART_MIN_DRIVERS drivers give a
# number; otherwise that lap is not modelled, as before. Standing or rolling
# comes from race control ("ROLLING START" during the red flag); the loss is
# measured either way. A loss lap under a safety car or VSC is not modelled.
RESTART_MIN_DRIVERS = 3
RESTART_SLACK = 0.1


@dataclass
class RestartLoss:
    """Extra seconds on the first racing lap after a red flag later in the race.

    ``red_lap``: the lap the red flag was shown; ``lap``: the loss lap in the
    leader's count; ``own_laps``: each car's own loss lap (driver -> lap);
    ``seconds`` is None when it could not be measured (``reason`` says why),
    and then nothing is added.
    """

    red_lap: int
    lap: int
    kind: str                     # STANDING_RESTART or ROLLING_RESTART
    seconds: float | None
    drivers_used: int
    own_laps: dict[int, int] = field(default_factory=dict)
    reason: str = ""

    def lap_for(self, driver_number: int) -> int:
        """The driver's own loss lap (the leader's count if their laps do not say)."""
        return self.own_laps.get(driver_number, self.lap)


def _restart_laps(race: Race, start: RaceStart, periods=None) -> list[RestartLoss]:
    """The loss lap of each red flag after the race start (``RESTART_MIN_DRIVERS``
    rule above), with no seconds yet. Uses lap timing only, not the model."""
    periods = _neutral_periods(race)[0] if periods is None else periods
    total = race.total_laps
    covered: set[int] = set()
    for p in periods:
        covered.update(range(p.start_lap, p.end_lap + 1))
    drivers = sorted({row["driver_number"] for row in race.laps
                      if row.get("driver_number") is not None})
    timed = {d: _lap_end_times(race, d) for d in drivers}
    all_times = [t for d in drivers for t in _lap_times(race, d).values()]
    typical = _median(all_times) if all_times else 0.0
    out: list[RestartLoss] = []
    seen: set[int] = set()
    for p in sorted(periods, key=lambda p: (p.start_lap, p.end_lap)):
        if p.kind != "RED" or p.start_lap < start.lap or p.end_time is None:
            continue
        lap = p.end_lap + 2
        if not total or lap > total or lap in seen:
            continue
        seen.add(lap)
        rolling = any("ROLLING START" in str(m.get("message") or "").upper()
                      and p.start_lap <= (m.get("lap_number") or 0) <= p.end_lap + 1
                      for m in race.race_control)
        kind = ROLLING_RESTART if rolling else STANDING_RESTART
        if lap in covered:
            out.append(RestartLoss(p.start_lap, lap, kind, None, 0,
                                   reason="under a safety car, VSC or red flag"))
            continue
        begins = [laps[lap][0] for laps in timed.values() if lap in laps]
        if not begins:
            out.append(RestartLoss(p.start_lap, lap, kind, None, 0, reason="no lap times"))
            continue
        reference = min(begins)
        own: dict[int, int] = {}
        for d, laps in timed.items():
            after = [(t0, n) for n, (t0, _) in laps.items()
                     if n >= p.start_lap and t0 >= reference - RESTART_SLACK * typical]
            if after:
                t0, n = min(after)
                if t0 - reference <= typical:
                    own[d] = n
        out.append(RestartLoss(p.start_lap, lap, kind, None, 0, own))
    return out


def estimate_restart_losses(race: Race, model: TyreModel, exclude_drivers=(),
                            start: RaceStart | None = None) -> list[RestartLoss]:
    """The restart loss of each red flag after the race start lap (rule above
    ``RESTART_MIN_DRIVERS``), measured against the model as fitted
    (``model.unadjusted()``), leaving out ``exclude_drivers``."""
    model = model.unadjusted()
    start = race_start(race) if start is None else start
    held = set(exclude_drivers)
    out = _restart_laps(race, start)
    if not any(r.reason == "" for r in out):
        return out
    strategies = {}
    for d in sorted(model.driver_pace):
        if d in held:
            continue
        try:
            strategies[d] = real_strategy(race, d, start=start)
        except ValueError:
            continue
    for r in out:
        if r.reason:
            continue
        losses = []
        for d, strategy in strategies.items():
            lap = r.own_laps.get(d)
            real = _lap_times(race, d).get(lap) if lap is not None else None
            if real is None:
                continue
            pits = {p.get("lap_number") for p in race.pits_for(d)}
            if lap in pits or lap - 1 in pits or lap in strategy.pit_laps \
                    or lap - 1 in strategy.pit_laps:
                continue
            if any(row.get("lap_number") == lap and row.get("is_pit_out_lap")
                   for row in race.laps_for(d)):
                continue
            n = completed_laps(race, d)
            if not start.lap <= lap <= n:
                continue
            try:
                stint = next((s for s in strategy.stints(n, start.lap)
                              if s[1] <= lap <= s[2]), None)
            except ValueError:
                continue
            if stint is None or stint[0] not in model.compounds:
                continue
            compound, first, _, age0 = stint
            losses.append(real - model.lap_time(d, compound, age0 + lap - first, lap))
        r.drivers_used = len(losses)
        if len(losses) >= RESTART_MIN_DRIVERS:
            r.seconds = _median(losses)
        else:
            r.reason = (f"{len(losses)} driver(s) with a usable lap, fewer than "
                        f"{RESTART_MIN_DRIVERS}")
    return out


def _out_lap_at_restart(race: Race, driver_number: int, lap: int) -> bool:
    """True if the driver's ``lap`` is an out-lap: they pitted on the lap
    before (e.g. under the safety car as it came in)."""
    if any(p.get("lap_number") == lap - 1 for p in race.pits_for(driver_number)):
        return True
    return any(row.get("lap_number") == lap and row.get("is_pit_out_lap")
               for row in race.laps_for(driver_number))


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
    total_time: float   # laps first_lap to n_laps
    laps: list[SimLap]  # empty if simulate(..., keep_laps=False)
    first_lap: int = 1  # the race start lap (the restart lap if lap 1 was neutralised)

    def time_between(self, first: int, last: int) -> float:
        """Sum of simulated lap times from lap ``first`` to ``last``, inclusive."""
        return sum(row.lap_time for row in self.laps if first <= row.lap_number <= last)


class Simulator:
    """Holds one race's model, pit loss and start loss; ``simulate`` is cheap.

    Pass ``pit_loss`` / ``start_loss`` to use your own numbers; otherwise they
    are estimated from the race (leaving out ``exclude_drivers``). ``start``
    is where the race is simulated from (default ``race_start(race)``: lap 1,
    or the restart lap when lap 1 was neutralised).

    A red flag later in the race is part of the race, like a neutralised lap
    1: a stop whose in-lap ran during it (``free_laps``) is a tyre change in
    the pit lane while the race is stopped and costs nothing, for any
    strategy. The stoppage itself is not simulated. The first racing lap after
    it gets the restart loss measured in the race (``restart_losses``, see
    ``estimate_restart_losses``; pass ``restart_losses`` to use your own, or
    ``[]`` for none).
    """

    def __init__(self, race: Race, model: TyreModel, pit_loss: PitLoss | None = None,
                 start_loss: StartLoss | None = None, exclude_drivers=(),
                 start: RaceStart | None = None,
                 restart_losses: Sequence[RestartLoss] | None = None) -> None:
        self.race = race
        self.model = model
        self.start = race_start(race) if start is None else start
        self.pit_loss = pit_loss or estimate_pit_loss(race, model, exclude_drivers, self.start)
        self.start_loss = start_loss or estimate_start_loss(race, model, exclude_drivers,
                                                            self.start)
        self.restart_losses = list(
            estimate_restart_losses(race, model, exclude_drivers, self.start)
            if restart_losses is None else restart_losses)
        self._periods = _neutral_periods(race)[0]
        self._free: dict[int, frozenset[int]] = {}
        self._restart: dict[int, dict[int, float]] = {}

    def restart_extra(self, driver_number: int) -> dict[int, float]:
        """Lap -> seconds of restart loss for this driver: the driver's own
        first racing lap after each red flag later in the race, where measured."""
        if driver_number not in self._restart:
            out: dict[int, float] = {}
            for r in self.restart_losses:
                if r.seconds is not None:
                    lap = r.lap_for(driver_number)
                    if lap > self.start.lap:
                        out[lap] = out.get(lap, 0.0) + r.seconds
            self._restart[driver_number] = out
        return self._restart[driver_number]

    def free_laps(self, driver_number: int) -> frozenset[int]:
        """In-laps on which a stop costs nothing for this driver: laps run
        during a red flag after the race start lap (``red_flag_laps``)."""
        if driver_number not in self._free:
            laps = red_flag_laps(self.race, driver_number, self._periods)
            self._free[driver_number] = frozenset(n for n in laps if n >= self.start.lap)
        return self._free[driver_number]

    @property
    def start_lap(self) -> int:
        """The first lap simulated: 1, or the restart lap."""
        return self.start.lap

    def simulate(self, driver_number: int, strategy: Strategy, laps: int | None = None,
                 lap_extra: Mapping[int, float] | None = None,
                 lap_factor: Mapping[int, float] | None = None,
                 pit_loss_override: Mapping[int, float] | None = None,
                 keep_laps: bool = True) -> SimResult:
        """Simulate ``strategy`` for one driver from the race start lap
        (``start_lap``) to lap ``laps``.

        ``laps``: last lap to run (default the full race; lapped drivers run
        fewer). The first stint starts on ``start_lap``, at the strategy's
        first start age; the start loss goes on that lap, and pit laps before
        it are an error.
        Hooks for a safety-car piece, all keyed by lap number:
          ``lap_factor``  multiplies that lap's clean model time (e.g. 1.4 under
                          a safety car), before any start or pit loss is added;
          ``lap_extra``   seconds added to that lap;
          ``pit_loss_override`` total seconds for a stop whose IN-lap is that
                          lap, split between in- and out-lap like the race's
                          estimate. Keys that are not pit laps of this strategy
                          are ignored, so one mapping (e.g. every safety-car
                          lap) can serve every strategy.
        A stop whose in-lap is in ``free_laps`` (a tyre change during a red
        flag) costs nothing, whatever the override says. The restart loss
        (``restart_extra``) goes on the first racing lap after a red flag later
        in the race, for every strategy, like the start loss.
        Raises ValueError for an unfitted driver or compound, or pit laps
        outside the race.
        """
        model = self.model
        n_laps = model.total_laps if laps is None else laps
        first_lap = self.start.lap
        strategy.check_laps(n_laps, first_lap)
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
        free = self.free_laps(driver_number)
        for pit in strategy.pit_laps:
            if pit in free:
                a = b = 0.0
            elif pit_loss_override and pit in pit_loss_override:
                total = float(pit_loss_override[pit])
                a, b = total * share_in, total * (1.0 - share_in)
            else:
                a, b = pl.in_lap, pl.out_lap
            in_loss[pit] = a
            out_loss[pit + 1] = b

        pace = model.driver_pace[driver_number]
        fuel = model.fuel_per_lap
        start = self.start_loss.seconds
        restart = self.restart_extra(driver_number)
        rows: list[SimLap] = []
        total_time = 0.0
        for compound, first, last, age0 in strategy.stints(n_laps, first_lap):
            fit = model.compounds[compound]
            base, deg, deg2 = pace + fit.offset, fit.deg_per_lap, fit.deg2
            for n in range(first, last + 1):
                age = age0 + n - first
                t = base + deg * age + deg2 * age * age - fuel * n
                if lap_factor:
                    t *= lap_factor.get(n, 1.0)
                kinds = []
                if n == first_lap:
                    t += start
                    kinds.append("start" if first_lap == 1 else "restart")
                if n in restart:
                    t += restart[n]
                    kinds.append("restart")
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
        return SimResult(driver_number, strategy, n_laps, total_time, rows, first_lap)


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
             last: int, start: RaceStart | None = None) -> tuple[float, float, int, float]:
    """(real time, simulated time, green laps, green error) over laps first..last.

    Real times are ``span_lap_times`` (a standing restart lap is timed from
    the moment the grid was complete). Green laps leave out the driver's
    safety car / VSC / red flag laps and the restart lap after each
    (``tyres.neutral_laps``). Raises ValueError if a real lap time is missing.
    """
    times = span_lap_times(race, driver_number, start)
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
    first_lap: int = 1     # compared from this lap (the restart lap if lap 1 was neutralised)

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


def _replay_extra(race: Race, driver_number: int, sim: Simulator) -> dict[int, float]:
    """Out-lap loss on the restart lap for a driver who pitted on the lap
    before a rolling restart (the stop itself falls before the compared span,
    but its out-lap is inside it)."""
    start = sim.start
    if start.kind == ROLLING_RESTART and _out_lap_at_restart(race, driver_number, start.lap):
        return {start.lap: sim.pit_loss.out_lap}
    return {}


def _neutral_tail(race: Race, driver_number: int, strategy: Strategy, laps: int,
                  model: TyreModel, first_lap: int) -> tuple[Strategy, int, str | None]:
    """Drop a last stint on a compound the model did not fit when every one of
    its laps ran under a safety car, VSC or red flag (or was the restart lap
    after one, ``tyres.neutral_laps``): the green-lap error never uses those
    laps, so the comparison ends on the lap before its in-lap (Melbourne
    2023: every finisher's SOFT, laps 55-58, all behind the safety car or red
    flag). Returns (strategy, last lap compared, note or None); unchanged if
    nothing is dropped."""
    neutral = neutral_laps(race, driver_number)
    s, end = strategy, laps
    while s.pit_laps and s.compounds[-1] not in model.compounds \
            and all(n in neutral for n in range(s.pit_laps[-1] + 1, end + 1)):
        end = s.pit_laps[-1] - 1
        s = Strategy(s.compounds[:-1], s.pit_laps[:-1], s.start_ages[:-1])
    if end == laps or end < first_lap or any(p >= end for p in s.pit_laps):
        return strategy, laps, None
    dropped = sorted(set(strategy.compounds[len(s.compounds):]))
    span = f"lap {laps}" if end + 2 == laps else f"laps {end + 2}-{laps}"
    note = (f"{_who(race, driver_number)}: {' and '.join(dropped)} ({span}) "
            f"was not fitted and ran only under a safety car, VSC or red flag, which the "
            f"green-lap error leaves out; compared up to lap {end}, before the stop onto it.")
    return s, end, note


def replay(race: Race, model: TyreModel, sim: Simulator | None = None) -> Replay:
    """Simulate every classified driver's real strategy over the laps they
    completed and compare with their real time (sum of their lap durations).

    When lap 1 was neutralised, both run from the restart lap
    (``Simulator.start``); a driver whose restart lap was an out-lap is
    charged the out-lap pit loss on it.

    A last stint on an unfitted compound that ran only under a safety car,
    VSC or red flag is left out, and the comparison ends before it
    (``_neutral_tail``).

    In-sample: ``model`` was fitted on this race, so this checks that the
    pieces add up. It is not a prediction test.
    """
    sim = sim or Simulator(race, model)
    start = sim.start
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
            strategy = real_strategy(race, d, laps, notes, start)
            strategy, laps, tail = _neutral_tail(race, d, strategy, laps, model, start.lap)
            if tail:
                notes.append(tail)
            extra = _replay_extra(race, d, sim)
            if extra:
                notes.append(f"{who}: lap {start.lap} was an out-lap after a stop under the "
                             "safety car; charged the out-lap pit loss.")
            result = sim.simulate(d, strategy, laps=laps, lap_extra=extra or None)
            real, simulated, green, green_error = _compare(race, d, result, start.lap, laps,
                                                           start)
        except ValueError as error:
            skipped.append((who, str(error)))
            continue
        official = r.get("duration")
        rows.append(ReplayRow(d, who, strategy, laps, real, simulated, green, green_error,
                              float(official) if official else None, notes, start.lap))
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


def holdout(race: Race, min_first_stint_laps: int = MIN_FIRST_STINT_LAPS,
            curvature: bool = False) -> Holdout:
    """Predict each driver's race after their first stint, from a model that
    never saw their laps.

    For each classified driver who stopped at least once: refit the tyre model
    without them (compound offsets, degradation, race progress), estimate
    their base pace from the clean laps of their FIRST stint only (median of
    lap time minus the model's tyre and progress terms), re-measure the pit
    and start losses from the other drivers, then predict from their first
    in-lap to the flag and compare with their real time over the same laps.
    A tyre change during a red flag is free and does not end the first stint
    here: the prediction starts at the first stop that costs time (the laps
    before it may then be on two compounds; the model's offsets take care of
    that).
    ``curvature=False`` fits every compound as a straight line (see
    ``tyres.CURVE_RULE``).
    """
    began = time.perf_counter()
    clean, _ = clean_laps(race)
    start = race_start(race)
    base = fit_tyre_model(race, curvature=curvature)   # which compounds can be fitted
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
            strategy, laps, _ = _neutral_tail(race, d, strategy, laps, base, start.lap)
            if not strategy.pit_laps:
                raise ValueError("no pit stop, so nothing after the first stint")
            red = red_flag_laps(race, d)
            paid = [p for p in strategy.pit_laps if p not in red]
            if not paid:
                raise ValueError("every stop was a tyre change during a red flag (free), so "
                                 "nothing after the first stint")
            first = paid[0]
            model = fit_tyre_model(race, exclude_drivers={d}, curvature=curvature)
            own = [row for row in clean if row["driver_number"] == d
                   and row["lap_number"] < first and row["compound"] in model.compounds]
            if len(own) < min_first_stint_laps:
                raise ValueError(f"first stint has {len(own)} clean lap(s), fewer than "
                                 f"{min_first_stint_laps}")
            pace = _median([
                row["lap_duration"] - model.compounds[row["compound"]].offset
                - model.compounds[row["compound"]].wear(row["tyre_age"])
                + model.fuel_per_lap * row["lap_number"] for row in own])
            model = replace(model, driver_pace={**model.driver_pace, d: pace})
            sim = Simulator(race, model, exclude_drivers={d}, start=start)
            result = sim.simulate(d, strategy, laps=laps)
            real, predicted, green, green_error = _compare(race, d, result, first, laps, start)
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


def _clock(seconds: float) -> str:
    return time.strftime("%H:%M:%S", time.gmtime(seconds))


def _start_lines(race: Race, sim: Simulator) -> list[str]:
    """What the simulation starts from, when lap 1 was neutralised."""
    start = sim.start
    if not start.restarted:
        return []
    lines = [f"Lap 1 was neutralised ({start.cause}). Laps 1-{start.lap - 1} are not "
             f"simulated: every total below runs from the restart on lap {start.lap} "
             f"({start.kind})."]
    if start.kind == STANDING_RESTART and start.reference_time is not None:
        lines.append(f"  Restart lap timed for every car from {_clock(start.reference_time)} "
                     "UTC, when the last car crossed the line onto the grid (the cars that "
                     "formed up earlier waited longer).")
    changed = 0
    for d in sorted({row["driver_number"] for row in race.stints}):
        was = tyres_before_restart(race, d, start)
        if was and was[0] != was[-1]:
            changed += 1
    if changed:
        why = ("free under the red flag" if start.kind == STANDING_RESTART
               else "before the compared span")
        lines.append(f"  {changed} driver(s) changed compound before the restart ({why}); "
                     "not counted as stops. Each strategy starts on the restart tyres.")
    return lines


def _red_flag_lines(race: Race, sim: Simulator, rows: Sequence[ReplayRow]) -> list[str]:
    """What the simulator does with red flags after the race start lap."""
    reds = [p for p in _neutral_periods(race)[0]
            if p.kind == "RED" and p.start_lap >= sim.start.lap and p.start_lap < race.total_laps]
    if not reds:
        return []
    which = ", ".join(_period_text(p.kind, p.start_lap, p.end_lap) for p in reds)
    changed = sum(1 for r in rows for pit in r.strategy.pit_laps
                  if pit in sim.free_laps(r.driver_number))
    lines = [f"Red flag later in the race ({which}): a tyre change during it costs nothing "
             f"({changed} in the replay below). The stoppage itself is not simulated: it is in "
             "each real total, so read the green-lap error."]
    for r in sim.restart_losses:
        if r.seconds is not None:
            lines.append(f"  Restart loss after the red flag on lap {r.red_lap} ({r.kind}): "
                         f"lap {r.lap}, the first racing lap, costs {r.seconds:+.2f} s, median "
                         f"of {r.drivers_used} drivers.")
        else:
            lines.append(f"  Restart loss after the red flag on lap {r.red_lap} ({r.kind}): "
                         f"lap {r.lap} not modelled ({r.reason}).")
    return lines


def _race_report(race: Race, model: TyreModel) -> str:
    sim = Simulator(race, model)
    pl, sl = sim.pit_loss, sim.start_loss
    curved = [c for c, f in model.compounds.items() if f.curved]
    lines = [f"Race simulator: {model.race_name}, {model.total_laps} laps",
             f"Tyre model: {', '.join(model.compounds)} fitted; race progress "
             f"{model.fuel_per_lap:.3f} s/lap ({model.fuel_source}); wear "
             + (f"curved for {', '.join(curved)}, a straight line for the rest"
                if curved else "a straight line for every compound")
             + " (python -m f1sim.tyres says why)",
             ""]
    lines += _start_lines(race, sim)
    excluded = "; ".join(f"{n} {reason}" for reason, n in pl.excluded.items())
    lines.append(f"Pit loss, median of {pl.stops_used} green-flag stops: in-lap "
                 f"{pl.in_lap:+.2f} s, out-lap {pl.out_lap:+.2f} s, total {pl.total:.2f} s")
    if excluded:
        lines.append(f"  stops left out: {excluded}")
    lines.append(f"{sim.start.loss_name()} (lap {sl.lap}), median of {sl.drivers_used} "
                 f"drivers: {sl.seconds:+.2f} s")

    rep = replay(race, model, sim)
    lines += _red_flag_lines(race, sim, rep.rows)
    width = max([len(r.strategy.label()) for r in rep.rows] + [8])
    span = ("over the laps they completed." if not sim.start.restarted else
            f"from the restart on lap {sim.start.lap} to their last lap.")
    lines += ["",
              f"Replay: each driver's real strategy {span}",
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
    sim = Simulator(race, model)
    first = sim.start.lap
    strategy = real_strategy(race, driver_number, laps, notes, sim.start)
    extra = _replay_extra(race, driver_number, sim)
    result = sim.simulate(driver_number, strategy, laps=laps, lap_extra=extra or None)
    real = span_lap_times(race, driver_number, sim.start)
    neutral = neutral_laps(race, driver_number)
    lines = [f"{who} {_ascii(d.get('full_name') or '')} (#{driver_number}), "
             f"{model.race_name}: {strategy.label()}, {laps} laps",
             f"Pit loss {sim.pit_loss.total:.2f} s per stop, "
             f"{sim.start.loss_name().lower()} {sim.start_loss.seconds:+.2f} s"]
    if sim.start.restarted:
        lines.append(f"Simulated and compared {sim.start.describe()}.")
        if extra:
            notes.append(f"Lap {first} was an out-lap after a stop under the safety car; "
                         "charged the out-lap pit loss.")
    lines += ["", "Lap  Tyre          Age  Kind       Real s    Sim s  Sim-Real"]
    real_sum = 0.0
    for row in result.laps:
        t = real.get(row.lap_number)
        real_sum += t or 0.0
        real_text = f"{t:8.3f}" if t is not None else "       -"
        diff = f"{row.lap_time - t:+8.3f}" if t is not None else "       -"
        flag = "  SC/VSC" if row.lap_number in neutral else ""
        lines.append(f"{row.lap_number:>3}  {row.compound:<12} {row.tyre_age:>4}  "
                     f"{row.kind:<9} {real_text} {row.lap_time:8.3f}  {diff}{flag}")
    missing = [n for n in range(first, laps + 1) if n not in real]
    span = "" if first == 1 else f" (laps {first}-{laps})"
    lines.append("")
    if missing:
        lines.append(f"Total{span}: no real time for lap(s) {missing}; simulated "
                     f"{result.total_time:.2f} s")
    else:
        lines.append(f"Total{span}: real {real_sum:.2f} s, simulated {result.total_time:.2f} s, "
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
