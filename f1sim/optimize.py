"""Search every sensible tyre strategy for one driver and explain why the best wins.

The search space, for one driver over the laps they completed:

    1 to ``max_stops`` stops (default 3);
    every order of the compounds the tyre model fitted for this race, with
    repeats (MEDIUM HARD HARD is one order), using at least two different dry
    compounds (the F1 rule for a dry race);
    new tyres on every stint, the first one included;
    every stint at least ``min_stint`` laps long, and no longer than that
    compound's cap: the oldest tyre age the compound really reached on a clean
    lap at this race, plus one lap (a new set's Nth lap is at tyre age N - 1),
    plus ``stretch`` laps if asked. The tyre model (a straight line, or a gentle
    curve where the data shows one) has no evidence past that age, and without
    a cap it would run one set for 50 laps.

Every candidate is costed exactly, with no sampling and no pruning by time.
For a strategy on new tyres the simulator's total is a closed form:

    total = sum over laps n of (pace - fuel * n)  +  start loss
          + paid stops * (in-lap loss + out-lap loss)
          + sum over stints of  L * offset[c] + deg[c] * (sum of the L ages)
                                + deg2[c] * (sum of the L squared ages)

with the stint's ages age0 .. age0 + L - 1 (sums in ``_age_sums``); deg2 is 0
for a compound whose wear is a straight line. A stop is paid unless its
in-lap ran during a red flag (``Simulator.free_laps``): a tyre change while
the race is stopped costs nothing, so the search can find it too.

The first line is the same for every strategy of one driver, so the ranking
only depends on the pit stops and the stints. ``strategy_time`` gives that
closed form for any strategy (used tyres too); the tests check that it equals
``Simulator.simulate`` to within 1e-6 s.

Usage:
    from f1sim.optimize import Limits, optimize, breakdown

    sim = Simulator(race, model)
    result = optimize(sim, 16, Limits(max_stops=3, min_stint=5))
    result.best.strategy.label(), result.best.total_time
    result.best_by_stops[2]            # fastest 2-stop, or None
    result.best_by_family[0]           # fastest compound order, with pit-lap ranges
    result.rank_of(sim_time)           # where any total would rank
    breakdown(sim, 16, result.best.strategy, real_strategy(race, 16))

Command line:
    python -m f1sim.optimize 2024 Monza LEC      # one driver
    python -m f1sim.optimize 2024 Monza          # field check: every classified driver
"""

from __future__ import annotations

import argparse
import bisect
import heapq
import itertools
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Iterator, Mapping, Sequence

from f1sim.compare import Comparison, _wrap, compare_strategies
from f1sim.data import OpenF1Error, Race, load_race
from f1sim.sim import (Simulator, Strategy, _ascii, _by_position, _not_classified, _who,
                       completed_laps, find_driver, real_strategy)
from f1sim.tyres import (DRY_COMPOUNDS, MIN_DRIVER_LAPS, TyreModel, clean_laps, fit_tyre_model,
                         neutral_laps)
from f1sim.weather import add_temperature_args, apply_temperature_args

MAX_STOPS = 3          # the most stops the search allows (runtime grows ~ laps^stops)
TIE = 1e-6             # seconds; totals closer than this count as equal

SHORT = {"SOFT": "S", "MEDIUM": "M", "HARD": "H"}


# --------------------------------------------------------------------------
# Limits
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Limits:
    """What the search allows.

    ``max_stops``  1 to 3.
    ``min_stint``  shortest stint in laps (default 5).
    ``stretch``    laps allowed past each compound's cap (default 0).
    ``max_stint``  optional {compound: laps} that replaces the caps read from
                   the race (``stretch`` is not added to these); for tests and
                   what-ifs.
    """

    max_stops: int = 3
    min_stint: int = 5
    stretch: int = 0
    max_stint: Mapping[str, int] | None = None

    def __post_init__(self) -> None:
        def whole(name: str, value, low: int, high: int | None = None) -> None:
            if isinstance(value, bool) or not isinstance(value, int) or value < low \
                    or (high is not None and value > high):
                span = f"{low} to {high}" if high is not None else f">= {low}"
                raise ValueError(f"{name} must be a whole number {span}, got {value!r}")
        whole("max_stops", self.max_stops, 1, MAX_STOPS)
        whole("min_stint", self.min_stint, 1)
        whole("stretch", self.stretch, 0)
        if self.max_stint is not None:
            for c, laps in self.max_stint.items():
                whole(f"max_stint[{c}]", laps, 1)


@dataclass(frozen=True)
class StintCap:
    """Longest stint allowed on one compound."""

    compound: str
    laps: int                       # the cap, stretch included
    oldest_age: int | None          # oldest clean-lap tyre age at this race (None: no clean lap)
    reached_by: tuple[str, ...] = ()   # drivers whose clean lap reached that age
    by_hand: bool = False           # True: ``laps`` came from ``Limits.max_stint``


def stint_caps(race: Race, model: TyreModel, limits: Limits = Limits()) -> dict[str, StintCap]:
    """Cap per fitted compound: oldest clean-lap tyre age + 1 + ``limits.stretch``.

    The oldest age comes from ``tyres.clean_laps(race)``: real laps (no lap 1,
    pit laps, safety car laps or slow laps). A new set's Nth lap is at tyre age
    N - 1, so a stint of (oldest age + 1) laps never runs a lap at an age the
    model has not seen. ``limits.max_stint`` replaces this for the compounds it
    names.
    """
    oldest: dict[str, int] = {}
    who: dict[str, set[str]] = {}
    for row in clean_laps(race)[0]:
        c, age = row["compound"], row["tyre_age"]
        if c not in model.compounds:
            continue
        if age > oldest.get(c, -1):
            oldest[c], who[c] = age, set()
        if age == oldest[c]:
            who[c].add(_who(race, row["driver_number"]))
    caps: dict[str, StintCap] = {}
    for c in model.compounds:
        if limits.max_stint is not None and c in limits.max_stint:
            caps[c] = StintCap(c, limits.max_stint[c], oldest.get(c),
                               tuple(sorted(who.get(c, ()))), by_hand=True)
        elif c in oldest:
            caps[c] = StintCap(c, oldest[c] + 1 + limits.stretch, oldest[c],
                               tuple(sorted(who[c])))
        else:   # fitted but no clean lap left (not possible from fit_tyre_model)
            caps[c] = StintCap(c, 0, None)
    return caps


def _cap_laps(caps: Mapping[str, StintCap | int]) -> dict[str, int]:
    return {c: (v.laps if isinstance(v, StintCap) else int(v)) for c, v in caps.items()}


def compound_orders(compounds: Sequence[str], stops: int) -> list[tuple[str, ...]]:
    """Every order of ``stops + 1`` stints over ``compounds`` (repeats allowed)
    with at least two different dry compounds. Sorted SOFT < MEDIUM < HARD."""
    rank = {c: i for i, c in enumerate(DRY_COMPOUNDS)}
    pool = sorted(set(compounds), key=lambda c: rank.get(c, 99))
    return [seq for seq in itertools.product(pool, repeat=stops + 1)
            if len({c for c in seq if c in DRY_COMPOUNDS}) >= 2]


def _lengths(n_stints: int, laps: int, lo: Sequence[int], hi: Sequence[int]) -> Iterator[tuple]:
    """Every tuple of stint lengths with lo[i] <= L_i <= hi[i] and sum == laps,
    with the first stints ascending (earliest pit laps first). The bounds on
    each stint come from what the later stints can still hold, so no legal
    tuple is skipped."""
    suf_lo = [0] * (n_stints + 1)
    suf_hi = [0] * (n_stints + 1)
    for i in range(n_stints - 1, -1, -1):
        suf_lo[i] = suf_lo[i + 1] + lo[i]
        suf_hi[i] = suf_hi[i + 1] + hi[i]
    if not suf_lo[0] <= laps <= suf_hi[0]:
        return

    def walk(i: int, left: int, prefix: tuple) -> Iterator[tuple]:
        if i == n_stints - 1:
            yield prefix + (left,)
            return
        first = max(lo[i], left - suf_hi[i + 1])
        last = min(hi[i], left - suf_lo[i + 1])
        for length in range(first, last + 1):
            yield from walk(i + 1, left - length, prefix + (length,))

    yield from walk(0, laps, ())


def _pits(lengths: Sequence[int], first_lap: int = 1) -> tuple[int, ...]:
    out, lap = [], first_lap - 1
    for length in lengths[:-1]:
        lap += length
        out.append(lap)
    return tuple(out)


def candidate_strategies(laps: int, compounds: Sequence[str],
                         caps: Mapping[str, StintCap | int],
                         limits: Limits = Limits(), first_lap: int = 1) -> Iterator[Strategy]:
    """Every strategy inside ``limits`` for a race of ``laps`` laps, on new tyres.

    ``compounds``: the fitted compounds to use; ``caps``: longest stint per
    compound (``StintCap`` or laps). ``first_lap``: the lap the race is
    simulated from (the restart lap when lap 1 was neutralised). Order: by
    stops, then compound order, then pit laps. Building a ``Strategy`` costs a
    few microseconds each, so ``optimize`` works on plain tuples instead; this
    is for reuse and tests.
    """
    cap = _cap_laps(caps)
    span = laps - first_lap + 1
    for stops in range(1, limits.max_stops + 1):
        for seq in compound_orders([c for c in compounds if c in cap], stops):
            lo = [limits.min_stint] * len(seq)
            hi = [min(cap[c], span) for c in seq]
            for lengths in _lengths(len(seq), span, lo, hi):
                yield Strategy(seq, _pits(lengths, first_lap))


def limit_problems(strategy: Strategy, laps: int, caps: Mapping[str, StintCap | int],
                   limits: Limits, fitted: Sequence[str] | None = None,
                   first_lap: int = 1) -> list[str]:
    """Plain reasons ``strategy`` is outside the search limits ([] if inside)."""
    cap = _cap_laps(caps)
    fitted = list(cap) if fitted is None else list(fitted)
    out: list[str] = []
    missing = sorted({c for c in strategy.compounds if c not in fitted})
    if missing:
        out.append(f"uses {', '.join(missing)}, which the tyre model did not fit")
    stops = len(strategy.pit_laps)
    if stops == 0:
        out.append("makes no pit stop")
    elif stops > limits.max_stops:
        out.append(f"makes {stops} stops (the search allows up to {limits.max_stops})")
    if not strategy.uses_two_dry_compounds():
        out.append("uses only one dry compound")
    used = [f"{c} {a} lap{'s' if a != 1 else ''} old"
            for c, a in zip(strategy.compounds, strategy.start_ages) if a]
    if used:
        out.append("starts a stint on used tyres (" + ", ".join(used) + "); the search "
                   "uses new tyres")
    for c, first, last, _ in strategy.stints(laps, first_lap):
        length = last - first + 1
        if length < limits.min_stint:
            out.append(f"has a {length}-lap {c} stint (laps {first}-{last}), shorter than "
                       f"{limits.min_stint}")
        if c in cap and length > cap[c]:
            out.append(f"has a {length}-lap {c} stint (laps {first}-{last}), longer than the "
                       f"{cap[c]}-lap cap")
    return out


# --------------------------------------------------------------------------
# Exact totals
# --------------------------------------------------------------------------

def _age_sums(length: int, age0: int = 0) -> tuple[int, int]:
    """(sum of ages, sum of squared ages) over ages age0 .. age0 + length - 1."""
    def squares(n: int) -> int:          # 0^2 + 1^2 + ... + n^2; 0 for n < 0
        return n * (n + 1) * (2 * n + 1) // 6 if n > 0 else 0
    return (length * age0 + length * (length - 1) // 2,
            squares(age0 + length - 1) - squares(age0 - 1))


def _stint_cost(offset: float, deg: float, length: int, age0: int = 0,
                deg2: float = 0.0) -> float:
    """Sum over one stint of offset + deg * tyre age + deg2 * tyre age^2."""
    ages, squares = _age_sums(length, age0)
    return length * offset + deg * ages + deg2 * squares


def _constant(sim: Simulator, driver_number: int, laps: int) -> float:
    """The part of every total that no strategy changes (laps ``sim.start_lap``
    to ``laps``)."""
    m = sim.model
    first = sim.start_lap
    count = laps - first + 1
    lap_sum = (first + laps) * count / 2
    restart = sum(s for n, s in sim.restart_extra(driver_number).items() if first <= n <= laps)
    return (m.driver_pace[driver_number] * count - m.fuel_per_lap * lap_sum
            + sim.start_loss.seconds + restart)


def _stop_cost(sim: Simulator) -> float:
    """What one stop adds in ``Simulator.simulate``: in-lap plus out-lap loss."""
    return sim.pit_loss.in_lap + sim.pit_loss.out_lap


def _paid_stops(sim: Simulator, driver_number: int, strategy: Strategy) -> int:
    """Stops that cost time: all but tyre changes during a red flag."""
    free = sim.free_laps(driver_number)
    return sum(1 for p in strategy.pit_laps if p not in free)


def strategy_time(sim: Simulator, driver_number: int, strategy: Strategy,
                  laps: int | None = None) -> float:
    """Closed-form total time, equal to ``sim.simulate(...).total_time`` (no
    lap_factor, lap_extra or pit_loss_override) to within rounding.

    ``laps`` defaults to the full race, like ``simulate``. Raises ValueError
    like ``simulate``.
    """
    model = sim.model
    n = model.total_laps if laps is None else laps
    strategy.check_laps(n, sim.start_lap)
    if driver_number not in model.driver_pace:
        raise ValueError(f"driver {driver_number} has no fitted pace in {model.race_name}")
    total = _constant(sim, driver_number, n) + \
        _paid_stops(sim, driver_number, strategy) * _stop_cost(sim)
    for c, first, last, age0 in strategy.stints(n, sim.start_lap):
        if c not in model.compounds:
            raise ValueError(f"{c} was not fitted for {model.race_name}")
        fit = model.compounds[c]
        total += _stint_cost(fit.offset, fit.deg_per_lap, last - first + 1, age0, fit.deg2)
    return total


@dataclass(frozen=True)
class Breakdown:
    """``a`` minus ``b`` in seconds, split exactly into three parts.

    pit  = (paid stops of a - paid stops of b) x pit loss per stop (a tyre
           change during a red flag is free)
    wear = sum over laps of the tyre's wear at its age, a minus b
    pace = sum over laps of compound offset, a minus b
    pit + wear + pace = total; driver pace, race progress and start loss are
    the same for both, so they cancel.
    """

    pit: float
    wear: float
    pace: float
    total: float
    stops: tuple[int, int]                 # (a, b)
    laps_by_compound: tuple[dict, dict]    # (a, b): compound -> laps
    free_stops: tuple[int, int] = (0, 0)   # (a, b): stops during a red flag, free


def breakdown(sim: Simulator, driver_number: int, a: Strategy, b: Strategy,
              laps: int | None = None) -> Breakdown:
    """Split ``a`` minus ``b`` into pit stops, tyre wear and compound pace.

    ``laps`` defaults to the laps the driver completed. Both strategies must
    use fitted compounds only (raises ValueError otherwise).
    """
    model = sim.model
    n = completed_laps(sim.race, driver_number) if laps is None else laps
    parts = []
    for s in (a, b):
        wear = pace = 0.0
        per: dict[str, int] = {}
        for c, first, last, age0 in s.stints(n, sim.start_lap):
            if c not in model.compounds:
                raise ValueError(f"{c} was not fitted for {model.race_name}")
            fit = model.compounds[c]
            length = last - first + 1
            ages, squares = _age_sums(length, age0)
            wear += fit.deg_per_lap * ages + fit.deg2 * squares
            pace += length * fit.offset
            per[c] = per.get(c, 0) + length
        parts.append((len(s.pit_laps), wear, pace, per,
                      len(s.pit_laps) - _paid_stops(sim, driver_number, s)))
    (sa, wa, pa, la, fa), (sb, wb, pb, lb, fb) = parts
    pit = ((sa - fa) - (sb - fb)) * _stop_cost(sim)
    return Breakdown(pit, wa - wb, pa - pb, pit + (wa - wb) + (pa - pb), (sa, sb), (la, lb),
                     (fa, fb))


# --------------------------------------------------------------------------
# The search
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Entry:
    strategy: Strategy
    total_time: float

    @property
    def stops(self) -> int:
        return len(self.strategy.pit_laps)


@dataclass(frozen=True)
class Family:
    """The best strategy of one compound order, and how flat its optimum is."""

    compounds: tuple[str, ...]
    best: Entry
    candidates: int
    # For each stop, the earliest and latest in-lap among this order's
    # strategies within ``window`` seconds of its best (each stop on its own).
    pit_ranges: tuple[tuple[int, int], ...]


@dataclass
class OptimizeResult:
    driver_number: int
    laps: int
    limits: Limits
    caps: dict[str, StintCap]
    compounds: tuple[str, ...]           # compounds searched (the fitted ones)
    stop_cost: float                     # seconds per stop
    window: float                        # seconds, for Family.pit_ranges
    candidates: int
    candidates_by_stops: dict[int, int]
    entries: list[Entry]                 # fastest first: the top ``keep`` (all if keep=None)
    best_by_family: list[Family]         # fastest first
    best_by_stops: dict[int, Entry | None]
    seconds: float                       # search runtime
    _totals: list[float] = field(default_factory=list, repr=False)   # every total, sorted
    first_lap: int = 1                   # the race start lap (the restart lap if lap 1
                                         # was neutralised); stints run from it

    @property
    def best(self) -> Entry | None:
        return self.entries[0] if self.entries else None

    def rank_of(self, total_time: float) -> int:
        """1 + how many candidates are faster than ``total_time`` by more than
        1e-6 s. For a candidate this is its rank (ties share a rank)."""
        return 1 + bisect.bisect_left(self._totals, total_time - TIE)


@dataclass
class _Search:
    """The driver-independent part of a search: totals without the constant."""

    candidates_by_stops: dict[int, int]
    entries: list[tuple]          # (var, stops, pits, seq), fastest first
    families: list[tuple]         # (var, stops, pits, seq, count, ranges)
    totals: list[float]           # sorted var totals of every candidate
    seconds: float


def _sort_key(var: float, stops: int, pits: tuple, seq: tuple) -> tuple:
    rank = {c: i for i, c in enumerate(DRY_COMPOUNDS)}
    return (round(var, 6), stops, tuple(rank.get(c, 9) for c in seq), pits)


def _search(model: TyreModel, stop_cost: float, laps: int, compounds: Sequence[str],
            cap: Mapping[str, int], limits: Limits, keep: int | None,
            window: float, free: frozenset = frozenset()) -> _Search:
    """``free``: in-laps (counted from 1 = the first lap simulated) on which a
    stop costs nothing (a tyre change during a red flag)."""
    began = time.perf_counter()
    costs: dict[str, list[float]] = {}
    for c in compounds:
        fit = model.compounds[c]
        top = min(cap[c], laps)
        costs[c] = [_stint_cost(fit.offset, fit.deg_per_lap, n, 0, fit.deg2)
                    for n in range(top + 1)]
    by_stops: dict[int, int] = {}
    entries: list[tuple] = []
    families: list[tuple] = []
    totals: list[float] = []
    for stops in range(1, limits.max_stops + 1):
        by_stops[stops] = 0
        for seq in compound_orders(compounds, stops):
            lo = [limits.min_stint] * len(seq)
            hi = [min(cap[c], laps) for c in seq]
            table = [costs[c] for c in seq]
            base = stops * stop_cost
            rows = []
            for lengths in _lengths(len(seq), laps, lo, hi):
                var = base
                for t, length in zip(table, lengths):
                    var += t[length]
                if free:
                    lap = 0
                    for length in lengths[:-1]:
                        lap += length
                        if lap in free:
                            var -= stop_cost
                rows.append((var, lengths))
            if not rows:
                continue
            by_stops[stops] += len(rows)
            best_var = min(r[0] for r in rows)
            near = [r[1] for r in rows if r[0] <= best_var + window + TIE]
            best_lengths = min((r for r in rows if r[0] <= best_var + TIE),
                               key=lambda r: _pits(r[1]))[1]
            pit_lists = [_pits(lengths) for lengths in near]
            ranges = tuple((min(p[k] for p in pit_lists), max(p[k] for p in pit_lists))
                           for k in range(stops))
            families.append((best_var, stops, _pits(best_lengths), seq, len(rows), ranges))
            totals.extend(r[0] for r in rows)
            chosen = rows if keep is None else heapq.nsmallest(
                keep, rows, key=lambda r: (round(r[0], 6), _pits(r[1])))
            entries.extend((var, stops, _pits(lengths), seq) for var, lengths in chosen)
    entries.sort(key=lambda e: _sort_key(*e))
    if keep is not None:
        entries = entries[:keep]
    families.sort(key=lambda f: _sort_key(*f[:4]))
    totals.sort()
    return _Search(by_stops, entries, families, totals, time.perf_counter() - began)


def optimize(sim: Simulator, driver_number: int, limits: Limits = Limits(),
             laps: int | None = None, keep: int | None = 100, window: float = 1.0,
             caps: Mapping[str, StintCap] | None = None,
             _cache: dict | None = None) -> OptimizeResult:
    """Rank every strategy inside ``limits`` for one driver, exactly.

    ``laps`` defaults to the laps the driver completed. ``keep``: how many of
    the fastest strategies to return in ``entries`` (None = all of them).
    ``window``: seconds for ``Family.pit_ranges``. ``caps``: stint caps from
    ``stint_caps`` (computed if not given). Totals equal
    ``sim.simulate(driver, strategy, laps=laps).total_time``.

    In this model driver pace only adds the same amount to every total, so
    drivers with the same number of laps (and red flag laps) get the same
    ranking; ``_cache``
    (a dict) lets a caller reuse one search for them.
    Raises ValueError for a driver without a fitted pace.
    """
    model = sim.model
    if driver_number not in model.driver_pace:
        raise ValueError(f"driver {driver_number} has no fitted pace in {model.race_name}")
    n = completed_laps(sim.race, driver_number) if laps is None else laps
    first = sim.start_lap
    span = n - first + 1
    if span < 2:
        where = "" if first == 1 else f" from the restart on lap {first}"
        raise ValueError(f"a pit stop needs at least 2 laps{where}; this driver has "
                         f"{max(span, 0)}")
    caps = dict(caps) if caps is not None else stint_caps(sim.race, model, limits)
    cap = _cap_laps(caps)
    compounds = tuple(c for c in DRY_COMPOUNDS if c in model.compounds and cap.get(c, 0) > 0)
    stop_cost = _stop_cost(sim)
    # The search works on stint lengths over the laps simulated; pit laps are
    # shifted to the race's own lap numbers below.
    free = frozenset(p - first + 1 for p in sim.free_laps(driver_number) if first <= p < n)
    key = (span, limits.max_stops, limits.min_stint, tuple(sorted(cap.items())), compounds,
           keep, window, stop_cost, free)
    if _cache is not None and key in _cache:
        found = _cache[key]
    else:
        found = _search(model, stop_cost, span, compounds, cap, limits, keep, window, free)
        if _cache is not None:
            _cache[key] = found
    const = _constant(sim, driver_number, n)
    shift = first - 1

    def entry(var: float, pits: tuple, seq: tuple) -> Entry:
        return Entry(Strategy(seq, tuple(p + shift for p in pits)), const + var)

    entries = [entry(var, pits, seq) for var, _, pits, seq in found.entries]
    families = [Family(seq, entry(var, pits, seq), count,
                       tuple((a + shift, b + shift) for a, b in ranges))
                for var, _, pits, seq, count, ranges in found.families]
    by_stops: dict[int, Entry | None] = {s: None for s in range(1, limits.max_stops + 1)}
    for f in families:
        if by_stops[f.best.stops] is None:
            by_stops[f.best.stops] = f.best
    return OptimizeResult(driver_number, n, limits, caps, compounds, stop_cost, window,
                          sum(found.candidates_by_stops.values()),
                          dict(found.candidates_by_stops), entries, families, by_stops,
                          found.seconds, [const + t for t in found.totals], first)


# --------------------------------------------------------------------------
# One driver's report
# --------------------------------------------------------------------------

@dataclass
class RealCheck:
    """The driver's real strategy against the search."""

    strategy: Strategy | None
    problems: list[str]               # why it is outside the limits ([] = inside)
    error: str | None                 # why it cannot be simulated at all
    total_time: float | None = None   # simulated, as really run
    rank: int | None = None           # only when inside the limits
    comparison: Comparison | None = None   # best minus real, with +-
    breakdown: Breakdown | None = None     # best minus real
    notes: list[str] = field(default_factory=list)


@dataclass
class Closeness:
    """One strategy against the best: other minus best, with the +-."""

    entry: Entry
    delta: float
    stderr: float
    too_close_to_call: bool


@dataclass
class DriverReport:
    race_name: str
    driver_number: int
    acronym: str
    full_name: str
    race_laps: int
    result: OptimizeResult
    real: RealCheck
    close: dict[tuple, Closeness]          # by (compounds, pit_laps) of the strategy
    vs_stops: dict[int, Breakdown]         # best minus the best with that many stops
    pit_loss_stops: int
    unfitted: list[str]                    # dry compounds the model did not fit
    model_warnings: list[str]


def _key(s: Strategy) -> tuple:
    return (s.compounds, s.pit_laps)


def _closeness(sim: Simulator, d: int, best: Entry, other: Entry, laps: int) -> Closeness:
    c = compare_strategies(sim, d, best.strategy, other.strategy, laps, keep_laps=False)
    return Closeness(other, c.delta, c.delta_stderr, c.too_close_to_call)


def _check_real(sim: Simulator, d: int, result: OptimizeResult) -> RealCheck:
    race, model = sim.race, sim.model
    notes: list[str] = []
    try:
        real = real_strategy(race, d, result.laps, notes, sim.start)
    except ValueError as error:
        return RealCheck(None, [], f"the real strategy cannot be read from the data ({error})",
                         notes=notes)
    problems = limit_problems(real, result.laps, result.caps, result.limits, model.compounds,
                              sim.start_lap)
    neutral = neutral_laps(race, d)
    free = sim.free_laps(d)
    for pit in real.pit_laps:
        if pit in free:
            notes.append(f"The real stop on lap {pit} was a tyre change during the red flag: "
                         "free, for every strategy.")
        elif pit in neutral or pit + 1 in neutral:
            notes.append(f"The real stop on lap {pit} came under (or next to) a safety car or "
                         "VSC, where a stop costs less; the model charges a full green-flag "
                         "stop.")
    missing = [c for c in real.compounds if c not in model.compounds]
    if missing:
        return RealCheck(real, problems, f"it uses {missing[0]}, which the tyre model did not "
                         f"fit for {model.race_name}, so it cannot be simulated", notes=notes)
    check = RealCheck(real, problems, None, notes=notes)
    check.total_time = strategy_time(sim, d, real, result.laps)
    if not problems:
        check.rank = result.rank_of(check.total_time)
    best = result.best
    if best is not None:
        check.comparison = compare_strategies(sim, d, real, best.strategy, result.laps,
                                              keep_laps=False)
        check.breakdown = breakdown(sim, d, best.strategy, real, result.laps)
    return check


def build_driver_report(race: Race, model: TyreModel, driver: str | int,
                        limits: Limits = Limits(), top: int = 10, show_all: bool = False,
                        window: float = 1.0, sim: Simulator | None = None) -> DriverReport:
    """Everything the one-driver command prints. Raises LookupError or
    ValueError with a plain message."""
    d = driver if isinstance(driver, int) else find_driver(race, str(driver))
    who = _who(race, d)
    laps = completed_laps(race, d)
    reason = _not_classified(race, d)
    if reason:
        raise ValueError(f"{who} {reason} ({laps} lap{'s' if laps != 1 else ''} completed). "
                         "The optimizer needs a classified finisher, so the race can be run "
                         "to the flag.")
    if d not in model.driver_pace:
        raise ValueError(f"{who} has no fitted pace in the {model.race_name} tyre model (it "
                         f"needs at least {MIN_DRIVER_LAPS} clean laps from a driver).")
    sim = sim or Simulator(race, model)
    result = optimize(sim, d, limits, laps, keep=max(top, 100), window=window)
    real = _check_real(sim, d, result)

    close: dict[tuple, Closeness] = {}
    vs_stops: dict[int, Breakdown] = {}
    best = result.best
    if best is not None:
        shown = result.entries[:top] if show_all else [f.best for f in result.best_by_family[:top]]
        for e in shown + [e for e in result.best_by_stops.values() if e is not None]:
            if _key(e.strategy) not in close:
                close[_key(e.strategy)] = _closeness(sim, d, best, e, result.laps)
        for stops, e in result.best_by_stops.items():
            if e is not None and stops != best.stops:
                vs_stops[stops] = breakdown(sim, d, best.strategy, e.strategy, result.laps)
    info = race.driver(d) or {}
    unfitted = [c for c in DRY_COMPOUNDS if c not in model.compounds]
    return DriverReport(model.race_name, d, who, str(info.get("full_name") or ""),
                        race.total_laps, result, real, close, vs_stops,
                        sim.pit_loss.stops_used, unfitted, list(model.warnings))


# --------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------

IGNORES = [
    "traffic and track position: every car runs alone in clean air;",
    "safety cars and VSCs, which make a stop cheaper (python -m f1sim.risk adds them);",
    "undercut and overcut against rivals, and team orders;",
    "how many sets of each compound the driver really had left (every stint here is a "
    "new set, the first one included);",
    "tyre 'cliff' behaviour: wear is a straight line, or a gentle curve where the data "
    "shows one, so stints are capped at the oldest age seen;",
    "hindsight: the tyre numbers and the pit loss come from this same race, which no "
    "team had before the start.",
]

_NUMBER_WORDS = {1: "One", 2: "Two", 3: "Three"}


def _signed(v: float, digits: int = 2) -> str:
    """'+1.25'; a value that rounds to zero prints as '+0.00', never '-0.00'."""
    return f"{0.0 if abs(v) < 0.5 * 10 ** -digits else v:+.{digits}f}"


def _lap_shift(bd: Breakdown) -> str:
    a, b = bd.laps_by_compound
    parts = []
    for c in DRY_COMPOUNDS:
        diff = a.get(c, 0) - b.get(c, 0)
        if diff:
            parts.append(f"{c} {diff:+d}")
    return ", ".join(parts)


def explain(bd: Breakdown, winner: str = "it") -> str:
    """One or two plain sentences from a breakdown of winner minus other."""
    parts = []
    sa, sb = bd.stops
    n = (sa - bd.free_stops[0]) - (sb - bd.free_stops[1])     # stops that cost time
    if n:
        word = _NUMBER_WORDS.get(abs(n), str(abs(n)))
        noun = "stop" if abs(n) == 1 else "stops"
        verb = ("save" if abs(n) > 1 else "saves") if n < 0 else \
            ("cost" if abs(n) > 1 else "costs")
        parts.append(f"{word} {'fewer' if n < 0 else 'more'} {noun} {verb} "
                     f"{abs(bd.pit):.1f} s")
    if abs(bd.wear) >= 0.05:
        if bd.wear > 0:
            parts.append(f"more tyre wear costs {bd.wear:.1f} s")
        else:
            parts.append(f"less tyre wear saves {-bd.wear:.1f} s")
    else:
        parts.append("tyre wear is about the same")
    shift = _lap_shift(bd)
    if abs(bd.pace) >= 0.05:
        verb = "costs" if bd.pace > 0 else "saves"
        parts.append(f"the compound mix ({shift} laps) {verb} {abs(bd.pace):.1f} s in pace")
    elif shift:
        parts.append(f"the compound mix ({shift} laps) changes pace by under 0.1 s")
    text = "; ".join(parts)
    text = text[0].upper() + text[1:] + "."
    net = bd.total
    if abs(net) < 0.05:
        return text + f" Net: the same time ({net:+.2f} s)."
    return text + f" Net: {winner} is {abs(net):.1f} s {'faster' if net < 0 else 'slower'}."


def at_cap(entry: Entry, result: OptimizeResult) -> list[tuple[str, int]]:
    """(compound, cap) for each stint of ``entry`` that is exactly as long as its cap."""
    cap = _cap_laps(result.caps)
    out = []
    for c, first, last, _ in entry.strategy.stints(result.laps, result.first_lap):
        if last - first + 1 == cap.get(c) and (c, cap[c]) not in out:
            out.append((c, cap[c]))
    return out


def _ranges_text(ranges: Sequence[tuple[int, int]]) -> str:
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in ranges)


def _cap_lines(rep: DriverReport) -> list[str]:
    res = rep.result
    out = []
    for c in res.compounds:
        cap = res.caps[c]
        if cap.by_hand or cap.oldest_age is None:
            seen = "" if cap.oldest_age is None else f"; oldest clean lap: age {cap.oldest_age}"
            out.append(f"    {c:<7} {cap.laps:>3} laps (set by hand{seen})")
            continue
        who = ", ".join(cap.reached_by[:3]) + (" ..." if len(cap.reached_by) > 3 else "")
        extra = f"; + {res.limits.stretch} stretch" if res.limits.stretch else ""
        out.append(f"    {c:<7} {cap.laps:>3} laps (oldest clean lap: age {cap.oldest_age}, "
                   f"{who}{extra})")
    return out


def _table(rows: list[tuple[str, Entry, str]], rep: DriverReport, best: Entry,
           with_pits: bool) -> list[str]:
    """rows: (rank text, entry, pit-range text)."""
    width = max([len(e.strategy.label()) for _, e, _ in rows] + [8])
    head = (f"{'Rank':>4}  {'Strategy':<{width}}  Stops    Total s   Gap s  +- s"
            + ("  Pits within window" if with_pits else ""))
    out = [head]
    for rank, e, pits in rows:
        cl = rep.close.get(_key(e.strategy))
        gap = e.total_time - best.total_time
        pm = "    -" if cl is None or e == best else f"{cl.stderr:5.1f}"
        mark = "*" if cl is not None and e != best and cl.too_close_to_call else " "
        line = (f"{rank:>4}  {e.strategy.label():<{width}}  {e.stops:>5}  {e.total_time:9.2f}  "
                f"{gap:6.2f}  {pm}{mark}")
        if with_pits:
            line += f" {pits}"
        out.append(line.rstrip())
    return out


def _ranked(entries: list[Entry]) -> list[str]:
    """Rank text with '=' for exact ties with the row above."""
    out, rank, prev = [], 0, None
    for i, e in enumerate(entries):
        if prev is not None and abs(e.total_time - prev) <= TIE:
            out.append(f"={rank}")
        else:
            rank = i + 1
            out.append(str(rank))
        prev = e.total_time
    return out


def format_driver_report(rep: DriverReport, top: int = 10, show_all: bool = False) -> str:
    res = rep.result
    lim = res.limits
    lines = [f"Strategy optimizer: {rep.acronym} {_ascii(rep.full_name)} (#{rep.driver_number}), "
             f"{rep.race_name}, {res.laps} laps"]
    lines += _wrap("Clean-air model only: no traffic, safety cars or rivals. The same tyre "
                   "model and pit loss as the compare command.")
    lines += _restart_lines(res.first_lap)
    lines += ["", "Limits:",
              f"  Stops: 1 to {lim.max_stops} (--max-stops); at least two different dry "
              "compounds; new tyres every stint"]
    fitted = ", ".join(res.compounds) or "none"
    not_fitted = (f" ({', '.join(rep.unfitted)} not fitted: too few clean laps)"
                  if rep.unfitted else "")
    lines.append(f"  Compounds: {fitted}{not_fitted}")
    lines.append(f"  Shortest stint: {lim.min_stint} laps (--min-stint)")
    if lim.max_stint is None:
        lines.append(f"  Longest stint: the oldest tyre age on a clean lap at this race, plus 1 "
                     f"lap, plus --stretch {lim.stretch}:")
    else:
        lines.append("  Longest stint (some set by hand):")
    lines += _cap_lines(rep)
    lines.append(f"  Pit loss: {res.stop_cost:.2f} s per stop (median of {rep.pit_loss_stops} "
                 "green-flag stops at this race)")
    counts = ", ".join(f"{s} stop{'s' if s > 1 else ''} {n:,}"
                       for s, n in res.candidates_by_stops.items())
    lines.append(f"  Searched {res.candidates:,} strategies ({counts}),")
    lines.append(f"  every one costed exactly, in {res.seconds:.1f} s")
    for s, e in res.best_by_stops.items():
        if e is None:
            lines.append(f"  No legal {s}-stop strategy: the caps and minimum stint leave none "
                         f"for {res.laps} laps (try --stretch).")
    best = res.best
    if best is None:
        lines += ["", "No strategy fits these limits. Try --stretch N or a lower --min-stint."]
        return "\n".join(lines)

    # Top strategies
    lines.append("")
    if show_all:
        entries = res.entries[:top]
        lines.append(f"Top {len(entries)} strategies (every pit lap listed; --all):")
        rows = [(r, e, "") for r, e in zip(_ranked(entries), entries)]
        lines += _table(rows, rep, best, with_pits=False)
    else:
        fams = res.best_by_family[:top]
        lines.append(f"Top {len(fams)} compound orders, the best pit laps of each. \"Pits within "
                     f"window\": the in-laps")
        lines.append(f"that keep that order within {res.window:g} s of its own best (each stop "
                     "on its own; --all lists every one).")
        rows = [(r, f.best, _ranges_text(f.pit_ranges))
                for r, f in zip(_ranked([f.best for f in fams]), fams)]
        lines += _table(rows, rep, best, with_pits=True)
    lines.append("+- = the gap's range from compare (degradation, compound pace, pit loss each "
                 "moved by")
    lines.append("one standard error); * = too close to call against the best.")
    ties = [f for f in res.best_by_family[1:top] if abs(f.best.total_time - best.total_time) <= TIE]
    if ties or any(abs(e.total_time - best.total_time) <= TIE for e in res.entries[1:2]):
        lines += _wrap("'=' marks an exact tie. With new tyres and wear set by tyre age, the order "
                       "of the stints does not change the total, so the same stints in another "
                       "order tie.")

    # Best per stop count
    lines += ["", "Best for each number of stops:"]
    width = max(len(e.strategy.label()) for e in res.best_by_stops.values() if e) + 2
    for s, e in res.best_by_stops.items():
        if e is None:
            lines.append(f"  {s} stop{'s' if s > 1 else ' '}  (none inside the limits)")
            continue
        gap = e.total_time - best.total_time
        cl = rep.close.get(_key(e.strategy))
        if e == best:
            extra = "best overall"
        else:
            extra = f"+{gap:.1f} s (+- {cl.stderr:.1f} s)"
            if cl.too_close_to_call:
                extra += ", too close to call"
        lines.append(f"  {s} stop{'s' if s > 1 else ' '}  {e.strategy.label():<{width}}"
                     f"{e.total_time:9.2f}  {extra}")

    capped = at_cap(best, res)
    if capped:
        lines += _wrap("Note: the best strategy's " + " and ".join(
            f"{c} stint is at its {n}-lap cap" for c, n in capped) + ", so the cap may be "
            "what sets its length. The model has no evidence past that tyre age; --stretch N "
            "shows what it would pick without the cap.")

    # The real strategy
    real = rep.real
    lines += [""]
    if real.strategy is None:
        lines.append(f"Real strategy: {real.error}.")
    else:
        lines.append(f"Real strategy: {real.strategy.label()}"
                     + (f", {real.total_time:.2f} s simulated" if real.total_time else ""))
        if real.problems:
            lines += _wrap("  Outside the search limits, so it has no rank: it "
                           + "; it ".join(real.problems) + ".", indent="  ")
        if real.error:
            lines += _wrap(f"  Not simulated: {real.error}.", indent="  ")
        elif real.comparison is not None:
            c = real.comparison
            gap = -c.delta
            if real.rank is not None:
                lines.append(f"  Rank {real.rank:,} of {res.candidates:,} strategies.")
            if abs(gap) <= TIE:
                lines.append("  It is the model's best (or ties with it).")
            else:
                said = (f"  {abs(gap):.1f} s {'slower' if gap > 0 else 'faster'} than the best "
                        f"(+- {c.delta_stderr:.1f} s)")
                if gap < 0:
                    said += "; it beats every strategy inside the limits"
                lines.append(said + (": too close to call." if c.too_close_to_call else "."))
        for note in real.notes:
            lines += _wrap(_ascii(note), indent="  ")

    # Why the best wins
    columns: list[tuple[str, Breakdown]] = []
    if real.breakdown is not None and abs(real.breakdown.total) > TIE:
        columns.append(("vs real", real.breakdown))
    for s, bd in sorted(rep.vs_stops.items()):
        columns.append((f"vs best {s}-stop", bd))
    if columns:
        lines += ["", f"Why {best.strategy.label()} wins: best minus the other, seconds "
                      "(exact; the parts add up):"]
        head = f"  {'':<34}" + "".join(f"{name:>16}" for name, _ in columns)
        lines.append(head)
        rows = [("Pit stops (stops x pit loss)", "pit"),
                ("Tyre wear (by tyre age, all laps)", "wear"),
                ("Compound pace (offset, all laps)", "pace"), ("Total", "total")]
        for label, attr in rows:
            lines.append(f"  {label:<34}" + "".join(f"{_signed(getattr(bd, attr)):>16}"
                                                     for _, bd in columns))
        lines.append(f"  {'Stops (best, other)':<34}" + "".join(
            f"{f'{bd.stops[0]}, {bd.stops[1]}':>16}" for _, bd in columns))
        for name, bd in columns:
            lines += _wrap(f"{name.capitalize()}: " + explain(bd, "the best"), indent="  ")

    # Cannot be told apart
    close = [cl for cl in rep.close.values() if cl.entry != best and cl.too_close_to_call]
    clear = [cl for cl in rep.close.values() if cl.entry != best and not cl.too_close_to_call]
    lines.append("")
    if close:
        lines += _wrap("Cannot be told apart from the best (the gap is inside its +-): "
                       + "; ".join(f"{cl.entry.strategy.label()} (+{abs(cl.delta):.1f} +- "
                                   f"{cl.stderr:.1f} s)" for cl in close) + ".")
    else:
        lines += _wrap("Every other strategy listed is slower than the best by more than its "
                       "+-.")
    if clear:
        nearest = min(clear, key=lambda cl: cl.delta)
        lines += _wrap(f"The closest one that is clearly slower: {nearest.entry.strategy.label()} "
                       f"(+{abs(nearest.delta):.1f} +- {nearest.stderr:.1f} s).")
    if not show_all:
        lines += _wrap(f"Moving a stop anywhere inside the window column changes that compound "
                       f"order's total by {res.window:g} s or less.")
    lines += ["", "What this ignores:"]
    for text in IGNORES:
        wrapped = _wrap(text, indent="    ")
        lines += ["  - " + wrapped[0].lstrip()] + wrapped[1:]
    if rep.model_warnings:
        lines += ["", "Tyre model warnings:"]
        for w in rep.model_warnings:
            lines += _wrap(_ascii(w), indent="  ")
    return "\n".join(line.rstrip() for line in lines)


# --------------------------------------------------------------------------
# Field check
# --------------------------------------------------------------------------

@dataclass
class FieldRow:
    driver_number: int
    acronym: str
    position: int
    laps: int
    best: Entry
    real: RealCheck

    @property
    def real_stops(self) -> int | None:
        return len(self.real.strategy.pit_laps) if self.real.strategy else None

    @property
    def gap(self) -> float | None:
        """Real minus the model's best, seconds (None if not simulated)."""
        c = self.real.comparison
        return None if c is None else -c.delta


@dataclass
class FieldCheck:
    race_name: str
    rows: list[FieldRow]
    skipped: list[tuple[str, str]]
    best_by_laps: dict[int, OptimizeResult]
    seconds: float


def field_check(race: Race, model: TyreModel, limits: Limits = Limits(),
                sim: Simulator | None = None) -> FieldCheck:
    """The model's best strategy for every classified driver it can model,
    and how far each real strategy was from it."""
    began = time.perf_counter()
    sim = sim or Simulator(race, model)
    caps = stint_caps(race, model, limits)
    cache: dict = {}
    rows, skipped = [], []
    by_laps: dict[int, OptimizeResult] = {}
    for r in _by_position(race):
        d = r["driver_number"]
        who = _who(race, d)
        reason = _not_classified(race, d)
        if reason:
            skipped.append((who, reason))
            continue
        if d not in model.driver_pace:
            skipped.append((who, "no fitted pace in the tyre model"))
            continue
        result = optimize(sim, d, limits, keep=1, caps=caps, _cache=cache)
        if result.best is None:
            skipped.append((who, f"no legal strategy for {result.laps} laps"))
            continue
        by_laps.setdefault(result.laps, result)
        rows.append(FieldRow(d, who, r.get("position"), result.laps, result.best,
                             _check_real(sim, d, result)))
    return FieldCheck(model.race_name, rows, skipped, by_laps, time.perf_counter() - began)


def short_label(strategy: Strategy) -> str:
    """'M 15 H' for 'MEDIUM 15 HARD'."""
    parts = [SHORT.get(strategy.compounds[0], strategy.compounds[0])]
    for lap, c in zip(strategy.pit_laps, strategy.compounds[1:]):
        parts += [str(lap), SHORT.get(c, c)]
    return " ".join(parts)


def _short_problems(real: RealCheck) -> list[str]:
    """A few words on why a real strategy is not ranked."""
    out = []
    for p in real.problems:
        stint = re.match(r"has a (\d+)-lap (\w+) stint", p)
        if "did not fit" in p:
            out.append(p.replace("uses ", "").replace(", which the tyre model did not fit",
                                                      " not fitted"))
        elif "used tyres" in p:
            out.append("used tyres")
        elif stint:
            c = SHORT.get(stint.group(2), stint.group(2))
            out.append(f"{stint.group(1)}-lap {c} " + ("< min" if "shorter" in p else "> cap"))
        elif "stops (" in p:
            out.append(p.split(" (")[0].replace("makes ", ""))
        else:
            out.append(p)
    if real.error:   # not simulated: the unfitted compound is the reason that matters
        out = [p for p in out if "not fitted" in p] or ["not simulated"]
    return out


def _median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def _restart_lines(first_lap: int) -> list[str]:
    if first_lap == 1:
        return []
    return _wrap(f"Lap 1 was neutralised: every strategy and total runs from the restart on lap "
                 f"{first_lap}, and the first stint is on the tyres fitted for it.")


def format_field_check(fc: FieldCheck, sim: Simulator) -> str:
    lines = [f"Field check: {fc.race_name}, the model's best strategy against what each driver "
             "really did"]
    lines += _wrap("Clean-air model only: no traffic, safety cars or rivals. In this model "
                   "driver pace adds the same time to every strategy, so every driver on the "
                   "same number of laps gets the same best strategy.")
    lines += _restart_lines(sim.start_lap)
    any_result = next(iter(fc.best_by_laps.values()), None)
    if any_result is not None:
        caps = ", ".join(f"{c} {any_result.caps[c].laps}" for c in any_result.compounds)
        lim = any_result.limits
        lines += _wrap(f"Limits: 1-{lim.max_stops} stops, stints {lim.min_stint} laps or more, "
                       f"longest stint in laps {caps}; pit loss {any_result.stop_cost:.2f} s.")
    lines += ["", "Model's best:"]
    for laps, res in sorted(fc.best_by_laps.items(), reverse=True):
        b = res.best
        per = []
        for s, e in res.best_by_stops.items():
            per.append(f"{s}-stop " + (f"+{e.total_time - b.total_time:.1f}" if e else "none"))
        lines.append(f"  {laps} laps: {b.strategy.label()} ({b.stops} stop"
                     f"{'s' if b.stops > 1 else ''}); best " + ", ".join(per) + " s")
        capped = at_cap(b, res)
        if capped:
            lines.append("    at the cap: " + ", ".join(f"{c} {n} laps" for c, n in capped)
                         + " (--stretch N to look past it)")
    width = max([len(short_label(r.real.strategy)) for r in fc.rows if r.real.strategy] + [13])
    lines += ["", f"Drv  Pos  Laps  {'Real strategy':<{width}}  Stops  Real-best s   +- s  Note"]
    for r in fc.rows:
        label = short_label(r.real.strategy) if r.real.strategy else "(unknown)"
        stops = r.real_stops if r.real_stops is not None else "-"
        if r.gap is None:
            gap, pm = "-", "-"
        else:
            gap = "+0.0" if abs(r.gap) < 0.05 else f"{r.gap:+.1f}"
            pm = f"{r.real.comparison.delta_stderr:.1f}"
        note = _short_problems(r.real)
        if r.real.comparison is not None and r.real.comparison.too_close_to_call:
            note.append("close")
        if any("safety car" in n for n in r.real.notes):
            note.append("SC stop")
        lines.append(f"{r.acronym:<4} {r.position:>3}  {r.laps:>4}  {label:<{width}}  "
                     f"{stops:>5}  {gap:>11}  {pm:>5}  {'; '.join(note)}".rstrip())
    lines.append("Strategy: S, M, H = soft, medium, hard, with the in-lap of each stop between.")
    lines += _wrap("Notes: close = too close to call (the gap is inside its +-); SC stop = a "
                   "real stop under a safety car or VSC, which cost less than the full "
                   "green-flag stop the model charges; < min, > cap, used tyres, N stops, "
                   "not fitted = outside the search limits, so not ranked.")

    # Stop counts
    model_stops: dict[int, int] = {}
    real_stops: dict[int, int] = {}
    for r in fc.rows:
        model_stops[r.best.stops] = model_stops.get(r.best.stops, 0) + 1
        if r.real_stops is not None:
            real_stops[r.real_stops] = real_stops.get(r.real_stops, 0) + 1

    def counts(d: dict[int, int]) -> str:
        words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
        return ", ".join(f"{n} {words.get(s, str(s))}-stop" for s, n in sorted(d.items()))
    lines += [""] + _wrap(f"Stops, {len(fc.rows)} drivers: the model's best is "
                          f"{counts(model_stops)}; really {counts(real_stops)}.")
    groups: dict[int, list[float]] = {}
    for r in fc.rows:
        if r.gap is not None and r.real_stops is not None:
            groups.setdefault(r.real_stops, []).append(r.gap)
    if groups:
        text = "Real minus the model's best, median by real stops: " + ", ".join(
            f"{s} stop{'s' if s > 1 else ''} {_median(g):+.1f} s ({len(g)} driver"
            f"{'s' if len(g) > 1 else ''})" for s, g in sorted(groups.items())) + "."
        lines += _wrap(text)
    agree = sum(1 for r in fc.rows if r.real_stops == r.best.stops)
    lines += _wrap(f"{agree} of {len(fc.rows)} drivers really made the number of stops the "
                   "model's best makes.")
    outside = sum(1 for r in fc.rows if r.real.problems)
    if outside:
        lines += _wrap(f"{outside} real strategies are outside the search limits (used tyres, "
                       "a stint past the cap or under the minimum, an unfitted compound or too "
                       "many stops); their gap is still shown when they can be simulated.")
    if fc.skipped:
        lines.append("Skipped:")
        lines += [f"  {who}: {_ascii(reason)}" for who, reason in fc.skipped]
    lines.append(f"{len(fc.rows)} drivers in {fc.seconds:.1f} s.")
    return "\n".join(line.rstrip() for line in lines)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def _whole(low: int, high: int | None = None):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
        if value < low or (high is not None and value > high):
            span = f"{low} to {high}" if high is not None else f"{low} or more"
            raise argparse.ArgumentTypeError(f"must be {span}, got {value}")
        return value
    return parse


def _seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0 <= value <= 60:
        raise argparse.ArgumentTypeError(f"must be 0 to 60 seconds, got {text}")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m f1sim.optimize",
        description="Search every sensible tyre strategy for a driver and explain the best; "
                    "with no driver, check the model's best against every driver's real one.",
        epilog="Example: python -m f1sim.optimize 2024 Monza LEC")
    parser.add_argument("year", type=int)
    parser.add_argument("place", help="race location, country or circuit (quote if spaces)")
    parser.add_argument("driver", nargs="?", help="name acronym (LEC) or car number (16); "
                        "leave out for the field check")
    parser.add_argument("--max-stops", type=_whole(1, MAX_STOPS), default=3,
                        help="most pit stops to try, 1 to 3 (default 3)")
    parser.add_argument("--min-stint", type=_whole(1), default=5,
                        help="shortest stint in laps (default 5)")
    parser.add_argument("--stretch", type=_whole(0), default=0,
                        help="laps allowed past each compound's cap (default 0)")
    parser.add_argument("--top", type=_whole(1), default=10,
                        help="how many strategies to list (default 10)")
    parser.add_argument("--all", action="store_true",
                        help="list every strategy, not the best of each compound order")
    parser.add_argument("--window", type=_seconds, default=1.0,
                        help="seconds for the pit-lap ranges (default 1)")
    add_temperature_args(parser)
    try:
        args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit as stop:
        return int(stop.code or 0)
    limits = Limits(max_stops=args.max_stops, min_stint=args.min_stint, stretch=args.stretch)
    try:
        race = load_race(args.year, args.place)
        model, weather_notes = apply_temperature_args(race, fit_tyre_model(race), args)
        for line in weather_notes:
            print(_ascii(line) + "\n")
        sim = Simulator(race, model)
        if args.driver is None:
            print(format_field_check(field_check(race, model, limits, sim), sim))
        else:
            rep = build_driver_report(race, model, args.driver, limits, args.top, args.all,
                                      args.window, sim)
            print(format_driver_report(rep, args.top, args.all))
            if rep.result.best is None:
                return 1
    except (LookupError, OpenF1Error, ValueError) as error:
        print(_ascii(str(error)))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
