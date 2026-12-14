"""Safety-car risk: run one driver's race many times with random safety cars
and VSCs, and compare strategies by their odds instead of by one result.

This is one car against the clock. A safety car here does three things:

    laps under it are slow     lap time = factor x the driver's reference lap
                               (pace on a new reference tyre, minus race
                               progress), whatever tyre is fitted: the lap is
                               set by the safety car or the VSC delta;
    the lap after a safety car (the restart lap) is a little slow
                               lap time = restart factor x the clean lap;
    a stop is cheaper          a stop whose IN-lap falls in the period costs
                               a fraction of the race's green-flag stop.

Everything goes through ``Simulator.simulate`` and its hooks (``lap_factor``
0 plus ``lap_extra`` replaces a lap's time; ``pit_loss_override`` sets a
stop's cost), so a run is the same simulator the other commands use.

What is measured and what is assumed. How often safety cars and VSCs come,
how many per race, how long they last and where in the race they start are
measured from race control in every race of 2023-2026 (``f1sim.history``,
which stores the counts; ``--odds track`` uses one circuit's chances,
blended with all races, instead).
``measure_neutral`` measures, from one race with a safety car or VSC: the
lap-time factors, the restart lap and the cost of a stop made under the
period (its in-lap plus out-lap, against cars that stayed out on those same
laps); ``SOURCES`` says which races and how many laps or stops. The rest is
an assumption, labelled "assumed" in every run: the first and last laps a
period may cover, and the reaction rule.

Reaction rule (``apply_reaction``): when a safety car or VSC starts on lap s,
a driver whose next planned stop is due on laps s+1 to s+window pits on lap s
instead, if the current tyres have done at least ``react_min_stint`` laps, no
stint grows past its compound's cap, and the moved plan is faster in that run
by the model. Later stops stay where they were planned. A planned stop that
already falls inside the period gets the cheap stop with or without the rule.

Usage:
    from f1sim.risk import RiskConfig, run_risk, measure_neutral

    sim = Simulator(race, model)
    result = run_risk(sim, 16, [real_strategy(race, 16), Strategy(["MEDIUM", "HARD"], [21])])
    result.win_shares()               # fraction of runs each strategy is fastest
    result.head_to_head(1, 0)         # (faster share, tie share, mean gap)
    measure_neutral(race, model, sim) # what a safety car / VSC cost at that race

Command line:
    python -m f1sim.risk 2024 Monza LEC                 # 1,000 runs, default candidates
    python -m f1sim.risk 2024 Monza LEC "M 20 H" --runs 2000 --seed 7 --no-react
    python -m f1sim.risk 2024 Jeddah PER --odds track   # chances from Jeddah's races only
    python -m f1sim.risk 2024 Jeddah --measure          # SC / VSC numbers from a race
    python -m f1sim.risk 2024 Jeddah --check            # replay with the real safety car
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from f1sim import history
from f1sim.compare import _wrap, parse_strategy
from f1sim.data import OpenF1Error, Race, load_race
from f1sim.optimize import (MAX_STOPS, Limits, StintCap, _cap_laps, _whole, optimize,
                            stint_caps)
from f1sim.sim import (RaceStart, Simulator, Strategy, _ascii, _not_classified, _replay_extra,
                       _who, completed_laps, find_driver, race_start, real_strategy, replay)
from f1sim.tyres import (MIN_DRIVER_LAPS, TyreModel, _median, _neutral_periods, _parse_time,
                         fit_tyre_model)
from f1sim.weather import add_temperature_args, apply_temperature_args

DEFAULT_RUNS = 1000
DEFAULT_SEED = 1
TIE = 1e-6          # seconds; totals closer than this count as a tie

# --------------------------------------------------------------------------
# Defaults measured with ``measure_neutral`` (python -m f1sim.risk <race> --measure)
# on the three races with a safety car or VSC on disk. ``SOURCES`` says what
# each rests on.
# --------------------------------------------------------------------------

MEASURED_SC_FACTOR = 1.52         # Jeddah 2024 1.60 (4 cars), Singapore 2023 1.45 (3 cars)
MEASURED_RESTART_FACTOR = 1.03    # Jeddah 2024 1.028 (18 cars), Singapore 2023 1.027 (18 cars)
MEASURED_VSC_FACTOR = 1.29        # Spielberg 2024 1.26 (18 cars), Singapore 2023 1.32 (11 cars)
MEASURED_SC_STOP_FRACTION = 0.59  # Jeddah 2024 0.60 (14 stops), Singapore 2023 0.58 (15 stops)
MEASURED_VSC_STOP_FRACTION = 1.0  # Singapore 2023 1.04 (6 stops); no cheaper than green

SOURCES = {
    "sc_factor": "measured: mean of Jeddah 2024 (laps 7-9, x1.60, 4 cars that stayed out) and "
                 "Singapore 2023 (laps 20-22, x1.45, 3 cars); it depends on the track",
    "restart_factor": "measured: Jeddah 2024 x1.028 (18 cars), Singapore 2023 x1.027 (18 cars)",
    "vsc_factor": "measured: mean of Spielberg 2024 (one 46 s VSC on lap 66, x1.26, 18 cars) and "
                  "Singapore 2023 (203 s on laps 44-45, x1.32, 11 cars)",
    "sc_stop_fraction": "measured: Jeddah 2024 0.60 (14 stops) and Singapore 2023 0.58 (15 "
                        "stops), against cars that stayed out; the green stops they are divided "
                        "by rest on only 5 and 4 stops",
    "vsc_stop_fraction": "measured: Singapore 2023, 6 stops, median 1.04 of its green stop, "
                         "taken as 1.0 (no cheaper); the only VSC stops in the data",
}

# Safety car and VSC odds: measured from race control in every race of
# 2023-2026 by ``python -m f1sim.history`` (see ``history.MEASURED``, and its
# docstring for how to regenerate). Labelled "measured (93 races, 2023-2026)".
HISTORY_FIELDS = ("sc_chance", "vsc_chance", "sc_counts", "vsc_counts", "sc_lengths",
                  "vsc_lengths", "sc_starts", "vsc_starts")


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class RiskConfig:
    """Every input of the scenario model. ``HISTORY_FIELDS`` and ``SOURCES``
    name the measured ones; the rest are assumptions, printed as "assumed" in
    every run.

    ``sc_chance``, ``vsc_chance``  chance of at least one safety car / VSC in a
                                   race (independent; a race can have both).
                                   Measured: share of 2023-2026 races.
    ``sc_counts``, ``vsc_counts``  how many periods a race with any has: weights
                                   for 1, 2, 3 ... Measured (races with 1, 2, 3).
    ``sc_lengths``, ``vsc_lengths`` (laps, weight) pairs the length is drawn
                                   from, counted like race control: from the
                                   deploy lap to the "in this lap" / "ending"
                                   lap. Measured (periods of each length).
    ``sc_laps``, ``vsc_laps``      (shortest, longest): if given, replaces the
                                   lengths with a uniform draw over that range.
    ``sc_starts``, ``vsc_starts``  where a period starts: weights for lap 1,
                                   then for each tenth of the race after lap 1.
                                   A lap 1 start is run from ``first_lap``.
                                   Measured; None = uniform over the laps.
    ``track``                      the circuit whose own chances ``sc_chance``
                                   and ``vsc_chance`` are (``with_track``), or
                                   None for all races.
    ``first_lap``                  earliest lap a period can start (ASSUMED 2:
                                   the simulator cannot neutralise lap 1, the
                                   standing start). In a race simulated from a
                                   restart on lap R (lap 1 neutralised), never
                                   before R + 1, for the same reason.
    ``green_finish``               the last laps that are always green (ASSUMED
                                   2), so a stop under a period has an out-lap
                                   before the flag.
    ``sc_factor``, ``vsc_factor``  lap time under the period, as a multiple of
                                   the driver's reference lap, per lap of the
                                   period. Measured.
    ``restart_factor``             lap after a safety car, as a multiple of the
                                   clean lap. Measured.
    ``sc_stop_fraction``           a stop whose in-lap is under a safety car
                                   costs this fraction of the race's green-flag
                                   stop. Measured.
    ``vsc_stop_fraction``          the same under a VSC. Measured, but on six
                                   stops in one race (see ``SOURCES``).
    ``react``                      apply the reaction rule (``apply_reaction``).
    ``react_window``               a stop due within this many laps after the
                                   period starts is brought forward (ASSUMED 10).
    ``react_min_stint``            ... only if the current tyres have done at
                                   least this many laps (ASSUMED 5, the
                                   optimizer's shortest stint).
    """

    sc_chance: float = history.measured_chance("SC")
    vsc_chance: float = history.measured_chance("VSC")
    sc_counts: tuple[float, ...] = history.measured_counts("SC")
    vsc_counts: tuple[float, ...] = history.measured_counts("VSC")
    sc_lengths: tuple[tuple[int, float], ...] = history.measured_lengths("SC")
    vsc_lengths: tuple[tuple[int, float], ...] = history.measured_lengths("VSC")
    sc_laps: tuple[int, int] | None = None
    vsc_laps: tuple[int, int] | None = None
    sc_starts: tuple[float, ...] | None = history.measured_starts("SC")
    vsc_starts: tuple[float, ...] | None = history.measured_starts("VSC")
    track: str | None = None
    first_lap: int = 2
    green_finish: int = 2
    sc_factor: float = MEASURED_SC_FACTOR
    vsc_factor: float = MEASURED_VSC_FACTOR
    restart_factor: float = MEASURED_RESTART_FACTOR
    sc_stop_fraction: float = MEASURED_SC_STOP_FRACTION
    vsc_stop_fraction: float = MEASURED_VSC_STOP_FRACTION
    react: bool = True
    react_window: int = 10
    react_min_stint: int = 5

    def __post_init__(self) -> None:
        for name in ("sc_chance", "vsc_chance"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be 0 to 1, got {value!r}")
        for name in ("sc_laps", "vsc_laps"):
            if getattr(self, name) is None:
                continue
            value = tuple(getattr(self, name))
            if len(value) != 2 or any(isinstance(v, bool) or not isinstance(v, int)
                                      for v in value) or not 1 <= value[0] <= value[1]:
                raise ValueError(f"{name} must be two whole numbers 1 <= shortest <= longest, "
                                 f"got {value!r}")
            object.__setattr__(self, name, value)
            object.__setattr__(self, name.replace("laps", "lengths"),
                               tuple((n, 1.0) for n in range(value[0], value[1] + 1)))
        for name in ("sc_lengths", "vsc_lengths"):
            pairs = tuple(tuple(p) for p in getattr(self, name))
            if not pairs or any(len(p) != 2 or isinstance(p[0], bool) or not isinstance(p[0], int)
                                or p[0] < 1 or not p[1] >= 0 for p in pairs) \
                    or not sum(p[1] for p in pairs) > 0:
                raise ValueError(f"{name} must be (laps >= 1, weight >= 0) pairs with some "
                                 f"weight, got {pairs!r}")
            object.__setattr__(self, name, pairs)
        for name in ("sc_counts", "vsc_counts", "sc_starts", "vsc_starts"):
            value = getattr(self, name)
            if value is None and name.endswith("starts"):
                continue
            value = tuple(value) if value is not None else ()
            size_ok = len(value) == 1 + history.START_BINS if name.endswith("starts") else value
            if not size_ok or any(not w >= 0 for w in value) or not sum(value) > 0:
                raise ValueError(f"{name} must be weights >= 0 with some weight"
                                 + (f", {1 + history.START_BINS} of them (lap 1, then each "
                                    "tenth)" if name.endswith("starts") else "")
                                 + f"; got {value!r}")
            object.__setattr__(self, name, value)
        if self.track is not None and self.track not in history.MEASURED["tracks"]:
            raise ValueError(f"no stored odds for circuit {self.track!r}")
        for name, low in (("first_lap", 2), ("green_finish", 1), ("react_window", 0),
                          ("react_min_stint", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ValueError(f"{name} must be a whole number >= {low}, got {value!r}")
        for name in ("sc_factor", "vsc_factor", "restart_factor"):
            value = getattr(self, name)
            if not 0.5 <= value <= 5.0:
                raise ValueError(f"{name} must be 0.5 to 5 (a multiple of a lap), got {value!r}")
        for name in ("sc_stop_fraction", "vsc_stop_fraction"):
            value = getattr(self, name)
            if not 0.0 <= value <= 2.0:
                raise ValueError(f"{name} must be 0 to 2 (a fraction of a green stop), "
                                 f"got {value!r}")

    def source(self, name: str) -> str:
        """'measured (93 races, 2023-2026)', 'measured, blended with all races'
        (a circuit's chance), 'measured: ...' (``SOURCES``), 'assumed' or 'set
        by you' for one field."""
        if name in ("sc_chance", "vsc_chance") and self.track is not None:
            kind = name.split("_")[0].upper()
            if getattr(self, name) == history.measured_chance(kind, self.track):
                return "measured, blended with all races"
            return "set by you"
        default = getattr(RiskConfig(), name)
        if getattr(self, name) != default:
            return "set by you"
        if name in HISTORY_FIELDS:
            return f"measured ({history.measured_label()})"
        return SOURCES.get(name, "assumed")

    def with_track(self, circuit: str) -> "RiskConfig":
        """This config with one circuit's chances of a safety car and a VSC:
        its own count blended with all races (``history.measured_chance``;
        chances set by you stay). Lengths, counts and starts stay
        those of all races: one circuit has too few periods for them. Raises
        ValueError if the circuit has fewer than ``history.MIN_TRACK_RACES``
        races in the stored measurement."""
        name = history.find_track(circuit)
        if name is None:
            raise ValueError(
                f"{circuit} has fewer than {history.MIN_TRACK_RACES} races in the stored "
                f"measurement ({history.measured_label()}), too few for odds of its own. Leave "
                "out --odds track to use all races.")
        changes: dict = {"track": name}
        for kind, field_name in (("SC", "sc_chance"), ("VSC", "vsc_chance")):
            if self.source(field_name) != "set by you":
                changes[field_name] = history.measured_chance(kind, name)
        return dataclasses.replace(self, **changes)


# --------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Period:
    """One safety car ("SC") or VSC, from ``start`` to ``end`` lap inclusive."""

    kind: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if self.kind not in ("SC", "VSC"):
            raise ValueError(f"period kind must be SC or VSC, got {self.kind!r}")
        if not 1 <= self.start <= self.end:
            raise ValueError(f"period laps must be 1 <= start <= end, got {self.start}-{self.end}")

    @property
    def laps(self) -> range:
        return range(self.start, self.end + 1)


@dataclass(frozen=True)
class Scenario:
    """The neutral periods of one run, in lap order (none = a green race)."""

    periods: tuple[Period, ...] = ()

    @property
    def has_sc(self) -> bool:
        return any(p.kind == "SC" for p in self.periods)

    @property
    def has_vsc(self) -> bool:
        return any(p.kind == "VSC" for p in self.periods)

    @property
    def kind(self) -> str:
        """'none', 'vsc' (VSC only) or 'sc' (a safety car, with or without a VSC)."""
        return "sc" if self.has_sc else ("vsc" if self.has_vsc else "none")


def _window(config: RiskConfig, laps: int, start_lap: int = 1) -> tuple[int, int]:
    """(first, last) lap a period may cover. ``start_lap``: the lap the race
    is simulated from (``Simulator.start_lap``). Its start or restart loss
    already covers that lap, so a period starts on lap ``start_lap + 1`` at
    the earliest, as ``first_lap`` (2) keeps it off lap 1."""
    return max(config.first_lap, start_lap + 1), laps - config.green_finish


def _pick(weights: Sequence[float], u: float) -> int:
    """Index drawn with chance proportional to its weight; ``u`` in [0, 1).
    Equal weights give ``int(u * len(weights))``."""
    x = u * sum(weights)
    acc = 0.0
    for i, w in enumerate(weights):
        acc += w
        if x < acc:
            return i
    return max(i for i, w in enumerate(weights) if w > 0)


def _fits(kind: str, start: int, end: int, placed: Sequence[Period]) -> bool:
    """True if a period on laps ``start``-``end`` leaves at least one green lap
    between it and every placed period, and never falls on a safety car's
    restart lap."""
    for q in placed:
        before = end <= q.start - 2 - (1 if kind == "SC" else 0)
        after = start >= q.end + 2 + (1 if q.kind == "SC" else 0)
        if not (before or after):
            return False
    return True


def start_weights(starts: Sequence[float] | None, laps: int, first: int,
                  candidates: Sequence[int]) -> list[float]:
    """Weight of each candidate start lap. ``starts`` = (lap 1, then each
    tenth of the race after lap 1), as in ``RiskConfig.sc_starts``: a tenth's
    weight is shared equally by its laps, and the lap 1 weight goes to lap
    ``first`` (the simulator cannot neutralise the standing start). None, or
    no weight on any candidate: all equal."""
    if starts is None:
        return [1.0] * len(candidates)
    size: dict[int, int] = {}
    for n in range(2, laps + 1):
        b = history.start_bin(n, laps)
        size[b] = size.get(b, 0) + 1
    out = []
    for n in candidates:
        b = history.start_bin(n, laps)
        w = starts[1 + b] / size[b] if b is not None and size.get(b) else 0.0
        if n == first:
            w += starts[0]
        out.append(w)
    return out if sum(out) > 0 else [1.0] * len(candidates)


def draw_scenarios(config: RiskConfig, laps: int, runs: int,
                   seed: int | None = DEFAULT_SEED, start_lap: int = 1) -> list[Scenario]:
    """``runs`` random scenarios for a race of ``laps`` laps.

    Per run: safety cars with chance ``sc_chance``, then VSCs with chance
    ``vsc_chance``. If there are any, their number is drawn from
    ``sc_counts`` (``vsc_counts``); each one's length from ``sc_lengths``
    (``vsc_lengths``) and its start from ``sc_starts`` (``vsc_starts``; see
    ``start_weights``) over the laps that keep it inside ``first_lap`` ..
    ``laps - green_finish`` (``_window``: after ``start_lap``, the restart lap
    of a race whose lap 1 was neutralised; such a race uses no lap 1 weight)
    and clear of the periods already placed (one green
    lap between, never on a safety car's restart lap; ``_fits``). A period
    with no start left is dropped. The same ``seed`` gives the same scenarios.
    Raises ValueError if the race is too short for the longest period.
    """
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise ValueError(f"runs must be a whole number >= 1, got {runs!r}")
    first, last = _window(config, laps, start_lap)
    longest = max(n for lengths in (config.sc_lengths, config.vsc_lengths)
                  for n, w in lengths if w > 0)
    if last - first + 1 < longest:
        raise ValueError(f"a {laps}-lap race leaves laps {first} to {last} for a safety car or "
                         f"VSC, too few for one of {longest} laps")
    kinds = (("SC", config.sc_chance, config.sc_counts, config.sc_lengths, config.sc_starts),
             ("VSC", config.vsc_chance, config.vsc_counts, config.vsc_lengths,
              config.vsc_starts))
    if start_lap > 1:
        # Lap 1 neutralised: the start, and the lap 1 periods it causes, are
        # behind the simulated race, so the lap 1 weight is not moved to the
        # first lap after the restart. Of the 16 races in the history cache
        # with lap 1 neutralised, one had a new period on the next lap (Las
        # Vegas 2023, joined to the opening period by ``race_start``); the
        # next earliest began 3 laps after the restart (Melbourne 2023).
        kinds = tuple((kind, chance, counts, lengths,
                       None if starts is None else (0.0,) + tuple(starts[1:]))
                      for kind, chance, counts, lengths, starts in kinds)
    rng = random.Random(seed)
    out: list[Scenario] = []
    for _ in range(runs):
        periods: list[Period] = []
        for kind, chance, counts, lengths, starts in kinds:
            # Draw every number every run, used or not, so changing one input
            # does not shift the random stream of the other draws.
            on, how_many = rng.random(), rng.random()
            draws = [(rng.random(), rng.random()) for _ in counts]
            if on >= chance:
                continue
            for len_u, start_u in draws[:1 + _pick(counts, how_many)]:
                length = lengths[_pick([w for _, w in lengths], len_u)][0]
                candidates = [s for s in range(first, last - length + 2)
                              if _fits(kind, s, s + length - 1, periods)]
                if not candidates:
                    continue
                weights = start_weights(starts, laps, first, candidates)
                s = candidates[_pick(weights, start_u)]
                periods.append(Period(kind, s, s + length - 1))
        out.append(Scenario(tuple(sorted(periods, key=lambda p: p.start))))
    return out


# --------------------------------------------------------------------------
# What a scenario does to a lap and a stop
# --------------------------------------------------------------------------

def ref_lap(model: TyreModel, driver_number: int, lap: int) -> float:
    """The driver's reference lap: pace on a new reference-compound tyre,
    minus race progress. Neutral laps are a multiple of this."""
    return model.driver_pace[driver_number] - model.fuel_per_lap * lap


def scenario_hooks(sim: Simulator, driver_number: int, scenario: Scenario, config: RiskConfig,
                   laps: int) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    """(lap_factor, lap_extra, pit_loss_override) for ``Simulator.simulate``.

    The same for every strategy of one driver: period laps get factor 0 and
    extra = period factor x ``ref_lap`` (the tyre does not matter); the lap
    after a safety car gets ``restart_factor``; an in-lap inside a period gets
    the cheap stop. Laps past ``laps`` are left out.
    """
    lap_factor: dict[int, float] = {}
    lap_extra: dict[int, float] = {}
    override: dict[int, float] = {}
    green = sim.pit_loss.total
    for p in scenario.periods:
        factor = config.sc_factor if p.kind == "SC" else config.vsc_factor
        share = config.sc_stop_fraction if p.kind == "SC" else config.vsc_stop_fraction
        for n in p.laps:
            if n > laps:
                break
            lap_factor[n] = 0.0
            lap_extra[n] = factor * ref_lap(sim.model, driver_number, n)
            override[n] = share * green
        restart = p.end + 1
        if p.kind == "SC" and restart <= laps and restart not in lap_factor:
            lap_factor[restart] = config.restart_factor
    return lap_factor, lap_extra, override


Hooks = tuple[dict[int, float], dict[int, float], dict[int, float]]


def _run_total(sim: Simulator, driver_number: int, plan: Strategy, laps: int,
               hooks: Hooks) -> float:
    factor, extra, override = hooks
    return sim.simulate(driver_number, plan, laps=laps, lap_extra=extra, lap_factor=factor,
                        pit_loss_override=override, keep_laps=False).total_time


def _overruns(before: Strategy, after: Strategy, laps: int, cap: Mapping[str, int],
              first_lap: int = 1) -> bool:
    """True if ``after`` has a stint longer than its compound's cap that is
    also longer than the same stint in ``before`` (a stint that was already
    at or past the cap may stay, but must not grow). Stints run from
    ``first_lap``, the lap the race is simulated from."""
    old = [last - first + 1 for _, first, last, _ in before.stints(laps, first_lap)]
    for (c, first, last, _), was in zip(after.stints(laps, first_lap), old):
        length = last - first + 1
        if c in cap and length > cap[c] and length > was:
            return True
    return False


def _react(sim: Simulator, driver_number: int, strategy: Strategy, scenario: Scenario,
           config: RiskConfig, laps: int, cap: Mapping[str, int],
           hooks: Hooks) -> tuple[Strategy, float]:
    """(plan run, its total) for ``apply_reaction`` and ``run_risk``."""
    current, total = strategy, None
    begin = sim.start_lap
    if config.react and strategy.pit_laps:
        for p in scenario.periods:
            s = p.start
            # A stop cannot move before the restart (a lap 1 neutralised race).
            if s >= laps or s < begin:
                continue
            pits = list(current.pit_laps)
            k = next((i for i, lap in enumerate(pits) if lap >= s), None)
            if k is None or pits[k] <= p.end:
                continue
            previous = pits[k - 1] if k else begin - 1
            if pits[k] > s + config.react_window or s - previous < config.react_min_stint:
                continue
            pits[k] = s
            moved = Strategy(current.compounds, pits, current.start_ages)
            if _overruns(current, moved, laps, cap, begin):
                continue
            if total is None:
                total = _run_total(sim, driver_number, current, laps, hooks)
            t = _run_total(sim, driver_number, moved, laps, hooks)
            if t < total - TIE:
                current, total = moved, t
    if total is None:
        total = _run_total(sim, driver_number, current, laps, hooks)
    return current, total


def apply_reaction(sim: Simulator, driver_number: int, strategy: Strategy, scenario: Scenario,
                   config: RiskConfig, laps: int,
                   caps: Mapping[str, StintCap | int] | None = None,
                   hooks: Hooks | None = None) -> Strategy:
    """The plan the driver runs in this scenario (``strategy`` if nothing moves).

    For each period in lap order, starting on lap s: take the first planned
    stop on lap s or later. A period that starts before ``sim.start_lap`` (the
    restart, when lap 1 was neutralised) moves nothing. If it is already inside the period, nothing moves
    (it gets the cheap stop anyway). It moves to lap s only if all four hold:

    1. it is due on laps s+1 to s + ``react_window``;
    2. the current tyres have done at least ``react_min_stint`` laps by lap s
       (the first stint counted from ``sim.start_lap``);
    3. no stint grows past its compound's cap (``caps``, as from
       ``optimize.stint_caps``; default ``stint_caps(sim.race, sim.model)``);
       a stint already at or past its cap may not grow at all;
    4. the moved plan is faster than the unmoved one in this scenario by the
       model (``hooks`` from ``scenario_hooks``, built if not given); on a tie
       the plan stays. So a reaction never makes a run slower. The comparison
       sees the whole run: with both a safety car and a VSC it also sees the
       later one.

    Later stops stay where they were planned. With ``config.react`` False
    nothing moves.
    """
    cap = _cap_laps(caps if caps is not None else stint_caps(sim.race, sim.model))
    if hooks is None:
        hooks = scenario_hooks(sim, driver_number, scenario, config, laps)
    return _react(sim, driver_number, strategy, scenario, config, laps, cap, hooks)[0]


# --------------------------------------------------------------------------
# Monte Carlo
# --------------------------------------------------------------------------

def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile, ``q`` from 0 to 100."""
    s = sorted(values)
    if not s:
        raise ValueError("percentile of nothing")
    pos = (len(s) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def share_stderr(share: float, n: int) -> float:
    """Monte Carlo standard error of a share measured over ``n`` runs."""
    return math.sqrt(max(share * (1.0 - share), 0.0) / n) if n else 0.0


@dataclass
class RiskResult:
    """Totals of every strategy in every run, and the summaries of them.

    ``totals[i][r]`` is strategy i's race time in run r; ``clean[i]`` its time
    with no safety car or VSC. ``baseline`` is the index of the strategy with
    the lowest clean total (the clean-air best): gaps are measured to it.
    """

    driver_number: int
    laps: int
    config: RiskConfig
    runs: int
    seed: int | None
    names: list[str]
    strategies: list[Strategy]
    clean: list[float]
    totals: list[list[float]]
    scenarios: list[Scenario]
    reacted: list[int]          # runs in which the reaction rule moved a stop, per strategy
    baseline: int
    seconds: float
    green_stop: float           # the race's green-flag stop, seconds
    green_stops: int            # green-flag stops it is the median of
    caps: dict[str, int] = field(default_factory=dict)   # stint caps the reaction rule kept to
    start_lap: int = 1          # the lap the race is simulated from (a restart if > 1)

    def runs_of(self, kind: str | None) -> list[int]:
        """Run indexes of one kind ('none', 'vsc', 'sc'), or all for None."""
        return [r for r, sc in enumerate(self.scenarios) if kind is None or sc.kind == kind]

    def counts(self) -> dict[str, int]:
        """Runs with a safety car only, a VSC only, both, and neither."""
        out = {"sc_only": 0, "vsc_only": 0, "both": 0, "neither": 0}
        for sc in self.scenarios:
            key = ("both" if sc.has_sc and sc.has_vsc else "sc_only" if sc.has_sc
                   else "vsc_only" if sc.has_vsc else "neither")
            out[key] += 1
        return out

    def win_shares(self, kind: str | None = None) -> list[float]:
        """Share of runs in which each strategy is the fastest; a tie of k
        strategies gives each 1/k, so the shares add up to 1. ``kind``: only
        runs of that kind ('none', 'vsc', 'sc'). No such runs: all zeros."""
        runs = self.runs_of(kind)
        wins = [0.0] * len(self.strategies)
        for r in runs:
            best = min(t[r] for t in self.totals)
            tied = [i for i, t in enumerate(self.totals) if t[r] <= best + TIE]
            for i in tied:
                wins[i] += 1.0 / len(tied)
        return [w / len(runs) if runs else 0.0 for w in wins]

    def wins(self, i: int, outright: bool = False) -> list[int]:
        """Runs in which strategy i is the fastest, ties included; with
        ``outright`` only runs where every other strategy is slower."""
        out = []
        for r in range(self.runs):
            others = [t[r] for k, t in enumerate(self.totals) if k != i]
            mine = self.totals[i][r]
            if not others or (mine < min(others) - TIE if outright
                              else mine <= min(others) + TIE):
                out.append(r)
        return out

    def gaps(self, i: int, kind: str | None = None) -> list[float]:
        """Strategy i minus the baseline, run by run (seconds; + = slower)."""
        b = self.totals[self.baseline]
        return [self.totals[i][r] - b[r] for r in self.runs_of(kind)]

    def mean(self, i: int) -> float:
        return sum(self.totals[i]) / self.runs

    def head_to_head(self, i: int, j: int) -> tuple[float, float, float]:
        """(share of runs i is faster than j, share tied, mean of i minus j)."""
        faster = tied = 0
        total = 0.0
        for a, b in zip(self.totals[i], self.totals[j]):
            d = a - b
            total += d
            if abs(d) <= TIE:
                tied += 1
            elif d < 0:
                faster += 1
        return faster / self.runs, tied / self.runs, total / self.runs


def run_risk(sim: Simulator, driver_number: int, strategies: Sequence[Strategy],
             config: RiskConfig = RiskConfig(), runs: int = DEFAULT_RUNS,
             seed: int | None = DEFAULT_SEED, laps: int | None = None,
             names: Sequence[str] | None = None,
             scenarios: Sequence[Scenario] | None = None,
             caps: Mapping[str, StintCap | int] | None = None) -> RiskResult:
    """Run every strategy through the same random scenarios (common random
    numbers), so differences between strategies are not sampling noise.

    ``laps`` defaults to the laps the driver completed. ``scenarios`` replaces
    the random draw (``runs`` and ``seed`` are then ignored). ``caps``: the
    stint caps the reaction rule keeps to (default
    ``stint_caps(sim.race, sim.model)``). Raises ValueError like
    ``Simulator.simulate``.
    """
    began = time.perf_counter()
    if not strategies:
        raise ValueError("give at least one strategy")
    n = completed_laps(sim.race, driver_number) if laps is None else laps
    if scenarios is None:
        scenarios = draw_scenarios(config, n, runs, seed, sim.start_lap)
    else:
        scenarios = list(scenarios)
        seed = None
        if not scenarios:
            raise ValueError("give at least one scenario")
    strategies = list(strategies)
    names = list(names) if names is not None else [s.label() for s in strategies]
    if len(names) != len(strategies):
        raise ValueError("names and strategies differ in length")

    clean = [sim.simulate(driver_number, s, laps=n, keep_laps=False).total_time
             for s in strategies]
    cap: dict[str, int] = {}
    if config.react:
        cap = _cap_laps(caps if caps is not None else stint_caps(sim.race, sim.model))
    totals = [[0.0] * len(scenarios) for _ in strategies]
    reacted = [0] * len(strategies)
    for r, scenario in enumerate(scenarios):
        if not scenario.periods:
            for i in range(len(strategies)):
                totals[i][r] = clean[i]
            continue
        hooks = scenario_hooks(sim, driver_number, scenario, config, n)
        for i, s in enumerate(strategies):
            plan, totals[i][r] = _react(sim, driver_number, s, scenario, config, n, cap, hooks)
            if plan is not s:
                reacted[i] += 1
    baseline = min(range(len(strategies)), key=lambda i: (clean[i], i))
    return RiskResult(driver_number, n, config, len(scenarios), seed, names, strategies, clean,
                      totals, list(scenarios), reacted, baseline, time.perf_counter() - began,
                      sim.pit_loss.total, sim.pit_loss.stops_used, cap, sim.start_lap)


# --------------------------------------------------------------------------
# Measuring safety cars and VSCs in a real race
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Figure:
    """One measured number: the median of ``n`` samples (cars or stops)."""

    value: float
    n: int
    spread: float          # 1.4826 x median absolute deviation of the samples
    low: float
    high: float
    periods: int           # neutral periods the samples come from


def _figure(samples: list[float], periods: int) -> Figure | None:
    if not samples:
        return None
    mid = _median(samples)
    spread = 1.4826 * _median([abs(v - mid) for v in samples])
    return Figure(mid, len(samples), spread, min(samples), max(samples), periods)


@dataclass
class NeutralMeasure:
    """What the safety cars and VSCs of one race cost, against the tyre model.

    ``sc_factor`` / ``vsc_factor``: lap time under the period per lap of the
    period (as race control counts it), as a multiple of ``ref_lap``; one
    sample per car that made no stop on those laps. ``restart_factor``: the
    lap after a safety car over the clean model lap. ``sc_stop`` /
    ``vsc_stop``: seconds a stop with its in-lap in the period added over its
    in-lap and out-lap, against cars that were not stopping on those laps at
    the same time; ``green_stop`` is the race's green-flag stop.
    """

    race_name: str
    periods: list[tuple[str, int, int, float | None]]   # kind, start, end, seconds
    sc_factor: Figure | None
    vsc_factor: Figure | None
    restart_factor: Figure | None
    sc_stop: Figure | None
    vsc_stop: Figure | None
    green_stop: float
    green_stops_used: int
    stops: list[tuple[str, str, int, float]]   # kind, acronym, in-lap, extra seconds
    notes: list[str] = field(default_factory=list)

    def fraction(self, kind: str) -> float | None:
        """Stop under a period as a fraction of the green-flag stop."""
        stop = self.sc_stop if kind == "SC" else self.vsc_stop
        if stop is None or not self.green_stop:
            return None
        return stop.value / self.green_stop


@dataclass
class _Car:
    timed: dict[int, tuple[float, float]]    # lap -> (start time, duration)
    ins: set[int]
    outs: set[int]
    stints: list[tuple[str, int, int, int]]


def _cars(race: Race, model: TyreModel, start: RaceStart | None = None) -> dict[int, _Car]:
    start = race_start(race) if start is None else start
    cars: dict[int, _Car] = {}
    for d in sorted(model.driver_pace):
        timed = {}
        for lap in race.laps_for(d):
            n, dur = lap.get("lap_number"), lap.get("lap_duration")
            t0 = _parse_time(lap.get("date_start"))
            if n is not None and dur and t0 is not None and n not in timed:
                timed[n] = (t0, float(dur))
        ins = {p["lap_number"] for p in race.pits_for(d) if p.get("lap_number") is not None}
        outs = {lap["lap_number"] for lap in race.laps_for(d) if lap.get("is_pit_out_lap")}
        try:
            # From the restart lap when lap 1 was neutralised: the first stint's
            # age is its age on that lap, so it must not run from lap 1.
            strategy = real_strategy(race, d, start=start)
            stints = strategy.stints(completed_laps(race, d), start.lap)
            ins |= set(strategy.pit_laps)
        except ValueError:
            stints = []
        outs |= {n + 1 for n in ins}
        cars[d] = _Car(timed, ins, outs, stints)
    return cars


def _clean_lap(model: TyreModel, d: int, car: _Car, n: int) -> float | None:
    for c, first, last, age0 in car.stints:
        if first <= n <= last:
            if c not in model.compounds:
                return None
            return model.lap_time(d, c, age0 + n - first, n)
    return None


def _aligned_ratio(model: TyreModel, cars: dict[int, _Car], d: int,
                   t0: float) -> tuple[float, int] | None:
    """Median of real / ``ref_lap`` over the other cars' laps that started
    closest in time to ``t0`` (one lap per car), leaving out laps 1, in-laps
    and out-laps. None if no car qualifies."""
    ratios = []
    for e, car in cars.items():
        if e == d or not car.timed:
            continue
        n, (t, dur) = min(car.timed.items(), key=lambda kv: abs(kv[1][0] - t0))
        if abs(t - t0) > dur / 2 or n == 1 or n in car.ins or n in car.outs:
            continue
        ratios.append(dur / ref_lap(model, e, n))
    return (_median(ratios), len(ratios)) if ratios else None


def measure_neutral(race: Race, model: TyreModel, sim: Simulator | None = None) -> NeutralMeasure:
    """Measure the safety cars and VSCs of one race (see ``NeutralMeasure``).

    For each period with a start and end time (red flags are left out):

    * the laps of each car that overlap the period in time, plus for a VSC
      the next lap (slow running can go on just past the end message);
    * a car with no in- or out-lap among them gives a lap-time sample: its
      real time over those laps / (period length in laps x mean ``ref_lap``),
      the same quantity the simulation uses. When the car has more of those
      laps than the period has (a VSC across a lap boundary, the spill lap),
      one clean model lap per extra lap is taken off first, so a VSC that
      falls across two of a car's laps counts the same as one inside a lap;
    * after a safety car, each car's next lap gives a restart sample (real /
      clean model lap) unless it is an in- or out-lap;
    * a car whose in-lap overlaps the period gives a stop sample: real in-lap
      plus out-lap, minus what the cars not stopping did on the laps that
      started closest in time (their median real / ``ref_lap``, times this
      car's ``ref_lap``).
    """
    sim = sim or Simulator(race, model)
    periods, warnings = _neutral_periods(race)
    notes = list(warnings)
    cars = _cars(race, model, sim.start)
    samples: dict[str, list[float]] = {"SC": [], "VSC": [], "restart": [], "SC stop": [],
                                       "VSC stop": []}
    used: dict[str, set[int]] = {k: set() for k in samples}
    stops: list[tuple[str, str, int, float]] = []
    listed = []
    for k, p in enumerate(periods):
        seconds = (p.end_time - p.start_time) if p.start_time and p.end_time else None
        listed.append((p.kind, p.start_lap, p.end_lap, seconds))
        if p.kind == "RED":
            notes.append(f"Red flag on laps {p.start_lap}-{p.end_lap} left out: not modelled.")
            continue
        if p.start_time is None or p.end_time is None:
            notes.append(f"{p.kind} on laps {p.start_lap}-{p.end_lap} has no start or end time; "
                         "left out.")
            continue
        length = p.end_lap - p.start_lap + 1
        for d, car in cars.items():
            over = sorted(n for n, (t0, dur) in car.timed.items()
                          if t0 <= p.end_time and t0 + dur >= p.start_time)
            if not over or over[-1] - over[0] + 1 != len(over):
                continue
            after = over[-1] + 1
            if p.kind == "SC" and after in car.timed and after not in car.ins \
                    and after not in car.outs:
                c = _clean_lap(model, d, car, after)
                if c is not None:
                    samples["restart"].append(car.timed[after][1] / c)
                    used["restart"].add(k)
            stopped = [n for n in over if n in car.ins]
            if stopped:
                n_in = stopped[0]
                if n_in + 1 not in car.timed:
                    continue
                extra = 0.0
                for n in (n_in, n_in + 1):
                    base = _aligned_ratio(model, cars, d, car.timed[n][0])
                    if base is None:
                        break
                    extra += car.timed[n][1] - base[0] * ref_lap(model, d, n)
                else:
                    samples[f"{p.kind} stop"].append(extra)
                    used[f"{p.kind} stop"].add(k)
                    stops.append((p.kind, _who(race, d), n_in, extra))
                continue
            laps = over + ([after] if p.kind == "VSC" and after in car.timed else [])
            if len(laps) < length or any(n == 1 or n in car.ins or n in car.outs for n in laps):
                continue
            green = 0.0
            if len(laps) > length:     # laps partly outside the period: take out green laps
                clean = [_clean_lap(model, d, car, n) for n in laps]
                if any(c is None for c in clean):
                    continue
                green = (len(laps) - length) * sum(clean) / len(clean)
            real = sum(car.timed[n][1] for n in laps)
            ref = sum(ref_lap(model, d, n) for n in laps) / len(laps)
            samples[p.kind].append((real - green) / (length * ref))
            used[p.kind].add(k)
    if not any(p.kind in ("SC", "VSC") for p in periods):
        notes.append("No safety car or VSC in this race: nothing to measure.")
    return NeutralMeasure(
        model.race_name, listed,
        _figure(samples["SC"], len(used["SC"])), _figure(samples["VSC"], len(used["VSC"])),
        _figure(samples["restart"], len(used["restart"])),
        _figure(samples["SC stop"], len(used["SC stop"])),
        _figure(samples["VSC stop"], len(used["VSC stop"])),
        sim.pit_loss.total, sim.pit_loss.stops_used, stops, notes)


# --------------------------------------------------------------------------
# Real-data check: replay with the real safety car
# --------------------------------------------------------------------------

def real_periods(race: Race, driver_number: int) -> list[Period]:
    """The race's safety car and VSC periods in this driver's own lap numbers.

    Race control counts the leader's laps; a lapped car's laps lag, so each
    period is shifted by the leader's lap minus the car's lap at the moment it
    started (0 when that cannot be told). Red flags are left out.
    """
    periods, _ = _neutral_periods(race)
    timed = []
    for lap in race.laps_for(driver_number):
        t0 = _parse_time(lap.get("date_start"))
        if t0 is not None and lap.get("lap_duration") and lap.get("lap_number") is not None:
            timed.append((t0, t0 + lap["lap_duration"], lap["lap_number"]))
    out = []
    for p in periods:
        if p.kind == "RED":
            continue
        shift = 0
        if p.start_time is not None:
            own = next((n for a, b, n in timed if a <= p.start_time <= b), None)
            if own is not None:
                shift = p.start_lap - own
        start, end = p.start_lap - shift, p.end_lap - shift
        if start >= 1:
            out.append(Period(p.kind, start, end))
    return out


@dataclass
class CheckRow:
    acronym: str
    strategy: Strategy
    laps: int
    real_time: float
    before: float          # simulated with no safety car (``sim.replay``)
    after: float           # simulated with the real periods
    cheap_stops: int       # stops whose in-lap was inside a period

    @property
    def error_before(self) -> float:
        return self.before - self.real_time

    @property
    def error_after(self) -> float:
        return self.after - self.real_time


@dataclass
class Check:
    race_name: str
    periods: list[Period]          # leader's lap numbers
    rows: list[CheckRow]
    skipped: list[tuple[str, str]]

    def stats(self, after: bool) -> dict:
        """n, mean_abs, median_abs, bias (mean signed error) in seconds."""
        errors = [r.error_after if after else r.error_before for r in self.rows]
        if not errors:
            return {"n": 0}
        absolute = [abs(e) for e in errors]
        return {"n": len(errors), "mean_abs": sum(absolute) / len(absolute),
                "median_abs": _median(absolute), "bias": sum(errors) / len(errors)}


def check_replay(race: Race, model: TyreModel, sim: Simulator | None = None,
                 config: RiskConfig = RiskConfig()) -> Check:
    """Replay every classified driver's real strategy with the race's real
    safety car and VSC laps applied through ``scenario_hooks`` (the same code
    path as the Monte Carlo runs), and compare with the replay without them.
    The reaction rule plays no part: the real pit laps are used as run."""
    sim = sim or Simulator(race, model)
    base = replay(race, model, sim)
    rows = []
    for r in base.rows:
        # The opening period of a race whose lap 1 was neutralised is in the
        # restart loss already: only periods from the restart lap on count.
        periods = [p for p in real_periods(race, r.driver_number)
                   if sim.start_lap <= p.start <= r.laps]
        scenario = Scenario(tuple(periods))
        factor, extra, override = scenario_hooks(sim, r.driver_number, scenario, config, r.laps)
        for lap, seconds in _replay_extra(race, r.driver_number, sim).items():
            extra[lap] = extra.get(lap, 0.0) + seconds    # as ``replay`` charges it
        after = sim.simulate(r.driver_number, r.strategy, laps=r.laps, lap_extra=extra,
                             lap_factor=factor, pit_loss_override=override,
                             keep_laps=False).total_time
        cheap = sum(1 for lap in r.strategy.pit_laps if lap in override)
        rows.append(CheckRow(r.acronym, r.strategy, r.laps, r.real_time, r.sim_time, after,
                             cheap))
    leader = [Period(p.kind, p.start_lap, p.end_lap) for p in _neutral_periods(race)[0]
              if p.kind != "RED"]
    return Check(model.race_name, leader, rows, list(base.skipped))


# --------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------

IGNORES = [
    "the field bunching up behind a safety car: gaps to rivals vanish, which a one-car time "
    "model cannot show, so a stop under it is worth more on track than here;",
    "track position, traffic and overtaking: every car runs alone against the clock;",
    "random red flags (the race's own red flag stays: a tyre change during it is free), "
    "double stacking and pit lane closures;",
    "tyre wear being lower on slow laps: tyres age the same under a safety car;",
    "rain, and a VSC that turns into a safety car;",
    "any link between safety cars and VSCs: they are drawn independently (of the "
    f"{history.MEASURED['races']} races measured, {history.MEASURED['both']} had both; "
    "independent draws give about "
    f"{round(history.measured_chance('SC') * history.measured_chance('VSC') * history.MEASURED['races'])});",
    "hindsight: the tyre numbers and the green-flag stop come from this same race.",
]


def _pct(v: float) -> str:
    return f"{100 * v:.0f}%"


def _range(pair: tuple[int, int]) -> str:
    a, b = pair
    return f"{a} lap{'s' if a != 1 else ''}" if a == b else f"{a}-{b} laps"


_LABELS = {"sc_factor": "Safety car lap", "restart_factor": "Restart lap",
           "vsc_factor": "VSC lap", "sc_stop_fraction": "Stop under a safety car",
           "vsc_stop_fraction": "Stop under a VSC"}


def _counts_text(counts: Sequence[float]) -> str:
    if len([w for w in counts if w > 0]) <= 1:
        return str(1 + max(range(len(counts)), key=lambda i: counts[i]))
    mean = sum((i + 1) * w for i, w in enumerate(counts)) / sum(counts)
    return f"1-{len(counts)}, mean {mean:.2f}"


def _lengths_text(lengths: Sequence[tuple[int, float]], uniform: tuple[int, int] | None) -> str:
    if uniform is not None:
        return _range(uniform)
    used = [n for n, w in lengths if w > 0]
    values = sorted((n, w) for n, w in lengths if w > 0)
    half, acc, median = sum(w for _, w in values) / 2, 0.0, values[0][0]
    for n, w in values:
        acc += w
        if acc >= half:
            median = n
            break
    span = f"{min(used)}-{max(used)}" if min(used) != max(used) else f"{min(used)}"
    return f"{span} laps, med. {median}"


def _share_list(pairs: Sequence[tuple[int, float]]) -> str:
    total = sum(w for _, w in pairs)
    return ", ".join(f"{n}: {100 * w / total:.0f}%" for n, w in pairs if w > 0)


def input_lines(config: RiskConfig, green_stop: float, green_stops: int, laps: int,
                start_lap: int = 1) -> list[str]:
    """The table of inputs printed at the top of a run."""
    first, last = _window(config, laps, start_lap)
    sc_s = config.sc_stop_fraction * green_stop
    vsc_s = config.vsc_stop_fraction * green_stop
    starts = ("see below" if config.sc_starts is not None or config.vsc_starts is not None
              else "uniform")
    rows = [
        ("Safety car chance per race", _pct(config.sc_chance), ("sc_chance",), "--sc-chance"),
        ("VSC chance per race", _pct(config.vsc_chance), ("vsc_chance",), "--vsc-chance"),
        ("Safety cars, if any", _counts_text(config.sc_counts), ("sc_counts",),
         "--one-each"),
        ("VSCs, if any", _counts_text(config.vsc_counts), ("vsc_counts",), "--one-each"),
        ("Safety car length", _lengths_text(config.sc_lengths, config.sc_laps), ("sc_lengths",),
         "--sc-laps"),
        ("VSC length", _lengths_text(config.vsc_lengths, config.vsc_laps), ("vsc_lengths",),
         "--vsc-laps"),
        ("Where a period starts", starts, ("sc_starts", "vsc_starts"), "--starts uniform"),
        ("Laps a period can cover", f"{first} to {last}", ("first_lap", "green_finish"),
         "--first-lap, --green-finish"),
        ("Safety car lap", f"x{config.sc_factor:.2f}", ("sc_factor",), "--sc-factor"),
        ("Restart lap after it", f"x{config.restart_factor:.2f}", ("restart_factor",),
         "--restart-factor"),
        ("VSC lap", f"x{config.vsc_factor:.2f}", ("vsc_factor",), "--vsc-factor"),
        ("Stop under a safety car", f"{config.sc_stop_fraction:.2f} = {sc_s:.1f} s",
         ("sc_stop_fraction",), "--sc-stop"),
        ("Stop under a VSC", f"{config.vsc_stop_fraction:.2f} = {vsc_s:.1f} s",
         ("vsc_stop_fraction",), "--vsc-stop"),
    ]
    out = ["Inputs (assumed = a guess; measured = from race data; each flag changes one):"]
    for label, value, names, flag in rows:
        sources = [config.source(n) for n in names]
        word = ("set by you" if "set by you" in sources else sources[0].split(":")[0])
        out.append(f"  {label:<27}{value:<17}{flag + ' ':<18}{word}")
    out.append(f"  {'Green-flag stop':<27}{f'{green_stop:.2f} s':<17}{'':<18}measured (this race, "
               f"{green_stops} stops)")
    out += _wrap("Lap factors multiply the driver's clean lap on a new reference tyre (under a "
                 "safety car or VSC the tyre does not matter); stop costs are a fraction of the "
                 "green-flag stop. A stop counts as under a period if its in-lap is.",
                 width=96, indent="  ")
    odds = [name for name in HISTORY_FIELDS if config.source(name).startswith("measured")]
    if odds:
        m = history.MEASURED
        out.append(f"  Measured from race control in {history.measured_label()} "
                   "(python -m f1sim.history):")
        text = []
        if config.track is not None and any(n in odds for n in ("sc_chance", "vsc_chance")):
            parts = []
            for kind, word in (("SC", "a safety car"), ("VSC", "a VSC")):
                k, n = history.measured_raw(kind, config.track)
                prior = history.measured_prior(kind)
                parts.append(f"{word} in {k} of its {n} races, blended "
                             f"{_pct(history.measured_chance(kind, config.track))} ("
                             f"{history.weight_text(prior)})")
            text.append(f"Chances at {config.track}: " + "; ".join(parts) + ".")
            text.append(f"A few races cannot support 0% or 100%, so each circuit's count is "
                        f"blended with all {m['races']} races: chance = (k + a) / (n + a + b), a "
                        f"beta prior fitted across {m['prior']['circuits']} circuits. The prior "
                        f"weight a + b is how many races the all-races rate counts as; it is "
                        f"infinite when circuits differ no more than chance would make them.")
        elif "sc_chance" in odds or "vsc_chance" in odds:
            text.append(f"Races with a safety car: {m['sc']['races_with']} of {m['races']}; "
                        f"with a VSC: {m['vsc']['races_with']}.")
        for kind, word in (("sc", "safety cars"), ("vsc", "VSCs")):
            if f"{kind}_counts" in odds:
                k = m[kind]
                text.append(f"Races with {word}, by number: " + ", ".join(
                    f"{n}: {r}" for n, r in sorted(k["per_race"].items()) if n) + ".")
            if f"{kind}_lengths" in odds:
                k = m[kind]
                text.append(f"Length of {word} (laps: share): {_share_list(sorted(k['lengths'].items()))}; "
                            f"{sum(k['lengths'].values())} {word} with an end message ("
                            f"{k['unsure']} more had a red flag inside or no end, so no length).")
        if "sc_starts" in odds or "vsc_starts" in odds:
            sc, vsc = m["sc"], m["vsc"]
            sc_n, vsc_n = sc["lap1"] + sum(sc["starts"]), vsc["lap1"] + sum(vsc["starts"])
            text.append(f"Starts: {sc['lap1']} of {sc_n} safety cars and {vsc['lap1']} of {vsc_n} "
                        + (f"VSCs started on lap 1; here those start on lap {first} (the "
                           "simulator cannot neutralise the standing start). The rest follow the "
                           "share that started in each tenth of the race." if start_lap == 1 else
                           f"VSCs started on lap 1. This race is simulated from the restart on lap "
                           f"{start_lap}, so its start is behind it: lap 1 starts are left out, "
                           f"and periods follow the share that started in each tenth of the race "
                           f"from lap {first} on."))
        for t in text:
            out += _wrap(t, width=96, indent="    ")
    measured = [name for name in SOURCES if config.source(name) != "set by you"]
    if measured:
        out.append("  Lap and stop costs measured when this was built, from 3 races (thin "
                   "evidence; --measure):")
        for name in measured:
            out += _wrap(f"{_LABELS[name]}: {SOURCES[name].split(': ', 1)[1]}.", width=96,
                         indent="    ")
    return out


def reaction_text(config: RiskConfig, caps: Mapping[str, int] | None = None) -> str:
    if not config.react:
        return ("Reaction rule: OFF (--no-react). Every stop stays on its planned lap; a planned "
                "stop that falls inside a safety car or VSC still gets the cheap stop.")
    caps = dict(caps or {})
    cap_text = (" (" + ", ".join(f"{c} {n}" for c, n in caps.items()) + " laps; --stretch)"
                if caps else "")
    return (f"Reaction rule (assumed; --no-react switches it off): when a safety car or VSC "
            f"starts on lap s, a driver whose next planned stop is due on laps s+1 to s+"
            f"{config.react_window} (--react-window) pits on lap s instead, but only if (1) the "
            f"current tyres have done at least {config.react_min_stint} laps "
            f"(--react-min-stint), (2) no stint grows past its compound's cap{cap_text}, and "
            "(3) the model says the moved plan is faster in that run, so a reaction never costs "
            "time (on a tie the plan stays). Later stops stay put.")


def _spread(values: list[int]) -> str:
    if not values:
        return "-"
    lo, hi = round(percentile(values, 10)), round(percentile(values, 90))
    return f"{lo}" if lo == hi else f"{lo}-{hi}"


def summary_sentences(res: RiskResult) -> list[str]:
    """One or two plain sentences generated from the numbers."""
    shares = res.win_shares()
    order = sorted(range(len(shares)), key=lambda i: (-shares[i], i))
    top = order[0]
    se = share_stderr(shares[top], res.runs)
    text = (f"{res.strategies[top].label()} is fastest in {_pct(shares[top])} of runs "
            f"(+- {100 * se:.1f} points)")
    none_runs = res.runs_of("none")
    if none_runs and len(none_runs) < res.runs:
        clean_share = res.win_shares("none")[top]
        neutral_share = (shares[top] * res.runs - clean_share * len(none_runs)) / (
            res.runs - len(none_runs))
        text += (f": {_pct(clean_share)} of the runs with no safety car or VSC and "
                 f"{_pct(neutral_share)} of the runs with one")
    out = [text + "."]
    for i in order[1:]:
        if shares[i] < 0.02:
            continue
        label = res.strategies[i].label()
        wins = res.wins(i, outright=True)
        tied = len(res.wins(i)) - len(wins)
        tie_text = (f"; it ties for fastest in {_pct(tied / res.runs)} more (the same pit laps "
                    "after the reaction rule)" if tied >= 0.005 * res.runs else "")
        if not wins:
            out.append(f"{label} never wins outright{tie_text}.")
            continue
        with_period = [r for r in wins if res.scenarios[r].periods]
        sc_starts = [p.start for r in with_period for p in res.scenarios[r].periods
                     if p.kind == "SC"]
        starts = [res.scenarios[r].periods[0].start for r in with_period]
        alone = f"{label} is fastest on its own in {_pct(len(wins) / res.runs)} of runs"
        if len(with_period) == len(wins):
            where = (f"a safety car starts on laps {_spread(sc_starts)}"
                     if len(sc_starts) >= 0.8 * len(wins) else
                     f"a safety car or VSC starts on laps {_spread(starts)}")
            out.append(f"{alone}, only when {where} (the middle 80% of those runs){tie_text}.")
        else:
            out.append(f"{alone}; {_pct(len(with_period) / len(wins))} of those runs have a "
                       f"safety car or VSC{tie_text}.")
    return out


def format_risk(res: RiskResult, race: Race, notes: Sequence[str] = ()) -> str:
    """The text the command prints."""
    d = res.driver_number
    info = race.driver(d) or {}
    lines = [f"Safety car risk: {_who(race, d)} {_ascii(str(info.get('full_name') or ''))} "
             f"(#{d}), {race.name}, {res.laps} laps"]
    lines += _wrap("One car against the clock with random safety cars and VSCs, at the odds "
                   "below: no rivals, traffic or track position (see the list at the end).",
                   width=96)
    seed = "fixed scenarios" if res.seed is None else f"seed {res.seed}"
    lines.append(f"{res.runs:,} runs, {seed} (--runs, --seed); every strategy runs the same "
                 "races.")
    if res.start_lap > 1:
        lines += _wrap(f"Simulated {race_start(race).describe()}: times cover laps "
                       f"{res.start_lap}-{res.laps}.", width=96)
    lines.append("")
    lines += input_lines(res.config, res.green_stop, res.green_stops, res.laps, res.start_lap)
    lines += [""] + _wrap(reaction_text(res.config, res.caps), width=96)

    c = res.counts()
    lines += ["", f"Runs: {c['sc_only']:,} with a safety car only, {c['vsc_only']:,} with a VSC "
                  f"only, {c['both']:,} with both, {c['neither']:,} with neither."]

    shares = res.win_shares()
    width = max(max(len(s.label()) for s in res.strategies), 8)
    role = max(max(len(n) for n in res.names), 4)
    base_name = res.strategies[res.baseline].label()
    lines += ["", f"Gap = strategy minus the clean-air best ({base_name}) in the same run; "
                  "+ = slower.",
              f"{'Strategy':<{width}} {'Role':<{role}} {'Clean s':>7} {'Mean s':>7} "
              f"{'Gap P10':>7} {'P50':>6} {'P90':>6} {'Wins':>6} {'+-':>4}"]
    for i, s in enumerate(res.strategies):
        gaps = res.gaps(i)
        lines.append(f"{s.label():<{width}} {res.names[i]:<{role}} {res.clean[i]:7.1f} "
                     f"{res.mean(i):7.1f} {percentile(gaps, 10):+7.1f} "
                     f"{percentile(gaps, 50):+6.1f} {percentile(gaps, 90):+6.1f} "
                     f"{100 * shares[i]:5.1f}% {100 * share_stderr(shares[i], res.runs):4.1f}")
    lines += _wrap("Wins = share of runs it is the fastest of these strategies (a tie is shared); "
                   "+- = its Monte Carlo standard error in points. P10, P50, P90 = 10th, 50th and "
                   "90th percentile of the gap.", width=96)
    if res.config.react:
        moved = ", ".join(f"{res.strategies[i].label()} {_pct(n / res.runs)}"
                          for i, n in enumerate(res.reacted) if n)
        if moved:
            lines += _wrap(f"Runs where the reaction rule moved a stop: {moved}.", width=96)

    real = next((i for i, n in enumerate(res.names) if n.split("+")[0] == "real"), None)
    if real is not None and len(res.strategies) > 1:
        lines += ["", f"Head to head against the real strategy ({res.strategies[real].label()}):"]
        for i, s in enumerate(res.strategies):
            if i == real:
                continue
            faster, tied, mean_gap = res.head_to_head(i, real)
            tie = f", tied in {_pct(tied)}" if tied >= 0.005 else ""
            lines.append(f"  {s.label():<{width}}  faster in {_pct(faster):>4} of runs{tie}; "
                         f"mean gap {mean_gap:+.1f} s")

    lines += ["", "Where the odds come from: win share and mean gap to the clean-air best, by "
                  "kind of run:"]
    kinds = [("none", "No SC or VSC"), ("vsc", "VSC only"), ("sc", "Safety car")]
    sizes = {k: len(res.runs_of(k)) for k, _ in kinds}
    lines.append((f"{'':<{width}}  " + "".join(f"{f'{label} ({sizes[k]})':>21}"
                                               for k, label in kinds)).rstrip())
    by_kind = {k: res.win_shares(k) for k, _ in kinds}
    for i, s in enumerate(res.strategies):
        cells = []
        for k, _ in kinds:
            if not sizes[k]:
                cells.append(f"{'-':>21}")
                continue
            g = res.gaps(i, k)
            cells.append(f"{100 * by_kind[k][i]:>9.0f}% {sum(g) / len(g):+8.1f} s")
        lines.append(f"{s.label():<{width}}  " + "".join(cells))

    lines.append("")
    for text in summary_sentences(res):
        lines += _wrap(text, width=96)
    for note in notes:
        lines += _wrap(_ascii(note), width=96)
    lines += ["", "What this ignores:"]
    for text in IGNORES:
        wrapped = _wrap(text, width=96, indent="    ")
        lines += ["  - " + wrapped[0].lstrip()] + wrapped[1:]
    lines.append(f"{res.runs:,} runs x {len(res.strategies)} strategies in {res.seconds:.2f} s.")
    return "\n".join(line.rstrip() for line in lines)


def format_measure(m: NeutralMeasure) -> str:
    lines = [f"Safety car and VSC measurement: {m.race_name}"]
    if m.periods:
        lines += _wrap("Periods (race control, leader's laps): " + "; ".join(
            f"{k} laps {a}-{b}" + (f" ({s:.0f} s from deploy to end message)" if s else "")
            for k, a, b, s in m.periods) + ".", width=96)
    lines += _wrap("Lap factors: lap time per lap of the period (as race control counts it) over "
                   "the driver's clean lap on a new reference tyre, from cars that made no stop "
                   "on those laps. Stop: seconds a stop with its in-lap in the period added over "
                   "its in-lap and out-lap, against cars not stopping on the laps that started "
                   "at the same time.", width=96)
    lines += ["", f"{'Figure':<28}{'Median':>9}{'Samples':>9}{'Spread':>9}   Range"]

    def row(label: str, f: Figure | None, fmt: str, unit: str) -> None:
        if f is None:
            lines.append(f"{label:<28}{'-':>9}{0:>9}")
            return
        lines.append(f"{label:<28}{fmt.format(f.value):>9}{f.n:>9}{fmt.format(f.spread):>9}   "
                     f"{fmt.format(f.low)} to {fmt.format(f.high)}{unit}")

    row("Safety car lap (x)", m.sc_factor, "{:.3f}", "")
    row("Restart lap after it (x)", m.restart_factor, "{:.3f}", "")
    row("VSC lap (x)", m.vsc_factor, "{:.3f}", "")
    row("Stop under a safety car (s)", m.sc_stop, "{:.1f}", " s")
    row("Stop under a VSC (s)", m.vsc_stop, "{:.1f}", " s")
    lines.append("Spread = 1.4826 x the median absolute deviation (a robust standard deviation).")
    lines.append(f"Green-flag stop at this race: {m.green_stop:.2f} s, median of "
                 f"{m.green_stops_used} stops.")
    for kind in ("SC", "VSC"):
        frac = m.fraction(kind)
        if frac is not None:
            lines.append(f"Stop under a {'safety car' if kind == 'SC' else 'VSC'}: "
                         f"{frac:.2f} of a green-flag stop.")
    if m.stops:
        lines += ["", "Stops under a period (in-lap, extra seconds over in-lap + out-lap):"]
        text = ", ".join(f"{who} {kind} lap {n} {extra:+.1f}" for kind, who, n, extra in m.stops)
        lines += _wrap(text, width=96, indent="  ")
    lines += [""] + _wrap("One race is thin evidence: what a safety car costs depends on the "
                          "track (how fast a racing lap is against the safety car), on when the "
                          "end message comes, and on where each car sits in the queue.", width=96)
    for note in m.notes:
        lines += _wrap(_ascii(note), width=96)
    return "\n".join(line.rstrip() for line in lines)


def format_check(chk: Check, config: RiskConfig, green_stop: float) -> str:
    lines = [f"Safety car check: {chk.race_name}, every classified driver's real strategy, "
             "replayed twice"]
    if not chk.periods:
        lines.append("This race had no safety car or VSC, so there is nothing to check.")
    else:
        lines.append("Real periods (leader's laps): " + "; ".join(
            f"{p.kind} {p.start}-{p.end}" for p in chk.periods))
    lines += _wrap(f"Before: the simulator with no safety car. After: the real periods through "
                   f"the same code as the Monte Carlo runs: SC laps x{config.sc_factor:.2f}, "
                   f"restart lap x{config.restart_factor:.2f}, VSC laps x{config.vsc_factor:.2f}, "
                   f"a stop under SC {config.sc_stop_fraction:.2f} x {green_stop:.2f} s, under VSC "
                   f"{config.vsc_stop_fraction:.2f} x. Real pit laps as run.", width=96)
    place = chk.race_name.split()[0]
    same = [_LABELS[n].lower() for n in SOURCES
            if config.source(n) != "set by you" and place in SOURCES[n]]
    if same:
        lines += _wrap(f"IN-SAMPLE in part: the default {', '.join(same)} numbers use "
                       f"measurements from this same race.", width=96)
    lines += ["", f"{'Drv':<4} {'Strategy':<28} {'Laps':>4} {'Real s':>9} {'Before':>8} "
                  f"{'After':>8}  Cheap stops"]
    for r in chk.rows:
        lines.append(f"{r.acronym:<4} {r.strategy.label():<28} {r.laps:>4} {r.real_time:9.2f} "
                     f"{r.error_before:+8.2f} {r.error_after:+8.2f}  {r.cheap_stops}")
    lines.append("Before / After = simulated minus real, seconds.")
    for label, after in (("Before", False), ("After ", True)):
        s = chk.stats(after)
        if s["n"]:
            lines.append(f"{label}: mean abs error {s['mean_abs']:.2f} s, median abs "
                         f"{s['median_abs']:.2f} s, mean signed {s['bias']:+.2f} s; "
                         f"{s['n']} drivers")
    if chk.skipped:
        lines += _wrap("Skipped: " + "; ".join(f"{who} ({_ascii(why)})"
                                               for who, why in chk.skipped), width=96)
    return "\n".join(line.rstrip() for line in lines)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def _share(text: str) -> float:
    try:
        value = float(text.rstrip("%")) / (100.0 if text.endswith("%") else 1.0)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be 0 to 1 (or 0% to 100%), got {text}")
    return value


def _number(low: float, high: float):
    def parse(text: str) -> float:
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"must be {low:g} to {high:g}, got {text}")
        return value
    return parse


def _lap_range(text: str) -> tuple[int, int]:
    parts = text.replace(" ", "").split("-")
    try:
        values = [int(p) for p in parts]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: give laps like 3-5 or 2") from None
    if len(values) == 1:
        values *= 2
    if len(values) != 2 or not 1 <= values[0] <= values[1]:
        raise argparse.ArgumentTypeError(f"{text!r}: give laps like 3-5 (shortest-longest, >= 1)")
    return values[0], values[1]


def candidates(sim: Simulator, driver_number: int, laps: int, limits: Limits = Limits(),
               extra: Sequence[str] = ()) -> tuple[list[Strategy], list[str], list[str]]:
    """The default candidates: the real strategy, the optimizer's best, and its
    best for each other number of stops; then ``extra`` strategies in
    compare's format. Duplicates are merged. Returns (strategies, role names,
    notes). Raises ValueError for a bad extra strategy."""
    race = sim.race
    notes: list[str] = []
    out: list[tuple[str, Strategy]] = []

    def add(name: str, s: Strategy) -> None:
        for i, (other, t) in enumerate(out):
            if (t.compounds, t.pit_laps, t.start_ages) == (s.compounds, s.pit_laps,
                                                          s.start_ages):
                out[i] = (f"{other}+{name}", t)
                return
        out.append((name, s))

    try:
        real = real_strategy(race, driver_number, laps)
        missing = [c for c in real.compounds if c not in sim.model.compounds]
        if missing:
            notes.append(f"The real strategy ({real.label()}) uses {missing[0]}, which the tyre "
                         "model did not fit, so it is left out.")
        else:
            add("real", real)
    except ValueError as error:
        notes.append(f"The real strategy cannot be read from the data ({error}); left out.")
    result = optimize(sim, driver_number, limits, laps, keep=1)
    if result.best is None:
        raise ValueError("no strategy fits the optimizer's limits; try --stretch")
    add("best", result.best.strategy)
    for stops, e in result.best_by_stops.items():
        if e is not None and stops != result.best.stops:
            add(f"best {stops}-stop", e.strategy)
    for k, text in enumerate(extra, start=1):
        try:
            s = parse_strategy(text, laps=laps, fitted=sim.model.compounds,
                               first_lap=sim.start_lap)
        except ValueError as error:
            hint = " (quote each strategy, e.g. \"M 20 H\")" if len(text.split()) == 1 else ""
            raise ValueError(f"strategy {_ascii(text)!r}: {error}{hint}") from None
        add(f"yours {k}" if len(extra) > 1 else "yours", s)
    return [s for _, s in out], [n for n, _ in out], notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m f1sim.risk",
        description="Run a race many times with random safety cars and VSCs and compare "
                    "strategies by their odds. --measure and --check use the race's real "
                    "safety cars instead.",
        epilog="Example: python -m f1sim.risk 2024 Monza LEC \"M 20 H\"")
    parser.add_argument("year", type=int)
    parser.add_argument("place", help="race location, country or circuit (quote if spaces)")
    parser.add_argument("driver", nargs="?", help="name acronym (LEC) or car number (16)")
    parser.add_argument("strategies", nargs="*",
                        help="extra strategies, each quoted, e.g. \"M 20 H\" \"M 15 H 35 H\"")
    parser.add_argument("--measure", action="store_true",
                        help="measure this race's real safety cars and VSCs, then stop")
    parser.add_argument("--check", action="store_true",
                        help="replay every driver with this race's real safety cars, then stop")
    parser.add_argument("--runs", type=_whole(1, 1_000_000), default=DEFAULT_RUNS,
                        help=f"races to run (default {DEFAULT_RUNS:,})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"random seed (default {DEFAULT_SEED}; same seed, same runs)")
    d = RiskConfig()
    label = history.measured_label()
    parser.add_argument("--odds", choices=("all", "track"), default="all",
                        help=f"safety car and VSC chances from all races ({label}; default) or "
                             f"from this circuit's races only (needs {history.MIN_TRACK_RACES})")
    parser.add_argument("--sc-chance", type=_share, default=None,
                        help=f"chance of at least one safety car per race (measured "
                             f"{d.sc_chance:.2f}, {label})")
    parser.add_argument("--vsc-chance", type=_share, default=None,
                        help=f"chance of at least one VSC per race (measured {d.vsc_chance:.2f})")
    parser.add_argument("--one-each", action="store_true",
                        help="at most one safety car and one VSC per race (measured: up to "
                             f"{len(d.sc_counts)} and {len(d.vsc_counts)})")
    parser.add_argument("--sc-laps", type=_lap_range, default=None,
                        help="safety car length in laps, drawn uniformly, e.g. 3-5 (default: "
                             "the measured lengths)")
    parser.add_argument("--vsc-laps", type=_lap_range, default=None,
                        help="VSC length in laps, e.g. 1-2 (default: the measured lengths)")
    parser.add_argument("--starts", choices=("measured", "uniform"), default="measured",
                        help="where a period starts: as measured (lap 1 incidents are common) "
                             "or uniform over the laps")
    parser.add_argument("--first-lap", type=_whole(2), default=d.first_lap,
                        help=f"earliest lap a period starts (assumed {d.first_lap})")
    parser.add_argument("--green-finish", type=_whole(1), default=d.green_finish,
                        help=f"last laps that are always green (assumed {d.green_finish})")
    parser.add_argument("--sc-factor", type=_number(0.5, 5), default=d.sc_factor,
                        help=f"safety car lap, multiple of a clean lap (measured {d.sc_factor:g})")
    parser.add_argument("--vsc-factor", type=_number(0.5, 5), default=d.vsc_factor,
                        help=f"VSC lap, multiple of a clean lap (measured {d.vsc_factor:g})")
    parser.add_argument("--restart-factor", type=_number(0.5, 5), default=d.restart_factor,
                        help=f"lap after a safety car (measured {d.restart_factor:g})")
    parser.add_argument("--sc-stop", type=_number(0, 2), default=d.sc_stop_fraction,
                        help=f"stop under a safety car, fraction of a green stop (measured "
                             f"{d.sc_stop_fraction:g})")
    parser.add_argument("--vsc-stop", type=_number(0, 2), default=d.vsc_stop_fraction,
                        help=f"stop under a VSC, fraction of a green stop (measured "
                             f"{d.vsc_stop_fraction:g}, 6 stops)")
    parser.add_argument("--no-react", action="store_true",
                        help="switch the reaction rule off: stops stay on their planned laps")
    parser.add_argument("--react-window", type=_whole(0), default=d.react_window,
                        help=f"bring a stop forward if due within this many laps (assumed "
                             f"{d.react_window})")
    parser.add_argument("--react-min-stint", type=_whole(1), default=d.react_min_stint,
                        help=f"... if the tyres have done this many laps (assumed "
                             f"{d.react_min_stint})")
    parser.add_argument("--max-stops", type=_whole(1, MAX_STOPS), default=3,
                        help="optimizer: most stops for the default candidates (default 3)")
    parser.add_argument("--min-stint", type=_whole(1), default=5,
                        help="optimizer: shortest stint (default 5)")
    parser.add_argument("--stretch", type=_whole(0), default=0,
                        help="laps allowed past each compound's stint cap, for the optimizer and "
                             "the reaction rule (default 0)")
    add_temperature_args(parser)
    try:
        args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit as stop:
        return int(stop.code or 0)
    if args.measure and args.check:
        print("Give --measure or --check, not both.")
        return 2
    if (args.measure or args.check) and (args.driver is not None or args.strategies):
        print("--measure and --check cover the whole race: leave out the driver and strategies.")
        return 2
    if not (args.measure or args.check) and args.driver is None:
        print("Give a driver (e.g. LEC), or --measure or --check for the whole race.")
        return 2
    try:
        odds: dict = {}
        if args.sc_chance is not None:
            odds["sc_chance"] = args.sc_chance
        if args.vsc_chance is not None:
            odds["vsc_chance"] = args.vsc_chance
        if args.one_each:
            odds["sc_counts"] = odds["vsc_counts"] = (1.0,)
        if args.starts == "uniform":
            odds["sc_starts"] = odds["vsc_starts"] = None
        config = RiskConfig(
            **odds, sc_laps=args.sc_laps,
            vsc_laps=args.vsc_laps, first_lap=args.first_lap, green_finish=args.green_finish,
            sc_factor=args.sc_factor, vsc_factor=args.vsc_factor,
            restart_factor=args.restart_factor, sc_stop_fraction=args.sc_stop,
            vsc_stop_fraction=args.vsc_stop, react=not args.no_react,
            react_window=args.react_window, react_min_stint=args.react_min_stint)
        limits = Limits(max_stops=args.max_stops, min_stint=args.min_stint, stretch=args.stretch)
    except ValueError as error:
        print(_ascii(str(error)))
        return 2
    try:
        race = load_race(args.year, args.place)
        model = fit_tyre_model(race)
        sim = Simulator(race, model)
        if args.measure:
            print(format_measure(measure_neutral(race, model, sim)))
            return 0
        if args.check:
            print(format_check(check_replay(race, model, sim, config), config,
                               sim.pit_loss.total))
            return 0
        if args.odds == "track":
            config = config.with_track(str(race.session.get("circuit_short_name")
                                           or race.session.get("location") or "?"))
        driver = find_driver(race, args.driver)
        who = _who(race, driver)
        laps = completed_laps(race, driver)
        reason = _not_classified(race, driver)
        if reason:
            raise ValueError(f"{who} {reason} ({laps} lap{'s' if laps != 1 else ''} "
                             "completed). The risk run needs a classified finisher.")
        if driver not in model.driver_pace:
            raise ValueError(f"{who} has no fitted pace in the {model.race_name} tyre model (it "
                             f"needs at least {MIN_DRIVER_LAPS} clean laps from a driver).")
        # The temperature what-if applies to the runs only; --measure and --check
        # above compare the fitted model with the real race.
        model, weather_notes = apply_temperature_args(race, model, args)
        for line in weather_notes:
            print(_ascii(line) + "\n")
        if model.adjusted:
            sim = Simulator(race, model, pit_loss=sim.pit_loss, start_loss=sim.start_loss,
                            restart_losses=sim.restart_losses)
        strategies, names, notes = candidates(sim, driver, laps, limits, args.strategies)
        res = run_risk(sim, driver, strategies, config, args.runs, args.seed, laps, names,
                       caps=stint_caps(race, model, limits))
        print(format_risk(res, race, notes))
    except (LookupError, OpenF1Error, ValueError) as error:
        print(_ascii(str(error)))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
