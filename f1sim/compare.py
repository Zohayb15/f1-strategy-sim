"""Compare a strategy of your own with the one a driver really ran.

Three things are lined up over the laps the driver really completed:

    the real race            the driver's real lap times
    the real strategy        simulated by ``sim.Simulator``
    your strategy            simulated the same way

The headline is your strategy minus the real strategy, both simulated: the
model's shared errors (driver pace, race progress, start loss, its general
bias) cancel in that difference. A +- range shows how much the difference
moves when each uncertain input (degradation, compound pace, pit loss) is
moved by one standard error. It does not cover traffic, safety cars, a slow
stop or the model's shape being wrong.

Usage:
    from f1sim.compare import compare_strategies, parse_strategy

    sim = Simulator(race, model)
    real = real_strategy(race, 16)
    mine = parse_strategy("M 20 H", laps=53, fitted=model.compounds)
    c = compare_strategies(sim, 16, real, mine)
    c.delta, c.delta_stderr, c.too_close_to_call

Command line:
    python -m f1sim.compare 2024 Monza LEC "M 20 H"
    python -m f1sim.compare 2024 Monza LEC "M 20 H" --summary --html out.html
"""

from __future__ import annotations

import argparse
import html
import math
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable

from f1sim.data import OpenF1Error, Race, load_race
from f1sim.sim import (STANDING_RESTART, PitLoss, SimResult, Simulator, Strategy, _ascii,
                       _not_classified, _who, completed_laps, find_driver, real_strategy,
                       replay, span_lap_times, span_offset)
from f1sim.tyres import DRY_COMPOUNDS, MIN_DRIVER_LAPS, TyreModel, fit_tyre_model, neutral_laps
from f1sim.weather import add_temperature_args, apply_temperature_args

# --------------------------------------------------------------------------
# Strategy text
# --------------------------------------------------------------------------

COMPOUND_NAMES = {
    "S": "SOFT", "SOFT": "SOFT",
    "M": "MEDIUM", "MEDIUM": "MEDIUM",
    "H": "HARD", "HARD": "HARD",
    "I": "INTERMEDIATE", "INTER": "INTERMEDIATE", "INTERMEDIATE": "INTERMEDIATE",
    "W": "WET", "WET": "WET",
}
_SEPARATORS = re.compile(r"[\s,>\-]+")
_EXAMPLE = "e.g. 'M 20 H' or 'MEDIUM 15 HARD 35 MEDIUM'"


def parse_strategy(text: str, laps: int | None = None, fitted: Iterable[str] | None = None,
                   start_ages=None, first_lap: int = 1) -> Strategy:
    """Read a strategy such as "M 20 H", "medium-15-hard-35-medium" or "S>12>H".

    Compounds are full names or S/M/H (any case); each pit lap (the IN-lap)
    goes between the compound before and after it. Spaces, commas, dashes and
    ">" all separate. ``laps``: the driver's race length, to check pit laps
    (``first_lap`` to laps - 1). ``first_lap``: the lap the race is simulated
    from (the restart lap when lap 1 was neutralised; the first compound is
    the tyre at the restart). ``fitted``: compounds the tyre model fitted; any
    other is an error. Raises ValueError with a plain message.
    """
    tokens = [t for t in _SEPARATORS.split(str(text).strip()) if t]
    if not tokens:
        raise ValueError(f"empty strategy: give compounds and pit laps, {_EXAMPLE}")
    compounds: list[str] = []
    pit_laps: list[int] = []
    want_compound = True
    for token in tokens:
        word = token.upper()
        if re.fullmatch(r"[0-9]+", token):
            if not compounds:
                raise ValueError(f"the strategy must start with a compound, not pit lap "
                                 f"{token}; {_EXAMPLE}")
            if want_compound:
                raise ValueError(f"two pit laps in a row ({pit_laps[-1]} then {token}): put "
                                 f"the compound fitted at lap {pit_laps[-1]} between them")
            pit_laps.append(int(token))
            want_compound = True
        elif word in COMPOUND_NAMES:
            if not want_compound:
                raise ValueError(f"two compounds in a row ({compounds[-1]} then "
                                 f"{COMPOUND_NAMES[word]}): put the pit lap between them, "
                                 f"e.g. '{compounds[-1]} 20 {COMPOUND_NAMES[word]}'")
            compounds.append(COMPOUND_NAMES[word])
            want_compound = False
        elif re.fullmatch(r"[0-9]*\.[0-9]+", token):
            raise ValueError(f"pit lap {token} is not a whole lap number")
        else:
            raise ValueError(f"unknown compound {_ascii(token)!r}: use SOFT, MEDIUM or HARD "
                             "(or S, M, H)")
    if want_compound:
        raise ValueError(f"the strategy ends with pit lap {pit_laps[-1]}: add the compound "
                         f"fitted at that stop, {_EXAMPLE}")
    for a, b in zip(pit_laps, pit_laps[1:]):
        if b <= a:
            raise ValueError(f"pit laps must go up: {a} then {b}")
    for lap in pit_laps:
        if lap < 1:
            raise ValueError(f"pit lap {lap} is before lap 1")
        if lap < first_lap:
            raise ValueError(f"pit lap {lap} is before the restart on lap {first_lap}: lap 1 "
                             f"was neutralised, so the race is simulated from lap {first_lap} "
                             "and the first compound is the tyre at the restart")
        if laps is not None and lap >= laps:
            raise ValueError(f"pit lap {lap} is out of range: the driver completed {laps} laps, "
                             f"so pit laps (in-laps) must be {first_lap} to {laps - 1}")
    if fitted is not None:
        known = [c for c in DRY_COMPOUNDS if c in set(fitted)] + \
                [c for c in fitted if c not in DRY_COMPOUNDS]
        for c in compounds:
            if c not in known:
                raise ValueError(f"the tyre model did not fit {c} for this race (too few clean "
                                 f"laps), so it cannot be simulated; fitted: "
                                 f"{', '.join(known) or 'none'}")
    return Strategy(compounds, pit_laps, start_ages)


# --------------------------------------------------------------------------
# Comparing two strategies
# --------------------------------------------------------------------------

@dataclass
class Sensitivity:
    """How much the delta moves when one input moves by one standard error."""

    name: str        # e.g. "HARD degradation"
    step: str        # the standard error, as text, e.g. "0.005 s/lap"
    change: float    # seconds; the larger of the up and down moves


@dataclass
class Comparison:
    """``other`` minus ``base``, both simulated for one driver over ``laps``."""

    driver_number: int
    laps: int
    base: SimResult
    other: SimResult
    delta: float                 # other total minus base total, seconds
    delta_stderr: float          # sensitivity changes added in quadrature
    sensitivity: list[Sensitivity] = field(default_factory=list)

    @property
    def too_close_to_call(self) -> bool:
        """True when delta +- delta_stderr includes zero."""
        return abs(self.delta) <= self.delta_stderr

    def gap_by_lap(self) -> list[tuple[int, float]]:
        """(lap, other minus base so far) for every lap. Needs keep_laps=True."""
        out, gap = [], 0.0
        for a, b in zip(self.base.laps, self.other.laps):
            gap += b.lap_time - a.lap_time
            out.append((a.lap_number, gap))
        return out


def _with_pit_total(pl: PitLoss, total: float) -> PitLoss:
    share = pl.in_lap / pl.total if pl.total else 0.5
    return replace(pl, in_lap=total * share, out_lap=total * (1.0 - share), total=total)


def compare_strategies(sim: Simulator, driver_number: int, base: Strategy, other: Strategy,
                       laps: int | None = None, keep_laps: bool = True) -> Comparison:
    """Simulate ``base`` and ``other`` for one driver and return other minus base,
    with a +- range.

    ``laps`` defaults to the laps the driver really completed. The range: each
    uncertain input is moved one standard error up and down, one at a time,
    and the delta recomputed: the degradation rate of every fitted compound
    either strategy uses (``deg_stderr``), the pace offset of every such
    compound except the reference (``offset_stderr``) and the pit loss per
    stop (``PitLoss.total_stderr``). The larger of the up and down changes of
    each are added in quadrature. For a compound with curved wear, its rate
    and curvature are one input: the delta is a straight line in each, so its
    change is sqrt(a^2 + b^2 + 2 r a b), with a and b the changes for one
    standard error of each and r their fitted correlation
    (``deg_deg2_corr``). Other correlations between the fitted numbers are
    ignored. Inputs both strategies share equally (driver pace, race progress,
    start loss) cancel and add nothing. Raises ValueError like ``simulate``.
    About 2 + 4 x (inputs) simulations, a few milliseconds.
    """
    model = sim.model
    n = completed_laps(sim.race, driver_number) if laps is None else laps
    b = sim.simulate(driver_number, base, laps=n, keep_laps=keep_laps)
    o = sim.simulate(driver_number, other, laps=n, keep_laps=keep_laps)
    delta = o.total_time - b.total_time

    def delta_with(m: TyreModel, pl: PitLoss) -> float:
        s = Simulator(sim.race, m, pit_loss=pl, start_loss=sim.start_loss,
                      restart_losses=sim.restart_losses)
        return (s.simulate(driver_number, other, laps=n, keep_laps=False).total_time
                - s.simulate(driver_number, base, laps=n, keep_laps=False).total_time)

    def moved(m_or_pl_for, se: float) -> float:
        changes = [abs(delta_with(*m_or_pl_for(sign * se)) - delta) for sign in (1.0, -1.0)]
        return max(changes)

    sens: list[Sensitivity] = []
    used = set(base.compounds) | set(other.compounds)
    for c in [c for c in DRY_COMPOUNDS if c in model.compounds and c in used]:
        fit = model.compounds[c]
        if fit.deg_stderr > 0:
            def deg(step, c=c, fit=fit):
                f = replace(fit, deg_per_lap=fit.deg_per_lap + step)
                return replace(model, compounds={**model.compounds, c: f}), sim.pit_loss
            if fit.curved and fit.deg2_stderr > 0:
                def deg2(step, c=c, fit=fit):
                    f = replace(fit, deg2=fit.deg2 + step)
                    return replace(model, compounds={**model.compounds, c: f}), sim.pit_loss
                # Signed changes for one stderr up (the delta is linear in each).
                up_deg = delta_with(*deg(fit.deg_stderr)) - delta
                up_deg2 = delta_with(*deg2(fit.deg2_stderr)) - delta
                r = fit.deg_deg2_corr
                change = math.sqrt(max(up_deg ** 2 + up_deg2 ** 2 + 2 * r * up_deg * up_deg2,
                                       0.0))
                sens.append(Sensitivity(f"{c} degradation (curved)",
                                        f"{fit.deg_stderr:.3f} s/lap, {fit.deg2_stderr:.5f} "
                                        f"s/lap^2, r {r:+.2f}", change))
            else:
                sens.append(Sensitivity(f"{c} degradation", f"{fit.deg_stderr:.3f} s/lap",
                                        moved(deg, fit.deg_stderr)))
        if c != model.reference and fit.offset_stderr > 0:
            def off(step, c=c, fit=fit):
                f = replace(fit, offset=fit.offset + step)
                return replace(model, compounds={**model.compounds, c: f}), sim.pit_loss
            sens.append(Sensitivity(f"{c} pace vs {model.reference}",
                                    f"{fit.offset_stderr:.3f} s", moved(off, fit.offset_stderr)))
    pl = sim.pit_loss
    if pl.total_stderr > 0:
        def pit(step):
            return model, _with_pit_total(pl, pl.total + step)
        sens.append(Sensitivity("Pit loss", f"{pl.total_stderr:.2f} s per stop",
                                moved(pit, pl.total_stderr)))
    stderr = math.sqrt(sum(s.change ** 2 for s in sens))
    return Comparison(driver_number, n, b, o, delta, stderr, sens)


# --------------------------------------------------------------------------
# One driver's comparison, ready to print or draw
# --------------------------------------------------------------------------

@dataclass
class LapRow:
    lap: int
    real: float | None          # real lap time
    neutral: bool               # safety car / VSC / red flag or restart lap
    base_tyre: str              # real strategy's compound and tyre age
    base_age: int
    base_time: float | None     # simulated; None when the real strategy is not simulated
    base_kind: str
    your_tyre: str
    your_age: int
    your_time: float
    your_kind: str
    gap: float | None           # yours minus the real strategy so far (see Report)


@dataclass
class Position:
    """Finishing position from lap-time sums alone (no racing)."""

    real: int
    new: int
    group: int                       # drivers on the same lap count, incl. this one
    ahead: tuple[str, float] | None  # (acronym, seconds) of the car just ahead
    behind: tuple[str, float] | None


@dataclass
class Report:
    race_name: str
    driver_number: int
    acronym: str
    full_name: str
    laps: int
    race_laps: int
    real_total: float | None
    real: Strategy | None            # as raced; may hold an unfitted compound
    yours: Strategy
    your_result: SimResult
    comparison: Comparison | None    # None when the real strategy cannot be simulated
    fallback: str | None             # why the real strategy is not simulated
    replay_median: float | None      # in-sample replay median abs error (fallback only)
    pit_loss: PitLoss
    rows: list[LapRow]
    position: Position | None
    notes: list[str] = field(default_factory=list)
    model_warnings: list[str] = field(default_factory=list)
    weather_adjusted: bool = False   # the user's track temperature what-if is in use
    first_lap: int = 1               # totals run from this lap (the restart lap if lap 1
                                     # was neutralised)

    @property
    def delta(self) -> float | None:
        """Yours minus the simulated real strategy; in fallback mode yours
        (simulated) minus the real race."""
        if self.comparison is not None:
            return self.comparison.delta
        if self.real_total is None:
            return None
        return self.your_result.total_time - self.real_total

    @property
    def delta_stderr(self) -> float | None:
        return self.comparison.delta_stderr if self.comparison else None


def _position(race: Race, driver_number: int, laps: int, real_total: float,
              new_total: float, start=None) -> Position | None:
    """Rank by laps completed, then by lap-time sum, among classified drivers.

    Sums run from the race start lap (``sim.race_start``). After a rolling
    restart each total also gets the driver's place in the queue at the
    restart (``sim.span_offset``), so everyone is timed from the same moment.
    """
    first = 1 if start is None else start.lap
    own = span_offset(race, driver_number, start)
    real_total, new_total = real_total + own, new_total + own
    more, group = 0, []
    for r in race.session_result:
        d = r.get("driver_number")
        if d is None or d == driver_number or _not_classified(race, d):
            continue
        n = completed_laps(race, d)
        if n > laps:
            more += 1
        elif n == laps:
            times = span_lap_times(race, d, start)
            if all(k in times for k in range(first, laps + 1)):
                group.append((sum(times[k] for k in range(first, laps + 1))
                              + span_offset(race, d, start), _who(race, d)))
    if not group and not more:
        return None
    group.sort()

    def rank(total: float) -> int:
        return more + 1 + sum(1 for t, _ in group if t < total)

    ahead = [(who, new_total - t) for t, who in group if t <= new_total]
    behind = [(who, t - new_total) for t, who in group if t > new_total]
    return Position(rank(real_total), rank(new_total), len(group) + 1,
                    ahead[-1] if ahead else None, behind[0] if behind else None)


def build_report(race: Race, model: TyreModel, driver: str | int, strategy_text: str,
                 sim: Simulator | None = None) -> Report:
    """Everything the command prints. Raises LookupError or ValueError with a
    plain message for a driver or strategy that cannot be compared."""
    d = driver if isinstance(driver, int) else find_driver(race, str(driver))
    who = _who(race, d)
    laps = completed_laps(race, d)
    reason = _not_classified(race, d)
    if reason:
        raise ValueError(f"{who} {reason} ({laps} lap{'s' if laps != 1 else ''} completed). "
                         "A strategy comparison needs "
                         "a classified finisher, so their race can be replayed to the flag.")
    if d not in model.driver_pace:
        raise ValueError(f"{who} has no fitted pace in the {model.race_name} tyre model (it "
                         f"needs at least {MIN_DRIVER_LAPS} clean laps from a driver), so their "
                         "race cannot be simulated.")
    notes: list[str] = []
    sim = sim or Simulator(race, model)
    start = sim.start
    yours = parse_strategy(strategy_text, laps=laps, fitted=model.compounds,
                           first_lap=start.lap)

    fallback = None
    try:
        real = real_strategy(race, d, laps, notes, start)
    except ValueError as error:
        real, fallback = None, f"the real strategy cannot be read from the data ({error})"
    if real is not None:
        missing = [c for c in real.compounds if c not in model.compounds]
        if missing:
            fitted = ", ".join(model.compounds)
            fallback = (f"the real strategy ({real.label()}) uses {missing[0]}, which the tyre "
                        f"model did not fit for {model.race_name} (fitted: {fitted})")

    if start.restarted:
        why = (" Tyre changes during the red flag were free." if start.kind == STANDING_RESTART
               else "")
        notes.append(f"Lap 1 was neutralised ({start.cause}), so both strategies and every "
                     f"total run from the restart on lap {start.lap} ({start.kind}). Your first "
                     f"compound is the tyre at the restart.{why}")
    # Your first set has the real first set's age if it is the same compound
    # (the car starts on the tyres it qualified on, or had at the restart);
    # later sets are new.
    if real is not None and real.compounds[0] == yours.compounds[0] and real.start_ages[0]:
        ages = (real.start_ages[0],) + (0,) * (len(yours.compounds) - 1)
        yours = Strategy(yours.compounds, yours.pit_laps, ages)
        at = "" if not start.restarted else f" on lap {start.lap}"
        notes.append(f"Your first {yours.compounds[0]} set is {ages[0]} "
                     f"lap{'s' if ages[0] != 1 else ''} old{at}, like the "
                     "real one; your later sets are new.")
    if real is not None and any(real.start_ages[1:]):
        used = ", ".join(f"{c} {a} lap{'s' if a != 1 else ''} old"
                         for c, a in zip(real.compounds[1:],
                                                              real.start_ages[1:]) if a)
        notes.append(f"The real strategy fitted used tyres at a stop ({used}); yours fits new "
                     "ones.")
    neutral = neutral_laps(race, d)
    free = sim.free_laps(d)
    if real is not None:
        for pit in real.pit_laps:
            if pit in free:
                notes.append(f"The real stop on lap {pit} was a tyre change during the red flag: "
                             "free, as it is for yours if you stop on that lap.")
            elif pit in neutral or pit + 1 in neutral:
                notes.append(f"The real stop on lap {pit} came under (or next to) a safety car "
                             "or VSC, where a stop costs less; the simulation charges a full "
                             "green-flag stop.")
    if not yours.uses_two_dry_compounds():
        notes.append(f"WARNING: your strategy uses only {', '.join(sorted(set(yours.compounds)))}"
                     ". F1 rules require two different dry compounds in a dry race; "
                     "simulated anyway.")
    if real is not None and yours == real:
        notes.append("Your strategy is the same as the real one.")
    if laps < race.total_laps:
        notes.append(f"{who} completed {laps} of {race.total_laps} laps; every total here "
                     f"covers those {laps} laps.")
    if sim.pit_loss.stops_used < 10:
        notes.append(f"The pit loss rests on only {sim.pit_loss.stops_used} green-flag "
                     "stops, so it is rough.")

    times = span_lap_times(race, d, start)
    missing_laps = [n for n in range(start.lap, laps + 1) if n not in times]
    real_total = None if missing_laps else sum(times[n] for n in range(start.lap, laps + 1))
    if missing_laps:
        notes.append(f"No real lap time for lap(s) {missing_laps[:5]}; the real total is "
                     "unknown.")

    comparison = None
    replay_median = None
    if fallback is None:
        comparison = compare_strategies(sim, d, real, yours, laps)
        your_result = comparison.other
        base_laps = comparison.base.laps
    else:
        your_result = sim.simulate(d, yours, laps=laps)
        base_laps = None
        if real_total is None:
            raise ValueError(f"{fallback}, and {who} has no real time for lap(s) "
                             f"{missing_laps[:5]}, so there is nothing to compare with.")
        rep = replay(race, model, sim)
        if rep.rows:
            replay_median = rep.stats()["median_abs"]

    real_tyres: dict[int, tuple[str, int]] = {}
    if real is not None:
        for compound, first, last, age0 in real.stints(laps, start.lap):
            for n in range(first, last + 1):
                real_tyres[n] = (compound, age0 + n - first)
    rows: list[LapRow] = []
    gap: float | None = 0.0
    for k, mine in enumerate(your_result.laps):
        n = mine.lap_number
        t = times.get(n)
        if base_laps is not None:
            b = base_laps[k]
            base = (b.compound, b.tyre_age, b.lap_time, "" if b.kind == "normal" else b.kind)
            gap = gap + mine.lap_time - b.lap_time
        else:
            tyre, age = real_tyres.get(n, ("?", 0))
            base = (tyre, age, None, "")
            gap = None if gap is None or t is None else gap + mine.lap_time - t
        rows.append(LapRow(n, t, n in neutral, *base, mine.compound, mine.tyre_age,
                           mine.lap_time, "" if mine.kind == "normal" else mine.kind, gap))

    position = None
    if comparison is not None and real_total is not None:
        position = _position(race, d, laps, real_total, real_total + comparison.delta, start)

    info = race.driver(d) or {}
    return Report(model.race_name, d, who, str(info.get("full_name") or ""), laps,
                  race.total_laps, real_total, real, yours, your_result, comparison, fallback,
                  replay_median, sim.pit_loss, rows, position, notes, list(model.warnings),
                  model.adjusted, start.lap)


# --------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------

CLEAN_AIR = "Clean-air pace only: no traffic, overtaking, blue flags or safety cars."
SAME_MODEL = ("Both strategies run on the same model, so its shared errors cancel in the "
              "difference.")


def clean_air(rep: Report) -> str:
    return CLEAN_AIR + (" " + SAME_MODEL if rep.comparison is not None else "")
NOT_COVERED = ("It does not cover traffic, safety cars, a slow or fast stop, or the model's "
               "shape being wrong (e.g. tyres that fall away sharply late in a stint).")


def _wrap(text: str, width: int = 92, indent: str = "") -> list[str]:
    words, lines, line = text.split(), [], indent
    for w in words:
        if len(line) + len(w) + 1 > width and line.strip():
            lines.append(line.rstrip())
            line = indent
        line += w + " "
    if line.strip():
        lines.append(line.rstrip())
    return lines


def _vs_real(rep: Report, yours: bool) -> tuple[float, float, int] | None:
    """(simulated minus real over all laps, the same over green laps, number
    of safety car / VSC laps), or None if a real lap time is missing."""
    total = green = 0.0
    neutral = 0
    for r in rep.rows:
        sim = r.your_time if yours else r.base_time
        if r.real is None or sim is None:
            return None
        total += sim - r.real
        if r.neutral:
            neutral += 1
        else:
            green += sim - r.real
    return total, green, neutral


def model_vs_reality(rep: Report) -> str | None:
    """How far the simulated real strategy is from the real race."""
    if rep.comparison is None:
        return None
    split = _vs_real(rep, yours=False)
    if split is None:
        return None
    total, green, neutral = split
    text = (f"Model vs reality for {rep.acronym}: simulated real strategy minus real race = "
            f"{total:+.2f} s")
    if neutral:
        text += (f"; {green:+.2f} s of it on green laps, the rest on {neutral} safety car / VSC "
                 "laps, which the simulation does not have")
    if rep.weather_adjusted:
        text += ("; the simulation has your track temperature what-if and the real race did "
                 "not, so this is not a check of the model")
    return text + "."


def fallback_text(rep: Report) -> list[str]:
    """Why the real strategy is not simulated, and how to read the delta."""
    if not rep.fallback:
        return []
    out = [f"Why: {rep.fallback}, so it cannot be simulated. Your simulated strategy is "
           "compared with the real race instead, so the model's own error does not cancel "
           "and there is no finishing position on time alone."]
    split = _vs_real(rep, yours=True)
    if split and split[2]:
        out.append(f"Of the difference, {split[0] - split[1]:+.1f} s comes from the {split[2]} "
                   "safety car / VSC laps, which the simulation does not have.")
    if rep.replay_median is not None:
        out.append(f"For scale: simulating the real strategies the model can handle at this "
                   f"race is off by a median of {rep.replay_median:.1f} s per driver "
                   "(in-sample).")
    return out


def position_text(rep: Report) -> str | None:
    p = rep.position
    if p is None:
        return None
    if p.group == 1:
        return (f"On time alone: P{p.real} -> P{p.new} (no other classified driver completed "
                f"{rep.laps} laps).")
    near = []
    if p.ahead:
        near.append(f"{p.ahead[1]:.1f} s behind {p.ahead[0]}")
    if p.behind:
        near.append(f"{p.behind[1]:.1f} s ahead of {p.behind[0]}")
    return (f"On time alone: P{p.real} -> P{p.new}" + (f" ({', '.join(near)})" if near else "")
            + f". A rough guide from the lap-time sums of the {p.group} classified drivers on "
            f"{rep.laps} laps: cars do not pass each other for free.")


def verdict(rep: Report) -> str:
    delta, se = rep.delta, rep.delta_stderr
    if delta is None:
        return "No comparison: the real total is unknown."
    word = "slower" if delta > 0 else "faster"
    size = f"{abs(delta):.1f} s {word}" if abs(delta) >= 0.05 else "0.0 s different"
    if rep.comparison is None:
        return (f"Your strategy (simulated) vs the real race: {size}. Not like for like, so no "
                "+- range.")
    if rep.real == rep.yours:
        return f"Your strategy: the same as the real one (delta {delta:+.1f} s)."
    text = f"Your strategy: {size} than the real one (+- {se:.1f} s)"
    return text + (": too close to call." if rep.comparison.too_close_to_call else ".")


def format_report(rep: Report, summary: bool = False) -> str:
    pl = rep.pit_loss
    name = _ascii(rep.full_name)
    lines = [f"Compare strategies: {rep.acronym} {name} (#{rep.driver_number}), {rep.race_name}, "
             f"{rep.laps} laps"]
    lines += _wrap(clean_air(rep))
    lines.append("")
    real_label = rep.real.label() if rep.real else "(unknown)"
    width = max(len(real_label), len(rep.yours.label()), 8)
    lines.append(f"{'':<18}{'Strategy':<{width}}  Stops  Pit loss s    Total s")
    real_total = f"{rep.real_total:9.2f}" if rep.real_total is not None else "        -"
    real_stops = len(rep.real.pit_laps) if rep.real else 0
    lines.append(f"{'Real race':<18}{real_label:<{width}}  {real_stops:>5}  {'-':>10}  "
                 f"{real_total}")
    if rep.comparison is not None:
        base = rep.comparison.base
        lines.append(f"{'Real, simulated':<18}{real_label:<{width}}  {real_stops:>5}  "
                     f"{real_stops * pl.total:>10.2f}  {base.total_time:9.2f}")
    mine = len(rep.yours.pit_laps)
    lines.append(f"{'Yours, simulated':<18}{rep.yours.label():<{width}}  {mine:>5}  "
                 f"{mine * pl.total:>10.2f}  {rep.your_result.total_time:9.2f}")
    lines.append("Real race = the sum of the driver's real lap times"
                 + ("." if rep.first_lap == 1 else f", from the restart on lap {rep.first_lap}."))
    if model_vs_reality(rep):
        lines += _wrap(model_vs_reality(rep))
    lines.append(f"Pit loss {pl.total:.2f} s per stop (median of {pl.stops_used} green-flag "
                 f"stops; one stop varies by about {pl.spread:.1f} s).")

    lines += ["", verdict(rep)]
    for text in fallback_text(rep) + [position_text(rep) or ""]:
        lines += _wrap(text)
    c = rep.comparison
    if c is not None and rep.real != rep.yours:
        lines += [""] + _wrap("The +- moves each uncertain input by one standard error, one at "
                              "a time, and adds the changes in quadrature:")
        name_w = max([22] + [len(s.name) for s in c.sensitivity])
        step_w = max([18] + [len(s.step) for s in c.sensitivity])
        for s in c.sensitivity:
            extra = ("  (same number of stops)" if s.name == "Pit loss"
                     and len(rep.real.pit_laps) == len(rep.yours.pit_laps) else "")
            lines.append(f"  {s.name:<{name_w}} +- {s.step:<{step_w}} {s.change:5.2f} s{extra}")
        lines += _wrap("Driver pace, race progress and start loss are the same in both, so "
                       "they cancel. " + NOT_COVERED)
    if rep.notes:
        lines += ["", "Notes:"]
        for note in rep.notes:
            lines += _wrap(_ascii(note), indent="  ")
    if rep.model_warnings:
        lines += ["", "Tyre model warnings:"]
        for w in rep.model_warnings:
            lines += _wrap(_ascii(w), indent="  ")

    # Stint tables
    for title, strategy, use_sim in (
            ("Real strategy, simulated" if c else "Real strategy, real laps", rep.real, bool(c)),
            ("Your strategy, simulated", rep.yours, True)):
        if strategy is None:
            continue
        lines += ["", f"{title}: {strategy.label()}", "  Tyre          Laps    Count     Time s"]
        for compound, first, last, _ in strategy.stints(rep.laps, rep.first_lap):
            part = [r for r in rep.rows if first <= r.lap <= last]
            if strategy is rep.yours:
                values = [r.your_time for r in part]
            elif use_sim:
                values = [r.base_time for r in part]
            else:
                values = [r.real for r in part]
            total = (f"{sum(values):9.2f}" if all(v is not None for v in values)
                     else "        -")
            lines.append(f"  {compound:<12}  {f'{first}-{last}':<7} {last - first + 1:>5}  "
                         f"{total}")
    start_text = ("the start loss on lap 1" if rep.first_lap == 1 else
                  f"the restart loss on lap {rep.first_lap}")
    lines.append(f"  Times include {start_text} and the pit loss on in- and out-laps.")

    if not summary:
        base_head = "Real strategy, sim" if c else "Real strategy (tyres)"
        gap_head = "Gap s" if c else "Gap s*"
        sub = f"{'Tyre':<6} {'Age':>4}  {'Lap s':>8} {'':<8}"
        lines += ["",
                  f"{'Lap':>3}  {'Real s':>8}{'':<6}{base_head:<30}{'Your strategy, sim':<30}"
                  f"{gap_head:>7}",
                  f"{'':<19}{sub}{sub}"]
        for r in rep.rows:
            real = f"{r.real:8.3f}" if r.real is not None else "       -"
            flag = " SC" if r.neutral else "   "
            base_t = f"{r.base_time:8.3f}" if r.base_time is not None else "       -"
            gap = f"{r.gap:+7.2f}" if r.gap is not None else "      -"
            lines.append(f"{r.lap:>3}  {real}{flag}   {r.base_tyre[:6]:<6} {r.base_age:>4}  "
                         f"{base_t} {r.base_kind:<8}{r.your_tyre[:6]:<6} {r.your_age:>4}  "
                         f"{r.your_time:8.3f} {r.your_kind:<8}{gap}")
        lines.append("SC = safety car, VSC or red flag lap, or the restart lap after one.")
        if c:
            lines.append("Gap = your strategy minus the real strategy, both simulated, so far "
                         "(+ = yours behind).")
        else:
            lines.append("Gap* = your simulated strategy minus the real lap times, so far "
                         "(+ = yours behind).")
    return "\n".join(line.rstrip() for line in lines)


# --------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------

def _esc(value) -> str:
    return html.escape(str(value), quote=True)


def _nice_step(span: float, count: int) -> float:
    raw = span / max(count, 1)
    if raw <= 0:
        return 1.0
    power = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if m * power >= raw:
            return m * power
    return 10 * power


def _ticks(lo: float, hi: float, count: int) -> list[float]:
    step = _nice_step(hi - lo, count)
    first = math.ceil(lo / step - 1e-9) * step
    out, v = [], first
    while v <= hi + 1e-9:
        out.append(round(v, 6))
        v += step
    return out


def _fmt(v: float) -> str:
    return f"{v:.0f}" if abs(v - round(v)) < 1e-6 else f"{v:g}"


class _Frame:
    """Maps laps and values into one chart's plot area."""

    def __init__(self, w: int, h: int, laps: int, lo: float, hi: float, narrow: bool,
                 top: int = 14):
        self.w, self.h = w, h
        self.left = 52 if narrow else 64
        self.right = w - 14
        self.top = top
        self.bottom = h - 46
        self.laps, self.lo, self.hi = laps, lo, hi
        self.narrow = narrow

    def x(self, lap: float) -> float:
        span = max(self.laps - 1, 1)
        return self.left + (lap - 1) / span * (self.right - self.left)

    def y(self, v: float) -> float:
        return self.bottom - (v - self.lo) / (self.hi - self.lo) * (self.bottom - self.top)

    def axes(self, y_label: str, y_ticks: list[float]) -> list[str]:
        out = []
        for t in y_ticks:
            y = self.y(t)
            out.append(f'<line class="grid" x1="{self.left}" x2="{self.right}" y1="{y:.1f}" '
                       f'y2="{y:.1f}"/>')
            out.append(f'<text class="tick" x="{self.left - 6}" y="{y + 4:.1f}" '
                       f'text-anchor="end">{_fmt(t)}</text>')
        step = 10 if self.narrow or self.laps > 40 else 5
        laps = [1] + list(range(step, self.laps + 1, step))
        if self.laps - laps[-1] >= step / 2:
            laps.append(self.laps)
        for lap in laps:
            x = self.x(lap)
            out.append(f'<line class="axis" x1="{x:.1f}" x2="{x:.1f}" y1="{self.bottom}" '
                       f'y2="{self.bottom + 5}"/>')
            out.append(f'<text class="tick" x="{x:.1f}" y="{self.bottom + 18}" '
                       f'text-anchor="middle">{lap}</text>')
        out.append(f'<line class="axis" x1="{self.left}" x2="{self.right}" y1="{self.bottom}" '
                   f'y2="{self.bottom}"/>')
        out.append(f'<text class="label" x="{(self.left + self.right) / 2:.1f}" '
                   f'y="{self.h - 8}" text-anchor="middle">Lap</text>')
        cy = (self.top + self.bottom) / 2
        out.append(f'<text class="label" x="14" y="{cy:.1f}" text-anchor="middle" '
                   f'transform="rotate(-90 14 {cy:.1f})">{_esc(y_label)}</text>')
        return out


def _polylines(points: list[tuple[float, float]], cls: str) -> list[str]:
    """One polyline per run of points (None breaks the line)."""
    out, run = [], []
    for p in points + [None]:
        if p is None:
            if len(run) > 1:
                pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in run)
                out.append(f'<polyline class="{cls}" points="{pts}"/>')
            run = []
        else:
            run.append(p)
    return out


def _svg_open(w: int, h: int, cls: str, title: str) -> str:
    return (f'<svg class="{cls}" viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="{_esc(title)}">')


def _gap_chart(rep: Report, w: int, h: int, narrow: bool) -> str:
    pts = [(r.lap, r.gap) for r in rep.rows if r.gap is not None]
    values = [g for _, g in pts] + [0.0]
    lo, hi = min(values), max(values)
    pad = max((hi - lo) * 0.08, 0.5)
    ticks = _ticks(lo - pad, hi + pad, 4 if narrow else 6)
    lo, hi = min(ticks[0], lo - pad), max(ticks[-1], hi + pad)
    f = _Frame(w, h, rep.laps, lo, hi, narrow)
    label = "Gap, s (+ = yours behind)"
    out = [_svg_open(w, h, "chart " + ("narrow" if narrow else "wide"),
                     "Running gap by lap, your strategy minus the real one")]
    out += f.axes(label, ticks)
    out.append(f'<line class="zero" x1="{f.left}" x2="{f.right}" y1="{f.y(0):.1f}" '
               f'y2="{f.y(0):.1f}"/>')
    # Pit stops: dashed verticals, triangles under the axis.
    for strategy, cls in ((rep.real, "s1"), (rep.yours, "s2")):
        if strategy is None:
            continue
        for pit in strategy.pit_laps:
            x = f.x(pit)
            who = "Real strategy" if cls == "s1" else "Your strategy"
            out.append(f'<line class="pit {cls}" x1="{x:.1f}" x2="{x:.1f}" y1="{f.top}" '
                       f'y2="{f.bottom}"/>')
            yb = f.bottom - 2 if cls == "s1" else f.top + 2
            tri = (f"{x - 5:.1f},{yb:.1f} {x + 5:.1f},{yb:.1f} "
                   f"{x:.1f},{yb + (-8 if cls == 's1' else 8):.1f}")
            out.append(f'<polygon class="fill-{cls}" points="{tri}"><title>{who}: pit on lap '
                       f'{pit}</title></polygon>')
    xy = [(f.x(lap), f.y(g)) for lap, g in pts]
    out += _polylines(xy, "line gapline")
    for (lap, g), (x, y) in zip(pts, xy):
        out.append(f'<circle class="hit" cx="{x:.1f}" cy="{y:.1f}" r="4"><title>Lap {lap}: '
                   f'{g:+.2f} s</title></circle>')
    out.append("</svg>")
    return "".join(out)


def _quantile(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def _lap_chart(rep: Report, w: int, h: int, narrow: bool) -> str:
    core = [r.your_time for r in rep.rows if not r.your_kind]
    core += [r.base_time for r in rep.rows if r.base_time is not None and not r.base_kind]
    real_pits = set()
    if rep.real:
        for p in rep.real.pit_laps:
            real_pits.update({p, p + 1})
    real_ok = [r.real for r in rep.rows if r.real is not None and not r.neutral
               and r.lap != 1 and r.lap not in real_pits]
    hi_core = max(core + ([_quantile(real_ok, 0.95)] if real_ok else []))
    lo_core = min(core + real_ok)
    ticks = _ticks(lo_core - 0.3, hi_core + 0.3, 4 if narrow else 6)
    lo, hi = min(ticks[0], lo_core - 0.3), max(ticks[-1], hi_core + 0.3)
    # Laps off the top of the scale get a triangle in one of three rows above
    # the plot (real, real strategy, yours), so markers on one lap never overlap.
    f = _Frame(w, h, rep.laps, lo, hi, narrow, top=44)
    rows_y = {"s0": 6, "s1": 18, "s2": 30}
    out = [_svg_open(w, h, "chart " + ("narrow" if narrow else "wide"),
                     "Lap times: real laps and both simulated strategies")]
    out += f.axes("Lap time, s", ticks)

    def series(values: list[tuple[int, float | None]]) -> list:
        return [None if v is None or v > hi else (f.x(lap), f.y(v)) for lap, v in values]

    def off_scale(lap: int, v: float, cls: str, label: str) -> str:
        x, y = f.x(lap), rows_y[cls]
        return (f'<polygon class="fill-{cls}" points="{x - 4:.1f},{y + 8:.1f} {x + 4:.1f},'
                f'{y + 8:.1f} {x:.1f},{y:.1f}"><title>{_esc(label)} lap {lap}: {v:.3f} s '
                f'(off the top of the chart)</title></polygon>')

    if rep.comparison is not None:
        out += _polylines(series([(r.lap, r.base_time) for r in rep.rows]), "line s1")
    out += _polylines(series([(r.lap, r.your_time) for r in rep.rows]), "line s2")
    for r in rep.rows:
        if r.real is None:
            continue
        if r.real > hi:
            out.append(off_scale(r.lap, r.real, "s0", "Real"))
        else:
            sc = " (safety car / VSC)" if r.neutral else ""
            out.append(f'<circle class="dot" cx="{f.x(r.lap):.1f}" cy="{f.y(r.real):.1f}" '
                       f'r="3"><title>Real lap {r.lap}: {r.real:.3f} s{sc}</title></circle>')
    for r in rep.rows:
        if rep.comparison is not None and r.base_time is not None and r.base_time > hi:
            out.append(off_scale(r.lap, r.base_time, "s1", "Real strategy, simulated,"))
        if r.your_time > hi:
            out.append(off_scale(r.lap, r.your_time, "s2", "Your strategy, simulated,"))
    out.append("</svg>")
    return "".join(out)


_CSS = """
:root { color-scheme: light dark; --bg: #ffffff; --text: #191919; --muted: #666666;
  --grid: #e6e6e6; --axis: #9c9c9c; --s0: #8a8a8a; --s1: #257de0; --s2: #f47230; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #191919; --text: #efefef; --muted: #9c9c9c; --grid: #333333;
    --axis: #707070; --s0: #9c9c9c; --s1: #338ced; --s2: #e76624; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 16px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 920px; margin: 0 auto; padding: 16px; }
h1 { font-size: 1.35rem; margin: 0.2em 0 0.4em; }
h2 { font-size: 1.1rem; margin: 1.6em 0 0.3em; }
p { margin: 0.4em 0; }
.verdict { font-size: 1.15rem; font-weight: 600; margin: 0.8em 0; }
.muted, figcaption, .note { color: var(--muted); font-size: 0.9rem; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 0.92rem; }
th, td { padding: 4px 10px 4px 0; text-align: left; border-bottom: 1px solid var(--grid);
  white-space: nowrap; }
td.n, th.n { text-align: right; }
figure { margin: 0.6em 0 0; }
svg.chart { width: 100%; height: auto; display: block; }
svg .grid { stroke: var(--grid); stroke-width: 1; }
svg .axis { stroke: var(--axis); stroke-width: 1; }
svg .zero { stroke: var(--axis); stroke-width: 1.5; }
svg .tick { fill: var(--muted); font-size: 12px; }
svg .label { fill: var(--text); font-size: 13px; }
svg.narrow .tick { font-size: 14px; } svg.narrow .label { font-size: 15px; }
svg .line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
svg .line.s1 { stroke: var(--s1); }
svg .line.s2 { stroke: var(--s2); stroke-dasharray: 7 4; }
svg .gapline { stroke: var(--text); }
svg .pit { stroke-width: 1.5; stroke-dasharray: 4 4; opacity: 0.8; }
svg .pit.s1 { stroke: var(--s1); } svg .pit.s2 { stroke: var(--s2); }
svg .fill-s0 { fill: var(--s0); } svg .fill-s1 { fill: var(--s1); }
svg .fill-s2 { fill: var(--s2); }
svg .dot { fill: var(--s0); stroke: var(--bg); stroke-width: 1; }
svg .hit { fill: transparent; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 18px; margin: 0.5em 0 0.2em;
  font-size: 0.9rem; }
.key { display: inline-block; width: 18px; height: 0; vertical-align: middle;
  margin-right: 6px; border-top: 2px solid; }
.key.dot { width: 9px; height: 9px; border: 0; border-radius: 50%; background: var(--s0); }
.key.s1 { border-color: var(--s1); } .key.s2 { border-color: var(--s2); }
.key.s2.dash { border-top-style: dashed; }
.key.text { border-color: var(--text); }
.key.pit { border-top-style: dashed; }
svg.narrow { display: none; }
@media (max-width: 600px) { svg.wide { display: none; } svg.narrow { display: block; }
  main { padding: 12px; } }
"""


def render_html(rep: Report) -> str:
    """One self-contained HTML page: no scripts, no external files or links."""
    c = rep.comparison
    title = f"{rep.acronym} at {rep.race_name}: {rep.yours.label()}"
    real_label = rep.real.label() if rep.real else "(unknown)"
    pl = rep.pit_loss
    rows = []
    real_stops = len(rep.real.pit_laps) if rep.real else 0
    rows.append(("Real race", real_label, real_stops, None,
                 rep.real_total))
    if c:
        rows.append(("Real, simulated", real_label, real_stops,
                     real_stops * pl.total, c.base.total_time))
    mine = len(rep.yours.pit_laps)
    rows.append(("Yours, simulated", rep.yours.label(), mine, mine * pl.total,
                 rep.your_result.total_time))

    def num(v, fmt="{:.2f}"):
        return "-" if v is None else fmt.format(v)

    p = []
    p.append("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
             "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
             f"<title>{_esc(title)}</title>\n<style>{_CSS}</style>\n</head>\n<body>\n<main>\n")
    p.append(f"<h1>{_esc(rep.acronym)} {_esc(rep.full_name)} (#{rep.driver_number}), "
             f"{_esc(rep.race_name)}</h1>\n")
    p.append(f"<p class=\"muted\">Your strategy <b>{_esc(rep.yours.label())}</b> against the "
             f"real one, <b>{_esc(real_label)}</b>, over the {rep.laps} laps "
             f"{_esc(rep.acronym)} completed.</p>\n")
    p.append(f"<p class=\"verdict\">{_esc(verdict(rep))}</p>\n")
    for text in fallback_text(rep):
        p.append(f"<p>{_esc(text)}</p>\n")
    p.append(f"<p class=\"note\">{_esc(clean_air(rep))}</p>\n")
    p.append("<div class=\"scroll\"><table>\n<tr><th></th><th>Strategy</th>"
             "<th class=\"n\">Stops</th><th class=\"n\">Pit loss, s</th>"
             "<th class=\"n\">Total, s</th></tr>\n")
    for name, label, stops, pit, total in rows:
        p.append(f"<tr><td>{_esc(name)}</td><td>{_esc(label)}</td><td class=\"n\">{stops}</td>"
                 f"<td class=\"n\">{num(pit)}</td><td class=\"n\">{num(total)}</td></tr>\n")
    p.append("</table></div>\n")
    p.append("<p class=\"note\">Real race: the sum of the real lap times.</p>\n")
    p.append(f"<p class=\"note\">Pit loss {pl.total:.2f} s per stop: the median of "
             f"{pl.stops_used} green-flag stops at this race (one stop varies by about "
             f"{pl.spread:.1f} s).</p>\n")
    if model_vs_reality(rep):
        p.append(f"<p class=\"note\">{_esc(model_vs_reality(rep))}</p>\n")
    if position_text(rep):
        p.append(f"<p>{_esc(position_text(rep))}</p>\n")

    gap_caption = ("Your strategy minus the real strategy, both simulated, added up lap by "
                   "lap. Above zero: yours is behind." if c else
                   "Your simulated strategy minus the real lap times, added up lap by lap. "
                   "Above zero: yours is behind.")
    p.append("<h2>Running gap</h2>\n<div class=\"legend\">"
             "<span><i class=\"key text\"></i>Gap</span>")
    if rep.real:
        p.append("<span><i class=\"key s1 pit\"></i>Real strategy pit stop (triangle at the "
                 "bottom)</span>")
    p.append("<span><i class=\"key s2 pit\"></i>Your pit stop (triangle at the top)</span>"
             "</div>\n<figure>")
    p.append(_gap_chart(rep, 800, 340, False))
    p.append(_gap_chart(rep, 420, 320, True))
    p.append(f"<figcaption>{_esc(gap_caption)}</figcaption></figure>\n")

    p.append("<h2>Lap times</h2>\n<div class=\"legend\">"
             "<span><i class=\"key dot\"></i>Real lap</span>")
    if c:
        p.append("<span><i class=\"key s1\"></i>Real strategy, simulated</span>")
    p.append("<span><i class=\"key s2 dash\"></i>Your strategy, simulated</span></div>\n"
             "<figure>")
    p.append(_lap_chart(rep, 800, 360, False))
    p.append(_lap_chart(rep, 420, 340, True))
    p.append("<figcaption>Lap 1, pit in- and out-laps and safety car laps are much slower; "
             "they are drawn as small triangles above the chart (top row real, then real "
             "strategy, then yours). Hover a point for its value.</figcaption></figure>\n")

    if c and rep.real != rep.yours:
        p.append("<h2>What the &plusmn; covers</h2>\n<p>Each uncertain input is moved by one "
                 "standard error (std. error), one at a time, and the changes in the final gap are "
                 "added in quadrature.</p>\n"
                 "<div class=\"scroll\"><table>\n<tr><th>Input</th><th>Std. error</th>"
                 "<th class=\"n\">Change, s</th></tr>\n")
        for s in c.sensitivity:
            p.append(f"<tr><td>{_esc(s.name)}</td><td>&plusmn; {_esc(s.step)}</td>"
                     f"<td class=\"n\">{s.change:.2f}</td></tr>\n")
        p.append(f"</table></div>\n<p class=\"note\">Driver pace, race progress and start loss "
                 f"are the same in both strategies, so they cancel. {_esc(NOT_COVERED)}</p>\n")
    if rep.notes or rep.model_warnings:
        p.append("<h2>Notes</h2>\n<ul>\n")
        for note in rep.notes + [f"Tyre model: {w}" for w in rep.model_warnings]:
            p.append(f"<li>{_esc(note)}</li>\n")
        p.append("</ul>\n")

    p.append("<details><summary>Lap-by-lap table</summary>\n<div class=\"scroll\"><table>\n"
             "<tr><th class=\"n\">Lap</th><th class=\"n\">Real, s</th><th>Real tyre</th>"
             "<th class=\"n\">Real strategy sim, s</th><th>Your tyre</th>"
             "<th class=\"n\">Yours sim, s</th><th class=\"n\">Gap, s</th></tr>\n")
    for r in rep.rows:
        sc = " SC" if r.neutral else ""
        p.append(f"<tr><td class=\"n\">{r.lap}</td><td class=\"n\">{num(r.real, '{:.3f}')}{sc}"
                 f"</td><td>{_esc(r.base_tyre)} {r.base_age}</td>"
                 f"<td class=\"n\">{num(r.base_time, '{:.3f}')} {_esc(r.base_kind)}</td>"
                 f"<td>{_esc(r.your_tyre)} {r.your_age}</td>"
                 f"<td class=\"n\">{r.your_time:.3f} {_esc(r.your_kind)}</td>"
                 f"<td class=\"n\">{num(r.gap, '{:+.2f}')}</td></tr>\n")
    p.append("</table></div>\n<p class=\"note\">SC: safety car, VSC or red flag lap, or the "
             "restart lap after one. Tyre: compound and tyre age in laps.</p></details>\n")
    p.append("<p class=\"note\">Unofficial fan project, not associated with Formula 1, the FIA "
             "or any team. Race data: OpenF1 (openf1.org), CC BY-NC-SA 4.0.</p>\n"
             "</main>\n</body>\n</html>\n")
    return "".join(p)


def write_html(rep: Report, path: str | Path, force: bool = False) -> Path:
    """Write ``render_html(rep)`` to ``path``. Raises FileExistsError if the
    file exists and ``force`` is False."""
    path = Path(path)
    with open(path, "w" if force else "x", encoding="utf-8", newline="\n") as handle:
        handle.write(render_html(rep))
    return path


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m f1sim.compare",
        description="Compare your tyre strategy with the one a driver really ran.",
        epilog="Example: python -m f1sim.compare 2024 Monza LEC \"M 20 H\"")
    parser.add_argument("year", type=int)
    parser.add_argument("place", help="race location, country or circuit (quote if spaces)")
    parser.add_argument("driver", help="name acronym (LEC) or car number (16)")
    parser.add_argument("strategy", nargs="+",
                        help="compounds and pit laps in order, e.g. \"M 20 H\" or \"m-15-h-35-m\"")
    parser.add_argument("--summary", action="store_true", help="leave out the lap-by-lap table")
    parser.add_argument("--html", metavar="PATH", help="also write a page with charts here")
    parser.add_argument("--force", action="store_true", help="let --html overwrite a file")
    add_temperature_args(parser)
    try:
        args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit as stop:
        return int(stop.code or 0)

    if args.html and Path(args.html).exists() and not args.force:
        print(f"{_ascii(args.html)} already exists; add --force to overwrite it.")
        return 1
    try:
        race = load_race(args.year, args.place)
        model, weather_notes = apply_temperature_args(race, fit_tyre_model(race), args)
        for line in weather_notes:
            print(_ascii(line) + "\n")
        rep = build_report(race, model, args.driver, " ".join(args.strategy))
        print(format_report(rep, summary=args.summary))
        if args.html:
            written = write_html(rep, args.html, force=args.force)
            print(f"\nWrote {_ascii(str(written))}")
    except FileExistsError:
        print(f"{_ascii(args.html)} already exists; add --force to overwrite it.")
        return 1
    except (LookupError, OpenF1Error, ValueError, OSError) as error:
        print(_ascii(str(error)))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
