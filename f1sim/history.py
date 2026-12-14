"""Safety car and VSC odds measured from real races, not assumed.

For every race in the years asked for, this reads race control's messages
(one OpenF1 download per race, cached in ``data/`` like everything else) and
finds the safety car, VSC and red flag periods with the same parser the tyre
model uses (``tyres._neutral_periods``). From them it measures, over all races
and per circuit:

    how often a race has at least one safety car / VSC / red flag;
    how many there are per race;
    how long they last, in laps, counted like race control (from the deploy
    lap to the "in this lap" / "ending" lap, so a one-lap VSC is 1);
    where they start, as a share of race distance (lap 1 counted on its own).

A period that a red flag falls inside, that has no end message (still out at
the flag, or the race restarted without one), or that is deployed again before
its end message (a message is missing) has no length that can be trusted: it
counts for how often and where, but not for how long.

One circuit has only a few races, so its own chance is blended with all
races: a beta prior is fitted across circuits (``fit_prior``) and a circuit
with k of n races gets (k + a) / (n + a + b).

Race length is the lap of the chequered flag in the same messages, so no
other download is needed.

The risk command (``f1sim.risk``) uses the numbers stored at the bottom of
this file (``MEASURED``). To regenerate them, run
``python -m f1sim.history --code`` and paste the block it prints over the old
one. The risk command itself never downloads anything for them.

Command line:
    python -m f1sim.history                   # 2023 to this year
    python -m f1sim.history 2024              # one season
    python -m f1sim.history --code            # also print the MEASURED block
"""

from __future__ import annotations

import argparse
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

from f1sim.data import OpenF1Client, OpenF1Error, Race
from f1sim.tyres import _neutral_periods, _parse_time

FIRST_YEAR = 2023          # OpenF1's free history starts here
START_BINS = 10            # starts after lap 1 are counted in tenths of race distance
MIN_TRACK_RACES = 3        # fewest races at one circuit for per-circuit odds


def default_years(now: float | None = None) -> tuple[int, ...]:
    """2023 to the current year (UTC). A season OpenF1 does not list yet, and
    races not run yet, are skipped by ``collect``."""
    year = time.gmtime(time.time() if now is None else now).tm_year
    return tuple(range(FIRST_YEAR, max(year, FIRST_YEAR) + 1))


def _plain(text: str) -> str:
    """ASCII for printing: 'Montréal' -> 'Montreal'."""
    text = unicodedata.normalize("NFKD", str(text))
    return text.encode("ascii", "ignore").decode("ascii")


# --------------------------------------------------------------------------
# One race
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Seen:
    """One period in a race, in the leader's lap numbers. ``ended`` is False
    when its length cannot be trusted: no end message, or a red flag inside."""

    kind: str               # "SC", "VSC" or "RED"
    start: int
    end: int
    ended: bool = True

    @property
    def laps(self) -> int:
        return self.end - self.start + 1


@dataclass(frozen=True)
class RacePeriods:
    """The neutral periods of one race."""

    year: int
    location: str
    circuit: str            # OpenF1 circuit_short_name, e.g. "Monza"
    session_key: int
    laps: int               # race length: the chequered flag lap
    periods: tuple[Seen, ...]

    def of(self, kind: str) -> list[Seen]:
        return [p for p in self.periods if p.kind == kind]


def race_length(race_control: Sequence[dict]) -> tuple[int, str | None]:
    """(laps, note): the lap of the chequered flag; if there is none, the
    highest lap in any message, with a note saying so."""
    flags = [m.get("lap_number") for m in race_control
             if str(m.get("flag") or "").upper() == "CHEQUERED" and m.get("lap_number")]
    if flags:
        return max(flags), None
    laps = max((m.get("lap_number") or 0 for m in race_control), default=0)
    return laps, f"no chequered flag message; race length taken as the last lap seen ({laps})"


def race_periods(session: dict, race_control: Sequence[dict]) -> tuple[RacePeriods, list[str]]:
    """Parse one race's race control messages. Returns (race, notes).

    Builds a ``Race`` with only ``race_control`` filled so the tyre model's
    parser (``_neutral_periods``) reads it exactly as it does for a loaded
    race; its warnings come back as notes."""
    laps, note = race_length(race_control)
    race = Race(session=session, drivers=[], session_result=[], laps=[], stints=[], pit=[],
                race_control=list(race_control), weather=[])
    found, warnings = _neutral_periods(race)
    reds = [p for p in found if p.kind == "RED"]

    def red_inside(p) -> bool:
        for r in reds:
            if p.start_time is not None and r.start_time is not None:
                if p.start_time <= r.start_time and (p.end_time is None
                                                     or r.start_time <= p.end_time):
                    return True
            elif p.start_lap <= r.start_lap <= p.end_lap:
                return True
        return False

    # A second "DEPLOYED" while the period is still open means a message is
    # missing (Mexico City 2026: deployed on lap 44 and again on lap 59, one
    # end message on lap 62), so the length cannot be trusted.
    deploys = []
    for m in race_control:
        text = str(m.get("message") or "").upper()
        if m.get("category") == "SafetyCar" and "DEPLOYED" in text:
            kind = "VSC" if ("VIRTUAL" in text or "VSC" in text) else "SC"
            deploys.append((kind, _parse_time(m.get("date"))))

    def redeployed(p) -> bool:
        return p.start_time is not None and p.end_time is not None and any(
            k == p.kind and t is not None and p.start_time < t < p.end_time for k, t in deploys)

    seen = []
    for p in found:
        end = min(p.end_lap, max(laps, p.start_lap))
        ended = p.kind == "RED" or (p.end_time is not None and not red_inside(p)
                                    and not redeployed(p))
        seen.append(Seen(p.kind, p.start_lap, end, ended))
    seen.sort(key=lambda s: (s.start, s.kind))
    notes = ([note] if note else []) + list(warnings)
    return RacePeriods(int(session.get("year") or 0), _plain(session.get("location") or "?"),
                       _plain(session.get("circuit_short_name") or session.get("location") or "?"),
                       int(session.get("session_key") or 0), laps, tuple(seen)), notes


# --------------------------------------------------------------------------
# Many races
# --------------------------------------------------------------------------

def start_bin(start: int, laps: int) -> int | None:
    """None for a lap-1 start; otherwise the tenth of race distance (0-9)
    that the start lap falls in, counting lap ``start`` as ``(start - 1) / laps``
    of the race done."""
    if start <= 1:
        return None
    return min(START_BINS - 1, max(0, int(START_BINS * (start - 1) / max(laps, 1))))


@dataclass
class KindStats:
    """Safety cars (or VSCs) over a set of races."""

    races_with: int = 0                                     # races with at least one
    per_race: dict[int, int] = field(default_factory=dict)  # count -> races
    lengths: dict[int, int] = field(default_factory=dict)   # laps -> periods with an end
    unsure: int = 0                                         # periods with no length
    lap1: int = 0                                           # periods starting on lap 1
    starts: list[int] = field(default_factory=lambda: [0] * START_BINS)   # after lap 1

    @property
    def periods(self) -> int:
        return sum(self.lengths.values()) + self.unsure


@dataclass
class Odds:
    """Measured figures over ``races`` races of ``years``."""

    races: int
    years: tuple[int, ...]
    sc: KindStats
    vsc: KindStats
    red_races: int
    both_races: int = 0

    def chance(self, kind: str) -> float:
        stats = self.sc if kind == "SC" else self.vsc
        return stats.races_with / self.races if self.races else 0.0


def measure(races: Iterable[RacePeriods]) -> Odds:
    races = list(races)
    out = Odds(len(races), tuple(sorted({r.year for r in races})), KindStats(), KindStats(), 0)
    for r in races:
        out.red_races += bool(r.of("RED"))
        out.both_races += bool(r.of("SC") and r.of("VSC"))
        for kind, stats in (("SC", out.sc), ("VSC", out.vsc)):
            mine = r.of(kind)
            stats.races_with += bool(mine)
            stats.per_race[len(mine)] = stats.per_race.get(len(mine), 0) + 1
            for p in mine:
                if p.ended:
                    stats.lengths[p.laps] = stats.lengths.get(p.laps, 0) + 1
                else:
                    stats.unsure += 1
                b = start_bin(p.start, r.laps)
                if b is None:
                    stats.lap1 += 1
                else:
                    stats.starts[b] += 1
    return out


def by_circuit(races: Iterable[RacePeriods]) -> dict[str, Odds]:
    groups: dict[str, list[RacePeriods]] = {}
    for r in races:
        groups.setdefault(r.circuit, []).append(r)
    return {c: measure(rs) for c, rs in sorted(groups.items())}


# --------------------------------------------------------------------------
# One circuit's chance, blended with all races
# --------------------------------------------------------------------------

MIN_PRIOR_WEIGHT = 1.0     # races; floor when circuits differ more than a beta allows


@dataclass(frozen=True)
class Prior:
    """A beta prior for one circuit's chance of a safety car (or VSC),
    fitted across circuits (empirical Bayes, method of moments).

    ``mean`` is the all-races rate. ``a`` and ``b`` are None when circuits
    differ no more than binomial noise would make them: the prior weight is
    then infinite and every circuit gets ``mean``."""

    mean: float
    a: float | None
    b: float | None
    circuits: int           # circuits it was fitted on
    observed: float         # variance of the circuit shares k/n around ``mean``
    noise: float            # what binomial noise alone would give

    @property
    def between(self) -> float:
        """Between-circuit variance of the true chance (<= 0: none found)."""
        return self.observed - self.noise

    @property
    def weight(self) -> float | None:
        """a + b: how many races the all-races rate counts as."""
        return None if self.a is None or self.b is None else self.a + self.b

    def blend(self, k: int, n: int) -> float:
        """(k + a) / (n + a + b): a circuit's k of n races, pulled toward the
        all-races rate."""
        if self.a is None or self.b is None:
            return self.mean
        return (k + self.a) / (n + self.a + self.b)


def fit_prior(counts: Sequence[tuple[int, int]]) -> Prior:
    """Fit ``Prior`` to (races with one, races) per circuit.

    mean m = all k / all n. Observed variance of the circuit shares k/n
    around m, minus the binomial noise they would show if every circuit had
    the same chance m (the mean of m(1 - m)/n), is the between-circuit
    variance v. If v <= 0 the prior weight is infinite. Otherwise a beta with
    mean m and variance v has a + b = m(1 - m)/v - 1 (floored at
    ``MIN_PRIOR_WEIGHT`` races, so no circuit gets 0% or 100% from a few races
    when the circuits differ wildly)."""
    counts = [(k, n) for k, n in counts if n > 0]
    if not counts:
        raise ValueError("no circuits to fit a prior on")
    m = sum(k for k, _ in counts) / sum(n for _, n in counts)
    observed = sum((k / n - m) ** 2 for k, n in counts) / len(counts)
    noise = sum(m * (1 - m) / n for _, n in counts) / len(counts)
    between = observed - noise
    if between <= 0 or m in (0.0, 1.0):
        return Prior(m, None, None, len(counts), observed, noise)
    weight = max(m * (1 - m) / between - 1, MIN_PRIOR_WEIGHT)
    return Prior(m, m * weight, (1 - m) * weight, len(counts), observed, noise)


def fit_priors(races: Iterable[RacePeriods]) -> dict[str, Prior]:
    """{'SC': prior, 'VSC': prior}, fitted on every circuit in ``races``."""
    tracks = by_circuit(races)
    return {kind: fit_prior([((o.sc if kind == "SC" else o.vsc).races_with, o.races)
                             for o in tracks.values()]) for kind in ("SC", "VSC")}


def weight_text(prior: Prior) -> str:
    if prior.weight is None:
        return "prior weight infinite: every circuit gets the all-races rate"
    return f"prior weight {prior.weight:.1f} races"


def collect(years: Sequence[int], client: OpenF1Client | None = None,
            now: Callable[[], float] = time.time,
            progress: Callable[[str], None] | None = None) -> tuple[list[RacePeriods], list[str]]:
    """Download (or read from cache) race control for every non-cancelled race
    of ``years``: one request per race, plus one sessions list per year.
    Races that have not started yet are skipped without a download; a race
    with no race control data is skipped with a note."""
    client = client or OpenF1Client()
    races: list[RacePeriods] = []
    notes: list[str] = []
    for year in years:
        sessions = client.get("sessions", year=year, session_name="Race")
        sessions = sorted((s for s in sessions if s.get("session_name") == "Race"),
                          key=lambda s: str(s.get("date_start") or ""))
        if not sessions:
            notes.append(f"{year}: OpenF1 lists no races.")
        for s in sessions:
            name = f"{_plain(s.get('location', '?'))} {year}"
            if s.get("is_cancelled"):
                notes.append(f"{name}: cancelled, left out.")
                continue
            start = _parse_time(s.get("date_start"))
            if start is not None and start > now():
                notes.append(f"{name}: not run yet, left out.")
                continue
            if progress:
                progress(name)
            rows = client.get("race_control", session_key=s["session_key"])
            if not rows:
                notes.append(f"{name}: no race control data, left out.")
                continue
            race, race_notes = race_periods(s, rows)
            if race.laps < 2:
                notes.append(f"{name}: no laps in race control, left out.")
                continue
            notes += [f"{name}: {_plain(n)}" for n in race_notes]
            races.append(race)
    return races, notes


# --------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------

def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "-"


def years_text(years: Sequence[int]) -> str:
    years = sorted(years)
    if not years:
        return "no years"
    if len(years) > 1 and years == list(range(years[0], years[-1] + 1)):
        return f"{years[0]}-{years[-1]}"
    return ", ".join(str(y) for y in years)


def _counts(d: Mapping[int, int]) -> str:
    return ", ".join(f"{k}: {v}" for k, v in sorted(d.items())) or "none"


def _median_of_counts(d: Mapping[int, int]) -> float:
    values = sorted(k for k, v in d.items() for _ in range(v))
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def _kind_lines(label: str, s: KindStats, races: int) -> list[str]:
    n = s.periods
    out = [f"{label}: in {s.races_with} of {races} races ({_pct(s.races_with, races)}); "
           f"{n} in all, {n / races:.2f} per race"]
    out.append("  Per race (count: races): " + _counts(s.per_race))
    if n:
        if s.lengths:
            out.append(f"  Length in laps (laps: periods): {_counts(s.lengths)}; median "
                       f"{_median_of_counts(s.lengths):g}; {sum(s.lengths.values())} periods")
        if s.unsure:
            out.append(f"  {s.unsure} more with no length (a red flag inside, no end message, "
                       "or deployed again)")
        out.append(f"  Start on lap 1: {s.lap1} of {n} ({_pct(s.lap1, n)}). After lap 1, by "
                   "tenth of race distance:")
        out.append("   " + " ".join(f"{10 * i}-{10 * i + 10}%:{c}" for i, c in enumerate(s.starts)))
    return out


def report(races: Sequence[RacePeriods], notes: Sequence[str] = (),
           min_track: int = MIN_TRACK_RACES) -> str:
    odds = measure(races)
    lines = [f"Safety cars and VSCs measured from race control: {odds.races} races, "
             f"{years_text(odds.years)}"]
    if not odds.races:
        return "\n".join(lines + ["No races with data."] + list(notes))
    lines += _kind_lines("Safety car", odds.sc, odds.races)
    lines += _kind_lines("VSC", odds.vsc, odds.races)
    lines.append(f"Both a safety car and a VSC: {odds.both_races} races "
                 f"({_pct(odds.both_races, odds.races)}). Red flag: {odds.red_races} races "
                 f"({_pct(odds.red_races, odds.races)}; not modelled by risk).")
    lines.append("Lengths run from the deploy lap to the end lap as race control counts them.")
    priors = fit_priors(races)
    lines += ["", "Per circuit: a few races each, so each circuit's count is blended with all "
                  "races (empirical", "Bayes: a beta prior fitted across circuits by method of "
                  "moments; chance = (k + a) / (n + a + b)):"]
    for kind, label in (("SC", "Safety car"), ("VSC", "VSC")):
        pr = priors[kind]
        spread = (f"so the true chance differs by circuit (sd {pr.between ** 0.5:.2f})"
                  if pr.between > 0 else "so no spread beyond chance")
        lines.append(f"  {label}: all races {100 * pr.mean:.0f}%. Over {pr.circuits} circuits the "
                     f"shares k/n vary by {pr.observed:.4f};")
        lines.append(f"    binomial noise alone gives {pr.noise:.4f}, {spread};")
        lines.append(f"    {weight_text(pr)}.")
    lines.append(f"  Per-circuit odds in risk (--odds track) need {min_track} races or more.")
    lines.append(f"  {'Circuit':<20}{'Races':>6}{'SC k/n':>8}{'blended':>9}{'VSC k/n':>9}"
                 f"{'blended':>9}  Years")
    for circuit, o in by_circuit(races).items():
        mark = "" if o.races >= min_track else "  (too few)"
        sc = priors["SC"].blend(o.sc.races_with, o.races)
        vsc = priors["VSC"].blend(o.vsc.races_with, o.races)
        lines.append(f"  {circuit:<20}{o.races:>6}{f'{o.sc.races_with}/{o.races}':>8}"
                     f"{100 * sc:>8.0f}%{f'{o.vsc.races_with}/{o.races}':>9}{100 * vsc:>8.0f}%  "
                     f"{years_text(o.years)}{mark}")
    lines += ["", "Every race (leader's laps; * = no trusted length):"]
    for r in races:
        text = "; ".join(f"{p.kind} {p.start}" + (f"-{p.end}" if p.end != p.start else "")
                         + ("" if p.ended else "*") for p in r.periods)
        lines.append(f"  {r.location + ' ' + str(r.year):<26}{r.laps:>3} laps  {text or 'green'}")
    if notes:
        lines += ["", "Notes:"] + [f"  {n}" for n in notes]
    return "\n".join(lines)


def code_block(races: Sequence[RacePeriods], min_track: int = MIN_TRACK_RACES) -> str:
    """The ``MEASURED`` block for the bottom of this file."""
    odds = measure(races)

    def kind(s: KindStats) -> list[str]:
        return [f"        'races_with': {s.races_with},",
                f"        'per_race': {dict(sorted(s.per_race.items()))},",
                f"        'lengths': {dict(sorted(s.lengths.items()))},",
                f"        'unsure': {s.unsure},",
                f"        'lap1': {s.lap1},",
                f"        'starts': {tuple(s.starts)},"]

    tracks = {c: (o.races, o.sc.races_with, o.vsc.races_with, o.years)
              for c, o in by_circuit(races).items() if o.races >= min_track}
    priors = fit_priors(races)

    def prior(p: Prior) -> str:
        ab = "None" if p.a is None or p.b is None else f"({p.a:.4f}, {p.b:.4f})"
        return f"{{'ab': {ab}, 'observed': {p.observed:.4f}, 'noise': {p.noise:.4f}}}"
    lines = ["MEASURED = {",
             f"    'years': {odds.years},",
             f"    'races': {odds.races},",
             f"    'both': {odds.both_races},          # races with a safety car and a VSC",
             f"    'red': {odds.red_races},           # races with a red flag",
             "    # races_with: races with at least one; per_race: count -> races;",
             "    # lengths: laps -> periods with a trusted length; unsure: periods without;",
             "    # lap1: periods starting on lap 1; starts: the rest by tenth of race distance",
             "    'sc': {"] + kind(odds.sc) + ["    },", "    'vsc': {"] + kind(odds.vsc) + [
             "    },",
             "    # beta prior for one circuit's chance, fitted across circuits: ab = (a, b),",
             "    # or None when the variance of circuit shares (observed) is not above",
             "    # binomial noise (use the all-races rate)",
             "    'prior': {",
             f"        'circuits': {priors['SC'].circuits},",
             f"        'sc': {prior(priors['SC'])},",
             f"        'vsc': {prior(priors['VSC'])},",
             "    },",
             "    # circuit: (races, races with a safety car, races with a VSC, years);",
             f"    # only circuits with {min_track} races or more",
             "    'tracks': {"]
    lines += [f"        {c!r}: {v!r}," for c, v in tracks.items()]
    lines += ["    },", "}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m f1sim.history",
        description="Measure safety car and VSC odds from real races (one race control "
                    "download per race, cached in data/).")
    parser.add_argument("years", nargs="*", type=int, default=None,
                        help=f"seasons (default {FIRST_YEAR} to this year; a season OpenF1 "
                             "does not list yet is skipped)")
    parser.add_argument("--code", action="store_true",
                        help="also print the MEASURED block stored in f1sim/history.py")
    try:
        args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit as stop:
        return int(stop.code or 0)
    client = OpenF1Client()
    try:
        races, notes = collect(args.years or default_years(), client,
                               progress=lambda name: print(f"  {name}", file=sys.stderr))
    except OpenF1Error as error:
        print(error)
        return 1
    print(report(races, notes))
    print(f"({client.network_calls} downloads; cached in {client.cache_dir.resolve()})")
    if args.code:
        print()
        print(code_block(races))
    return 0


# --------------------------------------------------------------------------
# Stored measurement, used by f1sim.risk. Made by
#     python -m f1sim.history --code      (2023-2026, run 2026-12-14)
# Paste the block it prints over this one to regenerate.
# --------------------------------------------------------------------------

MEASURED = {
    'years': (2023, 2024, 2025, 2026),
    'races': 93,
    'both': 22,          # races with a safety car and a VSC
    'red': 12,           # races with a red flag
    # races_with: races with at least one; per_race: count -> races;
    # lengths: laps -> periods with a trusted length; unsure: periods without;
    # lap1: periods starting on lap 1; starts: the rest by tenth of race distance
    'sc': {
        'races_with': 44,
        'per_race': {0: 49, 1: 30, 2: 10, 3: 4},
        'lengths': {2: 1, 3: 12, 4: 19, 5: 9, 6: 7, 7: 3, 8: 2},
        'unsure': 9,
        'lap1': 12,
        'starts': (5, 7, 2, 8, 4, 6, 4, 4, 6, 4),
    },
    'vsc': {
        'races_with': 43,
        'per_race': {0: 50, 1: 29, 2: 11, 3: 3},
        'lengths': {1: 17, 2: 28, 3: 12},
        'unsure': 3,
        'lap1': 1,
        'starts': (11, 6, 5, 6, 6, 3, 7, 7, 2, 6),
    },
    # beta prior for one circuit's chance, fitted across circuits: ab = (a, b),
    # or None when the variance of circuit shares (observed) is not above
    # binomial noise (use the all-races rate)
    'prior': {
        'circuits': 26,
        'sc': {'ab': None, 'observed': 0.0787, 'noise': 0.0815},
        'vsc': {'ab': None, 'observed': 0.0603, 'noise': 0.0813},
    },
    # circuit: (races, races with a safety car, races with a VSC, years);
    # only circuits with 3 races or more
    'tracks': {
        'Austin': (4, 1, 2, (2023, 2024, 2025, 2026)),
        'Baku': (4, 3, 1, (2023, 2024, 2025, 2026)),
        'Catalunya': (4, 1, 1, (2023, 2024, 2025, 2026)),
        'Hungaroring': (4, 0, 1, (2023, 2024, 2025, 2026)),
        'Interlagos': (4, 3, 2, (2023, 2024, 2025, 2026)),
        'Jeddah': (3, 3, 0, (2023, 2024, 2025)),
        'Las Vegas': (4, 2, 2, (2023, 2024, 2025, 2026)),
        'Lusail': (4, 3, 2, (2023, 2024, 2025, 2026)),
        'Melbourne': (4, 2, 3, (2023, 2024, 2025, 2026)),
        'Mexico City': (4, 3, 3, (2023, 2024, 2025, 2026)),
        'Miami': (4, 2, 2, (2023, 2024, 2025, 2026)),
        'Monte Carlo': (4, 1, 1, (2023, 2024, 2025, 2026)),
        'Montreal': (4, 3, 2, (2023, 2024, 2025, 2026)),
        'Monza': (4, 1, 1, (2023, 2024, 2025, 2026)),
        'Sakhir': (3, 1, 1, (2023, 2024, 2025)),
        'Shanghai': (3, 2, 1, (2024, 2025, 2026)),
        'Silverstone': (4, 3, 3, (2023, 2024, 2025, 2026)),
        'Singapore': (4, 1, 2, (2023, 2024, 2025, 2026)),
        'Spa-Francorchamps': (4, 1, 1, (2023, 2024, 2025, 2026)),
        'Spielberg': (4, 2, 3, (2023, 2024, 2025, 2026)),
        'Suzuka': (4, 2, 1, (2023, 2024, 2025, 2026)),
        'Yas Marina Circuit': (4, 0, 2, (2023, 2024, 2025, 2026)),
        'Zandvoort': (4, 2, 3, (2023, 2024, 2025, 2026)),
    },
}


# --------------------------------------------------------------------------
# The stored numbers in the shapes f1sim.risk uses
# --------------------------------------------------------------------------

def _kind_key(kind: str) -> str:
    if kind not in ("SC", "VSC"):
        raise ValueError(f"kind must be SC or VSC, got {kind!r}")
    return kind.lower()


def measured_label(track: str | None = None) -> str:
    """'93 races, 2023-2026', or 'Monza, 4 races, 2023-2026' for a circuit."""
    if track is None:
        return f"{MEASURED['races']} races, {years_text(MEASURED['years'])}"
    races, _, _, years = MEASURED["tracks"][track]
    return f"{track}, {races} races, {years_text(years)}"


def measured_prior(kind: str) -> Prior:
    """The stored beta prior for one circuit's chance (see ``fit_prior``)."""
    key = _kind_key(kind)
    stored = MEASURED["prior"][key]
    mean = MEASURED[key]["races_with"] / MEASURED["races"]
    a, b = stored["ab"] if stored["ab"] is not None else (None, None)
    return Prior(mean, a, b, MEASURED["prior"]["circuits"], stored["observed"], stored["noise"])


def measured_raw(kind: str, track: str) -> tuple[int, int]:
    """(races with one, races) at one circuit."""
    races, sc, vsc, _ = MEASURED["tracks"][track]
    return (sc if _kind_key(kind) == "sc" else vsc), races


def measured_chance(kind: str, track: str | None = None) -> float:
    """Share of races with at least one safety car (or VSC); for a circuit,
    its own count blended with all races (``Prior.blend``)."""
    key = _kind_key(kind)
    if track is None:
        return MEASURED[key]["races_with"] / MEASURED["races"]
    return measured_prior(kind).blend(*measured_raw(kind, track))


def measured_counts(kind: str) -> tuple[int, ...]:
    """Races with 1, 2, 3 ... periods of this kind (among races with any)."""
    per_race = MEASURED[_kind_key(kind)]["per_race"]
    most = max(per_race)
    return tuple(per_race.get(n, 0) for n in range(1, most + 1))


def measured_lengths(kind: str) -> tuple[tuple[int, int], ...]:
    """(laps, periods) for the periods with a trusted length."""
    return tuple(sorted(MEASURED[_kind_key(kind)]["lengths"].items()))


def measured_starts(kind: str) -> tuple[int, ...]:
    """Periods starting on lap 1, then after lap 1 by tenth of race distance."""
    k = MEASURED[_kind_key(kind)]
    return (k["lap1"],) + tuple(k["starts"])


def find_track(circuit: str) -> str | None:
    """The stored circuit name matching ``circuit`` (case-insensitive), or None
    if it has too few races for per-circuit odds."""
    wanted = str(circuit).strip().lower()
    return next((c for c in MEASURED["tracks"] if c.lower() == wanted), None)


if __name__ == "__main__":
    raise SystemExit(main())
