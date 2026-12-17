"""A wet race in the strategy page: the page of ``f1sim.web``, run by the wet-race model.

The page looks and works like a dry race's (driver, stops on the lap strip, tyres, the 3D
track view), but the laps come from ``f1sim.wet.WetSimulator`` instead of the tyre model.
It embeds, as JSON, what the wet simulator needs: the measured track condition per lap and
tyre type (and how many cars it came from), the fill relations, the safety car / VSC / red
flag lap times, the pit loss, and per driver the pace, neutral laps, real strategy and real
lap times. The JavaScript (``WET_JS``, part of the page's one script) recomputes
``WetSimulator.simulate`` with the same fill rules and the same strict mode as
``python -m f1sim.wet`` (it refuses with the same reasons; a checkbox does what
``--allow-filled`` does), and on load checks itself against outcomes from Python: totals
and filled-lap counts within ``CHECK_TOLERANCE``, and the exact text of every refusal.

What the wet model does not have is left out of the page, not faked: the model's best,
the weather what-if, tyre wear figures and the traffic view. The track view gets the other
cars' real line crossings (``ghosts_data``) and a picture of the rain (``wet_picture``).

The page is made on your machine from the local race cache and is not meant to be
committed: OpenF1 data is CC BY-NC-SA (non-commercial).

Usage:
    from f1sim.web_wet import build_wet_page_data, render_wet_page
    from f1sim.web import write_page

    write_page(render_wet_page(build_wet_page_data(race)), "silverstone.html")

Command line (in ``f1sim.wet``; ``f1sim.web 2024 all`` puts wet races in the season page):
    python -m f1sim.wet 2024 Silverstone --html silverstone.html
"""

from __future__ import annotations

import random
from pathlib import Path

from f1sim.compare import _esc
from f1sim.data import OpenF1Client, OpenF1Error, Race
from f1sim.sim import (Strategy, _ascii, _by_position, _not_classified, _who, completed_laps,
                       real_strategy, span_lap_times)
from f1sim.tyres import DRY_COMPOUNDS, MIN_DRIVER_LAPS
from f1sim.wet import (GROUPS, INTER, MAX_GAP, MIN_CARS, SHIFT_RANGE, SLICK, TO_SLICKS, TO_WET,
                       WET, WET_COMPOUNDS, WetSimulator, _prepare, _require_wet, filled_on,
                       fit_wet_model, group_of, holdout_stats, lazy_borrow, neutral_stop_text,
                       shift_switches, switches, tyre_changes, wet_holdout, wet_replay,
                       race_stints, wet_tyre_laps)

CHECK_TOLERANCE = 0.001   # seconds; the page's self-check allows this much difference
SAMPLES = 6               # random self-check strategies per driver, of each of two kinds
COMBOS = 3                # self-check shifts that move both switch kinds at once
# Strategy texts every page checks against the command line's parser and simulator,
# for the first driver; "{real}" is that driver's real strategy.
CHECK_TEXTS = ("", "M 20", "20 M", "M 20 30 H", "M H", "M 2.5 H", "X 20 H", "M 30 H 20 S",
               "M 0 H", "M 999 H", "{real}", "W", "I")
# The track view draws a lap this many times the reference lap as a stoppage: driven at
# TRACK_SLOW times the reference lap, then standing (f1sim.web_track, tkHoldOf).
TRACK_HOLD = 3.0
TRACK_SLOW = 1.6
# The road's look: how much of a whole field on inters makes it wet (wets count 1), and how
# fast the look follows (it gets wet quicker than it dries).
INTER_WET = 0.7
WETTING, DRYING = 0.6, 0.3

# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def what_if(sim: WetSimulator, d: int, laps: int, real: Strategy, make, strict: bool):
    """The command line's what-if path (``driver_report``): ``make()`` gives
    your strategy (it may raise), then the lap check, then the simulation,
    strict unless ``strict`` is False. Returns [total, filled laps where your
    tyre type differs from the real one], or the error text."""
    first = sim.model.start.lap
    try:
        mine = make()
        mine.check_laps(laps, first)
        new_tyre = tyre_changes(real, mine, laps, first)
        result = sim.simulate(d, mine, laps=laps, measured_laps=new_tyre if strict else ())
    except ValueError as error:
        return str(error)
    return [result.total_time, filled_on(result, new_tyre)]


def _parsed(text: str, laps: int, first: int) -> Strategy:
    from f1sim.compare import parse_strategy
    return parse_strategy(text, laps=laps, first_lap=first)


def sample_wet_strategies(rng: random.Random, real: Strategy, laps: int, first: int,
                          compounds: list[str], n: int = SAMPLES) -> list[Strategy]:
    """Random valid strategies for the self-check: ``n`` near the real one
    (each pit lap moved up to 4 laps, each tyre swapped within its type or,
    sometimes, for another type) and ``n`` anywhere (0 to 3 stops, any
    offered tyre)."""
    out: list[Strategy] = []
    slicks = [c for c in compounds if c in DRY_COMPOUNDS]
    tries = 0
    while len(out) < n and tries < 50 * n:
        tries += 1
        pits = [p + rng.randint(-4, 4) for p in real.pit_laps]
        if any(b <= a for a, b in zip(pits, pits[1:])) or \
                any(p < first or p >= laps for p in pits):
            continue
        comps = []
        for c in real.compounds:
            if rng.random() < 0.2:
                comps.append(rng.choice(compounds))
            else:
                comps.append(rng.choice(slicks) if group_of(c) == SLICK else c)
        out.append(Strategy(comps, pits))
    for _ in range(n):
        stops = rng.randint(0, min(3, laps - first))
        pits = sorted(rng.sample(range(first, laps), stops))
        out.append(Strategy([rng.choice(compounds) for _ in range(stops + 1)], pits))
    return out


def ghosts_data(race: Race) -> list[dict]:
    """The other cars of the track view: what of the dry page's ``traffic.ghosts`` the view
    reads, and nothing more. Per car: number, code, the real time it crossed the line to end
    each lap (a list by lap, None where it did not) and its real in-laps."""
    from f1sim.traffic import lap_crossings, pit_laps_of
    out = []
    for d, ends in sorted(lap_crossings(race).items()):
        if not ends:
            continue
        cross: list = [None] * (max(ends) + 1)
        for n, t in ends.items():
            cross[n] = round(t, 3)
        out.append({"n": d, "code": _who(race, d), "cross": cross,
                    "ins": sorted(pit_laps_of(race, d)[0])})
    return out


def _share(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def wet_picture(race: Race, ghosts: list[dict]) -> dict:
    """``D.wet``: for the picture only, one number 0 to 1 per race lap (index 0 = lap 1).

    ``rain``: the share of OpenF1's rain readings (only yes or no) taken in that lap, from the
    moment the first car began it to the moment the first car ended it; a lap with no reading
    takes the nearest one. ``wet``: how wet the road looks: the rain, or the share of the cars
    running that lap on inters (x ``INTER_WET``) or wets (x 1), whichever is more, followed
    lap by lap, faster when it gets wetter than when it dries."""
    from f1sim.tyres import _parse_time
    from f1sim.weather import _readings
    laps = race.total_laps
    readings = [(t, bool(row.get("rainfall"))) for t, row in _readings(race)]
    ends: dict[int, float] = {}
    for g in ghosts:
        for n, t in enumerate(g["cross"]):
            if t is not None:
                ends[n] = min(ends.get(n, t), t)
    firsts = [_parse_time(lap.get("date_start")) for lap in race.laps if lap.get("lap_number") == 1]
    firsts = [t for t in firsts if t is not None]
    if firsts:
        ends[0] = min(firsts)
    tyre: dict[int, dict[int, str]] = {}
    for s in race_stints(race):
        d, a, b = s.get("driver_number"), s.get("lap_start"), s.get("lap_end")
        if d is None or a is None:
            continue
        for n in range(a, (b or laps) + 1):
            tyre.setdefault(d, {})[n] = group_of(s.get("compound"))
    rain, wet, look = [], [], None
    for n in range(1, laps + 1):
        a, b = ends.get(n - 1), ends.get(n)
        inside = [r for t, r in readings if a is not None and b is not None and a <= t < b]
        if not inside and readings:
            mid = (a + b) / 2 if a is not None and b is not None else (a if a is not None else b)
            inside = [min(readings, key=lambda x: abs(x[0] - mid))[1]] if mid is not None else []
        r = _share(inside)
        running = [g["n"] for g in ghosts if n < len(g["cross"]) and g["cross"][n] is not None]
        groups = [tyre.get(d, {}).get(n) for d in running]
        cars = INTER_WET * _share([x == INTER for x in groups]) + _share([x == WET for x in groups])
        target = min(1.0, max(r, cars))
        look = target if look is None else look + (target - look) * (WETTING if target > look else DRYING)
        rain.append(round(r, 3))
        wet.append(round(min(1.0, max(0.0, look)), 3))
    return {"rain": rain, "wet": wet}


def build_wet_page_data(race: Race, borrow=None, seed: int = 1, samples: int = SAMPLES,
                        track: dict | None = None, track_note: str = "",
                        logos: Path | None = None) -> dict:
    """Everything the page embeds, as plain JSON-ready values.

    Drivers: classified finishers with a fitted pace whose real strategy can
    be simulated; every other driver is in ``skipped`` with the reason. Each
    driver's ``checks`` are what-if outcomes from Python (``what_if``):
    ["s", compounds, pit laps, strict, outcome] for the real strategy and a
    seeded random sample, ["w", to_wet, to_slicks, strict, outcome] for
    switch shifts, and ["p", text, strict, outcome] for strategy texts; an
    outcome is [total, filled laps] or the refusal's index in ``messages``.
    ``borrow``: as for ``f1sim.wet.estimate_wet_pit_loss`` (default
    ``lazy_borrow``, as on the command line). ``track``: the circuit from
    ``f1sim.track.build_track`` for the track view, or None with the reason in
    ``track_note``; ``logos`` as for ``f1sim.web.build_page_data``. Raises ValueError
    for a race with no wet-tyre laps or nothing to fit."""
    from f1sim.web_livery import livery_data
    from f1sim.web_setting import setting_for
    _require_wet(race)
    borrow = borrow or lazy_borrow(race)
    rows = _prepare(race)
    model = fit_wet_model(race, rows=rows)
    sim = WetSimulator(race, model, rows=rows, borrow=borrow)
    start = model.start
    first = start.lap
    hold, _ = wet_holdout(race, rows, borrow=borrow)
    h_all, h_green = holdout_stats(hold), holdout_stats(hold, green=True)
    rep, _ = wet_replay(race, sim)
    compounds = list(DRY_COMPOUNDS) + [g for g in WET_COMPOUNDS if g in model.groups]
    rng = random.Random(seed)

    drivers, skipped = [], []
    for r in _by_position(race):
        d = r["driver_number"]
        who = _who(race, d)
        reason = _not_classified(race, d)
        if reason:
            skipped.append([who, reason])
            continue
        if d not in model.driver_pace:
            skipped.append([who, f"no fitted pace in the wet model (it needs at least "
                                 f"{MIN_DRIVER_LAPS} clean laps in measured lap-and-tyre "
                                 "cells)"])
            continue
        laps = completed_laps(race, d)
        notes: list[str] = []
        try:
            real = real_strategy(race, d, laps, notes, start)
            real_sim = sim.simulate(d, real, laps=laps)
        except ValueError as error:
            skipped.append([who, f"the real strategy cannot be simulated ({error})"])
            continue
        times = span_lap_times(race, d, start)
        span = range(first, laps + 1)

        checks: list = [["s", list(real.compounds), list(real.pit_laps), 0, [
            real_sim.total_time, 0]]]
        kinds = {kind for _, kind in switches(real)}
        for strict in (1, 0):
            for kind in (TO_WET, TO_SLICKS):
                if kind not in kinds:
                    shifts = [1]          # one refusal: this driver never made it
                else:
                    shifts = [s for s in range(-SHIFT_RANGE, SHIFT_RANGE + 1) if s]
                for s in shifts:
                    w, sl = (s, 0) if kind == TO_WET else (0, s)
                    checks.append(["w", w, sl, strict, what_if(
                        sim, d, laps, real, lambda w=w, sl=sl: shift_switches(real, w, sl),
                        bool(strict))])
            if kinds == {TO_WET, TO_SLICKS}:
                for _ in range(COMBOS):
                    w, sl = rng.randint(-4, 4), rng.randint(-4, 4)
                    checks.append(["w", w, sl, strict, what_if(
                        sim, d, laps, real, lambda w=w, sl=sl: shift_switches(real, w, sl),
                        bool(strict))])
        for s in sample_wet_strategies(rng, real, laps, first, compounds, samples):
            for strict in (1, 0):
                checks.append(["s", list(s.compounds), list(s.pit_laps), strict,
                               what_if(sim, d, laps, real, lambda s=s: s, bool(strict))])
        texts = CHECK_TEXTS if not drivers else ("{real}",)
        for text in texts:
            text = text.replace("{real}", real.label())
            for strict in (1, 0):
                checks.append(["p", text, strict, what_if(
                    sim, d, laps, real, lambda text=text: _parsed(text, laps, first),
                    bool(strict))])

        info = race.driver(d) or {}
        drivers.append({
            "n": d, "code": who, "name": str(info.get("full_name") or ""),
            "pos": r.get("position"), "laps": laps, "pace": model.driver_pace[d],
            # this driver's safety car / VSC / red flag and restart laps
            "near": sorted(sim.neutral_for(d)),
            "real": [list(real.compounds), list(real.pit_laps), list(real.start_ages)],
            "realTimes": [times.get(n) for n in span],
            "realTotal": sum(times.get(n, 0.0) for n in span),
            "missing": [n for n in span if n not in times],
            "notes": notes, "checks": checks,
        })

    messages: list[str] = []
    index: dict[str, int] = {}
    for drv in drivers:
        for c in drv["checks"]:
            if isinstance(c[-1], str):
                if c[-1] not in index:
                    index[c[-1]] = len(messages)
                    messages.append(c[-1])
                c[-1] = index[c[-1]]
    pl = sim.pit_loss
    ghosts = ghosts_data(race)
    return {
        # a wet race: f1sim.web's page runs WET_JS instead of the tyre model
        "kind": "wet",
        # refusal texts; a check's outcome is [total, filled laps] or an index here
        "messages": messages,
        "race": model.race_name, "raceLaps": race.total_laps, "startLap": first,
        "startText": start.describe(), "wetLaps": wet_tyre_laps(race_stints(race)),
        "groups": model.groups, "compounds": compounds,
        "maxGap": MAX_GAP, "minCars": MIN_CARS, "shiftRange": SHIFT_RANGE,
        # condition[lap][tyre type]: measured only; cars[lap][tyre type]: clean laps
        "cond": model.condition, "cars": model.cars,
        # target tyre type -> [a, b]: target = a + b x slick, on the same lap
        "relations": {target: [rel.a, rel.b] for (target, source), rel in
                      model.relations.items() if source == SLICK},
        "relationText": [rel.describe() for rel in model.relations.values()],
        "neutral": model.neutral, "startValue": model.start_value,
        "red": sorted(sim._red),
        "pit": {"inLap": pl.in_lap, "outLap": pl.out_lap, "total": pl.total,
                "neutralTotal": pl.neutral_total, "greenText": pl.green_text(),
                "neutralText": neutral_stop_text(pl),
                "borrowed": pl.borrowed.race_name if pl.borrowed else None},
        "crossovers": model.crossovers(),
        "perLap": h_all.get("mean_abs_per_lap"),
        "accuracy": {"replay": _mean_abs([x.error for x in rep]),
                     "replayGreen": _mean_abs([x.green_error for x in rep]),
                     "replayN": len(rep), "holdoutPerLap": h_all.get("mean_abs_per_lap"),
                     "holdoutGreenPerLap": h_green.get("mean_abs_per_lap"),
                     "holdoutN": h_all["n"]},
        "conditionRows": _condition_rows(model, race),
        "tolerance": CHECK_TOLERANCE, "drivers": drivers, "skipped": skipped,
        "warnings": list(model.warnings),
        # what the dry page's editor reads: up to 3 stops, no caps or shortest stint, no start loss
        "maxStops": 3, "caps": {}, "minStint": 0, "start": 0,
        # the track view (f1sim.web_track): the circuit, the other cars, the place, the rain
        "track": track, "trackNote": track_note,
        "ghosts": ghosts if track else [],
        "setting": setting_for(str(race.session.get("circuit_short_name") or "")),
        "livery": livery_data(race, logos if track else None),
        "wet": wet_picture(race, ghosts),
        "hold": [TRACK_HOLD, TRACK_SLOW],
    }


def _mean_abs(values: list[float]) -> float | None:
    return sum(abs(v) for v in values) / len(values) if values else None


def _condition_rows(model, race: Race) -> list:
    """The command line's condition table (``condition_lines``) as rows:
    [lap, [[value, cars, how] per tyre type], inter minus slick, note];
    how is "m" measured, "f" filled, "x" cannot be simulated."""
    wet = [s for s in race_stints(race) if s.get("compound") and
           str(s["compound"]).upper() in WET_COMPOUNDS and s.get("lap_start") is not None]
    first = max(min(s["lap_start"] for s in wet) - 3, model.start.lap)
    last = min(max((s.get("lap_end") or s["lap_start"]) for s in wet) + 3, model.total_laps)
    out = []
    for n in range(first, last + 1):
        if n == model.start.lap:
            out.append([n, None, None, "start lap (not a condition)"])
            continue
        cells = []
        for g in GROUPS:
            cars = model.cars.get(n, {}).get(g, 0)
            if g in model.condition.get(n, {}):
                cells.append([model.condition[n][g], cars, "m"])
            elif g in model.groups and model.available(n, g):
                cells.append([model.value(n, g)[0], cars, "f"])
            else:
                cells.append([None, cars, "x"])
        gap = model.gap(n)
        note = ""
        if n in model.neutral and not model.condition.get(n):
            note = f"neutral lap, field median {model.neutral[n]:.1f} s"
        elif gap is not None and gap < 0:
            note = "inters faster"
        out.append([n, cells, gap, note])
    return out


def _neutral(data: dict, lap: int) -> float:
    """The field's median time of a neutral lap (keys are numbers, or text once through JSON)."""
    n = data["neutral"]
    return n[lap] if lap in n else n[str(lap)]


def stoppage(data: dict) -> tuple[list[int], list[int]]:
    """(red flag laps, the laps of them the track view draws as a stoppage)."""
    t = data.get("track")
    long = [] if not t else [int(n) for n, s in data["neutral"].items()
                            if int(n) in data["red"] and s > TRACK_HOLD * t["seconds"]]
    return data["red"], sorted(long)


def _laps_text(laps: list[int]) -> str:
    if not laps:
        return ""
    if laps == list(range(laps[0], laps[-1] + 1)) and len(laps) > 1:
        return f"laps {laps[0]}-{laps[-1]}"
    return ("lap " if len(laps) == 1 else "laps ") + ", ".join(str(n) for n in laps)


def little_changes(data: dict) -> str:
    """Why changing a stop changes little, where it does: only one tyre type was measured."""
    if len(data["groups"]) != 1:
        return ""
    name = {INTER: "inters", WET: "wets", SLICK: "slicks"}[data["groups"][0]]
    return ("Changing a stop changes little here. Only " + name + " were measured at this "
            "race, so other tyres are refused, and the wet model has no tyre wear, so new tyres "
            "are no faster. Moving a stop only changes what it costs: a full stop under green "
            "flags, less under a safety car or VSC" + (", nothing in the red flag" if data["red"]
                                                       else "") + ".")


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------

# For the page's stylesheet (f1sim.web): what only a wet race uses.
WET_CSS = """
.warnbox { color: var(--warn); font-weight: 600; }
.check-row { display: flex; align-items: center; gap: 10px; margin: 0.6em 0; }
.check-row label { font-weight: 600; }
.check-row input[type=checkbox] { width: 22px; height: 22px; min-height: 0; margin: 0; accent-color: var(--s2); }
tr.filled td { color: var(--warn); }
tr.changed td.lap::after { content: " *"; }
td.f { color: var(--warn); }
td.x { color: var(--muted); }
button.try { min-height: 32px; padding: 2px 10px; }
svg .ring { fill: var(--bg); stroke: var(--s2); stroke-width: 2; }
.key.ring { width: 10px; height: 10px; border: 2px solid var(--s2); border-radius: 50%; }
.plain { border-left: 3px solid var(--warn); padding-left: 10px; }
"""

# The wet simulator, inside the page's one script (f1sim.web): it mirrors
# f1sim.wet.WetSimulator.simulate, the fill rules of WetModel.value, strict mode,
# shift_switches, compare.parse_strategy and the command line's what-if text, operation for
# operation and message for message. Every name starts with "wt": the page is one scope.
WET_JS = r"""
  // ---- a wet race (f1sim.web_wet): the wet-race model in place of the tyre model
  var WT_SLICK = "SLICK", WT_INTER = "INTERMEDIATE", WT_WET = "WET", WT_GROUPS = [WT_SLICK, WT_INTER, WT_WET];
  var WT_PLURAL = {SLICK: "slicks", INTERMEDIATE: "inters", WET: "wets"};
  var WT_DRY = {SOFT: 1, MEDIUM: 1, HARD: 1};
  var WT_EXAMPLE = "e.g. 'M 20 H' or 'MEDIUM 15 HARD 35 MEDIUM'";
  var WT_MEASURED = "measured", WT_ESTIMATED = "estimated", WT_INTERPOLATED = "interpolated",
    WT_NEUTRAL = "neutral", WT_START = "start";
  var WT_TO_WET = "to wet tyres", WT_TO_SLICKS = "to slicks";
  var WT_RED = {}, WT_LAPS = {};

  function wtHas(obj, key) { return obj !== undefined && obj !== null && Object.prototype.hasOwnProperty.call(obj, key); }
  function wtSet(list) { var s = {}; (list || []).forEach(function (n) { s[n] = true; }); return s; }
  function wtF2(v) { return v.toFixed(2); }
  function wtSigned(v, d) { return (v >= 0 ? "+" : "") + v.toFixed(d); }
  function wtGroup(c) { return wtHas(WT_DRY, c) ? WT_SLICK : (c === WT_INTER || c === WT_WET ? c : null); }
  function wtRefusal(message, extra) {
    var e = new Error(message);
    Object.keys(extra || {}).forEach(function (k) { e[k] = extra[k]; });
    return e;
  }
  function wtInit() {
    WT_RED = wtSet(D.red);
    WT_GROUPS.forEach(function (g) {
      WT_LAPS[g] = Object.keys(D.cond).map(Number).filter(function (n) {
        return wtHas(D.cond[n], g); }).sort(function (a, b) { return a - b; });
    });
    D.drivers.forEach(function (drv) { drv.nearSet = wtSet(drv.near); });
  }

  // WetModel.value (fill rules)
  function wtValue(lap, group) {
    var here = D.cond[lap] || {};
    if (wtHas(here, group)) return [here[group], WT_MEASURED];
    var laps = WT_LAPS[group] || [];
    var before = laps.filter(function (n) { return lap - D.maxGap <= n && n < lap; });
    var after = laps.filter(function (n) { return lap < n && n <= lap + D.maxGap; });
    if (before.length && after.length) {
      var n0 = before[before.length - 1], n1 = after[0];
      var v0 = D.cond[n0][group], v1 = D.cond[n1][group];
      return [v0 + (v1 - v0) * (lap - n0) / (n1 - n0), WT_INTERPOLATED];
    }
    if (before.length || after.length) {
      return [D.cond[before.length ? before[before.length - 1] : after[0]][group], WT_INTERPOLATED];
    }
    var rel = wtHas(D.relations, group) ? D.relations[group] : null;
    if (group !== WT_SLICK && wtHas(here, WT_SLICK) && rel) return [rel[0] + rel[1] * here[WT_SLICK], WT_ESTIMATED];
    var why;
    if (!laps.length) why = "no lap with " + group + " tyres was measured in the race";
    else if (group === WT_SLICK) why = "too few cars ran slicks on or near this lap, and slick " +
      "times are never guessed from wetter tyres";
    else if (!rel) why = "no lap had both " + group + " and slicks measured, to link them";
    else why = "too few cars ran slicks on this lap to estimate it from";
    throw wtRefusal(D.race + ": cannot simulate " + group + " on lap " + lap + ": " + why +
      " (measured = " + D.minCars + "+ cars on a clean lap)", {cannot: true});
  }
  function wtCars(n, g) { return wtHas(D.cars[n], g) ? D.cars[n][g] : 0; }

  // Strategy.check_laps / stints, tyre_laps, tyre_changes
  function wtCheckLaps(pits, laps, first) {
    if (laps < 1) throw wtRefusal("a race needs at least 1 lap, got " + laps);
    if (laps < first) throw wtRefusal("a race simulated from lap " + first + " needs at least " +
      first + " laps, got " + laps);
    pits.forEach(function (lap) {
      if (lap < first) throw wtRefusal("pit lap " + lap + " is before lap " + first + ", where the " +
        "simulation starts (the restart); pit laps must be " + first + " to " + (laps - 1));
      if (lap >= laps) throw wtRefusal("pit lap " + lap + " is not inside a " + laps + "-lap race " +
        "(pit laps must be " + first + " to " + (laps - 1) + ")");
    });
  }
  function wtStints(comps, pits, laps, first) {
    wtCheckLaps(pits, laps, first);
    var starts = [first].concat(pits.map(function (p) { return p + 1; }));
    var ends = pits.concat([laps]);
    return comps.map(function (c, i) { return [c, starts[i], ends[i]]; });
  }
  function wtTyreLaps(comps, pits, laps, first) {
    var out = {};
    wtStints(comps, pits, laps, first).forEach(function (s) {
      for (var n = s[1]; n <= s[2]; n++) out[n] = wtGroup(s[0]);
    });
    return out;
  }
  function wtTyreChanges(real, mine, laps, first) {
    var a = wtTyreLaps(real.comps, real.pits, laps, first), b = wtTyreLaps(mine.comps, mine.pits, laps, first);
    return Object.keys(b).map(Number).filter(function (n) { return a[n] !== b[n]; })
      .sort(function (x, y) { return x - y; });
  }

  // WetSimulator.simulate
  function wtStopKind(lap, near) {
    if (WT_RED[lap] || WT_RED[lap + 1]) return "red";
    if (near[lap] || near[lap + 1]) return "neutral";
    return "green";
  }
  function wtNotMeasured(missing) {
    var shortParts = [], parts = [];
    WT_GROUPS.forEach(function (group) {
      var laps = missing.filter(function (m) { return m[1] === group; }).map(function (m) { return m[0]; });
      if (!laps.length) return;
      shortParts.push(WT_PLURAL[group] + " on lap(s) " + laps.join(", "));
      var cars = laps.map(function (n) {
        return "lap " + n + ": " + WT_GROUPS.filter(function (g) { return g === group || wtCars(n, g); })
          .map(function (g) { return WT_PLURAL[g] + " " + wtCars(n, g); }).join(", ");
      }).join("; ");
      parts.push(WT_PLURAL[group] + " on lap(s) " + laps.join(", ") + " are not measured (cars on a " +
        "clean lap, " + cars + "; " + D.minCars + " needed)");
    });
    return wtRefusal(D.race + ": " + parts.join("; ") + ". The tyre there differs from the real " +
      "race, so a filled value would decide the answer; it is refused (--allow-filled permits " +
      "it, with a warning)", {notMeasured: true, short: "refused, not measured: " + shortParts.join("; "),
      laps: missing});
  }
  function wtSimulate(drv, comps, pits, laps, strictLaps) {
    var first = D.startLap, near = drv.nearSet, pl = D.pit, pace = drv.pace;
    var all = wtStints(comps, pits, laps, first);
    var shareIn = pl.total ? pl.inLap / pl.total : 0.5;
    var inLoss = {}, outLoss = {};
    pits.forEach(function (pit) {
      var kind = wtStopKind(pit, near);
      var total = kind === "green" ? pl.total : (kind === "neutral" ? pl.neutralTotal : 0.0);
      if (kind === "green") { inLoss[pit] = pl.inLap; outLoss[pit + 1] = pl.outLap; }
      else { inLoss[pit] = total * shareIn; outLoss[pit + 1] = total * (1 - shareIn); }
    });
    var strict = wtSet(strictLaps), missing = [], rows = [], total = 0.0;
    for (var s = 0; s < all.length; s++) {
      var compound = all[s][0], group = wtGroup(compound);
      for (var n = all[s][1]; n <= all[s][2]; n++) {
        var kinds = [], t, source;
        if (n === first && D.startValue !== null) {
          t = pace + D.startValue; source = WT_START; kinds.push(first === 1 ? "start" : "restart");
        } else if (near[n] && wtHas(D.neutral, n)) {
          t = D.neutral[n]; source = WT_NEUTRAL;
        } else if (strict[n] && !wtHas(D.cond[n], group)) {
          missing.push([n, group]);
          continue;
        } else {
          var v = wtValue(n, group);
          t = pace + v[0]; source = v[1];
        }
        if (wtHas(outLoss, n)) { t += outLoss[n]; kinds.push("out"); }
        if (wtHas(inLoss, n)) { t += inLoss[n]; kinds.push("in"); }
        total += t;
        rows.push({lap: n, compound: compound, group: group, time: t,
          kind: kinds.join("+") || "normal", source: source,
          inLoss: wtHas(inLoss, n) ? inLoss[n] : 0, outLoss: wtHas(outLoss, n) ? outLoss[n] : 0});
      }
    }
    if (missing.length) throw wtNotMeasured(missing);
    return {total: total, laps: rows};
  }
  function wtFilled(source) { return source === WT_ESTIMATED || source === WT_INTERPOLATED; }
  function wtFilledOn(result, laps) {
    var s = wtSet(laps);
    return result.laps.filter(function (r) { return s[r.lap] && wtFilled(r.source); }).length;
  }

  // switches and shift_switches
  function wtSwitches(comps, pits) {
    var out = [];
    for (var k = 0; k < pits.length; k++) {
      var a = wtGroup(comps[k]), b = wtGroup(comps[k + 1]);
      if (a === WT_SLICK && (b === WT_INTER || b === WT_WET)) out.push([k, WT_TO_WET]);
      else if ((a === WT_INTER || a === WT_WET) && b === WT_SLICK) out.push([k, WT_TO_SLICKS]);
    }
    return out;
  }
  function wtShift(real, toWet, toSlicks) {
    var found = wtSwitches(real.comps, real.pits);
    var kinds = found.map(function (f) { return f[1]; });
    if (toWet && kinds.indexOf(WT_TO_WET) < 0) throw wtRefusal("this driver never switched from " +
      "slicks to inters or wets; use --strategy to give a whole strategy");
    if (toSlicks && kinds.indexOf(WT_TO_SLICKS) < 0) throw wtRefusal("this driver never switched " +
      "from inters or wets back to slicks; use --strategy to give a whole strategy");
    var pits = real.pits.slice();
    found.forEach(function (f) { pits[f[0]] += f[1] === WT_TO_WET ? toWet : toSlicks; });
    for (var i = 1; i < pits.length; i++) {
      if (pits[i] <= pits[i - 1]) throw wtRefusal("the shift puts two stops out of order (" +
        pits[i - 1] + " then " + pits[i] + "); use --strategy to give a whole strategy");
    }
    if (pits.length && pits[0] < 1) throw wtRefusal("the shift moves a stop to lap " + pits[0] +
      ", before lap 1");
    return {comps: real.comps.slice(), pits: pits};
  }

  // compare.parse_strategy (with the driver's laps and the start lap), for the self-check
  function wtAscii(s) { return String(s).replace(/[^\x00-\x7f]/g, "?"); }
  function wtParse(text, laps, first) {
    var tokens = String(text).trim().split(/[\s,>\-]+/).filter(function (t) { return t; });
    if (!tokens.length) throw wtRefusal("empty strategy: give compounds and pit laps, " + WT_EXAMPLE);
    var comps = [], pits = [], wantCompound = true;
    tokens.forEach(function (token) {
      var word = token.toUpperCase();
      if (/^[0-9]+$/.test(token)) {
        if (!comps.length) throw wtRefusal("the strategy must start with a compound, not pit lap " +
          token + "; " + WT_EXAMPLE);
        if (wantCompound) throw wtRefusal("two pit laps in a row (" + pits[pits.length - 1] +
          " then " + token + "): put the compound fitted at lap " + pits[pits.length - 1] +
          " between them");
        pits.push(parseInt(token, 10));
        wantCompound = true;
      } else if (wtHas(NAMES, word)) {
        if (!wantCompound) throw wtRefusal("two compounds in a row (" + comps[comps.length - 1] +
          " then " + NAMES[word] + "): put the pit lap between them, e.g. '" +
          comps[comps.length - 1] + " 20 " + NAMES[word] + "'");
        comps.push(NAMES[word]);
        wantCompound = false;
      } else if (/^[0-9]*\.[0-9]+$/.test(token)) {
        throw wtRefusal("pit lap " + token + " is not a whole lap number");
      } else {
        throw wtRefusal("unknown compound '" + wtAscii(token) + "': use SOFT, MEDIUM or HARD " +
          "(or S, M, H)");
      }
    });
    if (wantCompound) throw wtRefusal("the strategy ends with pit lap " + pits[pits.length - 1] +
      ": add the compound fitted at that stop, " + WT_EXAMPLE);
    for (var i = 1; i < pits.length; i++) {
      if (pits[i] <= pits[i - 1]) throw wtRefusal("pit laps must go up: " + pits[i - 1] + " then " + pits[i]);
    }
    pits.forEach(function (lap) {
      if (lap < 1) throw wtRefusal("pit lap " + lap + " is before lap 1");
      if (lap < first) throw wtRefusal("pit lap " + lap + " is before the restart on lap " + first +
        ": lap 1 was neutralised, so the race is simulated from lap " + first + " and the first " +
        "compound is the tyre at the restart");
      if (lap >= laps) throw wtRefusal("pit lap " + lap + " is out of range: the driver completed " +
        laps + " laps, so pit laps (in-laps) must be " + first + " to " + (laps - 1));
    });
    return {comps: comps, pits: pits};
  }

  // the command line's what-if path (driver_report)
  function wtReal(drv) { return {comps: drv.real[0], pits: drv.real[1]}; }
  function wtWhatIf(drv, make, strict) {
    var laps = drv.laps, first = D.startLap, real = wtReal(drv);
    var mine = make(real);
    wtCheckLaps(mine.pits, laps, first);
    var newTyre = wtTyreChanges(real, mine, laps, first);
    var result = wtSimulate(drv, mine.comps, mine.pits, laps, strict ? newTyre : []);
    return {mine: mine, result: result, newTyre: newTyre, filled: wtFilledOn(result, newTyre)};
  }
  function wtCase(c) {
    if (c[0] === "s") return function () { return {comps: c[1], pits: c[2]}; };
    if (c[0] === "w") return function (real) { return wtShift(real, c[1], c[2]); };
    return function (real, drv) { return wtParse(c[1], drv.laps, D.startLap); };
  }

  // the self-check against the Python outcomes embedded in the page
  function wtSelfCheck() {
    var n = 0, ok = 0, worst = null;
    D.drivers.forEach(function (drv) {
      drv.checks.forEach(function (c) {
        n += 1;
        var strict = c[c.length - 2], want = c[c.length - 1], make = wtCase(c), got, good;
        if (typeof want === "number") want = D.messages[want];
        try {
          var w = wtWhatIf(drv, function (real) { return make(real, drv); }, strict);
          got = [w.result.total, w.filled];
        } catch (e) { got = String(e.message); }
        if (typeof want === "string") good = got === want;
        else good = typeof got !== "string" && Math.abs(got[0] - want[0]) <= D.tolerance && got[1] === want[1];
        if (good) ok += 1;
        else if (!worst) worst = {who: drv.code, what: JSON.stringify(c.slice(0, c.length - 1)),
          got: typeof got === "string" ? got : got[0].toFixed(6) + " s, " + got[1] + " filled",
          want: typeof want === "string" ? want : want[0].toFixed(6) + " s, " + want[1] + " filled"};
      });
    });
    if (n > 0 && ok === n) {
      checkLine.className = "check ok";
      checkLine.textContent = "Self-check: " + ok + " of " + n + " what-ifs match the Python " +
        "wet simulator (totals within " + D.tolerance + " s, filled laps and refusals exactly).";
    } else {
      checkLine.className = "check bad";
      checkLine.textContent = "Self-check FAILED: only " + ok + " of " + n + " what-ifs match the " +
        "Python wet simulator" + (worst ? "; first miss: " + worst.who + " " + worst.what +
        ": page " + worst.got + ", Python " + worst.want : "") + ". Do not trust the numbers on " +
        "this page.";
    }
    return ok === n;
  }

  // ---- a wet race on the page: the wet simulator's own laps, in the shape the chart, the strip
  // and the track view read (no wear: the cards leave it out)
  function wtShape(drv, comps, pits, ages, res) {
    var firsts = [D.startLap].concat(pits.map(function (p) { return p + 1; })), k = 0;
    var rows = res.laps.map(function (r) {
      while (k + 1 < firsts.length && r.lap >= firsts[k + 1]) k++;
      return {lap: r.lap, compound: r.compound, group: r.group, age: (ages[k] || 0) + r.lap - firsts[k],
        time: r.time, kind: r.kind, source: r.source, filled: wtFilled(r.source), start: 0,
        inLoss: r.inLoss, outLoss: r.outLoss, base: r.time - r.inLoss - r.outLoss};
    });
    var stints = comps.map(function (c, s) {
      var last = s < pits.length ? pits[s] : drv.laps, time = 0;
      rows.forEach(function (r) { if (r.lap >= firsts[s] && r.lap <= last) time += r.time; });
      return {compound: c, first: firsts[s], last: last, age0: ages[s] || 0, time: time};
    });
    return {total: res.total, laps: rows, stints: stints};
  }
  function wtRealRun(drv) {
    if (!drv.wtReal) drv.wtReal = wtShape(drv, drv.real[0], drv.real[1], drv.real[2],
      wtSimulate(drv, drv.real[0], drv.real[1], drv.laps, []));
    return drv.wtReal;
  }
  // the command line's refusal, with its flag named as this page's box
  function wtSays(text) {
    return String(text).replace("(--allow-filled permits it, with a warning)",
      "(\"Allow filled laps\" permits it, with a warning)").replace(/; use --strategy to give a whole strategy$/, "");
  }
  function wtSourceText(row) {
    if (row.source === WT_START) return D.startLap === 1 ? "start lap" : "restart lap";
    if (row.source === WT_NEUTRAL) return "safety car / VSC / red flag: field's time";
    if (row.source === WT_MEASURED) return "measured";
    return "FILLED (" + row.source + ")";
  }
  // laps as runs: [36, 37, 38, 44, 45] -> "36-38 and 44-45"
  function wtRuns(laps) {
    var out = [], a = null, b = null;
    laps.concat([null]).forEach(function (n) {
      if (a !== null && n === b + 1) { b = n; return; }
      if (a !== null) out.push(a === b ? String(a) : a + "-" + b);
      a = b = n;
    });
    return out.length > 1 ? out.slice(0, -1).join(", ") + " and " + out[out.length - 1] : out[0];
  }
  function wtSpan(c) { var lo = Math.min.apply(null, c), hi = Math.max.apply(null, c); return lo === hi ? String(lo) : lo + " to " + hi; }
  // a strict-mode refusal in a few words: which laps, and how many cars ran each tyre then
  function wtBrief(error) {
    return WT_GROUPS.map(function (g) {
      var laps = error.laps.filter(function (m) { return m[1] === g; }).map(function (m) { return m[0]; }), others = [];
      if (!laps.length) return null;
      WT_GROUPS.forEach(function (o) {
        var c = laps.map(function (n) { return wtCars(n, o); });
        if (o !== g && Math.max.apply(null, c) > 0) others.push(wtSpan(c) + " on " + WT_PLURAL[o]);
      });
      return {laps: WT_PLURAL[g] + " on lap" + (laps.length > 1 ? "s " : " ") + wtRuns(laps),
        why: wtSpan(laps.map(function (n) { return wtCars(n, g); })) + " cars ran a clean lap on " + WT_PLURAL[g] +
          " then, and " + D.minCars + " are needed" + (others.length ? " (" + others.join(", ") + ")" : "")};
    }).filter(function (x) { return x; });
  }
  // hopeless: why the same strategy is refused with filled laps allowed too (null when the box would run it)
  function wtRefused(bad, error, hopeless) {
    var inv = $("invalid"), msg = bad.length ? bad.join(" ") : error.message, brief = error && error.notMeasured ? wtBrief(error) : null;
    clear(inv);
    inv.appendChild(el("p", null, bad.length ? "No result: fix the problem below first." : brief ?
      "Refused (strict mode, the default): your tyre differs from the real race on laps that are not measured." :
      "Refused: the wet model cannot run this strategy."));
    var ul = el("ul");
    (bad.length ? bad : brief ? brief.map(function (b) { return b.laps.charAt(0).toUpperCase() + b.laps.slice(1) +
      ": " + b.why + "."; }) : [wtSays(error.message)]).forEach(function (b) { ul.appendChild(el("li", null, b)); });
    inv.appendChild(ul);
    if (brief) {
      inv.appendChild(el("p", "note", hopeless ? "\"Allow filled laps\" would not help here: " +
        hopeless.replace(D.race + ": ", "") + "." : "Tick \"Allow filled laps\" to run it anyway: those laps are " +
        "then filled from nearby laps or from the slick time, with a warning."));
      var more = el("details", "quiet");
      more.appendChild(el("summary", null, "As python -m f1sim.wet says it"));
      more.appendChild(el("p", null, wtSays(error.message)));
      inv.appendChild(more);
    }
    inv.hidden = false;
    $("refusal-line").textContent = msg;
    var at = $("strip-msg");
    if (at) {
      at.textContent = "Refused: " + (brief ? brief.map(function (b) { return b.laps; }).join("; ") + " not measured" :
        wtSays(msg).replace(D.race + ": ", "")) + ". The cars show the last strategy that ran.";
      at.hidden = false;
    }
  }
  function wtUpdate() {
    var drv = state.drv, comps = state.comps.slice(), pits = state.pits.slice();
    inputs.legend.forEach(function (span, k) { span.textContent = stintLaps(k); });
    var bad = problems(drv, comps, pits), run = null, error = null;
    if (!bad.length) {
      try { run = wtWhatIf(drv, function () { return {comps: comps, pits: pits}; }, !state.allowFilled); }
      catch (e) { error = e; }
    }
    if (bad.length || error) {
      var hopeless = null;
      if (error && error.notMeasured) {
        try { wtWhatIf(drv, function () { return {comps: comps, pits: pits}; }, false); }
        catch (e) { hopeless = e.message; }
      }
      wtRefused(bad, error, hopeless);
      $("wt-more").hidden = true;
      $("verdict").textContent = bad.length ? "No result." : "Refused.";
      $("verdict").className = "verdict";
      $("verdict-sub").textContent = bad.length ? "Fix the strategy first (see above)." : "The wet model will not " +
        "run this strategy: see why above.";
      $("filled-warning").hidden = true; $("scale").textContent = "";
      tkHide();
      drawStrip();
      return;
    }
    $("invalid").hidden = true; $("refusal-line").textContent = "";
    if ($("strip-msg")) $("strip-msg").hidden = true;
    $("output").hidden = false; $("wt-more").hidden = false;
    writeHash();
    var ages = yourAges(drv, comps);
    var real = wtRealRun(drv), mine = wtShape(drv, comps, pits, ages, run.result);
    var delta = mine.total - real.total, gain = -delta;
    var same = sameList(comps, drv.real[0]) && sameList(pits, drv.real[1]);
    var changed = [];
    for (var i = 0; i < real.laps.length; i++) {
      if (Math.abs(real.laps[i].time - mine.laps[i].time) > 1e-9) changed.push(real.laps[i].lap);
    }
    var newSet = wtSet(run.newTyre);
    var filled = mine.laps.filter(function (r) { return newSet[r.lap] && r.filled; }).map(function (r) { return r.lap; });
    var filledSet = wtSet(filled);
    var measuredChanged = changed.filter(function (n) { return !filledSet[n]; });
    var verdict;
    if (same) verdict = "This is the real strategy.";
    else if (Math.abs(delta) < 0.05) verdict = "The same time as the real strategy (within 0.05 s).";
    else verdict = Math.abs(delta).toFixed(1) + " s " + (delta > 0 ? "slower" : "faster") + " than the real strategy.";
    $("verdict").textContent = verdict;
    $("verdict").className = "verdict" + (same || Math.abs(delta) < 0.05 ? "" : delta > 0 ? " slow" : " fast");
    $("verdict-sub").textContent = same ? "Both simulated by the wet-race model for " + drv.code + " over " +
      drv.laps + " laps. Drag a stop on the strip under the track, or change a tyre, to compare." :
      "Your strategy is " + wtF2(Math.abs(gain)) + " s " + (gain >= 0 ? "faster" : "slower") +
      " than the real one, both simulated (" + changed.length + " laps differ; " + run.newTyre.length +
      " on a different tyre type).";
    var warn = $("filled-warning");
    warn.textContent = filled.length ? "WARNING: this result rests on " + filled.length +
      " filled lap(s) (not measured: " + filled.join(", ") + ") where your tyre differs from " +
      "the real one. Filled values can be off by many seconds a lap; treat the answer as a " +
      "guess." : "";
    warn.hidden = !filled.length;
    var scale = $("scale");
    if (same) scale.textContent = "";
    else if (D.perLap !== null) {
      var s = D.perLap * measuredChanged.length;
      var text = "Rough scale, measured laps only: the holdout misses this race by " +
        wtF2(D.perLap) + " s per lap (mean abs); over " + measuredChanged.length + " changed " +
        "measured laps that is about " + s.toFixed(1) + " s";
      if (filled.length) text += "; the " + filled.length + " filled lap(s) have no error figure.";
      else text += Math.abs(gain) < s ? ", more than the difference: too close to call." : ".";
      scale.textContent = text;
    } else scale.textContent = "No rough scale: the holdout could not test any driver at this race.";
    $("yours").textContent = "Yours: " + label(comps, pits) + ", simulated " + wtF2(mine.total) + " s" +
      (same ? " (the real strategy)" : "");

    var nums = $("numbers");
    clear(nums);
    headRow(nums, ["", "Strategy", "Stops", "Total, s"], [false, false, true, true]);
    [["Your strategy, simulated", label(comps, pits), pits.length, wtF2(mine.total), ""],
     ["Real strategy, simulated", label(drv.real[0], drv.real[1]), drv.real[1].length, wtF2(real.total), ""],
     ["Difference, yours minus real", "", "", wtSigned(delta, 2), "diff"],
     ["Real race (sum of real lap times)", label(drv.real[0], drv.real[1]), drv.real[1].length, wtF2(drv.realTotal), ""]
    ].forEach(function (r) {
      var tr = el("tr", r[4] || null);
      cell(tr, r[0], "wrap"); cell(tr, r[1], "wrap"); cell(tr, String(r[2]), "n"); cell(tr, r[3], "n");
      nums.appendChild(tr);
    });
    var missing = drv.missing.length ? " (no real time for lap(s) [" + drv.missing.join(", ") + "])" : "";
    $("vs-real").textContent = "Real strategy: real " + wtF2(drv.realTotal) + " s, simulated " +
      wtF2(real.total) + " s, error " + wtSigned(real.total - drv.realTotal, 2) + " s" + missing + ".";
    var notes = $("driver-notes");
    clear(notes);
    drv.notes.forEach(function (n) { notes.appendChild(el("li", null, n)); });
    notes.hidden = !drv.notes.length;

    var counts = {}, filledAll = [];
    mine.laps.forEach(function (r) {
      counts[r.source] = (counts[r.source] || 0) + 1;
      if (r.filled) filledAll.push(r.lap);
    });
    $("sources").textContent = "Your laps: " + (counts[WT_MEASURED] || 0) + " measured, " +
      filledAll.length + " filled" + (filledAll.length ? " (lap " + filledAll.join(", ") + ")" : "") +
      ", " + (counts[WT_NEUTRAL] || 0) + " safety car / VSC / red flag, " + (counts[WT_START] || 0) +
      " start. Measured = " + D.minCars + "+ cars ran a clean lap on that tyre type that lap.";
    var table = $("laps");
    clear(table);
    headRow(table, ["Lap", "Real tyre", "Yours", "Real s", "Sim real", "Sim yours", "Source (yours)"],
      [true, false, false, true, true, true, false]);
    var changedSet = wtSet(changed);
    for (var j = 0; j < mine.laps.length; j++) {
      var a = real.laps[j], b = mine.laps[j], t = drv.realTimes[a.lap - D.startLap];
      var cls = (b.filled ? "filled" : "") + (changedSet[b.lap] ? " changed" : "");
      var tr = el("tr", cls.trim() || null);
      cell(tr, String(a.lap), "n lap");
      cell(tr, a.compound); cell(tr, b.compound);
      cell(tr, t === null || t === undefined ? "-" : wtF2(t), "n");
      cell(tr, wtF2(a.time), "n"); cell(tr, wtF2(b.time), "n");
      cell(tr, wtSourceText(b) + (b.kind !== "normal" ? ", " + b.kind + "-lap" : ""));
      table.appendChild(tr);
    }
    var tables = $("stint-tables");
    clear(tables);
    tables.appendChild(stintTable("Your strategy, simulated", comps, pits, mine));
    tables.appendChild(stintTable("Real strategy, simulated", drv.real[0], drv.real[1], real));
    wtSwitchTable();
    lastRun = {drv: drv, mine: mine, real: real, pits: pits, delta: delta};
    drawChart();
    drawStrip();
    tkChanged();
  }

  // the command line's switch table: each real switch moved alone, -5 to +5 laps
  function wtSwitchTable() {
    var drv = state.drv, laps = drv.laps, first = D.startLap, real = wtReal(drv), realRun = wtRealRun(drv);
    var box = $("switch-tables");
    clear(box);
    var found = wtSwitches(real.comps, real.pits);
    if (!found.length) {
      box.appendChild(el("p", "note", "No switch between slicks and inters/wets in " + drv.code +
        "'s real strategy; change a tyre above to try one."));
      return;
    }
    found.forEach(function (f) {
      var k = f[0], kind = f[1];
      box.appendChild(el("h3", null, "Switch " + kind + " on lap " + real.pits[k] + ", moved alone"));
      var scroll = el("div", "scroll"), table = el("table");
      headRow(table, ["Pit lap", "Shift", "Total s", "Gain s", "Filled laps", ""],
        [true, true, true, true, true, false]);
      for (var shift = -D.shiftRange; shift <= D.shiftRange; shift++) {
        var pits = real.pits.slice();
        pits[k] += shift;
        var broken = false;
        for (var i = 1; i < pits.length; i++) if (pits[i] <= pits[i - 1]) broken = true;
        if (broken || pits[k] < Math.max(first, 1) || pits[k] >= laps) continue;
        var other = {comps: real.comps, pits: pits}, text = null, res = null;
        try {
          var strict = state.allowFilled ? [] : wtTyreChanges(real, other, laps, first);
          res = wtSimulate(drv, other.comps, other.pits, laps, strict);
        } catch (e) {
          text = e.notMeasured ? e.short : String(e.message).split(": ").slice(1).join(": ") || e.message;
        }
        var tr = el("tr", shift === 0 ? "diff" : null);
        cell(tr, String(pits[k]), "n");
        cell(tr, wtSigned(shift, 0), "n");
        if (text !== null) {
          var c = cell(tr, text, "wrap x");
          c.colSpan = 3;
          cell(tr, "");
        } else {
          cell(tr, wtF2(res.total), "n");
          cell(tr, wtSigned(realRun.total - res.total, 2), "n");
          cell(tr, String(wtFilledOn(res, wtTyreChanges(real, other, laps, first))), "n");
          var td = el("td"), b = el("button", "try", "Try " + wtSigned(shift, 0));
          b.type = "button";
          b.setAttribute("aria-label", "Try switch " + kind + " on lap " + pits[k]);
          b.addEventListener("click", wtTry(pits));
          td.appendChild(b);
          tr.appendChild(td);
        }
        table.appendChild(tr);
      }
      scroll.appendChild(table);
      box.appendChild(scroll);
    });
  }
  function wtTry(pits) { return function () { linkMessage(""); setStrategy(state.drv.real[0], pits); }; }
"""


def _condition_html(data: dict) -> str:
    rows = data["conditionRows"]
    if not rows:
        return ""
    head = ("<tr><th class=\"n\">Lap</th><th class=\"n\">Slick s</th><th class=\"n\">cars</th>"
            "<th class=\"n\">Inter s</th><th class=\"n\">cars</th><th class=\"n\">Wet s</th>"
            "<th class=\"n\">cars</th><th class=\"n\">Inter-slick</th><th>Note</th></tr>\n")
    body = []
    for n, cells, gap, note in rows:
        if cells is None:
            body.append(f"<tr><td class=\"n\">{n}</td><td colspan=\"8\">{_esc(note)}</td></tr>\n")
            continue
        tds = []
        for value, cars, how in cells:
            text = "-" if value is None else (("~" if how == "f" else "") + f"{value:.2f}")
            cls = {"m": "n", "f": "n f", "x": "n x"}[how]
            tds.append(f"<td class=\"{cls}\">{text}</td><td class=\"n\">{cars}</td>")
        gap_text = "-" if gap is None else f"{gap:+.2f}"
        body.append(f"<tr><td class=\"n\">{n}</td>{''.join(tds)}<td class=\"n\">{gap_text}</td>"
                    f"<td>{_esc(note)}</td></tr>\n")
    return ("<details class=\"more\"><summary><h2>Track condition lap by lap</h2></summary>\n"
            "<p class=\"note\">A typical driver's lap time on each tyre type, from 3 laps "
            "before the first wet-tyre lap to 3 after the last. Cars = clean laps it was "
            f"measured from ({data['minCars']} needed); ~ = filled, not measured; - = cannot "
            "be simulated.</p>\n<div class=\"scroll\"><table>\n" + head + "".join(body) +
            "</table></div>\n</details>\n")


def wet_main_html(data: dict, menu: str = "", about: str = "") -> str:
    """What is inside the page's <main> for a wet race: the dry page's layout
    (``f1sim.web.main_html``) with the wet model's controls and texts."""
    from f1sim.web_track import track_section
    race = data["race"]
    acc = data["accuracy"]
    pit = data["pit"]
    red, held = stoppage(data)
    little = little_changes(data)
    p = []
    p.append(f"<header class=\"top\"><h1>Try a strategy: {_esc(race)}</h1>{menu}\n"
             "<p class=\"muted\">A wet race: change the stops or the tyres, then watch both "
             "strategies race.</p></header>\n")
    p.append("<p id=\"noscript-msg\" class=\"error\">This page needs JavaScript to run the "
             "simulator.</p>\n")
    p.append("<div id=\"app\" hidden>\n<section class=\"panel\" aria-labelledby=\"h-edit\">\n"
             "<h2 id=\"h-edit\">Your strategy</h2>\n"
             "<div class=\"field\"><label for=\"driver\">Driver</label>"
             "<select id=\"driver\"></select></div>\n"
             "<div class=\"field\"><button type=\"button\" id=\"reset\">Reset to real</button></div>\n"
             "<details class=\"quiet\"><summary>The real strategy</summary>"
             "<p id=\"real-line\"></p></details>\n"
             "<p id=\"link-msg\" class=\"error\" role=\"alert\" hidden></p>\n"
             + (f"<p class=\"note plain\">{_esc(little)}</p>\n" if little else "")
             + "<div class=\"field\"><label for=\"stops\">Pit stops</label>"
             "<select id=\"stops\"></select></div>\n"
             "<div id=\"stints\"></div>\n"
             "<div class=\"check-row\"><input type=\"checkbox\" id=\"allow-filled\" "
             "aria-describedby=\"filled-help\"><label for=\"allow-filled\">Allow filled laps"
             "</label></div>\n"
             "<details class=\"quiet\"><summary>Strict mode and filled laps</summary>"
             "<p id=\"filled-help\">Off (strict mode, the default): on every lap where your "
             "tyre type differs from the real race, the track condition must be measured "
             f"({data['minCars']}+ cars on a clean lap on that tyre type), or the page refuses "
             "and names the laps. On: such laps are filled from nearby laps or from the slick "
             "time, with a warning; a filled value can be many seconds off and then decides "
             "the answer. It is <code>--allow-filled</code> of <code>python -m f1sim.wet</code>."
             "</p></details>\n"
             "<details class=\"quiet\"><summary>Limits on laps and tyres</summary><p>A pit lap "
             "is the in-lap, the lap that ends in the pit lane. Up to 3 stops (more if the real "
             "strategy had more). Soft, medium and hard are pooled as slicks: the same time. "
             "There is no tyre wear in the wet model, so a stop that keeps the same tyre type "
             "only costs its pit loss. Slicks on a lap when almost nobody ran them are always "
             "refused.</p></details>\n"
             "</section>\n")
    trust = []
    if acc["replay"] is not None:
        trust.append(f"the real strategies replayed miss the real race times by "
                     f"{acc['replay']:.1f} s on average ({acc['replayGreen']:.1f} s on green "
                     f"laps; {acc['replayN']} drivers, in-sample)")
    if acc["holdoutPerLap"] is not None:
        trust.append(f"a holdout (conditions measured without the driver) misses by "
                     f"{acc['holdoutPerLap']:.2f} s per lap ({acc['holdoutN']} drivers)")
    else:
        trust.append("no driver could be held out to test it")
    p.append("<section class=\"result\" aria-label=\"Result\">\n"
             "<div id=\"invalid\" class=\"error\" role=\"alert\" hidden></div>\n"
             "<p id=\"refusal-line\" hidden></p>\n"
             "<div id=\"output\" aria-live=\"polite\">\n"
             "<p id=\"verdict\" class=\"verdict\"></p>\n"
             "<p id=\"verdict-sub\" class=\"muted\"></p>\n"
             "<p id=\"filled-warning\" class=\"warnbox\" role=\"alert\" hidden></p>\n"
             "<p id=\"scale\" class=\"note\"></p>\n"
             f"{track_section(data)}"
             "<ul id=\"warnings\" class=\"warnings\" hidden></ul>\n"
             "<div id=\"wt-more\">\n"
             "<details class=\"more\" open><summary><h2>Race totals</h2></summary>\n"
             "<div class=\"scroll\"><table id=\"numbers\"></table></div>\n"
             "<p id=\"yours\" class=\"note\"></p>\n"
             "<p id=\"vs-real\" class=\"note\"></p>\n"
             "<ul id=\"driver-notes\" class=\"notes note\" hidden></ul></details>\n"
             "<details class=\"more\" open><summary><h2>Running gap</h2></summary>\n<div class=\"legend\">"
             "<span><i class=\"key text\"></i>Gap</span>"
             "<span><i class=\"key ring\"></i>Your lap filled, not measured</span>"
             "<span><i class=\"key s1 pit\"></i>Real strategy pit stop (triangle at the "
             "bottom)</span>"
             "<span><i class=\"key s2 pit\"></i>Your pit stop (triangle at the top)</span>"
             "</div>\n<figure><svg id=\"chart\" class=\"chart wide\" viewBox=\"0 0 800 340\" "
             "role=\"img\" aria-label=\"Running gap by lap\"></svg>"
             "<figcaption>Your strategy minus the real strategy, both simulated, added up lap "
             "by lap. Above zero: yours is behind. Hover or tap a point for its value."
             "</figcaption></figure></details>\n"
             "<details class=\"more\"><summary><h2>Lap by lap</h2></summary>\n"
             "<p id=\"sources\" class=\"note\"></p>\n"
             "<div class=\"scroll\"><table id=\"laps\"></table></div>\n"
             "<p class=\"note\">* = lap differs from the real strategy. Filled laps are in the "
             "warning colour.</p></details>\n"
             "<details class=\"more\"><summary><h2>Switch laps</h2></summary>\n"
             "<p class=\"note\">Each real switch between slicks and inters or wets moved alone by "
             f"-{data['shiftRange']} to +{data['shiftRange']} laps, other stops kept (the "
             "command line's driver table). Gain = simulated real minus this; + is faster. "
             "It follows the Allow filled laps box.</p>\n"
             "<div id=\"switch-tables\"></div></details>\n"
             "<details class=\"more\"><summary><h2>Stints</h2></summary>\n<div id=\"stint-tables\"></div>\n"
             "<p class=\"note\">Times include the pit loss on in- and out-laps. Tyre age is in "
             "laps on that set (0 is a new set); the wet model has no tyre wear, so it does not "
             "change the time.</p></details>\n"
             "<details class=\"more\"><summary><h2>In traffic</h2></summary>\n<p class=\"note\">"
             "Not for a wet race: the traffic model (dirty air, passing) was measured on dry "
             "races only, so here each car runs alone.</p></details>\n"
             "</div>\n</div>\n</section>\n</div>\n")
    p.append("<details class=\"more\"><summary><h2>Model notes</h2></summary>\n<ul class=\"note\">\n"
             f"<li>{_esc(pit['greenText'])}.</li>\n<li>{_esc(pit['neutralText'])}.</li>\n")
    for text in data["relationText"]:
        p.append(f"<li>Filling inters or wets from slicks: {_esc(text)}.</li>\n")
    for w in data["warnings"]:
        p.append(f"<li>{_esc(w)}</li>\n")
    p.append("</ul></details>\n")
    p.append(_condition_html(data))
    p.append("<details class=\"more\"><summary><h2>Drivers left out</h2></summary>\n")
    if data["skipped"]:
        p.append("<ul class=\"note\">\n")
        for who, reason in data["skipped"]:
            p.append(f"<li>{_esc(who)}: {_esc(reason)}</li>\n")
        p.append("</ul>\n")
    else:
        p.append("<p class=\"note\">None: every classified driver is here.</p>\n")
    cross = "; ".join(f"inters {'faster' if way == 'faster' else 'slower again'} from lap {n}"
                      for n, way in data["crossovers"]) or "none measured"
    p.append("</details>\n<details class=\"more\" open><summary><h2>About this page</h2></summary>\n")
    p.append(f"<p class=\"muted\">{data['raceLaps']} laps, simulated "
             f"{_esc(data['startText'])}. {data['wetLaps']} laps on inters or wets. "
             f"Crossover (inters vs slicks, measured laps): {_esc(cross)}. A green-flag stop "
             f"costs {pit['total']:.2f} s.</p>\n")
    if red:
        stop = (f"The red flag ({_esc(_laps_text(red))}) is in the race time: those laps take "
                "the field's median time, the stoppage included, and a stop then is free. ")
        if held:
            stop += (f"In the track view, {_esc(_laps_text(held))} holds the stoppage "
                     f"({max(_neutral(data, n) for n in held):.0f} s in the field's median): "
                     "the cars drive it at about a safety car's pace and then stand in a queue at "
                     "the line for the rest of it, where in reality they waited in the pit lane. "
                     "The lap times and totals are unchanged. ")
    else:
        stop = ""
    p.append("<div class=\"about\"><p><b>What this is.</b> The wet-race model of "
             "<code>python -m f1sim.wet</code>, on this race: lap time = driver pace + track "
             "condition for that lap and tyre type (slick, inter or wet), both measured from "
             "the whole field. It is rougher than the dry model, and the numbers come from the "
             f"race itself, in hindsight. Here, {_esc('; '.join(trust))}. Not in it: tyre wear, "
             "traffic, the slick compounds apart, and the dry page's model's best and weather "
             "what-if. Safety car and VSC laps take the field's median lap time. "
             f"{stop}</p>"
             + (f"<p>{_esc(little)}</p>" if little else "")
             + "<p>The rain and the wet road in the track view are an illustration, not "
             "measured: they follow OpenF1's rain readings (only yes or no) and the share of "
             "cars on inters or wets, lap by lap.</p>"
             "<p>Unofficial fan project, not associated with Formula 1, the FIA or any team. "
             "Race data from OpenF1 (openf1.org), licensed CC BY-NC-SA 4.0: for non-commercial "
             "use only. This page was made on your computer and loads nothing from the "
             f"internet.</p>{about}</div>\n")
    p.append("</details>\n")
    p.append("<footer>\n<p id=\"selfcheck\" class=\"check bad\">Self-check: not run (JavaScript "
             "is off or failed), so the numbers cannot be trusted.</p>\n"
             "<p class=\"note\">The self-check reruns, on this page, what-ifs that the Python "
             "wet simulator worked out for each driver (the real strategy, every switch moved "
             "-5 to +5 laps, a random sample and some typed strategies, strict and with filled "
             "laps allowed): the totals, the filled-lap counts and the exact text of every "
             "refusal must match. The address bar holds a link to the strategy on screen, e.g. "
             "#driver=LEC&amp;s=M-22-I-37-S.</p>\n"
             "<p class=\"note\">Unofficial fan project. Data: OpenF1, CC BY-NC-SA 4.0 "
             "(non-commercial).</p>\n</footer>\n")
    return "".join(p)


def render_wet_page(data: dict) -> str:
    """One self-contained HTML page from ``build_wet_page_data``: the page of
    ``f1sim.web.render_page``, which runs a wet race's data with the wet model."""
    from f1sim.web import render_page
    return render_page(data)


def wet_summary(data: dict) -> str:
    """A few plain lines about what the page holds."""
    checks = sum(len(d["checks"]) for d in data["drivers"])
    refusals = sum(1 for d in data["drivers"] for c in d["checks"] if isinstance(c[-1], int))
    t = data.get("track")
    lines = [f"Wet race page: {_ascii(data['race'])}, {data['raceLaps']} laps",
             f"{len(data['drivers'])} drivers: "
             + (", ".join(d["code"] for d in data["drivers"]) or "none"),
             f"{checks} self-check what-ifs from the Python wet simulator "
             f"({checks - refusals} totals, {refusals} refusals)",
             (f"track view: {t['length']} m, from {_ascii(t['driver'])}'s lap {t['lapNumber']}, "
              f"{'with' if t['pit'] else 'without'} a pit lane" if t else
              f"track view: not available ({_ascii(data.get('trackNote') or 'left out')})")]
    if data["skipped"]:
        lines.append("Left out:")
        lines += [f"  {_ascii(who)}: {_ascii(reason)}" for who, reason in data["skipped"]]
    return "\n".join(lines)


def write_wet_page(race: Race, path: str | Path, force: bool = False, borrow=None,
                   client: OpenF1Client | None = None) -> int:
    """The command line's ``--html``: build (with the track view, from the local cache or a
    few small downloads the first time), print a summary, write. Returns the exit code.
    Raises like ``build_wet_page_data``."""
    from f1sim.track import build_track
    from f1sim.web import write_page
    from f1sim.web_livery import LOGO_FOLDER
    track, note = None, ""
    try:
        track = build_track(race, client or OpenF1Client())
    except (ValueError, OpenF1Error) as error:
        note = str(error)
    data = build_wet_page_data(race, borrow=borrow, track=track, track_note=note,
                               logos=LOGO_FOLDER)
    print(wet_summary(data))
    if not data["drivers"]:
        print("No driver can be simulated, so there is no page to write.")
        return 1
    page = render_wet_page(data)
    try:
        written = write_page(page, path, force=force)
    except FileExistsError:
        print(f"{_ascii(str(path))} already exists; add --force to overwrite it.")
        return 1
    print(f"\nWrote {_ascii(str(written))} ({len(page.encode('utf-8')) / 1024:.0f} KB). It is "
          "made from your local race cache; do not commit it (OpenF1 data is CC BY-NC-SA, "
          "non-commercial).")
    return 0
