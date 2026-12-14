"""Write one static web page to try switch laps for a wet race in the browser.

The wet sibling of ``f1sim.web``: plain HTML with inline CSS and JavaScript,
no frameworks, no external files and no network requests (a
Content-Security-Policy in the page blocks them). It embeds what
``f1sim.wet.WetSimulator`` needs, as JSON: the measured track condition per
lap and tyre type (and how many cars it came from), the fill relations, the
safety car / VSC / red flag lap times, the pit loss, and per driver the pace,
neutral laps, real strategy and real lap times. The JavaScript recomputes
``WetSimulator.simulate`` with the same fill rules and the same strict mode
as ``python -m f1sim.wet`` (it refuses with the same reasons; a checkbox does
what ``--allow-filled`` does), and on load checks itself against outcomes
from Python: totals and filled-lap counts within ``CHECK_TOLERANCE``, and the
exact text of every refusal.

The page is made on your machine from the local race cache and is not meant
to be committed: OpenF1 data is CC BY-NC-SA (non-commercial).

Usage:
    from f1sim.web_wet import build_wet_page_data, render_wet_page
    from f1sim.web import write_page

    write_page(render_wet_page(build_wet_page_data(race)), "silverstone.html")

Command line (in ``f1sim.wet``):
    python -m f1sim.wet 2024 Silverstone --html silverstone.html
"""

from __future__ import annotations

import random
from pathlib import Path

from f1sim.compare import _esc
from f1sim.data import Race
from f1sim.sim import (Strategy, _ascii, _by_position, _not_classified, _who, completed_laps,
                       real_strategy, span_lap_times)
from f1sim.tyres import DRY_COMPOUNDS, MIN_DRIVER_LAPS
from f1sim.web import _PAGE_CSS, _csp_hash, embed_json, write_page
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


def build_wet_page_data(race: Race, borrow=None, seed: int = 1,
                        samples: int = SAMPLES) -> dict:
    """Everything the page embeds, as plain JSON-ready values.

    Drivers: classified finishers with a fitted pace whose real strategy can
    be simulated; every other driver is in ``skipped`` with the reason. Each
    driver's ``checks`` are what-if outcomes from Python (``what_if``):
    ["s", compounds, pit laps, strict, outcome] for the real strategy and a
    seeded random sample, ["w", to_wet, to_slicks, strict, outcome] for
    switch shifts, and ["p", text, strict, outcome] for strategy texts; an
    outcome is [total, filled laps] or the refusal's index in ``messages``.
    ``borrow``: as for ``f1sim.wet.estimate_wet_pit_loss`` (default
    ``lazy_borrow``, as on the command line). Raises ValueError for a race
    with no wet-tyre laps or nothing to fit."""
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
    return {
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


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------

_WET_CSS = _PAGE_CSS + """
.refusal { border: 2px solid var(--bad); border-radius: 8px; padding: 6px 12px; }
.refusal p { margin: 0.3em 0; }
.warnbox { color: var(--warn); font-weight: 600; }
fieldset.shift { border: 1px solid var(--grid); border-radius: 8px; margin: 8px 0;
  padding: 4px 12px 10px; }
input[type=text] { flex: 1 1 220px; min-width: 0; }
input[type=checkbox] { width: 22px; height: 22px; min-height: 0; margin: 0; accent-color: var(--s2); }
.check-row { display: flex; align-items: center; gap: 10px; margin: 0.6em 0; }
.check-row label { font-weight: 600; }
tr.filled td { color: var(--warn); }
tr.changed td.lap::after { content: " *"; }
td.f { color: var(--warn); }
td.x { color: var(--muted); }
details { margin: 0.8em 0; }
summary { cursor: pointer; font-weight: 600; min-height: 32px; }
button.try { min-height: 32px; padding: 2px 10px; }
svg .ring { fill: var(--bg); stroke: var(--s2); stroke-width: 2; }
.key.ring { width: 10px; height: 10px; border: 2px solid var(--s2); border-radius: 50%; }
"""

# The simulator below mirrors f1sim.wet.WetSimulator.simulate, the fill rules
# of WetModel.value, strict mode, shift_switches, compare.parse_strategy and the
# command line's what-if text, operation for operation and message for message.
_WET_JS = r"""
(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  var checkLine = $("selfcheck");
  window.addEventListener("error", function (e) {
    checkLine.className = "check bad";
    checkLine.textContent = "The page script failed (" + e.message + "). Do not trust the " +
      "numbers on this page.";
  });
  var D = JSON.parse($("f1-data").textContent);
  var svg = $("chart");
  var SVG_NS = svg.namespaceURI;
  var SLICK = "SLICK", INTER = "INTERMEDIATE", WET = "WET", GROUPS = [SLICK, INTER, WET];
  var PLURAL = {SLICK: "slicks", INTERMEDIATE: "inters", WET: "wets"};
  var DRY = {SOFT: 1, MEDIUM: 1, HARD: 1};
  var NAMES = {S: "SOFT", SOFT: "SOFT", M: "MEDIUM", MEDIUM: "MEDIUM", H: "HARD", HARD: "HARD",
    I: "INTERMEDIATE", INTER: "INTERMEDIATE", INTERMEDIATE: "INTERMEDIATE", W: "WET", WET: "WET"};
  var SHORT = {SOFT: "S", MEDIUM: "M", HARD: "H", INTERMEDIATE: "I", WET: "W"};
  var EXAMPLE = "e.g. 'M 20 H' or 'MEDIUM 15 HARD 35 MEDIUM'";
  var MEASURED = "measured", ESTIMATED = "estimated", INTERPOLATED = "interpolated",
    NEUTRAL = "neutral", START = "start";
  var TO_WET = "to wet tyres", TO_SLICKS = "to slicks";
  var narrowQuery = window.matchMedia("(max-width: 600px)");
  var state = {drv: null, mode: "shift", toWet: 0, toSlicks: 0, text: "", allowFilled: false};
  var lastHash = null, lastRun = null, realRun = null;

  // ---- small helpers
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
  function has(obj, key) { return obj !== undefined && obj !== null && Object.prototype.hasOwnProperty.call(obj, key); }
  function toSet(list) { var s = {}; (list || []).forEach(function (n) { s[n] = true; }); return s; }
  function plural(n, word) { return n + " " + word + (n === 1 ? "" : "s"); }
  function f2(v) { return v.toFixed(2); }
  function signed(v, d) { return (v >= 0 ? "+" : "") + v.toFixed(d); }
  function isWhole(v) { return typeof v === "number" && isFinite(v) && Math.floor(v) === v; }
  function groupOf(c) { return has(DRY, c) ? SLICK : (c === INTER || c === WET ? c : null); }
  function label(comps, pits) {
    var parts = [comps[0]];
    for (var k = 0; k < pits.length; k++) parts.push(String(pits[k]), comps[k + 1]);
    return parts.join(" ");
  }
  function shortText(comps, pits) {
    var parts = [SHORT[comps[0]]];
    for (var k = 0; k < pits.length; k++) parts.push(String(pits[k]), SHORT[comps[k + 1]]);
    return parts.join("-");
  }
  function refusal(message, extra) {
    var e = new Error(message);
    Object.keys(extra || {}).forEach(function (k) { e[k] = extra[k]; });
    return e;
  }

  // ---- the model: WetModel.value (fill rules)
  var RED = toSet(D.red);
  var MEASURED_LAPS = {};
  GROUPS.forEach(function (g) {
    MEASURED_LAPS[g] = Object.keys(D.cond).map(Number).filter(function (n) {
      return has(D.cond[n], g); }).sort(function (a, b) { return a - b; });
  });
  D.drivers.forEach(function (drv) { drv.nearSet = toSet(drv.near); });

  function value(lap, group) {
    var here = D.cond[lap] || {};
    if (has(here, group)) return [here[group], MEASURED];
    var laps = MEASURED_LAPS[group] || [];
    var before = laps.filter(function (n) { return lap - D.maxGap <= n && n < lap; });
    var after = laps.filter(function (n) { return lap < n && n <= lap + D.maxGap; });
    if (before.length && after.length) {
      var n0 = before[before.length - 1], n1 = after[0];
      var v0 = D.cond[n0][group], v1 = D.cond[n1][group];
      return [v0 + (v1 - v0) * (lap - n0) / (n1 - n0), INTERPOLATED];
    }
    if (before.length || after.length) {
      return [D.cond[before.length ? before[before.length - 1] : after[0]][group], INTERPOLATED];
    }
    var rel = has(D.relations, group) ? D.relations[group] : null;
    if (group !== SLICK && has(here, SLICK) && rel) return [rel[0] + rel[1] * here[SLICK], ESTIMATED];
    var why;
    if (!laps.length) why = "no lap with " + group + " tyres was measured in the race";
    else if (group === SLICK) why = "too few cars ran slicks on or near this lap, and slick " +
      "times are never guessed from wetter tyres";
    else if (!rel) why = "no lap had both " + group + " and slicks measured, to link them";
    else why = "too few cars ran slicks on this lap to estimate it from";
    throw refusal(D.race + ": cannot simulate " + group + " on lap " + lap + ": " + why +
      " (measured = " + D.minCars + "+ cars on a clean lap)", {cannot: true});
  }
  function carsOn(n, g) { return has(D.cars[n], g) ? D.cars[n][g] : 0; }

  // ---- Strategy.check_laps / stints, tyre_laps, tyre_changes
  function checkLaps(pits, laps, first) {
    if (laps < 1) throw refusal("a race needs at least 1 lap, got " + laps);
    if (laps < first) throw refusal("a race simulated from lap " + first + " needs at least " +
      first + " laps, got " + laps);
    pits.forEach(function (lap) {
      if (lap < first) throw refusal("pit lap " + lap + " is before lap " + first + ", where the " +
        "simulation starts (the restart); pit laps must be " + first + " to " + (laps - 1));
      if (lap >= laps) throw refusal("pit lap " + lap + " is not inside a " + laps + "-lap race " +
        "(pit laps must be " + first + " to " + (laps - 1) + ")");
    });
  }
  function stints(comps, pits, laps, first) {
    checkLaps(pits, laps, first);
    var starts = [first].concat(pits.map(function (p) { return p + 1; }));
    var ends = pits.concat([laps]);
    return comps.map(function (c, i) { return [c, starts[i], ends[i]]; });
  }
  function tyreLaps(comps, pits, laps, first) {
    var out = {};
    stints(comps, pits, laps, first).forEach(function (s) {
      for (var n = s[1]; n <= s[2]; n++) out[n] = groupOf(s[0]);
    });
    return out;
  }
  function tyreChanges(real, mine, laps, first) {
    var a = tyreLaps(real.comps, real.pits, laps, first), b = tyreLaps(mine.comps, mine.pits, laps, first);
    return Object.keys(b).map(Number).filter(function (n) { return a[n] !== b[n]; })
      .sort(function (x, y) { return x - y; });
  }

  // ---- WetSimulator.simulate
  function stopKind(lap, near) {
    if (RED[lap] || RED[lap + 1]) return "red";
    if (near[lap] || near[lap + 1]) return "neutral";
    return "green";
  }
  function notMeasured(missing) {
    var shortParts = [], parts = [];
    GROUPS.forEach(function (group) {
      var laps = missing.filter(function (m) { return m[1] === group; }).map(function (m) { return m[0]; });
      if (!laps.length) return;
      shortParts.push(PLURAL[group] + " on lap(s) " + laps.join(", "));
      var cars = laps.map(function (n) {
        return "lap " + n + ": " + GROUPS.filter(function (g) { return g === group || carsOn(n, g); })
          .map(function (g) { return PLURAL[g] + " " + carsOn(n, g); }).join(", ");
      }).join("; ");
      parts.push(PLURAL[group] + " on lap(s) " + laps.join(", ") + " are not measured (cars on a " +
        "clean lap, " + cars + "; " + D.minCars + " needed)");
    });
    return refusal(D.race + ": " + parts.join("; ") + ". The tyre there differs from the real " +
      "race, so a filled value would decide the answer; it is refused (--allow-filled permits " +
      "it, with a warning)", {notMeasured: true, short: "refused, not measured: " + shortParts.join("; "),
      laps: missing});
  }
  function simulate(drv, comps, pits, laps, strictLaps) {
    var first = D.startLap, near = drv.nearSet, pl = D.pit, pace = drv.pace;
    var all = stints(comps, pits, laps, first);
    var shareIn = pl.total ? pl.inLap / pl.total : 0.5;
    var inLoss = {}, outLoss = {};
    pits.forEach(function (pit) {
      var kind = stopKind(pit, near);
      var total = kind === "green" ? pl.total : (kind === "neutral" ? pl.neutralTotal : 0.0);
      if (kind === "green") { inLoss[pit] = pl.inLap; outLoss[pit + 1] = pl.outLap; }
      else { inLoss[pit] = total * shareIn; outLoss[pit + 1] = total * (1 - shareIn); }
    });
    var strict = toSet(strictLaps), missing = [], rows = [], total = 0.0;
    for (var s = 0; s < all.length; s++) {
      var compound = all[s][0], group = groupOf(compound);
      for (var n = all[s][1]; n <= all[s][2]; n++) {
        var kinds = [], t, source;
        if (n === first && D.startValue !== null) {
          t = pace + D.startValue; source = START; kinds.push(first === 1 ? "start" : "restart");
        } else if (near[n] && has(D.neutral, n)) {
          t = D.neutral[n]; source = NEUTRAL;
        } else if (strict[n] && !has(D.cond[n], group)) {
          missing.push([n, group]);
          continue;
        } else {
          var v = value(n, group);
          t = pace + v[0]; source = v[1];
        }
        if (has(outLoss, n)) { t += outLoss[n]; kinds.push("out"); }
        if (has(inLoss, n)) { t += inLoss[n]; kinds.push("in"); }
        total += t;
        rows.push({lap: n, compound: compound, group: group, time: t,
          kind: kinds.join("+") || "normal", source: source});
      }
    }
    if (missing.length) throw notMeasured(missing);
    return {total: total, laps: rows};
  }
  function isFilled(source) { return source === ESTIMATED || source === INTERPOLATED; }
  function filledOn(result, laps) {
    var s = toSet(laps);
    return result.laps.filter(function (r) { return s[r.lap] && isFilled(r.source); }).length;
  }

  // ---- switches and shift_switches
  function switchesOf(comps, pits) {
    var out = [];
    for (var k = 0; k < pits.length; k++) {
      var a = groupOf(comps[k]), b = groupOf(comps[k + 1]);
      if (a === SLICK && (b === INTER || b === WET)) out.push([k, TO_WET]);
      else if ((a === INTER || a === WET) && b === SLICK) out.push([k, TO_SLICKS]);
    }
    return out;
  }
  function shiftSwitches(real, toWet, toSlicks) {
    var found = switchesOf(real.comps, real.pits);
    var kinds = found.map(function (f) { return f[1]; });
    if (toWet && kinds.indexOf(TO_WET) < 0) throw refusal("this driver never switched from " +
      "slicks to inters or wets; use --strategy to give a whole strategy");
    if (toSlicks && kinds.indexOf(TO_SLICKS) < 0) throw refusal("this driver never switched " +
      "from inters or wets back to slicks; use --strategy to give a whole strategy");
    var pits = real.pits.slice();
    found.forEach(function (f) { pits[f[0]] += f[1] === TO_WET ? toWet : toSlicks; });
    for (var i = 1; i < pits.length; i++) {
      if (pits[i] <= pits[i - 1]) throw refusal("the shift puts two stops out of order (" +
        pits[i - 1] + " then " + pits[i] + "); use --strategy to give a whole strategy");
    }
    if (pits.length && pits[0] < 1) throw refusal("the shift moves a stop to lap " + pits[0] +
      ", before lap 1");
    return {comps: real.comps.slice(), pits: pits};
  }

  // ---- compare.parse_strategy (with the driver's laps and the start lap)
  function asciiText(s) { return String(s).replace(/[^\x00-\x7f]/g, "?"); }
  function parseStrategy(text, laps, first) {
    var tokens = String(text).trim().split(/[\s,>\-]+/).filter(function (t) { return t; });
    if (!tokens.length) throw refusal("empty strategy: give compounds and pit laps, " + EXAMPLE);
    var comps = [], pits = [], wantCompound = true;
    tokens.forEach(function (token) {
      var word = token.toUpperCase();
      if (/^[0-9]+$/.test(token)) {
        if (!comps.length) throw refusal("the strategy must start with a compound, not pit lap " +
          token + "; " + EXAMPLE);
        if (wantCompound) throw refusal("two pit laps in a row (" + pits[pits.length - 1] +
          " then " + token + "): put the compound fitted at lap " + pits[pits.length - 1] +
          " between them");
        pits.push(parseInt(token, 10));
        wantCompound = true;
      } else if (has(NAMES, word)) {
        if (!wantCompound) throw refusal("two compounds in a row (" + comps[comps.length - 1] +
          " then " + NAMES[word] + "): put the pit lap between them, e.g. '" +
          comps[comps.length - 1] + " 20 " + NAMES[word] + "'");
        comps.push(NAMES[word]);
        wantCompound = false;
      } else if (/^[0-9]*\.[0-9]+$/.test(token)) {
        throw refusal("pit lap " + token + " is not a whole lap number");
      } else {
        throw refusal("unknown compound '" + asciiText(token) + "': use SOFT, MEDIUM or HARD " +
          "(or S, M, H)");
      }
    });
    if (wantCompound) throw refusal("the strategy ends with pit lap " + pits[pits.length - 1] +
      ": add the compound fitted at that stop, " + EXAMPLE);
    for (var i = 1; i < pits.length; i++) {
      if (pits[i] <= pits[i - 1]) throw refusal("pit laps must go up: " + pits[i - 1] + " then " + pits[i]);
    }
    pits.forEach(function (lap) {
      if (lap < 1) throw refusal("pit lap " + lap + " is before lap 1");
      if (lap < first) throw refusal("pit lap " + lap + " is before the restart on lap " + first +
        ": lap 1 was neutralised, so the race is simulated from lap " + first + " and the first " +
        "compound is the tyre at the restart");
      if (lap >= laps) throw refusal("pit lap " + lap + " is out of range: the driver completed " +
        laps + " laps, so pit laps (in-laps) must be " + first + " to " + (laps - 1));
    });
    return {comps: comps, pits: pits};
  }

  // ---- the command line's what-if path (driver_report)
  function realOf(drv) { return {comps: drv.real[0], pits: drv.real[1]}; }
  function whatIf(drv, make, strict) {
    var laps = drv.laps, first = D.startLap, real = realOf(drv);
    var mine = make(real);
    checkLaps(mine.pits, laps, first);
    var newTyre = tyreChanges(real, mine, laps, first);
    var result = simulate(drv, mine.comps, mine.pits, laps, strict ? newTyre : []);
    return {mine: mine, result: result, newTyre: newTyre, filled: filledOn(result, newTyre)};
  }
  function caseMaker(c) {
    if (c[0] === "s") return function () { return {comps: c[1], pits: c[2]}; };
    if (c[0] === "w") return function (real) { return shiftSwitches(real, c[1], c[2]); };
    return function (real, drv) { return parseStrategy(c[1], drv.laps, D.startLap); };
  }

  // ---- self-check against the Python outcomes embedded in the page
  function selfCheck() {
    var n = 0, ok = 0, worst = null;
    D.drivers.forEach(function (drv) {
      drv.checks.forEach(function (c) {
        n += 1;
        var strict = c[c.length - 2], want = c[c.length - 1], make = caseMaker(c), got, good;
        if (typeof want === "number") want = D.messages[want];
        try {
          var w = whatIf(drv, function (real) { return make(real, drv); }, strict);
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

  // ---- the link (#driver=LEC&inters=3&slicks=0 or #driver=LEC&s=M-22-I-37-S, &filled=1)
  function readHash() {
    var h = window.location.hash.replace(/^#/, "");
    if (!h) return null;
    var out = {};
    h.split("&").forEach(function (part) {
      var i = part.indexOf("=");
      if (i < 0) return;
      var v;
      try { v = decodeURIComponent(part.slice(i + 1).replace(/\+/g, " ")); } catch (e) { v = ""; }
      out[part.slice(0, i)] = v;
    });
    return out;
  }
  function findDriver(text) {
    var want = String(text).trim().toUpperCase();
    for (var i = 0; i < D.drivers.length; i++) {
      var d = D.drivers[i];
      if (d.code.toUpperCase() === want || String(d.n) === want) return d;
    }
    return null;
  }
  function linkMessage(text) {
    var m = $("link-msg");
    m.textContent = text || "";
    m.hidden = !text;
  }
  function shiftValue(text) {
    var t = String(text).trim().replace(/^\+/, "");
    return /^-?[0-9]+$/.test(t) ? parseInt(t, 10) : NaN;
  }
  function applyHash() {
    var h = readHash();
    linkMessage("");
    if (!h || !has(h, "driver")) return false;
    var drv = findDriver(h.driver);
    if (!drv) {
      linkMessage("The link names driver '" + h.driver + "', who is not on this page (see " +
        "\"Drivers left out\"). Showing " + D.drivers[0].code + " instead.");
      loadDriver(D.drivers[0]);
      return true;
    }
    state.allowFilled = h.filled === "1";
    $("allow-filled").checked = state.allowFilled;
    loadDriver(drv, true);
    if (has(h, "s")) {
      state.mode = "text";
      state.text = h.s.replace(/-/g, " ");
    } else {
      state.mode = "shift";
      state.toWet = has(h, "inters") ? shiftValue(h.inters) : 0;
      state.toSlicks = has(h, "slicks") ? shiftValue(h.slicks) : 0;
    }
    syncInputs();
    update();
    return true;
  }
  function writeHash() {
    var h = "#driver=" + encodeURIComponent(state.drv.code);
    if (state.mode === "text") h += "&s=" + encodeURIComponent(String(state.text).trim().split(/[\s,>\-]+/).join("-"));
    else h += "&inters=" + state.toWet + "&slicks=" + state.toSlicks;
    if (state.allowFilled) h += "&filled=1";
    if (h === window.location.hash) return;
    lastHash = h;
    try { window.history.replaceState(null, "", h); } catch (e) { window.location.replace(h); }
  }

  // ---- the controls
  function loadDriver(drv, keepState) {
    state.drv = drv;
    $("driver").value = String(drv.n);
    var real = realOf(drv);
    realRun = simulate(drv, real.comps, real.pits, drv.laps, []);
    var found = switchesOf(real.comps, real.pits);
    var sw = found.length ? found.map(function (f) { return f[1] + " on lap " + real.pits[f[0]]; }).join("; ") :
      "none between slicks and inters/wets";
    $("real-line").textContent = "Real strategy: " + label(real.comps, real.pits) + " (" +
      plural(real.pits.length, "stop") + "), " + drv.laps + " laps. Switches: " + sw + ".";
    var hasWet = found.some(function (f) { return f[1] === TO_WET; });
    var hasSlicks = found.some(function (f) { return f[1] === TO_SLICKS; });
    ["inters", "slicks"].forEach(function (id) {
      var on = id === "inters" ? hasWet : hasSlicks;
      $(id).disabled = !on; $(id + "-range").disabled = !on;
      $(id + "-none").hidden = on;
    });
    var missing = drv.missing.length ? " (no real time for lap(s) [" + drv.missing.join(", ") + "])" : "";
    $("real-sim").textContent = "Real strategy: real " + f2(drv.realTotal) + " s, simulated " +
      f2(realRun.total) + " s, error " + signed(realRun.total - drv.realTotal, 2) + " s" + missing + ".";
    var notes = $("driver-notes");
    clear(notes);
    drv.notes.forEach(function (n) { notes.appendChild(el("li", null, n)); });
    notes.hidden = !drv.notes.length;
    if (!keepState) {
      state.mode = "shift"; state.toWet = 0; state.toSlicks = 0;
      syncInputs();
      update();
    }
  }
  function syncInputs() {
    $("inters").value = isWhole(state.toWet) ? String(state.toWet) : $("inters").value;
    $("slicks").value = isWhole(state.toSlicks) ? String(state.toSlicks) : $("slicks").value;
    if (isWhole(state.toWet)) $("inters-range").value = String(state.toWet);
    if (isWhole(state.toSlicks)) $("slicks-range").value = String(state.toSlicks);
    $("strategy").value = state.mode === "text" ? state.text : "";
    $("mode-line").textContent = state.mode === "text" ?
      "Using the strategy typed below; the switch moves are off. Move a switch to go back." :
      "Using the switch moves; type a whole strategy below to try anything else.";
  }
  function current() {
    var drv = state.drv;
    if (state.mode === "text") {
      return function (real) { return parseStrategy(state.text, drv.laps, D.startLap); };
    }
    return function (real) { return shiftSwitches(real, state.toWet, state.toSlicks); };
  }

  // ---- output
  function cell(row, text, cls) { var c = el("td", cls, text); row.appendChild(c); return c; }
  function headRow(table, names, numeric) {
    var tr = el("tr");
    names.forEach(function (name, i) { tr.appendChild(el("th", numeric[i] ? "n" : null, name)); });
    table.appendChild(tr);
  }
  function sourceText(row) {
    if (row.source === START) return D.startLap === 1 ? "start lap" : "restart lap";
    if (row.source === NEUTRAL) return "safety car / VSC / red flag: field's time";
    if (row.source === MEASURED) return "measured";
    return "FILLED (" + row.source + ")";
  }
  function validShift() {
    var bad = [];
    if (state.mode === "shift") {
      if (!isWhole(state.toWet)) bad.push("Switch to inters/wets: enter a whole number of laps (- earlier, + later).");
      if (!isWhole(state.toSlicks)) bad.push("Back to slicks: enter a whole number of laps (- earlier, + later).");
    }
    return bad;
  }
  function update() {
    var drv = state.drv, laps = drv.laps;
    var refused = $("refused"), out = $("output");
    writeHashSafe();
    var bad = validShift();
    var run = null, error = null;
    if (!bad.length) {
      try { run = whatIf(drv, current(), !state.allowFilled); } catch (e) { error = e; }
    }
    switchTable();
    if (bad.length || error) {
      clear(refused);
      var head = bad.length ? "No result: fix this first." : (error.notMeasured ?
        "Refused (strict mode, the default):" : "Refused:");
      refused.appendChild(el("p", null, head));
      var msg = el("p", null, bad.length ? bad.join(" ") : error.message);
      msg.id = "refusal-text";
      refused.appendChild(msg);
      if (error && error.notMeasured) refused.appendChild(el("p", "note", "On this page, " +
        "--allow-filled is the \"Allow filled laps\" box above. Tick it to run this what-if " +
        "anyway, with a warning naming the filled laps."));
      $("refusal-line").textContent = bad.length ? bad.join(" ") : error.message;
      refused.hidden = false;
      out.hidden = true;
      lastRun = null;
      drawChart();
      return;
    }
    $("refusal-line").textContent = "";
    refused.hidden = true;
    out.hidden = false;

    var real = realRun, mine = run.result, gain = real.total - mine.total;
    var changed = [];
    for (var i = 0; i < real.laps.length; i++) {
      if (Math.abs(real.laps[i].time - mine.laps[i].time) > 1e-9) changed.push(real.laps[i].lap);
    }
    var newSet = toSet(run.newTyre);
    var filled = mine.laps.filter(function (r) { return newSet[r.lap] && isFilled(r.source); })
      .map(function (r) { return r.lap; });
    var filledSet = toSet(filled);
    var measuredChanged = changed.filter(function (n) { return !filledSet[n]; });
    var same = label(run.mine.comps, run.mine.pits) === label(drv.real[0], drv.real[1]);
    $("yours").textContent = "Yours: " + label(run.mine.comps, run.mine.pits) + ", simulated " +
      f2(mine.total) + " s" + (same ? " (the real strategy)" : "");
    $("verdict").textContent = same ? "This is the real strategy. Move a switch or type a " +
      "strategy to compare." : "Your strategy is " + f2(Math.abs(gain)) + " s " +
      (gain >= 0 ? "faster" : "slower") + " than the real one, both simulated (" + changed.length +
      " laps differ; " + run.newTyre.length + " on a different tyre type).";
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
        f2(D.perLap) + " s per lap (mean abs); over " + measuredChanged.length + " changed " +
        "measured laps that is about " + s.toFixed(1) + " s";
      if (filled.length) text += "; the " + filled.length + " filled lap(s) have no error figure.";
      else text += Math.abs(gain) < s ? ", more than the difference: too close to call." : ".";
      scale.textContent = text;
    } else scale.textContent = "No rough scale: the holdout could not test any driver at this race.";

    var nums = $("numbers");
    clear(nums);
    headRow(nums, ["", "Strategy", "Total, s"], [false, false, true]);
    [["Your strategy, simulated", label(run.mine.comps, run.mine.pits), f2(mine.total), ""],
     ["Real strategy, simulated", label(drv.real[0], drv.real[1]), f2(real.total), ""],
     ["Difference, yours minus real", "", signed(mine.total - real.total, 2), "diff"],
     ["Real race (sum of real lap times)", label(drv.real[0], drv.real[1]), f2(drv.realTotal), ""]
    ].forEach(function (r) {
      var tr = el("tr", r[3] || null);
      cell(tr, r[0], "wrap"); cell(tr, r[1], "wrap"); cell(tr, r[2], "n");
      nums.appendChild(tr);
    });

    var counts = {}, filledAll = [];
    mine.laps.forEach(function (r) {
      counts[r.source] = (counts[r.source] || 0) + 1;
      if (isFilled(r.source)) filledAll.push(r.lap);
    });
    $("sources").textContent = "Your laps: " + (counts[MEASURED] || 0) + " measured, " +
      filledAll.length + " filled" + (filledAll.length ? " (lap " + filledAll.join(", ") + ")" : "") +
      ", " + (counts[NEUTRAL] || 0) + " safety car / VSC / red flag, " + (counts[START] || 0) +
      " start. Measured = " + D.minCars + "+ cars ran a clean lap on that tyre type that lap.";

    var table = $("laps");
    clear(table);
    headRow(table, ["Lap", "Real tyre", "Yours", "Real s", "Sim real", "Sim yours", "Source (yours)"],
      [true, false, false, true, true, true, false]);
    var changedSet = toSet(changed);
    for (var j = 0; j < mine.laps.length; j++) {
      var a = real.laps[j], b = mine.laps[j], t = drv.realTimes[a.lap - D.startLap];
      var cls = (isFilled(b.source) ? "filled" : "") + (changedSet[b.lap] ? " changed" : "");
      var tr = el("tr", cls.trim() || null);
      cell(tr, String(a.lap), "n lap");
      cell(tr, a.compound); cell(tr, b.compound);
      cell(tr, t === null || t === undefined ? "-" : f2(t), "n");
      cell(tr, f2(a.time), "n"); cell(tr, f2(b.time), "n");
      cell(tr, sourceText(b) + (b.kind !== "normal" ? ", " + b.kind + "-lap" : ""));
      table.appendChild(tr);
    }
    lastRun = {drv: drv, mine: mine, real: real, pits: run.mine.pits};
    drawChart();
  }
  function writeHashSafe() { try { writeHash(); } catch (e) { /* a link is a nicety */ } }

  // the command line's switch table: each real switch moved alone, -5 to +5 laps
  function switchTable() {
    var drv = state.drv, laps = drv.laps, first = D.startLap, real = realOf(drv);
    var box = $("switch-tables");
    clear(box);
    var found = switchesOf(real.comps, real.pits);
    if (!found.length) {
      box.appendChild(el("p", "note", "No switch between slicks and inters/wets in this " +
        "strategy; type a whole strategy above to try one."));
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
          var strict = state.allowFilled ? [] : tyreChanges(real, other, laps, first);
          res = simulate(drv, other.comps, other.pits, laps, strict);
        } catch (e) {
          text = e.notMeasured ? e.short : String(e.message).split(": ").slice(1).join(": ") || e.message;
        }
        var tr = el("tr", shift === 0 ? "diff" : null);
        cell(tr, String(pits[k]), "n");
        cell(tr, signed(shift, 0), "n");
        if (text !== null) {
          var c = cell(tr, text, "wrap x");
          c.colSpan = 3;
          cell(tr, "");
        } else {
          cell(tr, f2(res.total), "n");
          cell(tr, signed(realRun.total - res.total, 2), "n");
          cell(tr, String(filledOn(res, tyreChanges(real, other, laps, first))), "n");
          var td = el("td");
          if (found.filter(function (g) { return g[1] === kind; }).length === 1) {
            var b = el("button", "try", "Try " + signed(shift, 0));
            b.type = "button";
            b.setAttribute("aria-label", "Try switch " + kind + " on lap " + pits[k]);
            b.addEventListener("click", tryShift(kind, shift));
            td.appendChild(b);
          }
          tr.appendChild(td);
        }
        table.appendChild(tr);
      }
      scroll.appendChild(table);
      box.appendChild(scroll);
    });
  }
  function tryShift(kind, shift) {
    return function () {
      state.mode = "shift";
      if (kind === TO_WET) state.toWet = shift; else state.toSlicks = shift;
      syncInputs();
      update();
    };
  }

  // ---- the running-gap chart (as the dry page's)
  function niceStep(span, count) {
    var raw = span / Math.max(count, 1);
    if (raw <= 0) return 1;
    var power = Math.pow(10, Math.floor(Math.log(raw) / Math.LN10));
    var ms = [1, 2, 2.5, 5, 10];
    for (var i = 0; i < ms.length; i++) if (ms[i] * power >= raw) return ms[i] * power;
    return 10 * power;
  }
  function ticks(lo, hi, count) {
    var step = niceStep(hi - lo, count), out = [];
    var v = Math.ceil(lo / step - 1e-9) * step;
    while (v <= hi + 1e-9) { out.push(Math.round(v * 1e6) / 1e6); v += step; }
    return out;
  }
  function tickText(v) { return Math.abs(v - Math.round(v)) < 1e-6 ? String(Math.round(v)) : String(v); }
  function svgEl(tag, attrs, parent, text) {
    var e = document.createElementNS(SVG_NS, tag);
    Object.keys(attrs).forEach(function (k) { e.setAttribute(k, String(attrs[k])); });
    if (text !== undefined) e.textContent = text;
    parent.appendChild(e);
    return e;
  }
  function drawChart() {
    clear(svg);
    if (!lastRun) return;
    var run = lastRun, narrow = narrowQuery.matches;
    var w = narrow ? 420 : 800, h = narrow ? 320 : 340;
    svg.setAttribute("viewBox", "0 0 " + w + " " + h);
    svg.setAttribute("class", "chart " + (narrow ? "narrow" : "wide"));
    var gaps = [], gap = 0.0;
    for (var i = 0; i < run.mine.laps.length; i++) {
      gap += run.mine.laps[i].time - run.real.laps[i].time;
      gaps.push([run.mine.laps[i].lap, gap, run.mine.laps[i].source]);
    }
    svg.setAttribute("aria-label", "Running gap by lap, your strategy minus the real one, " +
      "both simulated. After lap " + run.drv.laps + ": " + signed(gap, 2) + " s.");
    var values = gaps.map(function (g) { return g[1]; }).concat([0]);
    var lo = Math.min.apply(null, values), hi = Math.max.apply(null, values);
    var pad = Math.max((hi - lo) * 0.08, 0.5);
    var ts = ticks(lo - pad, hi + pad, narrow ? 4 : 6);
    lo = Math.min(ts[0], lo - pad); hi = Math.max(ts[ts.length - 1], hi + pad);
    var left = narrow ? 60 : 64, right = w - 14, top = 14, bottom = h - 46;
    var firstLap = D.startLap, laps = run.drv.laps;
    function x(lap) { return left + (lap - firstLap) / Math.max(laps - firstLap, 1) * (right - left); }
    function y(v) { return bottom - (v - lo) / (hi - lo) * (bottom - top); }
    ts.forEach(function (t) {
      svgEl("line", {"class": "grid", x1: left, x2: right, y1: y(t).toFixed(1), y2: y(t).toFixed(1)}, svg);
      svgEl("text", {"class": "tick", x: left - 6, y: (y(t) + 4).toFixed(1), "text-anchor": "end"}, svg, tickText(t));
    });
    var step = narrow || laps > 40 ? 10 : 5, lapTicks = [firstLap];
    for (var l = step; l <= laps; l += step) if (l > firstLap) lapTicks.push(l);
    if (laps - lapTicks[lapTicks.length - 1] >= step / 2) lapTicks.push(laps);
    lapTicks.forEach(function (lap) {
      svgEl("line", {"class": "axis", x1: x(lap).toFixed(1), x2: x(lap).toFixed(1), y1: bottom, y2: bottom + 5}, svg);
      svgEl("text", {"class": "tick", x: x(lap).toFixed(1), y: bottom + 18, "text-anchor": "middle"}, svg, String(lap));
    });
    svgEl("line", {"class": "axis", x1: left, x2: right, y1: bottom, y2: bottom}, svg);
    svgEl("text", {"class": "label", x: ((left + right) / 2).toFixed(1), y: h - 8, "text-anchor": "middle"}, svg, "Lap");
    var cy = ((top + bottom) / 2).toFixed(1);
    svgEl("text", {"class": "label", x: 14, y: cy, "text-anchor": "middle", transform: "rotate(-90 14 " + cy + ")"}, svg, "Gap, s (+ = yours behind)");
    svgEl("line", {"class": "zero", x1: left, x2: right, y1: y(0).toFixed(1), y2: y(0).toFixed(1)}, svg);
    [[run.drv.real[1], "s1", "Real strategy"], [run.pits, "s2", "Your strategy"]].forEach(function (set) {
      set[0].forEach(function (pit) {
        var px = x(pit);
        svgEl("line", {"class": "pit " + set[1], x1: px.toFixed(1), x2: px.toFixed(1), y1: top, y2: bottom}, svg);
        var yb = set[1] === "s1" ? bottom - 2 : top + 2, tip = set[1] === "s1" ? yb - 8 : yb + 8;
        var tri = svgEl("polygon", {"class": "fill-" + set[1], points: (px - 5).toFixed(1) + "," + yb.toFixed(1) + " " +
          (px + 5).toFixed(1) + "," + yb.toFixed(1) + " " + px.toFixed(1) + "," + tip.toFixed(1)}, svg);
        svgEl("title", {}, tri, set[2] + ": pit on lap " + pit);
      });
    });
    var pts = gaps.map(function (g) { return x(g[0]).toFixed(1) + "," + y(g[1]).toFixed(1); });
    svgEl("polyline", {"class": "line gapline", points: pts.join(" ")}, svg);
    gaps.forEach(function (g) {
      var filled = isFilled(g[2]);
      var dot = svgEl("circle", {"class": filled ? "ring" : "hit", cx: x(g[0]).toFixed(1), cy: y(g[1]).toFixed(1), r: filled ? 4.5 : 4}, svg);
      svgEl("title", {}, dot, "Lap " + g[0] + ": " + signed(g[1], 2) + " s" + (filled ? "; your lap is filled (" + g[2] + "), not measured" : ""));
    });
  }

  // ---- start
  var allGood = selfCheck();
  var pick = $("driver");
  D.drivers.forEach(function (d) {
    var o = el("option", null, d.code + " " + d.name + (d.pos ? " (P" + d.pos + ")" : ""));
    o.value = String(d.n);
    pick.appendChild(o);
  });
  pick.addEventListener("change", function () {
    linkMessage("");
    for (var i = 0; i < D.drivers.length; i++) {
      if (String(D.drivers[i].n) === pick.value) { loadDriver(D.drivers[i]); return; }
    }
  });
  ["inters", "slicks"].forEach(function (id) {
    var num = $(id), range = $(id + "-range");
    function set(v) {
      state.mode = "shift";
      if (id === "inters") state.toWet = v; else state.toSlicks = v;
      $("strategy").value = "";
      syncInputs();
      update();
    }
    num.addEventListener("input", function () { set(shiftValue(num.value)); });
    range.addEventListener("input", function () { num.value = range.value; set(Number(range.value)); });
  });
  $("strategy").addEventListener("input", function () {
    var text = $("strategy").value;
    if (!String(text).trim()) { state.mode = "shift"; syncInputs(); update(); return; }
    state.mode = "text";
    state.text = text;
    $("mode-line").textContent = "Using the strategy typed below; the switch moves are off. " +
      "Move a switch to go back.";
    update();
  });
  $("allow-filled").addEventListener("change", function () {
    state.allowFilled = !!$("allow-filled").checked;
    update();
  });
  $("reset").addEventListener("click", function () {
    linkMessage("");
    state.mode = "shift"; state.toWet = 0; state.toSlicks = 0;
    syncInputs();
    update();
  });
  window.addEventListener("hashchange", function () {
    if (window.location.hash === lastHash) return;
    applyHash();
  });
  var onWidth = function () { drawChart(); };
  if (narrowQuery.addEventListener) narrowQuery.addEventListener("change", onWidth);
  else if (narrowQuery.addListener) narrowQuery.addListener(onWidth);
  $("app").hidden = false;
  $("noscript-msg").hidden = true;
  if (!D.drivers.length) { $("app").hidden = true; return; }
  if (!applyHash()) loadDriver(D.drivers[0]);
  window.f1Ready = allGood;
})();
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
    return ("<details>\n<summary>Track condition lap by lap</summary>\n"
            "<p class=\"note\">A typical driver's lap time on each tyre type, from 3 laps "
            "before the first wet-tyre lap to 3 after the last. Cars = clean laps it was "
            f"measured from ({data['minCars']} needed); ~ = filled, not measured; - = cannot "
            "be simulated.</p>\n<div class=\"scroll\"><table>\n" + head + "".join(body) +
            "</table></div>\n</details>\n")


def _shift_field(name: str, legend: str, what: str, span: int) -> str:
    return (f"<fieldset class=\"shift\"><legend>{_esc(legend)}</legend>\n"
            f"<div class=\"field\"><label for=\"{name}\">Laps later (+) or earlier (-)</label>"
            f"<input type=\"number\" id=\"{name}\" value=\"0\" step=\"1\" inputmode=\"numeric\">"
            f"<input type=\"range\" id=\"{name}-range\" min=\"{-2 * span}\" max=\"{2 * span}\" "
            f"step=\"1\" value=\"0\" aria-label=\"{_esc(legend)}, laps later or earlier, "
            "slider\"></div>\n"
            f"<p id=\"{name}-none\" class=\"note\" hidden>This driver never switched {what}.</p>"
            "\n</fieldset>\n")


def render_wet_page(data: dict) -> str:
    """One self-contained HTML page from ``build_wet_page_data``. Text from the
    data is escaped here or set with textContent by the script; the data
    itself is embedded with ``embed_json``."""
    race = data["race"]
    css, js = _WET_CSS, _WET_JS
    csp = (f"default-src 'none'; script-src {_csp_hash(js)}; style-src {_csp_hash(css)}; "
           "img-src 'none'; base-uri 'none'; form-action 'none'")
    assert not set(csp) & set('"<>&')
    acc = data["accuracy"]
    pit = data["pit"]
    p = []
    p.append("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
             f"<meta http-equiv=\"Content-Security-Policy\" content=\"{csp}\">\n"
             "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
             f"<title>Wet race: {_esc(race)}</title>\n<style>{css}</style>\n</head>\n"
             "<body>\n<main>\n")
    p.append(f"<h1>Wet race: {_esc(race)}</h1>\n")
    cross = "; ".join(f"inters {'faster' if way == 'faster' else 'slower again'} from lap {n}"
                      for n, way in data["crossovers"]) or "none measured"
    p.append(f"<p class=\"muted\">{data['raceLaps']} laps, simulated "
             f"{_esc(data['startText'])}. {data['wetLaps']} laps on inters or wets. "
             f"Crossover (inters vs slicks, measured laps): {_esc(cross)}.</p>\n")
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
    p.append("<div class=\"about\"><p><b>What this is.</b> The wet-race model of "
             "<code>python -m f1sim.wet</code>, on this race: lap time = driver pace + track "
             "condition for that lap and tyre type (slick, inter or wet), both measured from "
             "the whole field. It is rougher than the dry model, and the numbers come from the "
             f"race itself, in hindsight. Here, {_esc('; '.join(trust))}. No tyre wear, "
             "no traffic, the slick compounds pooled.</p>"
             "<p>Unofficial fan project, not associated with Formula 1, the FIA or any team. "
             "Race data from OpenF1 (openf1.org), licensed CC BY-NC-SA 4.0: for non-commercial "
             "use only. This page was made on your computer and loads nothing from the "
             "internet.</p></div>\n")
    p.append("<p id=\"noscript-msg\" class=\"error\">This page needs JavaScript to run the "
             "simulator.</p>\n")
    p.append("<div id=\"app\" hidden>\n<section class=\"panel\" aria-labelledby=\"h-edit\">\n"
             "<h2 id=\"h-edit\">Your what-if</h2>\n"
             "<div class=\"field\"><label for=\"driver\">Driver</label>"
             "<select id=\"driver\"></select></div>\n"
             "<p id=\"real-line\" class=\"muted\"></p>\n"
             "<p id=\"link-msg\" class=\"error\" role=\"alert\" hidden></p>\n"
             "<p id=\"mode-line\" class=\"note\"></p>\n"
             + _shift_field("inters", "Switch to inters/wets", "from slicks to inters or wets",
                            data["shiftRange"])
             + _shift_field("slicks", "Back to slicks", "from inters or wets back to slicks",
                            data["shiftRange"])
             + "<div class=\"field\"><label for=\"strategy\">Or a whole strategy</label>"
             "<input type=\"text\" id=\"strategy\" autocomplete=\"off\" spellcheck=\"false\" "
             "placeholder=\"e.g. M 22 I 37 S\" aria-describedby=\"strategy-help\"></div>\n"
             "<p id=\"strategy-help\" class=\"note\">Tyres S, M, H (slicks, pooled: the same "
             "time), I (inters), W (wets), with the pit lap (the in-lap) between them, as "
             "<code>--strategy</code>.</p>\n"
             "<div class=\"field\"><button type=\"button\" id=\"reset\">Reset to real</button>"
             "</div>\n"
             "<div class=\"check-row\"><input type=\"checkbox\" id=\"allow-filled\" "
             "aria-describedby=\"filled-help\"><label for=\"allow-filled\">Allow filled laps "
             "(<code>--allow-filled</code>)</label></div>\n"
             "<p id=\"filled-help\" class=\"note\">Off (strict mode, the default): on every lap "
             "where your tyre type differs from the real race, the track condition must be "
             f"measured ({data['minCars']}+ cars on a clean lap on that tyre type), or the page "
             "refuses and names the laps. On: such laps are filled from nearby laps or from the "
             "slick time, with a warning; a filled value can be many seconds off and then "
             "decides the answer.</p>\n"
             "</section>\n")
    p.append("<section aria-labelledby=\"h-result\">\n<h2 id=\"h-result\">Result</h2>\n"
             "<p id=\"real-sim\" class=\"muted\"></p>\n"
             "<div id=\"refused\" class=\"refusal error\" role=\"alert\" hidden></div>\n"
             "<p id=\"refusal-line\" hidden></p>\n"
             "<div id=\"output\" aria-live=\"polite\">\n"
             "<p id=\"yours\"></p>\n"
             "<p id=\"verdict\" class=\"verdict\"></p>\n"
             "<p id=\"filled-warning\" class=\"warnbox\" role=\"alert\" hidden></p>\n"
             "<p id=\"scale\" class=\"note\"></p>\n"
             "<div class=\"scroll\"><table id=\"numbers\"></table></div>\n"
             "<ul id=\"driver-notes\" class=\"notes note\" hidden></ul>\n"
             "<h2>Running gap</h2>\n<div class=\"legend\">"
             "<span><i class=\"key text\"></i>Gap</span>"
             "<span><i class=\"key ring\"></i>Your lap filled, not measured</span>"
             "<span><i class=\"key s1 pit\"></i>Real pit stop (triangle at the bottom)</span>"
             "<span><i class=\"key s2 pit\"></i>Your pit stop (triangle at the top)</span>"
             "</div>\n<figure><svg id=\"chart\" class=\"chart wide\" viewBox=\"0 0 800 340\" "
             "role=\"img\" aria-label=\"Running gap by lap\"></svg>"
             "<figcaption>Your strategy minus the real strategy, both simulated, added up lap "
             "by lap. Above zero: yours is behind. Hover or tap a point for its value."
             "</figcaption></figure>\n"
             "<h2>Lap by lap</h2>\n<p id=\"sources\" class=\"note\"></p>\n"
             "<div class=\"scroll\"><table id=\"laps\"></table></div>\n"
             "<p class=\"note\">* = lap differs from the real strategy. Filled laps are in the "
             "warning colour.</p>\n"
             "</div>\n"
             "<h2>Switch laps</h2>\n<p class=\"note\">Each real switch moved alone by "
             f"-{data['shiftRange']} to +{data['shiftRange']} laps, other stops kept (the "
             "command line's driver table). Gain = simulated real minus this; + is faster. "
             "It follows the Allow filled laps box.</p>\n"
             "<div id=\"switch-tables\"></div>\n"
             "</section>\n</div>\n")
    p.append("<h2>Model notes</h2>\n<ul class=\"note\">\n"
             f"<li>{_esc(pit['greenText'])}.</li>\n<li>{_esc(pit['neutralText'])}.</li>\n")
    for text in data["relationText"]:
        p.append(f"<li>Filling inters or wets from slicks: {_esc(text)}.</li>\n")
    for w in data["warnings"]:
        p.append(f"<li>{_esc(w)}</li>\n")
    p.append("</ul>\n")
    p.append(_condition_html(data))
    p.append("<h2>Drivers left out</h2>\n")
    if data["skipped"]:
        p.append("<ul class=\"note\">\n")
        for who, reason in data["skipped"]:
            p.append(f"<li>{_esc(who)}: {_esc(reason)}</li>\n")
        p.append("</ul>\n")
    else:
        p.append("<p class=\"note\">None: every classified driver is here.</p>\n")
    p.append("<footer>\n<p id=\"selfcheck\" class=\"check bad\">Self-check: not run (JavaScript "
             "is off or failed), so the numbers cannot be trusted.</p>\n"
             "<p class=\"note\">The self-check reruns, on this page, what-ifs that the Python "
             "wet simulator worked out for each driver (the real strategy, every switch moved "
             "-5 to +5 laps, a random sample and some typed strategies, strict and with filled "
             "laps allowed): the totals, the filled-lap counts and the exact text of every "
             "refusal must match. The address bar holds a link to the what-if on screen, e.g. "
             "#driver=LEC&amp;inters=3&amp;slicks=0.</p>\n"
             "<p class=\"note\">Unofficial fan project. Data: OpenF1, CC BY-NC-SA 4.0 "
             "(non-commercial).</p>\n</footer>\n</main>\n")
    p.append(f"<script type=\"application/json\" id=\"f1-data\">{embed_json(data)}</script>\n")
    p.append(f"<script>{js}</script>\n</body>\n</html>\n")
    return "".join(p)


def wet_summary(data: dict) -> str:
    """A few plain lines about what the page holds."""
    checks = sum(len(d["checks"]) for d in data["drivers"])
    refusals = sum(1 for d in data["drivers"] for c in d["checks"] if isinstance(c[-1], int))
    lines = [f"Wet race page: {_ascii(data['race'])}, {data['raceLaps']} laps",
             f"{len(data['drivers'])} drivers: "
             + (", ".join(d["code"] for d in data["drivers"]) or "none"),
             f"{checks} self-check what-ifs from the Python wet simulator "
             f"({checks - refusals} totals, {refusals} refusals)"]
    if data["skipped"]:
        lines.append("Left out:")
        lines += [f"  {_ascii(who)}: {_ascii(reason)}" for who, reason in data["skipped"]]
    return "\n".join(lines)


def write_wet_page(race: Race, path: str | Path, force: bool = False, borrow=None) -> int:
    """The command line's ``--html``: build, print a summary, write. Returns
    the exit code. Raises like ``build_wet_page_data``."""
    data = build_wet_page_data(race, borrow=borrow)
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
