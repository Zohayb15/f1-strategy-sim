"""Write one static web page to try tyre strategies for a race in the browser.

The page is plain HTML with inline CSS and JavaScript: no frameworks, no
external files and no network requests (a Content-Security-Policy in the page
blocks them). It embeds only what the simulator needs, as JSON: the tyre
model's numbers, the pit and start loss, and per driver the fitted pace, the
real strategy, the real race time, the laps completed, the optimizer's best
and a set of self-check cases. The JavaScript recomputes ``Simulator.simulate``
(without the safety-car hooks) and, on load, checks itself against totals
from the Python simulator.

The page is made on your machine from the local race cache and is not meant
to be committed: OpenF1 data is CC BY-NC-SA (non-commercial).

Usage:
    from f1sim.web import build_page_data, render_page, write_page

    data = build_page_data(race, model)
    write_page(render_page(data), "monza.html")

Command line:
    python -m f1sim.web 2024 Monza                      # summary, writes nothing
    python -m f1sim.web 2024 Monza --html monza.html    # write the page
    python -m f1sim.web 2024 all --html 2024.html       # one page, every race, with a menu
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import random
import sys
from pathlib import Path

from f1sim.assets import assets_html
from f1sim.compare import _CSS, _esc
from f1sim.data import OpenF1Client, OpenF1Error, Race, load_race
from f1sim.optimize import Limits, optimize, stint_caps
from f1sim.sim import (Simulator, Strategy, _ascii, _by_position, _compare, _neutral_periods,
                       span_lap_times, _not_classified, _who, completed_laps, real_strategy)
from f1sim.track import build_track
from f1sim.tyres import DRY_COMPOUNDS, MIN_DRIVER_LAPS, TyreModel, fit_tyre_model, neutral_laps
from f1sim.web_livery import LOGO_FOLDER, livery_data
from f1sim.web_setting import setting_for
from f1sim.web_track import TRACK_CSS, TRACK_JS, track_section
from f1sim.web_traffic import TRAFFIC_JS, build_traffic_data, traffic_section
from f1sim.web_wet import WET_CSS, WET_JS, build_wet_page_data, wet_summary
from f1sim.wet import WET_COMPOUNDS
from f1sim.weather import (MEASURED_WEAR_PCT, MEASURED_WEAR_RACES, MEASURED_WEAR_STDERR,
                           MEASURED_WEAR_YEARS, TEMP_DELTA_LIMIT, WEAR_PCT_LIMIT, Z95, summarize)

EDIT_STOPS = 3           # the page offers 0 to 3 stops (more if the real strategy had more)
CHECK_TOLERANCE = 0.001  # seconds; the page's self-check allows this much difference
SAMPLES_PER_STOPS = 2    # random self-check strategies per driver, for each of 0 to 3 stops

# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def _plain(strategy: Strategy) -> list:
    """[compounds, pit laps, start ages] as plain lists."""
    return [list(strategy.compounds), list(strategy.pit_laps), list(strategy.start_ages)]


def sample_strategies(rng: random.Random, laps: int, compounds: list[str],
                      per_stops: int = SAMPLES_PER_STOPS,
                      first_lap: int = 1) -> list[Strategy]:
    """Random strategies with 0 to 3 stops over ``laps`` laps, for the self-check.

    Compounds are drawn from ``compounds``; pit laps are any distinct in-laps
    (``first_lap``, the race start lap, to laps - 1); start ages are mostly
    new, sometimes used, so every term of the simulator is exercised. Every
    compound appears at least once.
    """
    out: list[Strategy] = []
    for stops in range(0, EDIT_STOPS + 1):
        if stops > laps - first_lap:
            break
        for _ in range(per_stops):
            seq = [rng.choice(compounds) for _ in range(stops + 1)]
            pits = sorted(rng.sample(range(first_lap, laps), stops))
            ages = [rng.choice((0, 0, 1, 3))] + [rng.choice((0, 0, 0, 2)) for _ in range(stops)]
            out.append(Strategy(seq, pits, ages))
    used = {c for s in out for c in s.compounds}
    for c in compounds:
        if c not in used:
            out.append(Strategy([c]))
    return out


def build_page_data(race: Race, model: TyreModel, sim: Simulator | None = None,
                    limits: Limits = Limits(), seed: int = 1,
                    per_stops: int = SAMPLES_PER_STOPS, track: dict | None = None,
                    track_note: str = "", logos: Path | None = None) -> dict:
    """Everything the page embeds, as plain JSON-ready values.

    ``track`` is the circuit from ``f1sim.track.build_track`` for the track
    view, or None with the reason in ``track_note``. ``logos`` is a folder with the
    teams' logos (``f1sim.web_livery``); None leaves them out.

    Drivers: classified finishers with a fitted pace whose real strategy can
    be simulated (fitted compounds only); every other driver is listed in
    ``skipped`` with the reason. Each driver's ``checks`` are
    [compounds, pit laps, start ages, total] from ``Simulator.simulate``: the
    real strategy, the optimizer's best (``limits``) and a seeded random
    sample. No lap-by-lap race data is embedded.
    """
    model = model.unadjusted()   # the page applies its own weather setting
    sim = sim or Simulator(race, model)
    start = sim.start
    caps = stint_caps(race, model, limits)
    compounds = [c for c in DRY_COMPOUNDS if c in model.compounds] + \
                [c for c in model.compounds if c not in DRY_COMPOUNDS]
    rng = random.Random(seed)
    cache: dict = {}
    drivers, skipped = [], []
    # red flags after the race start: their stoppage is in the real race time, not in the simulation
    red_flags = sum(1 for p in _neutral_periods(race)[0]
                    if p.kind == "RED" and p.start_lap >= start.lap and p.end_time is not None)
    for r in _by_position(race):
        d = r["driver_number"]
        who = _who(race, d)
        reason = _not_classified(race, d)
        if reason:
            skipped.append([who, reason])
            continue
        if d not in model.driver_pace:
            skipped.append([who, f"no fitted pace in the tyre model (it needs at least "
                                 f"{MIN_DRIVER_LAPS} clean laps from a driver)"])
            continue
        laps = completed_laps(race, d)
        if laps - start.lap + 1 < 2:
            skipped.append([who, f"completed {laps} lap(s); a pit stop needs at least 2"
                                 + ("" if start.lap == 1 else
                                    f" from the restart on lap {start.lap}")])
            continue
        notes: list[str] = []
        try:
            real = real_strategy(race, d, laps, notes, start)
        except ValueError as error:
            skipped.append([who, f"the real strategy cannot be read from the data ({error})"])
            continue
        missing = [c for c in real.compounds if c not in model.compounds]
        if missing:
            skipped.append([who, f"the real strategy ({real.label()}) uses {missing[0]}, which "
                                 "the tyre model did not fit for this race, so it cannot be "
                                 "simulated"])
            continue

        if laps < race.total_laps:
            notes.append(f"{who} completed {laps} of {race.total_laps} laps; every total here "
                         f"covers those {laps} laps.")
        if any(real.start_ages[1:]):
            used = ", ".join(f"{c} {a} lap{'s' if a != 1 else ''} old"
                             for c, a in zip(real.compounds[1:], real.start_ages[1:]) if a)
            notes.append(f"The real strategy fitted used tyres at a stop ({used}); yours fits "
                         "new ones.")
        neutral = neutral_laps(race, d)
        free = sim.free_laps(d)
        for pit in real.pit_laps:
            if pit in free:
                notes.append(f"The real stop on lap {pit} was a tyre change during the red flag: "
                             "free, for any strategy that stops on that lap.")
            elif pit in neutral or pit + 1 in neutral:
                notes.append(f"The real stop on lap {pit} came under (or next to) a safety car "
                             "or VSC, where a stop costs less; the simulation charges a full "
                             "green-flag stop.")

        times = span_lap_times(race, d, start)
        span = range(start.lap, laps + 1)
        real_total = sum(times[n] for n in span) if all(n in times for n in span) else None
        best = optimize(sim, d, limits, laps, keep=1, caps=caps, _cache=cache).best

        cases = [real] + ([best.strategy] if best is not None else [])
        cases += sample_strategies(rng, laps, compounds, per_stops, start.lap)
        checks = [_plain(s) + [sim.simulate(d, s, laps=laps, keep_laps=False).total_time]
                  for s in cases]
        green = None     # the real strategy's error on green laps only, which leaves the stoppage out
        if red_flags:
            try:
                _, _, green_laps, green_error = _compare(
                    race, d, sim.simulate(d, real, laps=laps), start.lap, laps, start)
                green = [green_error, green_laps]
            except ValueError:
                pass
        info = race.driver(d) or {}
        drivers.append({
            "n": d, "code": who, "name": str(info.get("full_name") or ""),
            "pos": r.get("position"), "laps": laps, "pace": model.driver_pace[d],
            "real": _plain(real), "realTotal": real_total,
            "best": _plain(best.strategy) if best is not None else None,
            "notes": notes, "checks": checks,
            # in-laps on which a stop costs nothing (a tyre change during a red flag)
            "free": sorted(free),
            # [lap, seconds]: the restart loss after a red flag later in the race
            "restart": [[n, s] for n, s in sorted(sim.restart_extra(d).items())],
            "green": green,
        })
    traffic, traffic_note = None, ""
    if drivers:
        try:
            traffic = build_traffic_data(race, model, drivers, sample_strategies, start.lap,
                                         compounds)
        except (ValueError, KeyError) as error:
            traffic_note = str(error)
    pl = sim.pit_loss
    return {
        "race": model.race_name, "raceLaps": race.total_laps, "compounds": compounds,
        # [offset, degradation, curvature (0 for a straight line)] per compound
        "model": {c: [model.compounds[c].offset, model.compounds[c].deg_per_lap,
                      model.compounds[c].deg2] for c in compounds},
        "fuel": model.fuel_per_lap, "start": sim.start_loss.seconds,
        "startLap": start.lap, "startCause": start.cause, "startKind": start.kind,
        "pit": {"inLap": pl.in_lap, "outLap": pl.out_lap, "total": pl.total,
                "stops": pl.stops_used, "spread": pl.spread},
        "caps": {c: caps[c].laps for c in compounds if c in caps},
        "minStint": limits.min_stint, "maxStops": EDIT_STOPS, "bestMaxStops": limits.max_stops,
        "tolerance": CHECK_TOLERANCE, "drivers": drivers, "skipped": skipped,
        "warnings": list(model.warnings),
        "weather": _weather_data(race), "redFlags": red_flags,
        # the traffic view (f1sim.web_traffic): None, with the reason, if it cannot be built
        "traffic": traffic, "trafficNote": traffic_note,
        "track": track, "trackNote": track_note,
        # a race the dry model runs keeps a dry sky; only f1sim.web_wet's pages use "overcast"
        "setting": dict(setting_for(str(race.session.get("circuit_short_name") or "")), overcast=0),
        # the cars' numbers, teams and logos in the track view (f1sim.web_livery)
        "livery": livery_data(race, logos if track else None),
    }


def _weather_data(race: Race) -> dict:
    s = summarize(race)
    return {"trackMin": s.track_min, "trackMax": s.track_max, "rainLaps": s.rain_laps,
            "tempLimit": TEMP_DELTA_LIMIT, "wearLimit": WEAR_PCT_LIMIT,
            "wearDefault": MEASURED_WEAR_PCT, "wearStderr": MEASURED_WEAR_STDERR,
            "wearRaces": MEASURED_WEAR_RACES, "wearYears": MEASURED_WEAR_YEARS}


def embed_json(value) -> str:
    """JSON that is safe inside a <script> element: no '<', '>' or '&' (so no
    '</script>' or '<!--'), and only ASCII (so U+2028 and U+2029 are escaped)."""
    text = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------

_PAGE_CSS = _CSS + """
:root, :root:root { color-scheme: dark; --bg: #0a0a0b; --text: #f3f1ec; --muted: #a09e99; --grid: #242427;
  --axis: #5d5c5a; --s0: #9c9c9c; --s1: #4b98f2; --s2: #f2702a; --panel: #141416; --field: #1d1d20;
  --warn: #f2b84b; --bad: #ff8a80; --good: #7bd88f;
  --display: Bahnschrift, "DIN Alternate", "Roboto Condensed", "Arial Narrow", system-ui, sans-serif; }
body { font-size: 15px; }
main { max-width: 1160px; }
h1, h2, h3, .verdict { font-family: var(--display); font-stretch: 85%; }
h1 { font-size: 1.5rem; font-weight: 600; margin: 0; }
h2 { font-size: 1.15rem; font-weight: 600; }
.about, .panel { background: var(--panel); border-radius: 12px; padding: 14px 18px; margin: 1em 0; }
.about { font-size: 0.92rem; }
.field { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; margin: 0.6em 0; }
label, legend { font-weight: 500; }
select, input, button { font: inherit; color: var(--text); background: var(--field);
  border: 1px solid transparent; border-radius: 8px; padding: 6px 10px; min-height: 38px; }
select:hover, input:hover, button:hover { border-color: var(--axis); }
select { max-width: 100%; }
button { cursor: pointer; padding: 6px 14px; }
button:disabled { opacity: 0.5; cursor: default; }
:focus-visible { outline: 2px solid var(--text); outline-offset: 2px; }
input[type=number] { width: 5.2em; font-variant-numeric: tabular-nums; }
input[type=range] { flex: 1 1 120px; min-width: 100px; padding: 0; border: 0; background: none;
  accent-color: var(--s2); min-height: 32px; }
fieldset { border: 0; margin: 0; padding: 0; min-width: 0; }
fieldset.stint { border-top: 1px solid var(--grid); padding: 10px 0 4px; margin-top: 10px; }
fieldset.stint legend { float: left; width: 100%; padding: 0; }
fieldset.stint .field { clear: both; margin: 0; }
fieldset.weather { border-top: 1px solid var(--grid); margin-top: 14px; padding-top: 12px; }
fieldset.weather legend { float: left; width: 100%; padding: 0; font-weight: 600; }
fieldset.weather .field { clear: both; justify-content: space-between; flex-wrap: nowrap; }
.stop { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; margin: 8px 0 4px; }
.verdict { font-size: 1.3rem; }
.warnings, .notes { padding-left: 1.2em; }
.warnings li { color: var(--warn); }
.error { color: var(--bad); font-weight: 600; }
.check.ok { color: var(--good); }
.check.bad { color: var(--bad); font-weight: 700; border: 2px solid var(--bad); padding: 6px 10px;
  border-radius: 6px; }
tr.diff td { font-weight: 600; }
footer { border-top: 1px solid var(--grid); margin-top: 2em; padding-top: 0.6em; font-size: 0.9rem; }
td.wrap { white-space: normal; min-width: 7em; }
td.flag { white-space: normal; color: var(--warn); }
details.more { border-top: 1px solid var(--grid); padding: 4px 0; }
details.more > summary, .quiet > summary { cursor: pointer; }
details.more > summary { padding: 10px 0; }
details.more > summary h2 { display: inline; margin: 0 0 0 4px; }
.quiet { color: var(--muted); font-size: 0.88rem; margin: 0.5em 0; }
@media (max-width: 600px) { th, td { padding-right: 6px; } .verdict { font-size: 1.15rem; } }
[hidden] { display: none !important; }
/* the dry page: the race on the left, what you change on the right */
main.desk { max-width: 1560px; padding: 18px 24px; }
.top { display: flex; flex-wrap: wrap; align-items: baseline; gap: 2px 18px; margin-bottom: 14px; }
.top p { margin: 0; }
.race { order: 1; margin-left: auto; color: var(--muted); } .race select { margin-left: 6px; }
#app { display: grid; grid-template-columns: minmax(0, 1fr) 350px; gap: 24px; align-items: start; }
#app > .panel { grid-column: 2; grid-row: 1; margin: 0; position: sticky; top: 14px;
  max-height: calc(100vh - 28px); overflow: auto; }
#app > .panel h2 { margin: 0 0 8px; }
#driver { width: 100%; }
#app > .result { grid-column: 1; grid-row: 1; min-width: 0; }
.desk #verdict { font-size: 2.6rem; line-height: 1.05; margin: 0; letter-spacing: -0.01em; }
.desk #verdict.slow { color: #ff9d66; } .desk #verdict.fast { color: var(--good); }
#verdict-sub { margin: 4px 0 12px; }
.tyre { width: 12px; height: 12px; border-radius: 50%; border: 3px solid var(--axis); }
.SOFT { --tyre: #ef3b43; } .MEDIUM { --tyre: #f7cd21; } .HARD { --tyre: #ecebe6; }
.INTERMEDIATE { --tyre: #35b457; } .WET { --tyre: #3a78dd; }
.tyre[class*=" "] { border-color: var(--tyre); }
#strip { position: relative; margin: 14px 0 4px; padding-left: 52px; touch-action: pan-y; user-select: none; }
.lane { position: relative; height: 34px; margin-bottom: 6px; cursor: pointer; }
.lane.real { height: 14px; }
.lane > b { position: absolute; left: -52px; top: 50%; transform: translateY(-50%); font-size: 0.85rem; font-weight: 600; }
.lane.mine > b { color: var(--s2); } .lane.real > b { color: var(--s1); }
.seg { position: absolute; top: 0; bottom: 0; background: var(--field); border-bottom: 4px solid var(--tyre);
  border-radius: 4px; overflow: hidden; white-space: nowrap; padding: 4px 9px; font-size: 0.82rem; }
.lane.real .seg { padding: 0; }
.grip { position: absolute; top: -5px; bottom: -5px; width: 26px; margin-left: -13px; cursor: ew-resize; touch-action: none; }
.grip::before { content: ""; position: absolute; left: 10px; width: 6px; top: 0; bottom: 0; border-radius: 3px; background: var(--s2); }
.grip:hover::before, .grip.on::before { left: 9px; width: 8px; background: var(--text); }
#strip-now { position: absolute; top: -6px; bottom: 0; width: 2px; margin-left: -1px; background: var(--text); pointer-events: none; }
@media (max-width: 1000px) { #app { display: block; } main.desk { padding: 12px; }
  #app > .panel { position: static; max-height: none; margin-bottom: 18px; } .desk #verdict { font-size: 1.9rem; } }
@media (prefers-reduced-motion: no-preference) { .grip::before { transition: width 0.12s, left 0.12s; } }
""" + WET_CSS + TRACK_CSS

# The simulator below mirrors f1sim.sim.Simulator.simulate (no safety-car
# hooks) operation for operation, so the totals match the Python ones.
_JS_BASE = r"""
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
  var WETRACE = D.kind === "wet";            // a wet race: the wet-race model runs it (f1sim.web_wet)
  var svg = $("chart");
  var SVG_NS = svg.namespaceURI;
  var NAMES = {S: "SOFT", SOFT: "SOFT", M: "MEDIUM", MEDIUM: "MEDIUM", H: "HARD", HARD: "HARD",
    I: "INTERMEDIATE", INTER: "INTERMEDIATE", INTERMEDIATE: "INTERMEDIATE", W: "WET", WET: "WET"};
  var SHORT = {SOFT: "S", MEDIUM: "M", HARD: "H", INTERMEDIATE: "I", WET: "W"};
  var narrowQuery = window.matchMedia("(max-width: 600px)");
  var WEAR_DEFAULT = WETRACE ? 0 : D.weather.wearDefault;   // measured across races (f1sim.weather)
  var state = {drv: null, comps: [], pits: [], temp: 0, wear: WEAR_DEFAULT, allowFilled: false};
  var inputs = {comp: [], num: [], range: [], legend: []};
  var lastHash = null;
  var lastRun = null;

  // ---- small helpers
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
  function has(obj, key) { return Object.prototype.hasOwnProperty.call(obj, key); }
  function plural(n, word) { return n + " " + word + (n === 1 ? "" : "s"); }
  function fixed(v, d) {
    if (Math.abs(v) < 0.5 * Math.pow(10, -d)) v = 0;
    return v.toFixed(d);
  }
  function signed(v, d) { var s = fixed(v, d); return (s.charAt(0) === "-" ? "" : "+") + s; }
  function isLap(p) { return typeof p === "number" && isFinite(p) && Math.floor(p) === p; }
  function label(comps, pits) {
    var parts = [comps[0]];
    for (var k = 0; k < pits.length; k++) parts.push(String(pits[k]), comps[k + 1]);
    return parts.join(" ");
  }
  function shortText(comps, pits) {
    var parts = [SHORT[comps[0]] || comps[0]];
    for (var k = 0; k < pits.length; k++) parts.push(String(pits[k]), SHORT[comps[k + 1]] || comps[k + 1]);
    return parts.join("-");
  }
  function sameList(a, b) {
    if (a.length !== b.length) return false;
    for (var i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }
  // a tyre this page can run: fitted by the tyre model, or offered by the wet model
  function fitted(c) { return WETRACE ? D.compounds.indexOf(c) >= 0 : has(D.model, c); }
  function maxStops(drv) {
    return Math.max(D.maxStops, drv.real[1].length, drv.best ? drv.best[1].length : 0);
  }

  // ---- the simulator (f1sim.sim.Simulator.simulate, no safety-car hooks)
  function problems(drv, comps, pits) {
    var out = [], laps = drv.laps;
    for (var c = 0; c < comps.length; c++) {
      if (!fitted(comps[c])) out.push("Stint " + (c + 1) + ": " + (D.kind === "wet" ? "the wet model has no " +
        comps[c] + " tyres for this race." : comps[c] + " was not fitted for this race, so it cannot be simulated."));
    }
    if (comps.length !== pits.length + 1) out.push("Each stop needs a tyre after it.");
    for (var k = 0; k < pits.length; k++) {
      var p = pits[k], name = "Stop " + (k + 1);
      if (!isLap(p)) {
        out.push(name + ": enter a whole lap number.");
      } else if (p < D.startLap || p > laps - 1) {
        out.push(name + ": lap " + p + " is outside the race" + (D.startLap > 1 ? " (it is " +
          "simulated from the restart on lap " + D.startLap + ")" : "") + ". A pit lap is the " +
          "in-lap, so it must be " + D.startLap + " to " + (laps - 1) + " (" + drv.code +
          " completed " + laps + " laps).");
      } else if (k > 0 && isLap(pits[k - 1]) && p <= pits[k - 1]) {
        out.push(name + " (lap " + p + ") must come after stop " + k + " (lap " + pits[k - 1] +
          "). Pit laps must go up.");
      }
    }
    return out;
  }

  function simulate(drv, comps, pits, ages, laps, wear, pace0) {
    var bad = problems(drv, comps, pits);
    if (bad.length) throw new Error(bad[0]);
    var inLoss = {}, outLoss = {};
    for (var k = 0; k < pits.length; k++) {
      var free = (drv.free || []).indexOf(pits[k]) >= 0;   // tyre change during a red flag
      inLoss[pits[k]] = free ? 0 : D.pit.inLap;
      outLoss[pits[k] + 1] = free ? 0 : D.pit.outLap;
    }
    var pace = pace0 === undefined ? drv.pace : pace0, fuel = D.fuel, start = D.start;
    var restart = {};   // first racing lap after a red flag later in the race
    (drv.restart || []).forEach(function (x) { restart[x[0]] = x[1]; });
    var rows = [], total = 0.0, stints = [];
    var firsts = [D.startLap].concat(pits.map(function (p) { return p + 1; }));
    var lasts = pits.concat([laps]);
    for (var s = 0; s < comps.length; s++) {
      var fit = D.model[comps[s]];
      var base = pace + fit[0], deg = wear === undefined ? fit[1] : fit[1] * wear;
      var deg2 = wear === undefined ? fit[2] : fit[2] * wear;   // both wear terms scale
      var stintTime = 0.0;
      for (var n = firsts[s]; n <= lasts[s]; n++) {
        var age = ages[s] + n - firsts[s];
        var t = base + deg * age + deg2 * age * age - fuel * n;
        var kinds = [], clean = t;
        if (n === D.startLap) { t += start; kinds.push(D.startLap === 1 ? "start" : "restart"); }
        if (has(restart, n)) { t += restart[n]; kinds.push("restart"); }
        if (has(outLoss, n)) { t += outLoss[n]; kinds.push("out"); }
        if (has(inLoss, n)) { t += inLoss[n]; kinds.push("in"); }
        total += t;
        stintTime += t;
        rows.push({lap: n, compound: comps[s], age: age, time: t, kind: kinds.join("+"),
          // for the track view: the lap without its losses, the losses, the cost of wear
          base: clean, start: (n === D.startLap ? start : 0) + (has(restart, n) ? restart[n] : 0),
          inLoss: inLoss[n] || 0, outLoss: outLoss[n] || 0, worn: deg * age + deg2 * age * age});
      }
      stints.push({compound: comps[s], first: firsts[s], last: lasts[s], age0: ages[s],
        time: stintTime});
    }
    return {total: total, laps: rows, stints: stints};
  }

  // compare.build_report: your first set has the real first set's age if it is
  // the same compound (the car starts on its qualifying tyres); later sets are new.
  function yourAges(drv, comps) {
    var ages = comps.map(function () { return 0; });
    if (drv.real[0][0] === comps[0] && drv.real[2][0]) ages[0] = drv.real[2][0];
    return ages;
  }

  // ---- weather what-if (f1sim.weather.wear_factor): the temperature change is
  // yours; the wear rate is measured unless you change it
  function weatherProblems() {
    var W = D.weather, out = [];
    if (typeof state.temp !== "number" || !isFinite(state.temp)) out.push("Track temperature change: enter a number.");
    else if (Math.abs(state.temp) > W.tempLimit) out.push("Track temperature change must be within " + W.tempLimit + " C either way.");
    if (typeof state.wear !== "number" || !isFinite(state.wear)) out.push("Wear change: enter a number.");
    else if (Math.abs(state.wear) > W.wearLimit) out.push("Wear change must be within " + W.wearLimit + " % either way.");
    if (!out.length && wearFactor() < 0) out.push("That temperature and wear change scale wear by " +
      wearFactor().toFixed(2) + ": below 0, tyres would gain grip with age.");
    return out;
  }
  function wearFactor() { return 1 + state.wear / 100 * state.temp / 10; }
  function weatherActive() { return state.temp !== 0 && state.wear !== 0; }
  function wearSource() {
    return state.wear === WEAR_DEFAULT ? "measured across " + D.weather.wearRaces + " races" :
      "set by you, not measured";
  }
  function weatherText() {
    if (state.temp === 0) return state.wear === WEAR_DEFAULT ? "" :
      "No effect while the track temperature change is 0.";
    if (state.wear === 0) return "No effect: the wear change is 0.";
    return "Weather what-if, your setting: track " + signed(state.temp, 0) + " C vs the real " +
      "race. Tyre wear " + signed(state.wear, state.wear % 1 === 0 ? 0 : 1) + " % per 10 C, " + wearSource() + "; so " +
      "all tyre wear x" + wearFactor().toFixed(2) + ". Pace on new tyres, pit loss and start " +
      "loss are unchanged. The model's best above was found at the real temperature, so " +
      "another strategy may now be faster." + downhillText();
  }
  function downhillText() {
    var f = wearFactor(), out = "";
    D.compounds.forEach(function (c) {
      if (D.model[c][1] < 0) out += " " + c + "'s fitted wear starts downhill (new tyres " +
        "gaining time), so scaling its wear by x" + f.toFixed(2) + " makes its early laps " +
        (f > 1 ? "faster" : "slower") + "; read " + c + " results under this what-if with care.";
    });
    return out;
  }
  function readNumber(id) {
    var v = $(id).value;
    return v === "" ? NaN : Number(v);
  }

  // ---- self-check against the Python totals embedded in the page
  function selfCheck() {
    var n = 0, ok = 0, worst = null;
    D.drivers.forEach(function (drv) {
      drv.checks.forEach(function (c) {
        n += 1;
        var diff;
        try { diff = Math.abs(simulate(drv, c[0], c[1], c[2], drv.laps).total - c[3]); }
        catch (e) { diff = Infinity; }
        if (diff <= D.tolerance) ok += 1;
        else if (!worst || !(diff <= worst.diff)) worst = {diff: diff, who: drv.code, what: label(c[0], c[1])};
      });
    });
    if (n > 0 && ok === n) {
      checkLine.className = "check ok";
      checkLine.textContent = "Self-check: " + ok + " of " + n + " totals match the Python " +
        "simulator (within " + D.tolerance + " s).";
    } else {
      checkLine.className = "check bad";
      checkLine.textContent = "Self-check FAILED: only " + ok + " of " + n + " totals match " +
        "the Python simulator (within " + D.tolerance + " s)" + (worst ? "; worst: " +
        worst.who + " " + worst.what + ", off by " + (isFinite(worst.diff) ?
        worst.diff.toFixed(6) + " s" : "an error") : "") + ". Do not trust the numbers on " +
        "this page.";
    }
  }

  // ---- strategy text, as f1sim.compare.parse_strategy (range checks are left
  // to the editor, which shows them as messages)
  function parseStrategy(text, drv) {
    var tokens = String(text).trim().split(/[\s,>+\-]+/).filter(function (t) { return t; });
    if (!tokens.length) throw new Error("it is empty.");
    var comps = [], pits = [], wantCompound = true;
    tokens.forEach(function (token) {
      var word = token.toUpperCase();
      if (/^[0-9]+$/.test(token)) {
        if (!comps.length) throw new Error("it must start with a tyre, not pit lap " + token + ".");
        if (wantCompound) throw new Error("two pit laps in a row (" + pits[pits.length - 1] + " then " + token + ").");
        pits.push(parseInt(token, 10));
        wantCompound = true;
      } else if (has(NAMES, word)) {
        if (!wantCompound) throw new Error("two tyres in a row (" + comps[comps.length - 1] + " then " + NAMES[word] + ").");
        comps.push(NAMES[word]);
        wantCompound = false;
      } else {
        throw new Error("unknown tyre '" + token + "': use S, M or H, or SOFT, MEDIUM or HARD.");
      }
    });
    if (wantCompound) throw new Error("it ends with pit lap " + pits[pits.length - 1] + ": add the tyre fitted at that stop.");
    comps.forEach(function (c) {
      if (!fitted(c)) throw new Error((D.kind === "wet" ? "the wet model has no " + c + " tyres for this race; it has: " :
        "the tyre model did not fit " + c + " for this race; fitted: ") + D.compounds.join(", ") + ".");
    });
    if (pits.length > maxStops(drv)) throw new Error("it has " + pits.length + " stops; this page allows up to " + maxStops(drv) + ".");
    return {comps: comps, pits: pits};
  }

  // ---- the link (#driver=LEC&s=M-20-H)
  function readHash() {
    var h = window.location.hash.replace(/^#/, "");
    if (!h) return null;
    var out = {};
    h.split("&").forEach(function (part) {
      var i = part.indexOf("=");
      if (i < 0) return;
      var value;
      try { value = decodeURIComponent(part.slice(i + 1).replace(/\+/g, " ")); }
      catch (e) { value = ""; }
      out[part.slice(0, i)] = value;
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
  function applyHash() {
    var h = readHash();
    linkMessage("");
    if (!h || (!has(h, "driver") && !has(h, "s"))) return false;
    var drv = D.drivers[0];
    if (has(h, "driver")) {
      var found = findDriver(h.driver);
      if (!found) {
        linkMessage("The link names driver '" + h.driver + "', who is not on this page (see " +
          "\"Drivers left out\"). Showing " + drv.code + " instead.");
        loadDriver(drv, null);
        return true;
      }
      drv = found;
    }
    var parsed = null;
    if (has(h, "s")) {
      try { parsed = parseStrategy(h.s, drv); }
      catch (e) { linkMessage("The strategy in the link could not be read: " + e.message + " Showing the real strategy."); }
    }
    if (WETRACE) {
      state.allowFilled = h.filled === "1";
      $("allow-filled").checked = state.allowFilled;
      // the wet page's older links: each switch moved by so many laps (f1sim.wet --inters, --slicks)
      if (!parsed && !has(h, "s") && (has(h, "inters") || has(h, "slicks"))) {
        var by = function (k) { var t = String(h[k] || "0").trim().replace(/^\+/, ""); return /^-?[0-9]+$/.test(t) ? parseInt(t, 10) : NaN; };
        try {
          if (isNaN(by("inters")) || isNaN(by("slicks"))) throw new Error("a switch move must be a whole number of laps");
          parsed = wtShift(wtReal(drv), by("inters"), by("slicks"));
        } catch (e) {
          linkMessage("The switch move in the link cannot be made: " + wtSays(e.message) + ". Showing the real strategy.");
          $("refusal-line").textContent = e.message;
        }
      }
    } else setWeather(has(h, "t") ? Number(h.t) : 0, has(h, "w") ? Number(h.w) : WEAR_DEFAULT);
    loadDriver(drv, parsed);
    return true;
  }
  function setWeather(temp, wear) {
    state.temp = isFinite(temp) ? temp : 0;
    state.wear = isFinite(wear) ? wear : WEAR_DEFAULT;
    $("temp").value = String(state.temp);
    $("wear").value = String(state.wear);
  }
  function writeHash() {
    var h = "#" + (D.key ? "race=" + D.key + "&" : "") + "driver=" + encodeURIComponent(state.drv.code) + "&s=" +
      encodeURIComponent(shortText(state.comps, state.pits));
    if (state.temp !== 0 || state.wear !== WEAR_DEFAULT) h += "&t=" + state.temp + "&w=" + state.wear;
    if (state.allowFilled) h += "&filled=1";
    if (h === window.location.hash) return;
    lastHash = h;
    try { window.history.replaceState(null, "", h); }
    catch (e) { window.location.replace(h); }
  }

  // ---- the editor
  function loadDriver(drv, strategy) {
    state.drv = drv;
    $("driver").value = String(drv.n);
    $("real-line").textContent = "Real strategy: " + label(drv.real[0], drv.real[1]) + " (" +
      plural(drv.real[1].length, "stop") + "), " + drv.laps + " laps." + (WETRACE ? " Switches: " +
      (wtSwitches(drv.real[0], drv.real[1]).map(function (f) { return f[1] + " on lap " + drv.real[1][f[0]]; }).join("; ") ||
      "none between slicks and inters/wets") + "." : "");
    if (!WETRACE) {         // a wet race has no model's best: the wet model has no optimizer
      $("best").disabled = !drv.best;
      $("best-line").textContent = drv.best ? "Model's best: " + label(drv.best[0], drv.best[1]) +
        " (from the optimizer: 1 to " + D.bestMaxStops + " stops, two dry compounds, stints of " +
        D.minStint + " laps up to each compound's cap)." :
        "Model's best: no strategy fits the optimizer's limits for " + drv.laps + " laps.";
    }
    var s = strategy || {comps: drv.real[0], pits: drv.real[1]};
    setStrategy(s.comps, s.pits);
  }
  function setStrategy(comps, pits) {
    state.comps = comps.slice();
    state.pits = pits.slice();
    buildEditor();
    update();
  }
  function otherCompound(c) {
    if (WETRACE) {            // in the wet: the other tyre type, inters for slicks and medium for wetter ones
      var want = wtGroup(c) === "SLICK" ? "INTERMEDIATE" : "MEDIUM";
      if (D.compounds.indexOf(want) >= 0) return want;
    }
    for (var i = 0; i < D.compounds.length; i++) if (D.compounds[i] !== c) return D.compounds[i];
    return c;
  }
  function setStops(n) {
    var laps = state.drv.laps;
    while (state.pits.length > n) { state.pits.pop(); state.comps.pop(); }
    while (state.pits.length < n) {
      var k = state.pits.length;
      var first = k ? state.pits[k - 1] + 1 : D.startLap;
      if (!isLap(first)) first = D.startLap;
      state.pits.push(Math.min(Math.max(D.startLap, Math.floor((first + laps) / 2)), laps - 1));
      state.comps.push(otherCompound(state.comps[k]));
    }
    buildEditor();
    update();
  }
  function stintLaps(k) {
    var laps = state.drv.laps;
    var inRace = function (p) { return isLap(p) && p >= D.startLap && p <= laps - 1; };
    if ((k > 0 && !inRace(state.pits[k - 1])) || (k < state.pits.length && !inRace(state.pits[k]))) return "laps ?";
    var first = k === 0 ? D.startLap : state.pits[k - 1] + 1;
    var last = k === state.pits.length ? laps : state.pits[k];
    if (last < first) return "laps ?";
    return "laps " + first + "-" + last + " (" + plural(last - first + 1, "lap") + ")";
  }
  function buildEditor() {
    var drv = state.drv, box = $("stints"), stops = $("stops");
    clear(stops);
    for (var n = 0; n <= maxStops(drv); n++) {
      var o = el("option", null, n === 0 ? "0 (no stop)" : String(n));
      o.value = String(n);
      stops.appendChild(o);
    }
    stops.value = String(state.pits.length);
    clear(box);
    inputs = {comp: [], num: [], range: [], legend: []};
    state.comps.forEach(function (comp, k) {
      var fs = el("fieldset", "stint");
      var lg = el("legend");
      lg.appendChild(document.createTextNode("Stint " + (k + 1) + " "));
      var span = el("span", "muted");
      lg.appendChild(span);
      fs.appendChild(lg);
      var row = el("div", "field");
      var id = "tyre-" + k;
      var lab = el("label", null, "Tyre");
      lab.htmlFor = id;
      var sel = el("select");
      sel.id = id;
      D.compounds.forEach(function (c) {
        var o = el("option", null, c);
        o.value = c;
        sel.appendChild(o);
      });
      sel.value = comp;
      sel.addEventListener("change", function () { state.comps[k] = sel.value; update(); });
      var dot = el("i", "tyre " + comp);
      sel.addEventListener("change", function () { dot.className = "tyre " + sel.value; });
      row.appendChild(lab);
      row.appendChild(dot);
      row.appendChild(sel);
      fs.appendChild(row);
      box.appendChild(fs);
      inputs.comp.push(sel);
      inputs.legend.push(span);
      if (k < state.pits.length) {
        var stop = el("div", "stop");
        var numId = "pit-" + k;
        var nl = el("label", null, "Stop " + (k + 1) + ": in-lap");
        nl.htmlFor = numId;
        var num = el("input");
        num.type = "number"; num.id = numId; num.min = String(D.startLap); num.max = String(drv.laps - 1);
        num.step = "1"; num.inputMode = "numeric";
        num.value = isLap(state.pits[k]) ? String(state.pits[k]) : "";
        var range = el("input");
        range.type = "range"; range.min = String(D.startLap); range.max = String(drv.laps - 1); range.step = "1";
        range.setAttribute("aria-label", "Stop " + (k + 1) + " in-lap, slider");
        if (isLap(state.pits[k])) range.value = String(state.pits[k]);
        num.addEventListener("input", function () {
          var text = num.value.trim();
          var v = text === "" ? NaN : Number(text);
          state.pits[k] = v;
          if (isLap(v) && v >= D.startLap && v <= drv.laps - 1) range.value = String(v);
          update();
        });
        range.addEventListener("input", function () {
          state.pits[k] = Number(range.value);
          num.value = range.value;
          update();
        });
        stop.appendChild(nl);
        stop.appendChild(num);
        stop.appendChild(range);
        box.appendChild(stop);
        inputs.num.push(num);
        inputs.range.push(range);
      }
    });
  }

  // ---- output
  function cell(row, text, cls) { var c = el("td", cls, text); row.appendChild(c); return c; }
  function headRow(table, names, numeric) {
    var tr = el("tr");
    names.forEach(function (name, i) { tr.appendChild(el("th", numeric[i] ? "n" : null, name)); });
    table.appendChild(tr);
  }
  function stintTable(title, comps, pits, result) {
    var wrap = el("div");
    wrap.appendChild(el("h3", null, title + ": " + label(comps, pits)));
    var scroll = el("div", "scroll");
    var table = el("table");
    headRow(table, ["Stint", "Tyre", "Laps", "Count", "Tyre age", "Time, s", "Check"],
      [true, false, false, true, false, true, false]);
    result.stints.forEach(function (s, i) {
      var tr = el("tr");
      var n = s.last - s.first + 1;
      cell(tr, String(i + 1), "n");
      cell(tr, s.compound);
      cell(tr, s.first + "-" + s.last);
      cell(tr, String(n), "n");
      cell(tr, s.age0 + " to " + (s.age0 + n - 1));
      cell(tr, s.time.toFixed(2), "n");
      var flags = [];
      if (has(D.caps, s.compound) && D.caps[s.compound] > 0 && n > D.caps[s.compound]) flags.push("over cap (" + D.caps[s.compound] + ")");
      if (n < D.minStint) flags.push("under " + D.minStint);
      cell(tr, flags.join("; "), "flag");
      table.appendChild(tr);
    });
    scroll.appendChild(table);
    wrap.appendChild(scroll);
    return wrap;
  }
  function warningsFor(drv, comps, result) {
    var out = [];
    var dry = {};
    comps.forEach(function (c) { if (c === "SOFT" || c === "MEDIUM" || c === "HARD") dry[c] = 1; });
    if (Object.keys(dry).length < 2) out.push("Only " + Object.keys(dry).join(", ") +
      ": F1 rules require two different dry compounds in a dry race. Simulated anyway.");
    result.stints.forEach(function (s, i) {
      var n = s.last - s.first + 1, cap = D.caps[s.compound];
      if (cap && n > cap) out.push("Stint " + (i + 1) + " is " + n + " laps on " + s.compound +
        ", longer than its " + cap + "-lap cap (the oldest tyre age on a clean lap at this " +
        "race, plus one). The model has no evidence past that tyre age.");
      if (n < D.minStint) out.push("Stint " + (i + 1) + " is " + plural(n, "lap") + ", shorter " +
        "than the optimizer's minimum of " + D.minStint + " laps.");
    });
    return out;
  }
  function update() {
    if (WETRACE) { wtUpdate(); return; }
    var drv = state.drv, comps = state.comps.slice(), pits = state.pits.slice();
    inputs.legend.forEach(function (span, k) { span.textContent = stintLaps(k); });
    $("weather-line").textContent = weatherText();
    var bad = problems(drv, comps, pits).concat(weatherProblems());
    var inv = $("invalid"), out = $("output");
    clear(inv);
    if (bad.length) {
      inv.appendChild(el("p", null, "No result: fix the problem below first."));
      var ul = el("ul");
      bad.forEach(function (b) { ul.appendChild(el("li", null, b)); });
      inv.appendChild(ul);
      inv.hidden = false;
      out.hidden = true;
      lastRun = null;
      trHide();
      tkHide();
      return;
    }
    inv.hidden = true;
    out.hidden = false;
    writeHash();

    var ages = yourAges(drv, comps);
    var wear = weatherActive() ? wearFactor() : undefined;
    var mine = simulate(drv, comps, pits, ages, drv.laps, wear);
    var real = simulate(drv, drv.real[0], drv.real[1], drv.real[2], drv.laps, wear);
    var delta = mine.total - real.total;
    var same = sameList(comps, drv.real[0]) && sameList(pits, drv.real[1]) && sameList(ages, drv.real[2]);
    var verdict;
    if (same) verdict = "This is the real strategy.";
    else if (Math.abs(delta) < 0.05) verdict = "The same time as the real strategy (within 0.05 s).";
    else verdict = Math.abs(delta).toFixed(1) + " s " + (delta > 0 ? "slower" : "faster") + " than the real strategy.";
    $("verdict").textContent = verdict;
    $("verdict").className = "verdict" + (same || Math.abs(delta) < 0.05 ? "" : delta > 0 ? " slow" : " fast");
    $("verdict-sub").textContent = "Yours minus the real strategy, both simulated for " +
      drv.code + " over " + drv.laps + " laps. A few seconds either way is inside the model's error." +
      (wear === undefined ? "" : " Both use your track temperature what-if (wear x" + wear.toFixed(2) + ").");

    var nums = $("numbers");
    clear(nums);
    headRow(nums, ["", "Strategy", "Stops", "Total, s"], [false, false, true, true]);
    var rows = [
      ["Your strategy, simulated", label(comps, pits), pits.length, mine.total.toFixed(2), ""],
      ["Real strategy, simulated", label(drv.real[0], drv.real[1]), drv.real[1].length, real.total.toFixed(2), ""],
      ["Difference, yours minus real", "", "", signed(delta, 2), "diff"],
      ["Real race (sum of real lap times)", label(drv.real[0], drv.real[1]), drv.real[1].length,
        drv.realTotal === null ? "-" : drv.realTotal.toFixed(2), ""]
    ];
    rows.forEach(function (r) {
      var tr = el("tr", r[4] || null);
      cell(tr, r[0], "wrap"); cell(tr, r[1], "wrap"); cell(tr, String(r[2]), "n"); cell(tr, r[3], "n");
      nums.appendChild(tr);
    });
    $("vs-real").textContent = drv.realTotal === null ? "No real race time: a real lap time is missing." :
      "Model vs reality for " + drv.code + ": the real strategy simulated minus the real race = " +
      signed(real.total - drv.realTotal, 2) + " s" + (wear === undefined ? "." :
      "; the simulation has your track temperature what-if and the real race did not, so this is not a " +
      "check of the model.") + (D.redFlags && wear === undefined ? " A red flag stopped this race: the " +
      "stoppage is in the real race time and is not simulated, so this difference is mostly the stoppage, " +
      "not the model's error. Read the green-lap error instead: " + (drv.green ?
      signed(drv.green[0], 2) + " s over " + plural(drv.green[1], "lap") + " (laps under a safety car, " +
      "VSC or red flag, and the restart lap, left out)." : "not available, a real lap time is missing.") : "");

    var warn = $("warnings");
    clear(warn);
    warningsFor(drv, comps, mine).forEach(function (w) { warn.appendChild(el("li", null, w)); });
    warn.hidden = !warn.firstChild;

    var notes = $("driver-notes");
    clear(notes);
    var noteList = [];
    if (ages[0]) noteList.push("Your first " + comps[0] + " set is " + plural(ages[0], "lap") +
      " old, like the real one; your later sets are new.");
    noteList = noteList.concat(drv.notes);
    noteList.forEach(function (n) { notes.appendChild(el("li", null, n)); });
    notes.hidden = !noteList.length;

    var tables = $("stint-tables");
    clear(tables);
    tables.appendChild(stintTable("Your strategy, simulated", comps, pits, mine));
    tables.appendChild(stintTable("Real strategy, simulated", drv.real[0], drv.real[1], real));

    lastRun = {drv: drv, mine: mine, real: real, pits: pits, delta: delta};
    drawChart();
    drawStrip();
    trChanged(drv, comps, pits, ages);
    tkChanged();
  }

  // ---- the race as a strip of laps: drag a stop to move it, click to go there
  var strip = $("strip"), held = -1;
  function lapShare(lap) { return 100 * (lap - D.startLap + 1) / (state.drv.laps - D.startLap + 1); }
  function lane(cls, name, comps, pits) {
    var box = el("div", "lane " + cls);
    box.appendChild(el("b", null, name));
    comps.forEach(function (c, k) {
      var a = k ? lapShare(pits[k - 1]) : 0, b = k < pits.length ? lapShare(pits[k]) : 100;
      var seg = el("div", "seg " + c, cls === "mine" ? c.charAt(0) + c.slice(1).toLowerCase() + " " + stintLaps(k).replace(/^laps /, "") : null);
      seg.style.left = a + "%"; seg.style.width = "calc(" + (b - a) + "% - 2px)";
      box.appendChild(seg);
    });
    return box;
  }
  function drawStrip() {
    clear(strip);
    var mine = lane("mine", "Yours", state.comps, state.pits);
    state.pits.forEach(function (p, k) {
      var g = el("div", "grip" + (k === held ? " on" : ""));
      g.style.left = lapShare(p) + "%"; g.setAttribute("data-stop", String(k));
      mine.appendChild(g);
    });
    strip.appendChild(mine);
    strip.appendChild(lane("real", "Real", state.drv.real[0], state.drv.real[1]));
    if (tk && tk.lap() !== null) {
      var now = el("div"); now.id = "strip-now"; strip.appendChild(now); stripNow();
    }
  }
  function stripNow() {           // the playhead, where your car is in its race
    var now = $("strip-now");
    if (now && tk) now.style.left = "calc(52px + (100% - 52px) * " + lapShare(tk.lap()) / 100 + ")";
  }
  function stripLap(e) {
    var r = strip.getBoundingClientRect(), u = (e.clientX - r.left - 52) / Math.max(1, r.width - 52);
    return D.startLap - 1 + Math.max(0, Math.min(1, u)) * (state.drv.laps - D.startLap + 1);
  }
  strip.addEventListener("pointerdown", function (e) {
    var k = e.target.getAttribute("data-stop");
    if (k === null) { if (tk && e.target !== strip) tk.goTo(stripLap(e)); return; }
    held = Number(k); e.preventDefault(); strip.setPointerCapture(e.pointerId); drawStrip();
  });
  strip.addEventListener("pointermove", function (e) {
    if (held < 0) return;
    var lo = held ? state.pits[held - 1] + 1 : D.startLap, hi = held < state.pits.length - 1 ? state.pits[held + 1] - 1 : state.drv.laps - 1;
    var lap = Math.max(lo, Math.min(hi, Math.round(stripLap(e))));
    if (lap === state.pits[held]) return;
    state.pits[held] = lap; inputs.num[held].value = inputs.range[held].value = String(lap);
    update();
  });
  ["pointerup", "pointercancel"].forEach(function (n) {
    strip.addEventListener(n, function () { if (held >= 0) { held = -1; drawStrip(); } });
  });

  // ---- the running-gap chart (as compare._gap_chart)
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
      gaps.push([run.mine.laps[i].lap, gap, run.mine.laps[i].filled]);
    }
    svg.setAttribute("aria-label", "Running gap by lap, your strategy minus the real one, " +
      "both simulated. After lap " + run.drv.laps + ": " + signed(gap, 2) + " s.");
    var values = gaps.map(function (g) { return g[1]; }).concat([0]);
    var lo = Math.min.apply(null, values), hi = Math.max.apply(null, values);
    var pad = Math.max((hi - lo) * 0.08, 0.5);
    var ts = ticks(lo - pad, hi + pad, narrow ? 4 : 6);
    lo = Math.min(ts[0], lo - pad); hi = Math.max(ts[ts.length - 1], hi + pad);
    var left = narrow ? 60 : 64, right = w - 14, top = 14, bottom = h - 46, laps = run.drv.laps;
    function x(lap) { return left + (lap - 1) / Math.max(laps - 1, 1) * (right - left); }
    function y(v) { return bottom - (v - lo) / (hi - lo) * (bottom - top); }
    ts.forEach(function (t) {
      svgEl("line", {"class": "grid", x1: left, x2: right, y1: y(t).toFixed(1), y2: y(t).toFixed(1)}, svg);
      svgEl("text", {"class": "tick", x: left - 6, y: (y(t) + 4).toFixed(1), "text-anchor": "end"}, svg, tickText(t));
    });
    var step = narrow || laps > 40 ? 10 : 5, lapTicks = [1];
    for (var l = step; l <= laps; l += step) lapTicks.push(l);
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
    gaps.forEach(function (g) {          // a ring: your lap is filled, not measured (a wet race)
      var dot = svgEl("circle", {"class": g[2] ? "ring" : "hit", cx: x(g[0]).toFixed(1), cy: y(g[1]).toFixed(1), r: g[2] ? 4.5 : 4}, svg);
      svgEl("title", {}, dot, "Lap " + g[0] + ": " + signed(g[1], 2) + " s" + (g[2] ? "; your lap is filled, not measured" : ""));
    });
  }

/*WET*/
/*TRAFFIC*/
/*TRACK*/
  // ---- start
  var allGood = true;
  if (WETRACE) { wtInit(); allGood = wtSelfCheck(); }
  else { selfCheck(); trStart(); }
  var pick = $("driver");
  D.drivers.forEach(function (d) {
    var o = el("option", null, d.code + " " + d.name + (d.pos ? " (P" + d.pos + ")" : ""));
    o.value = String(d.n);
    pick.appendChild(o);
  });
  pick.addEventListener("change", function () {
    linkMessage("");
    for (var i = 0; i < D.drivers.length; i++) {
      if (String(D.drivers[i].n) === pick.value) { loadDriver(D.drivers[i], null); return; }
    }
  });
  $("stops").addEventListener("change", function () { setStops(parseInt($("stops").value, 10)); });
  $("reset").addEventListener("click", function () {
    linkMessage("");
    setStrategy(state.drv.real[0], state.drv.real[1]);
  });
  if (WETRACE) {
    $("allow-filled").addEventListener("change", function () { state.allowFilled = !!$("allow-filled").checked; update(); });
  } else {
    $("temp").addEventListener("input", function () { state.temp = readNumber("temp"); update(); });
    $("wear").addEventListener("input", function () { state.wear = readNumber("wear"); update(); });
    $("best").addEventListener("click", function () {
      linkMessage("");
      if (state.drv.best) setStrategy(state.drv.best[0], state.drv.best[1]);
    });
  }
  window.addEventListener("hashchange", function () {
    if (window.location.hash === lastHash) return;
    var h = readHash();
    if (D.key && h && has(h, "race") && h.race !== D.key) return;     // another race: f1sim.web_season loads it
    applyHash();
  });
  var onWidth = function () { drawChart(); };
  if (narrowQuery.addEventListener) narrowQuery.addEventListener("change", onWidth);
  else if (narrowQuery.addListener) narrowQuery.addListener(onWidth);
  $("app").hidden = false;
  $("noscript-msg").hidden = true;
  tkStart();
  if (!D.drivers.length) {
    $("app").hidden = true;
    return;
  }
  if (!applyHash()) loadDriver(D.drivers[0], null);
  if (WETRACE) window.f1Ready = allGood;
})();
"""

_JS = (_JS_BASE.replace("/*WET*/\n", WET_JS.lstrip("\n")).replace("/*TRAFFIC*/\n", TRAFFIC_JS)
       .replace("/*TRACK*/\n", TRACK_JS))
assert "/*TRAFFIC*/" not in _JS and "/*TRACK*/" not in _JS and "/*WET*/" not in _JS


def _csp_hash(text: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode() + "'"


def page_head(title: str, js: str) -> str:
    """The page up to its body, with a policy that allows this script and no other."""
    css = _PAGE_CSS
    csp = (f"default-src 'none'; script-src {_csp_hash(js)}; style-src {_csp_hash(css)}; "
           "img-src data:; base-uri 'none'; form-action 'none'")
    assert not set(csp) & set('"<>&')   # safe inside the attribute as it is
    return ("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
             f"<meta http-equiv=\"Content-Security-Policy\" content=\"{csp}\">\n"
             "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
             f"<title>{_esc(title)}</title>\n<style>{css}</style>\n</head>\n<body>\n")


def render_page(data: dict) -> str:
    """One self-contained HTML page from ``build_page_data``. Text from the data
    is escaped here or set with textContent by the script; the data itself is
    embedded with ``embed_json``."""
    p = [page_head(f"Try a strategy: {data['race']}", _JS),
         f"<main class=\"desk\">\n{main_html(data)}</main>\n",
         f"<script type=\"application/json\" id=\"f1-data\">{embed_json(data)}</script>\n",
         f"<script>{_JS}</script>\n"]
    if data.get("track"):       # the track view's models, last: the page works before they are read
        p.append(assets_html())
    p.append("</body>\n</html>\n")
    return "".join(p)


def main_html(data: dict, menu: str = "", about: str = "") -> str:
    """What is inside the page's <main>. ``menu`` goes beside the title and ``about`` into the
    last part: the season page's race menu and the races it leaves out (``f1sim.web_season``).
    A wet race's data (``f1sim.web_wet``) gets the wet race's layout."""
    if data.get("kind") == "wet":
        from f1sim.web_wet import wet_main_html
        return wet_main_html(data, menu, about)
    race = data["race"]
    pit = data["pit"]
    caps = ", ".join(f"{c} {n} laps" for c, n in data["caps"].items())
    p = []
    p.append(f"<header class=\"top\"><h1>Try a strategy: {_esc(race)}</h1>{menu}\n"
             "<p class=\"muted\">Change the stops, then watch both strategies race.</p></header>\n")
    first = data.get("startLap", 1)
    if first == 1:
        start_text = f"Lap 1 costs {data['start']:+.2f} s for the standing start."
    else:
        start_text = (f"Lap 1 was neutralised ({_esc(data['startCause'])}), so every strategy "
                      f"and total runs from the restart on lap {first} ({_esc(data['startKind'])}"
                      f"), which costs {data['start']:+.2f} s; the first tyre is the one fitted "
                      "for the restart.")
    p.append("<p id=\"noscript-msg\" class=\"error\">This page needs JavaScript to run the "
             "simulator.</p>\n")
    p.append("<div id=\"app\" hidden>\n<section class=\"panel\" aria-labelledby=\"h-edit\">\n"
             "<h2 id=\"h-edit\">Your strategy</h2>\n"
             "<div class=\"field\"><label for=\"driver\">Driver</label>"
             "<select id=\"driver\"></select></div>\n"
             "<div class=\"field\"><button type=\"button\" id=\"reset\">Reset to real</button>"
             "<button type=\"button\" id=\"best\">Model's best</button></div>\n"
             "<details class=\"quiet\"><summary>What those two are</summary>"
             "<p id=\"real-line\"></p><p id=\"best-line\"></p></details>\n"
             "<p id=\"link-msg\" class=\"error\" role=\"alert\" hidden></p>\n"
             "<div class=\"field\"><label for=\"stops\">Pit stops</label>"
             "<select id=\"stops\"></select></div>\n"
             "<div id=\"stints\"></div>\n"
             "<details class=\"quiet\"><summary>Limits on laps and tyres</summary><p>A pit lap is the in-lap, the lap that ends in the pit lane. "
             f"Caps from the optimizer: {_esc(caps)} (the oldest tyre age on a clean lap at "
             f"this race, plus one); its shortest stint is {data['minStint']} laps.</p></details>\n"
             f"{_weather_html(data['weather'])}"
             "</section>\n")
    p.append("<section class=\"result\" aria-label=\"Result\">\n"
             "<div id=\"invalid\" class=\"error\" role=\"alert\" hidden></div>\n"
             "<div id=\"output\" aria-live=\"polite\">\n"
             "<p id=\"verdict\" class=\"verdict\"></p>\n"
             "<p id=\"verdict-sub\" class=\"muted\"></p>\n"
             f"{track_section(data)}"
             "<ul id=\"warnings\" class=\"warnings\" hidden></ul>\n"
             "<details class=\"more\" open><summary><h2>Race totals</h2></summary>\n"
             "<div class=\"scroll\"><table id=\"numbers\"></table></div>\n"
             "<p id=\"vs-real\" class=\"note\"></p>\n"
             "<ul id=\"driver-notes\" class=\"notes note\" hidden></ul></details>\n"
             "<details class=\"more\" open><summary><h2>Running gap</h2></summary>\n<div class=\"legend\">"
             "<span><i class=\"key text\"></i>Gap</span>"
             "<span><i class=\"key s1 pit\"></i>Real strategy pit stop (triangle at the "
             "bottom)</span>"
             "<span><i class=\"key s2 pit\"></i>Your pit stop (triangle at the top)</span>"
             "</div>\n<figure><svg id=\"chart\" class=\"chart wide\" viewBox=\"0 0 800 340\" "
             "role=\"img\" aria-label=\"Running gap by lap\"></svg>"
             "<figcaption>Your strategy minus the real strategy, both simulated, added up lap "
             "by lap. Above zero: yours is behind. Hover or tap a point for its value."
             "</figcaption></figure></details>\n"
             "<details class=\"more\"><summary><h2>Stints</h2></summary>\n<div id=\"stint-tables\"></div>\n"
             f"<p class=\"note\">Times include the {'start' if first == 1 else 'restart'} "
             f"loss on lap {first} and the pit loss on in- "
             "and out-laps. Tyre age is in laps; 0 is a new set.</p></details>\n"
             f"<details class=\"more\" open><summary>{traffic_section(data).replace('</h2>', '</h2></summary>', 1)}</details>"
             "</div>\n</section>\n</div>\n")
    if data["warnings"] or pit["stops"] < 10:
        p.append("<details class=\"more\"><summary><h2>Tyre model notes</h2></summary>\n<ul class=\"note\">\n")
        if pit["stops"] < 10:
            p.append(f"<li>The pit loss rests on only {pit['stops']} green-flag stops, so it is "
                     "rough.</li>\n")
        for w in data["warnings"]:
            p.append(f"<li>{_esc(w)}</li>\n")
        p.append("</ul></details>\n")
    p.append("<details class=\"more\"><summary><h2>Drivers left out</h2></summary>\n")
    if data["skipped"]:
        p.append("<ul class=\"note\">\n")
        for who, reason in data["skipped"]:
            p.append(f"<li>{_esc(who)}: {_esc(reason)}</li>\n")
        p.append("</ul>\n")
    else:
        p.append("<p class=\"note\">None: every classified driver is here.</p>\n")
    p.append("</details>\n<details class=\"more\" open><summary><h2>About this page</h2></summary>\n")
    p.append(f"<p class=\"muted\">{data['raceLaps']} laps. Each stop costs {pit['total']:.2f} s "
             f"(the median of {pit['stops']} green-flag stops at this race; one stop varies by "
             f"about {pit['spread']:.1f} s). {start_text} "
             f"Tyres fitted: {_esc(', '.join(data['compounds']))}.</p>\n")
    p.append("<div class=\"about\"><p><b>What this is.</b> A clean-air model fitted on this "
             "same race: each car runs alone, with no traffic, safety cars or rivals, and every "
             "stop costs the race's median pit loss. The numbers come from the race itself, in "
             "hindsight. A difference of a few seconds is inside the model's error. The "
             "\"In traffic\" part under the result is the exception: it puts the car back in the "
             "field.</p>"
             "<p>Unofficial fan project, not associated with Formula 1, the FIA or any team. "
             "Race data from OpenF1 (openf1.org), licensed CC BY-NC-SA 4.0: for non-commercial "
             "use only. This page was made on your computer and loads nothing from the "
             f"internet.</p>{about}</div>\n")
    p.append("</details>\n")
    p.append("<footer>\n<p id=\"selfcheck\" class=\"check bad\">Self-check: not run (JavaScript "
             "is off or failed), so the numbers cannot be trusted.</p>\n"
             "<p id=\"trafficcheck\" class=\"check bad\">Traffic self-check: not run "
             "(JavaScript is off or failed), so the traffic numbers cannot be trusted.</p>\n"
             "<p class=\"note\">The self-check recomputes, on this page, totals that the Python "
             "simulator worked out for each driver (the real strategy, the model's best and a "
             "random sample). The traffic self-check races a few strategies through the field "
             "here and compares the places and times with Python's, run with the same seed. The "
             "address bar holds a link to the strategy on screen, e.g. "
             "#driver=LEC&amp;s=M-20-H.</p>\n"
             "<p class=\"note\">Unofficial fan project. Data: OpenF1, CC BY-NC-SA 4.0 "
             "(non-commercial).</p>\n</footer>\n")
    return "".join(p)


def _weather_html(w: dict) -> str:
    if w["trackMin"] is not None:
        ran = f"The real race ran at {w['trackMin']:.1f}-{w['trackMax']:.1f} C track temperature"
        ran += (f"; rain fell during {w['rainLaps']} driver laps, which the tyre model leaves "
                "out. " if w["rainLaps"] else ". ")
    else:
        ran = "This race has no track temperature readings. "
    lo = w["wearDefault"] - Z95 * w["wearStderr"]
    hi = w["wearDefault"] + Z95 * w["wearStderr"]
    measured = (f"Tyre wear per 10 C hotter is measured across {w['wearRaces']} races "
                f"({w['wearYears']}): {w['wearDefault']:+g} %, 95 % range {lo:+.0f} to "
                f"{hi:+.0f} %. You can change it.")
    return ("<fieldset class=\"weather\"><legend>Weather what-if</legend>\n"
            "<details class=\"quiet\"><summary>Where these numbers come from</summary>"
            f"<p>{_esc(ran)}The track temperature change is your setting; at "
            f"0, the default, nothing changes. {_esc(measured)} The wear change is yours to "
            "set too.</p></details>\n"
            "<div class=\"field\"><label for=\"temp\">Track temperature change, C</label>"
            f"<input type=\"number\" id=\"temp\" value=\"0\" step=\"1\" "
            f"min=\"{-w['tempLimit']:g}\" max=\"{w['tempLimit']:g}\"></div>\n"
            "<div class=\"field\"><label for=\"wear\">Wear change per 10 C hotter, %</label>"
            f"<input type=\"number\" id=\"wear\" value=\"{w['wearDefault']:g}\" "
            f"step=\"any\" min=\"{-w['wearLimit']:g}\" max=\"{w['wearLimit']:g}\"></div>\n"
            "<p id=\"weather-line\" class=\"note\" aria-live=\"polite\"></p>\n"
            "</fieldset>\n")


def write_page(page: str, path: str | Path, force: bool = False) -> Path:
    """Write ``page`` to ``path`` with LF line endings. Raises FileExistsError
    if the file exists and ``force`` is False."""
    path = Path(path)
    with open(path, "w" if force else "x", encoding="utf-8", newline="\n") as handle:
        handle.write(page)
    return path


def summary(data: dict) -> str:
    """A few plain lines about what the page holds."""
    checks = sum(len(d["checks"]) for d in data["drivers"])
    lines = [f"Strategy page: {data['race']}, {data['raceLaps']} laps",
             f"{len(data['drivers'])} drivers: "
             + (", ".join(d["code"] for d in data["drivers"]) or "none"),
             f"{checks} self-check totals from the Python simulator",
             (f"traffic view: {len(data['traffic']['checks'])} self-check strategies, "
              f"{data['traffic']['runs']} races each" if data.get("traffic")
              else f"traffic view: not available ({data.get('trafficNote') or 'no drivers'})")]
    t = data["track"]
    lines.append(f"track view: {t['length']} m, from {_ascii(t['driver'])}'s lap {t['lapNumber']}, "
                 f"{'with' if t['pit'] else 'without'} a pit lane" if t else
                 f"track view: not available ({_ascii(data['trackNote'])})")
    if data["livery"]["logos"]:
        lines.append(f"team logos: {len(data['livery']['logos'])} pictures from your logos/ folder "
                     "(trademarks: do not publish the page with them without permission)")
    if data["skipped"]:
        lines.append("Left out:")
        lines += [f"  {_ascii(who)}: {_ascii(reason)}" for who, reason in data["skipped"]]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m f1sim.web",
        description="Write one self-contained web page to try tyre strategies for a race.",
        epilog="Example: python -m f1sim.web 2024 Monza --html monza.html")
    parser.add_argument("year", type=int)
    parser.add_argument("place", help="race location, country or circuit (quote if "
                        "spaces), or all: one page with every race of the year and a menu")
    parser.add_argument("--html", metavar="PATH", help="write the page here (nothing is "
                        "written without it)")
    parser.add_argument("--force", action="store_true", help="let --html overwrite a file")
    parser.add_argument("--no-track", action="store_true", help="leave out the track view (its "
                        "car positions are a few small downloads the first time)")
    try:
        args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit as stop:
        return int(stop.code or 0)

    if args.html and Path(args.html).exists() and not args.force:
        print(f"{_ascii(args.html)} already exists; add --force to overwrite it.")
        return 1
    try:
        client = OpenF1Client()
        if args.place.strip().lower() == "all":
            return _season(args, client)
        race = load_race(args.year, args.place, client)
        wet = any(s.get("compound") in WET_COMPOUNDS for s in race.stints)
        data, model, why = None, None, None
        try:
            model = fit_tyre_model(race)
        except ValueError as error:
            why = error
        if why and not wet:
            raise why
        track, track_note = None, "left out with --no-track"
        if not args.no_track:
            try:
                track, track_note = build_track(race, client), ""
            except (ValueError, OpenF1Error) as error:
                track_note = str(error)
        try:
            if model:
                data = build_page_data(race, model, track=track, track_note=track_note,
                                       logos=LOGO_FOLDER)
        except ValueError as error:
            why = error
        if wet and not (data and data["drivers"]):     # the dry model cannot run it: try the wet one
            try:
                data = build_wet_page_data(race, track=track, track_note=track_note,
                                           logos=LOGO_FOLDER)
                why = None
            except ValueError:
                pass                                   # say what the dry model said
        if why:
            raise why
        print(wet_summary(data) if data.get("kind") == "wet" else summary(data))
        if not data["drivers"]:
            print("No driver can be simulated, so there is no page to write.")
            return 1
        if not args.html:
            print("\nNothing written: add --html PATH to write the page.")
            return 0
        page = render_page(data)
        written = write_page(page, args.html, force=args.force)
        print(f"\nWrote {_ascii(str(written))} ({len(page.encode('utf-8')) / 1024:.0f} KB). "
              "It is made from your local race cache; do not commit it (OpenF1 data is "
              "CC BY-NC-SA, non-commercial).")
    except FileExistsError:
        print(f"{_ascii(args.html)} already exists; add --force to overwrite it.")
        return 1
    except (LookupError, OpenF1Error, ValueError, OSError) as error:
        print(_ascii(str(error)))
        return 1
    return 0


def _season(args, client: OpenF1Client) -> int:
    from f1sim.web_season import build_season, render_season
    races = build_season(args.year, client, track=not args.no_track, logos=LOGO_FOLDER,
                         say=lambda text: print(_ascii(text), flush=True))
    logos = {n for r in races if r["data"] for n in r["data"]["livery"]["logos"]}
    if logos:
        print(f"team logos: {len(logos)} pictures from your logos/ folder (trademarks: do not "
              "publish the page with them without permission)")
    if not args.html:
        print("\nNothing written: add --html PATH to write the page.")
        return 0
    page = render_season(args.year, races)
    written = write_page(page, args.html, force=args.force)
    print(f"\nWrote {_ascii(str(written))} ({len(page.encode('utf-8')) / 1024:.0f} KB). It is made "
          "from your local race cache; do not commit it (OpenF1 data is CC BY-NC-SA, "
          "non-commercial).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
