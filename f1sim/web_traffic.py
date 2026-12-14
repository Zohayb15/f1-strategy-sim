"""The traffic view of the strategy page (``python -m f1sim.web``).

``build_traffic_data`` puts into the page what ``f1sim.traffic`` needs to race
a strategy through the real field in the browser: every car's real line
crossings, tyres, stops and free-air predictions (the "ghosts"), the measured
traffic numbers, and a set of self-check cases. Each case is a driver and a
strategy with the answer ``f1sim.traffic.what_if`` gives for it (places,
times, rejoins), run with the same seed and the same number of runs as the
page runs.

``TRAFFIC_JS`` is the page's port of ``GhostField.run``, ``covered_ghost``,
``make_plan`` and ``what_if``. Passes and covers are random. The page uses
Python's own generator (Mersenne Twister, seeded like ``random.Random(int)``),
so the same seed gives the same races in both, and the self-check compares
exact place counts and times to 0.001 s. Python's random numbers and the
numbers in the README are unchanged.

Not in the page: blue flags (off by default in the command line, where they
made the check place fewer drivers), and the track temperature what-if (the
command line ignores it too).
"""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

from f1sim.compare import _esc
from f1sim.sim import Strategy
from f1sim.tyres import TyreModel
from f1sim.traffic import (COVER_AGE_EDGES, COVER_GAP, COVERS_DEFAULT, DIRTY_AIR_GAP, DRS_SPLIT,
                           MEASURED_PARAMS,
                           Field, GhostField, Outcome, TrafficParams, WhatIf, model_text,
                           what_if)

TRAFFIC_RUNS = 200       # races per strategy in the browser (the command line's default)
TRAFFIC_SEED = 1         # the command line's default seed
CHECK_DRIVERS = 3        # drivers with self-check cases (spread over the order)

HONESTY = ("Checked on real races, this does not place drivers better than the clean-air "
           "model (see README, Traffic): read it as a guide to traffic, not a forecast.")


def _by_lap(values: Mapping[int, object]) -> list:
    """{lap: value} as a list indexed by lap (None where there is no value)."""
    out: list = [None] * (max(values, default=0) + 1)
    for lap, value in values.items():
        out[lap] = value
    return out


def _ghost_json(g, model: TyreModel, f: Field) -> dict:
    return {"n": g.driver_number, "code": g.acronym, "laps": g.laps, "cls": g.classified,
            "pace": model.driver_pace.get(g.driver_number),
            "shift": f.shift.get(g.driver_number, f.field_shift),
            "cross": _by_lap(g.cross), "pred": _by_lap(g.pred), "ages": _by_lap(g.ages),
            "pits": sorted(g.pits), "ins": list(g.ins), "neutral": sorted(g.neutral),
            "next": {str(k): [v[0], v[1]] for k, v in g.next_tyre.items()}}


def your_ages(real: Strategy, compounds: Sequence[str]) -> list[int]:
    """The page's rule (``compare.build_report``): your first set has the real first
    set's age if it is the same compound; later sets are new."""
    ages = [0] * len(compounds)
    if real.compounds[0] == compounds[0] and real.start_ages[0]:
        ages[0] = real.start_ages[0]
    return ages


def outcome_json(o: Outcome) -> dict:
    """What the self-check compares: places, medians, rejoins and totals over the runs."""
    return {"pos": [[p, c] for p, c in o.positions().items()],
            "end": o.median_end, "lost": o.median_lost, "realEnd": o.real_end,
            "realPos": o.real_position, "calmPos": o.no_traffic_position,
            "calmEnd": o.no_traffic_end,
            "passes": sum(r.passes for r in o.runs), "passedBy": sum(r.passed_by for r in o.runs),
            "coverRuns": sum(1 for r in o.runs if r.covers > 0),
            "rejoin": [[lap, pos, share, list(ahead) if ahead else None,
                        list(behind) if behind else None]
                       for lap, pos, share, ahead, behind in o.rejoin_summary()]}


def _case_json(drv: dict, strategy: Strategy, w: WhatIf) -> dict:
    return {"n": drv["n"], "s": [list(strategy.compounds), list(strategy.pit_laps),
                                 list(strategy.start_ages)],
            "anchor": w.anchor_lap, "cleanPos": w.clean_yours_position,
            "cleanEnd": w.clean_yours_end,
            "yours": outcome_json(w.yours), "real": outcome_json(w.real)}


def pick_cases(drivers: Sequence[dict], start_lap: int, compounds: Sequence[str],
               sample: Callable) -> list[tuple[dict, Strategy]]:
    """Self-check cases, no more than ``CHECK_DRIVERS`` drivers spread over the
    order: the model's best, the real strategy with every stop 3 laps later (or 3
    earlier), and a seeded one- and two-stop sample (used first sets among them).
    Cases that traffic would refuse are left to ``build_traffic_data`` to drop."""
    import random
    n = len(drivers)
    picks = sorted({0, n // 2, n - 1})[:CHECK_DRIVERS] if n >= CHECK_DRIVERS else range(n)
    rng = random.Random(7)
    out: list[tuple[dict, Strategy]] = []
    for i in picks:
        drv = drivers[i]
        real = Strategy(*drv["real"])
        laps = drv["laps"]
        if drv["best"]:
            comps, pits = drv["best"][0], drv["best"][1]
            out.append((drv, Strategy(comps, pits, your_ages(real, comps))))
        if real.pit_laps:
            for delta in (3, -3):
                pits = [p + delta for p in real.pit_laps]
                if start_lap <= pits[0] and pits[-1] <= laps - 1:
                    out.append((drv, Strategy(list(real.compounds), pits,
                                              your_ages(real, real.compounds))))
                    break
        for s in sample(rng, laps, list(compounds), 1, start_lap):
            if len(s.pit_laps) in (1, 2):
                out.append((drv, s))
    return out


def build_traffic_data(race, model: TyreModel, drivers: Sequence[dict], sample: Callable,
                       start_lap: int, compounds: Sequence[str],
                       params: TrafficParams | None = None, runs: int = TRAFFIC_RUNS,
                       seed: int = TRAFFIC_SEED) -> dict:
    """The traffic part of the page data. Raises ValueError if the race has no line
    crossings to build a field from."""
    params = MEASURED_PARAMS if params is None else params
    f = Field(race, model)
    gf = GhostField(f, params)
    if sum(1 for g in gf.ghosts if g.cross) < 2:
        raise ValueError("the race has no line crossings for the other cars")
    circuit = gf.circuit
    a, source = params.intercept(circuit)
    cases = []
    for drv, strategy in pick_cases(drivers, start_lap, compounds, sample):
        try:
            w = what_if(race, model, drv["n"], strategy, params, runs, seed, f)
        except ValueError:
            continue
        cases.append(_case_json(drv, strategy, w))
    return {
        "runs": runs, "seed": seed, "circuit": circuit, "passingSource": source,
        "modelText": model_text(params, circuit),
        "covers": COVERS_DEFAULT, "dirtyGap": DIRTY_AIR_GAP, "drsSplit": DRS_SPLIT, "coverGap": COVER_GAP,
        "coverEdges": list(COVER_AGE_EDGES),
        "params": {"dirty": params.dirty_loss, "follow": params.follow_gap, "passA": a,
                   "passB": params.pass_b, "passAge": params.pass_age,
                   "passClose": params.pass_close, "coverAhead": list(params.cover_ahead),
                   "coverBehind": list(params.cover_behind)},
        "ghosts": [_ghost_json(g, model, f) for g in gf.ghosts],
        "checks": cases,
    }


# --------------------------------------------------------------------------
# Page parts
# --------------------------------------------------------------------------

def traffic_section(data: dict) -> str:
    """The "In traffic" block, inside the page's result."""
    if not data.get("traffic"):
        why = data.get("trafficNote") or "the race has no line crossings"
        return ("<h2>In traffic</h2>\n<p class=\"note\">Not available for this race: "
                f"{_esc(why)}.</p>\n")
    return ("<h2>In traffic</h2>\n"
            "<p class=\"note\">The same strategy raced through the real field: the other cars run "
            "their real race, yours runs the tyre model at free-air pace and is held up, or gets "
            "by, as measured on other races. Passes are random, so it runs many races.</p>\n"
            "<p id=\"tr-status\" class=\"muted\" aria-live=\"polite\"></p>\n"
            "<div id=\"tr-out\" hidden>\n"
            "<p id=\"tr-verdict\" class=\"verdict\"></p>\n"
            f"<p id=\"tr-honesty\"><b>{_esc(HONESTY)}</b></p>\n"
            "<div class=\"scroll\"><table id=\"tr-table\"></table></div>\n"
            "<ul id=\"tr-notes\" class=\"notes note\"></ul>\n"
            "<h3>Where you rejoin</h3>\n<ul id=\"tr-rejoin\" class=\"notes\"></ul>\n"
            "<h3>Places</h3>\n<div class=\"legend\">"
            "<span><i class=\"key s1\"></i>Real strategy</span>"
            "<span><i class=\"key s2\"></i>Your strategy</span></div>\n"
            "<figure><svg id=\"tr-chart\" class=\"chart\" viewBox=\"0 0 800 260\" role=\"img\" "
            "aria-label=\"Share of runs by finishing place\"></svg>"
            "<figcaption>Share of the runs that end in each place, among classified cars. Hover "
            "or tap a bar for its value.</figcaption></figure>\n"
            "<p id=\"tr-vs\" class=\"note\"></p>\n"
            "<ul id=\"tr-model\" class=\"notes note\"></ul>\n"
            "</div>\n")


# --------------------------------------------------------------------------
# The page script: traffic.py in JavaScript
# --------------------------------------------------------------------------

TRAFFIC_JS = r"""
  // ---- traffic (f1sim.traffic): the other cars replay their real race (embedded), yours
  // runs the tyre model at free-air pace through them. Passes and covers are random, so the
  // race is run D.traffic.runs times with Python's own random generator (Mersenne Twister,
  // seeded like random.Random(int)); the same seed gives the same races as the command line.
  var TR = D.traffic;
  var trField = null;
  var trTimer = null;
  var trCurrent = null;

  function trRandom(seed) {
    var mt = new Array(624), mti = 624, key = [], s = Math.abs(seed), i, j, k, p;
    do { key.push(s % 4294967296); s = Math.floor(s / 4294967296); } while (s > 0);
    mt[0] = 19650218;
    for (i = 1; i < 624; i++) {
      p = mt[i - 1] ^ (mt[i - 1] >>> 30);
      mt[i] = (Math.imul(1812433253, p) + i) >>> 0;
    }
    i = 1; j = 0;
    for (k = Math.max(624, key.length); k > 0; k--) {
      p = mt[i - 1] ^ (mt[i - 1] >>> 30);
      mt[i] = ((mt[i] ^ Math.imul(p, 1664525)) + key[j] + j) >>> 0;
      i++; j++;
      if (i >= 624) { mt[0] = mt[623]; i = 1; }
      if (j >= key.length) j = 0;
    }
    for (k = 623; k > 0; k--) {
      p = mt[i - 1] ^ (mt[i - 1] >>> 30);
      mt[i] = ((mt[i] ^ Math.imul(p, 1566083941)) - i) >>> 0;
      i++;
      if (i >= 624) { mt[0] = mt[623]; i = 1; }
    }
    mt[0] = 0x80000000;
    function word() {
      var y, kk;
      if (mti >= 624) {
        for (kk = 0; kk < 624; kk++) {
          y = (mt[kk] & 0x80000000) | (mt[(kk + 1) % 624] & 0x7fffffff);
          mt[kk] = (mt[(kk + 397) % 624] ^ (y >>> 1) ^ ((y & 1) ? 0x9908b0df : 0)) >>> 0;
        }
        mti = 0;
      }
      y = mt[mti++];
      y ^= y >>> 11;
      y ^= (y << 7) & 0x9d2c5680;
      y ^= (y << 15) & 0xefc60000;
      y ^= y >>> 18;
      return y >>> 0;
    }
    // random.random(): 53 bits from two words
    return function () {
      var a = word() >>> 5, b = word() >>> 6;
      return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
    };
  }

  function trMedian(values) {
    var o = values.slice().sort(function (a, b) { return a - b; }), n = o.length, mid = n >> 1;
    return n % 2 ? o[mid] : 0.5 * (o[mid - 1] + o[mid]);
  }
  // Python's format(x, ".0%"): round half to even
  function trPct(share) {
    var v = share * 100, f = Math.floor(v), d = v - f;
    var r = d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1);
    return r + "%";
  }
  function trSum(values) { var t = 0.0; values.forEach(function (v) { t += v; }); return t; }

  function trGhost(r) {
    return {d: r.n, acr: r.code, cross: r.cross, pits: new Set(r.pits), pred: r.pred, laps: r.laps,
      cls: r.cls, ages: r.ages, ins: r.ins, next: r.next, neutral: new Set(r.neutral),
      pace: r.pace, shift: r.shift};
  }
  function trGhosts() {
    if (!trField) {
      trField = {raws: {}, all: [], covered: {}};
      TR.ghosts.forEach(function (r) { trField.raws[r.n] = r; trField.all.push(trGhost(r)); });
    }
    return trField;
  }
  // a ghost's free-air lap time (Field's tyre model plus its free-air shift)
  function trLapTime(g, compound, age, lap) {
    if (g.pace === null || !has(D.model, compound)) return null;
    var fit = D.model[compound];
    return (g.pace + fit[0] + fit[1] * age + fit[2] * age * age - D.fuel * lap) + g.shift;
  }

  // traffic.covered_ghost: the ghost with its next real stop brought forward to in-lap c
  function trCoveredGhost(g, c) {
    if (g.pace === null) return null;
    var later = g.ins.filter(function (s) { return s >= c; });
    if (!later.length || later[0] <= c + 1) return null;
    var s = later[0], s2 = later.length > 1 ? later[1] : null;
    if (s2 !== null && s2 <= s + 1) return null;
    if (!has(g.next, s) || g.neutral.has(c) || g.neutral.has(c + 1) || g.neutral.has(s) ||
        g.neutral.has(s + 1)) return null;
    var need = [c - 1, s - 1, s, s + 1];
    for (var q = 0; q < need.length; q++) if (g.cross[need[q]] == null) return null;
    var compound = g.next[s][0], age0 = g.next[s][1];
    var last = s2 !== null ? s2 : g.laps;
    var pred = g.pred.slice(), ages = g.ages.slice(), delta = {}, k;
    for (k = c; k <= last; k++) {
      if (g.cross[k] == null) break;
      var old = g.pred[k];
      if (old == null) return null;
      if (k === c) { delta[k] = 0.0; continue; }
      var age = age0 + k - c - 1;
      var nw = trLapTime(g, compound, age, k);
      if (nw === null) return null;
      delta[k] = nw - old; pred[k] = nw; ages[k] = age;
    }
    if (g.pred[s] == null || g.pred[s + 1] == null) return null;
    var eIn = g.cross[s] - g.cross[s - 1] - g.pred[s];
    var eOut = g.cross[s + 1] - g.cross[s] - g.pred[s + 1];
    [[c, eIn], [c + 1, eOut], [s, -eIn], [s + 1, -eOut]].forEach(function (kx) {
      delta[kx[0]] = (has(delta, kx[0]) ? delta[kx[0]] : 0.0) + kx[1];
    });
    var cross = g.cross.slice(), shift = 0.0;
    for (k = 0; k < g.cross.length; k++) {
      if (g.cross[k] == null || k < c) continue;
      shift += has(delta, k) ? delta[k] : 0.0;
      cross[k] = g.cross[k] + shift;
    }
    var next = {};
    Object.keys(g.next).forEach(function (key) { if (Number(key) !== s) next[key] = g.next[key]; });
    next[c] = [compound, age0];
    var pits = new Set(g.pits);
    pits.delete(s); pits.delete(s + 1); pits.add(c); pits.add(c + 1);
    var ins = g.ins.filter(function (x) { return x !== s; });
    if (ins.indexOf(c) < 0) ins.push(c);
    ins.sort(function (a, b) { return a - b; });
    return {d: g.d, acr: g.acr, cross: cross, pits: pits, pred: pred, laps: g.laps, cls: g.cls,
      ages: ages, ins: ins, next: next, neutral: g.neutral, pace: g.pace, shift: g.shift};
  }
  function trCovered(F, g, c) {
    var key = g.d * 1000 + c;
    if (!has(F.covered, key)) F.covered[key] = trCoveredGhost(g, c);
    return F.covered[key];
  }

  function trPassChance(adv, ageDiff, close) {
    var P = TR.params;
    var z = P.passA + P.passB * adv + P.passAge * ageDiff + (close ? P.passClose : 0.0);
    z = Math.max(-35.0, Math.min(35.0, z));
    return 1.0 / (1.0 + Math.exp(-z));
  }
  function trCoverChance(side, age) {
    var rates = side === "ahead" ? TR.params.coverAhead : TR.params.coverBehind, i = 0;
    TR.coverEdges.forEach(function (e) { if (age >= e) i++; });
    return i < rates.length ? rates[i] : 0.0;
  }

  // GhostField.finish_position
  function trFinish(ghosts, laps, endTime, delay) {
    var ahead = 0;
    ghosts.forEach(function (g) {
      if (!g.cls) return;
      if (g.laps > laps) ahead++;
      else if (g.laps === laps) {
        var e = g.cross[laps];
        if (e != null && e + (delay[g.d] || 0.0) < endTime) ahead++;
      }
    });
    return ahead + 1;
  }
  function trRejoin(pitLap, lap, when, delay, ghosts) {
    var ends = [];
    ghosts.forEach(function (g) { if (g.cross[lap] != null) ends.push([g.cross[lap] + (delay[g.d] || 0.0), g.acr]); });
    ends.sort(function (a, b) {
      return a[0] !== b[0] ? a[0] - b[0] : (a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0);
    });
    var before = ends.filter(function (e) { return e[0] < when; });
    var after = ends.filter(function (e) { return e[0] >= when; });
    var b = before.length ? before[before.length - 1] : null;
    return {pitLap: pitLap, position: before.length + 1,
      ahead: b ? [b[1], when - b[0]] : null,
      behind: after.length ? [after[0][1], after[0][0] - when] : null};
  }

  // GhostField.run: your plan through the ghosts, once
  function trRun(F, base, plan, rng) {
    var P = TR.params, follow = P.follow, dirty = P.dirty;
    var ghosts = base.slice(), delay = {}, u = plan.anchorTime, lost = 0.0;
    var passes = 0, passedBy = 0, covers = 0, rejoins = [];
    function chance(adv, ageA, ageB, gap) {
      var diff = ageA != null && ageB != null ? ageA - ageB : 0.0;
      return trPassChance(adv, diff, gap < TR.drsSplit);
    }
    for (var n = plan.anchor + 1; n <= plan.laps; n++) {
      var start = {}, running = ghosts.filter(function (g) { return g.cross[n] != null && g.cross[n - 1] != null; });
      running.forEach(function (g) { start[g.d] = g.cross[n - 1] + (delay[g.d] || 0.0); });
      var ahead = running.filter(function (g) { return start[g.d] < u; })
        .sort(function (a, b) { return start[b.d] - start[a.d]; });
      var behind = running.filter(function (g) { return start[g.d] >= u; })
        .sort(function (a, b) { return start[a.d] - start[b.d]; });
      var neutral = plan.neutral.has(n), minePits = plan.pits.has(n), myAge = plan.ages[n];
      // a stop of yours that was not real: the car directly ahead or behind may bring its own
      // next stop forward to the next lap
      if (TR.covers && plan.stops.has(n) && !plan.realStops.has(n) && !neutral) {
        [["ahead", ahead.slice(0, 1)], ["behind", behind.slice(0, 1)]].forEach(function (pair) {
          pair[1].forEach(function (g) {
            if (Math.abs(start[g.d] - u) >= TR.coverGap || g.pits.has(n) || g.neutral.has(n) ||
                g.ages[n] == null) return;
            if (rng() < trCoverChance(pair[0], g.ages[n])) {
              var nw = trCovered(F, g, n + 1);
              if (nw !== null) {
                for (var i = 0; i < ghosts.length; i++) {
                  if (ghosts[i].d === g.d) { ghosts[i] = nw; break; }
                }
                covers++;
              }
            }
          });
        });
      }
      var pace = plan.pace[n] != null ? plan.pace[n] : plan.free[n];
      var lap = plan.free[n];
      if (ahead.length && !neutral && !minePits && !ahead[0].pits.has(n) &&
          u - start[ahead[0].d] < TR.dirtyGap) { lap += dirty; lost += dirty; }
      var newU = u + lap;
      var end = function (g) { return g.cross[n] + (delay[g.d] || 0.0); };
      var their = function (g) { return g.pred[n] != null ? g.pred[n] : g.cross[n] - g.cross[n - 1]; };
      if (!minePits) {
        for (var a = 0; a < ahead.length; a++) {
          var ga = ahead[a];
          if (ga.pits.has(n)) continue;
          var ea = end(ga);
          if (newU >= ea + follow) break;
          if (!neutral && rng() < chance(their(ga) - pace, ga.ages[n], myAge, u - start[ga.d])) {
            passes++;
            continue;
          }
          lost += ea + follow - newU;
          newU = ea + follow;
          break;
        }
        // ghosts that catch your car, or a car your car held up: [end of lap, pace, start of lap, tyre age]
        var blockers = [[newU, pace, u, myAge]];
        for (var b = 0; b < behind.length; b++) {
          var gb = behind[b];
          if (gb.pits.has(n)) continue;
          var e = end(gb), sg = start[gb.d], held = false;
          for (var q = blockers.length - 1; q >= 0; q--) {
            var bl = blockers[q];
            if (e >= bl[0] + follow) break;
            if (!neutral && rng() < chance(bl[1] - their(gb), bl[3], gb.ages[n], sg - bl[2])) {
              if (bl[0] === newU && e < newU) passedBy++;
              continue;
            }
            var shift = bl[0] + follow - e;
            delay[gb.d] = (delay[gb.d] || 0.0) + shift;
            e += shift;
            held = true;
            break;
          }
          if (held) blockers.push([e, their(gb), sg, gb.ages[n]]);
        }
      }
      u = newU;
      if (plan.stops.has(n - 1)) rejoins.push(trRejoin(n - 1, n, u, delay, ghosts));
    }
    return {end: u, position: trFinish(ghosts, plan.laps, u, delay), lost: lost, passes: passes,
      passedBy: passedBy, rejoins: rejoins, covers: covers};
  }

  // make_plan: the stint table at free-air pace; a safety car lap runs at the field's median
  function trPlan(F, drv, others, comps, pits, ages, laps, anchor, anchorTime, realStops, stoppage) {
    var own = F.raws[drv.n], fpace = own.pace + own.shift;
    var result = simulate(drv, comps, pits, ages, laps, undefined, fpace);
    var rows = {}, neutral = new Set(own.neutral), free = {}, pace = {}, agesOut = {};
    result.laps.forEach(function (r) { rows[r.lap] = r; });
    for (var n = anchor + 1; n <= laps; n++) {
      var row = rows[n], fit = D.model[row.compound];
      agesOut[n] = row.age;
      pace[n] = fpace + fit[0] + fit[1] * row.age + fit[2] * row.age * row.age - D.fuel * n;
      var t = row.time;
      if (has(stoppage, n)) {
        t = row.time + stoppage[n];       // a red flag lap: the real stoppage, so gaps hold
      } else if (neutral.has(n)) {
        var times = [];
        others.forEach(function (g) {
          if (g.cross[n] != null && g.cross[n - 1] != null && !g.pits.has(n)) times.push(g.cross[n] - g.cross[n - 1]);
        });
        if (times.length) t = trMedian(times) + (row.time - pace[n]);
      }
      free[n] = t;
    }
    var pitSet = new Set();
    pits.forEach(function (p) { pitSet.add(p); pitSet.add(p + 1); });
    return {anchor: anchor, anchorTime: anchorTime, laps: laps, free: free, pace: pace, pits: pitSet,
      neutral: neutral, stops: new Set(pits.filter(function (p) { return p + 1 > anchor; })),
      ages: agesOut, realStops: new Set(realStops)};
  }

  function trOutcome(F, others, plan, label, runs, seed, realCross) {
    var rng = trRandom(seed), done = [];
    for (var i = 0; i < runs; i++) done.push(trRun(F, others, plan, rng));
    var counts = {};
    done.forEach(function (r) { counts[r.position] = (counts[r.position] || 0) + 1; });
    var positions = Object.keys(counts).map(Number).sort(function (a, b) { return a - b; });
    var likely = positions[0];
    positions.forEach(function (p) { if (counts[p] > counts[likely]) likely = p; });
    var calm = plan.anchorTime + trSum(Object.keys(plan.free).map(Number).sort(function (a, b) { return a - b; })
      .map(function (n) { return plan.free[n]; }));
    var realEnd = realCross[plan.laps], none = {};
    // GhostField.finish_position with no delays: the original ghosts
    var out = {label: label, runs: done, counts: counts, positions: positions, likely: likely,
      medianEnd: trMedian(done.map(function (r) { return r.end; })),
      medianLost: trMedian(done.map(function (r) { return r.lost; })),
      realEnd: realEnd == null ? null : realEnd, calmEnd: calm,
      calmPos: trFinish(others, plan.laps, calm, none),
      realPos: realEnd == null ? null : trFinish(others, plan.laps, realEnd, none)};
    // rejoin_summary: per stop, the commonest place and the car ahead and behind in the median such run
    var stopLaps = {};
    done.forEach(function (r) { r.rejoins.forEach(function (j) { stopLaps[j.pitLap] = true; }); });
    out.rejoin = Object.keys(stopLaps).map(Number).sort(function (a, b) { return a - b; }).map(function (lap) {
      var seen = [], pc = {};
      done.forEach(function (r) { r.rejoins.forEach(function (j) { if (j.pitLap === lap) seen.push(j); }); });
      seen.forEach(function (j) { pc[j.position] = (pc[j.position] || 0) + 1; });
      var ps = Object.keys(pc).map(Number).sort(function (a, b) { return a - b; }), pos = ps[0];
      ps.forEach(function (p) { if (pc[p] > pc[pos]) pos = p; });
      var there = seen.filter(function (j) { return j.position === pos; })
        .sort(function (a, b) { return (a.ahead ? a.ahead[1] : 0.0) - (b.ahead ? b.ahead[1] : 0.0); });
      var mid = there[there.length >> 1];
      return [lap, pos, pc[pos] / seen.length, mid.ahead, mid.behind];
    });
    return out;
  }

  // traffic.first_difference
  function trFirstDifference(a, b, laps, first) {
    function perLap(comps, pits, ages) {
      var out = {}, firsts = [first].concat(pits.map(function (p) { return p + 1; })), lasts = pits.concat([laps]);
      comps.forEach(function (c, s) {
        for (var n = firsts[s]; n <= lasts[s]; n++) out[n] = [c, ages[s] + n - firsts[s], pits.indexOf(n) >= 0];
      });
      return out;
    }
    var pa = perLap(a[0], a[1], a[2]), pb = perLap(b[0], b[1], b[2]);
    for (var n = first; n <= laps; n++) {
      var x = pa[n], y = pb[n];
      if (x[0] !== y[0] || x[1] !== y[1] || x[2] !== y[2]) return n;
    }
    return null;
  }

  // traffic.what_if: your strategy and the real one, both through the field from the lap before they differ
  function trWhatIf(drv, comps, pits, ages) {
    var laps = drv.laps, first = D.startLap, F = trGhosts();
    var bad = problems(drv, comps, pits);
    if (bad.length) throw new Error(bad[0]);
    var diff = trFirstDifference(drv.real, [comps, pits, ages], laps, first);
    if (diff === null) throw new Error("your strategy is the same as the real one");
    var anchor = Math.max(first, diff - 1);
    if (anchor >= laps) throw new Error("the strategies only differ on the last lap (" + laps + ")");
    var own = F.raws[drv.n];
    if (own.cross[anchor] == null || own.cross[laps] == null) {
      throw new Error(drv.code + ": no line crossing for lap " + anchor + " or " + laps);
    }
    var others = F.all.filter(function (g) { return g.d !== drv.n; });
    var base = simulate(drv, drv.real[0], drv.real[1], drv.real[2], laps);
    var mine = simulate(drv, comps, pits, ages, laps);
    function upTo(rows, keep) {
      var t = 0.0;
      rows.forEach(function (r) { if (keep(r.lap)) t += r.time; });
      return t;
    }
    var shift = upTo(mine.laps, function (n) { return n <= anchor; }) - upTo(base.laps, function (n) { return n <= anchor; });
    // stoppage_times: on each lap run under a red flag, the real lap time minus the model's free-air lap
    var realFree = simulate(drv, drv.real[0], drv.real[1], drv.real[2], laps, undefined, own.pace + own.shift);
    var rows = {}, stoppage = {};
    realFree.laps.forEach(function (r) { rows[r.lap] = r; });
    (drv.free || []).forEach(function (n) {
      if (has(rows, n) && own.cross[n] != null && own.cross[n - 1] != null) {
        stoppage[n] = own.cross[n] - own.cross[n - 1] - rows[n].time;
      }
    });
    var after = 0;
    Object.keys(stoppage).map(Number).sort(function (a, b) { return a - b; }).forEach(function (n) {
      if (n > anchor) after += stoppage[n];
    });
    var realPlan = trPlan(F, drv, others, drv.real[0], drv.real[1], drv.real[2], laps, anchor, own.cross[anchor], drv.real[1], stoppage);
    var yourPlan = trPlan(F, drv, others, comps, pits, ages, laps, anchor, own.cross[anchor] + shift, drv.real[1], stoppage);
    var cleanEnd = own.cross[anchor] + shift + upTo(mine.laps, function (n) { return n > anchor; }) + after;
    return {anchor: anchor, laps: laps, code: drv.code, cleanEnd: cleanEnd,
      cleanPos: trFinish(others, laps, cleanEnd, {}),
      real: trOutcome(F, others, realPlan, label(drv.real[0], drv.real[1]), TR.runs, TR.seed, own.cross),
      yours: trOutcome(F, others, yourPlan, label(comps, pits), TR.runs, TR.seed, own.cross)};
  }

  // ---- self-check: the same cases through the Python what_if, same seed and runs
  function trSame(o, e, tol) {
    var worst = 0.0, exact = true;
    function near(a, b) {
      if (a === null || b === null) { if (a !== b) exact = false; return; }
      worst = Math.max(worst, Math.abs(a - b));
    }
    var mine = o.positions.map(function (p) { return [p, o.counts[p]]; });
    if (JSON.stringify(mine) !== JSON.stringify(e.pos)) exact = false;
    near(o.medianEnd, e.end); near(o.medianLost, e.lost); near(o.realEnd, e.realEnd); near(o.calmEnd, e.calmEnd);
    if (o.realPos !== e.realPos || o.calmPos !== e.calmPos) exact = false;
    var passes = 0, passedBy = 0, coverRuns = 0;
    o.runs.forEach(function (r) { passes += r.passes; passedBy += r.passedBy; if (r.covers > 0) coverRuns++; });
    if (passes !== e.passes || passedBy !== e.passedBy || coverRuns !== e.coverRuns) exact = false;
    if (o.rejoin.length !== e.rejoin.length) exact = false;
    else o.rejoin.forEach(function (j, i) {
      var k = e.rejoin[i];
      if (j[0] !== k[0] || j[1] !== k[1] || Math.abs(j[2] - k[2]) > 1e-12) exact = false;
      [3, 4].forEach(function (x) {
        if ((j[x] === null) !== (k[x] === null)) { exact = false; return; }
        if (j[x] === null) return;
        if (j[x][0] !== k[x][0]) exact = false;
        worst = Math.max(worst, Math.abs(j[x][1] - k[x][1]));
      });
    });
    return exact && worst <= tol ? 0 : (exact ? worst : Infinity);
  }
  function trSelfCheck() {
    var line = $("trafficcheck"), cases = TR.checks, i = 0, ok = 0, worst = null, t0 = Date.now();
    if (!cases.length) {
      line.className = "check bad";
      line.textContent = "Traffic self-check: no case could be built, so the traffic numbers are not checked.";
      return;
    }
    line.className = "check";
    line.textContent = "Traffic self-check: running...";
    function finish() {
      var secs = ((Date.now() - t0) / 1000).toFixed(1);
      if (ok === cases.length) {
        line.className = "check ok";
        line.textContent = "Traffic self-check: " + ok + " of " + cases.length + " strategies match the Python " +
          "traffic model (" + TR.runs + " races each, seed " + TR.seed + "; exact places, times within " +
          D.tolerance + " s; " + secs + " s here).";
      } else {
        line.className = "check bad";
        line.textContent = "Traffic self-check FAILED: only " + ok + " of " + cases.length + " strategies match the " +
          "Python traffic model" + (worst ? "; worst: " + worst : "") + ". Do not trust the traffic numbers on this page.";
      }
    }
    function step() {
      if (i >= cases.length) { finish(); return; }
      var c = cases[i++], drv = null, bad = null;
      D.drivers.forEach(function (d) { if (d.n === c.n) drv = d; });
      try {
        var res = trWhatIf(drv, c.s[0], c.s[1], c.s[2]);
        var a = trSame(res.yours, c.yours, D.tolerance), b = trSame(res.real, c.real, D.tolerance);
        if (a !== 0 || b !== 0 || res.cleanPos !== c.cleanPos || res.anchor !== c.anchor) {
          bad = "mismatch";
        }
      } catch (e) { bad = e.message; }
      if (bad === null) ok++;
      else if (!worst) worst = (drv ? drv.code : c.n) + " " + label(c.s[0], c.s[1]) + " (" + bad + ")";
      line.textContent = "Traffic self-check: running... " + i + " of " + cases.length;
      setTimeout(step, 0);
    }
    setTimeout(step, 0);
  }

  // ---- the view
  function trHide() {
    clearTimeout(trTimer);
    trCurrent = null;
    if (!TR) return;
    $("tr-out").hidden = true;
    $("tr-status").textContent = "";
  }
  function trChanged(drv, comps, pits, ages) {
    if (!TR) return;
    clearTimeout(trTimer);
    var key = JSON.stringify([drv.n, comps, pits, ages]);
    trCurrent = key;
    $("tr-out").hidden = true;
    if (sameList(comps, drv.real[0]) && sameList(pits, drv.real[1]) && sameList(ages, drv.real[2])) {
      $("tr-status").textContent = "This is the real strategy. Change it to see how traffic treats the change.";
      return;
    }
    $("tr-status").textContent = "Racing it through the field, " + TR.runs + " times...";
    trTimer = setTimeout(function () {
      if (trCurrent !== key) return;
      var t0 = Date.now(), res;
      try { res = trWhatIf(drv, comps, pits, ages); }
      catch (e) {
        $("tr-status").textContent = "No traffic result: " + e.message;
        return;
      }
      $("tr-status").textContent = TR.runs + " races each, " + ((Date.now() - t0) / 1000).toFixed(2) + " s here.";
      trShow(drv, res);
    }, 250);
  }
  function trChances(o) {
    var top = o.positions.slice().sort(function (a, b) { return o.counts[b] - o.counts[a] || a - b; }).slice(0, 4)
      .sort(function (a, b) { return a - b; });
    return top.map(function (p) { return "P" + p + " " + trPct(o.counts[p] / o.runs.length); }).join(", ");
  }
  function trNear(item, word) { return item === null ? null : item[1].toFixed(1) + " s " + word + " " + item[0]; }
  function trShow(drv, w) {
    var runs = TR.runs;
    function put(id, text) { $(id).textContent = text; }
    function bullets(id, lines) {
      var ul = $(id);
      clear(ul);
      lines.forEach(function (t) { if (t) ul.appendChild(el("li", null, t)); });
    }
    var y = w.yours, r = w.real;
    put("tr-verdict", "In traffic, most likely P" + y.likely + " (" + trPct(y.counts[y.likely] / runs) +
      " of " + runs + " races); the real strategy P" + r.likely + " (" + trPct(r.counts[r.likely] / runs) + ").");
    var t = $("tr-table");
    clear(t);
    headRow(t, ["", "Strategy", "Most likely", "Chances", "At the flag", "Lost to traffic"],
      [false, false, false, false, true, true]);
    [["Real", r], ["Yours", y]].forEach(function (row) {
      var o = row[1], tr = el("tr");
      cell(tr, row[0]);
      cell(tr, o.label, "wrap");
      cell(tr, "P" + o.likely + " " + trPct(o.counts[o.likely] / runs));
      cell(tr, trChances(o), "wrap");
      cell(tr, o.realEnd === null ? "" : signed(o.medianEnd - o.realEnd, 1) + " s", "n");
      cell(tr, o.medianLost.toFixed(1) + " s", "n");
      t.appendChild(tr);
    });
    bullets("tr-notes", [
      "The other cars run their real race (real lap times, real stops). Both strategies follow " + w.code +
        "'s real race to lap " + w.anchor + ", then run the tyre model at free-air pace through the field, " +
        runs + " times each (passes are random).",
      "At the flag: median finishing time minus the real one. Lost to traffic: median s lost to dirty air " +
        "and being held up.",
      r.realPos ? "Really finished: P" + r.realPos + " (order at the line)." : "",
      "Without traffic (the clean-air model's lap-time sums): yours P" + w.cleanPos + "."]);
    var lines = [], stops = y.rejoin;
    stops.forEach(function (s) {
      var near = [trNear(s[3], "behind"), trNear(s[4], "ahead of")].filter(function (x) { return x; });
      lines.push("in on lap " + s[0] + ": P" + s[1] + " in " + trPct(s[2]) + " of runs" +
        (near.length ? ", e.g. " + near.join(", ") : ""));
    });
    if (stops.length) {
      var covered = 0;
      y.runs.forEach(function (x) { if (x.covers > 0) covered++; });
      covered /= runs;
      if (covered) lines.push("A car directly ahead or behind covered a stop of yours (pitted the next lap) in " +
        trPct(covered) + " of runs.");
    } else {
      lines.push("No stop of yours after lap " + w.anchor + ": nothing to rejoin.");
    }
    bullets("tr-rejoin", lines);
    var delta = y.medianEnd - r.medianEnd;
    put("tr-vs", "Yours vs the real strategy, both in traffic: " + Math.abs(delta).toFixed(1) + " s " +
      (delta < 0 ? "faster" : "slower") + " at the flag (medians); most likely P" + y.likely + " vs P" + r.likely +
      "." + (weatherActive() ? " The traffic view ignores the track temperature what-if." : ""));
    bullets("tr-model", TR.modelText);
    trChart(y, r);
    $("tr-out").hidden = false;
  }
  function trChart(y, r) {
    var node = $("tr-chart");
    clear(node);
    var all = y.positions.concat(r.positions), lo = Math.min.apply(null, all), hi = Math.max.apply(null, all);
    var runs = TR.runs, w = 800, h = 260, left = 52, right = w - 12, top = 12, bottom = h - 40;
    var count = hi - lo + 1, slot = (right - left) / count, bw = Math.min(slot * 0.38, 30);
    function yy(share) { return bottom - share * (bottom - top); }
    [0, 0.25, 0.5, 0.75, 1].forEach(function (s) {
      svgEl("line", {"class": "grid", x1: left, x2: right, y1: yy(s).toFixed(1), y2: yy(s).toFixed(1)}, node);
      svgEl("text", {"class": "tick", x: left - 6, y: (yy(s) + 4).toFixed(1), "text-anchor": "end"}, node, Math.round(s * 100) + "%");
    });
    svgEl("line", {"class": "axis", x1: left, x2: right, y1: bottom, y2: bottom}, node);
    node.setAttribute("aria-label", "Share of runs by finishing place. Yours: most likely P" + y.likely +
      ", real: P" + r.likely + ".");
    for (var p = lo; p <= hi; p++) {
      var cx = left + (p - lo + 0.5) * slot;
      if (count <= 12 || (p - lo) % 2 === 0) {
        svgEl("text", {"class": "tick", x: cx.toFixed(1), y: bottom + 16, "text-anchor": "middle"}, node, "P" + p);
      }
      [[r, "fill-s1", -1, "Real strategy"], [y, "fill-s2", 1, "Your strategy"]].forEach(function (set) {
        var c = set[0].counts[p] || 0;
        if (!c) return;
        var share = c / runs, bx = set[2] < 0 ? cx - bw : cx;
        var bar = svgEl("rect", {"class": set[1], x: bx.toFixed(1), y: yy(share).toFixed(1), width: bw.toFixed(1),
          height: (bottom - yy(share)).toFixed(1)}, node);
        svgEl("title", {}, bar, set[3] + ": P" + p + " in " + trPct(share) + " of runs");
      });
    }
    svgEl("text", {"class": "label", x: ((left + right) / 2).toFixed(1), y: h - 6, "text-anchor": "middle"}, node, "Finishing place");
  }
  function trStart() {
    if (!TR) { $("trafficcheck").textContent = "Traffic self-check: not available for this race."; return; }
    trSelfCheck();
  }
"""
