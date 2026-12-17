"""One page with every race of a season, and a menu to change between them.

It is the page of ``f1sim.web`` for each race, in one file: the script, the models and
the teams' logos are in it once, and each race is a packed block (gzip, then base64) with
its own text and data. A small script at the start unpacks the race that the address
names (#race=monza) and starts the page on it. Choosing another race in the menu loads
the page again on that race, so nothing of the last one is left behind.

A wet race, which the dry model cannot simulate, is run by the wet-race model instead
(``f1sim.web_wet``): the same page and the same script, with the wet model's data. A race
that neither can simulate stays in the menu, greyed out, and the page says why.

    python -m f1sim.web 2024 all --html 2024.html
"""

from __future__ import annotations

import base64
import gzip
import json
import re
from collections.abc import Callable
from pathlib import Path

from f1sim.assets import assets_html
from f1sim.compare import _esc
from f1sim.data import OpenF1Client, OpenF1Error, _fold, load_race
from f1sim.track import build_track
from f1sim.tyres import fit_tyre_model
from f1sim.web_wet import build_wet_page_data

WET = ("INTERMEDIATE", "WET")


def race_key(location: str) -> str:
    """The race's name in the address: "Mexico City" -> "mexico-city"."""
    return re.sub(r"[^a-z0-9]+", "-", _fold(location)).strip("-")


def race_label(session: dict) -> str:
    place, country = str(session.get("location") or ""), str(session.get("country_name") or "")
    return place if not country or country == place else f"{place}, {country}"


def build_season(year: int, client: OpenF1Client | None = None, track: bool = True,
                 logos: Path | None = None, say: Callable[[str], None] = lambda text: None) -> list[dict]:
    """Every race of ``year`` in calendar order: {key, label, data, why}. ``data`` is
    ``build_page_data``'s, or for a wet race that the dry model cannot simulate
    ``build_wet_page_data``'s, or None with the reason in ``why``."""
    from f1sim.web import build_page_data
    client = client or OpenF1Client()
    sessions = [s for s in client.get("sessions", year=year, session_name="Race")
                if not s.get("is_cancelled")]
    if not sessions:
        raise LookupError(f"OpenF1 has no races for {year}")
    out = []
    for session in sorted(sessions, key=lambda s: str(s.get("date_start") or "")):
        item = {"key": race_key(session["location"]), "label": race_label(session), "data": None, "why": ""}
        out.append(item)
        race, circuit, note = None, None, "left out with --no-track"
        try:
            race = load_race(year, session["location"], client)
            if track:
                try:
                    circuit, note = build_track(race, client), ""
                except (ValueError, OpenF1Error) as error:
                    note = str(error)
            model = fit_tyre_model(race)
            data = build_page_data(race, model, track=circuit, track_note=note, logos=logos)
            if data["drivers"]:
                item["data"] = data
            else:
                item["why"] = "no driver can be simulated"
        except (LookupError, OpenF1Error, ValueError) as error:
            item["why"] = str(error)
        if not item["data"] and race and any(s.get("compound") in WET for s in race.stints):
            try:          # a wet race: the wet-race model runs it
                data = build_wet_page_data(race, track=circuit, track_note=note, logos=logos)
                if data["drivers"]:
                    item["data"], item["why"] = data, ""
                else:
                    item["why"] = "a wet race, and the wet-race model can simulate no driver of it"
            except (LookupError, OpenF1Error, ValueError) as error:
                item["why"] = f"a wet race, and the wet-race model cannot simulate it ({error})"
        say(f"{item['label']}: " + (f"{len(item['data']['drivers'])} drivers"
            + (" (wet)" if item["data"].get("kind") == "wet" else "") + ", "
            + ("track view" if item["data"]["track"] else f"no track view ({item['data']['trackNote']})")
            if item["data"] else f"left out ({item['why']})"))
    return out


def _menu(races: list[dict], key: str) -> str:
    options = "".join(
        f"<option value=\"{r['key']}\"{' selected' if r['key'] == key else ''}{'' if r['data'] else ' disabled'}>"
        f"{_esc(r['label'])}{'' if r['data'] else ' (not here)'}"
        f"{' (wet)' if r['data'] and r['data'].get('kind') == 'wet' else ''}</option>" for r in races)
    return f"<label class=\"race\">Race <select id=\"race\">{options}</select></label>"


def _left_out(races: list[dict]) -> str:
    gone = [r for r in races if not r["data"]]
    if not gone:
        return ""
    return ("<p><b>Races not here.</b> "
            + " ".join(f"{_esc(r['label'])}: {_esc(r['why'].rstrip('.'))}." for r in gone) + "</p>")


# Around the page's own script: which race, unpack it, put its text in place, start the page.
_BOOT = r"""
  var RACES = {}, shell = document.querySelector("main"), KEEP = ["tk-view", "tk-follow"];
  [].forEach.call(document.querySelectorAll("script[data-race]"), function (s) { RACES[s.getAttribute("data-race")] = s; });
  function asked() {
    var m = /(?:^#|&)race=([^&]*)/.exec(window.location.hash), key = m ? m[1].toLowerCase() : "";
    return Object.prototype.hasOwnProperty.call(RACES, key) ? key : "";
  }
  function fail(text) { shell.innerHTML = ""; var p = document.createElement("p"); p.className = "error"; p.textContent = text; shell.appendChild(p); }
  async function open() {
    var key = asked() || Object.keys(RACES)[0];
    if (!window.DecompressionStream) { fail("This browser is too old to unpack the races. A current Chrome, Edge, Firefox or Safari can."); return; }
    var raw = window.atob(RACES[key].textContent), bytes = new Uint8Array(raw.length);
    for (var i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    var stream = new Blob([bytes]).stream().pipeThrough(new window.DecompressionStream("gzip"));
    var race = JSON.parse(await new window.Response(stream).text()), logos = JSON.parse(document.getElementById("f1-logos").textContent);
    RACE = race.data; RACE.key = key;
    var names = RACE.livery.logos; RACE.livery.logos = {};
    names.forEach(function (n) { RACE.livery.logos[n] = logos[n]; });
    shell.innerHTML = race.html;                      // made by f1sim.web, with every text from the data escaped
    document.title = "Try a strategy: " + RACE.race;
    page();
    // the view chosen on the last race stays chosen
    KEEP.forEach(function (id) {
      var box = document.getElementById(id), was = null;
      try { was = window.sessionStorage.getItem("f1-" + id); } catch (e) { }
      if (box && was && [].some.call(box.options, function (o) { return o.value === was; })) { box.value = was; box.dispatchEvent(new Event("change", {bubbles: true})); }
    });
    document.getElementById("race").addEventListener("change", function () {
      KEEP.forEach(function (id) {
        var box = document.getElementById(id);
        try { if (box && !box.disabled) window.sessionStorage.setItem("f1-" + id, box.value); } catch (e) { }
      });
      window.location.hash = "race=" + this.value;    // the line below loads it
    });
    window.addEventListener("hashchange", function () { if (asked() && asked() !== key) window.location.reload(); });
  }
  open().catch(function (e) { fail("This race could not be opened (" + e.message + ")."); });
"""


def season_script() -> str:
    from f1sim.web import _JS
    read = "JSON.parse($(\"f1-data\").textContent)"
    assert _JS.count(read) == 1
    return ("(function () {\n  \"use strict\";\n  var RACE = null;\n  function page() {\n"
            + _JS.replace(read, "RACE") + "  }\n" + _BOOT + "})();\n")


def render_season(year: int, races: list[dict]) -> str:
    """One self-contained HTML page with every race of ``build_season``."""
    from f1sim.web import embed_json, main_html, page_head
    if not any(r["data"] for r in races):
        raise ValueError(f"no race of {year} can be simulated")
    js, logos, blocks = season_script(), {}, []
    about = _left_out(races)
    for r in races:
        if not r["data"]:
            continue
        data = dict(r["data"], livery=dict(r["data"]["livery"]))
        logos.update(data["livery"]["logos"])
        data["livery"]["logos"] = sorted(data["livery"]["logos"])
        text = json.dumps({"html": main_html(data, _menu(races, r["key"]), about), "data": data},
                          ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        packed = base64.b64encode(gzip.compress(text.encode("ascii"), 9, mtime=0)).decode("ascii")
        blocks.append(f"<script type=\"text/plain\" data-race=\"{r['key']}\">{packed}</script>\n")
    return (page_head(f"Try a strategy: {year}", js)
            + "<main class=\"desk\"><p class=\"error\">This page needs JavaScript to run the simulator.</p></main>\n"
            + "".join(blocks)
            + f"<script type=\"application/json\" id=\"f1-logos\">{embed_json(logos)}</script>\n"
            + f"<script>{js}</script>\n"
            + (assets_html() if any(r["data"] and r["data"]["track"] for r in races) else "")
            + "</body>\n</html>\n")
