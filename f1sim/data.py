"""Download race data from OpenF1 and cache it on disk.

OpenF1 (https://openf1.org) serves historical data from 2023 onward for free,
with no account. The free tier allows 3 requests per second and 30 per minute,
so every network call waits at least ``min_interval`` seconds after the last one,
and every response is saved under ``data/`` so a race is only downloaded once.

Usage:
    race = load_race(2024, "Monza")
    race.laps_for(16)        # Charles Leclerc's laps
    race.safety_car_laps()   # laps with a safety car or VSC message

Command line:
    python -m f1sim.data 2024 Monza
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

BASE_URL = "https://api.openf1.org/v1"
USER_AGENT = "f1-strategy-sim (+https://github.com/Zohayb15/f1-strategy-sim)"

# Endpoints loaded for one race, all filtered by session_key.
RACE_ENDPOINTS = (
    "drivers",
    "session_result",
    "laps",
    "stints",
    "pit",
    "race_control",
    "weather",
)

# A function that takes a URL and returns (HTTP status, body bytes).
Fetcher = Callable[[str], "tuple[int, bytes]"]


class OpenF1Error(RuntimeError):
    """OpenF1 returned an error we could not recover from."""


def _urllib_fetch(url: str) -> tuple[int, bytes]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


class OpenF1Client:
    """Small OpenF1 client with a disk cache, a rate limit and retries."""

    def __init__(
        self,
        cache_dir: str | Path = "data",
        min_interval: float = 2.1,
        max_retries: int = 4,
        fetch: Fetcher = _urllib_fetch,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.min_interval = min_interval  # 2.1 s keeps us under 30 requests/min
        self.max_retries = max_retries
        self._fetch = fetch
        self._sleep = sleep
        self._clock = clock
        self._last_request: float | None = None
        self.network_calls = 0

    def get(self, endpoint: str, refresh: bool = False, **params) -> list[dict]:
        """Return the rows of ``endpoint`` that match ``params``.

        An empty result ("No results found", HTTP 404) is returned as ``[]``.
        Set ``refresh=True`` to ignore the cache and download again.
        """
        path = self._cache_path(endpoint, params)
        if path.exists() and not refresh:
            return json.loads(path.read_text(encoding="utf-8"))

        rows = self._download(endpoint, params)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows), encoding="utf-8")
        return rows

    def _cache_path(self, endpoint: str, params: dict) -> Path:
        query = urllib.parse.urlencode(sorted(params.items()))
        if len(query) > 80 or any(c in query for c in '<>:"/\\|?*'):
            query = hashlib.sha1(query.encode()).hexdigest()[:16]
        name = query.replace("&", "__").replace("=", "-") or "all"
        return self.cache_dir / endpoint / f"{name}.json"

    def _download(self, endpoint: str, params: dict) -> list[dict]:
        url = f"{BASE_URL}/{endpoint}"
        if params:
            url += "?" + urllib.parse.urlencode(params)

        for attempt in range(self.max_retries + 1):
            self._wait_turn()
            status, body = self._fetch(url)
            self.network_calls += 1

            if status == 200:
                return json.loads(body)
            if status == 404:
                return []  # OpenF1's "No results found."
            if status == 429 or status >= 500:
                if attempt < self.max_retries:
                    self._sleep(min(60.0, 5.0 * 2**attempt))
                    continue
            detail = body[:200].decode("utf-8", errors="replace")
            raise OpenF1Error(f"{url} returned HTTP {status}: {detail}")

        raise OpenF1Error(f"{url} failed after {self.max_retries} retries")

    def _wait_turn(self) -> None:
        now = self._clock()
        if self._last_request is not None:
            wait = self.min_interval - (now - self._last_request)
            if wait > 0:
                self._sleep(wait)
                now += wait
        self._last_request = now


@dataclass
class Race:
    """Every piece of OpenF1 data for one race, as lists of dicts."""

    session: dict
    drivers: list[dict]
    session_result: list[dict]
    laps: list[dict]
    stints: list[dict]
    pit: list[dict]
    race_control: list[dict]
    weather: list[dict]

    @property
    def name(self) -> str:
        return f"{self.session['location']} {self.session['year']}"

    @property
    def total_laps(self) -> int:
        return max((r["number_of_laps"] or 0 for r in self.session_result), default=0)

    def driver(self, driver_number: int) -> dict | None:
        return next((d for d in self.drivers if d["driver_number"] == driver_number), None)

    def laps_for(self, driver_number: int) -> list[dict]:
        rows = [lap for lap in self.laps if lap["driver_number"] == driver_number]
        return sorted(rows, key=lambda lap: lap["lap_number"])

    def stints_for(self, driver_number: int) -> list[dict]:
        rows = [s for s in self.stints if s["driver_number"] == driver_number]
        return sorted(rows, key=lambda s: s["stint_number"])

    def pits_for(self, driver_number: int) -> list[dict]:
        rows = [p for p in self.pit if p["driver_number"] == driver_number]
        return sorted(rows, key=lambda p: p["lap_number"])

    def safety_car_laps(self) -> list[tuple[int, str]]:
        """(lap number, message) for every safety car or VSC message."""
        return [
            (m["lap_number"], m["message"])
            for m in self.race_control
            if m.get("category") == "SafetyCar"
        ]


def find_race(
    year: int, place: str, client: OpenF1Client | None = None
) -> dict:
    """Find the race session for ``year`` whose location, country or circuit
    name contains ``place`` (ignoring case and accents), e.g. "Monza",
    "Italy" or "Sao Paulo"."""
    client = client or OpenF1Client()
    sessions = client.get("sessions", year=year, session_name="Race")
    wanted = _fold(place.strip())
    matches = [
        s
        for s in sessions
        if not s.get("is_cancelled")
        and any(
            wanted in _fold(str(s.get(field, "")))
            for field in ("location", "country_name", "circuit_short_name")
        )
    ]
    if not matches:
        known = ", ".join(sorted({s["location"] for s in sessions})) or "none"
        raise LookupError(f"No {year} race matches {place!r}. Races found: {known}")
    if len(matches) > 1:
        exact = [s for s in matches if _fold(s["location"]) == wanted
                 or _fold(s["circuit_short_name"]) == wanted]
        if len(exact) == 1:
            return exact[0]
        # "Spa" is inside "Spain": a match on the place itself beats one on
        # the country.
        by_place = [s for s in matches if any(
            wanted in _fold(str(s.get(field, "")))
            for field in ("location", "circuit_short_name"))]
        if len(by_place) == 1:
            return by_place[0]
        names = ", ".join(s["location"] for s in matches)
        raise LookupError(f"{place!r} matches more than one {year} race: {names}")
    return matches[0]


def _fold(text: str) -> str:
    """Lower case without accents, so "Sao Paulo" finds "São Paulo"."""
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower())
                   if not unicodedata.combining(c))


def load_race(
    year: int, place: str, client: OpenF1Client | None = None
) -> Race:
    """Download (or read from cache) everything for one race."""
    client = client or OpenF1Client()
    session = find_race(year, place, client)
    key = session["session_key"]
    data = {name: client.get(name, session_key=key) for name in RACE_ENDPOINTS}
    return Race(session=session, **data)


def _summary(race: Race) -> str:
    lines = [f"{race.name} (session {race.session['session_key']}), {race.total_laps} laps"]
    lines.append(
        f"{len(race.drivers)} drivers, {len(race.laps)} laps, {len(race.stints)} stints, "
        f"{len(race.pit)} pit stops, {len(race.weather)} weather readings"
    )
    podium = sorted(
        (r for r in race.session_result if r.get("position")), key=lambda r: r["position"]
    )[:3]
    for result in podium:
        driver = race.driver(result["driver_number"]) or {}
        stints = race.stints_for(result["driver_number"])
        tyres = " > ".join(s["compound"] or "?" for s in stints)
        lines.append(f"  P{result['position']} {driver.get('full_name', '?')}: {tyres}")
    sc = race.safety_car_laps()
    lines.append(
        "Safety car / VSC: " + ("; ".join(f"lap {lap}: {msg}" for lap, msg in sc) if sc else "none")
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2 or not argv[0].isdigit():
        print("Usage: python -m f1sim.data <year> <place>   e.g. 2024 Monza")
        return 2
    client = OpenF1Client()
    try:
        race = load_race(int(argv[0]), " ".join(argv[1:]), client)
    except (LookupError, OpenF1Error) as error:
        print(error)
        return 1
    print(_summary(race))
    print(f"({client.network_calls} downloads; cached in {client.cache_dir.resolve()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
