"""Where each circuit lies and at what hour it races, for the track view's scenery.

OpenF1 has nothing about a circuit's surroundings, so this small table is written by hand.
It picks the kind of place and of light; what stands where is made up by ``f1sim.web_world``
and drawn by ``f1sim.web_gl``. A circuit that is not in the table is open country by day.

- around: "country" (grass and woods), "desert" (sand, palms) or "city" (paved, buildings)
- light: "day", "dusk" (the sun just gone, floodlights on) or "night" (floodlights)
- walls: share of the lap that runs between concrete walls close to the road, 0..1
- tall: how high the city stands, 0 (a few floors) to 1 (towers)
- style: the buildings: "old" (pale stone, shutters), "modern" (flats, offices), "glass" (towers), "low" (one
  and two floors, with open plots between)
- palms: share of the trees that are palms, 0..1
- raintrees: share of those street palms that are rain trees instead (wide flat crowns), 0..1
- open: metres of open ground (squares, car parks, gardens) between the pavement and the first buildings
- sea: true where the sea lies along one side (past the long side away from the pits)
- town: how built up the desert is, 0 (a few low buildings) to 1 (a modern town all round)
- skyline: how many towers stand far off, together, as a town's centre
- resorts: true for the Strip's resort hotels along the longest straight
- stone: the old town's stone, "honey" (limestone) or "" (pale pastels)
- glow: the light of windows and the far skyline after dark: "white" (cool office light), "colour" (neon and
  LED), "warm" (sodium and lamplight), or "" (the plain default)
"""

from __future__ import annotations

COUNTRY = {"around": "country", "light": "day", "walls": 0, "tall": 0, "style": "modern", "palms": 0, "raintrees": 0, "open": 0, "town": 0, "sea": False, "skyline": 0, "resorts": False, "stone": "", "glow": ""}

# by OpenF1's circuit_short_name, which stays the same when the location's name changes
SETTINGS = {
    "Sakhir": {"around": "desert", "light": "night", "palms": 1, "glow": "warm"},
    # a new town in the desert: low modern buildings all round, its towers a thin line far off
    "Lusail": {"around": "desert", "light": "night", "palms": 1, "glow": "warm", "town": 1, "skyline": 12,
               "tall": 0.4},
    "Yas Marina Circuit": {"around": "desert", "light": "dusk", "palms": 1, "style": "glass", "tall": 0.3, "glow": "warm"},
    # the corniche: low and open, the Red Sea on one side, the towers of the city far off
    "Jeddah": {"around": "city", "light": "night", "walls": 1, "tall": 0.1, "style": "low", "palms": 1, "open": 18,
               "sea": True, "skyline": 8, "glow": "warm"},
    "Monte Carlo": {"around": "city", "light": "day", "walls": 1, "tall": 0.45, "style": "old", "palms": 0.5},
    "Baku": {"around": "city", "light": "day", "walls": 1, "tall": 0.35, "style": "old", "palms": 0.1, "open": 3, "stone": "honey"},
    "Singapore": {"around": "city", "light": "night", "walls": 1, "tall": 1, "style": "glass", "palms": 0.7, "raintrees": 0.85,
                  "open": 8, "glow": "white"},
    # the Strip's resorts stand back behind their forecourts and car parks
    "Las Vegas": {"around": "city", "light": "night", "walls": 1, "tall": 0.2, "style": "modern", "palms": 0.8, "open": 30,
                  "resorts": True, "glow": "colour"},
    # the stadium's car parks: paving and wide open ground, a few palms and low buildings, hardly a tree
    "Miami": {"around": "city", "light": "day", "walls": 1, "tall": 0, "style": "low", "palms": 0.25, "open": 40},
}


def setting_for(circuit: str) -> dict:
    """The setting of a circuit, every field filled in."""
    return {**COUNTRY, **SETTINGS.get(circuit, {})}
