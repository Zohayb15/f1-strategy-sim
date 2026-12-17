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
- stone: the old town's stone, "limestone" (pale cream) or "" (pale pastels)
- terrace: true where the streets are cut into a hill and buildings stand at the foot of its steep slopes
- marks: the landmarks (MARKS below)
- glow: the light of windows and the far skyline after dark: "white" (cool office light), "colour" (neon and
  LED), "warm" (sodium and lamplight), or "" (the plain default)
- overcast: how grey the sky is, 0 (as the light gives it) to 1 (low cloud all over); for the wet races
- in the country: woods (metres from the road's middle where trees may start, nearer than the usual 35; never on
  the run-off), trees (share of the trees that grow, 0..1), stands (2: twice as many, and longer), blocks (how
  many blocks of flats and offices stand all round beyond the trees, 0..2), skyline with skylineAt (the way to it in degrees, from +x
  towards +z), wallsAt ([[from, to], ...] shares of the lap walled in, concrete and a fence), banks (true: where a
  stretch of road stands high over another, a grass bank, not a retaining wall)
"""

from __future__ import annotations

import copy

COUNTRY = {"around": "country", "light": "day", "walls": 0, "tall": 0, "style": "modern", "palms": 0, "raintrees": 0, "open": 0, "town": 0, "sea": False, "skyline": 0, "resorts": False, "stone": "", "glow": "", "terrace": False, "overcast": 0,
           "woods": 0, "trees": 1, "stands": 1, "blocks": 0, "skylineAt": None, "wallsAt": [], "banks": False, "marks": []}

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
    # its streets cut into the hill: buildings stand at the foot of a steep slope, their backs dug into it
    "Monte Carlo": {"around": "city", "light": "day", "walls": 1, "tall": 0.45, "style": "old", "palms": 0.5, "terrace": True},
    "Baku": {"around": "city", "light": "day", "walls": 1, "tall": 0.35, "style": "old", "palms": 0.1, "open": 3, "stone": "limestone"},
    "Singapore": {"around": "city", "light": "night", "walls": 1, "tall": 1, "style": "glass", "palms": 0.7, "raintrees": 0.85,
                  "open": 8, "glow": "white"},
    # the Strip's resorts stand back behind their forecourts and car parks
    "Las Vegas": {"around": "city", "light": "night", "walls": 1, "tall": 0.2, "style": "modern", "palms": 0.8, "open": 30,
                  "resorts": True, "glow": "colour"},
    # the stadium's car parks: paving and wide open ground, a few palms and low buildings, hardly a tree
    "Miami": {"around": "city", "light": "day", "walls": 1, "tall": 0, "style": "low", "palms": 0.25, "open": 40},
    # the wet races of 2024 (rain, low cloud)
    # an island park: woods close to the walls, the rowing basin and the river beside it, the city across the
    # river, and the wall at the last chicane
    "Montreal": {"around": "country", "light": "day", "woods": 22, "skyline": 10, "skylineAt": 180, "wallsAt": [[0.955, 0.995]],
                 "overcast": 0.8},
    # a former airfield: flat, open grass, big stands, few trees
    "Silverstone": {"around": "country", "light": "day", "trees": 0.1, "stands": 2, "overcast": 0.7},
    # a bowl in the city: its lake, grass banks, stands on the pit straight, blocks and towers all round
    "Interlagos": {"around": "country", "light": "day", "trees": 0.5, "stands": 1.5, "blocks": 1.6, "skyline": 14,
                   "banks": True, "overcast": 0.9},
}


# The landmarks (tools/blender/FORMAT.md, "The landmarks"), placed by hand. Places are shares of the lap from the
# line (past 1 goes round again), so that they fit every year's lap of the circuit; "side" is as the cars drive.
# - one landmark: {"mesh", "at", "side", "off" (metres from the road's middle to its origin), "turn" (degrees),
#   "scale", "tint", "second", "accent", "clear" (nothing at all between it and the road ahead of it)}; it faces the
#   road (its +x towards it), turned by "turn"
# - the tunnel: {"mesh": "tunnel", "from", "to"}: modules over the road, a portal at each end
# - a wall along the road: {"mesh", "from", "to", "side", "off" (to its front), "tower", "every": [min, max] modules}
# - water: {"water": True, "from", "to", "side", "quay" (metres from the road's middle, or [[share, metres], ...]),
#   "far": [[share, metres], ...] (the rest of its shore, back towards "from"), "level" (metres to the lowest road)}
# - a low TV camera: {"camera": "low", "toward": a landmark's mesh} with it behind the cars, or {"camera": "low", "at",
#   "side", "back" (metres of road it films, coming towards it)}, or with "across": True, "at", "side", "off", "up",
#   "span", filming the cars across the road from that side (nearer where another road is)
# - a park: {"park": True, "from", "to", "side", "off": [near, far] (metres), "palms" (share)}: small terraced
#   gardens, palms, trees and bushes on the empty ground there (bushes alone under a TV camera's lines)
# - jetties: {"mesh": "jetty", "from", "to", "side", "every" (metres), "long": [min, max], "yachts", "boats" (how many)}
MARKS = {
    "Monte Carlo": [
        # the sea along the tunnel and the harbour from its exit round to the Rascasse, on the left
        {"water": True, "from": 0.437, "to": 0.878, "side": "left", "quay": [[0.437, 11.5], [0.545, 11.5], [0.565, 17], [0.635, 17], [0.645, 55], [0.715, 55], [0.725, 17], [0.878, 17]],
         "far": [[0.878, 70], [0.878, 1600], [0.8, 1600], [0.55, 1600], [0.437, 1600]]},
        {"mesh": "tunnel", "from": 0.4445, "to": 0.5396},
        {"mesh": "jetty", "from": 0.57, "to": 0.86, "side": "left", "every": 62, "long": [50, 95], "yachts": True, "boats": 40},
        {"mesh": "casino", "at": 0.257, "side": "left", "off": 24},
        # from above: gardens by the casino and in the hairpin, the pool on the quay between the pool chicanes
        {"mesh": "garden", "at": 0.2649, "side": "left", "off": 43},
        {"mesh": "garden", "at": 0.3655, "side": "right", "off": 31, "scale": 0.7},
        {"mesh": "pool", "at": 0.6875, "side": "left", "off": 30},
        {"park": True, "from": 0.28, "to": 0.425, "side": "right", "off": [10, 90], "palms": 0.4},     # round the hairpin
        {"park": True, "from": 0.28, "to": 0.425, "side": "left", "off": [10, 70], "palms": 0.4},
        {"park": True, "from": 0.645, "to": 0.716, "side": "left", "off": [14, 52], "palms": 0.6},      # round the pool
        {"park": True, "from": 0.716, "to": 0.8, "side": "left", "off": [8, 16], "palms": 0.8},        # the quay to the Rascasse
    ],
    # the Olympic rowing basin beside the back straight; the St Lawrence along the far side of the island
    "Montreal": [
        {"water": True, "from": 0.64, "to": 0.93, "side": "left", "quay": 48, "far": [[0.93, 150], [0.64, 150]]},
        {"water": True, "from": 0.26, "to": 0.6, "side": "left", "quay": 60, "far": [[0.6, 650], [0.26, 650]]},
    ],
    # the lake in the infield, beside the climb to the Descida do Lago
    "Interlagos": [
        {"water": True, "from": 0.2, "to": 0.26, "side": "left", "quay": 55, "far": [[0.26, 150], [0.2, 150]]},
    ],
    "Las Vegas": [
        {"mesh": "sphere", "at": 0.3017, "side": "left", "off": 105},
        {"mesh": "lattice_tower", "at": 0.758, "side": "left", "off": 72},
        {"mesh": "bigwheel", "at": 0.693, "side": "left", "off": 230},
        # low TV cameras on the long lens: the sphere rising behind the cars, and two looking back down the Strip
        {"camera": "low", "toward": "sphere"},
        {"camera": "low", "at": 0.815, "side": "right", "back": 420},
        {"camera": "low", "at": 0.69, "side": "right", "back": 260},
    ],
    "Singapore": [
        {"water": True, "from": 0.783, "to": 0.965, "side": "right", "quay": 16, "far": [[0.965, 260], [0.94, 480], [0.85, 520], [0.783, 480]]},
        {"mesh": "three_towers", "at": 0.9494, "side": "right", "off": 645, "turn": 24},
        {"mesh": "bigwheel", "at": 0.0865, "side": "right", "off": 119, "turn": 20},
    ],
    "Baku": [
        {"mesh": "oldwall", "from": 0.289, "to": 0.346, "side": "left", "off": 11.5, "tower": "oldwall_tower", "every": [5, 6],
         "tint": [1, 0.99, 0.96]},
        {"mesh": "maiden_tower", "at": 0.308, "side": "left", "off": 40, "tint": [1, 0.99, 0.96]},
        {"mesh": "flame_tower", "at": 0.572, "side": "left", "off": 150},
        {"mesh": "flame_tower", "at": 0.584, "side": "left", "off": 205, "scale": 0.92, "turn": 120},
        {"mesh": "flame_tower", "at": 0.596, "side": "left", "off": 150, "scale": 0.96, "turn": 240},
        {"water": True, "from": 0.715, "to": 1.035, "side": "right", "quay": 55, "far": [[1.035, 3000], [0.87, 3000], [0.715, 3000]]},
    ],
    "Suzuka": [
        {"mesh": "ferris", "at": 0.985, "side": "left", "off": 50, "turn": 60, "clear": True},
    ],
    # TV cameras across the corniche from the land side, the sea behind the cars
    "Jeddah": [
        {"camera": "low", "across": True, "at": 0.48, "side": "left", "off": 40, "up": 7, "span": 45},
        {"camera": "low", "across": True, "at": 0.745, "side": "left", "off": 40, "up": 7, "span": 45},
    ],
    "Yas Marina Circuit": [
        {"water": True, "from": 0.826, "to": 0.868, "side": "left", "quay": 16},
        {"mesh": "jetty", "from": 0.83, "to": 0.868, "side": "left", "every": 45, "long": [25, 45], "yachts": True, "boats": 12},
        {"mesh": "marina_hotel", "at": 0.895, "side": "right", "off": 0, "accent": [0.35, 0.6, 1]},
    ],
}


def setting_for(circuit: str) -> dict:
    """The setting of a circuit, every field filled in (its own copy of the landmarks)."""
    return {**COUNTRY, **SETTINGS.get(circuit, {}), "marks": copy.deepcopy(MARKS.get(circuit, []))}
