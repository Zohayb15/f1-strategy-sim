# Model files (`.tkm`)

The track view's models are built in Blender by the scripts in this folder and saved in
`f1sim/assets/`. Running the simulator needs only Python; Blender is only for rebuilding models.

    blender --background --factory-startup --python tools/blender/car.py
    blender --background --factory-startup --python tools/blender/world.py

## Space
Metres. Right-handed: **y up, z forward** (where a car's nose points), so **x is the car's left**.
In Blender, model with the nose towards -Y (Blender's "front") and export `x = bx, y = bz, z = -by`:
a plain rotation, so nothing is mirrored. Triangles are counter-clockwise seen from outside.

- Car: origin on the ground, midway between the axles. Wheels are separate meshes, origin at the hub.
- Props: origin on the ground at the middle of the module. A module's length runs along z, and its
  front (what faces the track or the pit lane) points to +x.

## File
| Bytes | What |
|---|---|
| 4 | `TKM1` |
| 4 | length of the JSON header, uint32 little-endian |
| n | JSON header, UTF-8, padded with spaces so the binary part starts on a multiple of 4 |
| rest | binary part; offsets in the header count from its start |

Header:

    {"meshes": {"<name>": {"lods": [{
        "vertices": <byte offset>, "count": <vertices>, "indices": <byte offset>, "wide": false,
        "min": [x, y, z], "max": [x, y, z], "uvMin": [u, v], "uvMax": [u, v],
        "parts": [{"material": "<name>", "first": <first index>, "count": <indices>}]}],
      "length": <module length along z, props only>, "anchors": {"<name>": [x, y, z]}}},
     "materials": {"<name>": {...}}}

`lods` go from fine to coarse. `wide` means uint32 indices, else uint16. Triangles only.

Vertex, 24 bytes, little-endian:

| Offset | Type | What |
|---|---|---|
| 0 | 3 x uint16 | position, 0..65535 from `min` to `max` |
| 6 | uint16 | 0 |
| 8 | 4 x int8 | normal xyz / 127, w 0 |
| 12 | 4 x int8 | tangent xyz / 127, w = bitangent sign (+127 or -127) |
| 16 | 2 x uint16 | uv, 0..65535 from `uvMin` to `uvMax` (v = 0 is the top of the picture) |
| 20 | 4 x uint8 | rgb: tint in sRGB (white = no change); a: baked ambient occlusion (255 = open) |

Normal maps have green pointing up the picture (as Blender and OpenGL do):
bitangent = cross(normal, tangent) * w. Normals and tangents may be a little shorter than 1
(that stores their direction more finely), so normalise them.

Material (everything optional but `kind`; colours are sRGB 0..1):

    {"kind": "solid" | "paint" | "carbon" | "rubber" | "glass" | "cutout" | "light" | "decal" | "compound",
     "color": [r, g, b], "metal": 0..1, "rough": 0..1, "coat": 0..1,
     "albedo": "file.webp", "normal": "file.webp", "orm": "file.webp",   // occlusion, roughness, metal
     "mask": "file.webp",                                               // paint only
     "glow": 0..n, "repeat": [u, v], "doubleSided": false}

- `paint`: the team's colours. `mask` says which colour goes where: red = main, green = second,
  blue = accent, black = bare carbon.
- `decal`: a thin skin 2 to 4 mm over the body, one mesh part per place, with uv 0..1 over that place.
  The material name is the place: `decal:number_nose`, `decal:number_cover_l`, `decal:number_cover_r`,
  `decal:logo_nose`, `decal:logo_cover_l`, `decal:logo_cover_r`, `decal:logo_rearwing`,
  `decal:code_halo`. The page fills them from one atlas of numbers and logos.
- `compound`: the coloured ring and lettering on a tyre's side wall, tinted by the tyre compound.
- `cutout`: alpha tested at 0.5 (leaves, fences, crowds). `light`: ignores shading, colour times glow.

## Files and limits
`car.tkm` + `car_*.webp`, `world.tkm` + `world_*.webp`. Pictures are WebP, sides a power of two,
2048 at most. The page embeds everything (gzip, then base64) and must stay under 8 MB in total, so:

| | geometry, gzipped | pictures |
|---|---|---|
| car | 1.6 MB | 0.8 MB |
| world | 1.95 MB | 1.8 MB |

Car: LOD 0 about 60,000 triangles with its four wheels, LOD 1 about 9,000, LOD 2 about 1,000.

## Meshes the page looks for
Car (`car.tkm`): `body`, `wheel_front`, `wheel_rear` (the car's left side, outside to +x; the page
turns them round for the right). Anchors on `body`: `hub_fl`, `hub_fr`, `hub_rl`, `hub_rr`, `eye`
(the driver's eyes), `rain_light`, `tcam`.

Parts that move, in the finest level only (the coarser levels of `body` hold them in place):
- `upright_fl`, `upright_fr`: winglets and brake drums, origin at `hub_fl` / `hub_fr`, turned with the front wheels.
- `steering`: wheel and gloves, origin at anchor `steer`, turned about `steer_axis` (a unit vector).
- `forearm_l`, `forearm_r`: origin at anchor `elbow_l` / `elbow_r`. Anchor `wrist_l` / `wrist_r` is the wrist with
  the wheel straight; it turns with the wheel. Each frame the page points the forearm from the elbow at the turned
  wrist and stretches it along that line: matrix = F(now) * scale(1, 1, d / d0) * F(straight)^T, where
  F(w) has columns X, Y, Z with Z = unit(w - elbow), X = unit(cross((0, 1, 0), Z)), Y = cross(Z, X), and d, d0
  are the elbow-to-wrist lengths now and straight.

World (`world.tkm`); lengths are along z:

| Pit | | Circuit | |
|---|---|---|---|
| `garage` (one team's bay, 12 m, open doors, lit and furnished inside) | `garage_end` | `stand_a`, `stand_b` (grandstands with a crowd, 20 m) | `fence` (catch fence on a concrete wall, 4 m) |
| `pitwall` (4 m) | `pitstand` (a team's stand on the pit wall) | `armco` (4 m) | `tyrewall` (4 m) |
| `pitbox` (painted box and marks on the ground, 12 m) | `pitgantry` (the tyre gun boom over a box) | `gantry` (start lights, spans 20 m across) | `bridge` (advertising bridge, spans 24 m) |
| `pitlight` (lane exit light) | `pitsign` (speed limit sign) | `marshal` (marshal post) | `board_50`, `board_100`, `board_150` |
| `tyrerack` | `trolley` | `lightpole` | `screen` (big screen) |
| `crew_gun`, `crew_wheel`, `crew_jack`, `crew_stand`, `crew_kneel` | `tower` (race control, one per circuit) | `tree_a` .. `tree_f` (broadleaf and conifer), `bush` | `hoarding` (advertising board, 4 m, no real brands) |

Ground pictures, tiling: `world_asphalt`, `world_asphalt_pit`, `world_grass`, `world_gravel`,
`world_concrete`, each with `_n` for its normal map.

## Placing the world's props
Props are modelled straight in the file's space (x front, y up, z along). Walls go 1 to 2 m into
the ground, so nothing floats where a lane or a straight slopes.

| Mesh | Origin and direction |
|---|---|
| `garage`, `garage_end`, `tower`, `stand_*` | x = 0 is the front wall, the rest is behind it (-x). Bays stand side by side every 12 m, stands every 20 m; `garage_end` closes either end |
| `pitbox`, `pitgantry` | the origin is where the car's origin stops, nose to +z. The garage's front wall is at x = -4.4, the fast lane on the +x side |
| `pitwall`, `pitstand` | x = 0 is the wall's face towards the pit lane, +x points to the pit lane. The stand goes over a wall module, at the same origin |
| `fence`, `armco`, `tyrewall`, `hoarding` | x = 0 is the face towards the track |
| `gantry`, `bridge` | **across** the road: the road runs along +z, they span x, and the lights look at the cars that come (-z) |
| `board_*`, `pitsign`, `pitlight`, `screen`, `marshal`, `lightpole` | look to +x |
| `crew_*` | face +x. Anchors: `tool` (the wheel gun's nose), `wheel` (middle of the tyre in his arms), `jack` (where it lifts) |

Materials of the world, beyond the table above:
- `repeat: [a, b]` goes with uv in metres: multiply them (the ground pictures, `concrete`, `fence`).
- A `paint` material's own `rough`, `metal` and `coat` count: `suit` is cloth (rough 0.85, no coat).
- Only `paint` parts take the team's colours. `prop`, `inside`, `screen`, `lamp` keep their own.
- `inside` is kind `light`: the garage's lamps are baked into its tints, so it looks lit at any hour.
- `blend: true` (the fence's mesh): draw it blended after the rest, not alpha tested; wires are
  thinner than a pixel from 10 m. Without blending it just disappears far away.
- Lamps the page can switch: `start_1` .. `start_5` (gantry, left to right for the driver),
  `signal_red`, `signal_green` (over the box), `exit_red`, `exit_green` (lane exit), `flag`
  (marshal's light panel).

## The city and the desert
`f1sim/web_setting.py` says which circuits get these. Lengths along z, front (street side) to +x, x = 0 the front wall,
the rest behind it, 2 m into the ground. Every mesh has a last level cheap enough for hundreds in view (a building: under 60 triangles).

| Mesh | What |
|---|---|
| `old_a`, `old_b`, `old_c` | pale stone or rendered town houses, 5 to 8 floors, shutters, balconies, shops at the street; 16 to 24 m long |
| `flat_a`, `flat_b`, `flat_c` | modern blocks of flats and offices, 4 to 14 floors; 20 to 30 m long |
| `glass_a`, `glass_b`, `glass_c` | towers of glass, 80 to 180 m high, on a podium; 30 to 40 m long |
| `low_a`, `low_b` | one- and two-floor buildings: warehouse or villa, 16 to 24 m long |
| `resort_a`, `resort_b`, `resort_c` | Strip resort hotels, 72 m long, 52 to 60 m deep: a slab 100 to 140 m high (a curved, b Y-shaped, c straight with stepped ends) on a casino podium with a porte-cochere, a low theatre-like front on the street |
| `raintree` | Singapore's street tree: a short trunk, a flat umbrella crown about 16 m wide and 12 m high |
| `palm_a`, `palm_b`, `palm_c` | date palm, tall palm, young palm |
| `floodmast` | a tall mast with a bank of lamps that lean over the road, origin at its foot, road at +x |
| `streetlamp` | a street light, its arm over +x |
| `rock`, `scrub` | a low desert boulder, a dry bush |

A building's walls are material kind `facade`: `albedo` is a tiling picture of `cells: [across, up]` windows, `repeat`
goes with uv in metres, and its alpha says how much of a place is a window's glass (255) or wall (0). The page
decides by window (the whole part of uv * repeat * cells, and the building) which are lit at night. The walls take the
building's `tint`. Shop fronts and signs that shine at night are material `neon` (kind `light`): off by day.
`world_sand` with `world_sand_n` is the desert's ground picture.

What the models give (`tools/blender/world_city.py`, `world_desert.py`, `world_facade.py`):

- Facades: `facade_old` (Monaco render, shutters), `facade_stone` (Baku ashlar), `facade_flat` (flats), `facade_glass`
  (cool blue-grey curtain wall, thin mullions, white bands at the floors: `glass_a`, `glass_c`), `facade_fins` (warm glass
  behind vertical fins: `glass_b`, `flat_b`), `facade_shed` (ribbed steel). Windows are 1.35 to 1.6 m wide in cells of
  1.5 to 3.2 m, floors 3.0 to 3.5 m (`cells` and `repeat` give the exact sizes). Wall pixels have alpha 1 (of 255), not 0, because WebP throws away the
  colour of wholly clear pixels: read alpha < 0.5 as wall. Under the glass the picture is the glass by day (dark, the
  sky in its top, curtains, blinds); give it no tint. Every floor line is a whole number of tiles in v, and each wall's
  u starts at 0 at its left end (seen from outside), so window numbers repeat from wall to wall: add the wall's normal
  (or the building) when choosing which are lit. A face's vertex tint colours glass and wall alike (the gold and green towers).
- Shops: `neon` quads are the lit inside behind each shop window (`glass`, about 1 m in front) and the strip on each
  sign; their vertex tint is the colour (shops warm or cool white, signs coloured, a dim door). Also `neon` round the top of `glass_b`.
  `old_b` (Baku stone) has an arcade of round arches at the street instead of signs, a warm lit fanlight (`neon`) in each.
- `wash` (kind `facade`, `"wash": true`, picture `world_facade_wash.webp`, cells and repeat as any facade): the resorts'
  slab walls, pale with rows of windows. After dark its wall (alpha < 0.5) is lit by coloured floodlight in the placed
  building's `second` colour, strongest near the bottom and the top of the slab. Each resort has the anchor `top`:
  [0, y of the slab's highest roof, 0]; the slab's walls start at the podium's roof, 14 m up (`wash` starts there too).
- `band` (kind `light`, white, no picture): the resorts' LED bands up the slab's edges and round its top, the podium's
  fascia and the porte-cochere's edge, and wordless sign panels (stripes and arcs, no letters). The page shows them in
  the placed building's `accent` colour; their vertex tint is grey, a brightness only.
- Heights: `old_*` 18 to 28 m, `flat_a` 30 m, `flat_b` 51 m, `flat_c` 20 m, `glass_a` 150 m (crown 156, mast 170),
  `glass_b` 112 m in three steps, `glass_c` 180 m (spire 206), `low_a` 9 m, `low_b` 7 m behind a 2.6 m wall on the street,
  `resort_a` 128 m, `resort_b` 140 m, `resort_c` 104 m (exact sizes: each mesh's `min` and `max`).
  Each building has `length`; its front is at x = 0 but cornices, balconies, signs and awnings stand up to 1.8 m out (+x).
- `raintree`: origin at the foot; leaves `leaf` (the trees' cut-out sheet), trunk and limbs `prop`.
- `palm_*`, `scrub`, `rock`: origin at the foot, on the ground. Their leaves are material `frond` (cut-out, world_palm.webp);
  trunks `trunk`; balcony railings `railing` (cut-out); rocks `concrete`.
- `streetlamp` (9 m, arm 1.9 m over +x) and `floodmast` (26 m, a 3 x 5 bank of lamps 4.6 m over +x, 29 m up) light
  with material `lamp`. Anchors: `lamp` (the middle of the lamps) on both, `aim` (unit vector they shine along) on `floodmast`.

## The landmarks
One of each, placed by hand per circuit (`tools/blender/world_marks.py`). Metres, y up; "front" is +x unless said.
`length` is given for the modules that repeat along z. Levels: 0 near (up to 15,000 triangles for the biggest,
4,000 for a module), 1 middle, 2 far (a few hundred at most).

| Mesh | Circuit | Size | Origin and facing |
|---|---|---|---|
| `sphere` | Las Vegas | 157 m wide, 112 m high | the middle of its foot; a sphere of radius 78.5 m, its middle 33.5 m up |
| `lattice_tower` | Las Vegas | 165 m high, legs 62 m apart | the middle between its four legs |
| `bigwheel` | Las Vegas, Singapore | 165 m high, wheel 150 m across, 28 cabins | the ground under the axle; the wheel in the y-z plane (seen whole from ±x), axle 88 m up |
| `ferris` | Suzuka | 50 m high, wheel 44 m across, 24 cabins | the ground under the axle; wheel in the y-z plane; a small fairground round its foot, within 25 m |
| `three_towers` | Singapore | 194 m to the terrace's deck, 340 m long | the foot of the middle tower; towers at z = -90, 0, 90, the terrace from z = -125 to 215; front +x |
| `tunnel` | Monaco | module 10 m along z (z = -5 to 5), `length` 10 | the road's middle at road level; walls at x = ±6.8, 6 m clear, roof on top to 7.2 m, a building's edge on it at -x; open columns on the +x side |
| `tunnel_end` | Monaco | the portal: 15 m wide, 1.5 m deep | as `tunnel`; its face at z = 0 looks to +z, its body z = -1.5 to 0. Put it at the last module's end; turn it 180 degrees for the other end |
| `yacht_a`, `yacht_b`, `boat` | Monaco | 45, 25 and 9 m long | the waterline under the middle; bow to +z; the hull goes down to y = -3, -2 and -0.8 |
| `jetty` | Monaco | pontoon module 20 m along z, 3 m wide, `length` 20 | the waterline at its middle; deck 0.5 m up; x = -1.5 to 1.5 |
| `casino` | Monaco | 60 m long, 32 m deep, roof 22 m, twin towers 34 m | the front's middle at the ground; front +x at x = 0 |
| `oldwall` | Baku | module 8 m along z, 9 m high (merlons to 10.2), 3 m thick, `length` 8 | the front's middle at the ground; front +x at x = 0 |
| `oldwall_tower` | Baku | a round tower 10 m across, 12.5 m high, in the wall's line, `length` 8 | as `oldwall` |
| `maiden_tower` | Baku | 29 m high, 16.5 m across, its buttress to +x | the middle of its foot |
| `flame_tower` | Baku | 182 m high, about 46 m across at its widest | the middle of its foot; three stand together (the placement lane scales and turns them) |
| `marina_hotel` | Yas Marina | 200 m along z, 92 m across (x = -46 to 46), the grid shell to 60 m. Two hotel blocks: x = -36 to -13.5, z = -60 to 60, 36 m high; x = 13.5 to 34, z = -55 to 55, 32 m high. A two-floor bridge between them, z = 18 to 32, y = 9 to 16 | the road's middle at road level; the road runs through it along z at x = 0. Nothing is lower than 9 m within 12 m of x = 0; the shell's ends come down to the ground at x = ±14. Anchor `bridge`: the middle of the bridge's underside, (0, 9, 25) |
| `garden` | Monaco | 40 m along z, 30 m across (x = -15 to 15); all under 4 m | the middle at the ground; lawn beds in hedges, gravel paths, a small round pavilion in the middle. Anchors `palm_1` to `palm_4` at its corners, where the placement lane stands `palm_a` (low palms) |
| `pool` | Monaco | 60 m along z, 30 m across (x = -15 to 15); all under 5 m | the middle at the ground; the open-air pool (water 50 m by 18 m, 0.3 m below the deck) nearer +x, low stands along -x, small white buildings at both ends |

Materials:
- `sphere_skin`: kind `light`, `"sphere": true`, white, glow 1. Its uv is longitude (u, 0 to 1 once round, from +x
  towards +z) and latitude (v, 0 at the top to 1 at the ground). The light lane fills it with moving abstract colour.
- `lattice`: kind `cutout`, picture `world_lattice.webp` (one square iron truss panel, 3.5 m), `"floodlit": [1, 0.72, 0.32]`:
  after dark the light lane lights it in that colour (the tower's gold).
- `gridshell`: kind `cutout`, picture `world_grid.webp` (one diamond of steel round a pale glass panel), `"glows": true`: after dark the light lane
  lights it in the placed building's `accent` colour; by day white steel.
- `flame_skin`: kind `facade`, `"led": true`, the picture and cells of `facade_glass`, uv in metres as any facade: glass by
  day; after dark the light lane draws moving flames (or other colour) over it, the whole height (the mesh's max y).
- `facade_hotel`: kind `facade`, `"warm": true`, the picture and cells of `facade_glass`: Singapore's three towers; after dark
  the light lane lights most of their rooms warm, in blocks where the windows are too fine to see.
- `terrace_edge`: kind `light`, `"grow": [y, half]`: the three towers' terrace's lit edge, a strip round height y (m) and
  half as deep; the light lane keeps it a few pixels deep however far off. `terrace_under` (kind `light`, `"soffit": true`):
  the terrace's underside, washed with light after dark, a plain surface by day.
- `limestone`: kind `solid`, picture `world_ashlar.webp` (limestone courses, 4 m, pale warm cream: a tint near white gives pale cream), uv in metres;
  Baku's wall, towers and the Maiden Tower.
- Also used: `prop`, `concrete`, `glass`, `facade_*`, `neon` (the fairground, the casino's lamps), `band` (the big wheel's
  rim and a ring of lamps on each face of it, the terrace's lit edge on the three towers, the sphere's base), `lamp` (the tunnel's strip lights), `grass` and `gravel` (the garden's lawns, hedges and paths). Anchors: `hub` (the axle) on `bigwheel` and `ferris`, `bridge` on `marina_hotel`, `palm_1` to `palm_4` on `garden`.
