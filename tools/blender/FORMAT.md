# Model files (`.tkm`)

The track view's models are built in Blender by the scripts in this folder and saved in
`f1sim/assets/`. Running the simulator needs only Python; Blender is only for rebuilding models.

    blender --background --factory-startup --python tools/blender/car.py
    blender --background --factory-startup --python tools/blender/world.py

## Space
Metres. Right-handed: **x right, y up, z forward** (where a car's nose points). In Blender's own
axes that is (x, z, y) of a right-handed z-up scene mirrored back, so export with
`x = -bx, y = bz, z = by` for a model whose nose points to Blender's +Y, and check the winding
(counter-clockwise seen from outside) and that text is not mirrored.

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
| world | 1.4 MB | 1.8 MB |

Car: LOD 0 about 60,000 triangles with its four wheels, LOD 1 about 9,000, LOD 2 about 1,000.

## Meshes the page looks for
Car (`car.tkm`): `body`, `wheel_front`, `wheel_rear` (the right-hand side, outside to +x; the page
mirrors them for the left). Anchors on `body`: `hub_fl`, `hub_fr`, `hub_rl`, `hub_rr`, `eye`
(the driver's eyes), `rain_light`, `tcam`.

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
