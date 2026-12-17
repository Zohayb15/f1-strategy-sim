"""The 3D picture of the page's track view (f1sim.web_track), drawn with WebGL2.

Models and ground pictures come from ``f1sim/assets`` (``f1sim.assets`` packs them
into the page, ``tools/blender/FORMAT.md`` describes them); ``f1sim.web_world`` makes
the ground and says what stands where. Light is worked out in linear units: one sun
with a shadow map in two sizes, a sky that also shows in paint and glass, then a film
curve. The last step adds the blur of what rushes past and a little glow.

It needs WebGL2 and DecompressionStream; without them the page draws the map.
"""

from __future__ import annotations

from f1sim.web_world import WORLD_JS

# ---- shaders. LIGHT is shared by everything that is lit.
_HEAD = """#version 300 es
precision highp float; precision highp int; precision highp sampler2DShadow; precision highp samplerCube; precision highp sampler2DArray;
"""

_FRAME = _HEAD + """
layout(std140) uniform Frame { mat4 VP; mat4 S0; mat4 S1; vec4 eye; vec4 sun; vec4 sunC; vec4 air; vec4 lamp; vec4 roof; vec4 rain; };
"""

# After dark (lamp.w 1) the light that casts shadows (sun, sunC) is the floodlights straight above,
# as strong at each place as the light map says: lamp.xy is the map's corner, lamp.z 1 / its size.
_LIGHT = _FRAME + """
uniform samplerCube env, irr; uniform sampler2DShadow shade0, shade1; uniform sampler2D noise, lightMap, roofMap;
// Under a roof (a tunnel): the roof map (roof.xy its corner, roof.z 1 / its size, roof.w 1 where there is one)
// says how much is covered, the road's height there, and how near the open columns it is (daylight comes in
// there, soft). roofed, roofDay: under() at the place being lit, for lit()
float roofed = 0.0, roofDay = 0.0;
void under(vec3 P) {
  if (roof.w < 0.5) return;
  vec3 m = texture(roofMap, (P.xz - roof.xy) * roof.z).rgb;
  roofed = m.r * (1.0 - smoothstep(m.g + 6.6, m.g + 7.0, P.y)); roofDay = m.b;         // the roof's top, 7.2 m up, is out in the open
}
float flood(vec3 P) {                               // how much of the floodlights reaches P: 1 by day
  if (lamp.w < 0.5) return 1.0;
  vec2 m = texture(lightMap, (P.xz - lamp.xy) * lamp.z).rg;          // how lit, and the road's height there
  return m.r * exp2(-max(P.y - m.g - 6.0, 0.0) / 14.0);
}
float near9(sampler2DShadow m, vec3 p) {            // nine looks that cover a soft 5 x 5 patch
  float S = float(textureSize(m, 0).x); vec2 q = p.xy * S, b = floor(q + 0.5), f = q + 0.5 - b; b -= 0.5;
  vec3 wx = vec3(4.0 - 3.0 * f.x, 7.0, 1.0 + 3.0 * f.x), wy = vec3(4.0 - 3.0 * f.y, 7.0, 1.0 + 3.0 * f.y);
  vec3 ox = vec3((3.0 - 2.0 * f.x) / wx.x - 2.0, (3.0 + f.x) / 7.0, f.x / wx.z + 2.0), oy = vec3((3.0 - 2.0 * f.y) / wy.x - 2.0, (3.0 + f.y) / 7.0, f.y / wy.z + 2.0);
  float s = 0.0;
  s += wy.x * (wx.x * texture(m, vec3((b + vec2(ox.x, oy.x)) / S, p.z)) + wx.y * texture(m, vec3((b + vec2(ox.y, oy.x)) / S, p.z)) + wx.z * texture(m, vec3((b + vec2(ox.z, oy.x)) / S, p.z)));
  s += wy.y * (wx.x * texture(m, vec3((b + vec2(ox.x, oy.y)) / S, p.z)) + wx.y * texture(m, vec3((b + vec2(ox.y, oy.y)) / S, p.z)) + wx.z * texture(m, vec3((b + vec2(ox.z, oy.y)) / S, p.z)));
  s += wy.z * (wx.x * texture(m, vec3((b + vec2(ox.x, oy.z)) / S, p.z)) + wx.y * texture(m, vec3((b + vec2(ox.y, oy.z)) / S, p.z)) + wx.z * texture(m, vec3((b + vec2(ox.z, oy.z)) / S, p.z)));
  return s / 144.0;
}
float far4(sampler2DShadow m, vec3 p) {
  float S = float(textureSize(m, 0).x); vec2 q = p.xy * S, b = floor(q + 0.5), f = q + 0.5 - b; b -= 0.5;
  vec2 w0 = 3.0 - 2.0 * f, w1 = 1.0 + 2.0 * f, o0 = (2.0 - f) / w0 - 1.0, o1 = f / w1 + 1.0;
  return (w0.x * w0.y * texture(m, vec3((b + o0) / S, p.z)) + w1.x * w0.y * texture(m, vec3((b + vec2(o1.x, o0.y)) / S, p.z))
    + w0.x * w1.y * texture(m, vec3((b + vec2(o0.x, o1.y)) / S, p.z)) + w1.x * w1.y * texture(m, vec3((b + o1) / S, p.z))) / 16.0;
}
float sunlit(vec3 P, vec3 N) {
  if (eye.w < 0.5) return 1.0;
  if (lamp.w > 0.5) {                               // many lamps: soft shadows from the wide map, never quite dark
    vec3 b = (S1 * vec4(P + N * 0.2, 1.0)).xyz; vec2 e = abs(b.xy - 0.5); float m = max(e.x, e.y);
    return m > 0.495 ? 1.0 : mix(0.3 + 0.7 * far4(shade1, b), 1.0, smoothstep(0.44, 0.495, m));
  }
  float lean = 1.0 - max(dot(N, sun.xyz), 0.0);
  vec3 a = (S0 * vec4(P + N * (0.012 + 0.03 * lean), 1.0)).xyz;
  vec2 e = abs(a.xy - 0.5);
  if (max(e.x, e.y) < 0.49 && a.z < 1.0) return sunC.w > 0.5 ? far4(shade0, a) : near9(shade0, a);     // sunC.w: the cheap 4-tap kind
  vec3 b = (S1 * vec4(P + N * (0.1 + 0.2 * lean), 1.0)).xyz;
  e = abs(b.xy - 0.5); float m = max(e.x, e.y);
  return m > 0.495 ? 1.0 : mix(far4(shade1, b), 1.0, smoothstep(0.44, 0.495, m));
}
vec2 skyPart(float rough, float NV) {               // how much of the sky a surface mirrors (split-sum fit)
  vec4 r = rough * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
  float a = min(r.x * r.x, exp2(-9.28 * NV)) * r.x + r.y;
  return vec2(-1.04, 1.04) * a + r.zw;
}
float glint(float NH, float NL, float NV, float rough) {     // GGX times the shadowing of rough surfaces
  float a = rough * rough, a2 = a * a, d = NH * NH * (a2 - 1.0) + 1.0;
  return a2 / (d * d) * 0.5 / max(mix(2.0 * NL * NV, NL + NV, a), 1e-3);
}
// In the rain (rain: x how hard it rains, y how wet the road is, z how grey the sky, 0 to 1; all 0 when dry):
// the sky under cloud is flat and pale, lighter overhead, keeping a little of its clouds' shapes; d: the way
vec3 grey(vec3 c, vec3 d) {
  if (rain.z <= 0.0) return c;
  float h = clamp(d.y, -1.0, 1.0), l = clamp(dot(c, vec3(0.3, 0.6, 0.1)), 0.0, 1.5);
  vec3 g = mix(vec3(0.12, 0.125, 0.13), vec3(0.46, 0.49, 0.53) * (0.72 + 0.38 * max(h, 0.0)), smoothstep(-0.04, 0.04, h)) * (0.88 + 0.16 * l) * (lamp.w > 0.5 ? 0.13 : 1.0);   // after dark: a dark cloud
  return mix(c, g, rain.z);
}
vec3 sky(vec3 R, float rough) { return grey(textureLod(env, R, sqrt(rough) * 5.0).rgb, R); }
// surf: base colour, metal and roughness; coat: clear lacquer on top; ao: how open to the sky;
// s: how much of the sun (or the lamps above) reaches it; fl: flood(), for the lamps' light from the sides
vec3 lit(vec3 base, float metal, float rough, float coat, vec3 N, vec3 NC, vec3 E, float ao, float s, float wrap, float fl) {
  vec3 L = sun.xyz, H = normalize(E + L), F0 = mix(vec3(0.04), base, metal), diff = base * (1.0 - metal);
  float NV = clamp(abs(dot(N, E)), 0.02, 1.0), raw = dot(N, L), NL = max(raw, 0.0), NH = max(dot(N, H), 0.0), EH = max(dot(E, H), 0.0);
  vec3 F = F0 + (1.0 - F0) * pow(1.0 - EH, 5.0);
  vec3 c = (diff * max((raw + wrap) / (1.0 + wrap), 0.0) + F * min(glint(NH, NL, NV, rough), 60.0) * NL) * sunC.rgb * s;
  vec2 k = skyPart(rough, NV); float shut = clamp(pow(NV + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
  vec3 fill = grey(textureLod(irr, N, 0.0).rgb, N); fill = mix(fill, vec3(dot(fill, vec3(0.3, 0.6, 0.1))), 0.45);   // shade is cool, not navy
  // under a roof the sky's light mostly goes (the sun's goes by the shadow maps), and strip lamps above light it
  // (no sunlight at all under it: no hard patches between the columns, no hard shadows of the cars; only soft
  // daylight near the columns)
  float open = 1.0 - 0.93 * roofed * (1.0 - 0.5 * roofDay);
  c *= 1.0 - roofed;
  c += (diff * fill * 1.32 * ao + sky(reflect(-E, N), rough) * (F0 * k.x + k.y) * shut) * open;
  if (roofed > 0.0) c += diff * (vec3(1.0, 0.86, 0.66) * (0.45 + 0.55 * max(N.y, 0.0)) * 1.4 + sunC.rgb * 0.05 * roofDay) * (roofed * ao);
  if (lamp.w > 0.5) c += diff * sunC.rgb * (fl * ao * (0.2 + 0.1 * N.y));     // the masts all round light the sides too
  if (coat > 0.0) {
    float nv = clamp(abs(dot(NC, E)), 0.02, 1.0), f = (0.04 + 0.96 * pow(1.0 - nv, 5.0)) * coat, nl = max(dot(NC, L), 0.0);
    c = c * (1.0 - f) + (sky(reflect(-E, NC), 0.03) * open + vec3(0.5, 0.45, 0.37) * roofed) * f * mix(0.3, 1.0, ao) + sunC.rgb * s * (1.0 - roofed) * (0.04 + 0.96 * pow(1.0 - EH, 5.0)) * coat * min(glint(max(dot(NC, H), 0.0), nl, nv, 0.14), 40.0) * nl;
  }
  return c;
}
vec3 hazed(vec3 c, vec3 P) {
  vec3 d = P - eye.xyz; float l = length(d); d /= l;
  float f = 1.0 - exp(-pow(l * air.x, 1.25));
  vec3 w = normalize(vec3(d.x, 0.05 + max(d.y, 0.0), d.z));
  return mix(c, grey(textureLod(env, w, 2.5).rgb, w) * vec3(0.92, 0.97, 1.0), f);
}
vec3 film(vec3 c) {                                 // a film curve with a soft shoulder, then sRGB
  c *= air.y;
  c = mat3(0.842, 0.0423, 0.0424, 0.0784, 0.878, 0.0784, 0.0792, 0.0792, 0.879) * c;
  c = clamp((log2(max(c, 1e-6)) + 12.47393) / 16.5, 0.0, 1.0);
  vec3 x2 = c * c, x4 = x2 * x2;
  c = 15.5 * x4 * x2 - 40.14 * x4 * c + 31.96 * x4 - 6.868 * x2 * c + 0.4298 * x2 + 0.1191 * c - 0.00232;
  float g = dot(c, vec3(0.2126, 0.7152, 0.0722));
  c = pow(max(c, 0.0), vec3(1.4)) * 1.1; g = pow(max(g, 0.0), 1.4) * 1.1;           // a little more contrast and colour
  c = g + 1.25 * (c - g);
  c = mat3(1.19687900512, -0.0528968517, -0.0529716355, -0.0980208811, 1.15190312, -0.0980434501, -0.0990297441, -0.0989611768, 1.15107367) * c;
  return clamp(c, 0.0, 1.0);
}
"""

# cars and scenery: one shader, with a copy for cut-outs (leaves, fences)
_THING_VS = _FRAME + """
layout(location = 0) in vec3 aP; layout(location = 1) in vec4 aN; layout(location = 2) in vec4 aT; layout(location = 3) in vec2 aUV; layout(location = 4) in vec4 aC;
layout(location = 5) in vec4 m0; layout(location = 6) in vec4 m1; layout(location = 7) in vec4 m2;
layout(location = 8) in vec4 c0; layout(location = 9) in vec4 c1; layout(location = 10) in vec4 c2; layout(location = 11) in vec4 c3;
uniform vec3 pMin, pSize; uniform vec4 uvBox; uniform vec2 repeat; uniform mat4 press;
uniform int kind; uniform vec4 cell; uniform float pix;      // pix: metres a pixel covers, a metre away
out vec3 W, N, Q; out vec4 T, C; out vec2 uv; flat out vec4 A0, A1, A2, A3; flat out vec2 B;
void main() {
  vec4 p = vec4(pMin + aP * pSize, 1.0); Q = p.xyz; W = vec3(dot(m0, p), dot(m1, p), dot(m2, p)); B = vec2(m0.w, m2.w);
  uv = (uvBox.xy + aUV * uvBox.zw) * repeat;
#ifdef CAST
  gl_Position = press * vec4(W, 1.0);
#else
  // a lit strip that should never be thinner than some three pixels (cell.x 1: its middle at y cell.y, half
  // its depth cell.z): from far off it grows up and down from its middle line, as its glow would
  if (kind == 6 && cell.x > 0.5 && cell.x < 1.5) W.y += sign(Q.y - cell.y) * max(0.0, 1.5 * pix * distance(eye.xyz, W) - cell.z);
  N = vec3(dot(m0.xyz, aN.xyz), dot(m1.xyz, aN.xyz), dot(m2.xyz, aN.xyz)); T = vec4(dot(m0.xyz, aT.xyz), dot(m1.xyz, aT.xyz), dot(m2.xyz, aT.xyz), aT.w);
  C = vec4(pow(aC.rgb, vec3(2.2)), aC.a);
  A0 = vec4(pow(c0.rgb, vec3(2.2)), c0.a); A1 = vec4(pow(c1.rgb, vec3(2.2)), c1.a); A2 = vec4(pow(c2.rgb, vec3(2.2)), c2.a); A3 = vec4(pow(c3.rgb, vec3(2.2)), c3.a);
  gl_Position = VP * vec4(W, 1.0);
#endif
}
"""

# a city's own light in its windows after dark. g (the setting's glow): 0 as before, warm and cool;
# 1 cool white with some warm; 2 warm white, a rare coloured one (the colour is the resorts'); 3 warm only
# (and fewer of them lit)
_ROOMS = """
vec3 room(float h, float g) {                       // a lit window, h (0..1) picking among the city's colours
  if (g > 2.5) return mix(vec3(1.0, 0.58, 0.26), vec3(1.0, 0.74, 0.45), step(0.5, h));
  if (g > 1.5) return h < 0.94 ? mix(vec3(1.0, 0.8, 0.56), vec3(1.0, 0.7, 0.42), step(0.5, h)) : h < 0.97 ? vec3(1.0, 0.3, 0.62) : vec3(0.3, 0.72, 1.0);
  if (g > 0.5) return mix(vec3(0.8, 0.9, 1.0), vec3(1.0, 0.72, 0.42), step(0.72, h));
  return mix(vec3(1.0, 0.62, 0.3), vec3(0.62, 0.78, 1.0), step(0.65, h));
}
vec3 rooms(float g) {                               // their average, for where windows are finer than the dots
  return g > 2.5 ? vec3(0.95, 0.63, 0.34) : g > 1.5 ? vec3(0.98, 0.74, 0.5) : g > 0.5 ? vec3(0.86, 0.85, 0.84) : vec3(0.85, 0.72, 0.56);
}
float lights(float g) { return g > 2.5 ? 0.35 : g > 0.5 && g < 1.5 ? 1.2 : 1.0; }   // how many are lit, against before
"""

_THING_FS = _LIGHT + _ROOMS + """
in vec3 W, N, Q; in vec4 T, C; in vec2 uv; flat in vec4 A0, A1, A2, A3; flat in vec2 B;
uniform int kind; uniform vec4 base, pbr, has, cell; uniform float still, shifts, thin, slab, town;   // pbr: metal, rough, coat, glow; has: albedo, normal, orm, mask; town: the glow (_ROOMS)
// cell for a facade: windows across and up, 1 for a wash (coloured light on its walls after dark); for a light: w 2 for
// a band, in the building's accent colour, 3 for the sphere's skin. A facade's w: 1 for a skin of LEDs.
// A cut-out's yzw: the colour it is floodlit in after dark, or y -1 to glow in the accent colour. slab: the height of a resort's roof (its anchor top)
uniform sampler2D albedo, normals, orm, mask, decals;
out vec4 color;
// kinds: 0 solid, 1 paint, 2 carbon, 3 rubber, 4 glass, 5 cut-out, 6 light, 7 decal, 8 tyre compound, 9 facade
// the sphere's skin (q: longitude 0..1 round, latitude 0 at the top to 1 at the ground; t: the page's clock):
// six abstract pictures, each in a few related colours, that change into each other slowly
vec3 picture(float k, vec2 q, float t) {
  if (k < 0.5) {                                    // light through deep blue water
    vec2 p = vec2(q.x * 4.0, q.y * 2.0);
    float a = texture(noise, p * 0.5 + t * vec2(0.008, 0.004)).r, b = texture(noise, p * 0.65 - t * vec2(0.005, 0.009)).g;
    float line = 1.0 - smoothstep(0.0, 0.05, abs(a - b));
    return mix(vec3(0.02, 0.2, 0.42), vec3(0.0, 0.03, 0.14), q.y) + vec3(0.35, 0.75, 1.0) * line * (0.9 - 0.5 * q.y);
  }
  if (k < 1.5) {                                    // a field of points drifting round it, on deep violet
    vec2 g = vec2((q.x + t * 0.003) * 64.0, q.y * 32.0), id = vec2(mod(floor(g.x), 64.0), floor(g.y)), f = fract(g) - 0.5;
    vec4 h = texture(noise, (id + 0.5) / 64.0);
    float d = length(f - (h.rg - 0.5) * 0.6), on = step(0.45, h.b) * (0.5 + 0.5 * sin(t * (0.6 + h.a) + h.r * 30.0));
    return vec3(0.03, 0.01, 0.07) + mix(vec3(1.0, 0.8, 0.45), vec3(0.85, 0.9, 1.0), h.a) * (1.0 - smoothstep(0.08, 0.26, d)) * (0.4 + 0.6 * on) * 1.4;
  }
  if (k < 2.5) {                                    // ribbons of magenta, violet and deep blue, flowing
    float v = q.y * 5.0 + 0.6 * sin(6.2832 * q.x * 2.0 + t * 0.2) + 0.3 * sin(6.2832 * q.x * 5.0 - t * 0.13), w = fract(v), n = floor(v);
    vec3 c = mod(n, 3.0) < 0.5 ? vec3(0.85, 0.1, 0.55) : mod(n, 3.0) < 1.5 ? vec3(0.45, 0.12, 0.85) : vec3(0.1, 0.2, 0.75);
    return c * smoothstep(0.0, 0.08, w) * smoothstep(1.0, 0.9, w) * (0.6 + 0.4 * sin(6.2832 * w));
  }
  if (k > 4.5) {                                    // a slow spiral of amber and deep red, winding down from the top
    float a = fract(q.x * 3.0 + q.y * 4.0 - t * 0.05), band = smoothstep(0.0, 0.1, a) * smoothstep(0.55, 0.42, a);
    return mix(vec3(0.3, 0.03, 0.02), vec3(0.9, 0.42, 0.08), band) * (1.0 - 0.45 * q.y);
  }
  if (k > 3.5) {                                    // rings of teal spreading slowly down from the top, as on still water
    float r = fract(q.y * 9.0 - t * 0.12), ring = smoothstep(0.0, 0.15, r) * smoothstep(0.5, 0.2, r);
    return mix(vec3(0.0, 0.04, 0.1), vec3(0.1, 0.85, 0.75), ring * (1.0 - 0.6 * q.y)) + vec3(0.0, 0.05, 0.08) * (1.0 - q.y);
  }
  // a planet turning slowly: blue seas, ochre and green land, white cloud
  float lon = q.x + t * 0.004, n = texture(noise, vec2(lon * 2.0, q.y * 1.2)).r * 0.6 + texture(noise, vec2(lon * 5.0, q.y * 3.0)).g * 0.4;
  vec3 c = mix(vec3(0.02, 0.1, 0.32), mix(vec3(0.42, 0.3, 0.12), vec3(0.14, 0.32, 0.12), texture(noise, vec2(lon * 3.0, q.y * 2.0)).b), smoothstep(0.52, 0.56, n));
  return mix(c, vec3(0.75), smoothstep(0.58, 0.72, texture(noise, vec2((q.x + t * 0.007) * 3.0, q.y * 2.5)).a) * 0.8);
}
vec3 skin(vec2 q, float t) {                        // each picture held 6 s, then 3 s to change: some three while it is in sight
  float k = t / 9.0, i = floor(k);
  return mix(picture(mod(i, 6.0), q, t), picture(mod(i + 1.0, 6.0), q, t), smoothstep(0.667, 1.0, k - i));
}
float dice(vec2 q, vec2 k) {                        // a steady random number for a window q of the building at k
  uvec2 u = uvec2(ivec2(floor(q)) + 50000) * uvec2(1664525u, 22695477u) + uvec2(ivec2(floor(k)) + 50000) * uvec2(2654435761u, 40503u);
  u.x ^= u.y >> 13u; u.x *= 2246822519u; u.x ^= u.x >> 16u; u.x *= 3266489917u; u.x ^= u.x >> 15u;
  return float(u.x >> 8u) / 16777216.0;
}
void main() {
  vec3 E = normalize(eye.xyz - W), n = normalize(N), b = base.rgb * C.rgb; float far = distance(eye.xyz, W), ao = C.a, metal = pbr.x, rough = pbr.y, coat = pbr.z, alpha = 1.0, pane = 0.0;
  // the pit's booms and box lights thin out to nothing near the camera (air.z metres), so a chase
  // camera arriving at the box or leaving it never looks through them
  if (thin > 0.5 && far < air.z && fract(52.98 * fract(dot(gl_FragCoord.xy, vec2(0.06711, 0.00584)))) > smoothstep(air.z * 0.4, air.z, far)) discard;
#ifdef CUT
  vec4 t = texture(albedo, uv); b *= t.rgb * A0.rgb; b = mix(vec3(dot(b, vec3(0.3, 0.6, 0.1))), b, 0.9) * 0.66;
  vec2 size = vec2(textureSize(albedo, 0)), dx = dFdx(uv) * size, dy = dFdy(uv) * size;
  float mip = max(0.0, 0.5 * log2(max(dot(dx, dx), dot(dy, dy))));
  float a = t.a * (1.0 + 0.22 * mip); alpha = clamp((a - 0.5) / max(fwidth(a), 0.02) + 0.5, 0.0, 1.0);
  if (cell.x > 0.5) alpha = t.a;                    // blended instead: wires thinner than a pixel
  if (alpha < 0.02) discard;
#else
  if (kind == 7) {
    float car = floor(A3.a * 255.0 + 0.5), size = car > 63.5 ? 2.0 : 1.0; vec2 block = size > 1.5 ? vec2((car - 64.0) * 2.0, 8.0) : vec2(mod(car, 4.0), floor(mod(car, 32.0) / 4.0));
    vec4 d = texture(decals, (block + (cell.xy + clamp(uv, 0.01, 0.99) * cell.zw) * size) / vec2(4.0, 10.0), -0.5);
    if (d.a < 0.01) discard;
    b = pow(d.rgb / max(d.a, 0.01), vec3(2.2)); alpha = d.a; coat = 0.7; rough = 0.4;
  } else if (has.x > 0.5) { vec4 t = texture(albedo, uv); b *= t.rgb; pane = t.a; }
#endif
  // props have a tint of their own; a car's A0 is its paint, and so is a team part's (its accent's alpha is 0):
  // those keep their plain parts and lamps untinted
  vec3 tint = mix(vec3(1.0), A0.rgb, still * step(0.5, A2.a));
  // the steering wheel's shift lights (15 in a row, 6.8 mm apart): the first "shifts" of them glow
  float on = shifts < 0.0 ? 1.0 : step(floor((-Q.x + 0.0476) / 0.0068 + 0.5) + 0.5, shifts) * 0.97 + 0.03;
  if (kind == 6 && pbr.w >= 0.0) { color = vec4(film(hazed((cell.w > 2.5 ? skin(uv, air.w) : b * (cell.w > 1.5 ? A2.rgb : tint)) * max(pbr.w, 0.02) * on, W)), still); return; }
  if (kind == 6 && cell.w > 2.5) { b = vec3(0.6, 0.6, 0.58); rough = 0.55; }      // the sphere by day: off-white panels
  else if (kind == 6 && cell.x < 1.5) { b *= 0.3; rough = 0.25; }  // a lamp switched off by the hour: a pale lens (a lit underside, cell.x 2: as it is)
  if (has.z > 0.5) { vec3 o = texture(orm, uv).rgb; ao *= o.r; rough *= o.g; metal *= o.b; }
  if (!gl_FrontFacing && kind != 5) n = -n;
  vec3 nc = n;
  if (has.y > 0.5) {
    vec3 t = normalize(T.xyz - n * dot(n, T.xyz)), m = texture(normals, uv).xyz * 2.0 - 1.0;
    m.xy *= 1.0 - smoothstep(30.0, 90.0, far); n = normalize(t * m.x + cross(n, t) * (T.w < 0.0 ? -1.0 : 1.0) * m.y + n * max(m.z, 0.1));
  }
  if (kind == 0) {                                  // white sheets and walls are never quite white, and weathered
    b *= tint; float l = dot(b, vec3(0.3, 0.6, 0.1));
    b *= mix(1.0, mix(1.0, 0.56, smoothstep(0.3, 0.85, l)) * (0.8 + 0.4 * texture(noise, (W.xz + W.y) / 17.0).r), still);
  }
  else if (kind == 1) {
    vec3 m = has.w > 0.5 ? texture(mask, uv).rgb : vec3(1.0, 0.0, 0.0); float bare = clamp(1.0 - m.r - m.g - m.b, 0.0, 1.0);
    vec3 flake = texture(noise, Q.xz * 9.0 + Q.y * 5.0).rgb - 0.5; float close = 1.0 - smoothstep(3.0, 12.0, far);
    vec3 paint = A0.rgb * m.r + A1.rgb * m.g + A2.rgb * m.b;          // as on television: strong colours a touch less loud
    paint = mix(vec3(dot(paint, vec3(0.3, 0.6, 0.1))), paint, 0.9) * 0.88;
    b *= paint + vec3(0.022) * bare;
    n = normalize(n + flake * 0.05 * close * (1.0 - bare)); metal *= 1.0 - bare; coat *= mix(1.0, 0.55, bare);
  } else if (kind == 2) {
    vec2 q = (abs(n.y) > 0.6 ? Q.xz : abs(n.x) > 0.6 ? Q.zy : Q.xy) * 160.0; float w = abs(sin((q.x + q.y) * 1.5708)) * 0.5 + 0.5 * abs(sin((q.x - q.y) * 1.5708));
    b *= mix(1.0, 0.6 + 0.8 * w, 1.0 - smoothstep(1.5, 5.0, far * fwidth(q.x) * 2.0 + fwidth(q.x) * 4.0));
  } else if (kind == 3) { b = (max(b, vec3(0.02)) + 0.008) * (0.85 + 0.3 * texture(noise, Q.yz * 1.7 + Q.x).r); }
  else if (kind == 8) b *= mix(vec3(1.0), A3.rgb, has.x > 0.5 ? texture(albedo, uv).a : 1.0);     // the picture's alpha: where the compound's colour goes
  vec3 shine = vec3(0.0);
  if (kind == 9) {                                  // a building: tinted walls, and windows whose glass mirrors the sky
    // (the picture's alpha is 1 / 255 on walls, 1 on glass; the glass keeps the picture's own colour)
    vec3 wall = b * tint; b = mix(wall, b, pane); metal = mix(metal, 0.5, pane); rough = mix(rough, 0.1, pane); coat = max(coat, 0.7 * pane);
    if (lamp.w > 0.5) {
      // after dark a share of the windows is lit, chosen by window and building; warm and cool; where
      // windows are finer than a few dots, only their average (no shimmer)
      // window numbers start again on each wall, so the wall's facing is part of the choice
      vec2 w = uv * cell.xy, k = B + floor(normalize(N).xz * 4.0 + 0.5) * 61.0; float share = (0.18 + 0.4 * dice(vec2(7.0), B)) * lights(town), r = dice(w, k), hue = dice(w + 0.5, k + 3.0);
      vec3 one = room(hue, town) * (0.5 + 0.7 * dice(w + 0.25, k + 9.0));
      float even = smoothstep(0.15, 0.5, length(fwidth(w)));
      shine = mix(one * step(r, share), rooms(town) * share * 0.6, even) * pane * 0.9;
      // a cool white city (Singapore): some of its towers' tops lit in colour, a few metres under the roof
      if (town > 0.5 && town < 1.5 && slab > 60.0 && dice(vec2(3.0), B) < 0.4) {
        float d = dice(vec2(5.0), B); vec3 crown = d < 0.3 ? vec3(0.2, 0.75, 1.0) : d < 0.55 ? vec3(0.95, 0.3, 0.8) : d < 0.8 ? vec3(0.4, 1.0, 0.6) : vec3(1.0, 0.75, 0.3);
        shine += crown * smoothstep(slab - 9.0, slab - 4.0, Q.y) * (1.0 - smoothstep(slab - 0.8, slab, Q.y)) * 1.1;
      }
      if (cell.w > 1.5) {                           // a hotel's towers (cell.w 2): most rooms lit, warm, bright enough to read from far off
        // rooms two windows wide and a floor high, lit or dark; where they would be finer than some 2.5 pixels,
        // rooms of twice the size, and so on, each size faded into the next (no shimmer, no jump while moving)
        float most = 0.66 + 0.14 * dice(vec2(7.0), B);
        vec2 L = log2(max(vec2(2.0, 1.0), fwidth(w) * vec2(2.5, 2.0))), L0 = floor(L), f = L - L0; vec3 lit = vec3(0.0);
        for (int i = 0; i < 4; i++) {
          vec2 e = vec2(float(i & 1), float(i >> 1)), s = exp2(L0 + e), c = floor(w / s);
          float d = dice(c, k + s * 3.0);                // lit, a few behind curtains, the rest dark
          lit += (mix(1.0 - f.x, f.x, e.x) * mix(1.0 - f.y, f.y, e.y)) * mix(vec3(1.0, 0.55, 0.22), vec3(1.0, 0.74, 0.42), step(0.5, dice(c + 0.5, k + s * 5.0)))
               * (0.6 + 0.8 * dice(c + 0.25, k + s * 9.0)) * (d < most ? 1.0 : d < most + 0.1 ? 0.25 : 0.04);
        }
        shine = mix(lit, vec3(1.0, 0.64, 0.32) * most, smoothstep(3.0, 5.0, max(L.x - 1.0, L.y))) * pane * 2.0; b *= 1.0 - 0.6 * pane; coat *= 0.4;
      }
      else if (cell.w > 0.5) {                      // LEDs over the whole skin (cell.w 1): flames rising up it, the page's clock moving them
        float h = clamp(Q.y / max(slab, 1.0), 0.0, 1.0), a = atan(Q.z, Q.x) / 6.2832;
        float f1 = texture(noise, vec2(a * 4.0, h * 0.9 - air.w * 0.07)).r, f2 = texture(noise, vec2(a * 9.0 + 0.3, h * 2.0 - air.w * 0.16)).g;
        float fire = smoothstep(0.5, 0.95, (f1 * 0.7 + f2 * 0.5) * 1.2 - h * 0.5 + 0.1);
        shine = mix(vec3(0.8, 0.1, 0.01), vec3(1.0, 0.6, 0.12), fire * fire) * (0.12 + 1.2 * fire);
      }
      // a resort's slab: its walls washed in the building's second colour, strongest at its foot (the podium's
      // roof, 14 m up) and under its top
      if (cell.z > 0.5) shine += wall * A1.rgb * (1.0 - pane) * (0.3 + 2.4 * max(exp(-max(Q.y - 14.0, 0.0) / 16.0), exp(-max(slab - Q.y, 0.0) / 12.0)));
    }
  }
  // after dark: an iron lattice floodlit in its colour (cell.yzw), stronger low down; a grid shell (cell.y -1)
  // glowing in the building's accent colour
  if (kind == 5 && lamp.w > 0.5 && cell.y != 0.0)
    shine += cell.y < 0.0 ? A2.rgb * (0.35 + 0.5 * dot(b, vec3(0.3, 0.6, 0.1))) : max(b, vec3(0.2)) * cell.yzw * (0.6 + 1.4 * exp(-Q.y / 50.0));
  if (kind == 1 || kind == 2) {
    // a car's front wing, low at the nose, is dull bare carbon: painted, or shining with the road, it reads as a gap
    float low = (1.0 - still) * (1.0 - smoothstep(0.17, 0.21, Q.y)) * smoothstep(2.45, 2.6, Q.z);
    b = mix(b, vec3(0.022, 0.022, 0.025), low); coat *= 1.0 - 0.85 * low; metal *= 1.0 - low; rough = mix(rough, 0.7, low); ao *= 1.0 - 0.8 * low;
  }
  // shine that is finer than a pixel is spread out, so edges do not sparkle
  vec3 dn = fwidth(n); rough = clamp(sqrt(rough * rough + min(0.25, 0.35 * dot(dn, dn))), 0.06, 1.0);
  float s = sunlit(W, normalize(N) * (gl_FrontFacing ? 1.0 : -1.0)) * smoothstep(0.05, 0.4, ao), fl = flood(W);
  under(W);
  vec3 c = lit(b, metal, rough, coat, n, nc, E, ao, s * fl, kind == 5 ? 0.2 : 0.0, fl);
#ifdef CUT
  c += b * sunC.rgb * s * 0.3 * pow(max(dot(-E, sun.xyz), 0.0), 3.0);      // light through leaves
#endif
  c += b * pbr.w * (kind == 0 ? 1.0 : 0.0) + shine;
  if (kind == 4) { float f = 0.04 + 0.96 * pow(1.0 - clamp(abs(dot(n, E)), 0.0, 1.0), 5.0); alpha = mix(base.a, 1.0, f); }
  // in the rain a car (still 0) is hazed as if nearer than it is, so that its colours still read through the rain
  color = vec4(film(hazed(c, still < 0.5 && rain.x > 0.0 ? mix(W, eye.xyz, 0.6 * rain.x) : W)), kind == 4 || kind == 7 || kind == 5 ? alpha : still);
}
"""

_CAST_FS = """#version 300 es
precision mediump float; in vec2 uv; uniform sampler2D albedo; out vec4 color;
void main() {
#ifdef CUT
  if (texture(albedo, uv).a < 0.45) discard;
#endif
  color = vec4(1.0); }
"""

_GROUND_VS = _FRAME + """
layout(location = 0) in vec3 aP; layout(location = 1) in vec3 aN; layout(location = 2) in vec4 aR; layout(location = 3) in vec3 aW; layout(location = 4) in vec3 aX;
uniform mat4 press; out vec3 W, N; out vec4 R; out vec3 K, X;
void main() { W = aP; N = aN; R = aR; K = aW; X = aX;
#ifdef CAST
  gl_Position = press * vec4(aP, 1.0);
#else
  gl_Position = VP * vec4(aP, 1.0);
#endif
}
"""

# R: metres right of the road's middle and along it, the same for the pit lane.
# K: gravel, tarmac, concrete beside the road. X: braking, kerb, paint.
_GROUND_FS = _LIGHT + """
in vec3 W, N; in vec4 R; in vec3 K, X; uniform sampler2DArray ground, groundN; uniform float still, tiles[6]; uniform vec4 pit, edge, look, sand; out vec4 color;
vec4 rough4 = vec4(0.0); vec3 tilt = vec3(0.0); vec3 sum = vec3(0.0); float total = 0.0, shine = 0.0;
vec2 P, PX, PY; float fade, far;
void layer(float id, float size, float w, vec3 tone, float rough, float bump) {      // one kind of ground, with weight w
  if (w < 0.004) return;
  vec2 q = P / size, qx = PX / size, qy = PY / size;
  vec3 a = textureGrad(ground, vec3(q, id), qx, qy).rgb, m = textureGrad(groundN, vec3(q, id), qx, qy).xyz * 2.0 - 1.0;
  // the same picture much larger, turned: hides that it repeats
  vec2 q2 = mat2(0.8, 0.6, -0.6, 0.8) * q * 0.137; vec3 b = textureGrad(ground, vec3(q2, id), qx * 0.137, qy * 0.137).rgb, mid = textureLod(ground, vec3(0.5, 0.5, id), 12.0).rgb;
  a *= mix(vec3(1.0), b / max(mid, 0.001), 0.55); a = mix(a, mid, 0.25 * fade);
  sum += a * tone * w; tilt += vec3(m.x, 0.0, -m.y) * bump * w; shine += rough * w; total += w;
}
float band(float x, float a, float b) { float e = max(fwidth(x), 0.004) * 0.75; return smoothstep(a - e, a + e, x) * (1.0 - smoothstep(b - e, b + e, x)); }
// Water (K.z 2): small waves that the wind moves (air.w: the page's clock), mirroring the sky and the city
// (the environment picture) more and more towards the horizon; deep blue-green below. After dark it is
// black but for the lamps and windows, which its waves draw out into long streaks.
vec3 water(vec3 E, float far, float s) {           // s: sunlit(), as the ground has it
  float t = air.w, calm = smoothstep(30.0, 400.0, far); vec2 q = W.xz;
  // the noise repeats every unit: each layer turned its own way, the whole bent by a slow, large one and
  // its waves stronger and weaker by patches, so that no tiling shows from far off
  vec4 big = texture(noise, q / 173.0); q += (texture(noise, q / 61.0 + big.ba).rg - 0.5) * 22.0;
  vec2 g = texture(noise, mat2(0.8, 0.6, -0.6, 0.8) * q / 23.0 + t * vec2(0.012, 0.007)).rg - 0.5;
  g += (texture(noise, mat2(0.28, -0.96, 0.96, 0.28) * q / 7.3 + t * vec2(-0.021, 0.026)).gb - 0.5) * 0.8;
  g += (texture(noise, mat2(-0.6, 0.8, -0.8, -0.6) * q / 2.1 + t * vec2(0.06, -0.045)).ba - 0.5) * 0.5 * (1.0 - calm);
  g *= 0.55 + 0.9 * big.r;
  // the waves tilt it more towards and away from the eye than across, more so after dark: what it mirrors is
  // drawn out into long streaks towards the eye, broken by the waves
  // (less so seen from high above, where the waves would only scatter specks)
  float night = lamp.w, graze = night * (1.0 - smoothstep(0.3, 0.8, E.y)); vec2 v = normalize(E.xz + vec2(1e-4, 0.0)), across = vec2(-v.y, v.x);
  g = v * dot(g, v) * (1.0 + 1.2 * graze) + across * dot(g, across) * (1.0 - 0.75 * night);
  vec3 n = normalize(vec3(g.x, 3.2 + 6.0 * calm, g.y));
  // (by day it mirrors a little of the sky even seen from above, as calm water does)
  float NV = clamp(dot(n, E), 0.02, 1.0), F = mix(0.1, 0.03, night) + 0.7 * pow(1.0 - NV, 5.0);
  vec3 r = reflect(-E, n); r.y = abs(r.y) + 0.004;
  vec3 mirror = sky(r, mix(0.03, 0.3, night)) * vec3(0.82, 0.93, 0.96), deep, glare = vec3(0.0); float fl;
  if (night < 0.5) {                                // a soft, pale smear of the town round the shore
    mirror = mix(mirror, sky(normalize(vec3(r.x, r.y * 0.3, r.z)), 0.35), 0.3);
    deep = textureLod(irr, vec3(0.0, 1.0, 0.0), 0.0).rgb * vec3(0.05, 0.14, 0.15);
  } else {                                          // dark navy; the streaks of light broken into pieces
    // far off, where the pieces are finer than the eye sees, a whole mirror of the glow over the horizon
    float bits = smoothstep(0.38, 0.64, texture(noise, mat2(0.96, 0.28, -0.28, 0.96) * q / vec2(9.0, 3.0) + t * vec2(0.01, -0.03)).g * 0.65 + texture(noise, mat2(0.6, -0.8, 0.8, 0.6) * q / 31.0).b * 0.35 + 0.1 * big.g - 0.05);
    mirror *= mix(vec3(0.6, 0.75, 1.0) * (0.25 + 1.5 * bits), vec3(0.8, 0.86, 1.0), calm) / (1.0 + 0.5 * dot(mirror, vec3(0.3, 0.6, 0.1)));
    fl = flood(W); deep = vec3(0.005, 0.011, 0.034) + sunC.rgb * fl * vec3(0.002, 0.004, 0.008);
    glare = sunC.rgb * fl * (0.25 + 1.5 * bits) * vec3(0.02, 0.019, 0.017);       // the floodlights' sheen, broken by the waves
  }
  vec3 c = mix(deep, mirror, F) + glare;
  if (lamp.w < 0.5) {                               // the sun's glitter
    vec3 L = sun.xyz, H = normalize(E + L); float NL = max(dot(n, L), 0.0);
    c += sunC.rgb * s * F * min(glint(max(dot(n, H), 0.0), NL, NV, 0.12), 40.0) * NL;
  }
  return c;
}
void main() {
  vec3 E = normalize(eye.xyz - W), n = normalize(N);
  bool wall = K.z > 0.01 && abs(n.y) < 0.5;        // the side of a bridge or a retaining wall: its picture runs along it and up
  P = wall ? vec2(R.y, W.y) : W.xz; PX = dFdx(P); PY = dFdy(P); far = distance(eye.xyz, W); fade = smoothstep(40.0, 300.0, far);
  vec4 big = texture(noise, P / 97.0), mid = texture(noise, P / 11.3), fine = texture(noise, P / 1.9);
  float u = R.x, v = R.y, p = R.z, au = abs(u), ap = abs(p), rag = (mid.r - 0.5) * 0.5 + (fine.r - 0.5) * 0.35;
  // what is paved: the road, the pit lane (wider on the garages' side along them: pit = side, from, to,
  // how much), and the thin wedge between them
  float grow = pit.w * smoothstep(pit.y - 30.0, pit.y, R.w) * (1.0 - smoothstep(pit.z, pit.z + 30.0, R.w)) * step(0.0, p * pit.x), apw = ap - grow;
  float road = 1.0 - smoothstep(6.5, 6.5 + max(fwidth(u), 0.01), au);
  float gap = max(au - 6.5, 0.0) + max(apw - 4.8, 0.0), lane = (1.0 - smoothstep(-0.03, 0.05, min(apw - 4.8, gap - 2.4) + rag * 0.12)) * (1.0 - road);
  // where the lane ends its numbers jump to "far away" within one triangle: that is no lane
  lane *= step(length(vec2(dFdx(p), dFdy(p))), 2.5 * max(length(PX), length(PY)));
  float kerb = X.y > 0.02 ? band(au, 6.5, 6.5 + 1.45 * min(1.0, X.y * 1.02)) : 0.0;
  float grass = 1.0 - road - lane;
  float gravel = smoothstep(0.35, 0.65, K.x + rag * 0.7) * grass, tar = smoothstep(0.42, 0.58, K.y + rag * 0.25) * grass, stone = clamp(K.z, 0.0, 1.0) * grass;
  grass = max(0.0, grass - gravel - tar - stone);
  float off = au - 6.5, dust = 0.0, green = grass;
  if (look.y > 0.5) {
    // the desert (look.y 1): paved run-off a few metres past the kerbs, then sand; never green.
    // The city (2): pavements and tarmac to the walls, now and then a patch of green
    float paved = grass * (1.0 - smoothstep(look.y > 1.5 ? 7.0 : 8.0, look.y > 1.5 ? 8.0 : 11.0 + 4.0 * mid.r, off));
    if (look.y < 1.5) { tar += paved; dust = grass - paved; }
    else {                                          // pavement along the road, then streets and squares
      // the little green there is: lawns in straight-edged beds, on some squares of a 34 m grid
      vec2 bed = P / 34.0, inner = abs(fract(bed) - 0.5); float soft = 0.004 + length(fwidth(bed));
      float park = step(0.7, textureLod(noise, (floor(bed) + 0.5) / 19.0, 0.0).g) * (1.0 - smoothstep(0.3, 0.3 + soft, inner.x)) * (1.0 - smoothstep(0.22, 0.22 + soft, inner.y)) * smoothstep(30.0, 31.0, off);
      // and a park's lawn (gravel below 0: f1sim.web_world's parks)
      green = (grass - paved) * max(park, clamp(-K.x, 0.0, 1.0)); stone += paved; tar += grass - paved - green;
    }
    grass = look.y < 1.5 ? 0.0 : green;
  }
  float macro = 0.72 + 0.56 * big.r, wear = clamp(1.0 - ap / 3.4, 0.0, 1.0), driven = 0.0;
  layer(0.0, tiles[0], road, vec3(0.60, 0.645, 0.71), 0.82, 0.5);
  layer(1.0, tiles[1], lane, vec3(0.8, 0.845, 0.91), 0.84, 0.5);
  layer(0.0, tiles[0], tar, vec3(0.84, 0.89, 0.97), 0.88, 0.5);
  // grass: mown in soft bands along the road, dry and thin in patches, bare earth where cars run wide
  float mown = 1.0 - smoothstep(8.0, 22.0, off), cut = 0.5 + 0.5 * clamp(sin(off * 0.79) * 1.4, -1.0, 1.0);
  float dry = smoothstep(0.3, 0.85, texture(noise, P / 41.0).g * 0.65 + big.b * 0.35 + 0.08 * (fine.r - 0.5)), bare = (1.0 - smoothstep(0.3, 1.5 + 1.6 * mid.r, off)) * smoothstep(0.35, 0.6, mid.g * 0.6 + fine.b * 0.4);
  vec3 turf = vec3(macro * mix(1.12, 0.9, big.g), macro, macro * 0.92) * mix(1.0, mix(0.9, 1.1, cut), mown);
  turf *= mix(vec3(1.0), vec3(1.6, 1.18, 1.05), 0.6 * dry); turf *= mix(vec3(1.0), vec3(1.9, 1.15, 1.3), 0.6 * bare);
  // further out the fields: only broad, soft swells of lighter and darker grass at two sizes, about a tenth
  // either way, straight from where it is (no edges, no patches)
  float swell = (texture(noise, P / 330.0).r - 0.5) * 0.6 + (texture(noise, mat2(0.8, 0.6, -0.6, 0.8) * P / 115.0 + 0.31).g - 0.5) * 0.4;
  vec3 field = vec3(1.03, 1.0, 0.92) * (0.98 + 0.22 * swell);
  turf = mix(turf, field, 1.0 - mown);
  layer(2.0, tiles[2], grass, turf * 0.92, 0.95, 0.9);
  layer(3.0, tiles[3], gravel, vec3(0.95 + 0.12 * mid.g), 0.95, 1.0);
  layer(4.0, tiles[4], stone, vec3(0.9), 0.85, 0.5);
  // sand: its own picture, or else the gravel's, warmer; in long low ripples and broad swells
  layer(sand.x, tiles[5], dust, sand.yzw * (0.9 + 0.2 * swell + 0.12 * (fine.g - 0.5)), 0.95, 0.7);
  vec3 a = sum / max(total, 0.01); float rough = shine / max(total, 0.01); vec3 bump = tilt / max(total, 0.01);
  if (road > 0.01) {
    // rubber: a dark, slightly polished band where the cars drive, more in corners and braking zones
    float drift = (texture(noise, vec2(v / 420.0, 0.31)).r - 0.5) * 1.6, w = (u - drift) / 2.5, line = exp(-w * w), busy = 0.5 + 0.5 * texture(noise, vec2(v / 160.0, u / 40.0)).g;
    float streak = texture(noise, vec2(v / 45.0, u * 0.9)).r * 0.6 + texture(noise, vec2(v / 13.0, u * 2.3)).g * 0.4;
    float rubber = line * (0.85 + 0.35 * X.x) * busy + line * 0.5 * (streak - 0.5); driven = line * road;
    // two black lines where somebody locked up
    float marks = 0.0;
    for (int i = 0; i < 3; i++) {
      float f = float(i), where = texture(noise, vec2(v / 300.0 + f * 0.37, 0.77 - f * 0.2)).b * 5.0 - 2.5, d = abs(abs(u - where) - 0.78);
      marks += (1.0 - smoothstep(0.1, 0.17, d)) * smoothstep(0.5, 0.62, texture(noise, vec2(v / 210.0 + f * 0.71, f * 0.23)).g);
    }
    marks = min(marks, 1.0) * smoothstep(0.12, 0.5, X.x) * (0.45 + 0.5 * streak);
    float dirt = smoothstep(2.6, 6.2, au) * (0.5 + 0.5 * mid.g);
    a = mix(a, a * vec3(0.4, 0.4, 0.42), clamp(rubber + marks * 0.75, 0.0, 0.95) * road); a *= 1.0 + 0.3 * dirt * road;
    rough = mix(rough, 0.56, clamp(rubber, 0.0, 1.0) * road); bump *= 1.0 - 0.5 * clamp(rubber, 0.0, 1.0);
    float seam = band(abs(u - 0.15 - 0.2 * (big.b - 0.5)), -1.0, 0.02) * (0.4 + 0.6 * mid.b); a *= 1.0 - 0.3 * seam * road;
  }
  // under floodlights the tarmac is nearly as bright as by day, as on TV (the cars' paint keeps its colour)
  if (lamp.w > 0.5) a *= 1.0 + 2.2 * clamp(road + lane + tar, 0.0, 1.0);
  // paint: the road's edges (open at the pit lane), the lane's edges, the line and the grid
  // (the edge line stays where the lane runs beside the road, edge: lane metres from, to, from, to)
  float keep = ap < 30.0 && ((R.w > edge.x && R.w < edge.y) || (R.w > edge.z && R.w < edge.w)) ? 1.0 : 0.0;
  float chip = smoothstep(0.1, 0.42, fine.g * 0.6 + mid.g * 0.5), white = band(au, 6.28, 6.46) * max(smoothstep(4.3, 4.9, ap), keep) * step(0.5, road + 0.5);
  white = max(white, band(apw, 4.45, 4.6) * smoothstep(6.6, 6.9, au) * step(ap, 20.0) * lane);
  white = max(white, X.z) * mix(0.55, 1.0, chip);
  vec3 ink = vec3(0.74, 0.74, 0.72);
  if (X.z > 0.97) { vec2 q = floor(vec2(u, v < 100.0 ? v + 0.5 : v) / 0.5); ink = mod(q.x + q.y, 2.0) < 0.5 ? vec3(0.74) : vec3(0.03); }
  a = mix(a, ink, white * 0.93); rough = mix(rough, 0.6, white);
  if (kerb > 0.0) {
    float red = step(0.5, fract(v / 3.2)), saw = fract(v / 0.42), e = fwidth(v / 3.2); red = e > 0.5 ? 0.5 : red;
    vec3 k = mix(vec3(0.72, 0.71, 0.68), vec3(0.52, 0.035, 0.03), red); float worn = smoothstep(0.25, 0.6, mid.b * 0.6 + fine.b * 0.5);
    k = mix(k * 0.55 + 0.03, k, worn); k *= mix(1.0, 0.45, (1.0 - smoothstep(6.5, 7.0, au)) * (0.5 + 0.5 * mid.r));
    float tooth = 1.0 - smoothstep(0.25, 0.9, fwidth(v / 0.42)); k *= 1.0 - 0.3 * tooth * smoothstep(0.75, 1.0, saw);
    a = mix(a, k, kerb); rough = mix(rough, 0.62, kerb); bump = mix(bump, vec3(0.0), kerb);
    float det = PX.x * PY.y - PX.y * PY.x, vx = dFdx(v), vy = dFdy(v); vec2 on = vec2(PY.y * vx - PX.y * vy, PX.x * vy - PY.x * vx) / (abs(det) < 1e-9 ? 1e-9 : det);
    n = normalize(n - kerb * tooth * vec3(on.x, 0.0, on.y) / max(length(on), 0.01) * (saw < 0.8 ? 0.12 : -0.5));
  }
  if (wall) {                            // cast panels 6 m by 3 m, rain marks down from the top
    vec2 j = abs(fract(vec2(v / 6.0, W.y / 3.0)) - 0.5), w = fwidth(vec2(v / 6.0, W.y / 3.0));
    a *= 1.0 - 0.45 * clamp(max(smoothstep(0.492 - w.x, 0.498, j.x) * 0.05 / max(w.x, 0.05), smoothstep(0.485 - w.y, 0.495, j.y) * 0.1 / max(w.y, 0.1)), 0.0, 1.0);
    a *= 0.78 + 0.3 * texture(noise, vec2(v / 23.0, W.y / 160.0)).g + 0.1 * (texture(noise, vec2(v / 5.0, W.y / 60.0)).b - 0.5); bump = vec3(0.0);
  }
  bump *= 1.0 - smoothstep(25.0, 120.0, far);
  n = normalize(n + vec3(bump.x, 0.0, bump.z) * 0.8);
  rough = clamp(rough + 0.1 * fade, 0.3, 1.0);
  // a wet road (rain.y): darker, and smooth enough to mirror; water standing at the edges and in low places,
  // the line the cars drive drying first as the road dries; grass and gravel only darker. mirror: how much of
  // what stands above the last step mirrors on it (the scene's alpha carries it there)
  float mirror = 0.0;
  if (rain.y > 0.0 && K.z < 1.5) {
    float paved = clamp(road + lane + tar + stone + kerb, 0.0, 1.0), w = rain.y * (1.0 - 0.85 * driven * smoothstep(0.9, 0.35, rain.y));
    float pool = smoothstep(0.6, 0.85, big.g * 0.5 + mid.b * 0.3 + fine.g * 0.08 + 0.4 * smoothstep(4.6, 6.4, au) * road + 0.25 * lane) * smoothstep(0.4, 0.85, rain.y) * paved;
    a *= mix(1.0, 0.52, w * paved) * mix(1.0, 0.8, w * (1.0 - paved));
    rough = mix(rough, 0.16 - 0.1 * pool, w * paved); rough = mix(rough, rough * 0.8, w * (1.0 - paved));
    n = normalize(mix(n, normalize(N), (0.6 + 0.4 * pool) * w * paved));
    mirror = w * paved * (0.55 + 0.45 * pool);
  }
  // after dark: the pools under the lamps stronger on the ground, and the light all round from the lamps too
  float s = sunlit(W, normalize(N)), fl = flood(W); fl *= sqrt(fl); float ao = lamp.w > 0.5 ? 0.3 + 0.7 * min(fl, 1.0) : 1.0;
  under(W);
  vec3 c = lit(a, 0.0, rough, 0.0, n, n, E, ao, s * fl, 0.0, fl);
  if (K.z > 1.5) c = water(E, far, s);      // (sunlit() a second time makes the shader too big for some cards)
  float NV = clamp(dot(normalize(N), E), 0.0, 1.0);
  color = vec4(film(hazed(c, W)), still - (mirror > 0.0 ? 0.45 * clamp(mirror * (0.08 + 0.92 * pow(1.0 - NV, 4.0)) * (1.0 - smoothstep(150.0, 400.0, far)), 0.0, 1.0) : 0.0));
}
"""

_FULL_VS = """#version 300 es
out vec2 at; void main() { at = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0); gl_Position = vec4(at, DEEP, 1.0); }
"""

_HEAVEN = _ROOMS + """
const float PI = 3.14159265;
float hash(vec2 p) { p = fract(p * vec2(0.1031, 0.1173)); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x); }
float soft(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0); return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
float fbm(vec2 p) { float s = 0.0, a = 0.5; for (int i = 0; i < 7; i++) { s += a * soft(p); p = mat2(1.6, 1.2, -1.2, 1.6) * p + 3.1; a *= 0.5; } return s; }
vec3 clear(vec3 d, vec3 S) {                        // the sky without clouds
  float h = max(d.y, 0.0), c = max(dot(d, S), 0.0);
  vec3 z = mix(vec3(0.62, 0.74, 0.88), vec3(0.085, 0.21, 0.50), pow(1.0 - exp(-h * 3.4), 0.85));
  z = mix(z, vec3(0.86, 0.87, 0.86), 0.55 * exp(-h * 16.0));
  return z + vec3(1.0, 0.86, 0.66) * (0.10 * pow(c, 5.0) + 0.28 * pow(c, 60.0) + 1.2 * pow(c, 900.0));
}
// look: x the hour (0 day, 1 dusk, 2 night), y the land (0 country, 1 desert, 2 city), z how tall the city stands,
// w its glow (_ROOMS)
uniform vec4 look;
vec3 dark(vec3 d, vec3 S) {                         // the sky after sunset: dusk's afterglow, or night with a glow of lamps low down
  float h = max(d.y, 0.0), toward = clamp(0.5 + 0.5 * dot(normalize(d.xz + vec2(1e-5)), normalize(S.xz)), 0.0, 1.0), low = exp(-h * 9.0);
  if (look.x < 1.5) {
    vec3 z = mix(vec3(0.09, 0.14, 0.3), vec3(0.012, 0.032, 0.11), pow(1.0 - exp(-h * 3.0), 0.8));
    vec3 rim = mix(vec3(0.2, 0.2, 0.3), vec3(1.3, 0.52, 0.16), pow(toward, 3.0));
    return mix(z, rim, low * mix(0.4, 1.0, pow(toward, 2.0)));
  }
  // night: deep navy, and low over a city an orange glow of its lamps
  vec3 glow = look.y > 1.5 ? vec3(0.1, 0.045, 0.014) : vec3(0.045, 0.03, 0.018);
  return mix(vec3(0.003, 0.0055, 0.016), vec3(0.007, 0.011, 0.028), exp(-h * 4.0)) + glow * exp(-h * 11.0);
}
// a skyline round the horizon at x (0..1 round it): the height of its roofs, and which building
vec2 skyline(float x, float n, float o) {
  float j = floor(x * n), r = hash(vec2(j, 11.0 + o)), r2 = hash(vec2(j, 23.0 + o));
  float many = smoothstep(0.25, 0.75, soft(vec2(x * 9.0, o)));                     // the city is thicker in some directions
  // a low city stands lower, with gaps between its blocks
  float gap = step(hash(vec2(j, 41.0 + o)), 0.6 * (1.0 - look.z) * (1.0 - 0.5 * many));
  float top = (0.0025 + 0.002 * look.z + 0.003 * r * (0.4 + 0.6 * look.z) + look.z * 0.03 * pow(r2, 3.0) * many) * mix(0.6, 1.0, many) * (1.0 - gap);
  return vec2(top, j);
}
"""

# the sky as one wide picture: round the horizon across, the square root of the height up
_SKY_FS = _HEAD + _HEAVEN + """
in vec2 at; out vec4 color; uniform vec3 S;
float dice(ivec3 q) {                               // a random number for each point of a grid
  uvec3 u = uvec3(q) * 1664525u + 1013904223u; u.x += u.y * u.z; u.y += u.z * u.x; u.z += u.x * u.y; u ^= u >> 16u; u.x += u.y * u.z;
  return float(u.x >> 8u) / 16777216.0;
}
float lump(vec3 p) {
  ivec3 i = ivec3(floor(p)); vec3 f = fract(p); f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  return mix(mix(mix(dice(i), dice(i + ivec3(1, 0, 0)), f.x), mix(dice(i + ivec3(0, 1, 0)), dice(i + ivec3(1, 1, 0)), f.x), f.y),
    mix(mix(dice(i + ivec3(0, 0, 1)), dice(i + ivec3(1, 0, 1)), f.x), mix(dice(i + ivec3(0, 1, 1)), dice(i + ivec3(1, 1, 1)), f.x), f.y), f.z);
}
float heap(vec3 p) {                                // heaps of cloud: rounded lumps on lumps
  float s = 0.0, a = 0.5; p += 0.5 * vec3(lump(p * 1.7), 0.0, lump(p * 1.7 + 40.0));
  for (int i = 0; i < 7; i++) { float n = lump(p); s += a * (i < 2 ? n : 1.0 - abs(2.0 * n - 1.0)); p = mat3(0.0, 1.66, 1.24, -1.66, 0.74, -0.99, -1.24, -0.99, 1.33) * p + 7.3; a *= 0.47; }
  return s;
}
float cloud(vec3 d) {
  vec3 p = vec3(d.x, d.y * 2.5, d.z) * 3.4 + 50.0; float where = fbm(d.xz * 2.2 / (0.55 + d.y) + 11.0);
  return heap(p) - mix(0.66, 0.40, smoothstep(0.3, 0.66, where)) - 0.35 * smoothstep(0.35, 0.9, d.y);
}
void main() {
  float t = (at.x * 0.5 + 0.5) * 2.0 * PI, v = at.y * 0.5 + 0.5, y = v * v * 1.02 - 0.02, r = sqrt(max(0.0, 1.0 - y * y));
  vec3 d = vec3(r * cos(t), y, r * sin(t)), c = look.x < 0.5 ? clear(d, S) : dark(d, S);
  if (look.y == 1.0 && look.x < 0.5) c = mix(c, vec3(0.78, 0.78, 0.74), 0.4 * exp(-max(y, 0.0) * 5.0));      // desert air: pale and dusty low down
  if (y > 0.0 && look.x < 1.5) {
    vec2 q = d.xz / (d.y + 0.16) * 0.9;
    float f = cloud(d), thick = smoothstep(0.0, 0.12, f), lit = clamp(0.55 + (f - cloud(normalize(d + normalize(S + vec3(0.0, 0.8, 0.0)) * 0.045))) * 4.5, 0.0, 1.0);
    float streaks = smoothstep(0.45, 0.95, fbm(q * vec2(0.35, 1.5) + 21.0)) * 0.3;
    vec3 k = mix(vec3(0.46, 0.53, 0.64), vec3(1.5, 1.44, 1.34), lit * (1.0 - 0.35 * smoothstep(0.05, 0.4, f) * (1.0 - lit)));
    float low = smoothstep(0.02, 0.2, y);
    if (look.x > 0.5) {                             // dusk: thin clouds, lit from under by the sun that has gone
      float toward = clamp(0.5 + 0.5 * dot(normalize(d.xz + vec2(1e-5)), normalize(S.xz)), 0.0, 1.0);
      k = mix(vec3(0.04, 0.05, 0.1), vec3(1.0, 0.42, 0.2) * (0.4 + 0.6 * lit), pow(toward, 3.0) * (1.0 - 0.6 * smoothstep(0.0, 0.5, y)));
      c = mix(c, k, thick * smoothstep(0.004, 0.06, y) * 0.6); thick = 0.0; streaks = 0.0;
    }
    if (look.y == 1.0) { thick *= 0.4; streaks *= 0.5; }                    // the desert's sky is clearer
    c = mix(c, vec3(0.95, 0.96, 0.98), streaks * low); c = mix(c, mix(vec3(0.84, 0.87, 0.9), k, 0.35 + 0.65 * low), thick * smoothstep(0.004, 0.06, y) * 0.95);
  }
  // far hills, in two ranges: green hills, low sand hills, or a skyline
  float night = look.x / 2.0, dim = look.x < 0.5 ? 1.0 : look.x < 1.5 ? 0.12 : 0.012;
  if (look.y == 2.0) {
    for (int i = 0; i < 2; i++) {
      float o = float(i), a = t / (2.0 * PI), n = o > 0.5 ? 240.0 : 520.0; vec2 b = skyline(a, n, o);
      if (y < b.x) {
        vec3 wall = mix(vec3(0.5, 0.56, 0.64), vec3(0.4, 0.45, 0.52), o) * mix(1.0, 0.85, hash(vec2(b.y, 5.0 + o)));
        c = wall * dim;
        if (look.x > 0.5) {                     // windows: lit ones here and there, warm and cool
          vec2 q = vec2(a * n * 7.0, y * 900.0), f = fract(q), id = floor(q);
          float on = step(hash(id + o * 31.0), 0.3 * lights(look.w)) * step(0.2, f.x) * step(f.x, 0.75) * step(0.25, f.y) * step(f.y, 0.7) * step(y, b.x - 0.0012);
          c += on * room(hash(id.yx + 3.0), look.w) * (0.15 + 0.25 * hash(id + 9.0)) * (look.x > 1.5 ? 1.0 : 0.5);
        }
      }
    }
  } else
  for (int i = 0; i < 2; i++) {
    float o = float(i), a = t / (2.0 * PI), wide = 0.0, amp = 0.5, f = 7.0 + 5.0 * o;
    for (int k = 0; k < 6; k++) { float x = a * f, j = floor(x), m = x - j; m = m * m * (3.0 - 2.0 * m); wide += amp * mix(hash(vec2(j, o * 7.0 + float(k))), hash(vec2(j + 1.5 > f ? 0.0 : j + 1.0, o * 7.0 + float(k))), m); f *= 2.0; amp *= 0.5; }
    float seam = smoothstep(0.0, 0.01, a) * smoothstep(1.0, 0.99, a);         // no step where the circle closes
    wide = wide * wide * 1.6 + 0.0175 + seam * (0.02 * (soft(vec2(a * 900.0, o)) - 0.5) + 0.015 * (soft(vec2(a * 2300.0, o)) - 0.5));
    float top = mix(0.040, 0.020, o) * wide + 0.002;
    vec3 far = mix(vec3(0.50, 0.61, 0.73), vec3(0.27, 0.35, 0.36), o);
    if (look.y == 1.0) { top = top * 0.4 + 0.001; far = mix(vec3(0.72, 0.68, 0.62), vec3(0.62, 0.53, 0.42), o); }
    if (look.x > 0.5) far *= dim;
    c = mix(c, far, smoothstep(top + 0.0012, top - 0.0012, y));
  }
  if (look.y == 1.0 && look.z > 0.0) {             // a desert town's towers, far off and low over the sand, all in one direction
    float a = t / (2.0 * PI), j = floor(a * 900.0), arc = exp(-pow((fract(a + 0.38) - 0.5) * 12.0, 2.0));
    float top = arc * (0.003 + look.z * 0.032 * pow(hash(vec2(j, 51.0)), 1.5)) * step(0.3, hash(vec2(j, 53.0)));
    if (y < top) {
      c = mix(c, vec3(0.52, 0.54, 0.57) * mix(0.8, 1.0, hash(vec2(j, 5.0))), 0.55) * (look.x > 0.5 ? dim : 1.0);
      if (look.x > 0.5) {
        vec2 q = vec2(a * 900.0 * 5.0, y * 1400.0), f = fract(q), id = floor(q);
        c += step(hash(id + 61.0), 0.45 * lights(look.w)) * step(0.25, f.x) * step(f.x, 0.75) * step(0.3, f.y) * step(f.y, 0.7) * step(y, top - 0.0008) * room(hash(id.yx + 5.0), look.w) * 0.5;
      }
    }
  }
  if (y < 0.0) c = look.y == 0.0 && look.x == 0.0 ? vec3(0.24, 0.31, 0.27) : (look.y == 1.0 ? vec3(0.5, 0.42, 0.32) : vec3(0.25, 0.26, 0.27)) * dim;
  color = vec4(c, 1.0);
}
"""

# what shines on things: the sky above, the ground below; rougher and rougher in the smaller levels
_ENV_FS = _HEAD + _HEAVEN + """
in vec2 at; out vec4 color; uniform sampler2D skyMap; uniform int face; uniform float rough; uniform samplerCube env; uniform vec3 S;
vec3 way(vec2 p) {
  if (face == 0) return vec3(1.0, -p.y, -p.x); if (face == 1) return vec3(-1.0, -p.y, p.x); if (face == 2) return vec3(p.x, 1.0, p.y);
  if (face == 3) return vec3(p.x, -1.0, -p.y); if (face == 4) return vec3(p.x, -p.y, 1.0); return vec3(-p.x, -p.y, -1.0);
}
vec3 first(vec3 d) {
  vec3 ground = mix(vec3(0.15, 0.155, 0.16), vec3(0.17, 0.2, 0.13), smoothstep(-0.5, -0.05, d.y));
  float t = atan(d.z, d.x) / (2.0 * PI); vec3 s = textureLod(skyMap, vec2(t < 0.0 ? t + 1.0 : t, sqrt((max(d.y, 0.0) + 0.02) / 1.02)), 0.0).rgb;
  float a = t * 40.0, trees = 0.05 + 0.07 * soft(vec2(a, 1.0)) + 0.03 * soft(vec2(a * 5.0, 4.0));      // a dark edge of trees and stands
  if (look.x + look.y == 0.0) {
    s = mix(vec3(0.07, 0.09, 0.065), s, smoothstep(trees - 0.01, trees + 0.015, d.y));
    return mix(ground, s, smoothstep(-0.012, 0.012, d.y));
  }
  // elsewhere: low dunes, or the buildings near by, and the ground as the hour lights it
  float dim = look.x < 0.5 ? 1.0 : look.x < 1.5 ? 0.15 : 0.03;
  vec3 edge = vec3(0.07, 0.09, 0.065);
  if (look.y == 1.0) { trees = 0.012 + 0.02 * soft(vec2(a * 0.5, 1.0)); edge = vec3(0.42, 0.36, 0.28); ground = vec3(0.36, 0.31, 0.25); }
  if (look.y == 2.0) {
    float j = floor(t * 160.0); trees = 0.06 + 0.12 * hash(vec2(j, 2.0)) * (0.5 + look.z); edge = vec3(0.2, 0.21, 0.23) * (0.7 + 0.6 * hash(vec2(j, 4.0)));
    ground = vec3(0.17, 0.17, 0.175);
    if (look.x > 0.5) {                             // lit windows
      vec2 q = vec2(t * 160.0 * 6.0, d.y * 140.0), id = floor(q), f = fract(q);
      edge += step(hash(id), 0.3 * lights(look.w)) * step(0.25, f.x) * step(f.x, 0.75) * step(0.3, f.y) * step(f.y, 0.75) * room(hash(id.yx), look.w) * 0.25 / dim;
    }
  }
  s = mix(edge * dim, s, smoothstep(trees - 0.004, trees + 0.006, d.y));
  ground *= look.x < 0.5 ? 1.0 : 0.2;
  if (look.x > 0.5) {                               // the floodlights round the track: bright spots for paint and glass to mirror
    for (int i = 0; i < 3; i++) {                   // far masts low down, near ones higher up
      float o = float(i), k = t * (60.0 - 18.0 * o) + 0.37 * o, m = fract(k) - 0.5, e = d.y - (0.06 + 0.12 * o + 0.06 * hash(vec2(floor(k), 7.0 + o)));
      s += vec3(1.0, 0.98, 0.95) * (64.0 - 16.0 * o) * exp(-m * m * (700.0 - 200.0 * o) - e * e * (60000.0 - 25000.0 * o)) * step(0.35, hash(vec2(floor(k), 9.0 + o)));
    }
  }
  return mix(ground, s, smoothstep(-0.012, 0.012, d.y));
}
void main() {
  vec3 N = normalize(way(at));
  if (rough < 0.0) { color = vec4(first(N), 1.0); return; }
  vec3 up = abs(N.y) > 0.9 ? vec3(1, 0, 0) : vec3(0, 1, 0), X = normalize(cross(up, N)), Y = cross(N, X), sum = vec3(0.0); float w = 0.0;
  const int COUNT = 96;
  for (int i = 0; i < COUNT; i++) {
    float a = (float(i) + 0.5) / float(COUNT), b = float(i) * 2.399963, c, s;
    if (rough > 1.5) { c = sqrt(1.0 - a); s = sqrt(a); vec3 L = normalize(X * s * cos(b) + Y * s * sin(b) + N * c); sum += textureLod(env, L, 4.0).rgb; w += 1.0; continue; }
    float r = rough * rough; c = sqrt((1.0 - a) / (1.0 + (r * r - 1.0) * a)); s = sqrt(1.0 - c * c);
    vec3 H = X * s * cos(b) + Y * s * sin(b) + N * c, L = 2.0 * dot(N, H) * H - N; float NL = dot(N, L);
    if (NL > 0.0) { sum += textureLod(env, L, clamp(rough * 6.0, 0.0, 5.0)).rgb * NL; w += NL; }
  }
  color = vec4(sum / max(w, 0.001), 1.0);
}
"""

_BACK_FS = _LIGHT + """
in vec2 at; out vec4 color; uniform sampler2D skyMap; uniform mat4 undo;
void main() {
  vec4 a = undo * vec4(at, 1.0, 1.0); vec3 d = normalize(a.xyz / a.w - eye.xyz); float t = atan(d.z, d.x) / 6.2831853;
  vec3 c = textureLod(skyMap, vec2(t < 0.0 ? t + 1.0 : t, sqrt((clamp(d.y, -0.02, 1.0) + 0.02) / 1.02)), 0.0).rgb;
  if (lamp.w < 0.5) c += vec3(40.0, 34.0, 26.0) * smoothstep(0.99990, 0.99996, dot(d, sun.xyz)) * (1.0 - rain.z);
  if (rain.z > 0.0) c = mix(c, grey(c, d), smoothstep(-0.01, 0.03, d.y) * 0.7 + 0.3);         // the far hills fade into it too
  color = vec4(film(c), 1.0);
}
"""

# a soft dark patch under each car, drawn from tkUnder's picture
_UNDER_VS = _FRAME + """
layout(location = 0) in vec2 aP; layout(location = 5) in vec4 m0; layout(location = 6) in vec4 m1; layout(location = 7) in vec4 m2; uniform vec2 size; out vec2 uv;
void main() { vec4 p = vec4(aP.x * size.x, 0.015, aP.y * size.y, 1.0); uv = aP + 0.5; gl_Position = VP * vec4(dot(m0, p), dot(m1, p), dot(m2, p), 1.0); }
"""
_UNDER_FS = """#version 300 es
precision mediump float; in vec2 uv; uniform sampler2D albedo; out vec4 color; void main() { color = vec4(0.0, 0.0, 0.0, texture(albedo, uv).r * 0.9); }
"""

# spray off a wet road (rain.y): puffs trailing behind each car, growing with its speed; thin near the camera
# and round the car followed, so that it can still be seen through its own
_SPRAY_VS = _FRAME + """
layout(location = 5) in vec4 m0; layout(location = 6) in vec4 m1; layout(location = 7) in vec4 m2; layout(location = 8) in vec4 go;
uniform vec3 right, up; out vec2 uv; out float a; flat out float seed;
void main() {
  int i = gl_VertexID / 6, k = gl_VertexID - i * 6; float f = float(i) / 6.0, v = clamp(go.x / 250.0, 0.0, 1.0);
  vec2 c = vec2(k == 1 || k == 2 || k == 4 ? 0.5 : -0.5, k == 2 || k == 4 || k == 5 ? 0.5 : -0.5);
  float r = (0.8 + 3.4 * f) * (0.55 + 0.45 * v), side = (i - (i / 2) * 2 == 0 ? -0.78 : 0.78) * (1.0 - f);
  vec4 p = vec4(side, 0.2 + 0.42 * r, -2.2 - 24.0 * f * f * (0.35 + 0.65 * v), 1.0); vec3 C = vec3(dot(m0, p), dot(m1, p), dot(m2, p));
  a = rain.y * smoothstep(30.0, 150.0, go.x) * pow(1.0 - f, 0.7) * 0.6 * (go.y > 1.5 ? 0.45 : 1.0) * smoothstep(2.5, 13.0, distance(eye.xyz, C));
  // seen from behind, a puff between the eye and its own car is thinned, so that the plume hides what is further
  // back but not the car: almost all of it for the two cars compared (go.y 1, the followed one 2), some for the rest
  vec3 B = vec3(m0.w, m1.w, m2.w) + vec3(m0.y, m1.y, m2.y) * 0.5, to = B - eye.xyz; float d = length(to), on = dot(C - eye.xyz, to) / max(d, 0.01);
  float off = length(C - eye.xyz - to * (on / max(d, 0.01)));
  a *= 1.0 - (go.y > 0.5 ? 0.92 : 0.45) * (1.0 - smoothstep(0.6 * r, 1.4 * r + 1.2, off)) * (1.0 - smoothstep(d - 1.0, d + 0.5, on));
  uv = c + 0.5; seed = go.z + float(i) * 7.31;
  gl_Position = VP * vec4(C + (right * c.x + up * c.y) * 2.0 * r, 1.0);
}
"""
_SPRAY_FS = _HEAD + """
in vec2 uv; in float a; flat in float seed; uniform sampler2D noise; uniform vec3 tone; out vec4 color;
void main() {
  float n = texture(noise, uv * 0.55 + vec2(seed * 0.137, seed * 0.071)).r * 0.6 + texture(noise, uv * 1.6 + seed * 0.29).g * 0.4;
  float m = (1.0 - smoothstep(0.3, 1.0, length(uv - 0.5) * 2.0 + (n - 0.5) * 0.7)) * smoothstep(0.0, 0.4, uv.y);
  color = vec4(tone * (0.9 + 0.2 * n), m * a);
}
"""

# bright spots, spread out a little
_GLOW_FS = """#version 300 es
precision mediump float; in vec2 at; out vec4 color; uniform sampler2D scene; uniform vec2 way, part; uniform float first;
void main() {
  vec2 uv = (at * 0.5 + 0.5) * part; vec3 s = vec3(0.0);
  if (first > 0.5) {
    for (int i = 0; i < 4; i++) { vec3 c = texture(scene, uv + way * vec2(i % 2 == 0 ? -1.0 : 1.0, i < 2 ? -1.0 : 1.0)).rgb; float m = max(c.r, max(c.g, c.b)); s += c * smoothstep(0.86, 1.0, m) * 0.25; }
  } else {
    s = texture(scene, uv).rgb * 0.2; for (int i = 0; i < 4; i++) { float k = float(i) * 2.0 + 1.5; vec2 o = way * k; s += (texture(scene, uv + o).rgb + texture(scene, uv - o).rgb) * exp(-k * k / 28.0) * 0.178; }
  }
  color = vec4(s, 1.0);
}
"""

# the last step: blur of what rushes past, glow, and the small faults of a camera
_LAST_FS = """#version 300 es
precision highp float; in vec2 at; out vec4 color; uniform sampler2D scene, depth, glow, noise; uniform mat4 then; uniform vec4 part; uniform vec2 pixel; uniform float rush, grain, bloom;
// a wet road (wetE.w 1; wetE.xyz the eye): where the scene's alpha says it mirrors (1 - 0.45 of it), what stands
// above it, found along the mirrored ray in the picture (seen: the view, unseen: back from it)
uniform mat4 seen, unseen; uniform vec4 wetE;
// rain (rainA: x how hard, y the page's clock, z how fast the camera goes with the car, w the picture's width over
// its height; foe: where on the picture the car is heading): three sheets of drops 1.6, 4.5 and 13 m away, each
// hidden behind what is nearer; falling straight from a camera that stands, streaming out from the heading at speed
float drops(vec2 q, float share, float len, float seed) {
  vec2 id = floor(q), f = fract(q); float w = max(fwidth(q.x), 1e-4), r = fract(sin(dot(id, vec2(127.1, 311.7)) + seed) * 43758.5453);
  float u = fract(f.y - fract(r * 71.3));
  return step(r, share) * (1.0 - smoothstep(0.5, 1.5, abs(f.x - 0.2 - 0.6 * fract(r * 13.7)) / w)) * smoothstep(0.0, 0.08, u) * (1.0 - smoothstep(len * 0.5, len, u));
}
uniform vec4 rainA; uniform vec2 foe;
float rainfall(vec2 at, float far) {
  vec2 p = vec2(at.x * rainA.w, at.y), o = p - vec2(foe.x * rainA.w, foe.y); float t = rainA.y, sum = 0.0, rr = length(o);
  float ang = atan(o.y, o.x) / 6.2831853 + 0.5;
  for (int k = 0; k < 3; k++) {
    float K = float(k), D = 1.6 * pow(2.8, K), S = 9.0 * pow(2.1, K), seen = smoothstep(D * 0.8, D * 1.25, far);
    float fall = drops(vec2((p.x + 0.07 * p.y) * S, p.y * S * 0.16 + t * (6.0 - 1.5 * K)), 0.5, 0.7, K * 7.0);
    float a2 = fract(ang + K * 0.13), stream = rainA.z > 0.0 ? drops(vec2(a2 * S * 9.0, log(max(rr, 1e-3)) * S * 0.45 - t * (26.0 - 6.0 * K)), 0.4, 0.9, K * 3.0 + 1.0) * smoothstep(0.06, 0.4, rr) : 0.0;
    sum += mix(fall, stream, rainA.z) * seen * (0.55 - 0.13 * K);
  }
  return min(sum, 1.0);
}
vec4 mirrored(vec2 at, float z, float j) {
  vec4 p = unseen * vec4(at, z * 2.0 - 1.0, 1.0); vec3 P = p.xyz / p.w, V = normalize(P - wetE.xyz), R = vec3(V.x, -V.y, V.z);
  float t = 0.35 * (1.0 + j);
  for (int i = 0; i < 18; i++) {
    t *= 1.32; vec4 c = seen * vec4(P + R * t, 1.0); vec3 q = c.xyz / c.w;
    if (c.w <= 0.0 || abs(q.x) > 1.0 || abs(q.y) > 1.0) break;
    vec2 uv = (q.xy * 0.5 + 0.5) * part.xy; float d = texture(depth, uv).r * 2.0 - 1.0;
    if (q.z > d) {                                  // the ray has gone behind something: it if near enough in front
      vec4 s = unseen * vec4(q.xy, d, 1.0); float gap = distance(P + R * t, wetE.xyz) - distance(s.xyz / s.w, wetE.xyz);
      if (gap > 0.6 * t + 1.0) break;
      vec2 e = abs(q.xy); float keep = (1.0 - smoothstep(0.8, 1.0, max(e.x, e.y))) * (1.0 - float(i) / 18.0);
      vec3 m = texture(scene, uv).rgb * 0.5 + (texture(scene, uv + vec2(0.0, pixel.y * 2.0)).rgb + texture(scene, uv - vec2(0.0, pixel.y * 2.0)).rgb) * 0.25;
      return vec4(m, keep);
    }
  }
  return vec4(0.0);
}
void main() {
  vec2 lim = part.xy - pixel * 0.5, uv = min((at * 0.5 + 0.5) * part.xy, lim); vec4 c = texture(scene, uv); vec3 s = c.rgb;
  if (rush > 0.0 && c.a > 0.02) {
    float z = texture(depth, uv).r; vec4 q = then * vec4(at, z * 2.0 - 1.0, 1.0); vec2 v = (q.xy / q.w - at) * 0.5 * part.xy;
    float l = length(v / part.xy); v *= min(1.0, 0.035 / max(l, 1e-5)) * c.a;
    if (length(v / pixel) > 0.7) {
      float j = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5, w = 1.0; s = s * s;
      for (int i = -4; i <= 4; i++) { if (i == 0) continue; vec4 t = texture(scene, clamp(uv + v * (float(i) + j) / 8.0, vec2(0.0), lim)); s += t.rgb * t.rgb * t.a; w += t.a; }
      s = sqrt(s / w);
    }
  } else {
    vec3 a = texture(scene, uv + vec2(pixel.x, 0.0)).rgb + texture(scene, uv - vec2(pixel.x, 0.0)).rgb + texture(scene, uv + vec2(0.0, pixel.y)).rgb + texture(scene, uv - vec2(0.0, pixel.y)).rgb;
    s += clamp(s - a * 0.25, -0.06, 0.06) * 0.45;
  }
  if (wetE.w > 0.5 && c.a > 0.5 && c.a < 0.995) {
    vec4 m = mirrored(at, texture(depth, uv).r, fract(sin(dot(gl_FragCoord.xy, vec2(41.3, 289.1))) * 9631.7));
    s = mix(s, m.rgb * 0.92, m.a * (1.0 - c.a) / 0.45);
  }
  if (rainA.x > 0.0) {
    float z = texture(depth, uv).r; vec4 p = unseen * vec4(at, z * 2.0 - 1.0, 1.0);
    s = mix(s, vec3(0.8, 0.82, 0.86), rainfall(at, z > 0.99999 ? 1e4 : distance(p.xyz / p.w, wetE.xyz)) * rainA.x * 0.3);
  }
  s += texture(glow, uv).rgb * bloom;
  s *= 1.0 - 0.13 * dot(at, at) * 0.5;
  s += (texture(noise, gl_FragCoord.xy / 256.0 + grain).rgb - 0.5) * 0.018;
  color = vec4(s, 1.0);
}
"""

_SHADERS = {"thingV": _THING_VS, "thingF": _THING_FS, "castF": _CAST_FS, "groundV": _GROUND_VS,
            "groundF": _GROUND_FS, "fullV": _FULL_VS, "skyF": _SKY_FS, "envF": _ENV_FS,
            "backF": _BACK_FS, "underV": _UNDER_VS, "underF": _UNDER_FS, "glowF": _GLOW_FS,
            "lastF": _LAST_FS, "sprayV": _SPRAY_VS, "sprayF": _SPRAY_FS}

# ---- unpacking, and the renderer
_GL_JS = r"""
  // ---- the files: text in the page (f1sim.assets) to bytes, models and pictures
  function tkFile(name) { var n = document.querySelector('script[data-file="' + name + '"]'); return n ? n.textContent : ""; }
  function tkBytes(text) {
    if (Uint8Array.fromBase64) return Uint8Array.fromBase64(text);
    var s = window.atob(text), b = new Uint8Array(s.length);
    for (var i = 0; i < s.length; i++) b[i] = s.charCodeAt(i);
    return b;
  }
  function tkParse(buffer) {             // a .tkm file: {meshes, materials, data}, see tools/blender/FORMAT.md
    var b = new Uint8Array(buffer), n = new DataView(buffer).getUint32(4, true);
    if (String.fromCharCode(b[0], b[1], b[2], b[3]) !== "TKM1") throw new Error("track view: not a model file");
    var head = JSON.parse(new TextDecoder().decode(b.subarray(8, 8 + n)));
    head.data = b.subarray(8 + n);
    return head;
  }
  async function tkModel(name) {
    var text = tkFile(name);
    if (!text) return null;
    var stream = new Blob([tkBytes(text)]).stream().pipeThrough(new window.DecompressionStream("gzip"));
    return tkParse(await new window.Response(stream).arrayBuffer());
  }
  // The screen on the steering wheel (as tools/blender/car_paint.py draws it) with the car's own speed
  // and a gear that fits it; lit: how many of the 15 shift lights glow. In the pit lane: the limiter.
  function tkDash(gl, texture) {
    var c = document.createElement("canvas"); c.width = 512; c.height = 256;
    // drawn on the CPU, and the number changes at most ten times a second, as on a real wheel
    var g = c.getContext("2d", {willReadFrequently: true}), t = texture(5, gl.TEXTURE_2D, gl.CLAMP_TO_EDGE, false), shown = "", mode = "", when = 0, out = {t: t, lit: 0};
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.SRGB8_ALPHA8, 512, 256, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    var TOP = [0, 70, 110, 150, 190, 228, 264, 300, 332];
    function bar(x0, y0, x1, y1, rgb) { g.fillStyle = "rgb(" + rgb + ")"; g.fillRect(x0 * 512, y0 * 256, (x1 - x0) * 512, (y1 - y0) * 256); }
    function put(text, x, y, tall, rgb) { g.fillStyle = "rgb(" + rgb + ")"; g.font = "bold " + Math.round(tall * 256 / 0.73) + "px sans-serif"; g.fillText(text, x * 512, y * 256); }
    out.show = function (car) {
      var v = Math.max(0, car.kmh || 0), lane = car.route !== null && car.route !== undefined && v < 90, gear = v < 3 ? 0 : 1, k;
      while (gear && gear < 8 && v >= TOP[gear]) gear++;
      var rev = gear ? (v - TOP[gear - 1]) / (TOP[gear] - TOP[gear - 1]) : 0;
      out.lit = lane ? 0 : Math.max(0, Math.min(15, Math.round(15 * (rev - 0.3) / 0.6)));
      var key = Math.round(v) + "/" + gear + "/" + lane;
      var now = window.performance.now();
      if (key === shown || (gear + "/" + lane === mode && now - when < 95)) return; shown = key; mode = gear + "/" + lane; when = now;
      g.fillStyle = "rgb(3,3,4)"; g.fillRect(0, 0, 512, 256); g.textAlign = "center"; g.textBaseline = "alphabetic";
      bar(.02, .04, .335, .30, "8,56,26"); bar(.665, .04, .98, .30, lane ? "20,40,140" : "15,26,77");
      bar(.02, .72, .335, .96, "26,26,31"); bar(.665, .72, .98, .96, "71,41,5");
      for (k = 0; k < 2; k++) bar([.348, .645][k], .04, [.348, .645][k] + .007, .96, "64,64,71");
      put(gear ? String(gear) : "N", .5, .70, .46, "255,255,255");
      put(String(Math.round(v)), .18, .245, .13, "128,255,153");
      if (lane) put("PIT", .82, .245, .12, "166,204,255");
      put("98", .12, .50, .09, "255,230,77"); put("101", .26, .50, .09, "255,230,77"); put("96", .12, .65, .09, "102,255,128"); put("97", .26, .65, .09, "102,255,128");
      put("82%", .18, .905, .11, "230,230,230"); put("MODE 4", .82, .895, .08, "255,204,77"); put("KM/H", .5, .92, .07, "153,153,166");
      // sent as plain bytes: Chrome's way from a canvas into an sRGB picture stalls the card for up to a second
      gl.activeTexture(gl.TEXTURE0 + 5); gl.bindTexture(gl.TEXTURE_2D, t); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 512, 256, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(g.getImageData(0, 0, 512, 256).data.buffer));
    };
    return out;
  }
  async function tkPicture(name, size) {
    var text = tkFile(name), how = {premultiplyAlpha: "none", colorSpaceConversion: "none"};
    if (!text) return null;
    if (size) { how.resizeWidth = how.resizeHeight = size; how.resizeQuality = "high"; }
    return window.createImageBitmap(new Blob([tkBytes(text)], {type: "image/webp"}), how);
  }
  // ---- how fine to draw: st.level, a step of the page's quality ladder (0 the finest, top the
  // plainest), from the middle frame time (ms) of each batch of pictures. A slow batch (over 20.5 ms)
  // goes a step down. About 20 batches running at the screen's own pace (under 17.5 ms, or within 5%
  // of the fastest batch seen) go a step up, so a 60 Hz screen, which never goes under 16.7 ms, climbs
  // back too. A step up undone within 30 batches makes the wait before that step is tried again 4 times longer.
  // tkPaceStart: from the stored step of the last visit (anything; bad values count as 0), one finer.
  function tkPaceStart(stored, top) {
    var v = Math.floor(Number(stored));
    v = isFinite(v) ? Math.max(0, Math.min(top, v)) : 0;
    return {level: Math.max(0, v - 1), top: top, good: 0, best: Infinity, wait: {}, up: -1e9, n: 0};
  }
  function tkPace(st, mid) {
    st.n++; st.best = Math.min(st.best, mid);
    if (mid > 20.5) {
      if (st.n - st.up < 30) st.wait[st.level] = (st.wait[st.level] || 20) * 4;
      if (st.level < st.top) st.level++;
      st.good = 0;
    } else if (st.level > 0 && (mid < 17.5 || mid < st.best * 1.05)) {
      if (++st.good >= (st.wait[st.level - 1] || 20)) { st.level--; st.good = 0; st.up = st.n; }
    } else st.good = 0;
    return st;
  }
  function tkPause() { return new Promise(function (go) { window.setTimeout(go, 0); }); }

  // ---- 4x4 matrices in full precision, column by column
  function tkTimes(a, b) {
    var o = [];
    for (var c = 0; c < 4; c++) for (var r = 0; r < 4; r++) o.push(a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3]);
    return o;
  }
  function tkUndo(m) {                   // the inverse
    var a = [], i, j, k;
    for (i = 0; i < 4; i++) { a.push([]); for (j = 0; j < 8; j++) a[i].push(j < 4 ? m[j * 4 + i] : j - 4 === i ? 1 : 0); }
    for (i = 0; i < 4; i++) {
      var best = i; for (j = i + 1; j < 4; j++) if (Math.abs(a[j][i]) > Math.abs(a[best][i])) best = j;
      var t = a[i]; a[i] = a[best]; a[best] = t; var d = a[i][i];
      for (j = 0; j < 8; j++) a[i][j] /= d;
      for (k = 0; k < 4; k++) if (k !== i) { var f = a[k][i]; for (j = 0; j < 8; j++) a[k][j] -= f * a[i][j]; }
    }
    var o = []; for (j = 0; j < 4; j++) for (i = 0; i < 4; i++) o.push(a[i][4 + j]);
    return o;
  }
  function tkEye(eye, to, fov, aspect, near) {       // like tkLook, not rounded; near: 0.4 m unless given
    near = near || 0.4; var far = 9000, t = 1 / Math.tan(fov / 2), f = tkUnit([to[0] - eye[0], to[1] - eye[1], to[2] - eye[2]]), s = tkUnit([-f[2], 0, f[0]]);
    var u = [s[1] * f[2] - s[2] * f[1], s[2] * f[0] - s[0] * f[2], s[0] * f[1] - s[1] * f[0]];
    function dot(a) { return a[0] * eye[0] + a[1] * eye[1] + a[2] * eye[2]; }
    return tkTimes([t / aspect, 0, 0, 0, 0, t, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0],
      [s[0], u[0], -f[0], 0, s[1], u[1], -f[1], 0, s[2], u[2], -f[2], 0, -dot(s), -dot(u), dot(f), 1]);
  }
  function tkPlanes(m) {                 // the six sides of what a camera sees
    var o = [];
    for (var i = 0; i < 6; i++) {
      var r = i >> 1, s = i % 2 ? -1 : 1, p = [0, 1, 2, 3].map(function (c) { return m[c * 4 + 3] + s * m[c * 4 + r]; }), l = Math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
      o.push(p[0] / l, p[1] / l, p[2] / l, p[3] / l);
    }
    return o;
  }
  function tkSees(P, x, y, z, r) {
    for (var i = 0; i < 24; i += 4) if (P[i] * x + P[i + 1] * y + P[i + 2] * z + P[i + 3] < -r) return false;
    return true;
  }

  // ---- numbers and logos: one picture for all cars and garages. Each has a block of 512 x 512 dots
  // (32 of them), the two main cars one of 1024 x 1024 below those. A block has a cell for each place
  // (the decal:... materials of the models): half its width and a fifth of its height.
  // tkDecal in f1sim.web_livery draws a place.
  var TK_PLACES = ["number_nose", "number_cover_l", "number_cover_r", "logo_nose", "logo_cover_l", "logo_cover_r", "logo_rearwing", "code_halo", "logo_garage", "number_garage"];
  var TK_BLOCK = 512;

  var TK_SUN = tkUnit([0.56, 0.68, 0.47]);
  var TK_GROUNDS = ["asphalt", "asphalt_pit", "grass", "gravel", "concrete"];
  var TK_LIT = ["floodmast", "streetlamp", "lightpole"];         // meshes whose lamps are lit only after dark
  // The light of a circuit's hour (setting: f1sim.web_setting's, or nothing for country by day).
  // light: 0 day, 1 dusk, 2 night; around: 0 country, 1 desert, 2 city. sun: where the sky's sun is;
  // key: what casts the shadows (the sun, or after dark the floodlights, straight above), keyC its
  // colour; lamps: what the lamps of masts and street lights and the shop signs give (-1: switched off).
  var TK_GLOW = {white: 1, colour: 2, warm: 3};                  // a city's light in its windows (_ROOMS)
  function tkClamp01(x) { x = +x; return x > 0 ? Math.min(1, x) : 0; }     // (also NaN and undefined: 0)
  function tkHour(setting) {
    var s = setting || {}, light = s.light === "night" ? 2 : s.light === "dusk" ? 1 : 0, around = s.around === "desert" ? 1 : s.around === "city" ? 2 : 0;
    var o = {light: light, around: around, tall: Math.max(0, Math.min(1, +s.tall || 0)), glow: TK_GLOW[s.glow] || 0, sun: TK_SUN, key: TK_SUN, keyC: [4.0, 3.68, 3.2], exposure: 1.12, haze: 0.0003, lamps: -1};
    if (around === 1 && !light) o.haze = 0.00045;          // desert air
    if (light) {
      o.key = tkUnit([0.09, 1, 0.05]); o.keyC = [2.1, 2.0, 1.95]; o.lamps = 1.6; o.exposure = 1.0; o.haze = 0.00035;
      o.sun = light > 1 ? tkUnit([0.4, -0.6, 0.3]) : tkUnit([-0.75, -0.035, 0.66]);     // dusk: just under the horizon
    }
    return o;
  }
  // How much of the floodlights reaches each place after dark, worked out once: the road and the pit
  // lane bright and even, with gentle pools between the masts, the rest falling off into the dark within
  // some tens of metres. masts: [x, z] of each mast or street light, or none. Gives {size, at: [x, z]
  // of its corner, span: metres across, data: for each dot (rows along z) how lit, and the road's height}.
  // Where a roof covers the ground, worked out once: tunnels ({x, y, z, heading, scale} of each `tunnel`
  // module, 10 m along its z and 13.6 m wide between its walls). A dot a metre (or more on a long one), at
  // most 1024 across. Gives {size, at: [x, z] of its corner, span, data: for each dot how covered (0 to 1),
  // the road's height, how near the open columns (its +x side) it is (0 to 1), 0}.
  function tkRoofMap(roofs) {
    var lo = [1e9, 1e9], hi = [-1e9, -1e9], i, a, b;
    var boxes = roofs.map(function (o) {
      var s = typeof o.scale === "number" ? [o.scale, o.scale, o.scale] : o.scale || [1, 1, 1], f = [Math.sin(o.heading), Math.cos(o.heading)];
      var w = 7.1 * s[0], l = 5 * s[2], r = Math.hypot(w, l);
      lo[0] = Math.min(lo[0], o.x - r); lo[1] = Math.min(lo[1], o.z - r); hi[0] = Math.max(hi[0], o.x + r); hi[1] = Math.max(hi[1], o.z + r);
      return {x: o.x, z: o.z, y: o.y, f: f, w: w, l: l, r: r};
    });
    var span = Math.max(hi[0] - lo[0], hi[1] - lo[1]) + 8, step = Math.max(1, span / 1024), size = Math.ceil(span / step), x0 = lo[0] - 4, z0 = lo[1] - 4;
    var data = new Float32Array(size * size * 4);
    boxes.forEach(function (o) {
      var cx = (o.x - x0) / step - 0.5, cz = (o.z - z0) / step - 0.5, r = o.r / step + 1;
      for (b = Math.max(0, Math.floor(cz - r)); b <= Math.min(size - 1, Math.ceil(cz + r)); b++) for (a = Math.max(0, Math.floor(cx - r)); a <= Math.min(size - 1, Math.ceil(cx + r)); a++) {
        var dx = (a - cx) * step, dz = (b - cz) * step, along = dx * o.f[0] + dz * o.f[1], across = dx * o.f[1] - dz * o.f[0];
        var k = Math.max(0, Math.min(1, (o.w - Math.abs(across)) / step + 0.5)) * Math.max(0, Math.min(1, (o.l + 0.5 * step - Math.abs(along)) / step + 1)), j = (b * size + a) * 4;
        if (k > data[j]) { data[j] = k; data[j + 1] = o.y; data[j + 2] = Math.max(0, Math.min(1, (across / (o.w / 7.1) - 1) / 5.8)); }
      }
    });
    return {size: size, at: [x0, z0], span: size * step, data: data};
  }
  function tkLightMap(line, lanes, masts) {
    var pts = [], lo = [1e9, 1e9], hi = [-1e9, -1e9], R = 80, i, a, b;        // the light is smooth: a dot every 4 m or more does
    function walk(l, half) {
      for (var k = 0, last = -1e9; k < l.n; k++) if (l.s[k] - last >= 3 || k === l.n - 1) {
        last = l.s[k]; pts.push(l.x[k], l.y[k], l.z[k], half, l.s[k]);
        lo[0] = Math.min(lo[0], l.x[k]); lo[1] = Math.min(lo[1], l.z[k]); hi[0] = Math.max(hi[0], l.x[k]); hi[1] = Math.max(hi[1], l.z[k]);
      }
    }
    walk(line, TK_HALF + 1.5); lanes.forEach(function (l) { walk(l, TK_LANE + 2.5); });
    var span = Math.max(hi[0] - lo[0], hi[1] - lo[1]) + 2 * R + 40, step = Math.max(4, span / 512), size = Math.ceil(span / step), x0 = lo[0] - R - 20, z0 = lo[1] - R - 20;
    var dist = new Float32Array(size * size).fill(R), y = new Float32Array(size * size), at = new Float32Array(size * size), mean = 0;
    for (i = 0; i < line.n; i++) mean += line.y[i] / line.n;
    y.fill(mean);
    for (var p = 0; p < pts.length; p += 5) {
      var cx = (pts[p] - x0) / step - 0.5, cz = (pts[p + 2] - z0) / step - 0.5, half = pts[p + 3], r = (R + half) / step;
      var a0 = Math.max(0, Math.floor(cx - r)), a1 = Math.min(size - 1, Math.ceil(cx + r)), b0 = Math.max(0, Math.floor(cz - r)), b1 = Math.min(size - 1, Math.ceil(cz + r));
      for (b = b0; b <= b1; b++) {
        var dz = (b - cz) * step, dz2 = dz * dz, row = b * size;
        for (a = a0; a <= a1; a++) {
          var dx = (a - cx) * step, q = dx * dx + dz2, was = dist[row + a] + half;
          if (q < was * was) { dist[row + a] = Math.sqrt(q) - half; y[row + a] = pts[p + 1]; at[row + a] = pts[p + 4]; }
        }
      }
    }
    // (the kerbs and the run-off beyond them catch the light too: full light 8 m past the road's edge)
    // under the masts: more light round each, on the road and off it; darker between them, so the pools show
    var pool = null;
    if (masts && masts.length) {
      pool = new Float32Array(size * size); var M = 24 / step;
      masts.forEach(function (m) {
        var cx = (m[0] - x0) / step - 0.5, cz = (m[1] - z0) / step - 0.5;
        for (b = Math.max(0, Math.floor(cz - M)); b <= Math.min(size - 1, Math.ceil(cz + M)); b++) for (a = Math.max(0, Math.floor(cx - M)); a <= Math.min(size - 1, Math.ceil(cx + M)); a++) {
          var q = ((a - cx) * (a - cx) + (b - cz) * (b - cz)) * step * step / (12 * 12);
          if (q < 4) pool[b * size + a] = Math.max(pool[b * size + a], Math.exp(-q));
        }
      });
    }
    var data = new Float32Array(size * size * 2);
    for (i = 0; i < size * size; i++) {
      var e = Math.max(0, dist[i] - 8), L = 0.9 * Math.exp(-e * e / 256) + 0.1 * Math.exp(-e / 40);
      L *= pool ? 0.45 + 0.75 * pool[i] : 0.88 + 0.12 * Math.cos(at[i] * 2 * Math.PI / 52);
      if (pool) L = Math.max(L, 0.5 * pool[i]);
      data[i * 2] = Math.max(0.012, L); data[i * 2 + 1] = y[i];
    }
    return {size: size, at: [x0, z0], span: size * step, data: data};
  }
  // Makes the renderer; gives null where WebGL2 or the models are missing. What it gives is
  // paint(box, cam, cars, focus, live, now): one picture in a part of the canvas, seen from cam
  // ({eye, to, fov, still: true for a camera that stands still, lamps: {material: share of its
  // light, 0 to 1}}). focus is the car it follows;
  // live is true while playing: then slow pictures are made cheaper (fewer dots, nearer scenery, no glow or
  // blur, plainer and fewer shadows), unless paint.steady is true (or window.TK_STEADY), as for a capture
  // taken frame by frame: that always gets full quality. paint.level says which step the last picture had.
  // It gives the view's matrix.
  // teams: the livery's teams, for the garages. setting: where the circuit lies (f1sim.web_setting), or nothing.
  async function tkGL(canvas, line, lanes, bend, kmh, teams, plan, setting) {
    if (!window.DecompressionStream || !window.createImageBitmap) return null;
    var gl = canvas.getContext("webgl2", {antialias: false, alpha: false, depth: false, stencil: false, powerPreference: "high-performance"});
    if (!gl || !gl.getExtension("EXT_color_buffer_float")) return null;
    if (document.readyState === "loading") await new Promise(function (go) { document.addEventListener("DOMContentLoaded", go); });
    var aniso = gl.getExtension("EXT_texture_filter_anisotropic"), together = gl.getExtension("KHR_parallel_shader_compile");
    var gone = false; canvas.addEventListener("webglcontextlost", function () { gone = true; });
    var hour = tkHour(setting), SUN = hour.key, OVERCAST = tkClamp01(setting && setting.overcast);

    // ---- programs: started first, so the browser can build them while the rest loads
    // (WebGL2 promises only 16 units: the light map shares 14 with depth, which only the last step reads,
    // after the scene is drawn; every picture binds the light map again before its scene)
    var UNITS = {env: 0, irr: 1, shade0: 2, shade1: 3, noise: 4, albedo: 5, normals: 6, orm: 7, mask: 8, decals: 9, ground: 10, groundN: 11, skyMap: 12, scene: 13, depth: 14, glow: 15, lightMap: 14, roofMap: 13};
    function program(v, f, flags) {
      var p = gl.createProgram(), top = (flags || []).map(function (d) { return "#define " + d + "\n"; }).join("");
      [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]].forEach(function (x) {
        var s = gl.createShader(x[0]), text = TK_SHADERS[x[1]], cut = text.indexOf("\n") + 1;
        gl.shaderSource(s, text.slice(0, cut) + top + text.slice(cut)); gl.compileShader(s); gl.attachShader(p, s);
      });
      gl.linkProgram(p);
      return {p: p, U: {}, name: v + " " + f};
    }
    function ready(o) {
      if (!gl.getProgramParameter(o.p, gl.LINK_STATUS) && !gone)
        throw new Error("track view: " + o.name + " " + gl.getProgramInfoLog(o.p) + gl.getAttachedShaders(o.p).map(function (s) { return gl.getShaderInfoLog(s); }).join(" "));
      var b = gl.getUniformBlockIndex(o.p, "Frame"), n = gl.getProgramParameter(o.p, gl.ACTIVE_UNIFORMS) || 0;
      if (b !== gl.INVALID_INDEX) gl.uniformBlockBinding(o.p, b, 0);
      gl.useProgram(o.p);
      for (var i = 0; i < n; i++) {
        var a = gl.getActiveUniform(o.p, i).name, at = gl.getUniformLocation(o.p, a); o.U[a] = at;
        if (at && UNITS[a] !== undefined) gl.uniform1i(at, UNITS[a]);
      }
    }
    var G = {thing: program("thingV", "thingF"), cut: program("thingV", "thingF", ["CUT"]), cast: program("thingV", "castF", ["CAST"]), castCut: program("thingV", "castF", ["CAST", "CUT"]),
      ground: program("groundV", "groundF"), castGround: program("groundV", "castF", ["CAST"]), sky: program("fullV", "skyF", ["DEEP 0.0"]), env: program("fullV", "envF", ["DEEP 0.0"]), back: program("fullV", "backF", ["DEEP 0.999999"]),
      under: program("underV", "underF"), spray: program("sprayV", "sprayF"), glow: program("fullV", "glowF", ["DEEP 0.0"]), last: program("fullV", "lastF", ["DEEP 0.0"])};

    // ---- models and pictures
    var models = [await tkModel("car.tkm"), await tkModel("world.tkm")];
    if (!models[0] || !models[1]) return null;
    function texture(unit, target, wrap, mips) {
      var t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(target, t);
      gl.texParameteri(target, gl.TEXTURE_WRAP_S, wrap); gl.texParameteri(target, gl.TEXTURE_WRAP_T, wrap);
      gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, mips ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR); gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      if (mips && aniso) gl.texParameterf(target, aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
      return t;
    }
    function flat(r, g, b, a) { var t = texture(5, gl.TEXTURE_2D, gl.REPEAT); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([r, g, b, a])); return t; }
    var white = flat(255, 255, 255, 255), pictures = {};
    async function picture(name, colour) {
      if (!name) return null;
      if (pictures[name] !== undefined) return pictures[name];
      pictures[name] = null;
      var image = null; try { image = await tkPicture(name); } catch (e) { image = null; }
      if (!image || gone) return null;
      var t = texture(5, gl.TEXTURE_2D, gl.REPEAT, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, colour ? gl.SRGB8_ALPHA8 : gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, image); gl.generateMipmap(gl.TEXTURE_2D); image.close();
      return pictures[name] = t;
    }
    var KINDS = {solid: 0, paint: 1, carbon: 2, rubber: 3, glass: 4, cutout: 5, light: 6, decal: 7, compound: 8, facade: 9};
    var PLAIN = {carbon: [0.25, 0.25, 0.26], rubber: [0.2, 0.2, 0.2], glass: [0.12, 0.13, 0.14]}, ROUGH = {paint: 0.36, carbon: 0.38, rubber: 0.86, glass: 0.05, compound: 0.75, cutout: 0.85}, COAT = {paint: 1, carbon: 0.5};
    async function material(name, m) {
      var c = (m.color || PLAIN[m.kind] || [1, 1, 1]).map(function (v) { return Math.pow(v, 2.2); }), place = TK_PLACES.indexOf(name.replace("decal:", ""));
      return {name: name, kind: KINDS[m.kind] || 0, base: [c[0], c[1], c[2], 0.45], pbr: [m.metal === undefined ? m.kind === "paint" ? 0.25 : m.orm ? 1 : 0 : m.metal, m.rough === undefined && m.orm ? 1 : m.rough === undefined ? ROUGH[m.kind] || 0.7 : m.rough, m.coat === undefined ? COAT[m.kind] || 0 : m.coat, m.glow === undefined ? m.kind === "light" ? 1 : 0 : m.glow],
        albedo: await picture(m.albedo, true), normals: await picture(m.normal), orm: await picture(m.orm), mask: await picture(m.mask), two: !!m.doubleSided || m.kind === "cutout",
        repeat: m.repeat || [1, 1], cell: m.kind === "cutout" ? [m.blend ? 1 : 0].concat(m.floodlit || (m.glows ? [-1, 0, 0] : [0, 0, 0])) : m.kind === "facade" ? [(m.cells || [1, 1])[0], (m.cells || [1, 1])[1], m.wash ? 1 : 0, m.led ? 1 : m.warm ? 2 : 0] : m.kind === "light" ? (m.grow ? [1, m.grow[0], m.grow[1], 0] : [m.soffit ? 2 : 0, 0, 0, m.sphere ? 3 : name === "band" ? 2 : 0]) : place < 0 ? null : [place % 2 / 2, Math.floor(place / 2) / 5, 0.5, 0.2],
        blend: !!m.blend, hidden: m.kind === "decal" && place < 0, hour: name === "neon" || name === "band" || m.sphere || m.grow || m.soffit ? hour.lamps : undefined};
    }
    // a mesh ready to draw: for each level of detail its own buffers, with room for copies (64 bytes
    // each: three rows of the place, then four colours)
    var things = {}, used = [];
    function level(l, data, look, car) {
      var o = {car: car, vao: gl.createVertexArray(), copies: gl.createBuffer(), n: 0, room: 64, l: l, wide: l.wide ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, step: l.wide ? 4 : 2, parts: []};
      o.f = new Float32Array(16 * o.room); o.u = new Uint32Array(o.f.buffer);
      gl.bindVertexArray(o.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, data.subarray(l.vertices, l.vertices + l.count * 24), gl.STATIC_DRAW);
      // the position is read as four numbers with the zero after it: three 16-bit numbers are no format
      // the card has, and Chrome on Windows would convert every model the first time it is drawn
      [[0, 4, gl.UNSIGNED_SHORT, 0], [1, 4, gl.BYTE, 8], [2, 4, gl.BYTE, 12], [3, 2, gl.UNSIGNED_SHORT, 16], [4, 4, gl.UNSIGNED_BYTE, 20]].forEach(function (a) { gl.enableVertexAttribArray(a[0]); gl.vertexAttribPointer(a[0], a[1], a[2], true, 24, a[3]); });
      var last = l.parts.reduce(function (m, p) { return Math.max(m, p.first + p.count); }, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, data.subarray(l.indices, l.indices + last * o.step), gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, o.copies);
      for (var i = 5; i < 12; i++) { gl.enableVertexAttribArray(i); gl.vertexAttribDivisor(i, 1); if (i < 8) gl.vertexAttribPointer(i, 4, gl.FLOAT, false, 64, (i - 5) * 16); else gl.vertexAttribPointer(i, 4, gl.UNSIGNED_BYTE, true, 64, 48 + (i - 8) * 4); }
      gl.bindVertexArray(null);
      l.parts.forEach(function (p) { var m = look[p.material]; if (m && !m.hidden) o.parts.push({m: m, first: p.first * o.step, count: p.count, pass: m.kind === 5 ? m.blend ? 4 : 1 : m.kind === 7 ? 2 : m.kind === 4 ? 3 : 0}); });
      o.parts.sort(function (a, b) { return a.m.kind - b.m.kind; });
      // for the shadow maps the plain parts need no materials: one draw for each run of them that follows on
      o.cast = [];
      l.parts.slice().sort(function (a, b) { return a.first - b.first; }).forEach(function (p) {
        var m = look[p.material], at = p.first * o.step, last = o.cast[o.cast.length - 1];
        if (!m || m.hidden || m.kind === 5 || m.kind === 7 || m.kind === 4 || m.blend) return;
        if (last && last.first + last.count * o.step === at) last.count += p.count; else o.cast.push({first: at, count: p.count});
      });
      o.size = [0, 1, 2].map(function (k) { return l.max[k] - l.min[k]; });
      o.uv = [l.uvMin[0], l.uvMin[1], l.uvMax[0] - l.uvMin[0], l.uvMax[1] - l.uvMin[1]];
      return o;
    }
    var dash = tkDash(gl, texture);
    for (var f = 0; f < 2; f++) {
      var look = {}, m0 = models[f];
      for (var name in m0.materials) look[name] = await material(name, m0.materials[name]);
      for (name in m0.meshes) {
        var mesh = m0.meshes[name], l0 = mesh.lods[0], own = look;
        if (f === 0 && name === "steering") {          // its lights follow the revs, its screen the car
          own = {}; for (var q in look) own[q] = look[q];
          if (look.lamp) own.lamp = Object.assign({}, look.lamp, {shift: true});
          if (look.screen) own.screen = Object.assign({}, look.screen, {albedo: dash.t});
        }
        // their lamps shine after dark only (open country by day keeps its poles' lamps as they always were)
        if (f === 1 && TK_LIT.indexOf(name) >= 0 && (hour.light || hour.around)) {
          own = {}; for (q in look) own[q] = look[q].kind === KINDS.light ? Object.assign({}, look[q], {hour: hour.lamps}) : look[q];
        }
        things[name] = {car: f === 0, name: name, anchors: mesh.anchors || {}, lods: mesh.lods.map(function (l) { return level(l, m0.data, own, f === 0); }),
          mid: [0, 1, 2].map(function (k) { return (l0.min[k] + l0.max[k]) / 2; }), r: tkFar(tkFar(l0.max[0] - l0.min[0], l0.max[1] - l0.min[1]), l0.max[2] - l0.min[2]) / 2, mesh: mesh};
      }
      await tkPause();
    }
    if (!things.body || !things.wheel_front || !things.wheel_rear || gone) return null;
    ["pitgantry", "pitlight"].forEach(function (name) { if (things[name]) things[name].lods.forEach(function (l) { l.thin = true; }); });
    // slab: a resort's roof (its anchor top), or else the mesh's top (how high a skin of LEDs goes)
    for (name in things) if (things[name].mesh) things[name].lods.forEach(function (l) { l.slab = things[name].anchors.top ? things[name].anchors.top[1] : things[name].mesh.lods[0].max[1]; });
    // plain blocks made here, for the paddock: [x0, y0, z0, x1, y1, z1, grey] each (+x towards the lane)
    var blockLook = {block: await material("block", {kind: "solid", rough: 0.55})};
    function blocks(name, list) {
      var lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9], v = [], ix = [];
      list.forEach(function (b) { for (var k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], b[k]); hi[k] = Math.max(hi[k], b[k + 3]); } });
      list.forEach(function (b) {
        [[0, 1], [0, -1], [1, 1], [1, -1], [2, 1], [2, -1]].forEach(function (f) {
          var ax = f[0], s = f[1], u = (ax + 1) % 3, w = (ax + 2) % 3, at = v.length;
          [[0, 0], [1, 0], [1, 1], [0, 1]].forEach(function (c) {
            var p = [0, 0, 0]; p[ax] = s > 0 ? b[ax + 3] : b[ax]; p[u] = c[0] ? b[u + 3] : b[u]; p[w] = c[1] ? b[w + 3] : b[w];
            var n = [0, 0, 0]; n[ax] = s; var tg = [0, 0, 0]; tg[u] = 1; v.push({p: p, n: n, t: tg, g: b[6]});
          });
          if (s > 0) ix.push(at, at + 1, at + 2, at, at + 2, at + 3); else ix.push(at, at + 2, at + 1, at, at + 3, at + 2);
        });
      });
      var data = new Uint8Array(v.length * 24 + ix.length * 2), d = new DataView(data.buffer);
      v.forEach(function (q, i) {
        for (var k = 0; k < 3; k++) { d.setUint16(i * 24 + k * 2, Math.round((q.p[k] - lo[k]) / Math.max(hi[k] - lo[k], 1e-6) * 65535), true); d.setInt8(i * 24 + 8 + k, q.n[k] * 127); d.setInt8(i * 24 + 12 + k, q.t[k] * 127); }
        d.setInt8(i * 24 + 15, 127); for (k = 0; k < 3; k++) d.setUint8(i * 24 + 20 + k, Math.round(q.g * 255)); d.setUint8(i * 24 + 23, 255);
      });
      ix.forEach(function (k, i) { d.setUint16(v.length * 24 + i * 2, k, true); });
      var l = {vertices: 0, count: v.length, indices: v.length * 24, wide: false, min: lo, max: hi, uvMin: [0, 0], uvMax: [1, 1], parts: [{material: "block", first: 0, count: ix.length}]};
      things[name] = {car: false, name: name, anchors: {}, lods: [level(l, data, blockLook, false)], mesh: {lods: [l]},
        mid: [0, 1, 2].map(function (k) { return (lo[k] + hi[k]) / 2; }), r: tkFar(tkFar(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]) / 2};
    }
    var DARK = 0.07, GLASS = 0.12;
    blocks("slab", [[-0.5, -1, -0.5, 0.5, 0, 0.5, 0.36]]);
    blocks("truck", [[-6.8, 1.0, -1.27, 6.8, 4.0, 1.27, 0.92], [-6.8, 0.62, -1.0, 6.8, 1.0, 1.0, DARK], [-9.35, 0.55, -1.25, -6.95, 3.45, 1.25, 0.9],
      [-9.4, 2.25, -1.12, -9.3, 3.15, 1.12, GLASS], [-9.0, 0.0, -1.22, -7.6, 1.0, 1.22, DARK], [-5.6, 0.0, -1.24, -3.0, 1.0, 1.24, DARK], [3.8, 0.0, -1.24, 6.4, 1.0, 1.24, DARK]]);
    blocks("motorhome", [[-4, 0, -6, 4, 6.3, 6, 0.9], [-4.06, 1.5, -5.7, 4.06, 2.7, 5.7, GLASS], [-4.06, 3.9, -5.7, 4.06, 5.1, 5.7, GLASS],
      [-4.4, 6.3, -6.3, 4.4, 6.6, 6.3, 0.6], [4.0, 0, -1.2, 5.2, 0.25, 1.2, 0.5]]);

    // the ground's pictures, as one stack; tiles: how many metres each covers
    // the desert's sand is a sixth, where its picture is there; else the gravel's stands in, warmer
    var kinds = TK_GROUNDS.concat(hour.around === 1 && tkFile("world_sand.webp") ? ["sand"] : []);
    var tiles = kinds.map(function (g) { var m = models[1].materials[g]; return m && m.repeat ? 1 / m.repeat[0] : 4; });
    var sand = kinds.length > 5 ? [5, 1, 1, 1] : [3, 1.12, 0.94, 0.7]; if (tiles.length < 6) tiles.push(tiles[3]);
    var grounds = []; for (f = 0; f < kinds.length; f++) grounds.push([await tkPicture("world_" + kinds[f] + ".webp", 1024), await tkPicture("world_" + kinds[f] + "_n.webp", 1024)]);
    [["ground", 0, gl.SRGB8_ALPHA8, [[84, 85, 88], [104, 104, 106], [84, 104, 50], [170, 152, 124], [150, 148, 143], [196, 170, 128]]], ["groundN", 1, gl.RGBA8, null]].forEach(function (g) {
      var any = grounds.some(function (p) { return p[g[1]]; }), S = any ? 1024 : 4;
      texture(UNITS[g[0]], gl.TEXTURE_2D_ARRAY, gl.REPEAT, true);
      gl.texStorage3D(gl.TEXTURE_2D_ARRAY, any ? 11 : 3, g[2], S, S, grounds.length);
      grounds.forEach(function (p, i) {
        if (p[g[1]]) { gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, i, S, S, 1, gl.RGBA, gl.UNSIGNED_BYTE, p[g[1]]); p[g[1]].close(); return; }
        var c = g[3] ? g[3][i] : [128, 128, 255], d = new Uint8Array(S * S * 4);
        for (var k = 0; k < d.length; k++) d[k] = k % 4 === 3 ? 255 : c[k % 4];
        gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, i, S, S, 1, gl.RGBA, gl.UNSIGNED_BYTE, d);
      });
      gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
    });
    // soft noise in four channels, for wear, blending and grain
    (function () {
      var S = 256, d = new Uint8Array(S * S * 4), rnd = tkRandom(991);
      for (var c = 0; c < 4; c++) {
        var sum = new Float32Array(S * S);
        for (var o = 0, amp = 1; o < 5; o++, amp *= 0.62) {
          var g = 8 << o, v = []; for (var i = 0; i < g * g; i++) v.push(rnd());
          for (var y = 0; y < S; y++) for (var x = 0; x < S; x++) {
            var a = x * g / S, b = y * g / S, p = Math.floor(a), q = Math.floor(b), u = a - p, w = b - q; u = u * u * (3 - 2 * u); w = w * w * (3 - 2 * w);
            var p1 = (p + 1) % g, q1 = (q + 1) % g; sum[y * S + x] += amp * ((v[q * g + p] * (1 - u) + v[q * g + p1] * u) * (1 - w) + (v[q1 * g + p] * (1 - u) + v[q1 * g + p1] * u) * w);
          }
        }
        for (i = 0; i < S * S; i++) d[i * 4 + c] = Math.max(0, Math.min(255, 128 + (sum[i] / 2.42 - 0.5) * 560));
      }
      texture(UNITS.noise, gl.TEXTURE_2D, gl.REPEAT, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, S, S, 0, gl.RGBA, gl.UNSIGNED_BYTE, d); gl.generateMipmap(gl.TEXTURE_2D);
    })();
    await tkPause();

    // ---- the world
    var land = tkGround(line, lanes, bend, kmh, plan, setting), groundVao = gl.createVertexArray();
    gl.bindVertexArray(groundVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, land.verts, gl.STATIC_DRAW);
    [[0, 3, 0], [1, 3, 12], [2, 4, 24], [3, 3, 40], [4, 3, 52]].forEach(function (a) { gl.enableVertexAttribArray(a[0]); gl.vertexAttribPointer(a[0], a[1], gl.FLOAT, false, TK_CORNER * 4, a[2]); });
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, land.index, gl.STATIC_DRAW); gl.bindVertexArray(null);
    await tkPause();
    function bytes(c) { return (Math.round(Math.min(1, c[0]) * 255) | Math.round(Math.min(1, c[1]) * 255) << 8 | Math.round(Math.min(1, c[2]) * 255) << 16 | Math.round((c[3] === undefined ? 1 : c[3]) * 255) << 24) >>> 0; }
    // the scenery, sorted into squares of 90 m so that most of it can be skipped at once
    var scenery = [], masts = [], roofs = [];
    (function () {
      var by = {};
      tkDress(line, lanes, bend, land, teams || [], plan || null, setting).forEach(function (o) {
        if (TK_LIT.indexOf(o.mesh) >= 0) masts.push([o.x, o.z]);
        if (o.mesh === "tunnel") roofs.push(o);
        if (things[o.mesh]) (by[o.mesh] = by[o.mesh] || []).push(o);
      });
      for (var name in by) {
        var t = things[name], set = {t: t, f: new Float32Array(by[name].length * 16), cells: [], cars: []}, u = new Uint32Array(set.f.buffer), cells = {}, at = 0;
        by[name].forEach(function (o) { var k = Math.floor(o.x / 90) + "," + Math.floor(o.z / 90); (cells[k] = cells[k] || []).push(o); });
        for (var k in cells) {
          var cell = {from: at, lo: [1e9, 1e9, 1e9], hi: [-1e9, -1e9, -1e9]};
          cells[k].forEach(function (o) {
            var s = typeof o.scale === "number" ? [o.scale, o.scale, o.scale] : o.scale, M = tkPlace({hx: Math.sin(o.heading), hz: Math.cos(o.heading), slope: o.slope || 0, roll: 0, x: o.x, y: o.y, z: o.z}), i = at * 16;
            for (var r = 0; r < 3; r++) { set.f[i + r * 4] = M[r] * s[0]; set.f[i + r * 4 + 1] = M[4 + r] * s[1]; set.f[i + r * 4 + 2] = M[8 + r] * s[2]; set.f[i + r * 4 + 3] = M[12 + r]; }
            u[i + 12] = bytes(o.tint || o.paint || [1, 1, 1]); u[i + 13] = bytes(o.second || [0.05, 0.05, 0.06]); u[i + 14] = bytes(o.accent || [0.92, 0.92, 0.92]); u[i + 15] = bytes(o.tyre || [1, 1, 1]); set.cars[at] = o.car || null;
            var R = t.r * Math.max(s[0], s[1], s[2]) + tkFar(tkFar(t.mid[0], t.mid[1]), t.mid[2]);
            [o.x, o.y, o.z].forEach(function (v, q) { cell.lo[q] = Math.min(cell.lo[q], v - R); cell.hi[q] = Math.max(cell.hi[q], v + R); });
            at++;
          });
          cell.to = at; cell.at = [0, 1, 2].map(function (q) { return (cell.lo[q] + cell.hi[q]) / 2; }); cell.r = tkFar(tkFar(cell.hi[0] - cell.lo[0], cell.hi[1] - cell.lo[1]), cell.hi[2] - cell.lo[2]) / 2;
          set.cells.push(cell);
        }
        set.u = u; scenery.push(set);
      }
    })();
    await tkPause();

    // how dark it is under a car: how low its parts hang over each spot, blurred
    var UNDER = [3.2, 7];
    (function () {
      var w = 64, h = 140, low = new Float32Array(w * h).fill(9), body = things.body;
      function mark(t, ox, oy, oz, side) {
        var l = t.mesh.lods[t.mesh.lods.length - 1], d = models[0].data, v = new DataView(d.buffer, d.byteOffset + l.vertices), q = new DataView(d.buffer, d.byteOffset + l.indices), count = l.parts.reduce(function (m, p) { return Math.max(m, p.first + p.count); }, 0);
        function at(i) { var k = l.wide ? q.getUint32(i * 4, true) : q.getUint16(i * 2, true); return [0, 1, 2].map(function (c) { return (l.min[c] + v.getUint16(k * 24 + c * 2, true) / 65535 * (l.max[c] - l.min[c])); }); }
        for (var i = 0; i + 2 < count; i += 3) {
          var a = at(i), b = at(i + 1), c = at(i + 2), n = Math.min(40, Math.ceil(Math.max(tkFar(a[0] - b[0], a[2] - b[2]), tkFar(a[0] - c[0], a[2] - c[2]), tkFar(b[0] - c[0], b[2] - c[2])) / 0.04));
          for (var s = 0; s <= n; s++) for (var r = 0; r <= n - s; r++) {
            var p = n ? [0, 1, 2].map(function (e) { return a[e] + (b[e] - a[e]) * s / n + (c[e] - a[e]) * r / n; }) : a, X = Math.floor(((p[0] * side + ox) / UNDER[0] + 0.5) * w), Z = Math.floor(((p[2] + oz) / UNDER[1] + 0.5) * h);
            if (X >= 0 && Z >= 0 && X < w && Z < h) low[Z * w + X] = Math.min(low[Z * w + X], Math.max(0, p[1] + oy));
          }
        }
      }
      mark(body, 0, 0, 0, 1);
      ["fl", "fr", "rl", "rr"].forEach(function (k) { var a = body.anchors["hub_" + k]; if (a) mark(things[k[0] === "f" ? "wheel_front" : "wheel_rear"], a[0], a[1], a[2], k[1] === "l" ? 1 : -1); });
      function blur(s, r) {
        for (var axis = 0; axis < 2; axis++) {
          var o = new Float32Array(w * h), step = axis ? w : 1;
          for (var z = 0; z < h; z++) for (var x = 0; x < w; x++) { var t = 0, c = 0; for (var e = -r; e <= r; e++) { var q = (axis ? z : x) + e, g = r + 1 - Math.abs(e); c += g; if (q >= 0 && q < (axis ? h : w)) t += s[z * w + x + e * step] * g; } o[z * w + x] = t / c; }
          s = o;
        }
        return s;
      }
      var near = blur(low.map(function (y) { return Math.exp(-y * 9); }), 2), wide = blur(low.map(function (y) { return y < 5 ? Math.exp(-y * 1.6) : 0; }), 7), px = new Uint8Array(w * h);
      for (var i = 0; i < px.length; i++) { var x = i % w, z = Math.floor(i / w), rim = Math.min(1, Math.min(x, w - 1 - x, z, h - 1 - z) / 5); px[i] = 255 * Math.min(0.96, 1 - (1 - 0.85 * near[i]) * (1 - 0.75 * wide[i])) * rim; }
      things.under = texture(5, gl.TEXTURE_2D, gl.CLAMP_TO_EDGE); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, w, h, 0, gl.RED, gl.UNSIGNED_BYTE, px); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    })();
    var underVao = gl.createVertexArray(), underCopies = gl.createBuffer();
    gl.bindVertexArray(underVao); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-0.5, -0.5, -0.5, 0.5, 0.5, -0.5, 0.5, 0.5]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0); gl.bindBuffer(gl.ARRAY_BUFFER, underCopies);
    [5, 6, 7].forEach(function (i) { gl.enableVertexAttribArray(i); gl.vertexAttribDivisor(i, 1); gl.vertexAttribPointer(i, 4, gl.FLOAT, false, 48, (i - 5) * 16); }); gl.bindVertexArray(null);
    var sprayVao = gl.createVertexArray(), sprayCopies = gl.createBuffer();       // spray: the car's place, then km/h, followed, a seed
    gl.bindVertexArray(sprayVao); gl.bindBuffer(gl.ARRAY_BUFFER, sprayCopies);
    [5, 6, 7, 8].forEach(function (i) { gl.enableVertexAttribArray(i); gl.vertexAttribDivisor(i, 1); gl.vertexAttribPointer(i, 4, gl.FLOAT, false, 64, (i - 5) * 16); }); gl.bindVertexArray(null);

    // ---- numbers: the shape of each place comes from the model
    var decals = document.createElement("canvas"), pen = decals.getContext("2d"), places = {}, numbered = {}, count = 0, owns = 0;
    var decalMap = texture(UNITS.decals, gl.TEXTURE_2D, gl.CLAMP_TO_EDGE, true); gl.texStorage2D(gl.TEXTURE_2D, 12, gl.RGBA8, 4 * TK_BLOCK, 10 * TK_BLOCK);
    for (name in things) if (things[name].mesh) things[name].mesh.lods[0].parts.forEach(function (p) {
      var l = things[name].mesh.lods[0], d = models[things[name].car ? 0 : 1].data, place = p.material.replace("decal:", "");
      if (TK_PLACES.indexOf(place) < 0) return;
      // metres along u and v, from the edges that run along one of them
      var v = new DataView(d.buffer, d.byteOffset + l.vertices), q = new DataView(d.buffer, d.byteOffset + l.indices), U = [0, 0], V = [0, 0];
      function at(i) { var k = l.wide ? q.getUint32(i * 4, true) : q.getUint16(i * 2, true), o = []; for (var c = 0; c < 3; c++) o.push(l.min[c] + v.getUint16(k * 24 + c * 2, true) / 65535 * (l.max[c] - l.min[c])); for (c = 0; c < 2; c++) o.push(l.uvMin[c] + v.getUint16(k * 24 + 16 + c * 2, true) / 65535 * (l.uvMax[c] - l.uvMin[c])); return o; }
      for (var i = p.first; i < p.first + p.count; i += 3) for (var e = 0; e < 3; e++) {
        var a = at(i + e), b = at(i + (e + 1) % 3), m = tkFar(tkFar(a[0] - b[0], a[1] - b[1]), a[2] - b[2]), du = Math.abs(a[3] - b[3]), dv = Math.abs(a[4] - b[4]);
        if (du > 4 * dv) { U[0] += m; U[1] += du; } if (dv > 4 * du) { V[0] += m; V[1] += dv; }
      }
      places[place] = U[1] && V[1] ? U[0] / U[1] / (V[0] / V[1]) : 2;
    });
    // Gives each car and garage its block, and draws it when it is new or its livery has changed
    // (the logos load a moment later, and the main cars change with the chosen driver).
    function number(cars) {
      var news = false;
      cars.forEach(function (c) {
        if (!c.look) { c.block = 0; return; }
        var own = !!c.look.own && owns < 2 || numbered[c.key] && numbered[c.key].b >= 64, has = c.livery + " " + c.n;
        var slot = numbered[c.key] || (numbered[c.key] = {b: own ? 64 + owns++ : count++ % 32, has: ""});
        if (slot.has !== has) {
          var b = slot.b, size = own ? 2 * TK_BLOCK : TK_BLOCK, w = size / 2, h = size / 5; news = true; slot.has = has;
          decals.width = decals.height = size;      // this also clears it
          TK_PLACES.forEach(function (place, i) {
            var shape = places[place]; if (!shape) return;
            pen.save(); pen.beginPath(); pen.rect(i % 2 * w + 2, Math.floor(i / 2) * h + 2, w - 4, h - 4); pen.clip(); pen.imageSmoothingQuality = "high";
            pen.translate(i % 2 * w + 4, Math.floor(i / 2) * h + 4); pen.scale((w - 8) / (100 * shape), (h - 8) / 100); tkDecal(pen, place, c, 100 * shape, 100); pen.restore();
          });
          gl.activeTexture(gl.TEXTURE0 + UNITS.decals); gl.bindTexture(gl.TEXTURE_2D, decalMap); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
          gl.texSubImage2D(gl.TEXTURE_2D, 0, own ? (b - 64) * size : b % 4 * TK_BLOCK, own ? 8 * TK_BLOCK : Math.floor(b / 4) * TK_BLOCK, gl.RGBA, gl.UNSIGNED_BYTE, decals); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        }
        c.block = slot.b;
      });
      if (news) { gl.activeTexture(gl.TEXTURE0 + UNITS.decals); gl.bindTexture(gl.TEXTURE_2D, decalMap); gl.generateMipmap(gl.TEXTURE_2D); }
    }
    // ---- after dark: how lit each place is (a single dot of full light by day)
    var lightMap = texture(UNITS.lightMap, gl.TEXTURE_2D, gl.CLAMP_TO_EDGE), LAMP = [0, 0, 0, 0];
    if (hour.light) {
      var lm = tkLightMap(line, lanes, masts);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG16F, lm.size, lm.size, 0, gl.RG, gl.FLOAT, lm.data); LAMP = [lm.at[0], lm.at[1], 1 / lm.span, 1];
    } else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG16F, 1, 1, 0, gl.RG, gl.FLOAT, new Float32Array([1, 0]));
    // ---- under a roof: the tunnels (none: a single dot, and roof.w 0)
    // (it shares unit 13 with the finished scene, which only the last step reads)
    var roofMap = texture(UNITS.roofMap, gl.TEXTURE_2D, gl.CLAMP_TO_EDGE), ROOF = [0, 0, 0, 0];
    if (roofs.length) {
      var rm = tkRoofMap(roofs);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, rm.size, rm.size, 0, gl.RGBA, gl.FLOAT, rm.data); ROOF = [rm.at[0], rm.at[1], 1 / rm.span, 1];
    } else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, 1, 1, 0, gl.RGBA, gl.FLOAT, new Float32Array([0, 0, 0, 0]));
    await tkPause();
    var garages = [];                    // their blocks stay, so only the pictures change later
    scenery.forEach(function (s) {
      s.cars.forEach(function (c, i) { if (!c) return; number([c]); if (garages.indexOf(c) < 0) garages.push(c); s.u[i * 16 + 15] = bytes([1, 1, 1, (c.block || 0) / 255]); });
    });

    // ---- wait for the programs, then draw the sky once and work out how it lights things
    for (f = 0; together && f < 1500; f++) {
      var left = 0; for (name in G) if (!gl.getProgramParameter(G[name].p, together.COMPLETION_STATUS_KHR)) left++;
      if (!left || gone) break;
      await new Promise(function (go) { window.setTimeout(go, 10); });
    }
    if (gone) return null;
    for (name in G) ready(G[name]);
    var none = gl.createVertexArray(), fbo = gl.createFramebuffer();
    function whole() { gl.bindVertexArray(none); gl.drawArrays(gl.TRIANGLES, 0, 3); }
    gl.disable(gl.DEPTH_TEST); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    var skyMap = texture(UNITS.skyMap, gl.TEXTURE_2D, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R11F_G11F_B10F, 4096, 1024); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, skyMap, 0);
    var LOOK = [hour.light, hour.around, hour.tall, hour.glow];
    [G.thing, G.cut].forEach(function (g) { gl.useProgram(g.p); gl.uniform1f(g.U.town, hour.glow); });
    gl.useProgram(G.env.p); gl.uniform4fv(G.env.U.look, LOOK); gl.useProgram(G.ground.p); gl.uniform4fv(G.ground.U.look, LOOK); gl.uniform4fv(G.ground.U.sand, sand);
    gl.useProgram(G.sky.p); gl.uniform3fv(G.sky.U.S, hour.sun); gl.uniform4fv(G.sky.U.look, LOOK); gl.enable(gl.SCISSOR_TEST);
    for (f = 0; f < 4; f++) { gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.viewport(0, 0, 4096, 1024); gl.scissor(f * 1024, 0, 1024, 1024); whole(); gl.flush(); await tkPause(); }
    gl.disable(gl.SCISSOR_TEST);
    function cube(unit, size, levels) {
      var t = texture(unit, gl.TEXTURE_CUBE_MAP, gl.CLAMP_TO_EDGE); if (levels > 1) gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texStorage2D(gl.TEXTURE_CUBE_MAP, levels, gl.R11F_G11F_B10F, size, size); return t;
    }
    function faces(t, size, lod, rough) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.viewport(0, 0, size, size); gl.useProgram(G.env.p); gl.uniform1f(G.env.U.rough, rough);
      for (var i = 0; i < 6; i++) { gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_CUBE_MAP_POSITIVE_X + i, t, lod); gl.uniform1i(G.env.U.face, i); whole(); }
    }
    var first = cube(UNITS.irr, 256, 9); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_CUBE_MAP, null);
    faces(first, 256, 0, -1); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_CUBE_MAP, first); gl.generateMipmap(gl.TEXTURE_CUBE_MAP);
    var env = cube(UNITS.irr, 128, 6); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_CUBE_MAP, first);
    for (f = 0; f < 6; f++) faces(env, 128 >> f, f, f * f / 25);
    var irr = cube(UNITS.irr, 16, 1); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_CUBE_MAP, first); faces(irr, 16, 0, 2);
    gl.deleteTexture(first);

    // ---- shadow maps: a fine one round the car that is followed, a wide one for the scenery
    var SHADOWS = [[2048, 13, 0], [2048, 150, 1]].map(function (s) {
      var t = texture(UNITS["shade" + s[2]], gl.TEXTURE_2D, gl.CLAMP_TO_EDGE);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, s[0], s[0]); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL);
      var b = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, b); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, t, 0); gl.drawBuffers([gl.NONE]); gl.readBuffer(gl.NONE);
      return {t: t, b: b, size: s[0], r: s[1], unit: UNITS["shade" + s[2]]};
    });
    var sideways = tkUnit([SUN[2], 0, -SUN[0]]), upward = [SUN[1] * sideways[2], SUN[2] * sideways[0] - SUN[0] * sideways[2], -SUN[1] * sideways[0]];
    function shadowView(s, c) {          // looks along the sun at c, moved in whole steps so that edges do not swim
      function dot(a) { return a[0] * c[0] + a[1] * c[1] + a[2] * c[2]; }
      var step = 2 * s.r / s.size, a = Math.round(dot(sideways) / step) * step, b = Math.round(dot(upward) / step) * step, d = dot(SUN), k = 1 / s.r, deep = 1 / 260;
      return [sideways[0] * k, upward[0] * k, -SUN[0] * deep, 0, sideways[1] * k, upward[1] * k, -SUN[1] * deep, 0, sideways[2] * k, upward[2] * k, -SUN[2] * deep, 0, -a * k, -b * k, d * deep, 1];
    }
    var HALF = [0.5, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0.5, 0, 0.5, 0.5, 0.5, 1], NOWHERE = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 9, 0, 1];

    // ---- where pictures are drawn before they reach the canvas
    var samples = Math.min(4, gl.getParameter(gl.MAX_SAMPLES)), target = null;
    function targets(w, h) {
      if (target && target.w === w && target.h === h) return target;
      if (target) { target.gone.forEach(function (t) { gl.deleteTexture(t); }); target.rb.forEach(function (r) { gl.deleteRenderbuffer(r); }); [target.ms, target.one, target.glow[0].b, target.glow[1].b].forEach(function (b) { gl.deleteFramebuffer(b); }); }
      var o = {w: w, h: h, gone: [], rb: [], ms: gl.createFramebuffer(), one: gl.createFramebuffer()};
      gl.bindFramebuffer(gl.FRAMEBUFFER, o.ms);
      [[gl.RGBA8, gl.COLOR_ATTACHMENT0], [gl.DEPTH_COMPONENT24, gl.DEPTH_ATTACHMENT]].forEach(function (a) { var r = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, r); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, a[0], w, h); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, a[1], gl.RENDERBUFFER, r); o.rb.push(r); });
      function plain(unit, format, pw, ph) { var t = texture(unit, gl.TEXTURE_2D, gl.CLAMP_TO_EDGE); gl.texStorage2D(gl.TEXTURE_2D, 1, format, pw, ph); o.gone.push(t); return t; }
      o.scene = plain(UNITS.scene, gl.RGBA8, w, h); o.depth = plain(UNITS.depth, gl.DEPTH_COMPONENT24, w, h);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.bindFramebuffer(gl.FRAMEBUFFER, o.one); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, o.scene, 0); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, o.depth, 0);
      o.gw = Math.max(1, w >> 2); o.gh = Math.max(1, h >> 2);
      o.glow = [0, 1].map(function () { var t = plain(UNITS.glow, gl.RGBA8, o.gw, o.gh), b = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, b); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); return {t: t, b: b}; });
      return target = o;
    }
    function bind(unit, kind, t) { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(kind, t); }

    // ---- choosing what to draw
    function reset() { for (var i = 0; i < used.length; i++) used[i].n = 0; used.length = 0; }
    function copy(l, u, i) {             // one more copy of a level: 16 numbers from u at i
      if (!l.n) used.push(l);
      if (l.n === l.room) { l.room *= 2; var big = new Float32Array(16 * l.room), bits = new Uint32Array(big.buffer); bits.set(l.u); l.f = big; l.u = bits; }
      for (var k = 0, o = l.n++ * 16; k < 16; k++) l.u[o + k] = u[i + k];
    }
    function pick(t, size, coarser) {    // size: the thing's radius as a share of half the picture's height
      var k = size > (t.car ? 0.42 : 0.3) ? 0 : size > (t.car ? 0.1 : 0.06) ? 1 : 2;
      return t.lods[Math.min(t.lods.length - 1, k + coarser)];
    }
    // dark: for the shadows of the lamps above, which the masts and street lights themselves do not cast
    function choose(planes, eye, t, cut, coarser, dark) {       // the scenery that this camera (or the sun) sees
      for (var i = 0; i < scenery.length; i++) {
        var set = scenery[i], th = set.t, f = set.f;
        if (dark && TK_LIT.indexOf(th.name) >= 0) continue;
        for (var c = 0; c < set.cells.length; c++) {
          var cell = set.cells[c], d = tkFar(tkFar(cell.at[0] - eye[0], cell.at[1] - eye[1]), cell.at[2] - eye[2]) - cell.r;
          if ((d > 0 && th.r * t / d < cut) || !tkSees(planes, cell.at[0], cell.at[1], cell.at[2], cell.r)) continue;
          for (var q = cell.from; q < cell.to; q++) {
            var o = q * 16, x = f[o + 3] + f[o + 1] * th.mid[1], y = f[o + 7] + f[o + 5] * th.mid[1], z = f[o + 11] + f[o + 9] * th.mid[1], far = tkFar(tkFar(x - eye[0], y - eye[1]), z - eye[2]), size = th.r * f[o + 5] * t / Math.max(far, 0.1);
            if (size < cut || !tkSees(planes, x, y, z, (th.r + Math.abs(th.mid[2]) + Math.abs(th.mid[0])) * 1.3)) continue;
            copy(pick(th, size, coarser), set.u, o);
          }
        }
      }
    }
    var one = new Float32Array(16), oneU = new Uint32Array(one.buffer), HUBS = ["hub_fl", "hub_fr", "hub_rl", "hub_rr"];
    function rows(M) { for (var r = 0; r < 3; r++) for (var c = 0; c < 4; c++) one[r * 4 + c] = M[c * 4 + r]; }
    function chooseCars(list, planes, eye, t, cut, coarser) {
      list.forEach(function (o) {
        var c = o.c, far = tkFar(tkFar(c.x - eye[0], c.y - eye[1]), c.z - eye[2]), size = 2.8 * t / Math.max(far, 0.1);
        if (size < cut || !tkSees(planes, c.x, c.y + 0.5, c.z, 3.2)) return;
        oneU[12] = bytes(c.paint); oneU[13] = bytes(c.second || [0.05, 0.05, 0.06]); oneU[14] = bytes(c.accent || [0.92, 0.92, 0.92]); oneU[15] = bytes([c.tyre[0], c.tyre[1], c.tyre[2], (c.block || 0) / 255]);
        var body = pick(things.body, size, coarser);
        rows(o.M); copy(body, oneU, 0);
        if (body === things.body.lods[0]) o.extras.forEach(function (e) { rows(e[1]); copy(e[0].lods[0], oneU, 0); });
        o.wheels.forEach(function (w, i) { rows(w); copy(pick(i < 2 ? things.wheel_front : things.wheel_rear, size, coarser), oneU, 0); });
      });
    }
    // Things that move or change with the chosen driver (the pit's team parts, the crew): a list like
    // tkDress's, with paint, second, accent, tyre and car (for numbers and logos) where they have them.
    function chooseProps(props, planes, eye, t, cut, coarser) {
      for (var i = 0; i < props.length; i++) {
        var o = props[i], th = things[o.mesh];
        if (!th) continue;
        var sc = typeof o.scale === "number" ? [o.scale, o.scale, o.scale] : o.scale, big = Math.max(sc[0], sc[1], sc[2]), y = o.y + th.mid[1] * sc[1];
        var far = tkFar(tkFar(o.x - eye[0], y - eye[1]), o.z - eye[2]), size = th.r * big * t / Math.max(far, 0.1);
        if (size < cut || !tkSees(planes, o.x, y, o.z, (th.r + Math.abs(th.mid[0]) + Math.abs(th.mid[2])) * big * 1.3)) continue;
        var M = tkPlace({hx: Math.sin(o.heading), hz: Math.cos(o.heading), slope: o.slope || 0, roll: 0, x: o.x, y: o.y, z: o.z});
        for (var r = 0; r < 3; r++) { one[r * 4] = M[r] * sc[0]; one[r * 4 + 1] = M[4 + r] * sc[1]; one[r * 4 + 2] = M[8 + r] * sc[2]; one[r * 4 + 3] = M[12 + r]; }
        var tyre = o.tyre || [1, 1, 1];
        oneU[12] = bytes(o.paint || o.tint || [1, 1, 1]); oneU[13] = bytes(o.second || [0.05, 0.05, 0.06]); var ac = o.accent || [0.92, 0.92, 0.92]; oneU[14] = bytes([ac[0], ac[1], ac[2], o.paint ? 0 : 1]); oneU[15] = bytes([tyre[0], tyre[1], tyre[2], (o.car && o.car.block || 0) / 255]);
        copy(pick(th, size, coarser), oneU, 0);
      }
    }
    // Parts of the car that its file may have: the uprights turn with the front wheels, the steering
    // wheel about its own axis, about four and a half times as far, easing into its stop at 150 degrees
    // (its top goes to the side the car turns to); the forearms follow the hands.
    function extras(c, M, M0) {
      var out = [], A = things.body.anchors, cs = Math.cos(c.steer), ss = Math.sin(c.steer), u = A.steer_axis;
      [["upright_fl", A.hub_fl], ["upright_fr", A.hub_fr]].forEach(function (p) {
        if (things[p[0]] && p[1]) out.push([things[p[0]], tkMul(M0, [cs, 0, -ss, 0, 0, 1, 0, 0, ss, 0, cs, 0, p[1][0], p[1][1], p[1][2], 1])]);
      });
      if (things.steering && A.steer && u) {
        var a = 2.618 * Math.tanh(4.5 * c.steer / 2.618) * (u[2] > 0 ? -1 : 1), k = Math.cos(a), s = Math.sin(a), q = 1 - k, x = u[0], y = u[1], z = u[2];
        out.push([things.steering, tkMul(M, [k + x * x * q, y * x * q + z * s, z * x * q - y * s, 0, x * y * q - z * s, k + y * y * q, z * y * q + x * s, 0,
          x * z * q + y * s, y * z * q - x * s, k + z * z * q, 0, A.steer[0], A.steer[1], A.steer[2], 1])]);
        ["l", "r"].forEach(function (side) {     // each forearm from its elbow to its wrist, which turns with the wheel
          var m = things["forearm_" + side], e = A["elbow_" + side], w0 = A["wrist_" + side];
          if (!m || !e || !w0) return;
          var d = [w0[0] - A.steer[0], w0[1] - A.steer[1], w0[2] - A.steer[2]], w = [
            A.steer[0] + (k + x * x * q) * d[0] + (x * y * q - z * s) * d[1] + (x * z * q + y * s) * d[2],
            A.steer[1] + (y * x * q + z * s) * d[0] + (k + y * y * q) * d[1] + (y * z * q - x * s) * d[2],
            A.steer[2] + (z * x * q - y * s) * d[0] + (z * y * q + x * s) * d[1] + (k + z * z * q) * d[2]];
          function frame(to) {
            var Z = tkUnit([to[0] - e[0], to[1] - e[1], to[2] - e[2]]), X = tkUnit([Z[2], 0, -Z[0]]);
            return [X, [Z[1] * X[2] - Z[2] * X[1], Z[2] * X[0] - Z[0] * X[2], Z[0] * X[1] - Z[1] * X[0]], Z];
          }
          var f0 = frame(w0), f1 = frame(w), st = tkFar(tkFar(w[0] - e[0], w[1] - e[1]), w[2] - e[2]) / tkFar(tkFar(w0[0] - e[0], w0[1] - e[1]), w0[2] - e[2]), L = [];
          for (var j = 0; j < 3; j++) for (var i = 0; i < 3; i++) L.push(f1[0][i] * f0[0][j] + f1[1][i] * f0[1][j] + st * f1[2][i] * f0[2][j]);
          out.push([m, tkMul(M, [L[0], L[1], L[2], 0, L[3], L[4], L[5], 0, L[6], L[7], L[8], 0, e[0], e[1], e[2], 1])]);
        });
      }
      return out;
    }
    // each level's copies go into room made once (and again only when it grows), not a new buffer every picture
    function send() {
      for (var i = 0; i < used.length; i++) {
        var l = used[i]; gl.bindBuffer(gl.ARRAY_BUFFER, l.copies);
        if (l.made !== l.room) { l.made = l.room; gl.bufferData(gl.ARRAY_BUFFER, l.f.byteLength, gl.DYNAMIC_DRAW); }
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, l.f, 0, l.n * 16);
      }
    }
    function drawPart(l, p) { gl.drawElementsInstanced(gl.TRIANGLES, p.count, l.wide, p.first, l.n); }
    function shape(U, l) { gl.uniform3fv(U.pMin, l.l.min); gl.uniform3fv(U.pSize, l.size); gl.uniform4fv(U.uvBox, l.uv); }
    function things3d(P, pass) {
      gl.useProgram(P.p); var U = P.U, last = null, two = null;
      for (var i = 0; i < used.length; i++) {
        var l = used[i], on = false;
        for (var k = 0; k < l.parts.length; k++) {
          var p = l.parts[k], m = p.m;
          if (p.pass !== pass) continue;
          if (!on) { on = true; gl.bindVertexArray(l.vao); shape(U, l); gl.uniform1f(U.still, l.car ? 0 : 1); gl.uniform1f(U.thin, l.thin ? 1 : 0); gl.uniform1f(U.slab, l.slab || 0); }
          if (m !== last) {
            last = m;
            if (m.two !== two) { two = m.two; if (two) gl.disable(gl.CULL_FACE); else gl.enable(gl.CULL_FACE); }
            var lamp = lamps[m.name], glow = (lamp === undefined ? m.pbr[3] : m.pbr[3] * lamp) * (m.name === "rain_light" ? flash : 1);
            if (m.hour !== undefined) glow = m.hour < 0 ? -1 : glow * m.hour;            // lamps lit by the hour (-1: off, a dull lens)
            gl.uniform1i(U.kind, m.kind); gl.uniform1f(U.shifts, m.shift ? dash.lit : -1); gl.uniform4fv(U.base, m.base); gl.uniform4f(U.pbr, m.pbr[0], m.pbr[1], m.pbr[2], glow); gl.uniform4f(U.has, m.albedo ? 1 : 0, m.normals ? 1 : 0, m.orm ? 1 : 0, m.mask ? 1 : 0);
            gl.uniform2fv(U.repeat, m.repeat); if (m.cell) gl.uniform4fv(U.cell, m.cell);
            bind(5, gl.TEXTURE_2D, m.albedo || white); bind(6, gl.TEXTURE_2D, m.normals || white); bind(7, gl.TEXTURE_2D, m.orm || white); bind(8, gl.TEXTURE_2D, m.mask || white);
          }
          drawPart(l, p);
        }
      }
      gl.enable(gl.CULL_FACE);
    }
    function ground(planes, deck) {      // deck: only the bridges
      gl.bindVertexArray(groundVao);
      for (var i = 0; i < land.chunks.length; i++) { var c = land.chunks[i]; if ((!deck || c.deck) && tkSees(planes, c.at[0], c.at[1], c.at[2], c.r)) gl.drawElements(gl.TRIANGLES, c.count, gl.UNSIGNED_INT, c.first * 4); }
    }

    // ---- speed: pictures that take too long get fewer dots, in the end fewer shadows (tkPace).
    // each: [share of the dots, wide shadows, how far the scenery reaches, glow and blur, soft (9-tap) near
    // shadows, wide shadows redrawn every n-th picture]. The step reached is kept for the next play, and
    // for the next visit (localStorage); a picture that holds still always gets the first.
    var STEPS = [[1, 1, 1, 1, 1, 1], [0.85, 1, 1, 1, 1, 1], [0.72, 1, 0.8, 1, 1, 1], [0.6, 1, 0.65, 1, 1, 1],
      [0.6, 1, 0.65, 0, 1, 1], [0.6, 1, 0.65, 0, 0, 1], [0.6, 1, 0.65, 0, 0, 2], [0.6, 0, 0.5, 0, 0, 1]];
    var stored = null;
    try { stored = window.localStorage.getItem("tk-step"); } catch (e) {}
    var speed = {pace: tkPaceStart(stored, STEPS.length - 1), last: 0, times: [], frame: 0};
    speed.level = speed.pace.level;
    function measure(now) {
      var dt = now - speed.last; speed.last = now;
      if (!(dt > 0 && dt < 250)) { speed.times.length = 0; return; }
      speed.times.push(dt);
      if (speed.times.length < 24) return;
      var mid = speed.times.slice().sort(function (a, b) { return a - b; })[14], was = speed.level; speed.times.length = 0;
      speed.level = tkPace(speed.pace, mid).level;
      if (speed.level !== was) try { window.localStorage.setItem("tk-step", String(speed.level)); } catch (e) {}
    }
    var black = flat(0, 0, 0, 255);

    var lamps = {};                      // {material: share of its light}, from cam.lamps
    var flash = 1;                       // the red rain light: steady when dry, flashing (4 a second) in the rain
    var frame = new Float32Array(76), ubo = gl.createBuffer(); gl.bindBuffer(gl.UNIFORM_BUFFER, ubo); gl.bufferData(gl.UNIFORM_BUFFER, 304, gl.DYNAMIC_DRAW); gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, ubo);
    gl.enable(gl.CULL_FACE); gl.depthFunc(gl.LEQUAL);
    var radius = [things.wheel_front, things.wheel_rear].map(function (w) { return w.mesh.lods[0].max[1]; });

    // every picture is drawn with once before the view is shown: the card readies a picture when it is
    // first used, and otherwise the first seconds of play stall each time new scenery comes into sight
    var warm = gl.createFramebuffer(), dot = texture(5, gl.TEXTURE_2D, gl.CLAMP_TO_EDGE); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 4, 4, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, warm); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, dot, 0);
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.viewport(0, 0, 4, 4); gl.useProgram(G.glow.p);
    gl.uniform2f(G.glow.U.way, 0.25, 0.25); gl.uniform2f(G.glow.U.part, 1, 1); gl.uniform1f(G.glow.U.first, 1);
    var all = [things.under, dash.t, black, white, lightMap]; for (name in pictures) all.push(pictures[name]);
    all.filter(Boolean).forEach(function (t, k) { bind(UNITS.scene, gl.TEXTURE_2D, t); whole(); if (k % 16 === 15) gl.flush(); });
    // and every model once, squeezed to a point (no copy has a place yet), so its buffers are on the card too
    gl.useProgram(G.cast.p); gl.uniformMatrix4fv(G.cast.U.press, false, new Float32Array(16)); var k0 = 0;
    for (name in things) (things[name].lods || []).forEach(function (l) {
      if (!l.cast.length) return;
      gl.bindVertexArray(l.vao); gl.bindBuffer(gl.ARRAY_BUFFER, l.copies); gl.bufferData(gl.ARRAY_BUFFER, l.f.byteLength, gl.DYNAMIC_DRAW); l.made = l.room; shape(G.cast.U, l);
      l.cast.forEach(function (p) { gl.drawElementsInstanced(gl.TRIANGLES, p.count, l.wide, p.first, 1); });
      if (++k0 % 24 === 0) gl.flush();
    });
    gl.bindVertexArray(null);
    var fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0); gl.flush(); bind(UNITS.scene, gl.TEXTURE_2D, null);
    for (var wait = 0; wait < 300 && gl.getSyncParameter(fence, gl.SYNC_STATUS) !== gl.SIGNALED; wait++) await new Promise(function (go) { window.setTimeout(go, 10); });
    gl.deleteSync(fence); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.deleteFramebuffer(warm); gl.deleteTexture(dot);
    if (gone) return null;

    // the page's own clock (seconds of the race) for what moves on its own: water, lit skins; it stands still
    // while paused, and a capture taken frame by frame repeats exactly. (The track view gives it as cam.t; the
    // slider is for a caller that does not.)
    var slider = document.getElementById("tk-time");
    paint.eye = things.body.anchors.eye;      // the driver's eyes, for the onboard camera
    return paint;
    function clock(cam) { return (cam.t !== undefined ? +cam.t : slider ? +slider.value : 0) % 3600 || 0; }
    function paint(box, cam, cars, focus, live, now) {
      live = live && !paint.steady && !window.TK_STEADY;
      if (live && box[0] === 0) measure(now);
      if (box[0] === 0) speed.frame++;
      paint.level = !live ? 0 : window.TK_STEP >= 0 && window.TK_STEP < STEPS.length ? window.TK_STEP | 0 : speed.level;     // TK_STEP: to try one step
      lamps = cam.lamps || {};
      if (focus && (cam.near < 0.1 || tkFar(cam.eye[0] - focus.x, cam.eye[2] - focus.z) < 14)) dash.show(focus);
      var q = STEPS[paint.level], w = Math.max(2, Math.round(box[2] * q[0])), h = Math.max(2, Math.round(box[3] * q[0])), T = targets(target && target.h === h && target.w >= w && target.w < w + 4 ? target.w : w, h);
      var aspect = box[2] / box[3], view = tkEye(cam.eye, cam.to, cam.fov, aspect, cam.near), planes = tkPlanes(view), t = 1 / Math.tan(cam.fov / 2), eye = cam.eye, i;
      [G.thing, G.cut].forEach(function (g) { gl.useProgram(g.p); gl.uniform1f(g.U.pix, 2 / (t * h)); });     // for strips kept a few pixels deep
      var props = cam.props || [], owners = [];
      props.forEach(function (o) { if (o.car && owners.indexOf(o.car) < 0) owners.push(o.car); });
      number(cars.concat(garages, owners));
      var f0 = focus || {x: eye[0], z: eye[2]}, list = cars.filter(function (c) { return tkFar(c.x - eye[0], c.z - eye[2]) < 2500; }).map(function (c) {
        var M0 = tkPlace({x: c.x, y: c.y, z: c.z, hx: c.hx, hz: c.hz, slope: c.slope, roll: 0});
        var M = tkPlace(c), close = tkFar(c.x - eye[0], c.z - eye[2]) < 7 * t || tkFar(c.x - f0.x, c.z - f0.z) < 20;
        return {c: c, M: M, M0: M0, extras: close ? extras(c, M, M0) : [], wheels: HUBS.map(function (k, i) {
          var a = things.body.anchors[k] || [i % 2 ? -0.8 : 0.8, 0.36, i < 2 ? 1.8 : -1.8], r = i < 2 ? 0 : 1, left = i % 2 ? -1 : 1, turn = (i < 2 ? c.steer : 0) + (left < 0 ? Math.PI : 0), spin = c.spin * 0.36 / radius[r] * left;
          var cs = Math.cos(turn), ss = Math.sin(turn), ca = Math.cos(spin), sa = Math.sin(spin);
          return tkMul(M0, [cs, 0, -ss, 0, ss * sa, ca, cs * sa, 0, ss * ca, -sa, cs * ca, 0, a[0], a[1], a[2], 1]);
        })};
      });

      // the two shadow maps
      var shade = [], f = focus || {x: eye[0], y: eye[1], z: eye[2]}, dx = cam.to[0] - eye[0], dz = cam.to[2] - eye[2], dl = tkFar(dx, dz) || 1;
      gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.depthMask(true); gl.disable(gl.CULL_FACE); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1.5, 2);
      SHADOWS.forEach(function (s, k) {
        if (k && q[5] > 1 && s.kept && speed.frame % q[5] && s.box === box[0]) { shade.push(s.kept); return; }      // the scenery stands still
        var ahead = k && !cam.still ? 90 : 0, m = shadowView(s, [f.x + dx / dl * ahead, f.y, f.z + dz / dl * ahead]); shade.push(tkTimes(HALF, m));
        bind(s.unit, gl.TEXTURE_2D, null);
        s.kept = q[5] > 1 ? shade[k] : null; s.box = box[0];
        if (!q[1] && k || hour.light && !k) return;          // after dark only the wide map is read (sunlit)
        gl.bindFramebuffer(gl.FRAMEBUFFER, s.b); gl.viewport(0, 0, s.size, s.size); gl.clear(gl.DEPTH_BUFFER_BIT);
        var p = tkPlanes(m), flat32 = new Float32Array(m); reset();
        chooseCars(list, p, k ? eye : [f.x, f.y, f.z], k ? 2 : 30, 0.01, k ? 1 : 0);
        choose(p, [f.x, f.y, f.z], k ? 3 : 8, 0.006, k ? 1 : 0, hour.light > 0); chooseProps(props, p, [f.x, f.y, f.z], k ? 3 : 8, 0.006, k ? 1 : 0); send();
        // after dark leaves, fences and crowds cast nothing: many lamps all round leave no shadow of them to see
        (hour.light ? [[G.cast, false]] : [[G.cast, false], [G.castCut, true]]).forEach(function (a) {
          gl.useProgram(a[0].p); gl.uniformMatrix4fv(a[0].U.press, false, flat32);
          for (i = 0; i < used.length; i++) {
            var l = used[i], on = false;
            if (!a[1]) {
              if (l.cast.length) { gl.bindVertexArray(l.vao); shape(a[0].U, l); l.cast.forEach(function (p) { drawPart(l, p); }); }
              continue;
            }
            l.parts.forEach(function (p) {
              if ((p.m.kind === 5) !== a[1] || p.m.kind === 7 || p.m.kind === 4 || p.m.blend) return;
              if (!on) { on = true; gl.bindVertexArray(l.vao); shape(a[0].U, l); }
              gl.uniform2fv(a[0].U.repeat, p.m.repeat); if (a[1]) bind(5, gl.TEXTURE_2D, p.m.albedo || white);
              drawPart(l, p);
            });
          }
        });
        gl.useProgram(G.castGround.p); gl.uniformMatrix4fv(G.castGround.U.press, false, flat32); ground(p, true);
      });
      gl.disable(gl.POLYGON_OFFSET_FILL); gl.enable(gl.CULL_FACE);
      SHADOWS.forEach(function (s) { bind(s.unit, gl.TEXTURE_2D, s.t); });

      // what every shader knows
      // the rain (cam.rain, cam.wet, 0 to 1, eased by the page) and the grey sky (the setting's overcast, or the rain's):
      // the sun weaker, the picture a little brighter to make up for it, the air thicker; all as before when dry
      var wetR = tkClamp01(cam.rain), wetW = tkClamp01(cam.wet), wetG = Math.max(OVERCAST, Math.min(1, wetR * 1.6)), keyC = hour.keyC, exposure = hour.exposure, haze = hour.haze;
      if (wetG > 0) { keyC = keyC.map(function (k) { return k * (1 - 0.82 * wetG); }); exposure *= 1 + 0.32 * wetG; }
      if (wetR > 0) haze += 0.0032 * wetR;
      flash = wetR > 0 ? 1 + wetR * ((clock(cam) * 4) % 1 < 0.5 ? 0.6 : -0.85) : 1;
      frame.set(view, 0); frame.set(shade[0], 16); frame.set(q[1] ? shade[1] : NOWHERE, 32); frame.set([eye[0], eye[1], eye[2], 1, SUN[0], SUN[1], SUN[2], 0, keyC[0], keyC[1], keyC[2], q[4] ? 0 : 1, haze, exposure, cam.near < 0.1 ? 0 : 6.5, clock(cam)], 48); frame.set(LAMP, 64); frame.set(ROOF, 68);
      frame.set([wetR, wetW, wetG, 0], 72);
      gl.bindBuffer(gl.UNIFORM_BUFFER, ubo); gl.bufferSubData(gl.UNIFORM_BUFFER, 0, frame);
      bind(UNITS.env, gl.TEXTURE_CUBE_MAP, env); bind(UNITS.irr, gl.TEXTURE_CUBE_MAP, irr); bind(UNITS.lightMap, gl.TEXTURE_2D, lightMap); bind(UNITS.roofMap, gl.TEXTURE_2D, roofMap);

      gl.bindFramebuffer(gl.FRAMEBUFFER, T.ms); gl.viewport(0, 0, w, h); gl.clear(gl.DEPTH_BUFFER_BIT);
      reset(); chooseCars(list, planes, eye, t, 0.004, 0); choose(planes, eye, t * q[2], 0.0035, 0); chooseProps(props, planes, eye, t * q[2], 0.0035, 0); send();
      things3d(G.thing, 0);
      gl.useProgram(G.ground.p); gl.uniform1f(G.ground.U.still, 1); gl.uniform1fv(G.ground.U["tiles[0]"], tiles);
      gl.uniform4f(G.ground.U.pit, plan ? plan.b : 1, plan && plan.pave ? plan.pave[0] : 0, plan && plan.pave ? plan.pave[1] : 0, plan && plan.pave ? TK_FRONT + 1.2 - 5.2 : 0);
      gl.uniform4fv(G.ground.U.edge, plan ? plan.lines : [0, 0, 0, 0]); ground(planes, false);
      // the sky, where nothing else is
      var undo = tkUndo(view); gl.depthMask(false); gl.useProgram(G.back.p); gl.uniformMatrix4fv(G.back.U.undo, false, new Float32Array(undo)); gl.disable(gl.CULL_FACE); whole();
      // dark patches under the cars
      gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(-2, -4);
      var flatRows = new Float32Array(list.length * 12); list.forEach(function (o, i) { for (var r = 0; r < 3; r++) for (var c = 0; c < 4; c++) flatRows[i * 12 + r * 4 + c] = o.M0[c * 4 + r]; });
      gl.useProgram(G.under.p); gl.uniform2fv(G.under.U.size, UNDER); bind(5, gl.TEXTURE_2D, things.under); gl.bindBuffer(gl.ARRAY_BUFFER, underCopies); gl.bufferData(gl.ARRAY_BUFFER, flatRows, gl.DYNAMIC_DRAW); gl.bindVertexArray(underVao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, list.length);
      gl.disable(gl.POLYGON_OFFSET_FILL); gl.disable(gl.BLEND); gl.depthMask(true);
      // leaves and fences: their edges are spread over the dots' samples
      gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE); gl.colorMask(true, true, true, false); things3d(G.cut, 1); gl.colorMask(true, true, true, true); gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE);
      gl.enable(gl.BLEND); gl.depthMask(false); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(-1, -2); things3d(G.thing, 2); gl.disable(gl.POLYGON_OFFSET_FILL); things3d(G.thing, 3); things3d(G.cut, 4); gl.depthMask(true); gl.disable(gl.BLEND);
      if (wetW > 0 && list.length) {                 // spray, over all the rest (its alpha leaves the scene's alone)
        var sprayRows = new Float32Array(list.length * 16), rl = Math.hypot(view[0], view[4], view[8]) || 1, ul = Math.hypot(view[1], view[5], view[9]) || 1;
        list.forEach(function (o, i) { for (var r = 0; r < 3; r++) for (var c = 0; c < 4; c++) sprayRows[i * 16 + r * 4 + c] = o.M0[c * 4 + r]; sprayRows[i * 16 + 12] = o.c.kmh || 0; sprayRows[i * 16 + 13] = o.c === focus ? 2 : o.c.main ? 1 : 0; sprayRows[i * 16 + 14] = i * 3.17; });
        gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE); gl.depthMask(false);
        gl.useProgram(G.spray.p); gl.uniform3f(G.spray.U.right, view[0] / rl, view[4] / rl, view[8] / rl); gl.uniform3f(G.spray.U.up, view[1] / ul, view[5] / ul, view[9] / ul);
        gl.uniform3fv(G.spray.U.tone, hour.light ? [0.3, 0.31, 0.33] : [0.78, 0.8, 0.83]);
        gl.bindBuffer(gl.ARRAY_BUFFER, sprayCopies); gl.bufferData(gl.ARRAY_BUFFER, sprayRows, gl.DYNAMIC_DRAW); gl.bindVertexArray(sprayVao); gl.drawArraysInstanced(gl.TRIANGLES, 0, 42, list.length);
        gl.depthMask(true); gl.disable(gl.BLEND);
      }

      // to one sample a dot, then the glow, then the canvas
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, T.ms); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, T.one);
      gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT, gl.NEAREST);
      gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE);
      var pw = w / T.w; gl.useProgram(G.glow.p); gl.viewport(0, 0, T.gw, T.gh); bind(UNITS.glow, gl.TEXTURE_2D, null);
      if (q[3]) [[T.scene, 1 / T.w, 1 / T.h, 1, 0], [T.glow[0].t, 1 / T.gw, 0, 0, 1], [T.glow[1].t, 0, 1 / T.gh, 0, 0]].forEach(function (g) { bind(UNITS.scene, gl.TEXTURE_2D, g[0]); gl.bindFramebuffer(gl.FRAMEBUFFER, T.glow[g[4]].b); gl.uniform2f(G.glow.U.way, g[1], g[2]); gl.uniform2f(G.glow.U.part, 1, 1); gl.uniform1f(G.glow.U.first, g[3]); whole(); });
      // where everything was a moment ago (a 1/110 s exposure): the car's own speed gives it, so a still has it too
      var go = q[3] && focus && focus.kmh > 5 ? focus.kmh / 3.6 / 110 : 0, back = go ? [focus.hx * go, focus.slope * go, focus.hz * go] : [0, 0, 0];
      var then = tkTimes(tkEye(cam.still ? eye : [eye[0] - back[0], eye[1] - back[1], eye[2] - back[2]], [cam.to[0] - back[0], cam.to[1] - back[1], cam.to[2] - back[2]], cam.fov, aspect, cam.near), undo);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(box[0], box[1], box[2], box[3]); gl.useProgram(G.last.p);
      bind(UNITS.scene, gl.TEXTURE_2D, T.scene); bind(UNITS.depth, gl.TEXTURE_2D, T.depth); bind(UNITS.glow, gl.TEXTURE_2D, q[3] ? T.glow[0].t : black);
      gl.uniformMatrix4fv(G.last.U.then, false, new Float32Array(then)); gl.uniform4f(G.last.U.part, pw, 1, 0, 0); gl.uniform2f(G.last.U.pixel, 1 / T.w, 1 / T.h); gl.uniform1f(G.last.U.rush, go); gl.uniform1f(G.last.U.bloom, hour.light ? 0.7 : 0.35); gl.uniform1f(G.last.U.grain, (focus ? Math.abs(focus.x * 7.13 + focus.z * 3.7) : 0) % 1);
      gl.uniformMatrix4fv(G.last.U.seen, false, new Float32Array(view)); gl.uniformMatrix4fv(G.last.U.unseen, false, new Float32Array(undo)); gl.uniform4f(G.last.U.wetE, eye[0], eye[1], eye[2], wetW > 0 ? 1 : 0);
      var ahead = focus ? [eye[0] + focus.hx * 1000, eye[1], eye[2] + focus.hz * 1000] : eye, cw = view[3] * ahead[0] + view[7] * ahead[1] + view[11] * ahead[2] + view[15];
      var streams = !cam.still && focus && cw > 1 ? Math.min(1, focus.kmh / 230) : 0;
      gl.uniform4f(G.last.U.rainA, wetR, clock(cam) % 600, streams, aspect);
      gl.uniform2f(G.last.U.foe, streams ? (view[0] * ahead[0] + view[4] * ahead[1] + view[8] * ahead[2] + view[12]) / cw : 0, streams ? (view[1] * ahead[0] + view[5] * ahead[1] + view[9] * ahead[2] + view[13]) / cw : 0);
      whole();
      return view;
    }
  }
"""


def _shader_js() -> str:
    """The shaders as a JavaScript object (they have no backticks, dollars or backslashes)."""
    return "  var TK_SHADERS = {\n" + ",\n".join(
        f"{name}: `{text.strip()}\n`" for name, text in _SHADERS.items()) + "\n  };\n"


GL_JS = WORLD_JS + _shader_js() + _GL_JS
