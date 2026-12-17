"""The circuit's shape, from OpenF1's car positions, for the page's track view.

OpenF1 has every car's position (about 4 a second, in tenths of a metre, with
height) and its speed. This module takes one real lap, the race's fastest (or the
next driver's best, if its positions are missing), and
one real green-flag pit stop, the one with the middle pit-lane time, and turns
them into:

- the lap as points at equal time steps, in metres, with the car's speed, and
- the drive through the pit lane, split where the in-lap ends (the line).

The view draws both cars with these. A simulated lap is the real lap stretched
to the simulated lap time, so the shape of a lap (where it is fast and slow)
is real and the lap time is the model's.

Downloads up to three small pieces per race (positions and speeds over one
lap, positions over one stop), cached like the rest.

    from f1sim.track import build_track
    track = build_track(race, client)     # raises ValueError if it cannot
"""

from __future__ import annotations

import bisect
import math
from datetime import datetime, timedelta
from statistics import median

from f1sim.data import OpenF1Client, Race
from f1sim.tyres import neutral_laps

STEP = 0.2             # seconds between the points of the lap and the pit lane
PAD = 2.0              # seconds of positions fetched on each side of the lap
PIT_PAD = 50.0         # ... and on each side of the line on the pit stop
ON_TRACK = 7.0         # metres: closer to the lap's line than this is on the track
STOPPED = 1.5          # metres moved in a second: less is standing still
MIN_POINTS = 100       # a lap with fewer positions is not drawn
MAX_GAP = 2.0          # seconds without a position on the lap: too long to draw
MAX_CLOSE = 60.0       # metres between the lap's two ends (the line, crossed twice)
MERGED = 3.0           # metres: the lane's path ends where it is this near to the lap's line
HOP = 5.0              # metres sideways between two positions: a jump of the signal, not driving
HOP_TIME = 2.5         # seconds of such positions that are left out before the lane's path ends
BOX_TIME = 2.0         # seconds to brake from the pit limit into the box, or to get back to it
APART = 16.2           # metres between two stretches side by side: two drawn roads and a wall fit
LEVEL = 3.0            # metres of height between them: more is a bridge, and they may cross
AHEAD = 9.0            # metres ahead of the pit limit: driving faster than it


def _time(text) -> datetime | None:
    if not text:
        return None
    t = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    return t.replace(tzinfo=None)


def _fetch(client: OpenF1Client, endpoint: str, race: Race, driver: int,
           start: datetime, end: datetime) -> list[dict]:
    """Rows of ``endpoint`` for one driver between two times, in time order."""
    rows = client.get(endpoint, session_key=race.session["session_key"], driver_number=driver,
                      **{"date>": start.isoformat(timespec="milliseconds"),
                         "date<": end.isoformat(timespec="milliseconds")})
    return sorted((r for r in rows if r.get("date")), key=lambda r: r["date"])


def _positions(rows: list[dict], zero: datetime) -> list[tuple[float, float, float, float]]:
    """(seconds after ``zero``, x, y, height) in metres. A car with no signal is at 0, 0, 0."""
    out: list[tuple[float, float, float, float]] = []
    for r in rows:
        x, y, z = r.get("x"), r.get("y"), r.get("z")
        if x is None or y is None or (x == 0 and y == 0):
            continue
        t = (_time(r["date"]) - zero).total_seconds()
        if not out or t > out[-1][0]:
            out.append((t, x / 10.0, y / 10.0, (z or 0) / 10.0))
    return out


def _at(points: list[tuple], t: float) -> tuple[float, ...]:
    """The values at time ``t``: a smooth curve through the points (Catmull-Rom
    with uneven times), held at the ends."""
    times = [p[0] for p in points]
    i = bisect.bisect_right(times, t) - 1
    if i < 0:
        return points[0][1:]
    if i >= len(points) - 1:
        return points[-1][1:]
    p1, p2 = points[i], points[i + 1]
    p0 = points[i - 1] if i > 0 else p1
    p3 = points[i + 2] if i + 2 < len(points) else p2
    h = p2[0] - p1[0]
    u = (t - p1[0]) / h
    out = []
    for k in range(1, len(p1)):
        m1 = (p2[k] - p0[k]) / (p2[0] - p0[0]) * h
        m2 = (p3[k] - p1[k]) / (p3[0] - p1[0]) * h
        out.append((2 * u**3 - 3 * u**2 + 1) * p1[k] + (u**3 - 2 * u**2 + u) * m1
                   + (-2 * u**3 + 3 * u**2) * p2[k] + (u**3 - u**2) * m2)
    return tuple(out)


def _linear(points: list[tuple[float, float]], t: float) -> float:
    i = bisect.bisect_right([p[0] for p in points], t) - 1
    if i < 0:
        return points[0][1]
    if i >= len(points) - 1:
        return points[-1][1]
    (a, x), (b, y) = points[i], points[i + 1]
    return x + (y - x) * (t - a) / (b - a)


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def reference_laps(race: Race) -> list[dict]:
    """Each driver's fastest lap, fastest first: timed, not lap 1, no pit stop on it or before it,
    not under a safety car, VSC or red flag."""
    stops = {(p["driver_number"], p.get("lap_number")) for p in race.pit}
    neutral: dict[int, set[int]] = {}
    best: dict[int, dict] = {}
    for lap in sorted((x for x in race.laps if x.get("lap_duration") and x.get("date_start")),
                      key=lambda x: x["lap_duration"]):
        d, n = lap["driver_number"], lap["lap_number"]
        if d in best or n < 2 or lap.get("is_pit_out_lap") or (d, n) in stops or (d, n - 1) in stops:
            continue
        if d not in neutral:
            neutral[d] = neutral_laps(race, d)
        if n not in neutral[d]:
            best[d] = lap
    return list(best.values())


def _lap_trace(race: Race, client: OpenF1Client, lap: dict) -> tuple[list, list]:
    """(points [x, y, height], speeds in km/h), every ``seconds / n`` along the lap,
    both ends included."""
    zero, seconds = _time(lap["date_start"]), float(lap["lap_duration"])
    span = (race, lap["driver_number"], zero - timedelta(seconds=PAD),
            zero + timedelta(seconds=seconds + PAD))
    raw = _positions(_fetch(client, "location", *span), zero)
    inside = [p for p in raw if 0 <= p[0] <= seconds]
    if len(inside) < MIN_POINTS:
        raise ValueError(f"only {len(inside)} car positions on the lap")
    edges = [0.0] + [p[0] for p in inside] + [seconds]
    if max(b - a for a, b in zip(edges, edges[1:])) > MAX_GAP:
        raise ValueError("a gap in the car positions on the lap")
    n = round(seconds / STEP)
    pts = [list(_at(raw, seconds * i / n)) for i in range(n + 1)]
    if _dist(pts[0], pts[-1]) > MAX_CLOSE:
        raise ValueError("the lap's positions do not close into a circuit")
    # The line was crossed at two slightly different places: spread the difference.
    off = [b - a for a, b in zip(pts[0], pts[-1])]
    pts = [[v - o * i / n for v, o in zip(p, off)] for i, p in enumerate(pts)]
    car = [((_time(r["date"]) - zero).total_seconds(), float(r["speed"]))
           for r in _fetch(client, "car_data", *span) if r.get("speed") is not None]
    if len(car) < MIN_POINTS:
        step = seconds / n     # no speeds: take them from the positions
        speeds = [_dist(pts[max(i - 1, 0)], pts[min(i + 1, n)])
                  / (step * (min(i + 1, n) - max(i - 1, 0))) * 3.6 for i in range(n + 1)]
    else:
        speeds = [_linear(car, seconds * i / n) for i in range(n + 1)]
    return pts, speeds


def _nearest(track: list, p) -> tuple[float, float]:
    """(distance in metres, position along the lap in points) of the spot on the
    lap's line nearest to ``p``."""
    side, at = _beside(track, p)
    return abs(side), at


def _beside(track: list, p) -> tuple[float, float]:
    """The same with a sign: the distance is above 0 to the left of the lap's line."""
    best, side = (math.inf, 0.0), 1.0
    for i in range(len(track) - 1):
        a, b = track[i], track[i + 1]
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = dx * dx + dy * dy
        u = 0.0 if length == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy)
                                                 / length))
        d = math.hypot(a[0] + u * dx - p[0], a[1] + u * dy - p[1])
        if d < best[0]:
            best, side = (d, i + u), 1.0 if dx * (p[1] - a[1]) - dy * (p[0] - a[0]) >= 0 else -1.0
    return side * best[0], best[1]


def _apart(pts: list) -> list:
    """The lap with stretches that run side by side moved at least ``APART`` from each other.

    The lap is the line that a car drove, so where two parts of a street circuit share an
    avenue (Baku) it can run within 9 m of itself, and the roads drawn around it would
    overlap. Each of the two gives way by half of what is missing, eased in and out. The
    last point stays the first one again. A lap without such a place comes back as it is."""
    n, ring = len(pts) - 1, [list(p) for p in pts[:-1]]
    beside = [[j for j, q in enumerate(ring) if min((i - j) % n, (j - i) % n) >= 25
               and abs(q[2] - p[2]) <= LEVEL and math.hypot(q[0] - p[0], q[1] - p[1]) < 3 * APART]
              for i, p in enumerate(ring)]
    for turn in range(60):
        push = [(0.0, 0.0)] * n
        for i, p in enumerate(ring):
            best = None
            for j in beside[i]:
                a, b = ring[j], ring[(j + 1) % n]
                dx, dy = b[0] - a[0], b[1] - a[1]
                u = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / max(dx * dx + dy * dy, 1e-9)))
                x, y = p[0] - a[0] - u * dx, p[1] - a[1] - u * dy
                if best is None or math.hypot(x, y) < best[0]:
                    best = (math.hypot(x, y), x, y)
            if best and 1e-6 < best[0] < APART:
                part = 0.5 * (APART + 0.1 - best[0]) / best[0]
                push[i] = (best[1] * part, best[2] * part)
        if not any(x or y for x, y in push):
            if turn == 0:
                return pts
            break
        for i in range(n):              # eased over 9 points, and never less than the point's own share
            near = [push[(i + k) % n] for k in range(-4, 5)]
            for c in range(2):
                soft = sum(q[c] * (5 - abs(k - 4)) for k, q in enumerate(near)) / 25
                ring[i][c] += max(soft, push[i][c], key=abs) if soft * push[i][c] >= 0 else push[i][c]
    return ring + [list(ring[0])]


def _pit_stop_candidates(race: Race) -> list[tuple[int, int, datetime]]:
    """(driver, in-lap, time at the line) of green-flag stops, nearest to the
    median pit-lane time first."""
    starts = {(x["driver_number"], x["lap_number"]): _time(x.get("date_start"))
              for x in race.laps}
    neutral: dict[int, set[int]] = {}
    rows = []
    for p in race.pit:
        d, n = p["driver_number"], p.get("lap_number")
        lane = p.get("lane_duration") or p.get("pit_duration")
        if n is None or not lane or n < 2 or starts.get((d, n + 1)) is None:
            continue
        if d not in neutral:
            neutral[d] = neutral_laps(race, d)
        if not neutral[d] & {n, n + 1}:
            rows.append((lane, d, n, starts[d, n + 1]))
    if not rows:
        return []
    mid = median(r[0] for r in rows)
    rows.sort(key=lambda r: (abs(r[0] - mid), r[1], r[2]))
    return [r[1:] for r in rows]


def _lane_walk(raw: list, side: list[float], start: int, step: int) -> list[int]:
    """The positions that lie on the pit lane, from the one at ``start`` on (``step``
    1) or back (-1), until the lane is at the lap's line.

    The signal is drawn onto known lines, so a car near the lane's ends can hop
    between the lane and the track: such positions are left out, and the path ends
    where they go on for ``HOP_TIME``."""
    keep, j = [start], start + step
    while 0 <= j < len(raw):
        last, p = raw[keep[-1]], raw[j]
        if abs(side[keep[-1]]) < MERGED or abs(p[0] - last[0]) > HOP_TIME:
            break
        v = (p[1] - last[1], p[2] - last[2])
        far = math.hypot(*v)
        if far >= 1:
            before = next((raw[k] for k in reversed(keep) if _dist(raw[k][1:], last[1:]) > 5), None)
            turn = 1.0                          # cosine of the angle to the way it was going
            if before is not None:
                h = (last[1] - before[1], last[2] - before[2])
                turn = (v[0] * h[0] + v[1] * h[1]) / far / math.hypot(*h)
            across = side[j] - side[keep[-1]]
            hop = (far > 4 and turn < 0.77) or abs(across) > HOP and (
                abs(side[j]) < MERGED or abs(j - keep[-1]) > 1)     # ... or back from one
            if not hop:
                keep.append(j)
        j += step
    return keep


def _pit_path(raw: list, track: list) -> dict | None:
    """The whole pit lane as one line with what happened where, for the view.

    ``points``: [x, y] from where the lane leaves the track to where it has joined
    it again. All distances are metres along them: ``stop`` (the box), ``line``
    (where the car was when its in-lap ended) and ``from`` and ``to`` (where the
    speed limit starts and ends; ``from`` is below 0 if the car was already slow
    before the lane). ``limit`` is in km/h, ``stand`` in seconds."""
    best = (0, 0)                               # the longest time at one place
    for i in range(len(raw)):
        j = i
        while j + 1 < len(raw) and _dist(raw[j + 1][1:], raw[i][1:]) < STOPPED:
            j += 1
        if raw[j][0] - raw[i][0] > raw[best[1]][0] - raw[best[0]][0]:
            best = (i, j)
    i0, i1 = best
    if raw[i1][0] - raw[i0][0] < 1:
        return None
    near = [_beside(track, p[1:]) for p in raw]
    side = [d for d, _ in near]
    back, on = _lane_walk(raw, side, i0, -1), _lane_walk(raw, side, i1, 1)
    # an end that hopped onto the lap's line is not part of the lane
    keep = back[::-1] + on
    if len(keep) < 10 or 0 in keep or len(raw) - 1 in keep:
        return None
    run, points = [0.0], [raw[keep[0]]]         # distance at each kept position
    for k in keep[1:]:
        step = _dist(raw[k][1:], points[-1][1:])
        if step >= 1:
            points.append(raw[k])
            run.append(run[-1] + step)
        else:
            run.append(run[-1])
    trace = [(raw[k][0], d) for k, d in zip(keep, run)]
    # ... and on along the lap's line on both sides, for the speeds there
    lap = [0.0]
    for a, b in zip(track, track[1:]):
        lap.append(lap[-1] + _dist(a, b))

    def along(at: float) -> float:
        i = min(int(at), len(lap) - 2)
        return lap[i] + (lap[i + 1] - lap[i]) * (at - i)

    first, last = along(near[keep[0]][1]), along(near[keep[-1]][1])
    before = [(p[0], along(a) - first) for p, (d, a) in zip(raw[:keep[0]], near)
              if abs(d) < ON_TRACK and -400 < along(a) - first < 0]
    after = [(p[0], run[-1] + along(a) - last) for p, (d, a) in
             zip(raw[keep[-1] + 1:], near[keep[-1] + 1:])
             if abs(d) < ON_TRACK and 0 < along(a) - last < 400]
    whole = before + trace + after

    box0, box1 = raw[i0][0], raw[i1][0]
    moving = [v for v in ((_linear(whole, t + 1) - _linear(whole, t - 1)) * 1.8 for t, _ in trace
                         if 3 < box0 - t < 8 or 4 < t - box1 < 9) if v < 100]
    if not moving:
        return None
    limit = 60 if median(moving) < 70 else 80
    # At the limit the car's distance is a straight line in time. Follow it away from the
    # box until the car is ahead of it, so it was faster there.
    ends = []
    for way, rows in ((-1, [p for p in reversed(whole) if p[0] < box0 - BOX_TIME]),
                      (1, [p for p in whole if p[0] > box1 + BOX_TIME])):
        if not rows:
            return None
        off = [way * (d - limit / 3.6 * t) for t, d in rows]      # above 0: further from the box
        level = median(off[:15])
        end, beyond = None, 0
        for (_, d), o in zip(rows, off):
            if o - level > AHEAD:
                beyond += end is not None
                if beyond == 3:
                    break
                continue
            beyond, end = 0, d
            level += 0.3 * min(0.0, o - level)                    # slower in a bend
        ends.append(rows[0][1] if end is None else end)
    return {"points": [p[1:3] for p in points], "stop": run[len(back) - 1],
            "line": _linear(trace, 0.0), "from": ends[0], "to": ends[1], "limit": limit,
            "stand": box1 - box0}


def _pit_trace(race: Race, client: OpenF1Client, track: list, driver: int,
               line: datetime) -> dict | None:
    """The pit-lane drive of one stop, or None if the positions do not show one."""
    raw = _positions(_fetch(client, "location", race, driver, line - timedelta(seconds=PIT_PAD),
                            line + timedelta(seconds=PIT_PAD)), line)
    if len(raw) < 2 or raw[0][0] > -5 or raw[-1][0] < 5:
        return None
    k0, k1 = math.ceil(raw[0][0] / STEP), math.floor(raw[-1][0] / STEP)
    pts = [_at(raw, k * STEP) for k in range(k0, k1 + 1)]
    second = round(1 / STEP)
    still = [i for i in range(len(pts) - second) if _dist(pts[i], pts[i + second]) < STOPPED]
    if not still:
        return None
    near = [_nearest(track, p) for p in pts]
    a = still[0]                       # back from the box to the track, then forward
    while a > 0 and near[a][0] > ON_TRACK:
        a -= 1
    b = still[-1]
    while b < len(pts) - 1 and near[b][0] > ON_TRACK:
        b += 1
    zero = -k0                         # the point at the line
    n = len(track) - 1
    if a == 0 or b == len(pts) - 1 or not a < zero < b:
        return None
    entry, leave = near[a][1] / n, near[b][1] / n
    if not (entry > 0.5 and leave < 0.5):
        return None
    ease = min(10, (b - a) // 4)       # join the lane to the lap's line at both ends
    path = [list(p) for p in pts[a:b + 1]]
    for end, at in ((0, near[a][1]), (len(path) - 1, near[b][1])):
        i = min(int(at), n - 1)
        spot = [u + (v - u) * (at - i) for u, v in zip(track[i], track[i + 1])]
        off = [s - v for s, v in zip(spot, path[end])]
        for k in range(ease):
            j = end + k if end == 0 else end - k
            w = 1 - k / ease
            path[j] = [v + o * w for v, o in zip(path[j], off)]
    cut = zero - a
    return {"entry": entry, "exit": leave, "in": path[:cut + 1], "out": path[cut:],
            "path": _pit_path(raw, track)}


def build_track(race: Race, client: OpenF1Client | None = None, tries: int = 3) -> dict:
    """The page's track data, in metres around the middle of the circuit.

    ``lap``: [x, y, height, speed] at equal time steps over ``seconds``, the
    reference lap's time; the last point is the first one again. ``pit``: where
    on the lap (0 to 1, in time) the lane leaves and rejoins the track, and the
    [x, y, height] points every ``step`` seconds up to the line (``in``) and
    from it (``out``), moved onto the lap's line at both ends; None if no stop
    shows it. ``pit["path"]`` is the same drive as one line, with the box and the
    speed limit (``_pit_path``); None if the positions are too rough for it. Raises
    ValueError if the race has no lap that can be drawn."""
    client = client or OpenF1Client()
    laps = reference_laps(race)
    if not laps:
        raise ValueError("no clean timed lap to draw the circuit from")
    reason = None
    for lap in laps[:tries]:
        try:
            pts, speeds = _lap_trace(race, client, lap)
            break
        except ValueError as error:
            reason = reason or error
    else:
        raise reason
    pts = _apart(pts)
    pit = None
    for driver, _, line in _pit_stop_candidates(race)[:tries]:
        pit = _pit_trace(race, client, pts, driver, line)
        if pit is not None:
            break
    cx = (min(p[0] for p in pts) + max(p[0] for p in pts)) / 2
    cy = (min(p[1] for p in pts) + max(p[1] for p in pts)) / 2
    low = min(p[2] for p in pts)

    def tidy(p) -> list[float]:
        return [round(p[0] - cx, 1), round(p[1] - cy, 1), round(p[2] - low, 1)]

    path = pit and pit["path"]
    if path:
        path = {k: round(v, 1) for k, v in path.items() if k != "points"} | {
            "points": [[round(x - cx, 1), round(y - cy, 1)] for x, y in path["points"]]}
    info = race.driver(lap["driver_number"]) or {}
    return {
        "seconds": float(lap["lap_duration"]), "step": STEP, "lapNumber": lap["lap_number"],
        "driver": str(info.get("name_acronym") or lap["driver_number"]),
        "length": round(sum(_dist(a, b) for a, b in zip(pts, pts[1:]))),
        "lap": [tidy(p) + [round(v)] for p, v in zip(pts, speeds)],
        "pit": None if pit is None else {
            "entry": round(pit["entry"], 5), "exit": round(pit["exit"], 5),
            "in": [tidy(p) for p in pit["in"]], "out": [tidy(p) for p in pit["out"]],
            "path": path},
    }
