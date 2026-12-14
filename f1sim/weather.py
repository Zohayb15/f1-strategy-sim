"""Weather: rain laps, track temperature, and an assumed temperature setting.

What this module does:

* ``rain_laps``: laps run while OpenF1 reported rain falling. The tyre model
  leaves them out (``tyres.RAIN``).
* ``summarize``: track and air temperature during the race, and rain.
* ``temperature_check``: tries to fit the effect of track temperature on lap
  time and on tyre wear from the race's own laps, and reports it. It is NOT
  used in the model: inside one race the track usually cools steadily from
  start to finish, so temperature moves with lap number, and the fit cannot
  tell it apart from fuel burning off and the track gaining grip. On the races
  tried so far the fitted effects disagree in size and even in sign.
* ``adjust_for_temperature``: a what-if. You choose how much tyre wear changes
  per 10 deg C (an ASSUMPTION, default 0, because the data cannot measure it)
  and a temperature change; every degradation rate is scaled by
  ``1 + wear_pct / 100 * delta / 10``. Pace on new tyres is not changed.

Command line:
    python -m f1sim.weather 2024 Monza
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import math
import sys
from dataclasses import dataclass

from f1sim.data import OpenF1Error, Race, load_race

RAIN_MARGIN = 30.0      # s: a rain reading this close to a lap counts for it
WEAR_PCT_LIMIT = 100.0  # --wear-per-10c must be within +-100 %
TEMP_DELTA_LIMIT = 30.0  # --track-temp must be within +-30 deg C


def _parse_time(value):
    from f1sim.tyres import _parse_time as parse  # tyres imports this module
    return parse(value)


def _readings(race: Race) -> list[tuple[float, dict]]:
    out = []
    for r in race.weather:
        t = _parse_time(r.get("date"))
        if t is not None:
            out.append((t, r))
    out.sort(key=lambda x: x[0])
    return out


def _lap_windows(race: Race):
    """(driver, lap number, start s, end s) for every timed lap."""
    for lap in race.laps:
        t0 = _parse_time(lap.get("date_start"))
        dur = lap.get("lap_duration")
        n, d = lap.get("lap_number"), lap.get("driver_number")
        if t0 is None or not dur or n is None or d is None:
            continue
        yield d, n, t0, t0 + float(dur)


# --------------------------------------------------------------------------
# Rain
# --------------------------------------------------------------------------

def rain_laps(race: Race) -> set[tuple[int, int]]:
    """(driver, lap number) for laps with a rain reading during the lap, or
    within ``RAIN_MARGIN`` seconds of it (OpenF1 reports weather once a minute)."""
    rainy = [t for t, r in _readings(race) if r.get("rainfall")]
    if not rainy:
        return set()
    out = set()
    for d, n, start, end in _lap_windows(race):
        i = bisect.bisect_left(rainy, start - RAIN_MARGIN)
        if i < len(rainy) and rainy[i] <= end + RAIN_MARGIN:
            out.add((d, n))
    return out


# --------------------------------------------------------------------------
# Temperatures
# --------------------------------------------------------------------------

def _track_temp_at(readings: list[tuple[float, dict]], t: float) -> float | None:
    pts = [(rt, r["track_temperature"]) for rt, r in readings
           if r.get("track_temperature") is not None]
    if not pts:
        return None
    times = [p[0] for p in pts]
    i = bisect.bisect_left(times, t)
    if i == 0:
        return pts[0][1]
    if i == len(pts):
        return pts[-1][1]
    (t0, v0), (t1, v1) = pts[i - 1], pts[i]
    return v0 if t1 == t0 else v0 + (v1 - v0) * (t - t0) / (t1 - t0)


@dataclass
class WeatherSummary:
    race_name: str
    readings: int               # weather readings while the race ran
    track_min: float | None
    track_max: float | None
    track_start: float | None   # at the first lap's start
    track_end: float | None     # at the last lap's end
    air_min: float | None
    air_max: float | None
    rain_readings: int
    rain_laps: int              # (driver, lap) pairs with rain
    rain_lap_numbers: list[int]  # distinct lap numbers with rain, sorted


def summarize(race: Race) -> WeatherSummary:
    readings = _readings(race)
    windows = list(_lap_windows(race))
    if windows:
        first, last = min(w[2] for w in windows), max(w[3] for w in windows)
        during = [(t, r) for t, r in readings if first - 60 <= t <= last + 60]
    else:
        first = last = None
        during = readings

    def span(key):
        vals = [r[key] for _, r in during if r.get(key) is not None]
        return (min(vals), max(vals)) if vals else (None, None)

    track = span("track_temperature")
    air = span("air_temperature")
    rain = rain_laps(race)
    return WeatherSummary(
        race_name=race.name,
        readings=len(during),
        track_min=track[0], track_max=track[1],
        track_start=_track_temp_at(during, first) if first is not None else None,
        track_end=_track_temp_at(during, last) if last is not None else None,
        air_min=air[0], air_max=air[1],
        rain_readings=sum(1 for _, r in during if r.get("rainfall")),
        rain_laps=len(rain),
        rain_lap_numbers=sorted({n for _, n in rain}),
    )


# --------------------------------------------------------------------------
# Temperature check (reported, not used)
# --------------------------------------------------------------------------

@dataclass
class TemperatureCheck:
    laps: int
    temp_min: float
    temp_max: float
    corr_with_lap: float       # correlation of lap temperature with lap number
    pace_per_c: float          # s per lap, per deg C hotter
    pace_stderr: float
    wear_per_c: float          # extra s per lap of tyre age, per deg C hotter
    wear_stderr: float
    rmse_without: float
    rmse_with: float
    reason: str                # why it is not used


def _ols(rows: list[dict], columns: dict) -> tuple[dict, float]:
    from f1sim.tyres import _invert
    names = list(columns)
    k = len(names)
    xtx = [[0.0] * k for _ in range(k)]
    xty = [0.0] * k
    design = [[columns[n](r) for n in names] for r in rows]
    for x, r in zip(design, rows):
        for i in range(k):
            if x[i] == 0.0:
                continue
            xty[i] += x[i] * r["lap_duration"]
            for j in range(k):
                xtx[i][j] += x[i] * x[j]
    inv = _invert(xtx)
    beta = [sum(inv[i][j] * xty[j] for j in range(k)) for i in range(k)]
    res = [r["lap_duration"] - sum(b * v for b, v in zip(beta, x)) for x, r in zip(design, rows)]
    ssr = sum(e * e for e in res)
    s2 = ssr / max(len(rows) - k, 1)
    params = {n: (beta[i], math.sqrt(max(s2 * inv[i][i], 0.0))) for i, n in enumerate(names)}
    return params, math.sqrt(ssr / len(rows))


def _corr(a: list[float], b: list[float]) -> float:
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    if sa == 0 or sb == 0:
        return 0.0
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def temperature_check(race: Race, model) -> TemperatureCheck | None:
    """Refit the tyre model's formula on its clean laps with two more terms,
    ``pace_per_c * (T - mean T)`` and ``wear_per_c * (T - mean T) * tyre_age``,
    where T is the track temperature at the middle of the lap. None if the race
    has no temperature readings or the fit cannot be made.

    The progress term is always fitted here (not the tyre model's assumed one),
    and the standard errors are the classic ones, which understate the real
    uncertainty. The result is for reading only; the model does not use it.
    """
    from f1sim.tyres import clean_laps
    model = model.unadjusted()
    readings = _readings(race)
    if not any(r.get("track_temperature") is not None for _, r in readings):
        return None
    starts = {(lap["driver_number"], lap["lap_number"]): _parse_time(lap.get("date_start"))
              for lap in race.laps if lap.get("driver_number") is not None}
    rows = []
    for r in clean_laps(race)[0]:
        if r["driver_number"] not in model.driver_pace or r["compound"] not in model.compounds:
            continue
        t0 = starts.get((r["driver_number"], r["lap_number"]))
        if t0 is None:
            continue
        temp = _track_temp_at(readings, t0 + r["lap_duration"] / 2)
        if temp is None:
            continue
        rows.append(dict(r, temp=temp))
    if len(rows) < 30:
        return None
    mean_t = sum(r["temp"] for r in rows) / len(rows)
    ref = model.reference
    drivers = sorted({r["driver_number"] for r in rows})
    compounds = sorted({r["compound"] for r in rows})

    def base_columns() -> dict:
        cols: dict = {}
        for d in drivers:
            cols[("driver", d)] = lambda r, d=d: 1.0 if r["driver_number"] == d else 0.0
        for c in compounds:
            if c != ref:
                cols[("offset", c)] = lambda r, c=c: 1.0 if r["compound"] == c else 0.0
            cols[("deg", c)] = lambda r, c=c: float(r["tyre_age"]) if r["compound"] == c else 0.0
        cols["progress"] = lambda r: -float(r["lap_number"])
        return cols

    try:
        _, rmse_without = _ols(rows, base_columns())
        cols = base_columns()
        cols["pace"] = lambda r: r["temp"] - mean_t
        cols["wear"] = lambda r: (r["temp"] - mean_t) * r["tyre_age"]
        params, rmse_with = _ols(rows, cols)
    except ValueError:
        return None
    corr = _corr([r["temp"] for r in rows], [float(r["lap_number"]) for r in rows])
    if abs(corr) >= 0.7:
        reason = (f"track temperature moves with lap number (correlation {corr:+.2f}), so its "
                  "effect cannot be told apart from fuel burning off and the track gaining "
                  "grip")
    else:
        reason = ("one race cannot pin it down: the temperature range is small and the fitted "
                  "effects disagree between races, in size and sign")
    temps = [r["temp"] for r in rows]
    return TemperatureCheck(
        laps=len(rows), temp_min=min(temps), temp_max=max(temps), corr_with_lap=corr,
        pace_per_c=params["pace"][0], pace_stderr=params["pace"][1],
        wear_per_c=params["wear"][0], wear_stderr=params["wear"][1],
        rmse_without=rmse_without, rmse_with=rmse_with, reason=reason)


# --------------------------------------------------------------------------
# Assumed temperature setting
# --------------------------------------------------------------------------

def wear_factor(track_temp_delta: float, wear_pct_per_10c: float) -> float:
    """Multiplier on every degradation rate."""
    return 1.0 + wear_pct_per_10c / 100.0 * track_temp_delta / 10.0


def adjust_for_temperature(model, track_temp_delta: float, wear_pct_per_10c: float):
    """A copy of ``model`` with every compound's degradation scaled by
    ``wear_factor``. Adjusting an adjusted model starts again from the fitted
    one. Returns the fitted model itself when the factor is 1.
    Raises ValueError if the factor would be below 0 (tyres gaining grip with age).
    """
    fitted = model.unadjusted()
    if abs(track_temp_delta) > TEMP_DELTA_LIMIT:
        raise ValueError(f"track temperature change must be within +-{TEMP_DELTA_LIMIT:g} C, "
                         f"got {track_temp_delta:+g}")
    if abs(wear_pct_per_10c) > WEAR_PCT_LIMIT:
        raise ValueError(f"wear change must be within +-{WEAR_PCT_LIMIT:g} % per 10 C, "
                         f"got {wear_pct_per_10c:+g}")
    factor = wear_factor(track_temp_delta, wear_pct_per_10c)
    if factor < 0:
        raise ValueError(f"{wear_pct_per_10c:+g} % per 10 C over {track_temp_delta:+g} C scales "
                         f"wear by {factor:.2f}: below 0, tyres would gain grip with age")
    if factor == 1.0:
        return fitted
    compounds = {
        c: dataclasses.replace(f, deg_per_lap=f.deg_per_lap * factor,
                               deg_stderr=f.deg_stderr * factor)
        for c, f in fitted.compounds.items()
    }
    note = (f"ASSUMED weather: track {track_temp_delta:+g} C vs the real race, wear "
            f"{wear_pct_per_10c:+g} % per 10 C, so every degradation rate x{factor:.2f}. "
            "Not measured from the data.")
    return dataclasses.replace(fitted, compounds=compounds, track_temp_delta=track_temp_delta,
                               wear_pct_per_10c=wear_pct_per_10c, base=fitted,
                               warnings=fitted.warnings + [note])


def add_temperature_args(parser: argparse.ArgumentParser) -> None:
    """Add --track-temp and --wear-per-10c to a command."""
    parser.add_argument("--track-temp", type=float, default=0.0, metavar="C",
                        help="what-if: track this many deg C hotter (+) or cooler (-) than the "
                             "real race; needs --wear-per-10c")
    parser.add_argument("--wear-per-10c", type=float, default=0.0, metavar="PCT",
                        help="ASSUMED percent more tyre wear per 10 deg C hotter (default 0: no "
                             "effect; the race data cannot measure it)")


def apply_temperature_args(race: Race, model, args) -> tuple[object, list[str]]:
    """(model to use, lines to print). No lines when neither flag is set."""
    delta = getattr(args, "track_temp", 0.0) or 0.0
    pct = getattr(args, "wear_per_10c", 0.0) or 0.0
    if delta == 0.0 and pct == 0.0:
        return model, []
    lines = []
    if delta == 0.0:
        lines.append("--wear-per-10c has no effect while --track-temp is 0.")
        return model, lines
    if pct == 0.0:
        lines.append("--track-temp has no effect while --wear-per-10c is 0 (the default): the "
                     "race data cannot measure how temperature changes wear, so you have to "
                     "choose it.")
        return model, lines
    adjusted = adjust_for_temperature(model, delta, pct)
    s = summarize(race)
    real = (f"{s.track_min:.1f}-{s.track_max:.1f} C" if s.track_min is not None
            else "unknown")
    lines.append(f"ASSUMED weather: track {delta:+g} C vs the real race (which ran {real}); "
                 f"wear {pct:+g} % per 10 C (your assumption, not measured), so every "
                 f"degradation rate x{wear_factor(delta, pct):.2f}. Pace on new tyres, pit loss "
                 "and start loss are unchanged.")
    return adjusted, lines


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def _fmt(v, spec=".1f"):
    return "?" if v is None else format(v, spec)


def _report(s: WeatherSummary, check: TemperatureCheck | None) -> str:
    lines = [f"Weather: {s.race_name}, {s.readings} readings during the race (one a minute)",
             f"Track temperature: {_fmt(s.track_min)}-{_fmt(s.track_max)} C "
             f"(start {_fmt(s.track_start)}, finish {_fmt(s.track_end)})",
             f"Air temperature:   {_fmt(s.air_min)}-{_fmt(s.air_max)} C"]
    if s.rain_laps:
        laps = s.rain_lap_numbers
        lines.append(f"Rain: {s.rain_readings} readings; rain fell during {s.rain_laps} driver "
                     f"laps (lap numbers {laps[0]}-{laps[-1]}). The tyre model leaves out the "
                     "ones run on dry tyres; laps on intermediates or wets are left out anyway.")
    else:
        lines.append("Rain: none.")
    lines.append("")
    if check is None:
        lines.append("Temperature check: not enough laps or temperature readings to try it.")
    else:
        lines += [
            f"Temperature check (NOT used by the model), {check.laps} clean laps at "
            f"{check.temp_min:.1f}-{check.temp_max:.1f} C:",
            f"  Lap time per C hotter:          {check.pace_per_c:+.3f} +- "
            f"{check.pace_stderr:.3f} s",
            f"  Wear per C hotter, per lap age: {check.wear_per_c:+.4f} +- "
            f"{check.wear_stderr:.4f} s",
            f"  Fit error: {check.rmse_without:.3f} s without temperature, "
            f"{check.rmse_with:.3f} s with it",
            f"  Why it is not used: {check.reason}.",
        ]
    lines += ["",
              "To try a hotter or cooler track, add to compare, optimize or risk:",
              "  --track-temp +10 --wear-per-10c 20   (track 10 C hotter, wear 20 % higher per "
              "10 C: an assumption you choose)"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2 or not argv[0].isdigit():
        print("Usage: python -m f1sim.weather <year> <place>   e.g. 2024 Monza")
        return 2
    from f1sim.tyres import fit_tyre_model
    try:
        race = load_race(int(argv[0]), " ".join(argv[1:]))
        summary = summarize(race)
        try:
            check = temperature_check(race, fit_tyre_model(race))
        except ValueError:
            check = None
    except (LookupError, OpenF1Error) as error:
        print(error)
        return 1
    print(_report(summary, check))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
