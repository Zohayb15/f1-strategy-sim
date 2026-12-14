# F1 Strategy Simulator

What if a team had pitted five laps later? Picked hard tyres instead of mediums? Stopped twice instead of once?

This project replays real Formula 1 races lap by lap and lets you test a different tyre and pit strategy against what really happened.

## Status

Built: data loader, tyre model, race simulator, compare, optimizer, safety car risk and a browser page. Not built: weather adjustment (track temperature, rain). Wet races are not modelled: wet-tyre laps are left out. It is a clean-air, one-car model.

## Quick start

Written for Python 3.10 or newer; standard library only, nothing to install. So far it has only been run on Python 3.13.

```bash
git clone https://github.com/Zohayb15/f1-strategy-sim.git
cd f1-strategy-sim
```

The examples follow Charles Leclerc (LEC) at Monza 2024. The first load of a race downloads about 8 small files from OpenF1 with a pause between each (about 15 seconds); later runs use the local cache. `python -m f1sim.<tool> -h` lists a tool's options (`data`, `tyres` and `sim` print a short usage line).

**Load the race.**

```bash
python -m f1sim.data 2024 Monza
```

```
Monza 2024 (session 9590), 53 laps
20 drivers, 1009 laps, 50 stints, 30 pit stops, 133 weather readings
  P1 Charles LECLERC: MEDIUM > HARD
...
```

**Fit the tyres**: pace and wear per lap for each dry compound.

```bash
python -m f1sim.tyres 2024 Monza
```

```
Compound  Laps  Stints  Pace vs MEDIUM new  Degradation s/lap
MEDIUM     236      19  reference           +0.037 +- 0.013
HARD       666      29  -0.352 +- 0.109     +0.050 +- 0.005
...
  - MEDIUM is slower than HARD when new by 0.35 s: unexpected.
```

**Check the simulator**: replay each driver's real strategy, then a holdout test. Add `LEC` for a lap-by-lap table.

```bash
python -m f1sim.sim 2024 Monza
```

```
LEC  MEDIUM 15 HARD            53    4481.14    4483.86    +2.72    +2.72
...
All laps:   mean abs error 5.66 s, median abs 3.04 s, mean signed -4.30 s, worst -35.01 s (HUL); 18 drivers
```

**Compare a strategy**: `M 20 H` means medium, in on lap 20, then hard. `--summary` leaves out the lap table; `--html compare.html` also writes a page with charts.

```bash
python -m f1sim.compare 2024 Monza LEC "M 20 H" --summary
```

```
...
Yours, simulated  MEDIUM 20 HARD      1       26.00    4480.11
...
Your strategy: 3.7 s faster than the real one (+- 1.5 s).
```

**Find the best strategy**: every 1 to 3 stop strategy within the limits it prints. Leave out the driver to check the whole field.

```bash
python -m f1sim.optimize 2024 Monza LEC
```

```
Rank  Strategy                        Stops    Total s   Gap s  +- s  Pits within window
   1  MEDIUM 21 HARD                      1    4479.62    0.00      -  20-21
...
  4.2 s slower than the best (+- 1.9 s).
```

The best one-stop runs its medium to the 21-lap cap, which the output notes.

**Safety car risk**: run the race 1,000 times with random safety cars and VSCs. `--no-react` turns off the rule that moves a stop under a safety car; `--measure` and `--check` use real safety cars.

```bash
python -m f1sim.risk 2024 Monza LEC
```

```
Strategy                       Role        Clean s  Mean s Gap P10    P50    P90   Wins   +-
MEDIUM 15 HARD                 real         4483.9  4586.2    +2.8   +4.2   +5.1   4.5%  0.7
MEDIUM 21 HARD                 best         4479.6  4581.9    +0.0   +0.0   +0.0  95.5%  0.7
...
```

**Make the browser page**: one HTML file to try strategies, no internet needed.

```bash
python -m f1sim.web 2024 Monza --html monza.html
```

**Run the tests** (195, offline):

```bash
python -m unittest
```

## How far to trust it

| Check | Result |
|---|---|
| Replay, Monza 2024 (in-sample) | 5.7 s |
| Replay, Spielberg 2024 (in-sample) | 23.8 s; 9.5 s on green laps |
| Holdout, Monza 2024 | 0.25 s per lap |
| Holdout, Spielberg 2024 | 0.44 s per lap; 0.23 s on green laps |
| Safety car check, Jeddah 2024 | 162.8 s without the real safety car, 20.5 s with it |
| Field check, Monza 2024 | model: 1 stop for all 19 drivers; really 9 one-stop, 9 two-stop, 1 three-stop |
| Field check, Spielberg 2024 | model: 2 stops for all 20; really 16 two-stop, 3 three-stop, 1 four-stop |

Result: mean absolute error of simulated minus real race time (green laps leave out safety car and VSC laps); for the field check, stop counts. Replay fits the model on the same race; holdout fits the tyres without the driver and takes their pace from the first stint only. Reproduce with `python -m f1sim.sim 2024 Spielberg`, `python -m f1sim.risk 2024 Jeddah --check` (partly in-sample) and `python -m f1sim.optimize 2024 Monza`.

Limits:

- No traffic, overtaking or track position: one car against the clock, so it usually comes out fast.
- Tyre wear is a straight line; stints are capped at the oldest tyre age seen.
- The numbers come from the same race: hindsight.
- Small differences are inside the model's error. The tools say "too close to call" when the +- includes zero.
- Safety car chances, lengths and the reaction rule are assumptions. The lap and stop costs are measured from three races (thin evidence); the VSC stop cost rests on six stops at one race.
- SOFT was not fitted at Monza or Spielberg 2024 (too few clean laps).
- Monza 2024 fits MEDIUM slower than HARD when new, which the tool flags.

## How it works

| Piece | What it does |
|---|---|
| Data loader | Downloads one race from OpenF1 and caches it. |
| Tyre model | Fits each compound's pace and wear from real lap times. |
| Race simulator | Rebuilds a race from a strategy; replay and holdout checks. |
| Compare | Your strategy against the real one, with a +- range. |
| Optimizer | Ranks every strategy within limits and explains the best. |
| Safety car risk | Runs a race many times with random safety cars and VSCs. |
| Web page | One local page to try strategies in the browser. |

The model: lap time = driver pace + compound offset + degradation x tyre age - race progress x lap number, plus a start loss on lap 1 and a measured pit loss per stop.

## Use it from Python

Run from the repo folder:

```python
from f1sim.data import load_race
from f1sim.tyres import fit_tyre_model
from f1sim.sim import Simulator, Strategy, real_strategy
from f1sim.optimize import optimize

race = load_race(2024, "Monza")
model = fit_tyre_model(race)
sim = Simulator(race, model)                       # measures pit and start loss
print(real_strategy(race, 16).label())             # car 16 is LEC
mine = sim.simulate(16, Strategy(["MEDIUM", "HARD"], pit_laps=[20]))
print(round(mine.total_time, 2))                   # seconds
best = optimize(sim, 16).best
print(best.strategy.label(), round(best.total_time, 2))
```

```
MEDIUM 15 HARD
4480.11
MEDIUM 21 HARD 4479.62
```

## Data

All race data comes from [OpenF1](https://openf1.org), a free, open API. Historical data from 2023 onward needs no account or key.

| OpenF1 endpoint | Used for |
|---|---|
| `sessions` | Finding a race |
| `drivers` | Driver names and teams |
| `session_result` | Official finishing order |
| `laps` | Lap times, pit-out laps |
| `stints` | Tyre compound, first and last lap, tyre age |
| `pit` | Time lost in the pit lane |
| `race_control` | Safety car and virtual safety car periods |
| `weather` | Track temperature, rain |

OpenF1 allows 3 requests per second and 30 per minute on the free tier, so the loader caches every response and waits between calls.

OpenF1 data is licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and is meant for non-commercial use. This repo does not store any race data; it downloads it to a local cache that git ignores. The HTML pages the tools write are made from that data, so do not commit them.

## Project layout

```
f1-strategy-sim/
├── f1sim/
│   ├── data.py      # OpenF1 loader and cache
│   ├── tyres.py     # tyre model
│   ├── sim.py       # race simulator, replay, holdout
│   ├── compare.py   # your strategy vs the real one
│   ├── optimize.py  # best strategy, field check
│   ├── risk.py      # safety car risk
│   └── web.py       # browser page
├── tests/           # offline tests
├── data/            # local race cache (not committed)
├── README.md
└── LICENSE
```

## Disclaimer

This is an unofficial fan project. It is not associated in any way with Formula 1, the FIA, or any team. F1 and FORMULA 1 are trademarks of Formula One Licensing B.V.

## License

Code: [MIT](LICENSE). Race data: see [Data](#data).
