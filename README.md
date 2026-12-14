# F1 Strategy Simulator

What if a team had pitted five laps later? Picked hard tyres instead of mediums? Stopped twice instead of once?

This project replays real Formula 1 races lap by lap and lets you test a different strategy against what actually happened.

> **Status:** early work in progress. The data loader, the tyre model and the race simulator work; the optimizer is next.

## What it will do

1. **Pick a race.** Any race from 2023 onward, for example Monza 2024.
2. **Set a strategy.** Choose the tyres and the laps you pit on.
3. **Simulate.** Each lap gets slower as the tyres wear, and each pit stop costs time. The simulator adds it all up.
4. **Compare.** See where your strategy finishes against the real one, with a lap-by-lap chart.
5. **Find the best strategy.** Search every sensible strategy and explain why the winner wins.

Later:
- **Safety cars and risk.** Run each race 1,000 times with random safety cars and compare the odds of each strategy, not just one result.
- **Weather.** Use track temperature and rain to adjust tyre wear.
- **Web page.** Try strategies in the browser.

## How it works

| Piece | What it does |
|---|---|
| Data loader | Downloads laps, tyre stints, pit stops, safety car messages and weather for one race, and caches them on disk. |
| Tyre model | Fits how much slower each compound gets per lap, from the real lap times. |
| Race simulator | Rebuilds a race from a strategy: lap times, pit losses, total time. |
| Optimizer | Tries the possible strategies and ranks them. |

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

OpenF1 data is licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and is meant for non-commercial use. This repo does not store any race data; it downloads it to a local cache that git ignores.

## Getting started

Requires Python 3.10 or newer. No other packages are needed yet.

```bash
git clone https://github.com/Zohayb15/f1-strategy-sim.git
cd f1-strategy-sim
python -m f1sim.data 2024 Monza
```

```
Monza 2024 (session 9590), 53 laps
20 drivers, 1009 laps, 50 stints, 30 pit stops, 133 weather readings
  P1 Charles LECLERC: MEDIUM > HARD
  P2 Oscar PIASTRI: MEDIUM > HARD > HARD
  P3 Lando NORRIS: MEDIUM > HARD > HARD
Safety car / VSC: none
```

The first load of a race takes about 15 seconds (8 requests, spaced out for the rate limit). After that it reads from `data/` instantly.

In Python:

```python
from f1sim.data import load_race

race = load_race(2024, "Monza")   # place = location, country or circuit name
race.laps_for(16)                 # one driver's laps, in order
race.stints_for(16)               # tyre compounds and the laps they ran
race.pits_for(16)                 # pit stops and time in the pit lane
race.safety_car_laps()            # (lap, message) for safety cars and VSCs
```

### Tyre model

For one race, fit how fast each dry compound is when new and how much time it loses per lap of tyre age:

```bash
python -m f1sim.tyres 2024 Monza
```

```
Tyre model: Monza 2024, 53 laps
Laps used: 902 of 1009   RMSE 0.461 s   R^2 0.853 (within driver 0.752)

Compound  Laps  Stints  Pace vs MEDIUM new  Degradation s/lap
MEDIUM     236      19  reference           +0.037 +- 0.013
HARD       666      29  -0.352 +- 0.109     +0.050 +- 0.005

Race progress (fuel + track): 0.062 s/lap faster each lap, fitted (+- 0.002); fuel alone would be about 0.062

Excluded laps:
    20  lap 1
     1  no lap time
    30  pit in lap
    30  pit out lap
     1  slow lap (> 5% over driver's median)
     1  compound with < 10 clean laps
     3  driver with < 5 clean laps
    21  residual outlier (> 3.5 MADs)

Warnings:
  - SOFT: only 1 clean lap(s) in 1 stint(s); not fitted.
  - MEDIUM is slower than HARD when new by 0.35 s: unexpected.
```

The model is `lap time = driver pace + compound offset + degradation × tyre age − race progress × lap number`, fitted by least squares. It leaves out lap 1, pit laps, laps under a safety car, VSC or red flag (and the lap after), wet-tyre laps and outliers; the laps it keeps still include traffic, which it treats as noise. The race progress term is fuel burning off and the track gaining grip together, which lap times cannot separate; if a race's data cannot pin it down, an assumed fuel effect is used and labelled "ASSUMED". Read the warnings: at Monza 2024 the medium comes out slower than the hard, which may be the early-race traffic the mediums ran in rather than the tyre itself.

```python
from f1sim.tyres import fit_tyre_model

model = fit_tyre_model(race)
model.compounds["HARD"].deg_per_lap     # seconds lost per lap of tyre age
model.lap_time(16, "HARD", tyre_age=10, lap_number=30)
```

### Race simulator

Give it a driver and a strategy (tyres and pit laps) and it rebuilds every lap: the tyre model's lap time, plus a start loss on lap 1 and a pit loss on the in-lap and out-lap of each stop. Both losses are measured from the same race: the median, over the field, of the real lap minus the model's lap (pit stops under a safety car or VSC are left out). The command below replays the real strategy of every classified driver it can model, checks the result against their real race time, then runs a holdout test.

```bash
python -m f1sim.sim 2024 Monza        # add a driver, e.g. LEC, for lap by lap
```

```
Race simulator: Monza 2024, 53 laps
Tyre model: MEDIUM, HARD fitted; race progress 0.062 s/lap (fitted)

Pit loss, median of 29 green-flag stops: in-lap +4.95 s, out-lap +21.05 s, total 26.00 s
  stops left out: 1 unfitted compound
Start loss (lap 1), median of 19 drivers: +6.65 s

Replay: each driver's real strategy over the laps they completed.
IN-SAMPLE: the tyre model was fitted on this race, so this checks that the
pieces add up; it is not a prediction test.
...
Drv  Strategy                Laps     Real s      Sim s  Error s  Green s
LEC  MEDIUM 15 HARD            53    4481.14    4483.86    +2.72    +2.72
PIA  MEDIUM 16 HARD 38 HARD    53    4483.92    4487.78    +3.86    +3.86
NOR  MEDIUM 14 HARD 32 HARD    53    4487.34    4490.18    +2.84    +2.84
...
HUL  MEDIUM 5 HARD 32 HARD     52    4512.01    4477.00   -35.01   -35.01
ZHO  MEDIUM 15 HARD            52    4521.19    4507.38   -13.81   -13.81
All laps:   mean abs error 5.66 s, median abs 3.04 s, mean signed -4.30 s, worst -35.01 s (HUL); 18 drivers
Green laps: mean abs error 5.66 s, median abs 3.04 s, mean signed -4.30 s, worst -35.01 s (HUL); 18 drivers
Skipped:
  STR: SOFT was not fitted for Monza 2024 (fitted: MEDIUM, HARD), so a SOFT stint cannot be simulated
  TSU: did not finish
...
Holdout: refit the tyre model without the driver, take their pace from their
first stint only, and predict from their first in-lap to the flag.

Drv  From  Laps     Real s     Pred s  Error s   s/lap  Green s   s/lap
LEC    15    39    3289.20    3277.27   -11.94  -0.306   -11.94  -0.306
PIA    16    38    3210.11    3196.09   -14.02  -0.369   -14.02  -0.369
...
All laps:   mean abs error 9.32 s (0.254 s/lap), median abs 9.05 s (0.249 s/lap), mean signed -5.59 s, worst -35.80 s (ZHO)
...
```

"Real" is the sum of the driver's real lap times. It runs about 0.4 s longer than the official race time, plus any time penalty added after the race; the command lists those. "Green" leaves out each driver's safety car, VSC and restart laps. The split of a stop between in-lap and out-lap depends on the track; only the total counts toward race time.

Measured on two races (mean absolute error over the drivers; median in brackets):

| Race | Pit loss | Replay (in-sample) | Holdout, all laps | Holdout, green laps |
|---|---|---|---|---|
| Monza 2024, no safety car | 26.0 s | 5.7 s (3.0 s), 18 drivers | 9.3 s (9.1 s), 0.25 s/lap, 17 drivers | same |
| Spielberg 2024, VSC on lap 66 | 20.8 s | 23.8 s (20.6 s); green laps 9.5 s (4.4 s), 17 drivers | 22.5 s (24.3 s), 0.44 s/lap, 16 drivers | 10.9 s (8.7 s), 0.23 s/lap |

Limits: each car runs alone in clean air, with no traffic, overtaking, blue flags or safety cars, so the simulator usually comes out a few seconds fast, and a slow pit stop, damage or a safety car shows up as a large error. The replay is an in-sample check: the tyre model was fitted on the same race, including each driver's own pace, so it shows the pieces add up but not that the model can predict. The holdout is the real test: the tyre numbers are fitted without the driver, the driver's pace comes from their first stint only, and the rest of their race (pit stops included) is predicted, which at these two races is off by 0.23 to 0.25 s per lap on average on green laps.

```python
from f1sim.sim import Simulator, Strategy, real_strategy

sim = Simulator(race, model)               # measures pit loss and start loss once
real_strategy(race, 16)                    # MEDIUM, in on lap 15, then HARD
result = sim.simulate(16, Strategy(["MEDIUM", "HARD"], pit_laps=[20]))
result.total_time                          # seconds; result.laps has every lap
```

A pit lap is the in-lap, the lap that ends in the pit lane. `simulate` also takes `laps` (lapped drivers run fewer), `lap_factor` and `lap_extra` (slow chosen laps) and `pit_loss_override` (cheaper stops), for a safety-car model to use later.

Run the tests (offline, no internet needed):

```bash
python -m unittest
```

## Project layout

```
f1-strategy-sim/
├── f1sim/
│   ├── data.py   # OpenF1 loader: cache, rate limit, retries
│   ├── tyres.py  # tyre model: clean laps, fit pace and wear per compound
│   └── sim.py    # race simulator: strategies, pit and start loss, replay and holdout checks
├── tests/        # offline tests
├── data/         # local cache of downloaded race data (not committed)
├── README.md
└── LICENSE
```

## Disclaimer

This is an unofficial fan project. It is not associated in any way with Formula 1, the FIA, or any team. F1 and FORMULA 1 are trademarks of Formula One Licensing B.V.

## License

Code: [MIT](LICENSE). Race data: see [Data](#data).
