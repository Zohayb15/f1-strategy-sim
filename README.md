# F1 Strategy Simulator

What if a team had pitted five laps later? Picked hard tyres instead of mediums? Stopped twice instead of once?

This project replays real Formula 1 races lap by lap and lets you test a different strategy against what actually happened.

> **Status:** early work in progress. The data loader and the tyre model work; the race simulator is next.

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

Run the tests (offline, no internet needed):

```bash
python -m unittest
```

## Project layout

```
f1-strategy-sim/
├── f1sim/
│   ├── data.py   # OpenF1 loader: cache, rate limit, retries
│   └── tyres.py  # tyre model: clean laps, fit pace and wear per compound
├── tests/        # offline tests
├── data/         # local cache of downloaded race data (not committed)
├── README.md
└── LICENSE
```

## Disclaimer

This is an unofficial fan project. It is not associated in any way with Formula 1, the FIA, or any team. F1 and FORMULA 1 are trademarks of Formula One Licensing B.V.

## License

Code: [MIT](LICENSE). Race data: see [Data](#data).
