# F1 Strategy Simulator

What if a team had pitted five laps later? Picked hard tyres instead of mediums? Stopped twice instead of once?

This project replays real Formula 1 races lap by lap and lets you test a different strategy against what actually happened.

> **Status:** early work in progress. The data loader works; the simulator is next.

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

Run the tests (offline, no internet needed):

```bash
python -m unittest
```

## Project layout

```
f1-strategy-sim/
├── f1sim/
│   └── data.py   # OpenF1 loader: cache, rate limit, retries
├── tests/        # offline tests
├── data/         # local cache of downloaded race data (not committed)
├── README.md
└── LICENSE
```

## Disclaimer

This is an unofficial fan project. It is not associated in any way with Formula 1, the FIA, or any team. F1 and FORMULA 1 are trademarks of Formula One Licensing B.V.

## License

Code: [MIT](LICENSE). Race data: see [Data](#data).
