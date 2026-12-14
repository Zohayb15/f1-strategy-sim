# F1 Strategy Simulator

What if a team had pitted five laps later? Picked hard tyres instead of mediums? Stopped twice instead of once?

This project replays real Formula 1 races lap by lap and lets you test a different strategy against what actually happened.

> **Status:** early work in progress. The data loader, the tyre model, the race simulator, the compare command, the optimizer, the safety car risk runs and the strategy web page work.

## What it will do

1. **Pick a race.** Any race from 2023 onward, for example Monza 2024.
2. **Set a strategy.** Choose the tyres and the laps you pit on.
3. **Simulate.** Each lap gets slower as the tyres wear, and each pit stop costs time. The simulator adds it all up.
4. **Compare.** See how much time your strategy gains or loses against the real one, with a lap-by-lap chart.
5. **Find the best strategy.** Search every sensible strategy and explain why the winner wins.
6. **Weigh the risk.** Run the race 1,000 times with random safety cars and VSCs and compare the odds of each strategy, not just one result.
7. **Try it in the browser.** Make one web page for a race and change the tyres and pit laps with the result updating at once.

Later:
- **Weather.** Use track temperature and rain to adjust tyre wear.

## How it works

| Piece | What it does |
|---|---|
| Data loader | Downloads laps, tyre stints, pit stops, safety car messages and weather for one race, and caches them on disk. |
| Tyre model | Fits how much slower each compound gets per lap, from the real lap times. |
| Race simulator | Rebuilds a race from a strategy: lap times, pit losses, total time. |
| Compare | Simulates your strategy and the real one for a driver, and gives the difference with a +- range. |
| Optimizer | Tries every strategy inside stated limits (1 to 3 stops, two dry compounds, stint lengths the race supports), ranks them exactly and explains why the best wins. |
| Safety car risk | Runs a race many times with random safety cars and VSCs (assumed odds; lap and stop costs measured from real ones) and compares strategies by how often each is fastest. |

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

A pit lap is the in-lap, the lap that ends in the pit lane. `simulate` also takes `laps` (lapped drivers run fewer), `lap_factor` and `lap_extra` (slow chosen laps) and `pit_loss_override` (cheaper stops); the safety car risk runs use them.

### Compare a strategy

Give a driver (name acronym or car number) and a strategy: the compounds in order, with the pit lap (the in-lap) between each pair. `M 20 H`, `medium-20-hard` and `MEDIUM 20 HARD` mean the same; `M 15 H 35 M` is a two-stop.

```bash
python -m f1sim.compare 2024 Monza LEC "M 20 H" --summary
```

```
Compare strategies: LEC Charles LECLERC (#16), Monza 2024, 53 laps
Clean-air pace only: no traffic, overtaking, blue flags or safety cars. Both strategies run
on the same model, so its shared errors cancel in the difference.

                  Strategy        Stops  Pit loss s    Total s
Real race         MEDIUM 15 HARD      1           -    4481.14
Real, simulated   MEDIUM 15 HARD      1       26.00    4483.86
Yours, simulated  MEDIUM 20 HARD      1       26.00    4480.11
Real race = the sum of the driver's real lap times.
Model vs reality for LEC: simulated real strategy minus real race = +2.72 s.
Pit loss 26.00 s per stop (median of 29 green-flag stops; one stop varies by about 1.5 s).

Your strategy: 3.7 s faster than the real one (+- 1.5 s).
On time alone: P1 -> P1 (6.5 s ahead of PIA). A rough guide from the lap-time sums of the
13 classified drivers on 53 laps: cars do not pass each other for free.

The +- moves each uncertain input by one standard error, one at a time, and adds the
changes in quadrature:
  MEDIUM degradation     +- 0.013 s/lap         1.11 s
  HARD degradation       +- 0.005 s/lap         0.93 s
  HARD pace vs MEDIUM    +- 0.109 s             0.54 s
  Pit loss               +- 0.35 s per stop     0.00 s  (same number of stops)
...
```

Without `--summary` it also prints a stint table and every lap: the real lap time, both strategies' tyres and simulated times, and the running gap. Add `--html compare.html` to also write one page with a chart of the running gap and a chart of the lap times. The page has no scripts and loads nothing from the internet; the command will not overwrite an existing file unless you add `--force`.

How to read it: the headline is your strategy minus the real strategy, both simulated by the same model, so errors they share (here the model is 2.7 s off Leclerc's real time) cancel. The +- moves each fitted input by one standard error and adds up the changes: degradation and pace for the compounds used, and the pit loss per stop (its standard error, from the spread of the field's stops, is 0.35 s at Monza 2024 and 0.25 s at Spielberg 2024). When the range includes zero the output says "too close to call". The +- does not cover traffic, safety cars, a slow stop or the model having the wrong shape (for example tyres that drop off sharply late in a stint), so a gap of a few seconds is close even when the range leaves out zero.

If the driver's real strategy used a compound the tyre model could not fit (Stroll at Monza 2024 finished on softs), your strategy is compared with the real race instead: the output says why and gives no +-, because the model's own error no longer cancels. Drivers who did not finish are refused; lapped drivers are compared over the laps they completed.

```python
from f1sim.compare import compare_strategies, parse_strategy

mine = parse_strategy("M 20 H", laps=53, fitted=model.compounds)
c = compare_strategies(sim, 16, real_strategy(race, 16), mine)
c.delta, c.delta_stderr, c.too_close_to_call   # seconds, seconds, bool
```

### Find the best strategy

Give a race and a driver, and it tries every strategy inside the limits it prints, ranks them and explains why the best one wins:

```bash
python -m f1sim.optimize 2024 Monza LEC
```

```
Strategy optimizer: LEC Charles LECLERC (#16), Monza 2024, 53 laps
...
Limits:
  Stops: 1 to 3 (--max-stops); at least two different dry compounds; new tyres every stint
  Compounds: MEDIUM, HARD (SOFT not fitted: too few clean laps)
  Shortest stint: 5 laps (--min-stint)
  Longest stint: the oldest tyre age on a clean lap at this race, plus 1 lap, plus --stretch 0:
    MEDIUM   21 laps (oldest clean lap: age 20, OCO)
    HARD     43 laps (oldest clean lap: age 42, RIC)
  Pit loss: 26.00 s per stop (median of 29 green-flag stops at this race)
  Searched 75,300 strategies (1 stop 24, 2 stops 2,448, 3 stops 72,828),
  every one costed exactly, in 0.1 s

Top 10 compound orders, the best pit laps of each. "Pits within window": the in-laps
that keep that order within 1 s of its own best (each stop on its own; --all lists every one).
Rank  Strategy                        Stops    Total s   Gap s  +- s  Pits within window
   1  MEDIUM 21 HARD                      1    4479.62    0.00      -  20-21
  =1  HARD 32 MEDIUM                      1    4479.62    0.00    0.0* 32-33
   3  MEDIUM 15 HARD 34 HARD              2    4491.95   12.33    1.8  10-21, 29-39
  =3  HARD 19 MEDIUM 34 HARD              2    4491.95   12.33    1.8  14-24, 29-39
...
Best for each number of stops:
  1 stop   MEDIUM 21 HARD                    4479.62  best overall
  2 stops  MEDIUM 15 HARD 34 HARD            4491.95  +12.3 s (+- 1.8 s)
  3 stops  MEDIUM 10 HARD 24 HARD 38 HARD    4511.22  +31.6 s (+- 2.8 s)
Note: the best strategy's MEDIUM stint is at its 21-lap cap, so the cap may be what sets
its length. The model has no evidence past that tyre age; --stretch N shows what it would
pick without the cap.

Real strategy: MEDIUM 15 HARD, 4483.86 s simulated
  Rank 13 of 75,300 strategies.
  4.2 s slower than the best (+- 1.9 s).

Why MEDIUM 21 HARD wins: best minus the other, seconds (exact; the parts add up):
                                             vs real  vs best 2-stop  vs best 3-stop
  Pit stops (stops x pit loss)                 +0.00          -26.00          -51.99
  Tyre wear (deg x tyre age, all laps)           -6.35          +11.55          +16.52
  Compound pace (offset, all laps)             +2.11           +2.11           +3.88
  Total                                        -4.24          -12.33          -31.60
  Stops (best, other)                           1, 1            1, 2            1, 3
  Vs real: Less tyre wear saves 6.4 s; the compound mix (MEDIUM +6, HARD -6 laps) costs
  2.1 s in pace. Net: the best is 4.2 s faster.
  Vs best 2-stop: One fewer stop saves 26.0 s; more tyre wear costs 11.6 s; the compound
  mix (MEDIUM +6, HARD -6 laps) costs 2.1 s in pace. Net: the best is 12.3 s faster.
...
```

Every candidate is costed exactly, not sampled: for new tyres the simulator's total has a closed form, and the tests check it against `Simulator.simulate` (to 1e-6 s) and the whole ranking against brute force on a small race. The biggest search so far, Jeddah 2024 with three fitted compounds, is 351,436 strategies in 0.4 s. Strategies that differ only in the order of their stints tie exactly ("=" in the rank), because in this model a new set wears the same whenever it is fitted.

With no driver, `python -m f1sim.optimize 2024 Monza` runs a field check: the model's best strategy for every classified driver it can model, and how far each real strategy was from it. Driver pace adds the same time to every strategy, so every driver on the same number of laps gets the same best strategy.

| Race | Model's best (full distance) | Stops, model's best | Stops, really | Real minus best, median |
|---|---|---|---|---|
| Monza 2024 | MEDIUM 21 HARD (medium at its cap) | 1 for all 19 drivers | 9 one-stop, 9 two-stop, 1 three-stop | one-stoppers +3.3 s, two-stoppers +13.0 s |
| Spielberg 2024 | MEDIUM 22 MEDIUM 45 HARD | 2 for all 20 drivers | 16 two-stop, 3 three-stop, 1 four-stop | two-stoppers +2.3 s |

At Monza the model sides with the winner's one-stop, not the two-stoppers behind him: a second stop costs 26.0 s, and fresher tyres give back only 11.6 s of it (the compound mix 2.1 s more). Degradation on both compounds would have to be about twice the fitted rate for the best two-stop to draw level. At Spielberg it agrees with the field: no one-stop fits the caps, and with the caps lifted (`--stretch 40`) the best one-stop is still 8.8 s slower than the best two-stop.

Limits: the tyre model is a straight line, so each compound's stint is capped at the oldest tyre age it really reached on a clean lap at that race, plus one lap; `--stretch N` allows N more, and the output says when the best strategy sits on a cap. Every stint is a new set, there is no traffic, safety car, undercut or tyre allocation, and the numbers come from the race itself, so this shows what the race's own clean-air numbers favour in hindsight, not what a team could have known on the grid.

```python
from f1sim.optimize import Limits, breakdown, optimize

result = optimize(sim, 16, Limits(max_stops=3, min_stint=5, stretch=0))
result.best.strategy, result.best.total_time   # equals sim.simulate(...).total_time
result.best_by_stops[2]                        # fastest two-stop, or None
result.best_by_family[0].pit_ranges            # in-laps within 1 s of that order's best
breakdown(sim, 16, result.best.strategy, real_strategy(race, 16))  # pit, wear, pace
```

### Safety car risk

Run one driver's race 1,000 times with random safety cars and VSCs; every strategy gets the same races. The default strategies are the real one, the optimizer's best, and its best for each other number of stops. Add your own in quotes, e.g. `"M 20 H"`.

```bash
python -m f1sim.risk 2024 Monza LEC
```

```
Safety car risk: LEC Charles LECLERC (#16), Monza 2024, 53 laps
...
1,000 runs, seed 1 (--runs, --seed); every strategy runs the same races.

Inputs (assumed = a guess, change it with its flag; measured = from race data, see --measure):
  Safety car chance per race  50%             assumed    --sc-chance
  VSC chance per race         40%             assumed    --vsc-chance
  Safety car length           3-5 laps        assumed    --sc-laps
  VSC length                  1-2 laps        assumed    --vsc-laps
  Laps a period can cover     2 to 51         assumed    --first-lap, --green-finish
  Safety car lap              x1.52           measured   --sc-factor
  Restart lap after it        x1.03           measured   --restart-factor
  VSC lap                     x1.29           measured   --vsc-factor
  Stop under a safety car     0.59 = 15.3 s   measured   --sc-stop
  Stop under a VSC            1.00 = 26.0 s   measured   --vsc-stop
  Green-flag stop             26.00 s         measured   this race, median of 29 stops
...
Reaction rule (assumed; --no-react switches it off): when a safety car or VSC starts on lap s,
a driver whose next planned stop is due on laps s+1 to s+10 (--react-window) pits on lap s
instead, but only if (1) the current tyres have done at least 5 laps (--react-min-stint), (2)
no stint grows past its compound's cap (MEDIUM 21, HARD 43 laps; --stretch), and (3) the model
says the moved plan is faster in that run, so a reaction never costs time (on a tie the plan
stays). Later stops stay put.

Runs: 290 with a safety car only, 212 with a VSC only, 207 with both, 291 with neither.

Gap = strategy minus the clean-air best (MEDIUM 21 HARD) in the same run; + = slower.
Strategy                       Role        Clean s  Mean s Gap P10    P50    P90   Wins   +-
MEDIUM 15 HARD                 real         4483.9  4586.2    +2.8   +4.2   +5.1   4.5%  0.7
MEDIUM 21 HARD                 best         4479.6  4581.9    +0.0   +0.0   +0.0  95.5%  0.7
MEDIUM 15 HARD 34 HARD         best 2-stop  4492.0  4593.9    +5.0  +12.3  +15.5   0.1%  0.1
MEDIUM 10 HARD 24 HARD 38 HARD best 3-stop  4511.2  4612.8   +23.0  +31.6  +35.2   0.0%  0.0
...
Head to head against the real strategy (MEDIUM 15 HARD):
  MEDIUM 21 HARD                  faster in  95% of runs, tied in 2%; mean gap -4.3 s
  MEDIUM 15 HARD 34 HARD          faster in   4% of runs; mean gap +7.6 s
  MEDIUM 10 HARD 24 HARD 38 HARD  faster in   0% of runs; mean gap +26.6 s

Where the odds come from: win share and mean gap to the clean-air best, by kind of run:
                                   No SC or VSC (291)       VSC only (212)     Safety car (497)
MEDIUM 15 HARD                          0%     +4.2 s        0%     +4.2 s        9%     +4.5 s
MEDIUM 21 HARD                        100%     +0.0 s      100%     +0.0 s       91%     +0.0 s
MEDIUM 15 HARD 34 HARD                  0%    +12.3 s        0%    +12.7 s        0%    +11.5 s
MEDIUM 10 HARD 24 HARD 38 HARD          0%    +31.6 s        0%    +32.1 s        0%    +30.0 s

MEDIUM 21 HARD is fastest in 95% of runs (+- 0.7 points): 100% of the runs with no safety car
or VSC and 94% of the runs with one.
MEDIUM 15 HARD is fastest on its own in 4% of runs, only when a safety car starts on laps 11-14
(the middle 80% of those runs); it ties for fastest in 2% more (the same pit laps after the
reaction rule).
...
1,000 runs x 4 strategies in 0.05 s.
```

A safety car slows its laps whatever the tyre, slows the next lap a little, and makes a stop with its in-lap under it cheaper. A VSC does the same without the slow restart lap. `--no-react` turns the reaction rule off; at Monza the best one-stop wins 95.5% of runs either way.

Measured with `--measure` on the three races on disk that had one:

| Measured | Jeddah 2024, SC laps 7-9 | Singapore 2023, SC laps 20-22, VSC laps 44-45 | Spielberg 2024, VSC lap 66 (46 s) | Default |
|---|---|---|---|---|
| Safety car lap, x clean lap | 1.60 (4 cars that stayed out) | 1.45 (3 cars) | - | 1.52 |
| Restart lap, x clean lap | 1.028 (18 cars) | 1.027 (18 cars) | - | 1.03 |
| VSC lap, x clean lap | - | 1.32 (11 cars) | 1.26 (18 cars) | 1.29 |
| Stop under a safety car | 12.8 s, 0.60 of the 21.4 s green stop (14 stops) | 17.5 s, 0.58 of 30.2 s (15 stops) | - | 0.59 |
| Stop under a VSC | - | 31.5 s, 1.04 of 30.2 s (6 stops) | no stop under it | 1.0 |

Lap factors cover every lap race control counts, the deploy lap included: the first full lap behind the safety car was 58-84% slower than a clean lap, the deploy lap 20-38%. A stop's cost is its in-lap plus out-lap against cars not stopping on those laps. The green stops behind the fractions rest on only 5 and 4 stops, and the VSC stop on 6 stops at one race, so treat them as rough.

`python -m f1sim.risk 2024 Jeddah --check` replays each classified driver's real strategy with Jeddah's real safety car (laps 7-9). The mean absolute error falls from 162.8 s to 20.5 s over 18 drivers, all of it the model running fast. This is partly in-sample: with Jeddah's own numbers it is 6.5 s, with Singapore's 40.9 s, so the safety car factor depends on the track. Singapore 2023 falls from 185.7 s to 16.8 s, Spielberg 2024 (VSC) from 23.8 s to 9.1 s.

Limits: the chances, lengths and start laps of safety cars and VSCs, and the reaction rule, are assumed, not measured, and they set the odds; change them with the flags. It is one car against the clock: no bunching behind a safety car, track position, red flags, double stacking, lower tyre wear on slow laps or rain. The measured costs rest on three races.

```python
from f1sim.risk import RiskConfig, run_risk, measure_neutral

res = run_risk(sim, 16, [real_strategy(race, 16), Strategy(["MEDIUM", "HARD"], [21])],
               RiskConfig(sc_chance=0.3), runs=1000, seed=1)
res.win_shares()             # share of runs each strategy is fastest (ties shared)
res.head_to_head(1, 0)       # (share faster, share tied, mean gap in s)
measure_neutral(race, model, sim)   # safety car and VSC costs at a race that had them
```

### Try strategies in the browser

```bash
python -m f1sim.web 2024 Monza --html monza.html
```

This writes one page you open in any browser, with no internet needed. Pick a driver, set the number of stops, the tyre for each stint and each pit lap; the page shows your total against the real strategy (both simulated), the real race time, a stint table and a chart of the running gap. It starts from the driver's real strategy, has buttons for the real strategy and the optimizer's best, and warns about one-compound strategies and stints past a compound's cap or under the shortest stint. The address bar holds a link to the strategy on screen, e.g. `#driver=LEC&s=M-20-H`.

The page is made on your computer from the local race cache and is not committed, because OpenF1 data is for non-commercial use. Without `--html` nothing is written, and the command will not overwrite a file unless you add `--force`. The page runs the same simulator in JavaScript and checks itself on load against totals from the Python simulator; its footer says "Self-check: N of N totals match" or shows a red warning.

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
│   ├── sim.py    # race simulator: strategies, pit and start loss, replay and holdout checks
│   ├── compare.py  # your strategy vs the real one: text, +- range, HTML charts
│   ├── optimize.py # best strategy search, why it wins, field check
│   ├── risk.py     # safety car risk: Monte Carlo runs, SC/VSC measurement, check
│   └── web.py      # one self-contained web page to try strategies in the browser
├── tests/        # offline tests
├── data/         # local cache of downloaded race data (not committed)
├── README.md
└── LICENSE
```

## Disclaimer

This is an unofficial fan project. It is not associated in any way with Formula 1, the FIA, or any team. F1 and FORMULA 1 are trademarks of Formula One Licensing B.V.

## License

Code: [MIT](LICENSE). Race data: see [Data](#data).
