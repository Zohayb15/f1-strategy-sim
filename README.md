# F1 Strategy Simulator

[![tests](https://github.com/Zohayb15/f1-strategy-sim/actions/workflows/tests.yml/badge.svg)](https://github.com/Zohayb15/f1-strategy-sim/actions/workflows/tests.yml)

What if a team had pitted five laps later? Picked hard tyres instead of mediums? Stopped twice instead of once?

This project replays real Formula 1 races lap by lap and lets you test a different tyre and pit strategy against what really happened.

## Try it

Python 3.10 or newer, standard library only: nothing to install.

```bash
git clone https://github.com/Zohayb15/f1-strategy-sim.git
cd f1-strategy-sim

# Leclerc at Monza 2024, pitting on lap 20 instead of 15
python -m f1sim.compare 2024 Monza LEC "M 20 H" --summary

# The best 1 to 3 stop strategies for him
python -m f1sim.optimize 2024 Monza LEC

# A page to try strategies in the browser
python -m f1sim.web 2024 Monza --html monza.html
```

The first run of a race downloads about 8 small files from [OpenF1](https://openf1.org) (about 15 seconds); later runs use a local cache. Any race from 2023 on works: `python -m f1sim.compare 2025 Suzuka NOR "M 25 H"` (Norris stopping 4 laps later than he did).

## What it can answer

| Question | Command | How far to trust it |
|---|---|---|
| What if this driver had pitted on another lap, or used other tyres? | `compare` | On the dry races checked, it predicts a driver left out of the fit to within 0.23 to 0.47 s a lap on average. A few seconds' difference over a race is inside its error, and it says so. |
| What was the best strategy? | `optimize` | Same model; it is hindsight, fitted on the race itself. |
| What did practice say, before the race? | `forecast` | Weak: on 2024 it matched the winner's stop count in 3 of 19 dry races; reusing last year's race did better. See [Forecast from practice](#forecast-from-practice). |
| How likely is a safety car to wreck a strategy? | `risk` | Safety car and VSC odds are measured from 93 races; too few per circuit to tell tracks apart. |
| What if the track were hotter? | `compare --track-temp +10` | Wear +18.9 % per 10 C, measured across 82 races, but the range includes 0. |
| When should a driver have switched to intermediates, or back to slicks? | `wet` | Rougher: 0.39 to 0.91 s a lap (1.94 at Melbourne 2025), and it refuses laps it has no data for. |
| Where would the driver rejoin after a stop, and could they pass? | `traffic` | Dirty air and passing are measured from 82 races, but checked on four races it places drivers worse than the plain model (41 against 53 of 77 exactly right). |

Every tool is one car against the clock except `traffic`. The numbers come from the same race, so they are hindsight, except in `forecast`, which fits the tyres on practice (see [Forecast from practice](#forecast-from-practice)). Each section below says how the accuracy was checked.

## Walkthrough: Leclerc at Monza 2024

The offline tests run on Python 3.10 to 3.13 (Linux) and 3.13 (Windows) at every push.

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
Compound  Laps  Stints  Pace vs MEDIUM new  Degradation s/lap  Curvature s/lap^2
MEDIUM     236      19  reference           +0.037 +- 0.013   none (straight)
HARD       666      29  -0.352 +- 0.109     +0.050 +- 0.005   none (straight)

Wear shape: a straight line in tyre age for every compound. A curve is off by default (it did not lower the green-lap holdout error); --curve tries one per compound.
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

**Safety car risk**: run the race 1,000 times with random safety cars and VSCs. How often they come, how many per race, how long they last and where they start are measured from race control in all 93 races of 2023-2026, and every input is labelled "measured (93 races, 2023-2026)" or "assumed". `--no-react` turns off the rule that moves a stop under a safety car; `--measure` and `--check` use the race's real safety cars.

```bash
python -m f1sim.risk 2024 Monza LEC
```

```
  Safety car chance per race 47%              --sc-chance       measured (93 races, 2023-2026)
  VSC chance per race        46%              --vsc-chance      measured (93 races, 2023-2026)
...
Strategy                       Role        Clean s  Mean s Gap P10    P50    P90   Wins   +-
MEDIUM 15 HARD                 real         4483.9  4646.6    +2.2   +4.2   +5.7   3.6%  0.6
MEDIUM 21 HARD                 best         4479.6  4642.2    +0.0   +0.0   +0.0  94.5%  0.7
...
```

Each measured input has a flag to set your own (`--sc-chance`, `--sc-laps`, `--one-each`, `--starts uniform` and more; `-h` lists them). `--odds track` uses this circuit's own chances, labelled "measured, blended with all races". A circuit has only 3 or 4 races (Imola and the 2026 newcomers have fewer and get none), and 0 of 4 cannot mean never, so each circuit's count k of n is blended with all races: chance = (k + a) / (n + a + b), with a beta prior fitted across the 26 circuits (empirical Bayes, method of moments). On 2023-2026 the circuits differ no more than chance would make them (the shares vary by 0.079 for safety cars and 0.060 for VSCs; binomial noise alone gives 0.081), so the prior weight a + b is infinite and every circuit gets the all-races rate: Jeddah's 3 of 3 safety cars and Monza's 1 of 4 both become 47%. Four races per circuit are too few to show a difference between tracks, if there is one.

**Safety car odds**: the numbers risk uses, and how to remake them. This is the only command that downloads for them: one race control file per race, 2023 to the current season (about 95 files, three and a half minutes the first time). Races not run yet, and races with no race control data, are left out.

```bash
python -m f1sim.history
```

```
Safety cars and VSCs measured from race control: 93 races, 2023-2026
Safety car: in 44 of 93 races (47%); 62 in all, 0.67 per race
  Per race (count: races): 0: 49, 1: 30, 2: 10, 3: 4
  Length in laps (laps: periods): 2: 1, 3: 12, 4: 19, 5: 9, 6: 7, 7: 3, 8: 2; median 4; 53 periods
  9 more with no length (a red flag inside, no end message, or deployed again)
  Start on lap 1: 12 of 62 (19%). ...
VSC: in 43 of 93 races (46%); 60 in all, 0.65 per race
...
```

One safety car in five starts on lap 1, so starts follow the measured spread rather than being even. The simulator cannot neutralise the standing start, so those run from lap 2. `--code` prints the block stored in `f1sim/history.py`; paste it over the old one to update.

**Weather**: track and air temperature, rain, and a check of whether temperature can be fitted inside one race (it cannot; see [Weather](#weather)).

```bash
python -m f1sim.weather 2024 Monza
```

To try a hotter or cooler track, add `--track-temp` to `compare`, `optimize` or `risk`. Tyre wear then changes by +18.9 % per 10 C, measured across races (with a range that includes 0) (see [Weather](#weather)); `--wear-per-10c` sets your own value, and `--wear-per-10c 0` turns it off.

```bash
python -m f1sim.optimize 2024 Monza LEC --track-temp +10
```

```
Weather what-if, your setting: track +10 C vs the real race (which ran 43.5-51.7 C). Tyre wear +18.9 % per 10 C, measured across 82 races (2023-2026), +-10.3 %, 95 % range -1 to +39 %; so all tyre wear x1.19. ...
   1  MEDIUM 21 HARD                      1    4485.75    0.00      -  20-21
...
   3  MEDIUM 16 HARD 34 HARD              2    4495.85   10.10    1.9  12-21, 30-39
```

10 C hotter costs the best one-stop 6.1 s; the two-stop stays 10.1 s behind. With `--wear-per-10c 100` (wear twice as fast) the two-stop comes within 0.16 s.

**Make the browser page**: one HTML file to try strategies, no internet needed. It has the same weather what-if as the commands: a track temperature change (your setting, 0 by default, so nothing changes) and the wear per 10 C (the measured +18.9 % by default, which you can change). Under the result, an "In traffic" part races the strategy through the real field, as `traffic` does (see [Traffic](#in-the-browser)): most likely place and the spread of places, time at the flag against the real race, time lost to traffic, and where each stop rejoins. An "On track" part drives both strategies around the real circuit in 3D (see [On track](#on-track)).

```bash
python -m f1sim.web 2024 Monza --html monza.html
```

**Every race of a season in one page**: `all` instead of a place makes one file with a race menu at the top.

```bash
python -m f1sim.web 2024 all --html 2024.html
```

For 2024 that is all 24 races in under 8 MB (7,375,360 bytes). Montréal, Silverstone and São Paulo were wet, which the dry model cannot simulate, so the wet-race model runs them (see [Wet races](#wet-races)), with the same page and script, marked "(wet)" in the menu. A wet race that the wet-race model cannot simulate either stays greyed out, with the reason under "About this page"; in 2024 there is none. Choosing a race loads the page again on it, which takes a few seconds, and keeps the view you had; a link such as `2024.html#race=suzuka` opens on that race. The first run downloads the races that are not cached yet, so give it some minutes; after that it takes about two.

**Run the tests** (615, offline; the ones that run the pages' JavaScript are skipped without `node`):

```bash
python -m unittest
```

## How far to trust it

Simulated minus real race time, mean absolute error over each race's drivers:

| Race | Replay, in-sample (median) | Holdout, per lap |
|---|---|---|
| Monza 2024 | 5.7 s (3.0 s) | 0.25 s |
| Spielberg 2024 | 23.8 s (20.6 s); 9.5 s on green laps | 0.44 s; 0.23 s on green laps |
| Sakhir 2024 | 11.9 s (3.4 s) | 0.38 s |
| Barcelona 2024 | 6.0 s (4.1 s) | 0.23 s |
| Budapest 2024 | 6.1 s (4.2 s) | 0.47 s |
| Zandvoort 2024 | 6.6 s (3.8 s) | 0.24 s |
| Suzuka 2024, from the restart on lap 3 | 6.9 s (3.3 s) | 0.38 s |
| Mexico City 2024, from the restart on lap 7 | 5.4 s (4.8 s) | 0.29 s |
| Spielberg 2023, from the restart on lap 4 | 36.9 s (36.8 s); 7.6 s on green laps | 0.44 s; 0.22 s on green laps |

Sakhir's mean is pulled up by one driver (SAR, 96 s off). Lap 1 was neutralised at Suzuka 2024 (red flag), Mexico City 2024 and Spielberg 2023 (safety car), so they are compared from the restart. Silverstone 2024 could not be checked this way (rain); see [Wet races](#wet-races).

| Other check | Result |
|---|---|
| Safety car check, Jeddah 2024 | 162.8 s without the real safety car, 20.5 s with it |
| Field check, Monza 2024 | model: 1 stop for all 19 drivers; really 9 one-stop, 9 two-stop, 1 three-stop |
| Field check, Spielberg 2024 | model: 2 stops for all 20; really 16 two-stop, 3 three-stop, 1 four-stop |

Result: mean absolute error of simulated minus real race time (green laps leave out safety car and VSC laps); for the field check, stop counts. Replay fits the model on the same race; holdout fits the tyres without the driver and takes their pace from the first stint only. Reproduce with `python -m f1sim.sim 2024 Spielberg`, `python -m f1sim.risk 2024 Jeddah --check` (partly in-sample) and `python -m f1sim.optimize 2024 Monza`.

Limits:

- Traffic, overtaking and track position are only in `f1sim.traffic`, where the other cars replay their real race and react to yours only by being held up or covering a stop (see [Traffic](#traffic)); every other tool is one car against the clock, so it usually comes out fast. Checked on four races, the traffic model does not place drivers better than the clean-air model.
- Tyre wear is a straight line in tyre age (a curve is off by default; see [Tyre wear shape](#tyre-wear-shape)); stints are capped at the oldest tyre age seen, so no curve or line runs past the data. A sudden "cliff" is not modelled.
- The numbers come from the same race: hindsight. `f1sim.forecast` fits the tyres on practice instead, and on 2024 it predicts the race poorly (see [Forecast from practice](#forecast-from-practice)).
- At Montreal, Melbourne and Monaco, OpenF1's stint data often starts the new tyre one lap before the pit stop. When the pit record and the pit-out lap agree, the stop is put on the pit record's lap (249 stops in 10 of the 93 races). This lowered the green-lap replay error at Melbourne 2024 from 13.0 to 9.5 s and at Monaco 2025 from 15.0 to 10.3 s; Melbourne 2026 went from 11.1 to 12.0 s.
- Stint data and pit records can disagree about where a stop is, and a car can drive through the pit lane without changing tyres. `real_strategy` pairs each stint change with a pit record or pit-out lap (`match_stops` in `f1sim/sim.py`): a record is used once, the stops that changed tyres are paired first (as many as can be, exact lap before early start), and when the stint data splits on the same compound with the tyre age carrying on, under a safety car, VSC or red flag, it is a pass through the pit lane and not a stop (before, each pass was a stop). A same-set pit stop on a green lap (a stop-go penalty) is still a stop: it costs real time. Two changes that cannot be told apart are refused with a message saying so (no race hits that today). This replaces "pit laps must be strictly increasing", which refused 17 drivers at Montreal 2025, 9 at Monte Carlo 2026 and 4 at Kuala Lumpur 2026. Montreal 2025 ended behind the safety car ("all cars to follow the safety car through the pit lane", laps 67-69): OpenF1 splits every car's stint each lap and has a pit row each lap, so the same stop was counted 2 or 3 times. Monte Carlo 2026 has the same passes (laps 58-66), then changes on consecutive laps under the red flag (in-laps 67 and 68): with the stint data a lap early, the stint starting on lap 68 also fitted lap 67's record and took it from the stint before. At Kuala Lumpur 2026 a one-lap INTERMEDIATE stint on lap 2 (no pit record on lap 1) took lap 2's record from the SOFT stint after it; now that stint has the record, and the one-lap stint is a change with no pit record, as for the 20 other drivers there. Green-lap replay before / after (`python -m f1sim.sim <year> <place>`): Montreal 2025 no driver could be replayed / 17 drivers, 6.60 s, holdout 0.281 s a lap; Monte Carlo 2026 6 drivers 7.35 s / 15 drivers 12.07 s (the 6 old ones alone 7.35 / 7.07 s; the 9 added are worse, one 66 s off), holdout 0.383 s a lap over 6 / 0.766 over 13, pit loss 23.62 / 22.30 s, start loss +12.83 / +14.24 s, restart loss +10.52 / +11.53 s; Kuala Lumpur 2026 `sim` still stops (no usable lap 1 times to measure the start loss from), so there is no replay number, and its drivers ran inters on lap 2, which the dry tools cannot simulate anyway. Removing the passes also changed 35 drivers in 5 other races (Lusail 2024, Baku 2026, Mexico City 2026, Miami 2024, Silverstone 2023); their green-lap replay and holdout did not move (to 0.01 s), but their all-lap error did: Lusail 2024 from 309 to 362 s, because `sim` has no safety car laps and a phantom stop used to add pit loss to a safety car lap by accident.
- Small differences are inside the model's error. The tools say "too close to call" when the +- includes zero.
- Safety car and VSC chances, counts, lengths and start laps are measured from 93 races (2023-2026). Per circuit that is only 3 or 4 races, too few to tell tracks apart, so `--odds track` gives every circuit the all-races rate for now. Safety cars and VSCs are drawn independently (22 of the 93 races had both; independent draws give about 20). Periods with a red flag inside, or with a missing message, are counted, but their length is not used. 2026 race control logs mark a red flag only as "SESSION ABORTED" or "RED FLAG - RACE SUSPENDED", with no flag; these count as red flags (12 of the 93 races had one; 8 were found before). A safety car with a red flag inside and no end message ends with the red flag (Monza 2026). The reaction rule is an assumption. The lap and stop costs are measured from three races (thin evidence); the VSC stop cost rests on six stops at one race.
- SOFT was not fitted at Monza or Spielberg 2024 (too few clean laps).
- A compound run on clean laps only by drivers who ran no other fitted compound is not fitted: its pace cannot be told apart from theirs (Spa 2025: HARD).
- OpenF1 sometimes labels intermediates as slicks. A dry-labelled stint is taken to be on inters when the stint before it is INTERMEDIATE or WET, there is no pit stop at the label switch, it ends at a pit stop onto a dry stint, and its green laps are more than 7 % slower (median) than the driver's next stint (`WET_LABEL_SLOW` in `f1sim/tyres.py`; rule set before it was run). Its laps are then INTERMEDIATE for the dry tools: left out of the tyre fit, and the driver cannot be simulated. Over all 93 cached races it fires only at Spa 2025 (all 20 drivers, laps 2-11 to 2-13, 14 to 17 % slower) and Kuala Lumpur 2026 (5 drivers, laps 2-9, 9 to 10 % slower; their times match the cars labelled INTERMEDIATE there), both wet races. Spa 2025 is no longer refused by name: its tyre model fits MEDIUM on the slick laps (492 laps, RMSE 0.43 s), and `sim` stops there because every stop is from inters, so there is no green stop to measure the pit loss from, as at other wet races; use `f1sim.wet`, which replays all 20 drivers there. Messier labels are not caught (at Kuala Lumpur 2026 several cars switch label without a stop through a one-lap stint). `f1sim.wet` and its page read the same relabelled stints (it calls `tyres.stints_for`; its `--find` list reads only the stint labels, so it counts just OpenF1's INTERMEDIATE laps for these two races).
- Melbourne 2023 has no pit records, so its stops are placed from the pit-out laps. Every finisher ended on SOFT, which is not fitted (8 clean laps, from two drivers on laps 5-6 and 47-52); no clean laps are thrown away wrongly: the finishers' SOFT laps (54-58) all ran behind the safety car or during the last red flags. So the replay and holdout now drop a last stint on an unfitted compound when every one of its laps is under a safety car, VSC or red flag (or a restart lap), which the green-lap error leaves out anyway, and compare up to the lap before its in-lap. Melbourne 2023: 12 drivers replayed (none before), 1.70 s on green laps; the holdout still has nobody (every stop was a free red flag change). The rule also lets 3 more drivers into Baku 2024 (SOFT under the final VSC): replay 5.90 s on green laps over 11 drivers before, 6.11 s over 14 now; holdout 0.536 s/lap over 12 before, 0.516 over 13 now.
- Monza 2024 fits MEDIUM slower than HARD when new, which the tool flags.
- When lap 1 ran under a red flag, safety car or VSC, the race is simulated and compared from the restart; the laps before it are left out, and tyre changes before it are not stops (free under a red flag). The safety car risk runs draw periods from the lap after the restart, with no lap 1 starts. A later red flag is not modelled: its stoppage is in the real total (read the green-lap error). A tyre change during it is free, as it was in the race, in `sim`, `optimize`, `compare`, `risk`, `traffic` and the page; a stint that OpenF1 splits at the red flag on the same tyres is not a stop. The logs do not say when racing resumed, so the red flag runs to the last of the 3 laps after the restart message whose field median is over 1.5 x the race median (`RESTART_SLOW`, `RESTART_WINDOW` in `f1sim/tyres.py`). The first racing lap after such a red flag (the lap after its restart lap) gets a restart loss, like the start loss: the median over the field of real minus model on that lap, each car on its own lap (a lapped car's can be one lower), used from 3 drivers (`RESTART_MIN_DRIVERS` in `f1sim/sim.py`; rule set before the replay and holdout were run). It is measured whether the restart was standing or rolling (race control says which); every dry race with one had a standing restart, so the data cannot tell the two apart. At Monte Carlo 2026 the standing start falls in that lap (+10.5 s with the 6 drivers that could be read then, +11.5 s over the 15 now); elsewhere the start is inside the restart lap and the next lap costs +0.3 to +1.3 s. Green-lap replay, before / after, and holdout per lap: Monte Carlo 2026 10.86 / 7.35 s, 0.435 / 0.383 s (6 drivers; 12.07 s and 0.766 s over 15 and 13 drivers since the pit lane fix above); Mexico City 2023 6.95 / 6.78 s, 0.230 / 0.230 s; Zandvoort 2026 10.96 / 10.70 s, 0.339 / 0.339 s; Monza 2026 4.33 / 4.27 s, 0.540 / 0.540 s; Mexico City 2026 4.55 / 4.42 s, 0.312 / 0.311 s. None got worse. Melbourne 2023 (+1.27 s after lap 8) has no earlier number; Zandvoort 2023 and Sao Paulo 2024 are wet. A stop whose in- or out-lap is that lap is left out of the pit loss. Drivers who ran intermediates or wets cannot be simulated with these tools; `f1sim.wet` simulates them with a rougher model (see [Wet races](#wet-races)).
- Track temperature: its effect on wear is measured across races, not inside one (+19 % per 10 C, 95 % range -1 to +39 %, so not clearly above 0; only +12 % without 2026), and pace on new tyres is assumed not to change. The `sim` command does not take it.

## Wet races

The tools above leave out every lap on inters or wets. `f1sim.wet` handles races where drivers ran them, to ask "what if this driver had switched to inters two laps earlier, or back to slicks one lap later?". `--find` lists the races (from cached stints only).

```bash
python -m f1sim.wet --find                                   # 11 races in 2023-2026
python -m f1sim.wet 2024 Silverstone                         # conditions, accuracy, switch check
python -m f1sim.wet 2024 Silverstone LEC                     # each switch moved -5 to +5 laps
python -m f1sim.wet 2024 Silverstone LEC --inters +3         # to inters 3 laps later
python -m f1sim.wet 2024 Silverstone LEC --strategy "M 22 I 37 S"
python -m f1sim.wet 2023 Zandvoort VER --slicks -3           # back to slicks 3 laps earlier
python -m f1sim.wet 2024 Silverstone HAM --slicks -2         # refused in strict mode (see below)
python -m f1sim.wet 2024 Silverstone HAM --slicks -2 --allow-filled
python -m f1sim.wet 2024 Silverstone --html silverstone.html # browser page, every driver
```

The page (one HTML file, no internet needed) looks and works like the dry page, track view included, and the season page (`python -m f1sim.web 2024 all`) uses it for wet races: pick a driver, drag a stop on the lap strip, change the tyres after it, or reset to the real strategy, and see the total against the real one (both simulated by the wet model), the running gap lap by lap, and which laps are measured and which filled. A link can still move a switch with `inters=` and `slicks=`, as `--inters` and `--slicks`. It is strict by default and refuses with the same reasons as the command: first which laps were not measured on which tyre, and how many cars ran a clean lap on it then (3 are needed), then the command's own text; the cars keep the last strategy that ran. An "Allow filled laps" box does what `--allow-filled` does, with the same warning. It also shows each switch moved -5 to +5 laps (a Try button sets it) and the track condition table. The tyre cards leave out tyre wear (the wet model has none), and "In traffic" is off, since the traffic model was measured on dry races only.

In the track view, the other cars come from their real line crossings, with their team colours, and Follow and the nearest-car buttons work as on the dry page. Safety car and VSC laps take the field's median time, so the cars drive them slowly. A red flag lap is far longer (at São Paulo 2024 about 1,500 s, the field's median): any lap over 3 times the drawn lap is driven in 1.6 times the drawn lap, about a safety car's pace, and then the car stands in a queue at the line for the rest of the model's time; the next lap starts from a standstill. In the race the cars waited in the pit lane, and the page says so. The time is the model's, so the totals do not change. At São Paulo 2024 only inters were measured, so other tyres are refused, and with no tyre wear new tyres are no faster: moving a stop only changes what it costs (a full stop under green flags, less under a safety car or VSC, nothing in the red flag), and the page says that too. The rain and the wet road in the picture come from OpenF1's weather readings and the share of cars on inters or wets each lap: an illustration, not measured. On load it reruns, in the browser, what-ifs worked out in Python (every switch shift, random strategies, typed ones, strict and not) and must match every total within 0.001 s, every filled-lap count and the exact text of every refusal: 1338 of 1338 at Silverstone 2024, 1096 at Zandvoort 2023, 973 at Melbourne 2025, 1004 at Spa 2025 (20 drivers, inters on laps 2 to 12), and all 11 races pass.

Leclerc went to inters on lap 19 at Silverstone 2024; the model has him about 28 s faster going 3 laps later, and still gaining at lap 24, the last lap its switch table tries (5 laps later, 59 s). In strict mode most switch laps cannot be moved, because the laps around a switch are when the fewest cars run clean laps on the new tyre: none of Hamilton's switches at that race can be moved at all.

The races: Monaco 2023, Zandvoort 2023, Montreal 2024, Silverstone 2024, Sao Paulo 2024, Melbourne 2025, Silverstone 2025, Spa 2025, Montreal 2026, Kuala Lumpur 2026 and Sao Paulo 2026. At Spa 2025, Montreal 2026 and Kuala Lumpur 2026 inters were used only on the first laps (1 to 13 laps; at Spa 2025 OpenF1 labels laps 2 to 12 as slicks, and the relabel finds them).

The model: lap time = driver pace + track condition for that lap and tyre type (slick, inter or wet), both measured from the whole field by alternating medians on clean laps. A condition counts as measured when at least 3 cars ran a clean lap on that tyre type that lap. Where fewer did, it is filled from the same tyre type within 2 laps, or, for inters and wets, from that lap's slick time with a straight line fitted on the laps where both were measured. Slick times are never guessed from inter times, since an inter is slow both on a dry and on a very wet track; such a lap cannot be simulated, and the tools say so. Safety car, VSC and red flag laps take the field's median time. A stop costs the green pit loss measured in the race; under a safety car or VSC the measured cost if 3 or more stops and above 0 s, else the green cost x 0.59 (from `f1sim.risk`), and the output says which; during a red flag, nothing. A cost of 0 s or less is never used. When no stop in the race was made under green flags, there is no green pit loss to measure, so it is borrowed from the same circuit in another year: the dry tools' green pit loss there (`f1sim.sim`, on that race's own tyre model). Pit lane time is mostly track layout, so it is a fair stand-in, but it is not measured in the race and the output says so, naming the race and its stop count. The rule: every other year from 2023 on, nearest first, a tie going to the earlier year; a year is skipped if that race was not run, had any laps on inters or wets, cannot be fitted, or has no green stop. If none works, the race cannot be simulated, and the tool lists each year and why. This happens only at Melbourne 2025 (every stop was at or next to a safety car), which borrows Melbourne 2024's 20.70 s (in-lap +14.38 s, out-lap +6.32 s; 28 green stops). Melbourne 2026, tied for nearest, would give 16.56 s from 7 stops, and Melbourne 2023 has no green stop: the borrowed number is uncertain by several seconds. Melbourne 2025's 20 stops under the safety car are still measured in the race itself (22.56 s).

Strict mode (the default): on every lap where a what-if runs a different tyre type from the real race, the condition must be measured, or the tool refuses and names the laps and how many cars ran each tyre then. Filled values decide the answer on exactly those laps, and they can be many seconds off: at Silverstone 2024, HAM back on slicks 2 laps earlier gets slicks on laps 37-38 copied from the drier lap 39, while nobody ran slicks then (12 and 4 cars on inters), and comes out 14.6 s faster. `--allow-filled` lets such laps through, with a warning that names them; its rough error figure then covers the measured laps only.

How far to trust it, all 11 races (`python -m f1sim.wet <year> <place>`):

| Race | Replay, in-sample (median); green laps | Holdout, per lap; green | Drivers |
|---|---|---|---|
| Monaco 2023 | 25.2 s (18.6 s); 25.2 s | 0.86 s; 0.86 s | 16 / 16 |
| Zandvoort 2023 | 52.2 s (42.3 s); 12.6 s | 0.91 s; 0.36 s | 15 / 4 |
| Montreal 2024 | 41.6 s (37.3 s); 27.2 s | 0.63 s; 0.77 s | 11 / 9 |
| Silverstone 2024 | 10.3 s (9.3 s); 10.3 s | 0.39 s; 0.39 s | 17 / 15 |
| Sao Paulo 2024 | 18.6 s (14.0 s); 10.1 s | 0.45 s; 0.44 s | 15 / 15 |
| Melbourne 2025, from lap 8; pit loss borrowed from 2024 | 31.0 s (14.5 s); 13.1 s | 1.94 s; 1.62 s | 13 / 13 |
| Silverstone 2025 | 19.9 s (18.7 s); 12.4 s | none (see below) | 13 / 0 |
| Spa 2025, from lap 2 | 13.5 s (14.4 s); 7.7 s | 0.45 s; 0.45 s | 20 / 20 |
| Montreal 2026 | 19.9 s (16.5 s); 10.4 s | 0.76 s; 0.31 s | 12 / 12 |
| Kuala Lumpur 2026 | 117.2 s (107.4 s); 112.0 s | 1.17 s; 0.84 s | 19 / 6 |
| Sao Paulo 2026 | 19.9 s (14.7 s); 19.9 s | 0.49 s; 0.49 s | 20 / 20 |

Mean absolute error of simulated minus real time, as in the dry table; "Drivers" = replay / holdout. The holdout per lap is 0.39 to 0.91 s for the other races, against 0.23 to 0.47 s for the dry races: the wet model is rougher. Melbourne 2025 is worse, 1.94 s, and its holdout does not test the pit loss: the borrowed green loss is the same with or without the driver. The holdout needs 5 clean laps before a driver's first stop; at Silverstone 2025 nobody had them, and at Kuala Lumpur 2026 only 6 drivers did (1.17 s a lap, worse than every race but Melbourne 2025). Kuala Lumpur 2026 is also the worst replay: nearly everyone pitted after lap 1, and lap 2 alone is 60 s slower in reality than in the model, on average over 19 drivers (lap 1 is 18 s slower).

Spa 2025 and Kuala Lumpur 2026 are read with the dry tools' relabel of mislabelled inters (`tyres.stints_for`; see the limits of the race simulator). Their rows, and what they were: with OpenF1's labels as they are, Spa 2025 was 13.6 s (13.5 s); 9.4 s, 0.59 s; 0.59 s, 20 / 20, and Kuala Lumpur 2026 142.9 s (133.7 s); 143.0 s, no holdout, 12 / 0. After the dry tools were relabelled and `f1sim.wet` was not, the two disagreed on every Spa 2025 lap (the strategies said inters, the lap model slicks), so all 20 Spa drivers were refused and Kuala Lumpur 2026 replayed 7 drivers at 154.0 s; the table in the README was not re-run then. Now both read the same stints: Spa 2025 20 drivers, the replay a little better on green laps (7.7 against 9.4 s) and the holdout clearly better (0.45 against 0.59 s a lap); Kuala Lumpur 2026 19 drivers, better than the 12 on raw labels (117.2 against 142.9 s), the 7 on mixed labels, and with a holdout for 6 drivers. These changes are after seeing the results, like the others in this section. The relabel rests on more at Spa 2025 (all 20 drivers, 14 to 17 % slower) than at Kuala Lumpur 2026 (5 drivers, 9 to 10 % slower).

Switch check: for the first five finishers, each real switch between slicks and inters/wets is moved alone by -5 to +5 laps, and the model picks the best. 69 switches in 9 races (Spa 2025 now has 5, Kuala Lumpur 2026 5; the previous count, 61 in 8 races, was from before the relabel, and 60 in 8 races on the code just before this change). In strict mode the real lap is within 2 laps of the model's best for 61 of 69, but that number says little: 27 switches can try only the real lap (so they pass by default), and of the other 42, 34 have the best at the edge of what can be tried. Of those 42, 34 are within 2 laps. With `--allow-filled`, 48 of 69 are within 2 laps, with the best at the edge for 48. Neither is a real pass.

Which numbers came after seeing results: a first version, set before any result, also guessed slick times from inter times and filled gaps of any length. It failed the switch check (13 of 62 switches sensible; at Silverstone 2024 it had slicks lapping in 93 s in the rain, against about 103 s for inters). The fill rules, strict mode and the rule against stop costs of 0 s or less were all added after seeing results, so every number in this section is post-hoc. Strict mode changes only the switch check. The fill rules also move the replay and holdout rows (the first version gave Silverstone 2024 12.9 s and 0.53 s/lap, against 10.3 s and 0.39 s/lap now), and the stop cost rule moved Melbourne 2025's row (42.5 s and 1.98 s/lap before). Later, putting stops on the lap of the pit record when the stint data starts a lap early (see the limits of the race simulator) changed Montreal 2024 (62.3 s and 1.00 s/lap before) and Montreal 2026 (37.1 s and 1.00 s/lap before; 3 fewer drivers in the replay, since with the stops moved too few clean inter laps are left to measure the first laps), and left Melbourne 2025 with no green-flag stop. Borrowing the green pit loss from another year was added after that, with its rule (above) set before Melbourne 2025's numbers were seen.

Not handled: tyre age and wear in a wet race; the slick compounds (pooled as one); slicks on laps when almost nobody ran them (refused, even with `--allow-filled`); any switch onto a tyre nobody was running on those laps (refused in strict mode, a guess with `--allow-filled`); one pace per driver for wet and dry; traffic. The conditions come from the same race: hindsight. In the replay, a driver's own real tyre may still use filled laps (counted in the replay's "Filled" column).

## Weather

Rain: OpenF1 reports rain once a minute. A lap on dry tyres with rain falling during it (or within 30 s) is left out of the tyre model, and the tool warns. Laps on a track still drying after the rain are kept and can look slow.

Track temperature, inside one race: `python -m f1sim.weather 2024 Monza` refits the tyre model with two more terms, lap time per C and extra wear per C, and reports them without using them. On four races the answers disagree, some in the wrong direction:

| Race | Track temp | Temp vs lap number | Lap time per C hotter | Fit error without / with |
|---|---|---|---|---|
| Monza 2024 | 44-51 C | -0.95 | +0.03 +- 0.04 s | 0.552 / 0.551 s |
| Spielberg 2024 | 44-49 C | -0.76 | +0.00 +- 0.02 s | 0.449 / 0.441 s |
| Jeddah 2024 | 30-32 C | -0.91 | -0.32 +- 0.13 s | 0.566 / 0.560 s |
| Singapore 2023 | 35-37 C | -0.97 | +0.90 +- 0.16 s | 0.918 / 0.879 s |

"Temp vs lap number" is their correlation: the track cools almost steadily through each race, so temperature moves with fuel burning off and the track gaining grip, and lap times cannot tell them apart.

Track temperature, across races: the same circuit ran at different temperatures in different years (Montreal: 30 C in 2023, 50 C in 2025, 18 C in 2026). `python -m f1sim.weather --across` fits the tyre model on every race of 2023-2026, then fits each compound's degradation = circuit effect + year effect + compound effect + beta x the race's mean track temperature, weighted by 1 / stderr^2. The first run downloads every race (about 650 requests, 20 minutes); later runs use the cache.

82 races are used. 11 are left out as wet (more than 10 % of laps on wet tyres or in rain). Spa 2025 is one of them: OpenF1 labels its intermediate laps 2-12 as MEDIUM, and the dry tools now find and relabel them (see the limits of the race simulator); before, it was refused by name. 24 circuits were raced in more than one year; only they tell beta anything.

| Variant | Per 10 C hotter | 95 % range |
|---|---|---|
| s/lap: circuit + year + compound | +0.010 s/lap | +0.003 to +0.016 |
| s/lap: no year effect | +0.010 s/lap | +0.003 to +0.016 |
| s/lap: circuit x compound + year | +0.010 s/lap | +0.001 to +0.018 |
| s/lap: unweighted | +0.011 s/lap | +0.000 to +0.021 |
| s/lap: races with a fitted fuel term only | +0.010 s/lap | +0.003 to +0.017 |
| s/lap: without 2026 (new cars) | +0.006 s/lap | -0.004 to +0.015 |
| % of wear: circuit x compound + year | **+19 %** | -1 to +39 % |
| % of wear: no year effect | +20 % | +1 to +39 % |
| % of wear: without 2026 | +12 % | -11 to +34 % |

Leaving out one circuit at a time keeps the % figure between +14 % and +24 %; leaving out one year, between +12 % (no 2026) and +25 % (no 2023). Every central value is positive, the expected direction, but the main % range now just includes 0, and without 2026 it is well inside. +18.9 % per 10 C (95 % range -1 to +39 %) is the default of `--wear-per-10c`. `--track-temp` still defaults to 0, so nothing changes unless you ask. It scales every compound's wear by `1 + wear / 100 x change / 10` (both terms, for a curved compound); pace on new tyres, pit loss and start loss stay as measured. The across-races fit uses each race's straight-line degradation rates (no curves), so the % stays one comparable number per race.

History of this number: the first fit (79 races) gave +25.6 % (+6 to +45 %). Fixing red flags (a tyre change during one is free, and 2026 logs mark them differently) changed several races' degradation rates and let more races into the fit; the re-run gives +18.9 %. That change was not made to move this number, but it did, which shows how loose it is.

How far to trust it: the range is wide and includes 0, and without 2026 the effect is about half as big. The races scatter about three times more than their own standard errors say (chi-square per degree of freedom about 10), so the +- is widened to match, or clustered by circuit if that is larger. SOFT, MEDIUM and HARD are different Pirelli compounds at different circuits and years; cars change every year (2026 most); circuits get resurfaced; and each race's degradation depends on its fuel term. Year effects and circuit x compound effects soak up some of this, but not all. OpenF1 sometimes reports a track temperature of 0.0 (a missing reading); those are ignored.

## Tyre wear shape

Real tyres often lose more time per lap as they age. The tyre model can add a curvature term, curvature x tyre age^2, to each compound's straight line. It is kept for a compound only if all of these hold, a rule set before any result was looked at (`CURVE_RULE` in `f1sim/tyres.py`):

- at least 30 clean laps at tyre age 15 or more, from at least 3 drivers;
- the curvature is more than 3 standard errors above 0 (the larger of the classic and the cluster-robust one, by driver);
- it lowers the error on drivers left out of the fit (5-fold cross-validation by driver);
- when the race progress term is fitted, it still passes its own rule with the curve in.

Otherwise the compound stays a straight line. Only a quadratic was tried. The curve is **off by default**; `python -m f1sim.tyres 2025 "Marina Bay" --curve` shows it for one race, and `curvature=True` in `fit_tyre_model` turns it on in code.

Why it is off: `python -m f1sim.tyres --curve-check` compares the holdout error per lap with a straight line for every compound and with the rule, on every cached dry race of 2023-2026 (77 used; 11 wet, Spa 2025 among them, and 5 where the holdout predicts nobody are left out, and the command lists them). The condition, set before the first check, was to use the curve only if it lowers the mean green-lap holdout error over races.

| | Straight line | With the rule |
|---|---|---|
| Mean over 77 races, green laps | 0.3549 s/lap | 0.3556 s/lap |
| Mean over 77 races, all laps | 3.8924 s/lap | 3.8901 s/lap |
| Races better / worse / same, green laps | | 9 / 12 / 56 |
| Races better / worse / same, all laps | | 12 / 9 / 56 |

On green laps the change is +0.0006 s/lap (standard error 0.0009): none. On all laps it is -0.0023 s/lap (standard error 0.0017), inside the noise. The rule keeps a curve in 15 of 199 compound fits (SOFT 3 of 52, MEDIUM 7 of 75, HARD 5 of 72), in 12 races; in those, the green-lap holdout improves in 7 and worsens in 5 (mean -0.001 s/lap). In 9 other races a curve appears only in some holdout refits, with one driver left out, and 7 of those get worse (mean +0.007 s/lap): the rule flips on and off with the data, which costs as much as the curves gain.

History: the first check (before red flag tyre changes became free, Spa 2025 was refused and stops were moved to the pit record's lap at Montreal, Melbourne and Monaco) gave 0.3661 against 0.3657 s/lap, a gain of 0.0004 inside the noise, and the curve was on. The re-run gives no gain, so by the same condition it is now off. Re-run again after the restart loss after a later red flag, the relabelled Spa 2025 stints and the neutral-tail rule (see the limits of the race simulator): the table above; still no gain.

## Forecast from practice

Every other tool fits the tyres on the race itself. Teams pick a strategy from practice, so `forecast` uses only what was known before the race:

```bash
python -m f1sim.forecast 2024 Monza LEC     # forecast, then what happened
python -m f1sim.forecast --check 2024       # every race of a year
```

It finds long runs in FP1 to FP3: a stint with at least 5 laps within 3 % of its median lap, with no out-lap, in-lap or rain lap. Each lap is corrected for the fuel burnt since the run began (the assumed 0.03 s/kg x 110 kg over the race distance). Fuel loads are not published, so each run gets its own level. A compound's wear is its slope inside the runs, and its new-tyre pace comes from the run levels as driver + session + compound. The same optimizer then ranks strategies. Pit loss, start loss and the longest stint per compound are borrowed from the same circuit's race the year before, and labelled as such. A compound with no practice long run takes last year's race-fitted numbers (a fill-in). The race distance is the published one.

Checked on 2024: 22 races (Shanghai and Imola had no 2023 race to borrow from), 19 of them dry, 5 sprint weekends with one practice session. 2024 practice cost 181 downloads (1 session list, then laps, stints and weather for 60 sessions).

| Strategy source | Same stops as the winner | Same compounds in order | Regret |
|---|---|---|---|
| Forecast from practice | 3 of 19 | 3 of 19 | 11.2 s |
| Same, practice wear x k (k learned from earlier 2024 races) | 8 of 16 | 3 of 16 | 5.6 s |
| Last year's race-fitted model | 12 of 19 | 6 of 19 | 2.5 s |
| Last year's winner's strategy | 13 of 19 | 7 of 19 | 11.5 s |
| Hindsight: this race's fitted model | 13 of 19 | 8 of 19 | 0 |

Regret: the strategy costed in this race's fitted model, minus that model's best; median over the 10 races where every source can be costed. The calibrated row starts once 5 compound pairs are known, so it covers 16 races.

Wear: practice minus the race fit is +0.072 s/lap on average over 38 compound-races (race wear averages 0.073). The mean absolute difference is 0.095 s/lap, with a correlation of 0.31. Last year's race at the same circuit is closer (0.043 s/lap). Scaling practice wear by k (race over practice wear, least squares over the races already run; it ended at 0.36) brings it to 0.045. New-tyre pace against MEDIUM is off by 0.84 s on average (correlation 0.28).

Result: practice alone predicts the race poorly. Its wear rates are about 2 to 3 times the race's, and its compound gaps are mixed with fuel loads. So the raw forecast leans to extra stops on soft tyres. Even calibrated, it does worse than reusing last year's race. In 12 of the 22 races a compound had no long run, mostly HARD, and practice alone could not forecast 6 of the 19 dry races.

Not handled: fuel loads; track evolution inside a session (only between sessions); traffic on long runs; the sprint race on sprint weekends; a compound name that means a different tyre from last year; circuits with no race the year before. Wet races are not compared.

Track temperature (report only, `--check 2024 --temp`): inside a weekend, long runs in hotter sessions show +0.001 +- 0.015 s/lap more wear per 10 C (386 runs, 33 weekend-compound groups, median spread 5.6 C). That is less precise than the across-race estimate (+0.010 s/lap per 10 C, +0.003 to +0.016), so practice does not pin it down better. The defaults are unchanged.

## Traffic

`python -m f1sim.traffic` puts one car back in the field, so a strategy can be judged by where the driver would come out, not just by total time.

```bash
python -m f1sim.traffic 2024 Monza LEC "M 20 H"
```

```
      Strategy        Most likely  Chances                        At the flag  Lost to traffic
Real  MEDIUM 15 HARD  P2    60%    P1 40%, P2 60%                      +3.9 s  0.8 s
Yours MEDIUM 20 HARD  P1   100%    P1 100%                             -0.7 s  0.0 s
...
Your stops, where you rejoin (end of the out-lap):
  in on lap 20: P5 in 100% of runs, e.g. 4.6 s behind NOR, 6.3 s ahead of SAI
```

The other cars are "ghosts": they run their real race at their real line-crossing times, with their real stops. Your car follows the driver's real race up to the lap before the two strategies first differ, then runs the tyre model at its free-air pace. It loses the dirty-air time on a lap it starts within 1 s of a car. When it catches a car, it gets by with the measured chance for its pace advantage, the tyre-age gap and how close it started the lap; otherwise it is held 0.67 s behind. A ghost that catches your car is held the same way and keeps the time it lost. When your car makes a stop the driver did not really make, the car directly ahead or behind (same lap, within 3 s) may cover it by bringing its own next stop forward to the next lap (`--covers`, on by default); its laps then change by what the tyre model predicts for the new tyres, and its real pit-lane time moves with the stop. Lapping and being lapped can cost the measured time (`--blue-flags`, off by default, see below). Passes and covers are random, so each strategy is run 200 times (`--runs`, `--seed`), giving a spread of finishing places.

**Measured** with `python -m f1sim.traffic --measure` on 82 dry races of 2023-2026 (11 wet left out, Spa 2025 among them). The gaps come from the lap start times OpenF1 already gives (the moment each car crosses the line), so nothing more is downloaded. The rules (`RULES` in `f1sim/traffic.py`) were set before any number was looked at. The gap is to the car ahead on the same lap at the start of the lap. Lap times are tyre model residuals, so tyre age, fuel and driver pace are taken out.

| Gap at the start of the lap | Laps | Slower than free air (car ahead at least as fast) |
|---|---|---|
| 0-0.5 s | 1,493 | +0.45 s |
| 0.5-1 s | 5,920 | +0.07 s |
| 1-1.5 s | 4,441 | +0.01 s |
| 1.5-3 s | 9,100 | about 0 |

- Dirty air: **+0.152 s a lap** started within 1 s (+- 0.033, mean over 82 races). Only laps where the car ahead is predicted to be at least as fast count, so being held up is not mixed in. Free air is a gap of 3 s or more, or leading.
- A held-up car keeps a median of **0.66 s** behind at the line (7,932 laps).
- Passing: 2,299 passes in 17,449 chances (a green lap started within 1 s behind a car on the same lap, neither car pitting). The chance a lap is a logistic curve in the free-air pace advantage, the tyre-age gap (leader's age minus follower's, laps) and whether the lap started under 0.5 s behind. Each lap of fresher tyres multiplies the odds by **1.06** (+0.056 +- 0.004 a lap on the log-odds scale), and starting under 0.5 s behind by **5.1** (+1.62 +- 0.05): 30.2 % of the 4,810 chances started under 0.5 s were passes, against 6.7 % of the 12,639 started 0.5-1 s behind. On the same tyres from 0.5-1 s, the pooled curve is an even chance at 3.09 s/lap faster. A circuit with 20 or more passes gets its own level.
- Both terms were added only because they predict passes on races they were not fitted on better (rule set first: leave one race out, mean log loss per chance, lower is better): pace gap only 0.3267, + tyre age 0.3184, + close start 0.2953, both **0.2883**. Re-run with `python -m f1sim.traffic --measure --loro` (two minutes). `--pass-terms none` goes back to the pace gap only.
- Monte Carlo had 13 passes in 1,007 chances. That is under the 20-pass rule, so it uses the pooled curve, which makes passing there far too easy. Madring (one race, 10 passes) is the same.
- Blue flags: a clean lap started under 1 s behind a car a lap down (with the same-lap car ahead 3 s or more away) is **+0.15 s** slower than the race's other free-air laps (+- 0.08, 157 laps). The lapped car, on a lap started under 1 s ahead of a car a lap up that gets by in the lap, loses **+1.49 s** (+- 0.12, 113 laps). Means over races with at least 5 such laps.
- Covers: of the cars with a stop still to make, how many made it within 2 laps (rule set first; a close car is directly ahead or behind on the same lap, under 3 s away, at the start of the other car's green in-lap):

| Tyre age | No close car pitted | The car behind it pitted | The car ahead of it pitted |
|---|---|---|---|
| 0-9 laps | 2.6 % of 16,773 | 14.3 % of 154 | 9.1 % of 197 |
| 10-19 | 10.3 % of 14,849 | 31.6 % of 256 | 20.5 % of 356 |
| 20+ | 18.9 % of 8,307 | 40.9 % of 110 | 18.5 % of 151 |

  The simulator uses the excess over "no close car pitted", (r - b) / (1 - b): a car directly ahead of your stop covers with chance 12 %, 24 % or 27 % by its tyre age, a car directly behind 7 %, 11 % or 0 %. Knowing that a close car pitted predicts the next stop better on races left out (log loss 0.2831 against 0.2854 by tyre age alone), so covers are on. Part of this excess may be cars on the same strategy stopping together rather than reacting.

**Checked** with `python -m f1sim.traffic 2024 Monza --check` (with the defaults: pass terms and covers on, blue flags off): every classified driver's real strategy, raced through the field. The traffic numbers are measured again without that race (81 races). "Real" is the order at the line among classified cars; the official order differs where a penalty was added. Each car starts from its real crossing. Replay starts at the end of lap 1, with the tyre model fitted on the race. Holdout starts before the first in-lap, with the tyre model refitted without the driver and pace from the first stint, as in the README's holdout. The traffic model's place is its most likely one over 200 runs.

| Race | Mode | Exact place, clean / traffic | Within 1 place | Time error, clean / traffic | Mean signed, clean / traffic |
|---|---|---|---|---|---|
| Monza 2024 | replay | 15 / 8 of 18 | 17 / 16 | 4.6 / 6.7 s | -4.1 / +1.9 s |
| Monza 2024 | holdout | 9 / 9 of 17 | 15 / 14 | 9.3 / 8.8 s | -5.6 / +1.6 s |
| Barcelona 2024 | replay | 12 / 13 of 20 | 17 / 17 | 6.0 / 6.7 s | -5.1 / +5.3 s |
| Barcelona 2024 | holdout | 11 / 11 of 20 | 16 / 13 | 11.7 / 13.5 s | -0.2 / +2.2 s |
| Budapest 2024 | replay | 11 / 10 of 19 | 18 / 14 | 5.3 / 8.7 s | -5.1 / -0.4 s |
| Budapest 2024 | holdout | 5 / 5 of 15 | 9 / 7 | 25.6 / 25.5 s | -0.0 / +4.2 s |
| Zandvoort 2024 | replay | 15 / 9 of 20 | 18 / 16 | 6.3 / 10.5 s | -6.1 / +9.3 s |
| Zandvoort 2024 | holdout | 14 / 12 of 20 | 17 / 19 | 11.5 / 13.5 s | -4.2 / +4.4 s |
| All four | replay | 53 / 40 of 77 | 70 / 63 | | |
| All four | holdout | 39 / 37 of 72 | 57 / 53 | | |

Time error is the mean absolute error of the finishing time. On these races the traffic model does **not** place drivers better than the clean-air model, and its time error is larger in 6 of 8 rows. What it does change is the sign of the error. In replay the clean-air model finishes 4 to 6 s too early; with traffic it finishes 0.4 s early at Budapest and 1.9 to 9.3 s late at the other three, so it mostly charges a little too much for traffic.

What the three newer pieces did to this check (exact places, replay / holdout; before them 41 / 36):

| Traffic model | Exact place | Within 1 place |
|---|---|---|
| Pace gap only, no blue flags (before) | 41 / 36 | 64 / 54 |
| + tyre-age and close-start pass terms (the default) | 40 / 37 | 63 / 53 |
| + blue flags as well (`--blue-flags`) | 38 / 35 | 63 / 52 |
| Blue flags only (`--pass-terms none --blue-flags`) | 39 / 36 | 63 / 53 |

The pass terms leave placing level (77 exact either way) and are kept for their better held-out pass predictions. Blue flags make it worse (73 exact, and the finishing times later still, by 0.7 to 2.4 s a row), so they are measured but off by default; the rule, set before the run, was to turn them on only if exact places went up. Covers cannot change this check: it races each driver's real stops, and the ghosts' real races already hold whatever reactions those stops caused, so covers only apply to a stop the driver did not really make.

Free-air pace with no traffic at all (also printed by `--check`) places the fewest drivers exactly: 37 of 77 in replay and 29 of 72 in holdout. The output says so, and it is best read as a guide to traffic and rejoin places, not a forecast. (The first check placed 40 of 77 and 35 of 72 exactly; re-run after the red flag fix and with straight-line wear, 41 and 36, before the pass terms.) Part of the clean-air model's edge in replay is hindsight: its pace is fitted on each driver's own race, traffic included.

Free-air pace and dirty air are means of the residuals. A first run used medians, which made free air look about 0.1 s a lap too fast (lap times are skewed by a few slow laps, and the model's pace is a least-squares mean). That was a mismatch, not a tuning choice, and it was fixed before the table above. With medians the traffic model placed 38 of 77 exactly in replay; the conclusion was the same.

Limits:

- The ghosts react to your car only by being held up behind it and, on a stop the driver did not really make, by covering it with their next real stop (only the next lap, only the car directly ahead or behind). A ghost that really covered the driver's real stop still does so when you stop elsewhere, and nobody adds a stop to cover. The cover chance is checked only on held-out log loss, not by `--check`. Their real laps already hold their real traffic.
- Lapped cars do not block. Blue flags are off by default: lapping and being lapped cost nothing unless `--blue-flags`.
- Nobody races on a lap where either car is on an in- or out-lap. Your car can come out of the pits just behind a slower car and be held from the next lap.
- Under a safety car, VSC or red flag (and the restart lap) your car runs at the field's median real lap time and nobody passes. A stop there still costs the green-flag pit loss, except during a red flag, where it is free.
- A red flag later in the race: your car is frozen with the field. On each lap the driver ran under it, it takes the stoppage from the driver's real lap time (the real lap minus the model's free-air lap for the real strategy), so the gaps hold as in the real race, and then it pays the restart loss measured in the race (`sim.restart_extra`), like `sim`. Before this, the car ran the model's pace through the stoppage and finished it early (Monte Carlo 2026, Antonelli: 2,408 s at the flag, now 225 s early, from the safety car laps, below). The "without traffic" clean-air finish gets the same stoppage. The check table below is unchanged: its races have no red flag after the start.
- Safety car laps are still the field's median real lap time. When the leader sets the pace, as Antonelli did behind the Monte Carlo 2026 safety car (laps 62-67, 105 to 133 s against a field median near 80 s), your car pulls away: the real strategies of the six drivers on that page finish 114 to 226 s early. Read the places at such a race with care.
- The pass chance depends on the pace gap, the tyre-age gap, a start under 0.5 s behind (close to DRS range, but DRS itself is not known) and the circuit. Defending and team orders are not in it.
- The traffic numbers for the race you simulate include that race (`--check` leaves it out). Monte Carlo and Madring fall back to the pooled passing curve.
- `traffic` does not take the track temperature what-if.

### In the browser

The page from `python -m f1sim.web` has an "In traffic" part under its result. For the driver and strategy on screen it shows the most likely finishing place and the spread of places, the median time at the flag against the real race, the time lost to traffic, and where each stop rejoins (place, car ahead and behind, gaps), as the command prints them, with the same note that it does not place drivers better than the clean-air model. It is a port of the model above to JavaScript (`f1sim/web_traffic.py`): the other cars' real crossings, tyres and stops are embedded in the page, and the page runs the same 200 races per strategy as the command line, seed 1. It runs by itself a quarter of a second after the last edit, and takes about 0.03 to 0.06 s a strategy (the real one and yours, 200 races each; measured in Node 24, which has Chrome's JavaScript engine). The page gives your first set the real first set's age when it is the same compound, as the page's result does, while the command line fits new tyres on every set; at a restart race such as Suzuka 2024 (the first set is already 2 laps old on lap 3) the same text can read differently in the two. Left out of the page: blue flags (off by default here too) and the track temperature what-if (the command ignores it as well); when the what-if is set, the page says the traffic view does not use it.

The random numbers are Python's own: the page has the Mersenne Twister, seeded like `random.Random(int)`, so the same seed gives the same races in both. Python's results and the numbers in this README are unchanged.

Self-check, shown at the bottom of the page: for a few drivers and strategies (the model's best, the real stops moved by 3 laps, a seeded sample) the page races them and compares with what `f1sim.traffic` gives for the same seed and 200 runs. Place counts, places and rejoin cars must match exactly, times (median finish, time lost, gaps) within 0.001 s. Built and checked in Node for Monza, Barcelona, Budapest, Zandvoort and Suzuka 2024: 12 of 12 each. A larger run, every driver with 5 strategies, matched too: Monza 72 of 72, Mexico City 55 of 55 (restart on lap 7), Suzuka 68 of 68 (restart on lap 3), Zandvoort 80 of 80. Chrome (headless) also passes it on Monza, Barcelona and Suzuka, under the page's Content-Security-Policy.

### On track

The page also shows the strategies as two cars on the race's real circuit, in 3D: orange is yours, blue is the real strategy, both with the driver's own number; the other cars wear their team's colours and numbers. Play it at 1x to 60x, jump to a stop, drag through the race, and watch from behind the car, from its front, from the trackside, from above or on a map. Change a stop, a tyre or the track temperature and the cars change with it: the stop moves to its new lap, the sidewall ring and the read-outs (speed, lap, tyre and age, lap time, what the wear costs) follow the new tyres, and so does the gap. Under it, the race is a strip of laps coloured by tyre: drag a stop to move it, or click a lap to go there (the number boxes do the same from the keyboard). While it plays, it moves to a corner of the window when you scroll away from it.

What is real and what is not:

- The circuit's shape and hills, and where a lap is fast or slow, come from one real lap: the race's fastest clean one whose car positions OpenF1 has. The pit lane is the path of one real stop.
- The cars move with the simulated laps of the page's result. A lap is the real lap stretched evenly to the simulated time, so worn tyres make the whole lap slower, not only the corners. The pit loss is spent in the pit lane, the start loss in getting away from the line.
- The other cars keep the gaps they really had to the real car, so a race leader has them all behind, out of the picture. Under "Follow", or with the two buttons under the picture (the nearest car ahead and behind), the camera rides with any other driver. Nobody is held up in this view; "In traffic" covers that.
- Both cars are drawn side by side on one line, so it is not a racing line for either. Track width, kerbs, barriers, buildings, trees, sky, the hour's light and the cars' shape are decoration. The car is a generic open-wheel car made for this page, not any team's. So is everything beside the track and round the pit lane: grandstands and crowds, big screens, bridges, floodlights, marshal posts, race control, the garages and their order, the crews, the pit wall and its stands, and the boards, whose advertisers' names are invented. Only the pit lane's path and the place where the car stops come from the real stop.
- Numbers, codes and teams come from the race data. The paint is this project's own likeness of each team's colours that season; a team it does not know gets the data's colour.
- Some races have no positions in OpenF1 (Monte Carlo 2026), and some have no stop that shows the pit lane (Monaco 2024: stops are then drawn as a slow lap). The page says so.
- Where a street circuit runs beside itself, the drawing makes room: Baku's two lanes of one avenue are moved up to 4 m apart so that a barrier fits between them, and where one road is high above the other (Monaco) the upper one stands on a concrete wall. The surroundings are the right kind of place, not the real one. `f1sim/web_setting.py` says by hand where each circuit lies and at what hour it races: a city close to the road at Monaco, Baku, Singapore, Las Vegas and Jeddah, car parks and low buildings in Miami, desert and palms at Sakhir, Lusail and Yas Island, floodlights where the race is after dark, dusk at Yas Island, and open country by day everywhere else. Which building stands where is made up. The landmarks stand about where the real ones do, placed by hand and simplified: Monaco's tunnel, harbour and casino, the Sphere, the half-size iron tower and the big wheel in Las Vegas, the three-tower hotel, the wheel and the bay in Singapore, Baku's old walls, Maiden Tower and flame towers, the hotel over the track at Yas Island, the sea at Jeddah, and Suzuka's Ferris wheel.

It needs a few small downloads of car positions the first time (`--no-track` leaves it out). It is drawn with WebGL2 and no libraries: `f1sim/web_track.py` moves the cars, `f1sim/web_world.py` makes the ground and places the scenery, `f1sim/web_gl.py` is the renderer, `f1sim/web_livery.py` has the team colours and numbers. The models and pictures in `f1sim/assets` were made for this project in Blender by the scripts in `tools/blender` (rebuild them with `blender --background --factory-startup --python tools/blender/car.py`, and the same with `world.py`; the file format is in [tools/blender/FORMAT.md](tools/blender/FORMAT.md)), and `f1sim/assets.py` packs them into the page, which stays one offline file (under 8 MB). The page works at once and shows the map until they are unpacked, a second or two later. A browser without WebGL2 keeps the map. If pictures come too slowly while it plays, the view steps down by itself (resolution, then glow and blur, simpler shadows, far shadows) and keeps that step for the next play; when pictures hold the screen's own pace again it steps back up, and a new visit starts one step finer than the last. A paused picture is always drawn in full. The wet-race page has it too; what differs is under [Wet races](#wet-races).

## How it works

| Piece | What it does |
|---|---|
| Data loader | Downloads one race from OpenF1 and caches it. |
| Tyre model | Fits each compound's pace and wear from real lap times; a straight line in tyre age (a curve with `--curve`). |
| Race simulator | Rebuilds a race from a strategy; replay and holdout checks. |
| Compare | Your strategy against the real one, with a +- range. |
| Optimizer | Ranks every strategy within limits and explains the best. |
| Forecast | Fits the tyres on practice long runs and ranks strategies before the race. |
| Safety car risk | Runs a race many times with random safety cars and VSCs. |
| Safety car odds | Measures how often, how many, how long and where, from 93 races. |
| Weather | Leaves out rain laps; reports temperatures; a track temperature what-if (your setting) with wear measured across races. |
| Wet races | Track condition lap by lap per tyre type; when to switch to inters and back. |
| Traffic | Dirty air and passing measured from 82 races; races one car through the real field. |
| Web page | One local page to try strategies in the browser, with the traffic and track views; one for wet races too. |
| Track view | The real circuit from car positions; both strategies drive it in 3D. |

The model: lap time = driver pace + compound offset + degradation x tyre age (+ curvature x tyre age^2, only with `--curve`) - race progress x lap number, plus a start loss on lap 1 (or on the restart lap, when lap 1 was neutralised) and a measured pit loss per stop.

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
| `sessions` | Finding a race and its practice sessions |
| `drivers` | Driver names and teams |
| `session_result` | Official finishing order |
| `laps` | Lap times, pit-out laps |
| `stints` | Tyre compound, first and last lap, tyre age |
| `pit` | Time lost in the pit lane |
| `race_control` | Safety car and virtual safety car periods; the odds (`f1sim.history`) |
| `weather` | Track temperature, rain |
| `location`, `car_data` | The circuit, one lap and one pit stop for the track view |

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
│   ├── forecast.py  # strategy forecast from practice
│   ├── risk.py      # safety car risk
│   ├── history.py   # safety car odds measured from 2023-2026
│   ├── weather.py   # rain, temperatures, temperature what-if
│   ├── traffic.py   # dirty air, passing, your car in the real field
│   ├── wet.py       # wet races: conditions, switch laps
│   ├── web.py       # browser page
│   ├── web_season.py  # every race of a season in one page
│   ├── web_traffic.py  # the browser page's traffic view
│   ├── track.py     # the circuit from car positions
│   ├── web_track.py # the browser page's track view
│   ├── web_world.py # its ground and scenery
│   ├── web_setting.py # where each circuit lies: country, desert or city, by day, dusk or night
│   ├── web_gl.py    # its 3D renderer (WebGL2)
│   ├── web_livery.py  # team colours, numbers and logos on its cars
│   ├── assets.py    # packs the models into the page
│   └── assets/      # models and pictures, built by tools/blender
├── tests/           # offline tests
├── data/            # local race cache (not committed)
├── logos/           # optional team logos (not committed)
├── README.md
└── LICENSE
```

Team logos are trademarks and not in this repo: without them the cars carry the team's name in plain letters. If you may use them, put your files in `logos/` (ignored by git) as `<team>.webp`, `.png` or `.svg`, and optionally `<team>_word` for a wide lettering, with `<team>` one of `red_bull`, `ferrari`, `mercedes`, `mclaren`, `aston_martin`, `alpine`, `williams`, `haas`, `rb`, `racing_bulls`, `alphatauri`, `alfa_romeo`, `sauber`, `audi`, `cadillac`.
Each needs a clear background, no empty margin and at most 120 KB (about 512 pixels wide is plenty; an SVG needs `width` and `height`); a logo in one colour is repainted to stand out from the car. The page then contains them, so do not publish it.

## Disclaimer

This is an unofficial fan project. It is not associated in any way with Formula 1, the FIA, or any team. F1 and FORMULA 1 are trademarks of Formula One Licensing B.V.

## License

Code: [MIT](LICENSE). Race data: see [Data](#data).
