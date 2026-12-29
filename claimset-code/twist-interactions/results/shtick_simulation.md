# When should TwistTS add a block of cross terms? A simulation of rules

Exploration for Q1 of the study `twist-interactions` (lab record). Simulated data only; the model code is unchanged. Code: `claimset-code/twist-interactions/` (`dgp.py`, `simulate.py`, `evaluate.py`).

## Design, fixed before the full run

**Series.** `dgp.py`. Hourly: lags 24, 168, 8766, training 1,095 days. Daily: lags 7, 365.25, training 1,826 days. Random walk level, random main effects, one interaction or none, noise. Total variance about 1, so `size` is close to the adjusted strength of the raw window.

| factor | values |
| --- | --- |
| interaction, hourly | day-by-year, day-by-week, week-by-year |
| interaction, daily | week-by-year |
| size (share of variance) | 0.001, 0.004, 0.015, 0.06, 0.2 |
| no interaction | none; traps `mult` (short cycles times a trend that is also in the level), `warp` (short cycle on a warped clock), `drift` (short-cycle profile follows a random walk, share 0.05) |
| noise | AR(1) with 0, 0.5, 0.9 |
| noise share of the variance | 0.02, 0.2 |

All combinations: 114 cells hourly, 54 daily. Replications: 30 hourly (3,420 series), 100 daily (5,400 series). Low noise is like electricity load; high noise is where unneeded terms could cost something.

**Arms.** A: defaults of `TwistTS` (`periods` 24 and 168; daily 7), fitted once at the end of training. Every subset of the candidate blocks is then one ridge solve at the clocks of A (the arm "Fa" of `rank_one_prototype.py`), orders 4, 3, 2 for day, week, year (daily 3, 2): 32, 48 and 24 columns hourly, 24 daily.

**Forecasts.** 12 origins, 31 days apart, over the year after the training sample (all seasons and weekdays), 48 hours or 14 days, training window moved along. The clocks and alpha of A stay as fitted at the first origin and the weights are solved again at each; the pilot run compares this with fitting again. RMSSE per origin, scale from the training sample. The "error of the mean forecast" is the root mean square distance to the true conditional mean, which leaves out the noise nobody can forecast.

**Decision.** Once per series, on the training sample. The rules are in `evaluate.py`, written before the full run. The rolling origin for "cv": 12 origins 31 days apart (daily 26, 14 days apart), ending with the training sample, the clocks held.

**Tuning.** Thresholds are chosen on the even replications by the mean RMSSE and assessed on the odd ones. Nothing of TwistTS is tuned.

