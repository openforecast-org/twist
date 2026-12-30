# When should TwistTS add a block of cross terms? A simulation of rules

Exploration for Q1 of the study `twist-interactions` (lab record). Simulated data only; the model code is unchanged. Code: `claimset-code/twist-interactions/` (`dgp.py`, `simulate.py`, `evaluate.py`).

## Findings

Runs of the lab record: RN1 pilot, RN2 main simulation (3 years hourly, 5 years daily), RN4 diagnosis, RN5 the same grid with two years of training, RN6 and RN7 the rules on RN2 and RN5 (RN3 is RN6 without the rule "null spectrum and floor 0.001, onestep"). No series failed. Differences are in mean RMSSE, standard errors in brackets; negative is better.

**No rule is better than always adding all blocks by an amount that matters.** With them the mean RMSSE falls from 0.922 to 0.810 hourly and from 0.581 to 0.521 daily (two years: 0.932 to 0.818, 0.606 to 0.551). Choosing the best set for each series after seeing its errors would gain only 0.009 and 0.003 more (two years: 0.012 and 0.005), so there is little for a screen to win.

| rule, against always all blocks | hourly, 3 years | hourly, 2 years | daily, 5 years | daily, 2 years |
| --- | --- | --- | --- | --- |
| never (A) | +0.1113 (0.0072) | +0.1139 (0.0107) | +0.0600 (0.0019) | +0.0558 (0.0024) |
| adjusted strength over 0.001, raw | +0.0014 (0.0006) | +0.0010 (0.0010) | +0.0029 (0.0002) | +0.0012 (0.0003) |
| unadjusted strength over a tuned floor of about 0.0001, onestep | -0.0019 (0.0004) | -0.0018 (0.0008) | 0.0000 (0.0000) | +0.0001 (0.0000) |
| spectrum null, raw | +0.0003 (0.0007) | +0.0006 (0.0012) | +0.0025 (0.0002) | +0.0015 (0.0003) |
| spectrum null, onestep | -0.0006 (0.0006) | -0.0005 (0.0012) | +0.0025 (0.0002) | +0.0013 (0.0003) |
| spectrum null and floor 0.001, onestep (the proposal in `shtick_screening.md`) | +0.0085 (0.0015) | +0.0058 (0.0021) | +0.0026 (0.0002) | +0.0013 (0.0003) |
| weeks null, onestep | -0.0007 (0.0006) | -0.0006 (0.0012) | +0.0022 (0.0002) | +0.0011 (0.0003) |
| rolling origin, gain above 0 | +0.0012 (0.0007) | 0.0000 (0.0010) | -0.0006 (0.0002) | -0.0010 (0.0003) |
| AIC with effective sample size | -0.0009 (0.0006) | -0.0018 (0.0011) | -0.0001 (0.0001) | +0.0002 (0.0003) |
| BIC with effective sample size | +0.0062 (0.0014) | +0.0069 (0.0023) | +0.0040 (0.0003) | +0.0029 (0.0004) |

**Why.** An unneeded block costs little and a missing one a lot.

* Hourly, 3 years, one unneeded block changes the RMSSE by less than 0.01 in nearly all cells; week-by-year is the dearest, up to 0.03 (0.012) when a large day-by-year interaction is left out at the same time. All three on series without interaction: -0.002 in RN2, +0.006 (0.004) in RN4, on an RMSSE near 0.74.
* A missing block of size 0.004 costs 0.02 to 0.04 at low noise and 0 to 0.02 at high noise; of size 0.2, 0.12 to 0.92.
* Tuned thresholds end near zero: the data ask for "add nearly always". The best rule hourly is such a floor (about 0.0001 on the unadjusted strength, onestep). It gains 0.002, a quarter of one percent, adds some block in 76% of the series without interaction, and is the best of about 30.
* Strictness is what hurts: the more rarely a rule adds blocks without interaction (BIC, floors on onestep), the more it loses overall.

**No rule adds a block when and only when it helps.** "Helps" means a smaller error against the true conditional mean. Hourly, 3 years: the spectrum null on the raw window adds 48% of the blocks that help and 12% of those that do not; the rolling origin 67% and 37%; AIC 50% and 11%. For small effects, whether a block helps is close to chance.

**`shtick()` as a detector.**

* Raw window: finds nearly all interactions from size 0.004 up. The spectrum null finds 0% to 8% per block without interaction (nominal 5%; two years: up to 21%; 24 to 48 series per rate, so these are rough). The ANOVA F-test rejects up to 98% (week-by-year, AR(1) 0.9).
* Traps, hourly: the raw spectrum null adds a block in 100% of the `mult` series, 13% of `warp`, 42% of `drift`. In `mult` the trend of the amplitude within the year looks like day-by-year; the block does not help there (by day-by-year -0.001). In `drift` it does help at low noise.
* The input onestep is not better. It shrinks week-by-year 6 to 30 times (size 0.06 has a strength of 0.003), so a common floor drops it: that is why the earlier proposal loses. It also finds day-by-week in 46% to 67% of hourly series without interaction when the noise is autocorrelated. This is not explained by cross terms in the defaults (29% with, 45% without); the cause is open.
* A fixed floor that fits all blocks does not exist: without interaction the 95% point is 0.0002 for day-by-year and 0.0037 for week-by-year (raw, 3 years).

**Daily data: part of the gain is a missing yearly main effect.** The defaults have no yearly clock. On a warped weekly clock with seven samples per cycle the products contain yearly waves, so the block helps even without interaction (-0.0085 (0.0020)). With these taken out it costs 0.0019 (0.0003). Two yearly harmonics alone, at held clocks, give -0.043 (0.003), and the week-by-year block then still gives -0.016 (0.001) at size 0.004 and +0.002 without interaction. This favours daily "always" above; the simulated year is exactly periodic and half of the main effects, which flatters the yearly waves.

**Cost per hourly series, 3 years** (median CPU seconds in the parallel run): fit of A 9.0; columns of the blocks 0.05 and one solve per window below 0.2; `shtick()` 0.3; null with 199 surrogates 0.1 to 0.2, plus the basis once per length; rolling origin with 12 origins 2.3 (for all eight subsets); AIC and BIC nothing beyond the solve. Daily: A 0.26, everything else below 0.07.

## Recommendation, for the supervisor to decide

**Add every candidate block by the held-clock solve when there are at least two years of data, without a screen by `shtick()`.** If a safeguard is wanted, use the rolling origin with the same solve (add a block when its mean gain is above 0): it is within 0.0012 of "always" in all four settings, better on daily data, and needs no threshold. AIC with an effective sample size is as good here and free, but its sample size is a rough approximation.

Weaknesses:

* The result depends on the mix. Interactions are present in 79% of the hourly and 56% of the daily cells. Where there is none, a screen is a little better: hourly, two years, "always" against never costs 0.004 (none), 0.006 (`mult`) and 0.016 (`warp`), and the rolling origin about 0, 0 and 0.006. In a collection where interactions are rare the safeguard is the better choice.
* The differences between the good rules are of the size of their standard errors, and about 30 rules were compared; do not read an order into them.
* Standard errors treat the thresholds as fixed.

## Untested

* Less than two years of data, where the yearly products are hardly identified; the case for "always" is weakest there.
* Real data without an interaction; outliers, holidays, changes of the interaction from year to year.
* Orders other than 4, 3, 2; training the clocks with the blocks; selecting single products.
* The block next to a yearly clock as an ordinary part of the model.
* Horizons beyond 48 hours and 14 days.

## Held clocks and checks

The solve without blocks repeats `predict()` in the mean (0.8883 and 0.8886 hourly), but single forecasts can differ, by up to 0.45 of the scale; both arms use the same solve. Refitting at later origins (RN1, 36 origins of 12 series per frequency): hourly A 0.934 refitted, 0.912 held; with all blocks 0.884 and 0.884; daily 0.498 and 0.500, 0.429 and 0.419. So the gain of the blocks is 0.049 refitted and 0.028 held hourly, 0.069 and 0.081 daily: of the same order, from few series.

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

All combinations: 114 cells hourly, 54 daily. Replications: 8 hourly, 60 daily, three times as many in the cells without interaction or trap (1,008 and 3,960 series). An earlier plan of 30 and 100 was cut before any rule was evaluated: fits slow each other down through the memory, so six workers do as much as twelve, and other jobs use the machine. Low noise is like electricity load; high noise is where unneeded terms could cost something.

**Arms.** A: defaults of `TwistTS` (`periods` 24 and 168; daily 7), fitted once at the end of training. Every subset of the candidate blocks is then one ridge solve at the clocks of A (the arm "Fa" of `rank_one_prototype.py`), orders 4, 3, 2 for day, week, year (daily 3, 2): 32, 48 and 24 columns hourly, 24 daily.

**Forecasts.** 12 origins, 31 days apart, over the year after the training sample (all seasons and weekdays), 48 hours or 14 days, training window moved along. The clocks and alpha of A stay as fitted at the first origin and the weights are solved again at each; the pilot run compares this with fitting again. RMSSE per origin, scale from the training sample. The "error of the mean forecast" is the root mean square distance to the true conditional mean, which leaves out the noise nobody can forecast.

**Decision.** Once per series, on the training sample. The rules are in `evaluate.py`, written before the full run. The rolling origin for "cv": 12 origins 31 days apart (daily 26, 14 days apart), ending with the training sample, the clocks held.

**Tuning.** Two folds, even and odd replications. A threshold is chosen on one by the mean RMSSE and applied only to the other, both ways round. Untuned rules use all series. Nothing of `TwistTS` is tuned. All cells have the same weight in the means.

**Added after seeing the rules on the main run (RN3):** the diagnosis of gains without interaction (`diagnose.py`, 828 new series), the same grid with 730 days of training (4 replications hourly, 40 daily; 504 and 2,640 series), because "always" looked best and is most at risk with less data, and the rule "null spectrum and floor 0.001, onestep", which is the earlier proposal of `shtick_screening.md`.

## Tables

`onestep`: y less the previous level and drift of A; `raw`: the training window (both cut to whole weeks). The tables for two years are in `shtick_simulation_2years.md`, the diagnosis in `diagnose.txt`.

<!-- tables below are written by evaluate.py -->

## Hourly data

1008 series, 114 cells.

### Forecast accuracy of the rules

| rule | threshold | threshold, other fold | mean RMSSE | less A | less all blocks | s.e. | relative to A | regret, series | largest regret of a cell | error of the mean forecast |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always A |  |  | 0.9217 | 0.0000 | 0.1113 | 0.0072 | 1.0000 | 0.1201 | 1.0948 | 0.6911 |
| always all blocks |  |  | 0.8104 | -0.1113 | 0.0000 | 0.0000 | 0.8801 | 0.0087 | 0.0251 | 0.5323 |
| always day-year |  |  | 0.8669 | -0.0548 | 0.0566 | 0.0046 | 0.9431 | 0.0653 | 0.7006 | 0.6193 |
| always day-week |  |  | 0.9021 | -0.0196 | 0.0917 | 0.0070 | 0.9764 | 0.1005 | 1.0815 | 0.6643 |
| always week-year |  |  | 0.8875 | -0.0342 | 0.0771 | 0.0065 | 0.9585 | 0.0858 | 1.1090 | 0.6357 |
| floor, adjusted, raw | 0.0007 | 0.0004 | 0.8117 | -0.1100 | 0.0013 | 0.0006 | 0.8815 | 0.0100 | 0.0442 | 0.5328 |
| floor, unadjusted, raw | 0.0000 | 0.0000 | 0.8104 | -0.1113 | -0.0000 | 0.0000 | 0.8801 | 0.0087 | 0.0251 | 0.5323 |
| floor 0.001, adjusted, raw |  |  | 0.8118 | -0.1099 | 0.0014 | 0.0006 | 0.8820 | 0.0101 | 0.0442 | 0.5334 |
| ANOVA F, raw |  |  | 0.8121 | -0.1096 | 0.0017 | 0.0005 | 0.8821 | 0.0104 | 0.0371 | 0.5338 |
| null spectrum, raw |  |  | 0.8107 | -0.1110 | 0.0003 | 0.0007 | 0.8808 | 0.0090 | 0.0343 | 0.5312 |
| null spectrum and floor, raw | 0.0000 | 0.0005 | 0.8107 | -0.1110 | 0.0003 | 0.0007 | 0.8809 | 0.0090 | 0.0343 | 0.5313 |
| null weeks, raw |  |  | 0.8105 | -0.1112 | 0.0002 | 0.0007 | 0.8807 | 0.0089 | 0.0343 | 0.5313 |
| null weeks and floor, raw | 0.0000 | 0.0005 | 0.8107 | -0.1111 | 0.0003 | 0.0007 | 0.8808 | 0.0090 | 0.0343 | 0.5314 |
| floor, adjusted, onestep | 0.0000 | 0.0000 | 0.8098 | -0.1119 | -0.0006 | 0.0006 | 0.8805 | 0.0081 | 0.0767 | 0.5308 |
| floor, unadjusted, onestep | 0.0001 | 0.0001 | 0.8085 | -0.1132 | -0.0019 | 0.0004 | 0.8785 | 0.0068 | 0.0213 | 0.5294 |
| floor 0.001, adjusted, onestep |  |  | 0.8188 | -0.1030 | 0.0084 | 0.0015 | 0.8911 | 0.0171 | 0.2174 | 0.5452 |
| ANOVA F, onestep |  |  | 0.8103 | -0.1114 | -0.0001 | 0.0006 | 0.8812 | 0.0087 | 0.0948 | 0.5318 |
| null spectrum, onestep |  |  | 0.8098 | -0.1119 | -0.0006 | 0.0006 | 0.8806 | 0.0081 | 0.0767 | 0.5309 |
| null spectrum and floor, onestep | 0.0000 | 0.0000 | 0.8098 | -0.1119 | -0.0006 | 0.0006 | 0.8806 | 0.0081 | 0.0767 | 0.5309 |
| null weeks, onestep |  |  | 0.8097 | -0.1121 | -0.0007 | 0.0006 | 0.8804 | 0.0080 | 0.0767 | 0.5307 |
| null weeks and floor, onestep | 0.0000 | 0.0000 | 0.8097 | -0.1121 | -0.0007 | 0.0006 | 0.8804 | 0.0080 | 0.0767 | 0.5307 |
| null spectrum and floor 0.001, onestep |  |  | 0.8189 | -0.1028 | 0.0085 | 0.0015 | 0.8913 | 0.0172 | 0.2174 | 0.5454 |
| cv, gain > 0 |  |  | 0.8116 | -0.1101 | 0.0012 | 0.0007 | 0.8813 | 0.0099 | 0.0410 | 0.5329 |
| cv, gain > 1 s.e. |  |  | 0.8169 | -0.1048 | 0.0066 | 0.0015 | 0.8863 | 0.0153 | 0.0865 | 0.5417 |
| cv, gain > z s.e. | -0.5000 | -1.2500 | 0.8107 | -0.1110 | 0.0003 | 0.0005 | 0.8804 | 0.0090 | 0.0350 | 0.5326 |
| cv best set |  |  | 0.8110 | -0.1107 | 0.0006 | 0.0007 | 0.8808 | 0.0093 | 0.0410 | 0.5323 |
| null spectrum, onestep, and cv > 0 |  |  | 0.8121 | -0.1096 | 0.0017 | 0.0009 | 0.8827 | 0.0104 | 0.0767 | 0.5341 |
| AIC, effective n |  |  | 0.8095 | -0.1123 | -0.0009 | 0.0006 | 0.8793 | 0.0078 | 0.0526 | 0.5301 |
| BIC, effective n |  |  | 0.8166 | -0.1051 | 0.0062 | 0.0014 | 0.8857 | 0.0149 | 0.2245 | 0.5430 |
| oracle, true block |  |  | 0.8110 | -0.1108 | 0.0006 | 0.0007 | 0.8810 | 0.0093 | 0.0378 | 0.5313 |
| oracle, best set of the cell |  |  | 0.8094 | -0.1124 | -0.0010 | 0.0005 | 0.8791 | 0.0077 | 0.0333 | 0.5304 |
| oracle, best set of the series |  |  | 0.8017 | -0.1201 | -0.0087 | 0.0005 | 0.8720 | 0.0000 | -0.0001 | 0.5220 |

### Mean RMSSE by what was simulated

| rule | none | mult | warp | drift | day-year | day-week | week-year | noise 0.02 | noise 0.2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always A | 0.7333 | 0.9995 | 0.8134 | 1.2306 | 0.9905 | 0.8144 | 0.9423 | 0.7038 | 1.1038 |
| always all blocks | 0.7317 | 1.0040 | 0.8134 | 1.2226 | 0.7809 | 0.7507 | 0.7935 | 0.5572 | 1.0485 |
| always day-year | 0.7332 | 1.0004 | 0.8134 | 1.2206 | 0.7838 | 0.8147 | 0.9424 | 0.6303 | 1.0781 |
| always day-week | 0.7301 | 0.9974 | 0.8101 | 1.2268 | 0.9869 | 0.7470 | 0.9413 | 0.6788 | 1.0927 |
| always week-year | 0.7345 | 1.0052 | 0.8165 | 1.2379 | 1.0004 | 0.8179 | 0.7955 | 0.6592 | 1.0867 |
| floor, adjusted, raw | 0.7336 | 1.0038 | 0.8156 | 1.2237 | 0.7850 | 0.7489 | 0.7953 | 0.5593 | 1.0492 |
| floor, unadjusted, raw | 0.7317 | 1.0040 | 0.8134 | 1.2227 | 0.7809 | 0.7507 | 0.7935 | 0.5572 | 1.0485 |
| floor 0.001, adjusted, raw | 0.7332 | 1.0012 | 0.8148 | 1.2233 | 0.7855 | 0.7491 | 0.7958 | 0.5599 | 1.0488 |
| ANOVA F, raw | 0.7333 | 1.0060 | 0.8159 | 1.2283 | 0.7838 | 0.7502 | 0.7953 | 0.5602 | 1.0490 |
| null spectrum, raw | 0.7329 | 1.0030 | 0.8137 | 1.2254 | 0.7842 | 0.7472 | 0.7942 | 0.5597 | 1.0468 |
| null spectrum and floor, raw | 0.7327 | 1.0016 | 0.8136 | 1.2255 | 0.7841 | 0.7472 | 0.7948 | 0.5596 | 1.0470 |
| null weeks, raw | 0.7333 | 1.0014 | 0.8136 | 1.2230 | 0.7843 | 0.7472 | 0.7943 | 0.5594 | 1.0470 |
| null weeks and floor, raw | 0.7331 | 1.0010 | 0.8136 | 1.2230 | 0.7842 | 0.7472 | 0.7950 | 0.5594 | 1.0471 |
| floor, adjusted, onestep | 0.7303 | 0.9977 | 0.8105 | 1.2165 | 0.7784 | 0.7470 | 0.8007 | 0.5580 | 1.0464 |
| floor, unadjusted, onestep | 0.7301 | 0.9981 | 0.8103 | 1.2164 | 0.7783 | 0.7473 | 0.7957 | 0.5562 | 1.0458 |
| floor 0.001, adjusted, onestep | 0.7320 | 0.9988 | 0.8129 | 1.2184 | 0.7834 | 0.7472 | 0.8283 | 0.5701 | 1.0509 |
| ANOVA F, onestep | 0.7302 | 0.9979 | 0.8106 | 1.2164 | 0.7790 | 0.7469 | 0.8023 | 0.5586 | 1.0468 |
| null spectrum, onestep | 0.7302 | 0.9978 | 0.8106 | 1.2194 | 0.7784 | 0.7470 | 0.8003 | 0.5584 | 1.0461 |
| null spectrum and floor, onestep | 0.7302 | 0.9978 | 0.8106 | 1.2194 | 0.7784 | 0.7470 | 0.8003 | 0.5584 | 1.0461 |
| null weeks, onestep | 0.7301 | 0.9975 | 0.8108 | 1.2164 | 0.7784 | 0.7470 | 0.8003 | 0.5581 | 1.0461 |
| null weeks and floor, onestep | 0.7301 | 0.9975 | 0.8108 | 1.2164 | 0.7784 | 0.7470 | 0.8003 | 0.5581 | 1.0461 |
| null spectrum and floor 0.001, onestep | 0.7320 | 0.9988 | 0.8129 | 1.2210 | 0.7834 | 0.7472 | 0.8283 | 0.5704 | 1.0509 |
| cv, gain > 0 | 0.7312 | 0.9989 | 0.8121 | 1.2268 | 0.7824 | 0.7515 | 0.7964 | 0.5581 | 1.0498 |
| cv, gain > 1 s.e. | 0.7319 | 1.0001 | 0.8124 | 1.2230 | 0.7900 | 0.7540 | 0.8068 | 0.5623 | 1.0553 |
| cv, gain > z s.e. | 0.7316 | 1.0013 | 0.8133 | 1.2232 | 0.7813 | 0.7507 | 0.7947 | 0.5571 | 1.0492 |
| cv best set | 0.7309 | 0.9990 | 0.8124 | 1.2234 | 0.7812 | 0.7514 | 0.7961 | 0.5576 | 1.0491 |
| null spectrum, onestep, and cv > 0 | 0.7310 | 0.9983 | 0.8109 | 1.2239 | 0.7817 | 0.7494 | 0.8020 | 0.5600 | 1.0488 |
| AIC, effective n | 0.7319 | 0.9988 | 0.8109 | 1.2187 | 0.7802 | 0.7469 | 0.7967 | 0.5568 | 1.0473 |
| BIC, effective n | 0.7327 | 0.9999 | 0.8116 | 1.2223 | 0.7820 | 0.7478 | 0.8200 | 0.5606 | 1.0567 |
| oracle, true block | 0.7333 | 0.9995 | 0.8134 | 1.2306 | 0.7838 | 0.7470 | 0.7955 | 0.5599 | 1.0472 |
| oracle, best set of the cell | 0.7312 | 0.9989 | 0.8145 | 1.2233 | 0.7796 | 0.7488 | 0.7936 | 0.5564 | 1.0474 |
| oracle, best set of the series | 0.7240 | 0.9929 | 0.8037 | 1.2026 | 0.7727 | 0.7426 | 0.7865 | 0.5523 | 1.0363 |

### Share of series in which the rule adds the block

| rule | no interaction, any block | mult, any block | warp, any block | drift, any block | wrong block with an interaction | size 0.001 | size 0.004 | size 0.015 | size 0.06 | size 0.2 | picked when it helps | picked when it does not |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always A | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| always all blocks | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| always day-year | 1.000 | 1.000 | 1.000 | 1.000 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | 0.330 | 0.337 |
| always day-week | 1.000 | 1.000 | 1.000 | 1.000 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | 0.364 | 0.303 |
| always week-year | 1.000 | 1.000 | 1.000 | 1.000 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | 0.306 | 0.360 |
| floor, adjusted, raw | 0.250 | 0.875 | 0.292 | 0.979 | 0.090 | 0.917 | 1.000 | 1.000 | 1.000 | 1.000 | 0.504 | 0.162 |
| floor, unadjusted, raw | 1.000 | 1.000 | 1.000 | 1.000 | 0.997 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 0.995 |
| floor 0.001, adjusted, raw | 0.167 | 0.312 | 0.188 | 0.938 | 0.056 | 0.361 | 1.000 | 1.000 | 1.000 | 1.000 | 0.435 | 0.104 |
| ANOVA F, raw | 0.549 | 1.000 | 0.646 | 1.000 | 0.279 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.631 | 0.351 |
| null spectrum, raw | 0.104 | 1.000 | 0.125 | 0.417 | 0.036 | 0.951 | 1.000 | 1.000 | 1.000 | 1.000 | 0.477 | 0.118 |
| null spectrum and floor, raw | 0.042 | 0.917 | 0.083 | 0.417 | 0.019 | 0.951 | 1.000 | 1.000 | 1.000 | 1.000 | 0.462 | 0.095 |
| null weeks, raw | 0.125 | 0.729 | 0.167 | 0.542 | 0.056 | 0.979 | 1.000 | 1.000 | 1.000 | 1.000 | 0.483 | 0.121 |
| null weeks and floor, raw | 0.076 | 0.708 | 0.104 | 0.542 | 0.035 | 0.979 | 1.000 | 1.000 | 1.000 | 1.000 | 0.466 | 0.104 |
| floor, adjusted, onestep | 0.514 | 1.000 | 0.667 | 1.000 | 0.212 | 0.778 | 0.785 | 0.861 | 0.993 | 1.000 | 0.591 | 0.224 |
| floor, unadjusted, onestep | 0.764 | 1.000 | 0.854 | 1.000 | 0.478 | 0.799 | 0.903 | 0.993 | 1.000 | 1.000 | 0.721 | 0.488 |
| floor 0.001, adjusted, onestep | 0.042 | 0.208 | 0.062 | 0.625 | 0.036 | 0.410 | 0.681 | 0.778 | 0.812 | 0.993 | 0.372 | 0.050 |
| ANOVA F, onestep | 0.354 | 0.958 | 0.458 | 1.000 | 0.147 | 0.764 | 0.778 | 0.833 | 0.979 | 1.000 | 0.546 | 0.151 |
| null spectrum, onestep | 0.410 | 1.000 | 0.500 | 0.688 | 0.161 | 0.771 | 0.785 | 0.861 | 0.993 | 1.000 | 0.554 | 0.159 |
| null spectrum and floor, onestep | 0.410 | 1.000 | 0.500 | 0.688 | 0.161 | 0.771 | 0.785 | 0.861 | 0.993 | 1.000 | 0.554 | 0.159 |
| null weeks, onestep | 0.417 | 0.854 | 0.521 | 0.708 | 0.160 | 0.778 | 0.785 | 0.861 | 0.993 | 1.000 | 0.552 | 0.150 |
| null weeks and floor, onestep | 0.417 | 0.854 | 0.521 | 0.708 | 0.160 | 0.778 | 0.785 | 0.861 | 0.993 | 1.000 | 0.552 | 0.150 |
| null spectrum and floor 0.001, onestep | 0.042 | 0.208 | 0.062 | 0.354 | 0.036 | 0.410 | 0.681 | 0.778 | 0.812 | 0.993 | 0.367 | 0.046 |
| cv, gain > 0 | 0.785 | 0.938 | 0.812 | 0.812 | 0.399 | 0.625 | 0.854 | 0.910 | 0.958 | 1.000 | 0.669 | 0.365 |
| cv, gain > 1 s.e. | 0.312 | 0.188 | 0.312 | 0.438 | 0.117 | 0.326 | 0.562 | 0.729 | 0.889 | 0.917 | 0.408 | 0.099 |
| cv, gain > z s.e. | 0.944 | 1.000 | 0.958 | 0.979 | 0.701 | 0.833 | 0.917 | 0.979 | 0.972 | 1.000 | 0.845 | 0.679 |
| cv best set | 0.785 | 0.938 | 0.812 | 0.812 | 0.425 | 0.618 | 0.854 | 0.910 | 0.958 | 1.000 | 0.660 | 0.399 |
| null spectrum, onestep, and cv > 0 | 0.201 | 0.917 | 0.396 | 0.500 | 0.084 | 0.493 | 0.708 | 0.799 | 0.951 | 1.000 | 0.454 | 0.091 |
| AIC, effective n | 0.132 | 0.979 | 0.146 | 0.958 | 0.091 | 0.722 | 0.847 | 0.896 | 0.993 | 1.000 | 0.495 | 0.107 |
| BIC, effective n | 0.014 | 0.396 | 0.021 | 0.521 | 0.033 | 0.306 | 0.542 | 0.757 | 0.854 | 0.924 | 0.348 | 0.041 |
| oracle, true block | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.436 | 0.045 |
| oracle, best set of the cell | 0.833 | 0.667 | 0.750 | 0.917 | 0.419 | 0.889 | 0.889 | 0.972 | 1.000 | 1.000 | 0.675 | 0.389 |
| oracle, best set of the series | 0.854 | 0.792 | 0.750 | 0.875 | 0.426 | 0.722 | 0.840 | 0.931 | 0.993 | 0.979 | 0.817 | 0.261 |

### Gain in RMSSE from adding one block (all series; description)

| block, simulated | gain, noise 0.02 | s.e., noise 0.02 | gain, noise 0.2 | s.e., noise 0.2 | helps the mean forecast | adjusted, raw | adjusted, onestep |
| --- | --- | --- | --- | --- | --- | --- | --- |
| day-year added, none 0 | -0.0001 | 0.0002 | 0.0001 | 0.0007 | 0.3194 | 0.0000 | 0.0000 |
| day-year added, mult 0 | -0.0009 | 0.0003 | -0.0007 | 0.0012 | 0.3125 | 0.0008 | 0.0005 |
| day-year added, warp 0 | 0.0001 | 0.0006 | -0.0001 | 0.0009 | 0.2708 | 0.0000 | 0.0000 |
| day-year added, drift 0 | 0.0186 | 0.0092 | 0.0013 | 0.0046 | 0.5625 | 0.0051 | 0.0028 |
| day-year added, day-year 0.001 | 0.0088 | 0.0013 | 0.0011 | 0.0025 | 0.8125 | 0.0009 | 0.0007 |
| day-year added, day-year 0.004 | 0.0388 | 0.0031 | 0.0170 | 0.0045 | 0.8958 | 0.0035 | 0.0031 |
| day-year added, day-year 0.015 | 0.1568 | 0.0129 | 0.0357 | 0.0107 | 0.9375 | 0.0135 | 0.0098 |
| day-year added, day-year 0.06 | 0.4052 | 0.0363 | 0.1369 | 0.0257 | 0.9792 | 0.0538 | 0.0307 |
| day-year added, day-year 0.2 | 0.9166 | 0.0718 | 0.3501 | 0.0359 | 1.0000 | 0.1751 | 0.0666 |
| day-year added, day-week 0.001 | -0.0005 | 0.0003 | -0.0000 | 0.0008 | 0.2708 | 0.0000 | 0.0000 |
| day-year added, day-week 0.004 | -0.0003 | 0.0004 | -0.0007 | 0.0013 | 0.3542 | 0.0000 | 0.0000 |
| day-year added, day-week 0.015 | -0.0003 | 0.0003 | -0.0007 | 0.0010 | 0.3125 | 0.0000 | 0.0000 |
| day-year added, day-week 0.06 | -0.0001 | 0.0005 | 0.0011 | 0.0013 | 0.3125 | 0.0000 | 0.0000 |
| day-year added, day-week 0.2 | -0.0003 | 0.0004 | -0.0014 | 0.0012 | 0.3125 | 0.0000 | 0.0000 |
| day-year added, week-year 0.001 | -0.0004 | 0.0006 | 0.0010 | 0.0010 | 0.3333 | 0.0001 | 0.0000 |
| day-year added, week-year 0.004 | 0.0004 | 0.0003 | -0.0008 | 0.0009 | 0.3958 | 0.0000 | 0.0000 |
| day-year added, week-year 0.015 | 0.0002 | 0.0006 | -0.0002 | 0.0008 | 0.3958 | 0.0000 | 0.0000 |
| day-year added, week-year 0.06 | 0.0003 | 0.0004 | -0.0006 | 0.0009 | 0.4583 | 0.0000 | 0.0000 |
| day-year added, week-year 0.2 | -0.0004 | 0.0006 | 0.0000 | 0.0008 | 0.3958 | 0.0000 | 0.0000 |
| day-week added, none 0 | 0.0000 | 0.0007 | 0.0062 | 0.0023 | 0.4653 | 0.0001 | 0.0002 |
| day-week added, mult 0 | 0.0027 | 0.0021 | 0.0015 | 0.0022 | 0.4167 | 0.0000 | 0.0002 |
| day-week added, warp 0 | 0.0045 | 0.0040 | 0.0020 | 0.0021 | 0.4375 | 0.0001 | 0.0002 |
| day-week added, drift 0 | 0.0053 | 0.0063 | 0.0022 | 0.0076 | 0.3958 | 0.0000 | 0.0003 |
| day-week added, day-year 0.001 | 0.0003 | 0.0012 | -0.0026 | 0.0011 | 0.3125 | 0.0000 | 0.0003 |
| day-week added, day-year 0.004 | 0.0014 | 0.0016 | 0.0007 | 0.0029 | 0.3542 | 0.0001 | 0.0005 |
| day-week added, day-year 0.015 | 0.0037 | 0.0020 | 0.0076 | 0.0045 | 0.5000 | 0.0001 | 0.0002 |
| day-week added, day-year 0.06 | 0.0076 | 0.0050 | 0.0046 | 0.0026 | 0.4792 | 0.0001 | 0.0003 |
| day-week added, day-year 0.2 | 0.0087 | 0.0074 | 0.0043 | 0.0041 | 0.4792 | 0.0001 | 0.0004 |
| day-week added, day-week 0.001 | 0.0072 | 0.0032 | 0.0048 | 0.0058 | 0.6875 | 0.0009 | 0.0015 |
| day-week added, day-week 0.004 | 0.0194 | 0.0040 | 0.0004 | 0.0031 | 0.8750 | 0.0035 | 0.0052 |
| day-week added, day-week 0.015 | 0.0343 | 0.0073 | 0.0218 | 0.0077 | 0.9375 | 0.0129 | 0.0205 |
| day-week added, day-week 0.06 | 0.1593 | 0.0284 | 0.0547 | 0.0189 | 0.9792 | 0.0516 | 0.0796 |
| day-week added, day-week 0.2 | 0.2534 | 0.0387 | 0.1188 | 0.0301 | 0.9792 | 0.1689 | 0.2398 |
| day-week added, week-year 0.001 | 0.0018 | 0.0012 | -0.0018 | 0.0021 | 0.3333 | 0.0001 | 0.0003 |
| day-week added, week-year 0.004 | 0.0011 | 0.0018 | 0.0003 | 0.0013 | 0.3958 | 0.0001 | 0.0002 |
| day-week added, week-year 0.015 | 0.0085 | 0.0045 | 0.0014 | 0.0019 | 0.5000 | 0.0001 | 0.0003 |
| day-week added, week-year 0.06 | 0.0031 | 0.0015 | 0.0011 | 0.0028 | 0.4792 | 0.0000 | 0.0004 |
| day-week added, week-year 0.2 | 0.0013 | 0.0034 | -0.0069 | 0.0029 | 0.3958 | 0.0000 | 0.0006 |
| week-year added, none 0 | -0.0018 | 0.0007 | -0.0006 | 0.0022 | 0.3750 | 0.0007 | 0.0000 |
| week-year added, mult 0 | -0.0050 | 0.0015 | -0.0063 | 0.0032 | 0.2083 | 0.0007 | 0.0000 |
| week-year added, warp 0 | -0.0022 | 0.0013 | -0.0040 | 0.0047 | 0.2292 | 0.0007 | 0.0000 |
| week-year added, drift 0 | -0.0087 | 0.0033 | -0.0061 | 0.0044 | 0.3542 | 0.0007 | 0.0000 |
| week-year added, day-year 0.001 | -0.0030 | 0.0012 | 0.0011 | 0.0031 | 0.3125 | 0.0006 | 0.0000 |
| week-year added, day-year 0.004 | -0.0033 | 0.0023 | -0.0043 | 0.0040 | 0.4375 | 0.0006 | 0.0000 |
| week-year added, day-year 0.015 | -0.0027 | 0.0024 | -0.0082 | 0.0050 | 0.2500 | 0.0008 | 0.0000 |
| week-year added, day-year 0.06 | -0.0300 | 0.0125 | -0.0093 | 0.0078 | 0.3333 | 0.0007 | 0.0000 |
| week-year added, day-year 0.2 | -0.0140 | 0.0158 | -0.0252 | 0.0123 | 0.3125 | 0.0006 | 0.0000 |
| week-year added, day-week 0.001 | -0.0028 | 0.0011 | -0.0069 | 0.0031 | 0.3125 | 0.0006 | 0.0000 |
| week-year added, day-week 0.004 | -0.0017 | 0.0011 | -0.0055 | 0.0049 | 0.2083 | 0.0006 | 0.0000 |
| week-year added, day-week 0.015 | -0.0020 | 0.0013 | -0.0030 | 0.0026 | 0.2917 | 0.0006 | 0.0000 |
| week-year added, day-week 0.06 | -0.0023 | 0.0011 | -0.0049 | 0.0035 | 0.3333 | 0.0007 | 0.0000 |
| week-year added, day-week 0.2 | -0.0026 | 0.0011 | -0.0033 | 0.0022 | 0.3333 | 0.0006 | 0.0000 |
| week-year added, week-year 0.001 | 0.0089 | 0.0025 | -0.0037 | 0.0050 | 0.7708 | 0.0018 | 0.0003 |
| week-year added, week-year 0.004 | 0.0229 | 0.0043 | 0.0020 | 0.0042 | 0.7917 | 0.0048 | 0.0009 |
| week-year added, week-year 0.015 | 0.1148 | 0.0071 | 0.0382 | 0.0071 | 0.9375 | 0.0155 | 0.0018 |
| week-year added, week-year 0.06 | 0.2648 | 0.0220 | 0.1259 | 0.0143 | 1.0000 | 0.0612 | 0.0033 |
| week-year added, week-year 0.2 | 0.6106 | 0.0467 | 0.2839 | 0.0297 | 0.9792 | 0.2016 | 0.0064 |

### Rejections at 5% without interaction or trap (all series)

| test | day-year | day-week | week-year |
| --- | --- | --- | --- |
| spectrum, raw, phi 0.0 | 0.021 | 0.000 | 0.042 |
| spectrum, raw, phi 0.5 | 0.000 | 0.042 | 0.062 |
| spectrum, raw, phi 0.9 | 0.021 | 0.062 | 0.083 |
| weeks, raw, phi 0.0 | 0.062 | 0.000 | 0.042 |
| weeks, raw, phi 0.5 | 0.021 | 0.042 | 0.042 |
| weeks, raw, phi 0.9 | 0.042 | 0.062 | 0.104 |
| p F, raw, phi 0.0 | 0.000 | 0.000 | 0.021 |
| p F, raw, phi 0.5 | 0.312 | 0.354 | 0.646 |
| p F, raw, phi 0.9 | 0.104 | 0.208 | 0.979 |
| spectrum, onestep, phi 0.0 | 0.042 | 0.021 | 0.042 |
| spectrum, onestep, phi 0.5 | 0.000 | 0.458 | 0.000 |
| spectrum, onestep, phi 0.9 | 0.000 | 0.667 | 0.000 |
| weeks, onestep, phi 0.0 | 0.021 | 0.021 | 0.042 |
| weeks, onestep, phi 0.5 | 0.021 | 0.458 | 0.000 |
| weeks, onestep, phi 0.9 | 0.021 | 0.667 | 0.000 |
| p F, onestep, phi 0.0 | 0.021 | 0.000 | 0.000 |
| p F, onestep, phi 0.5 | 0.083 | 0.396 | 0.000 |
| p F, onestep, phi 0.9 | 0.000 | 0.604 | 0.000 |

### Adjusted strength without the interaction

| block | no interaction: 95% point | no interaction: maximum | trap: 95% point | rank correlation with the gain, all |
| --- | --- | --- | --- | --- |
| day-year, raw | 0.00024 | 0.00047 | 0.00920 | 0.48506 |
| day-week, raw | 0.00033 | 0.00069 | 0.00028 | 0.39368 |
| week-year, raw | 0.00372 | 0.00469 | 0.00361 | 0.35650 |
| day-year, onestep | 0.00015 | 0.00028 | 0.00446 | 0.50768 |
| day-week, onestep | 0.00097 | 0.00223 | 0.00104 | 0.46349 |
| week-year, onestep | 0.00000 | 0.00020 | 0.00008 | 0.53170 |

### CPU seconds per series (median, in the parallel run)

|  | seconds |
| --- | --- |
| A | 8.983 |
| columns | 0.045 |
| cv | 2.317 |
| spectrum raw | 0.210 |
| weeks raw | 0.107 |
| spectrum onestep | 0.211 |
| weeks onestep | 0.107 |
| shtick | 0.298 |

### Checks

|  | value |
| --- | --- |
| mean RMSSE at the first origin, predict() | 0.8886 |
| the same, solve without blocks | 0.8883 |
| 95% point of the difference of the forecasts | 0.0159 |
| largest difference of the solve without blocks from predict() | 0.4494 |
| alpha at its bound | 0.1736 |
| defaults have cross terms | 0.5149 |

## Daily data

3960 series, 54 cells.

### Forecast accuracy of the rules

| rule | threshold | threshold, other fold | mean RMSSE | less A | less all blocks | s.e. | relative to A | regret, series | largest regret of a cell | error of the mean forecast |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always A |  |  | 0.5811 | 0.0000 | 0.0600 | 0.0019 | 1.0000 | 0.0625 | 0.4002 | 0.4406 |
| always all blocks |  |  | 0.5211 | -0.0600 | 0.0000 | 0.0000 | 0.8809 | 0.0025 | 0.0034 | 0.3558 |
| floor, adjusted, raw | 0.0000 | 0.0000 | 0.5227 | -0.0584 | 0.0016 | 0.0002 | 0.8854 | 0.0041 | 0.0238 | 0.3596 |
| floor, unadjusted, raw | 0.0000 | 0.0000 | 0.5211 | -0.0600 | 0.0000 | 0.0000 | 0.8809 | 0.0025 | 0.0034 | 0.3558 |
| floor 0.001, adjusted, raw |  |  | 0.5240 | -0.0571 | 0.0029 | 0.0002 | 0.8886 | 0.0054 | 0.0243 | 0.3621 |
| ANOVA F, raw |  |  | 0.5234 | -0.0576 | 0.0024 | 0.0002 | 0.8866 | 0.0048 | 0.0243 | 0.3612 |
| null spectrum, raw |  |  | 0.5236 | -0.0575 | 0.0025 | 0.0002 | 0.8869 | 0.0050 | 0.0241 | 0.3612 |
| null spectrum and floor, raw | 0.0001 | 0.0001 | 0.5236 | -0.0575 | 0.0025 | 0.0002 | 0.8869 | 0.0050 | 0.0243 | 0.3612 |
| null weeks, raw |  |  | 0.5230 | -0.0580 | 0.0020 | 0.0002 | 0.8859 | 0.0044 | 0.0238 | 0.3605 |
| null weeks and floor, raw | 0.0000 | 0.0000 | 0.5231 | -0.0580 | 0.0020 | 0.0002 | 0.8860 | 0.0045 | 0.0237 | 0.3605 |
| floor, adjusted, onestep | 0.0000 | 0.0000 | 0.5220 | -0.0590 | 0.0010 | 0.0001 | 0.8833 | 0.0034 | 0.0110 | 0.3580 |
| floor, unadjusted, onestep | 0.0002 | 0.0000 | 0.5211 | -0.0600 | 0.0000 | 0.0000 | 0.8809 | 0.0025 | 0.0034 | 0.3558 |
| floor 0.001, adjusted, onestep |  |  | 0.5229 | -0.0582 | 0.0018 | 0.0002 | 0.8857 | 0.0043 | 0.0242 | 0.3597 |
| ANOVA F, onestep |  |  | 0.5231 | -0.0580 | 0.0020 | 0.0002 | 0.8859 | 0.0045 | 0.0233 | 0.3604 |
| null spectrum, onestep |  |  | 0.5236 | -0.0575 | 0.0025 | 0.0002 | 0.8870 | 0.0050 | 0.0241 | 0.3611 |
| null spectrum and floor, onestep | 0.0015 | 0.0026 | 0.5236 | -0.0575 | 0.0025 | 0.0002 | 0.8871 | 0.0050 | 0.0243 | 0.3612 |
| null weeks, onestep |  |  | 0.5233 | -0.0578 | 0.0022 | 0.0002 | 0.8864 | 0.0047 | 0.0242 | 0.3608 |
| null weeks and floor, onestep | 0.0000 | 0.0026 | 0.5233 | -0.0577 | 0.0023 | 0.0002 | 0.8866 | 0.0047 | 0.0244 | 0.3609 |
| null spectrum and floor 0.001, onestep |  |  | 0.5236 | -0.0574 | 0.0026 | 0.0002 | 0.8871 | 0.0050 | 0.0242 | 0.3612 |
| cv, gain > 0 |  |  | 0.5205 | -0.0606 | -0.0006 | 0.0002 | 0.8802 | 0.0019 | 0.0031 | 0.3551 |
| cv, gain > 1 s.e. |  |  | 0.5212 | -0.0599 | 0.0001 | 0.0002 | 0.8814 | 0.0026 | 0.0069 | 0.3566 |
| cv, gain > z s.e. | -0.2500 | -0.2500 | 0.5204 | -0.0607 | -0.0007 | 0.0002 | 0.8801 | 0.0018 | 0.0021 | 0.3550 |
| cv best set |  |  | 0.5205 | -0.0606 | -0.0006 | 0.0002 | 0.8802 | 0.0019 | 0.0031 | 0.3551 |
| null spectrum, onestep, and cv > 0 |  |  | 0.5233 | -0.0577 | 0.0023 | 0.0003 | 0.8868 | 0.0047 | 0.0241 | 0.3609 |
| AIC, effective n |  |  | 0.5210 | -0.0601 | -0.0001 | 0.0001 | 0.8809 | 0.0024 | 0.0052 | 0.3561 |
| BIC, effective n |  |  | 0.5251 | -0.0560 | 0.0040 | 0.0003 | 0.8894 | 0.0065 | 0.0207 | 0.3641 |
| oracle, true block |  |  | 0.5233 | -0.0577 | 0.0022 | 0.0002 | 0.8867 | 0.0047 | 0.0243 | 0.3606 |
| oracle, best set of the cell |  |  | 0.5209 | -0.0601 | -0.0001 | 0.0001 | 0.8807 | 0.0023 | 0.0021 | 0.3558 |
| oracle, best set of the series |  |  | 0.5186 | -0.0625 | -0.0025 | 0.0002 | 0.8775 | 0.0000 | 0.0000 | 0.3541 |

### Mean RMSSE by what was simulated

| rule | none | mult | warp | drift | week-year | noise 0.02 | noise 0.2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| always A | 0.5036 | 0.5826 | 0.5043 | 0.7110 | 0.5856 | 0.4212 | 0.7127 |
| always all blocks | 0.4978 | 0.5832 | 0.4940 | 0.7062 | 0.4817 | 0.3567 | 0.6769 |
| floor, adjusted, raw | 0.5027 | 0.5825 | 0.5035 | 0.7066 | 0.4818 | 0.3604 | 0.6777 |
| floor, unadjusted, raw | 0.4978 | 0.5832 | 0.4940 | 0.7062 | 0.4817 | 0.3567 | 0.6769 |
| floor 0.001, adjusted, raw | 0.5035 | 0.5825 | 0.5042 | 0.7077 | 0.4836 | 0.3620 | 0.6786 |
| ANOVA F, raw | 0.5035 | 0.5823 | 0.5043 | 0.7073 | 0.4827 | 0.3607 | 0.6789 |
| null spectrum, raw | 0.5036 | 0.5828 | 0.5042 | 0.7107 | 0.4822 | 0.3612 | 0.6786 |
| null spectrum and floor, raw | 0.5036 | 0.5825 | 0.5042 | 0.7107 | 0.4822 | 0.3612 | 0.6786 |
| null weeks, raw | 0.5031 | 0.5827 | 0.5040 | 0.7069 | 0.4821 | 0.3605 | 0.6784 |
| null weeks and floor, raw | 0.5032 | 0.5828 | 0.5040 | 0.7069 | 0.4821 | 0.3605 | 0.6784 |
| floor, adjusted, onestep | 0.5002 | 0.5830 | 0.5002 | 0.7064 | 0.4817 | 0.3585 | 0.6776 |
| floor, unadjusted, onestep | 0.4979 | 0.5832 | 0.4941 | 0.7062 | 0.4817 | 0.3568 | 0.6769 |
| floor 0.001, adjusted, onestep | 0.5031 | 0.5833 | 0.5042 | 0.7066 | 0.4817 | 0.3607 | 0.6779 |
| ANOVA F, onestep | 0.5028 | 0.5835 | 0.5042 | 0.7069 | 0.4820 | 0.3602 | 0.6786 |
| null spectrum, onestep | 0.5034 | 0.5834 | 0.5040 | 0.7108 | 0.4821 | 0.3613 | 0.6786 |
| null spectrum and floor, onestep | 0.5035 | 0.5830 | 0.5043 | 0.7108 | 0.4822 | 0.3613 | 0.6786 |
| null weeks, onestep | 0.5033 | 0.5828 | 0.5044 | 0.7084 | 0.4821 | 0.3608 | 0.6785 |
| null weeks and floor, onestep | 0.5035 | 0.5829 | 0.5044 | 0.7084 | 0.4822 | 0.3610 | 0.6785 |
| null spectrum and floor 0.001, onestep | 0.5035 | 0.5834 | 0.5043 | 0.7108 | 0.4821 | 0.3614 | 0.6786 |
| cv, gain > 0 | 0.4970 | 0.5807 | 0.4937 | 0.7054 | 0.4816 | 0.3563 | 0.6762 |
| cv, gain > 1 s.e. | 0.4971 | 0.5803 | 0.4943 | 0.7061 | 0.4826 | 0.3566 | 0.6770 |
| cv, gain > z s.e. | 0.4971 | 0.5809 | 0.4935 | 0.7050 | 0.4814 | 0.3562 | 0.6761 |
| cv best set | 0.4970 | 0.5807 | 0.4937 | 0.7054 | 0.4816 | 0.3563 | 0.6762 |
| null spectrum, onestep, and cv > 0 | 0.5033 | 0.5819 | 0.5040 | 0.7106 | 0.4820 | 0.3610 | 0.6784 |
| AIC, effective n | 0.4974 | 0.5805 | 0.4955 | 0.7058 | 0.4819 | 0.3567 | 0.6767 |
| BIC, effective n | 0.5030 | 0.5826 | 0.5037 | 0.7110 | 0.4851 | 0.3614 | 0.6807 |
| oracle, true block | 0.5036 | 0.5826 | 0.5043 | 0.7110 | 0.4817 | 0.3613 | 0.6781 |
| oracle, best set of the cell | 0.4978 | 0.5821 | 0.4941 | 0.7058 | 0.4817 | 0.3566 | 0.6768 |
| oracle, best set of the series | 0.4953 | 0.5792 | 0.4917 | 0.7003 | 0.4802 | 0.3551 | 0.6736 |

### Share of series in which the rule adds the block

| rule | no interaction, any block | mult, any block | warp, any block | drift, any block | size 0.001 | size 0.004 | size 0.015 | size 0.06 | size 0.2 | picked when it helps | picked when it does not |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always A | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| always all blocks | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| floor, adjusted, raw | 0.095 | 0.303 | 0.100 | 0.692 | 0.711 | 0.997 | 1.000 | 1.000 | 1.000 | 0.693 | 0.291 |
| floor, unadjusted, raw | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| floor 0.001, adjusted, raw | 0.019 | 0.019 | 0.025 | 0.422 | 0.153 | 0.944 | 1.000 | 1.000 | 1.000 | 0.573 | 0.131 |
| ANOVA F, raw | 0.008 | 0.056 | 0.006 | 0.503 | 0.525 | 0.892 | 1.000 | 1.000 | 1.000 | 0.623 | 0.138 |
| null spectrum, raw | 0.019 | 0.228 | 0.028 | 0.156 | 0.611 | 0.986 | 1.000 | 1.000 | 1.000 | 0.620 | 0.160 |
| null spectrum and floor, raw | 0.017 | 0.147 | 0.017 | 0.156 | 0.606 | 0.986 | 1.000 | 1.000 | 1.000 | 0.617 | 0.138 |
| null weeks, raw | 0.045 | 0.239 | 0.050 | 0.486 | 0.631 | 0.986 | 1.000 | 1.000 | 1.000 | 0.656 | 0.213 |
| null weeks and floor, raw | 0.043 | 0.222 | 0.047 | 0.486 | 0.631 | 0.986 | 1.000 | 1.000 | 1.000 | 0.655 | 0.208 |
| floor, adjusted, onestep | 0.535 | 0.856 | 0.514 | 0.897 | 0.967 | 1.000 | 1.000 | 1.000 | 1.000 | 0.864 | 0.690 |
| floor, unadjusted, onestep | 0.990 | 1.000 | 0.989 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.997 | 0.995 |
| floor 0.001, adjusted, onestep | 0.152 | 0.633 | 0.142 | 0.822 | 0.936 | 1.000 | 1.000 | 1.000 | 1.000 | 0.742 | 0.434 |
| ANOVA F, onestep | 0.086 | 0.611 | 0.097 | 0.728 | 0.828 | 0.992 | 1.000 | 1.000 | 1.000 | 0.707 | 0.376 |
| null spectrum, onestep | 0.057 | 0.550 | 0.078 | 0.169 | 0.792 | 0.986 | 1.000 | 1.000 | 1.000 | 0.654 | 0.274 |
| null spectrum and floor, onestep | 0.024 | 0.150 | 0.033 | 0.167 | 0.778 | 0.986 | 1.000 | 1.000 | 1.000 | 0.635 | 0.163 |
| null weeks, onestep | 0.058 | 0.331 | 0.044 | 0.392 | 0.797 | 0.992 | 1.000 | 1.000 | 1.000 | 0.668 | 0.243 |
| null weeks and floor, onestep | 0.042 | 0.192 | 0.028 | 0.392 | 0.783 | 0.992 | 1.000 | 1.000 | 1.000 | 0.658 | 0.204 |
| null spectrum and floor 0.001, onestep | 0.033 | 0.447 | 0.047 | 0.169 | 0.792 | 0.986 | 1.000 | 1.000 | 1.000 | 0.646 | 0.236 |
| cv, gain > 0 | 0.458 | 0.319 | 0.603 | 0.467 | 0.667 | 0.894 | 0.983 | 0.994 | 0.994 | 0.836 | 0.338 |
| cv, gain > 1 s.e. | 0.253 | 0.158 | 0.378 | 0.283 | 0.436 | 0.697 | 0.911 | 0.989 | 0.986 | 0.707 | 0.134 |
| cv, gain > z s.e. | 0.520 | 0.422 | 0.636 | 0.531 | 0.722 | 0.914 | 0.992 | 0.997 | 0.994 | 0.864 | 0.410 |
| cv best set | 0.458 | 0.319 | 0.603 | 0.467 | 0.667 | 0.894 | 0.983 | 0.994 | 0.994 | 0.836 | 0.338 |
| null spectrum, onestep, and cv > 0 | 0.031 | 0.169 | 0.056 | 0.106 | 0.553 | 0.883 | 0.983 | 0.994 | 0.994 | 0.608 | 0.121 |
| AIC, effective n | 0.130 | 0.119 | 0.217 | 0.350 | 0.747 | 0.972 | 1.000 | 1.000 | 1.000 | 0.743 | 0.118 |
| BIC, effective n | 0.004 | 0.000 | 0.006 | 0.028 | 0.200 | 0.644 | 0.781 | 0.997 | 1.000 | 0.491 | 0.036 |
| oracle, true block | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.635 | 0.114 |
| oracle, best set of the cell | 0.833 | 0.333 | 0.917 | 0.750 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.930 | 0.738 |
| oracle, best set of the series | 0.464 | 0.244 | 0.603 | 0.464 | 0.697 | 0.844 | 0.942 | 0.981 | 0.986 | 0.885 | 0.207 |

### Gain in RMSSE from adding one block (all series; description)

| block, simulated | gain, noise 0.02 | s.e., noise 0.02 | gain, noise 0.2 | s.e., noise 0.2 | helps the mean forecast | adjusted, raw | adjusted, onestep |
| --- | --- | --- | --- | --- | --- | --- | --- |
| week-year added, none 0 | 0.0091 | 0.0011 | 0.0024 | 0.0007 | 0.4343 | 0.0001 | 0.0005 |
| week-year added, mult 0 | -0.0011 | 0.0010 | -0.0001 | 0.0008 | 0.2278 | 0.0001 | 0.0014 |
| week-year added, warp 0 | 0.0148 | 0.0020 | 0.0056 | 0.0015 | 0.5917 | 0.0001 | 0.0005 |
| week-year added, drift 0 | 0.0095 | 0.0020 | 0.0002 | 0.0014 | 0.5000 | 0.0014 | 0.0059 |
| week-year added, week-year 0.001 | 0.0138 | 0.0018 | 0.0074 | 0.0014 | 0.7333 | 0.0006 | 0.0044 |
| week-year added, week-year 0.004 | 0.0283 | 0.0019 | 0.0137 | 0.0017 | 0.8806 | 0.0032 | 0.0154 |
| week-year added, week-year 0.015 | 0.0756 | 0.0028 | 0.0330 | 0.0026 | 0.9722 | 0.0144 | 0.0534 |
| week-year added, week-year 0.06 | 0.1849 | 0.0048 | 0.1006 | 0.0048 | 0.9944 | 0.0594 | 0.1807 |
| week-year added, week-year 0.2 | 0.3565 | 0.0093 | 0.2256 | 0.0092 | 0.9861 | 0.2003 | 0.4311 |

### Rejections at 5% without interaction or trap (all series)

| test | week-year |
| --- | --- |
| spectrum, raw, phi 0.0 | 0.044 |
| spectrum, raw, phi 0.5 | 0.014 |
| spectrum, raw, phi 0.9 | 0.000 |
| weeks, raw, phi 0.0 | 0.128 |
| weeks, raw, phi 0.5 | 0.008 |
| weeks, raw, phi 0.9 | 0.000 |
| p F, raw, phi 0.0 | 0.025 |
| p F, raw, phi 0.5 | 0.000 |
| p F, raw, phi 0.9 | 0.000 |
| spectrum, onestep, phi 0.0 | 0.053 |
| spectrum, onestep, phi 0.5 | 0.067 |
| spectrum, onestep, phi 0.9 | 0.053 |
| weeks, onestep, phi 0.0 | 0.075 |
| weeks, onestep, phi 0.5 | 0.061 |
| weeks, onestep, phi 0.9 | 0.039 |
| p F, onestep, phi 0.0 | 0.125 |
| p F, onestep, phi 0.5 | 0.092 |
| p F, onestep, phi 0.9 | 0.042 |

### Adjusted strength without the interaction

| block | no interaction: 95% point | no interaction: maximum | trap: 95% point | rank correlation with the gain, all |
| --- | --- | --- | --- | --- |
| week-year, raw | 0.00036 | 0.00365 | 0.00283 | 0.65420 |
| week-year, onestep | 0.00276 | 0.01017 | 0.01086 | 0.60444 |

### CPU seconds per series (median, in the parallel run)

|  | seconds |
| --- | --- |
| A | 0.255 |
| columns | 0.001 |
| cv | 0.062 |
| spectrum raw | 0.011 |
| weeks raw | 0.008 |
| spectrum onestep | 0.011 |
| weeks onestep | 0.008 |
| shtick | 0.010 |

### Checks

|  | value |
| --- | --- |
| mean RMSSE at the first origin, predict() | 0.5599 |
| the same, solve without blocks | 0.5598 |
| 95% point of the difference of the forecasts | 0.0076 |
| largest difference of the solve without blocks from predict() | 0.2182 |
| alpha at its bound | 0.1222 |
| defaults have cross terms | 0.0000 |

Failed series: 0. 
