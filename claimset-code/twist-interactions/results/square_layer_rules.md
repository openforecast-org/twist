# The square second layer: which harmonics feed it, how many nodes, how they start

Follows `square_power_layer.md`. Prototype in study code; the package is unchanged. Lab record: study `twist-interactions`, question Q1, exploration only. The supervisor agreed the four items below ("Agreed with the recommendation" for the harmonic rule; "Yes. Let's do that" for the run) and decides what goes into the package.

**Names.** Basic: the defaults of `TwistTS`. Full: Basic fitted, clocks held, every product of harmonics of two different cycles added in one linear solve, level recomputed. Square J: J nodes (w'x)^2 on the signals x of layer 1, w of length 1, head on the terms of Basic, x and the nodes. Basic+ and Full+: with all signals x in the head, as Square has. S: the number of clocks, the year included (2 daily, 3 hourly, 4 with four cycles). [fixed], [auto], [spectrum]: the rule for the harmonics.

## Findings

Mean RMSSE, paired differences, standard errors in brackets; negative is better. S nodes, fixed harmonics and the best of four starts unless said. RN31 electricity, RN32 simulation, RN34 all tables (`RN34/rules.md`). Exploratory throughout.

| | electricity | hourly | daily | 1.5 years hourly | 1.5 years daily | four cycles |
| --- | --- | --- | --- | --- | --- | --- |
| Square S less Full | +0.001 (0.093) | +0.002 (0.004) | -0.039 (0.002) | -0.007 (0.005) | -0.033 (0.005) | -0.017 (0.004) |
| Square S less Full+ | +0.009 (0.089) | +0.005 (0.004) | +0.002 (0.001) | -0.008 (0.005) | +0.004 (0.002) | -0.015 (0.004) |
| **1.** cap + auto less fixed | +0.159 (0.036) | +0.067 (0.019) | +0.030 (0.003) | +0.001 (0.009) | +0.026 (0.004) | +0.066 (0.046) |
| cap + spectrum less fixed | +0.133 (0.054) | +0.000 (0.008) | +0.013 (0.002) | +0.006 (0.011) | +0.004 (0.003) | -0.004 (0.018) |
| **2.** S - 1 less S nodes | +0.102 (0.063) | +0.013 (0.004) | +0.023 (0.002) | +0.009 (0.005) | +0.009 (0.003) | +0.015 (0.010) |
| S + 1 less S nodes | +0.012 (0.070) | -0.007 (0.003) | -0.002 (0.000) | -0.002 (0.003) | +0.001 (0.001) | +0.007 (0.003) |
| Square-auto less S nodes | +0.034 (0.025) | +0.002 (0.001) | -0.002 (0.001) | +0.010 (0.005) | -0.001 (0.001) | +0.017 (0.010) |
| **3.** average less best of four | +0.012 (0.005) | -0.002 (0.001) | -0.000 (0.000) | +0.001 (0.001) | -0.001 (0.001) | -0.001 (0.002) |
| start from Full less best of four | +0.101 (0.029) | +0.002 (0.001) | +0.003 (0.001) | +0.002 (0.002) | +0.001 (0.001) | +0.000 (0.003) |

Electricity, mean / median RMSSE: Square 3 1.541 / 1.083, Full 1.540 / 1.054, TBATS 1.594 / 1.098, Basic 1.847 / 1.339. Square 3 less TBATS -0.053 (0.072).

**1. Harmonics. The agreed rule, cap + auto, is the worst of the three** on every data set but 1.5 years hourly, where all are equal. It is worse than the fixed harmonics for Full too (electricity +0.193 (0.065), hourly +0.069 (0.019)), so the loss is not one of the nodes. A likely reason: the search keeps the harmonics that the average profile of a cycle needs, and a harmonic can matter in the interaction and not there. On electricity it keeps 3.3 daily, 1.4 weekly and 2.8 yearly harmonics on average, and leaves the second harmonic of the day out in 79% of the fits and of the year in 42%.
The spectrum rule is as good as the fixed one on hourly data and with four cycles, slightly worse on daily data and clearly worse on electricity. **That loss comes from the year alone**: it keeps one yearly harmonic in every electricity fit. A check added after this was seen (RN33, Full only, electricity) mixes the rules:

| day and week | year | Full, mean RMSSE | less fixed |
| --- | --- | --- | --- |
| fixed | fixed (1, 2) | 1.540 | |
| fixed | 1 only | 1.685 | +0.145 (0.073) |
| fixed | auto | 1.660 | +0.120 (0.033) |
| auto | fixed | 1.636 | +0.096 (0.048) |
| spectrum | fixed | 1.532 | -0.008 (0.014) |
| auto | auto | 1.733 | +0.193 (0.065) |
| spectrum | spectrum | 1.687 | +0.147 (0.073) |

Signals kept (fixed / auto / spectrum): electricity 18 / 15 / 29, hourly 18 / 22 / 23, daily 10 / 13 / 10, four cycles 22 / 25 / 25. CPU seconds with Basic: electricity 30 / 25 / 58, hourly 79 / 86 / 88, four cycles 226 / 260 / 250. The searches themselves take under a second.

**2. Nodes = clocks holds up.** One node fewer is worse on every data set, by more than two standard errors on hourly, daily and 1.5 years daily data. One more changes little: slightly better hourly and daily, slightly worse with four cycles, no difference on electricity. The search by rolling origins (0 to 3 nodes) is nowhere better by more than 0.002, costs the same path of fits, and is worse by 0.010 to 0.034 on electricity, 1.5 years hourly and four cycles, though within two standard errors or at them.

**3. Neither remedy beats the best of four starts.** Median / 90% point of the difference of forecasts, in RMSSE:

| data | measure | Full | best of four | average | start from Full |
| --- | --- | --- | --- | --- | --- |
| electricity | other starts from the best | | 0.229 / 0.672 | | |
| electricity | two sets of random starts | none | 0.002 / 0.598 | 0.109 / 0.293 | none |
| electricity | first week left out | 0.034 / 0.089 | 0.024 / 0.107 | 0.031 / 0.136 | 0.198 / 0.920 |
| hourly | two sets of random starts | none | 0.009 / 0.068 | 0.012 / 0.049 | none |
| hourly | first week left out | 0.010 / 0.038 | 0.014 / 0.064 | 0.010 / 0.034 | 0.023 / 0.094 |
| four cycles | two sets of random starts | none | 0.011 / 0.087 | 0.023 / 0.080 | none |
| four cycles | first week left out | 0.016 / 0.067 | 0.013 / 0.064 | 0.012 / 0.068 | 0.029 / 0.122 |

* The 0.23 of the last run is the distance between single starts. The method as a whole, the best of four, gives nearly the same forecasts with other random starts in half of the electricity fits; in one of ten they still differ by 0.6 or more.
* The average cuts that tail by half on electricity and by a quarter hourly, raises the median, and does not improve accuracy: on electricity it is slightly worse. It also keeps four sets of nodes.
* **The start from Full hides the instability, it does not remove it.** It is repeatable by construction, but without the first week of data its forecasts move eight times as far as those of the best of four. On electricity it is less accurate; in the simulation the loss is at most 0.003. It takes 14% to 22% of the training time of the four starts (hourly data, four cycles, electricity). It reaches the objective of the best of four within 1% of the gain in 73% to 96% of the fits, and a lower one in 7% to 21%.

**4. The prediction about two shapes fails, for the reason noted before the runs.** Square J less Full+ (the same head):

| | S | S - 1 nodes | S | S + 1 | S + 2 |
| --- | --- | --- | --- | --- | --- |
| hourly, one shape, 0.06 | 3 | +0.007 (0.010) | -0.005 (0.008) | -0.003 (0.005) | -0.003 (0.004) |
| hourly, two shapes, 0.06 | 3 | +0.006 (0.012) | -0.000 (0.010) | -0.007 (0.008) | -0.006 (0.006) |
| hourly, one shape, 0.2 | 3 | +0.020 (0.014) | +0.001 (0.006) | +0.011 (0.009) | -0.014 (0.007) |
| hourly, two shapes, 0.2 | 3 | +0.051 (0.018) | +0.035 (0.017) | +0.003 (0.005) | -0.007 (0.007) |
| daily, one shape, 0.06 | 2 | -0.003 (0.002) | -0.004 (0.002) | -0.004 (0.002) | -0.003 (0.002) |
| daily, two shapes, 0.06 | 2 | +0.067 (0.004) | -0.005 (0.002) | -0.005 (0.002) | -0.005 (0.003) |
| daily, one shape, 0.2 | 2 | +0.004 (0.003) | -0.006 (0.002) | -0.006 (0.002) | -0.006 (0.002) |
| daily, two shapes, 0.2 | 2 | +0.144 (0.007) | -0.008 (0.002) | -0.010 (0.002) | -0.010 (0.002) |

* With one shape S nodes match Full, as predicted. With two they match it as well, on daily data and on hourly data at share 0.06. Only hourly at 0.2 shows a shortfall, which S + 1 removes; but the medians are equal, a few series carry it, and three nodes started from Full do not show it (+0.007 (0.006) less Full+). So there it is at least partly a matter of starts, not of rank.
* On daily data the count is exact: one node is enough with one shape and two are needed with two. That is the rank of the week-year block, not of the table with an empty diagonal (2 and 4), because squares within a cycle are free. **So S nodes suffice for a weaker reason than the one tested, and the number needed grows with the shapes per pair of cycles.** Three shapes per pair were not tried.
* Singular values of Full's fitted table, medians as shares of the largest. Daily: one shape 1.00, 1.00, 0.04, 0.04; two shapes 1.00, 1.00, 0.36, 0.36, 0.02: ranks 2 and 4, as built. **Hourly the fitted table does not show the rank**: with one shape, true rank 3, the values fall slowly (1.00, 0.98, 0.80, 0.77, 0.51, 0.49, 0.36, 0.36), as with two shapes and on electricity (1.00, 0.97, 0.78, 0.75, 0.61, 0.58, 0.46, 0.43; ten values hold 95% of the squares). Noise in the weights and the warps can both do this; they were not separated. So the rank on electricity cannot be read from Full.

## Recommendation, for the supervisor to decide

| item | recommendation | weaknesses |
| --- | --- | --- |
| 1 harmonics | Do not adopt cap + auto. Keep the fixed 4, 3, 2 for now. The candidate for a rule is cap + spectrum for the short cycles with two yearly harmonics always | The candidate was put together after seeing the electricity errors, tested only for Full and only on those data; it needs a fresh test. The simulated interactions use yearly harmonics 1 and 2 and mostly daily 1 to 4 or 6, which favours the fixed rule. "Two for the year" is again a choice by hand |
| 2 nodes | Nodes = clocks as the default, no search | Best where each pair of cycles has one or two shapes. On electricity the standard error (0.07) hides anything smaller |
| 3 starts | Keep the best of four | The tail stays: one electricity fit in ten depends on the starts by 0.6 RMSSE or more. The average is the choice if repeatability matters more than accuracy and size |
| 4 reason | Do not justify nodes = clocks by the rank argument; say that it is enough in the cases tried | Hourly: 20 series per family and share |

**Untested:** the holdout data; the start from Full as a fifth start beside the four; more random starts; three or more shapes per pair; the candidate rule with Square; the spectrum in warped time (the rule looks at plain harmonics); the average or the start from Full with the other rules as to spread; layer 1 trained with the nodes; missing values.

## Adaptation to version 0.38.0

The package moved the zero of the tan clock by half a period. The study code keeps the form of the recorded runs and converts the shifts at one place (`second_layer.package_shifts`), so recorded seeds stay valid. `simulate.py`, `diagnose.py` and `simulate_layers.py` need no change (they build waves with the package's own layer or through `second_layer.py`); `check_layers.py` follows the new convention. Files of parameters saved by the electricity scripts before 0.38.0 are not converted.

* **Checks of the last runs** (RN24 `check_layers.py`, RN25 `check_mixing.py`): warp against the package 6e-15; columns 9e-13; forecasts of Basic and Full by two codes 6e-13; Basic against `TwistTS.predict` at most 2.4e-5 standard deviations (the ridge, as before); node identities as before.
* **Refit of 19 recorded series** (RN27; largest difference of the RMSSE at one origin): Basic 0, Full 1e-5, the last recorded digit. **Square 3 did not reproduce at first: up to 0.052.** Not rounding of the clocks (RN28). The package can report a warp as (k, shift) or as (1/k, shift + 1/2), the same function, and rounding picks; the odd signals then change sign, which moves the random starts of the nodes. With the form chosen as in the recorded fit all series agree to 1e-5, but for one electricity fit at 3e-4 with the objective equal to 3e-8 (RN29).
* The first run of this check failed on a mistake in the check itself (RN26).
* **Electricity again** (RN31 against RN21): Basic and Full are the same in 120 of 121 fits; one Basic came out differently (NEMASSBOST, origin e01, 1.966 before, 1.077 now), which moves the mean of Basic from 1.854 to 1.847. Square 3 differs by more than 0.01 in 18 fits, for the reason above: mean 1.541 now, 1.558 then. That is the size of the dependence on starts in a mean over 121 fits.

## Rules, fixed before any forecast error was seen

**1. Harmonics that feed layer 2, and the products of Full** (`layer_rules.py`)

| rule | definition |
| --- | --- |
| fixed | day 4, week 3, month 2, year 2; daily data week 3, year 2 |
| cap | shortest cycle: below half its length in observations (the bound of the search of the package); a longer cycle: at most half its ratio to the next shorter one. A higher harmonic of a long cycle is as fast as a wave around the first harmonic of the shorter one: an interaction, which belongs to layer 2. Hourly 11, 3, 26; daily 3, 26; four cycles 11, 3, 2, 6 |
| cap + auto | within the cap, the harmonics that `harmonics="auto"` chose for the clock in Basic. The year is not in Basic, and that search refuses it: it asks for more than three cycles in the sample, and three years of hours (26,280) are 18 short of three cycles of 8,766. Instead, on all data sets, the same kind of search on the unwarped yearly clock: from the first harmonic, add the one that lowers the training objective most (up to two above the highest), stop four terms after the lowest error over the rolling origins of the study inside the training sample, keep the number with the lowest error. The first harmonic of a clock always stays, as in the package |
| cap + spectrum | within the cap, a harmonic whose periodogram ordinate is more than **10 times the median of its 40 nearest neighbours**. For noise the chance is 2^-10, about 0.001, whatever the level of the spectrum there, so autocorrelation does not decide. The series is the first differences of the training sample cut to whole weeks, so that day and week do not leak. Neighbours lie whole multiples of 1/N from the harmonic, and at least 0.9/N from every harmonic within the cap of any clock. A clock with none keeps its first harmonic |

The rules set only x. The head always has the terms of Basic, all x and the nodes.

**2. Nodes = clocks:** S nodes, against S - 1, S + 1, and the earlier Square-auto (0 to 3 nodes by rolling origins), with the fixed harmonics.

**3. Starts.** Reference: the best of four, by the training objective. (a) The mean of the forecasts of the four starts with S nodes. (b) One start from Full: the weights of its products on the training sample are a symmetric matrix B with empty diagonal blocks, the products add up to x'Bx, and the nodes start at the eigenvectors with the S largest absolute eigenvalues. No new penalty, rate or tolerance. Three measures of spread, fixed harmonics, S nodes, root mean squared difference of forecasts in units of the RMSSE:

* *starts:* every other start from the best;
* *seeds:* two runs of the whole method with other random starts; (b) has none by construction;
* *week:* the training sample against the same without its first week, clocks, alpha and harmonics held. A deterministic start could hide the instability instead of removing it; this measure would show that, and it has a floor, the value of Full. "Nodes held": the part that comes from the head and the level alone.

**4. Two shapes** (last two kinds of `dgp.py`). One profile each of day P, week Q and year Y, inside the harmonics given to the layers.

| family | hourly | daily (P: week) | rank of the table with an empty diagonal |
| --- | --- | --- | --- |
| one shape | PY + PQ + QY | PY | S: 3, daily 2 |
| two shapes | the same + P'Y2 | PY + P'Y2 | S + 2: 5, daily 4 |

P' is the derivative of P, the first-order effect of moving its peak; Y2 is a yearly curve orthogonal to Y. So Y sets the amplitude of the daily profile and Y2 its timing. All parts have the same variance, and the total share is the same in both families (0.06 or 0.2). Series come in pairs from the same seed. Prediction, agreed before: Square S matches Full with one shape and falls clearly short with two, where S + 1 or S + 2 recovers.

A doubt recorded before the pilot (NT20): the nodes also hold products within a cycle, so the diagonal is free where these cost nothing (squares of yearly waves are followed by the level; squares of weekly harmonics 1 to 3 in daily data are weekly harmonics that the head has). For week and year alone, the number of squares needed is then the rank of the block, 1 and 2, and S = 2 can be enough with two shapes. In hourly data the squares of the day and week add harmonics the truth lacks, so the diagonal is only partly free.

## Grid, fixed before the main runs

* **Limits on training steps:** 4 times the default for every arm and for Basic, one limit only: in the last run the default limit moved the mean RMSSE of the squares by at most 0.002.
* **Electricity:** the 121 exploration fits (11 series, 11 origins, 48 hours), random starts of the last run, so Square J [fixed] should repeat its numbers; TBATS from the cache. Square 1 to 5.
* **Simulation:** the cells of the last run: hourly 88 series, daily 512, 1.5 years hourly 40, 1.5 years daily 128, four cycles 28. Square 1 to S + 1. New seed 20270101.
* **Two families:** share 0.06 or 0.2, AR 0 or 0.9, noise 0.02 or 0.2; hourly 5 replications (40 pairs of series), daily 32 (256 pairs). Square 1 to S + 2, start from Full for S to S + 2, fixed harmonics only (they are the true ones).
* **Four starts for every number of nodes** (the last run had two above three nodes).
* **Other rules (auto, spectrum):** Basic+, Full, Full+, Square S with all three ways to start. The number of nodes and the spreads *seeds* and *week* are studied with the fixed harmonics only.
* **Test:** 12 origins 31 days apart, 48 hours or 14 days, as before.
* **Pilot** (RN30, seed 20270100, 4 series of every data set): used for run time only. Nothing was cut and no rule was changed after it.
* **Time:** electricity 43 min, simulation 1 h 46 min, 10 processes at a time; with the check of the year about 2 h 35 min. No fit failed. Nothing was cut.
* **Added after the electricity errors were seen:** the mixed rules of RN33, Full only.

# Tables

RN34. "[fixed]", "[auto]", "[spectrum]": the rule for the harmonics. An average has the columns and trained numbers of its four fits. Electricity standard errors are over the 11 origins, simulation over series. CPU seconds with 10 fits at a time.

Failed fits: 0 []

## electricity: 121 fits, 11 series at 11 origins; S = 3 clocks

### electricity: accuracy and size

| arm | mean RMSSE | median RMSSE | less Full [fixed] (standard error) | less Basic (standard error) | less TBATS (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 1.847 | 1.339 | +0.307 (0.113) |  | +0.252 (0.085) | 15 | 0 | 12.9 | 0.06 |
| Basic+ [fixed] | 1.861 | 1.374 | +0.320 (0.123) | +0.014 (0.024) | +0.266 (0.094) | 25 | 0 | 12.9 |  |
| Full [fixed] | 1.540 | 1.054 |  | -0.307 (0.113) | -0.054 (0.045) | 119 | 0 | 13.0 |  |
| Full+ [fixed] | 1.533 | 1.095 | -0.007 (0.013) | -0.314 (0.114) | -0.062 (0.049) | 129 | 0 | 13.0 |  |
| Square 1 [fixed] | 1.899 | 1.527 | +0.359 (0.182) | +0.053 (0.095) | +0.305 (0.155) | 26 | 17 | 15.0 | 0.00 |
| Square 2 [fixed] | 1.643 | 1.241 | +0.103 (0.138) | -0.203 (0.063) | +0.049 (0.107) | 27 | 34 | 20.1 | 0.01 |
| Square 3 [fixed] | 1.541 | 1.083 | +0.001 (0.093) | -0.305 (0.084) | -0.053 (0.072) | 28 | 51 | 29.8 | 0.00 |
| Square 4 [fixed] | 1.553 | 1.103 | +0.013 (0.040) | -0.294 (0.109) | -0.041 (0.052) | 29 | 68 | 50.9 | 0.05 |
| Square 5 [fixed] | 1.562 | 1.115 | +0.022 (0.025) | -0.285 (0.108) | -0.032 (0.045) | 30 | 85 | 100.7 | 0.24 |
| Square-auto [fixed] | 1.575 | 1.085 | +0.035 (0.077) | -0.272 (0.093) | -0.019 (0.066) | 28 | 46 | 29.9 | 0.00 |
| Square 3 average [fixed] | 1.553 | 1.068 | +0.013 (0.091) | -0.293 (0.082) | -0.041 (0.069) | 111 | 204 | 29.8 | 0.02 |
| Square 3 from Full [fixed] | 1.642 | 1.111 | +0.102 (0.080) | -0.205 (0.077) | +0.048 (0.054) | 28 | 51 | 16.0 | 0.03 |
| Basic+ [auto] | 1.855 | 1.343 | +0.315 (0.111) | +0.008 (0.015) | +0.261 (0.083) | 21 | 0 | 13.1 |  |
| Full [auto] | 1.733 | 1.371 | +0.193 (0.065) | -0.114 (0.069) | +0.139 (0.059) | 88 | 0 | 13.2 |  |
| Full+ [auto] | 1.738 | 1.336 | +0.198 (0.058) | -0.108 (0.066) | +0.144 (0.051) | 93 | 0 | 13.2 |  |
| Square 3 [auto] | 1.700 | 1.240 | +0.160 (0.073) | -0.146 (0.063) | +0.106 (0.053) | 24 | 42 | 25.2 | 0.01 |
| Square 3 average [auto] | 1.666 | 1.207 | +0.126 (0.083) | -0.181 (0.053) | +0.071 (0.058) | 95 | 169 | 25.2 | 0.02 |
| Square 3 from Full [auto] | 1.748 | 1.340 | +0.208 (0.073) | -0.099 (0.054) | +0.153 (0.047) | 24 | 42 | 15.1 | 0.00 |
| Basic+ [spectrum] | 1.857 | 1.405 | +0.317 (0.122) | +0.011 (0.023) | +0.263 (0.092) | 35 | 0 | 13.0 |  |
| Full [spectrum] | 1.687 | 1.260 | +0.147 (0.073) | -0.159 (0.092) | +0.093 (0.071) | 189 | 0 | 13.2 |  |
| Full+ [spectrum] | 1.682 | 1.259 | +0.141 (0.072) | -0.165 (0.094) | +0.087 (0.072) | 209 | 0 | 13.2 |  |
| Square 3 [spectrum] | 1.674 | 1.255 | +0.134 (0.072) | -0.172 (0.099) | +0.080 (0.074) | 38 | 84 | 58.2 | 0.02 |
| Square 3 average [spectrum] | 1.676 | 1.233 | +0.136 (0.070) | -0.170 (0.098) | +0.082 (0.071) | 151 | 335 | 58.2 | 0.13 |
| Square 3 from Full [spectrum] | 1.674 | 1.238 | +0.134 (0.075) | -0.173 (0.096) | +0.079 (0.074) | 38 | 84 | 20.8 | 0.05 |
| TBATS | 1.594 | 1.098 | +0.054 (0.045) | -0.252 (0.085) |  |  |  |  |  |

### electricity: paired differences (standard error)

| difference | mean RMSSE |
| --- | --- |
| item 3: average less the best of four starts | +0.012 (0.005) |
| item 3: start from Full less best of four | +0.101 (0.029) |
| item 3: start from Full less the average | +0.089 (0.026) |
| item 2: one node fewer less S nodes | +0.102 (0.063) |
| item 2: one node more less S nodes | +0.012 (0.070) |
| item 2: rolling origins (0 to 3 nodes) less S nodes | +0.034 (0.025) |
| item 1: Basic+, auto less fixed | -0.006 (0.018) |
| item 1: Full, auto less fixed | +0.193 (0.065) |
| item 1: Full+, auto less fixed | +0.206 (0.061) |
| item 1: Square 3, auto less fixed | +0.159 (0.036) |
| item 1: Square 3 average, auto less fixed | +0.113 (0.035) |
| item 1: Square 3 from Full, auto less fixed | +0.106 (0.037) |
| item 1: Basic+, spectrum less fixed | -0.003 (0.015) |
| item 1: Full, spectrum less fixed | +0.147 (0.073) |
| item 1: Full+, spectrum less fixed | +0.149 (0.068) |
| item 1: Square 3, spectrum less fixed | +0.133 (0.054) |
| item 1: Square 3 average, spectrum less fixed | +0.123 (0.055) |
| item 1: Square 3 from Full, spectrum less fixed | +0.032 (0.056) |
| Square 3 less Full, fixed | +0.001 (0.093) |
| Square 3 less Full+, fixed | +0.009 (0.089) |
| Square 3 less Full, auto | -0.033 (0.066) |
| Square 3 less Full+, auto | -0.038 (0.056) |
| Square 3 less Full, spectrum | -0.013 (0.011) |
| Square 3 less Full+, spectrum | -0.007 (0.009) |

### electricity: harmonics kept (cycles from short to long)

| rule | cycle 1, mean number | cycle 2, mean number | cycle 3, mean number | signals | share of series with harmonic (0.2 or more) |
| --- | --- | --- | --- | --- | --- |
| fixed | 4.0 | 3.0 | 2.0 | 18.0 | 1: 1.00; 2: 1.00; 3: 1.00; 4: 1.00 / 1: 1.00; 2: 1.00; 3: 1.00 / 1: 1.00; 2: 1.00 |
| auto | 3.3 | 1.4 | 2.8 | 15.1 | 1: 1.00; 2: 0.21; 3: 0.78; 4: 0.74; 6: 0.21 / 1: 1.00; 2: 0.21 / 1: 1.00; 2: 0.58; 3: 0.35 |
| spectrum | 10.7 | 2.8 | 1.0 | 28.9 | 1: 1.00; 2: 1.00; 3: 1.00; 4: 1.00; 5: 1.00; 6: 1.00; 7: 1.00; 8: 0.73; 9: 1.00; 10: 1.00; 11: 0.93 / 1: 1.00; 2: 0.91; 3: 0.91 / 1: 1.00 |

### electricity: spread of the forecasts, root mean square in units of the RMSSE

| between | arm | median | 90% point |
| --- | --- | --- | --- |
| other starts from the best | Square 3 [fixed] | 0.229 | 0.672 |
| the same, starts within 1% of the gain (0.81 of them) | Square 3 [fixed] | 0.227 | 0.692 |
| start from Full from the best of four (objective within 1% of the gain: 0.73, lower: 0.12) | Square 3 [fixed] | 0.261 | 0.777 |
| other starts from the best | Square 3 [auto] | 0.241 | 0.733 |
| the same, starts within 1% of the gain (0.80 of them) | Square 3 [auto] | 0.190 | 0.703 |
| start from Full from the best of four (objective within 1% of the gain: 0.84, lower: 0.12) | Square 3 [auto] | 0.233 | 0.746 |
| other starts from the best | Square 3 [spectrum] | 0.086 | 0.256 |
| the same, starts within 1% of the gain (0.99 of them) | Square 3 [spectrum] | 0.086 | 0.251 |
| start from Full from the best of four (objective within 1% of the gain: 0.98, lower: 0.09) | Square 3 [spectrum] | 0.122 | 0.303 |
| two sets of random starts | Square 3 | 0.002 | 0.598 |
| two sets of random starts | Square 3 average | 0.109 | 0.293 |
| first week of the sample left out | Basic | 0.007 | 0.022 |
| first week of the sample left out | Basic+ | 0.013 | 0.039 |
| first week of the sample left out | Full | 0.034 | 0.089 |
| first week of the sample left out | Full+ | 0.038 | 0.099 |
| first week of the sample left out | Square 3 | 0.024 | 0.107 |
| first week of the sample left out | Square 3 average | 0.031 | 0.136 |
| first week of the sample left out | Square 3 from Full | 0.198 | 0.920 |
| the same, nodes held, only head and level refitted | Square 3 | 0.013 | 0.033 |
| the same, nodes held, only head and level refitted | Square 3 average | 0.012 | 0.033 |
| the same, nodes held, only head and level refitted | Square 3 from Full | 0.012 | 0.035 |

### electricity: mean RMSSE by group

| group | series | Basic | Full [fixed] | Square 3 [fixed] | Square 3 average [fixed] | Square 3 from Full [fixed] | Full [auto] | Square 3 [auto] | Full [spectrum] | Square 3 [spectrum] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| New England | 110 | 1.700 | 1.512 | 1.499 | 1.510 | 1.601 | 1.655 | 1.628 | 1.655 | 1.650 |
| GEF14 | 11 | 3.318 | 1.820 | 1.964 | 1.986 | 2.053 | 2.518 | 2.420 | 2.013 | 1.920 |

## hourly: 88 series; S = 3 clocks

### hourly: accuracy and size

| arm | mean RMSSE | median RMSSE | less Full [fixed] (standard error) | less Basic (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 1.053 | 0.900 | +0.237 (0.030) |  | 22 | 0 | 48.1 | 0.20 |
| Basic+ [fixed] | 1.052 | 0.916 | +0.236 (0.031) | -0.001 (0.002) | 29 | 0 | 48.1 |  |
| Full [fixed] | 0.816 | 0.669 |  | -0.237 (0.030) | 126 | 0 | 48.3 |  |
| Full+ [fixed] | 0.813 | 0.663 | -0.003 (0.002) | -0.241 (0.030) | 133 | 0 | 48.3 |  |
| Square 1 [fixed] | 0.917 | 0.683 | +0.101 (0.021) | -0.136 (0.020) | 30 | 17 | 53.3 | 0.02 |
| Square 2 [fixed] | 0.830 | 0.666 | +0.014 (0.008) | -0.223 (0.029) | 31 | 34 | 62.3 | 0.02 |
| Square 3 [fixed] | 0.818 | 0.667 | +0.002 (0.004) | -0.236 (0.030) | 32 | 51 | 79.3 | 0.02 |
| Square 4 [fixed] | 0.811 | 0.661 | -0.005 (0.003) | -0.242 (0.030) | 33 | 68 | 95.8 | 0.00 |
| Square-auto [fixed] | 0.819 | 0.665 | +0.003 (0.004) | -0.234 (0.030) | 31 | 40 | 79.7 | 0.03 |
| Square 3 average [fixed] | 0.816 | 0.666 | -0.000 (0.004) | -0.238 (0.030) | 128 | 204 | 79.3 | 0.06 |
| Square 3 from Full [fixed] | 0.819 | 0.666 | +0.004 (0.005) | -0.234 (0.029) | 32 | 51 | 53.9 | 0.05 |
| Basic+ [auto] | 1.054 | 0.908 | +0.238 (0.030) | +0.000 (0.001) | 27 | 0 | 48.5 |  |
| Full [auto] | 0.885 | 0.700 | +0.069 (0.019) | -0.168 (0.025) | 164 | 0 | 48.8 |  |
| Full+ [auto] | 0.885 | 0.699 | +0.069 (0.019) | -0.169 (0.025) | 169 | 0 | 48.8 |  |
| Square 3 [auto] | 0.885 | 0.693 | +0.069 (0.019) | -0.169 (0.024) | 30 | 62 | 86.1 | 0.01 |
| Square 3 average [auto] | 0.884 | 0.694 | +0.068 (0.019) | -0.170 (0.024) | 121 | 248 | 86.1 | 0.02 |
| Square 3 from Full [auto] | 0.885 | 0.696 | +0.069 (0.019) | -0.168 (0.024) | 30 | 62 | 54.9 | 0.01 |
| Basic+ [spectrum] | 1.052 | 0.918 | +0.236 (0.031) | -0.002 (0.002) | 31 | 0 | 48.3 |  |
| Full [spectrum] | 0.819 | 0.659 | +0.003 (0.009) | -0.234 (0.031) | 167 | 0 | 48.6 |  |
| Full+ [spectrum] | 0.814 | 0.653 | -0.002 (0.009) | -0.239 (0.031) | 175 | 0 | 48.6 |  |
| Square 3 [spectrum] | 0.818 | 0.655 | +0.002 (0.010) | -0.236 (0.031) | 34 | 64 | 88.3 | 0.00 |
| Square 3 average [spectrum] | 0.816 | 0.654 | +0.000 (0.009) | -0.237 (0.031) | 134 | 258 | 88.3 | 0.02 |
| Square 3 from Full [spectrum] | 0.819 | 0.655 | +0.003 (0.010) | -0.235 (0.031) | 34 | 64 | 55.4 | 0.03 |

### hourly: paired differences (standard error)

| difference | mean RMSSE |
| --- | --- |
| item 3: average less the best of four starts | -0.002 (0.001) |
| item 3: start from Full less best of four | +0.002 (0.001) |
| item 3: start from Full less the average | +0.004 (0.002) |
| item 2: one node fewer less S nodes | +0.013 (0.004) |
| item 2: one node more less S nodes | -0.007 (0.003) |
| item 2: rolling origins (0 to 3 nodes) less S nodes | +0.002 (0.001) |
| item 1: Basic+, auto less fixed | +0.001 (0.002) |
| item 1: Full, auto less fixed | +0.069 (0.019) |
| item 1: Full+, auto less fixed | +0.072 (0.018) |
| item 1: Square 3, auto less fixed | +0.067 (0.019) |
| item 1: Square 3 average, auto less fixed | +0.068 (0.019) |
| item 1: Square 3 from Full, auto less fixed | +0.066 (0.019) |
| item 1: Basic+, spectrum less fixed | -0.001 (0.001) |
| item 1: Full, spectrum less fixed | +0.003 (0.009) |
| item 1: Full+, spectrum less fixed | +0.001 (0.009) |
| item 1: Square 3, spectrum less fixed | +0.000 (0.008) |
| item 1: Square 3 average, spectrum less fixed | +0.001 (0.008) |
| item 1: Square 3 from Full, spectrum less fixed | -0.001 (0.008) |
| Square 3 less Full, fixed | +0.002 (0.004) |
| Square 3 less Full+, fixed | +0.005 (0.004) |
| Square 3 less Full, auto | -0.000 (0.003) |
| Square 3 less Full+, auto | -0.000 (0.003) |
| Square 3 less Full, spectrum | -0.001 (0.004) |
| Square 3 less Full+, spectrum | +0.004 (0.003) |

### hourly: harmonics kept (cycles from short to long)

| rule | cycle 1, mean number | cycle 2, mean number | cycle 3, mean number | signals | share of series with harmonic (0.2 or more) |
| --- | --- | --- | --- | --- | --- |
| fixed | 4.0 | 3.0 | 2.0 | 18.0 | 1: 1.00; 2: 1.00; 3: 1.00; 4: 1.00 / 1: 1.00; 2: 1.00; 3: 1.00 / 1: 1.00; 2: 1.00 |
| auto | 6.1 | 2.4 | 2.3 | 21.7 | 1: 1.00; 2: 0.67; 3: 0.93; 4: 0.69; 5: 0.81; 6: 0.65; 7: 0.42; 8: 0.28; 9: 0.24; 10: 0.22; 11: 0.23 / 1: 1.00; 2: 0.57; 3: 0.82 / 1: 1.00; 2: 0.50 |
| spectrum | 6.5 | 3.0 | 1.8 | 22.5 | 1: 1.00; 2: 1.00; 3: 1.00; 4: 1.00; 5: 1.00; 6: 0.99 / 1: 1.00; 2: 1.00; 3: 0.99 / 1: 0.94; 2: 0.77 |

### hourly: spread of the forecasts, root mean square in units of the RMSSE

| between | arm | median | 90% point |
| --- | --- | --- | --- |
| other starts from the best | Square 3 [fixed] | 0.026 | 0.098 |
| the same, starts within 1% of the gain (0.84 of them) | Square 3 [fixed] | 0.025 | 0.105 |
| start from Full from the best of four (objective within 1% of the gain: 0.85, lower: 0.14) | Square 3 [fixed] | 0.035 | 0.126 |
| other starts from the best | Square 3 [auto] | 0.027 | 0.112 |
| the same, starts within 1% of the gain (0.87 of them) | Square 3 [auto] | 0.025 | 0.096 |
| start from Full from the best of four (objective within 1% of the gain: 0.84, lower: 0.10) | Square 3 [auto] | 0.033 | 0.146 |
| other starts from the best | Square 3 [spectrum] | 0.029 | 0.107 |
| the same, starts within 1% of the gain (0.84 of them) | Square 3 [spectrum] | 0.028 | 0.094 |
| start from Full from the best of four (objective within 1% of the gain: 0.80, lower: 0.15) | Square 3 [spectrum] | 0.041 | 0.116 |
| two sets of random starts | Square 3 | 0.009 | 0.068 |
| two sets of random starts | Square 3 average | 0.012 | 0.049 |
| first week of the sample left out | Basic | 0.005 | 0.010 |
| first week of the sample left out | Basic+ | 0.006 | 0.013 |
| first week of the sample left out | Full | 0.010 | 0.038 |
| first week of the sample left out | Full+ | 0.010 | 0.038 |
| first week of the sample left out | Square 3 | 0.014 | 0.064 |
| first week of the sample left out | Square 3 average | 0.010 | 0.034 |
| first week of the sample left out | Square 3 from Full | 0.023 | 0.094 |
| the same, nodes held, only head and level refitted | Square 3 | 0.004 | 0.012 |
| the same, nodes held, only head and level refitted | Square 3 average | 0.004 | 0.011 |
| the same, nodes held, only head and level refitted | Square 3 from Full | 0.004 | 0.011 |

### hourly: mean RMSSE by group

| group | series | Basic | Full [fixed] | Square 3 [fixed] | Square 3 average [fixed] | Square 3 from Full [fixed] | Full [auto] | Square 3 [auto] | Full [spectrum] | Square 3 [spectrum] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| amp 0.015 | 4 | 0.750 | 0.682 | 0.669 | 0.668 | 0.674 | 0.700 | 0.688 | 0.685 | 0.673 |
| amp 0.06 | 4 | 1.078 | 0.674 | 0.677 | 0.677 | 0.681 | 0.679 | 0.687 | 0.674 | 0.680 |
| amp 0.2 | 4 | 1.571 | 0.827 | 0.828 | 0.829 | 0.832 | 1.083 | 1.098 | 0.765 | 0.758 |
| day-week 0.015 | 4 | 0.759 | 0.763 | 0.733 | 0.730 | 0.731 | 0.765 | 0.744 | 0.739 | 0.721 |
| day-week 0.06 | 4 | 0.897 | 0.805 | 0.794 | 0.792 | 0.807 | 0.788 | 0.769 | 0.770 | 0.756 |
| day-week 0.2 | 4 | 0.860 | 0.678 | 0.680 | 0.679 | 0.681 | 0.652 | 0.644 | 0.651 | 0.642 |
| day-year 0.015 | 4 | 0.956 | 0.891 | 0.885 | 0.886 | 0.889 | 0.895 | 0.887 | 0.883 | 0.860 |
| day-year 0.06 | 4 | 0.991 | 0.750 | 0.741 | 0.738 | 0.741 | 0.757 | 0.750 | 0.724 | 0.722 |
| day-year 0.2 | 4 | 1.314 | 0.764 | 0.762 | 0.761 | 0.760 | 0.917 | 0.916 | 0.885 | 0.879 |
| drift | 4 | 1.342 | 1.308 | 1.315 | 1.312 | 1.315 | 1.321 | 1.364 | 1.307 | 1.317 |
| mult | 4 | 0.914 | 0.915 | 0.900 | 0.900 | 0.898 | 0.913 | 0.905 | 0.909 | 0.906 |
| node 0.015 | 4 | 0.733 | 0.637 | 0.650 | 0.651 | 0.650 | 0.653 | 0.657 | 0.647 | 0.654 |
| node 0.06 | 4 | 1.184 | 0.871 | 0.887 | 0.889 | 0.891 | 0.928 | 0.933 | 0.864 | 0.885 |
| node 0.2 | 4 | 1.550 | 0.877 | 0.986 | 0.964 | 1.008 | 1.019 | 1.042 | 0.975 | 1.051 |
| none | 4 | 0.774 | 0.752 | 0.774 | 0.770 | 0.769 | 0.766 | 0.772 | 0.774 | 0.780 |
| shape 0.015 | 4 | 0.858 | 0.764 | 0.764 | 0.766 | 0.761 | 0.844 | 0.838 | 0.760 | 0.763 |
| shape 0.06 | 4 | 1.165 | 0.857 | 0.838 | 0.843 | 0.838 | 0.872 | 0.859 | 0.861 | 0.859 |
| shape 0.2 | 4 | 1.358 | 0.892 | 0.875 | 0.873 | 0.875 | 1.421 | 1.414 | 0.873 | 0.842 |
| warp | 4 | 0.857 | 0.863 | 0.857 | 0.856 | 0.855 | 0.864 | 0.859 | 0.860 | 0.851 |
| week-year 0.015 | 4 | 0.804 | 0.727 | 0.730 | 0.730 | 0.728 | 0.740 | 0.738 | 0.740 | 0.736 |
| week-year 0.06 | 4 | 1.104 | 0.782 | 0.779 | 0.781 | 0.780 | 0.881 | 0.878 | 0.796 | 0.800 |
| week-year 0.2 | 4 | 1.356 | 0.873 | 0.862 | 0.852 | 0.864 | 1.014 | 1.023 | 0.875 | 0.860 |

## daily: 512 series; S = 2 clocks

### daily: accuracy and size

| arm | mean RMSSE | median RMSSE | less Full [fixed] (standard error) | less Basic (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 0.596 | 0.599 | +0.115 (0.006) |  | 5 | 0 | 0.3 | 0.03 |
| Basic+ [fixed] | 0.557 | 0.563 | +0.076 (0.006) | -0.040 (0.002) | 10 | 0 | 0.3 |  |
| Full [fixed] | 0.481 | 0.487 |  | -0.115 (0.006) | 29 | 0 | 0.3 |  |
| Full+ [fixed] | 0.441 | 0.468 | -0.040 (0.002) | -0.156 (0.006) | 34 | 0 | 0.3 |  |
| Square 1 [fixed] | 0.465 | 0.489 | -0.016 (0.003) | -0.131 (0.005) | 11 | 9 | 0.3 | 0.03 |
| Square 2 [fixed] | 0.442 | 0.464 | -0.039 (0.002) | -0.154 (0.006) | 12 | 18 | 0.4 | 0.01 |
| Square 3 [fixed] | 0.440 | 0.467 | -0.041 (0.002) | -0.156 (0.006) | 13 | 27 | 0.6 | 0.02 |
| Square-auto [fixed] | 0.440 | 0.469 | -0.041 (0.002) | -0.156 (0.006) | 12 | 21 | 0.6 | 0.02 |
| Square 2 average [fixed] | 0.442 | 0.465 | -0.039 (0.002) | -0.154 (0.006) | 48 | 72 | 0.4 | 0.02 |
| Square 2 from Full [fixed] | 0.446 | 0.474 | -0.035 (0.002) | -0.151 (0.006) | 12 | 18 | 0.3 | 0.01 |
| Basic+ [auto] | 0.562 | 0.568 | +0.081 (0.006) | -0.034 (0.002) | 13 | 0 | 0.3 |  |
| Full [auto] | 0.508 | 0.525 | +0.027 (0.002) | -0.089 (0.005) | 43 | 0 | 0.3 |  |
| Full+ [auto] | 0.469 | 0.487 | -0.011 (0.003) | -0.127 (0.005) | 52 | 0 | 0.3 |  |
| Square 2 [auto] | 0.473 | 0.494 | -0.008 (0.003) | -0.124 (0.005) | 15 | 24 | 0.5 | 0.01 |
| Square 2 average [auto] | 0.472 | 0.494 | -0.009 (0.003) | -0.124 (0.005) | 60 | 97 | 0.5 | 0.02 |
| Square 2 from Full [auto] | 0.473 | 0.494 | -0.008 (0.003) | -0.123 (0.005) | 15 | 24 | 0.3 | 0.01 |
| Basic+ [spectrum] | 0.558 | 0.564 | +0.077 (0.006) | -0.039 (0.002) | 10 | 0 | 0.3 |  |
| Full [spectrum] | 0.494 | 0.498 | +0.013 (0.002) | -0.103 (0.005) | 26 | 0 | 0.3 |  |
| Full+ [spectrum] | 0.455 | 0.478 | -0.026 (0.003) | -0.141 (0.006) | 31 | 0 | 0.3 |  |
| Square 2 [spectrum] | 0.455 | 0.472 | -0.026 (0.003) | -0.141 (0.006) | 12 | 17 | 0.4 | 0.01 |
| Square 2 average [spectrum] | 0.455 | 0.473 | -0.026 (0.003) | -0.141 (0.006) | 46 | 69 | 0.4 | 0.02 |
| Square 2 from Full [spectrum] | 0.459 | 0.478 | -0.022 (0.003) | -0.138 (0.006) | 12 | 17 | 0.3 | 0.01 |

### daily: paired differences (standard error)

| difference | mean RMSSE |
| --- | --- |
| item 3: average less the best of four starts | -0.000 (0.000) |
| item 3: start from Full less best of four | +0.003 (0.001) |
| item 3: start from Full less the average | +0.004 (0.001) |
| item 2: one node fewer less S nodes | +0.023 (0.002) |
| item 2: one node more less S nodes | -0.002 (0.000) |
| item 2: rolling origins (0 to 3 nodes) less S nodes | -0.002 (0.001) |
| item 1: Basic+, auto less fixed | +0.006 (0.001) |
| item 1: Full, auto less fixed | +0.027 (0.002) |
| item 1: Full+, auto less fixed | +0.029 (0.003) |
| item 1: Square 2, auto less fixed | +0.030 (0.003) |
| item 1: Square 2 average, auto less fixed | +0.030 (0.003) |
| item 1: Square 2 from Full, auto less fixed | +0.028 (0.003) |
| item 1: Basic+, spectrum less fixed | +0.001 (0.000) |
| item 1: Full, spectrum less fixed | +0.013 (0.002) |
| item 1: Full+, spectrum less fixed | +0.014 (0.002) |
| item 1: Square 2, spectrum less fixed | +0.013 (0.002) |
| item 1: Square 2 average, spectrum less fixed | +0.013 (0.002) |
| item 1: Square 2 from Full, spectrum less fixed | +0.013 (0.002) |
| Square 2 less Full, fixed | -0.039 (0.002) |
| Square 2 less Full+, fixed | +0.002 (0.001) |
| Square 2 less Full, auto | -0.035 (0.002) |
| Square 2 less Full+, auto | +0.003 (0.001) |
| Square 2 less Full, spectrum | -0.038 (0.002) |
| Square 2 less Full+, spectrum | +0.000 (0.001) |

### daily: harmonics kept (cycles from short to long)

| rule | cycle 1, mean number | cycle 2, mean number | signals | share of series with harmonic (0.2 or more) |
| --- | --- | --- | --- | --- |
| fixed | 3.0 | 2.0 | 10.0 | 1: 1.00; 2: 1.00; 3: 1.00 / 1: 1.00; 2: 1.00 |
| auto | 2.3 | 4.2 | 13.1 | 1: 1.00; 2: 0.62; 3: 0.70 / 1: 1.00; 2: 0.90; 3: 0.26; 4: 0.36; 5: 0.30; 6: 0.27; 7: 0.25 |
| spectrum | 3.0 | 1.8 | 9.6 | 1: 1.00; 2: 1.00; 3: 0.99 / 1: 0.92; 2: 0.83 |

### daily: spread of the forecasts, root mean square in units of the RMSSE

| between | arm | median | 90% point |
| --- | --- | --- | --- |
| other starts from the best | Square 2 [fixed] | 0.011 | 0.047 |
| the same, starts within 1% of the gain (0.86 of them) | Square 2 [fixed] | 0.009 | 0.036 |
| start from Full from the best of four (objective within 1% of the gain: 0.81, lower: 0.07) | Square 2 [fixed] | 0.010 | 0.053 |
| other starts from the best | Square 2 [auto] | 0.017 | 0.071 |
| the same, starts within 1% of the gain (0.81 of them) | Square 2 [auto] | 0.012 | 0.052 |
| start from Full from the best of four (objective within 1% of the gain: 0.83, lower: 0.09) | Square 2 [auto] | 0.016 | 0.071 |
| other starts from the best | Square 2 [spectrum] | 0.009 | 0.043 |
| the same, starts within 1% of the gain (0.86 of them) | Square 2 [spectrum] | 0.007 | 0.031 |
| start from Full from the best of four (objective within 1% of the gain: 0.82, lower: 0.06) | Square 2 [spectrum] | 0.009 | 0.056 |
| two sets of random starts | Square 2 | 0.000 | 0.018 |
| two sets of random starts | Square 2 average | 0.005 | 0.019 |
| first week of the sample left out | Basic | 0.002 | 0.003 |
| first week of the sample left out | Basic+ | 0.006 | 0.015 |
| first week of the sample left out | Full | 0.006 | 0.010 |
| first week of the sample left out | Full+ | 0.009 | 0.016 |
| first week of the sample left out | Square 2 | 0.009 | 0.025 |
| first week of the sample left out | Square 2 average | 0.009 | 0.024 |
| first week of the sample left out | Square 2 from Full | 0.010 | 0.031 |
| the same, nodes held, only head and level refitted | Square 2 | 0.006 | 0.016 |
| the same, nodes held, only head and level refitted | Square 2 average | 0.006 | 0.015 |
| the same, nodes held, only head and level refitted | Square 2 from Full | 0.006 | 0.016 |

### daily: mean RMSSE by group

| group | series | Basic | Full [fixed] | Square 2 [fixed] | Square 2 average [fixed] | Square 2 from Full [fixed] | Full [auto] | Square 2 [auto] | Full [spectrum] | Square 2 [spectrum] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| amp 0.015 | 32 | 0.516 | 0.470 | 0.424 | 0.424 | 0.425 | 0.481 | 0.435 | 0.471 | 0.425 |
| amp 0.06 | 32 | 0.640 | 0.469 | 0.427 | 0.427 | 0.428 | 0.483 | 0.442 | 0.501 | 0.461 |
| amp 0.2 | 32 | 0.744 | 0.450 | 0.385 | 0.386 | 0.400 | 0.533 | 0.475 | 0.477 | 0.414 |
| drift | 32 | 0.657 | 0.653 | 0.625 | 0.625 | 0.625 | 0.658 | 0.627 | 0.653 | 0.625 |
| mult | 32 | 0.541 | 0.545 | 0.521 | 0.520 | 0.520 | 0.546 | 0.525 | 0.544 | 0.518 |
| node 0.015 | 32 | 0.522 | 0.470 | 0.444 | 0.444 | 0.445 | 0.477 | 0.453 | 0.467 | 0.442 |
| node 0.06 | 32 | 0.618 | 0.482 | 0.461 | 0.461 | 0.468 | 0.511 | 0.491 | 0.508 | 0.483 |
| node 0.2 | 32 | 0.732 | 0.474 | 0.484 | 0.483 | 0.495 | 0.519 | 0.509 | 0.497 | 0.502 |
| none | 32 | 0.465 | 0.460 | 0.420 | 0.419 | 0.419 | 0.464 | 0.428 | 0.461 | 0.421 |
| shape 0.015 | 32 | 0.519 | 0.471 | 0.433 | 0.432 | 0.432 | 0.484 | 0.448 | 0.474 | 0.435 |
| shape 0.06 | 32 | 0.589 | 0.465 | 0.410 | 0.410 | 0.411 | 0.499 | 0.447 | 0.478 | 0.424 |
| shape 0.2 | 32 | 0.681 | 0.484 | 0.426 | 0.426 | 0.427 | 0.554 | 0.509 | 0.506 | 0.450 |
| warp | 32 | 0.481 | 0.465 | 0.425 | 0.425 | 0.425 | 0.477 | 0.433 | 0.464 | 0.427 |
| week-year 0.015 | 32 | 0.506 | 0.460 | 0.419 | 0.419 | 0.419 | 0.471 | 0.438 | 0.461 | 0.424 |
| week-year 0.06 | 32 | 0.588 | 0.446 | 0.401 | 0.401 | 0.409 | 0.468 | 0.444 | 0.461 | 0.415 |
| week-year 0.2 | 32 | 0.741 | 0.429 | 0.371 | 0.372 | 0.384 | 0.497 | 0.459 | 0.473 | 0.418 |

## hourly short: 40 series; S = 3 clocks

### hourly short: accuracy and size

| arm | mean RMSSE | median RMSSE | less Full [fixed] (standard error) | less Basic (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 1.011 | 0.781 | +0.157 (0.035) |  | 25 | 0 | 7.9 | 0.10 |
| Basic+ [fixed] | 1.013 | 0.795 | +0.159 (0.035) | +0.002 (0.002) | 31 | 0 | 7.9 |  |
| Full [fixed] | 0.854 | 0.653 |  | -0.157 (0.035) | 129 | 0 | 8.0 |  |
| Full+ [fixed] | 0.855 | 0.650 | +0.001 (0.002) | -0.156 (0.035) | 135 | 0 | 8.0 |  |
| Square 1 [fixed] | 0.886 | 0.669 | +0.032 (0.012) | -0.125 (0.030) | 32 | 17 | 9.7 | 0.00 |
| Square 2 [fixed] | 0.856 | 0.664 | +0.003 (0.008) | -0.154 (0.034) | 33 | 34 | 13.3 | 0.00 |
| Square 3 [fixed] | 0.847 | 0.652 | -0.007 (0.005) | -0.164 (0.034) | 34 | 51 | 20.7 | 0.03 |
| Square 4 [fixed] | 0.845 | 0.652 | -0.009 (0.005) | -0.166 (0.035) | 35 | 68 | 28.9 | 0.00 |
| Square-auto [fixed] | 0.857 | 0.653 | +0.003 (0.006) | -0.154 (0.034) | 32 | 32 | 20.9 | 0.00 |
| Square 3 average [fixed] | 0.848 | 0.652 | -0.006 (0.005) | -0.163 (0.034) | 134 | 204 | 20.7 | 0.07 |
| Square 3 from Full [fixed] | 0.849 | 0.651 | -0.005 (0.005) | -0.162 (0.034) | 34 | 51 | 10.7 | 0.07 |
| Basic+ [auto] | 1.012 | 0.778 | +0.159 (0.035) | +0.002 (0.001) | 29 | 0 | 8.1 |  |
| Full [auto] | 0.847 | 0.661 | -0.007 (0.011) | -0.164 (0.036) | 177 | 0 | 8.2 |  |
| Full+ [auto] | 0.848 | 0.664 | -0.006 (0.011) | -0.163 (0.036) | 182 | 0 | 8.2 |  |
| Square 3 [auto] | 0.848 | 0.663 | -0.005 (0.011) | -0.163 (0.035) | 32 | 67 | 28.0 | 0.00 |
| Square 3 average [auto] | 0.848 | 0.660 | -0.006 (0.011) | -0.163 (0.035) | 128 | 269 | 28.0 | 0.03 |
| Square 3 from Full [auto] | 0.849 | 0.666 | -0.004 (0.011) | -0.162 (0.035) | 32 | 67 | 11.5 | 0.00 |
| Basic+ [spectrum] | 1.010 | 0.792 | +0.157 (0.035) | -0.001 (0.002) | 30 | 0 | 8.0 |  |
| Full [spectrum] | 0.855 | 0.663 | +0.001 (0.013) | -0.156 (0.035) | 141 | 0 | 8.1 |  |
| Full+ [spectrum] | 0.854 | 0.664 | +0.000 (0.012) | -0.157 (0.035) | 146 | 0 | 8.1 |  |
| Square 3 [spectrum] | 0.853 | 0.666 | -0.001 (0.013) | -0.158 (0.035) | 33 | 60 | 22.1 | 0.00 |
| Square 3 average [spectrum] | 0.853 | 0.665 | -0.001 (0.012) | -0.158 (0.035) | 132 | 239 | 22.1 | 0.00 |
| Square 3 from Full [spectrum] | 0.852 | 0.663 | -0.001 (0.012) | -0.159 (0.035) | 33 | 60 | 10.4 | 0.00 |

### hourly short: paired differences (standard error)

| difference | mean RMSSE |
| --- | --- |
| item 3: average less the best of four starts | +0.001 (0.001) |
| item 3: start from Full less best of four | +0.002 (0.002) |
| item 3: start from Full less the average | +0.001 (0.002) |
| item 2: one node fewer less S nodes | +0.009 (0.005) |
| item 2: one node more less S nodes | -0.002 (0.003) |
| item 2: rolling origins (0 to 3 nodes) less S nodes | +0.010 (0.005) |
| item 1: Basic+, auto less fixed | -0.000 (0.002) |
| item 1: Full, auto less fixed | -0.007 (0.011) |
| item 1: Full+, auto less fixed | -0.007 (0.012) |
| item 1: Square 3, auto less fixed | +0.001 (0.009) |
| item 1: Square 3 average, auto less fixed | -0.000 (0.009) |
| item 1: Square 3 from Full, auto less fixed | +0.001 (0.009) |
| item 1: Basic+, spectrum less fixed | -0.002 (0.001) |
| item 1: Full, spectrum less fixed | +0.001 (0.013) |
| item 1: Full+, spectrum less fixed | -0.001 (0.013) |
| item 1: Square 3, spectrum less fixed | +0.006 (0.011) |
| item 1: Square 3 average, spectrum less fixed | +0.005 (0.011) |
| item 1: Square 3 from Full, spectrum less fixed | +0.004 (0.011) |
| Square 3 less Full, fixed | -0.007 (0.005) |
| Square 3 less Full+, fixed | -0.008 (0.005) |
| Square 3 less Full, auto | +0.001 (0.005) |
| Square 3 less Full+, auto | +0.000 (0.005) |
| Square 3 less Full, spectrum | -0.002 (0.004) |
| Square 3 less Full+, spectrum | -0.001 (0.004) |

### hourly short: harmonics kept (cycles from short to long)

| rule | cycle 1, mean number | cycle 2, mean number | cycle 3, mean number | signals | share of series with harmonic (0.2 or more) |
| --- | --- | --- | --- | --- | --- |
| fixed | 4.0 | 3.0 | 2.0 | 18.0 | 1: 1.00; 2: 1.00; 3: 1.00; 4: 1.00 / 1: 1.00; 2: 1.00; 3: 1.00 / 1: 1.00; 2: 1.00 |
| auto | 7.0 | 2.5 | 2.2 | 23.4 | 1: 1.00; 2: 0.82; 3: 1.00; 4: 0.72; 5: 0.90; 6: 0.72; 7: 0.53; 8: 0.33; 9: 0.38; 10: 0.30; 11: 0.30 / 1: 1.00; 2: 0.60; 3: 0.90 / 1: 1.00; 2: 0.50 |
| spectrum | 6.4 | 3.0 | 1.0 | 20.9 | 1: 1.00; 2: 1.00; 3: 1.00; 4: 0.97; 5: 1.00; 6: 0.97 / 1: 1.00; 2: 1.00; 3: 1.00 / 1: 0.85 |

### hourly short: spread of the forecasts, root mean square in units of the RMSSE

| between | arm | median | 90% point |
| --- | --- | --- | --- |
| other starts from the best | Square 3 [fixed] | 0.030 | 0.115 |
| the same, starts within 1% of the gain (0.78 of them) | Square 3 [fixed] | 0.029 | 0.125 |
| start from Full from the best of four (objective within 1% of the gain: 0.78, lower: 0.15) | Square 3 [fixed] | 0.041 | 0.129 |
| other starts from the best | Square 3 [auto] | 0.039 | 0.153 |
| the same, starts within 1% of the gain (0.77 of them) | Square 3 [auto] | 0.039 | 0.152 |
| start from Full from the best of four (objective within 1% of the gain: 0.82, lower: 0.15) | Square 3 [auto] | 0.040 | 0.140 |
| other starts from the best | Square 3 [spectrum] | 0.036 | 0.093 |
| the same, starts within 1% of the gain (0.72 of them) | Square 3 [spectrum] | 0.034 | 0.092 |
| start from Full from the best of four (objective within 1% of the gain: 0.72, lower: 0.12) | Square 3 [spectrum] | 0.035 | 0.125 |
| two sets of random starts | Square 3 | 0.019 | 0.135 |
| two sets of random starts | Square 3 average | 0.017 | 0.066 |
| first week of the sample left out | Basic | 0.009 | 0.018 |
| first week of the sample left out | Basic+ | 0.010 | 0.018 |
| first week of the sample left out | Full | 0.006 | 0.019 |
| first week of the sample left out | Full+ | 0.006 | 0.019 |
| first week of the sample left out | Square 3 | 0.022 | 0.064 |
| first week of the sample left out | Square 3 average | 0.022 | 0.058 |
| first week of the sample left out | Square 3 from Full | 0.037 | 0.141 |
| the same, nodes held, only head and level refitted | Square 3 | 0.006 | 0.017 |
| the same, nodes held, only head and level refitted | Square 3 average | 0.006 | 0.017 |
| the same, nodes held, only head and level refitted | Square 3 from Full | 0.006 | 0.017 |

### hourly short: mean RMSSE by group

| group | series | Basic | Full [fixed] | Square 3 [fixed] | Square 3 average [fixed] | Square 3 from Full [fixed] | Full [auto] | Square 3 [auto] | Full [spectrum] | Square 3 [spectrum] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| amp 0.06 | 4 | 1.095 | 0.751 | 0.744 | 0.750 | 0.752 | 0.758 | 0.762 | 0.737 | 0.748 |
| day-week 0.06 | 4 | 0.750 | 0.696 | 0.673 | 0.675 | 0.671 | 0.643 | 0.630 | 0.656 | 0.641 |
| day-year 0.06 | 4 | 1.129 | 0.782 | 0.771 | 0.777 | 0.773 | 0.772 | 0.749 | 0.845 | 0.837 |
| drift | 4 | 1.420 | 1.379 | 1.409 | 1.411 | 1.394 | 1.349 | 1.388 | 1.388 | 1.414 |
| mult | 4 | 0.744 | 0.751 | 0.740 | 0.742 | 0.741 | 0.735 | 0.745 | 0.737 | 0.745 |
| node 0.06 | 4 | 1.039 | 0.780 | 0.815 | 0.812 | 0.819 | 0.857 | 0.872 | 0.859 | 0.849 |
| none | 4 | 0.807 | 0.819 | 0.796 | 0.797 | 0.802 | 0.814 | 0.797 | 0.806 | 0.795 |
| shape 0.06 | 4 | 1.285 | 0.918 | 0.905 | 0.898 | 0.911 | 0.854 | 0.872 | 0.855 | 0.861 |
| warp | 4 | 0.767 | 0.791 | 0.767 | 0.769 | 0.770 | 0.786 | 0.769 | 0.776 | 0.770 |
| week-year 0.06 | 4 | 1.073 | 0.870 | 0.851 | 0.847 | 0.852 | 0.901 | 0.898 | 0.891 | 0.867 |

## daily short: 128 series; S = 2 clocks

### daily short: accuracy and size

| arm | mean RMSSE | median RMSSE | less Full [fixed] (standard error) | less Basic (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 0.572 | 0.560 | +0.073 (0.008) |  | 5 | 0 | 0.3 | 0.05 |
| Basic+ [fixed] | 0.533 | 0.519 | +0.034 (0.008) | -0.038 (0.004) | 10 | 0 | 0.3 |  |
| Full [fixed] | 0.499 | 0.519 |  | -0.073 (0.008) | 29 | 0 | 0.3 |  |
| Full+ [fixed] | 0.463 | 0.491 | -0.036 (0.004) | -0.109 (0.009) | 34 | 0 | 0.3 |  |
| Square 1 [fixed] | 0.476 | 0.493 | -0.024 (0.006) | -0.096 (0.008) | 11 | 9 | 0.3 | 0.00 |
| Square 2 [fixed] | 0.466 | 0.481 | -0.033 (0.005) | -0.105 (0.009) | 12 | 18 | 0.3 | 0.00 |
| Square 3 [fixed] | 0.467 | 0.480 | -0.032 (0.005) | -0.104 (0.009) | 13 | 27 | 0.4 | 0.00 |
| Square-auto [fixed] | 0.465 | 0.476 | -0.034 (0.005) | -0.107 (0.009) | 12 | 19 | 0.4 | 0.00 |
| Square 2 average [fixed] | 0.465 | 0.481 | -0.034 (0.005) | -0.107 (0.009) | 48 | 72 | 0.3 | 0.00 |
| Square 2 from Full [fixed] | 0.467 | 0.483 | -0.032 (0.005) | -0.105 (0.009) | 12 | 18 | 0.3 | 0.00 |
| Basic+ [auto] | 0.547 | 0.522 | +0.047 (0.009) | -0.025 (0.004) | 12 | 0 | 0.3 |  |
| Full [auto] | 0.522 | 0.533 | +0.023 (0.003) | -0.049 (0.008) | 40 | 0 | 0.3 |  |
| Full+ [auto] | 0.494 | 0.494 | -0.005 (0.005) | -0.078 (0.009) | 47 | 0 | 0.3 |  |
| Square 2 [auto] | 0.492 | 0.487 | -0.007 (0.005) | -0.079 (0.009) | 14 | 22 | 0.4 | 0.00 |
| Square 2 average [auto] | 0.490 | 0.485 | -0.010 (0.005) | -0.082 (0.009) | 56 | 88 | 0.4 | 0.01 |
| Square 2 from Full [auto] | 0.492 | 0.488 | -0.007 (0.006) | -0.080 (0.009) | 14 | 22 | 0.3 | 0.01 |
| Basic+ [spectrum] | 0.554 | 0.542 | +0.055 (0.008) | -0.018 (0.003) | 8 | 0 | 0.3 |  |
| Full [spectrum] | 0.514 | 0.517 | +0.015 (0.003) | -0.058 (0.007) | 17 | 0 | 0.3 |  |
| Full+ [spectrum] | 0.497 | 0.511 | -0.003 (0.004) | -0.075 (0.008) | 20 | 0 | 0.3 |  |
| Square 2 [spectrum] | 0.471 | 0.493 | -0.029 (0.004) | -0.101 (0.008) | 10 | 14 | 0.3 | 0.01 |
| Square 2 average [spectrum] | 0.471 | 0.487 | -0.028 (0.004) | -0.101 (0.008) | 40 | 55 | 0.3 | 0.03 |
| Square 2 from Full [spectrum] | 0.475 | 0.494 | -0.025 (0.005) | -0.097 (0.008) | 10 | 14 | 0.3 | 0.00 |

### daily short: paired differences (standard error)

| difference | mean RMSSE |
| --- | --- |
| item 3: average less the best of four starts | -0.001 (0.001) |
| item 3: start from Full less best of four | +0.001 (0.001) |
| item 3: start from Full less the average | +0.002 (0.001) |
| item 2: one node fewer less S nodes | +0.009 (0.003) |
| item 2: one node more less S nodes | +0.001 (0.001) |
| item 2: rolling origins (0 to 3 nodes) less S nodes | -0.001 (0.001) |
| item 1: Basic+, auto less fixed | +0.013 (0.002) |
| item 1: Full, auto less fixed | +0.023 (0.003) |
| item 1: Full+, auto less fixed | +0.031 (0.004) |
| item 1: Square 2, auto less fixed | +0.026 (0.004) |
| item 1: Square 2 average, auto less fixed | +0.025 (0.003) |
| item 1: Square 2 from Full, auto less fixed | +0.025 (0.003) |
| item 1: Basic+, spectrum less fixed | +0.021 (0.002) |
| item 1: Full, spectrum less fixed | +0.015 (0.003) |
| item 1: Full+, spectrum less fixed | +0.034 (0.004) |
| item 1: Square 2, spectrum less fixed | +0.004 (0.003) |
| item 1: Square 2 average, spectrum less fixed | +0.006 (0.003) |
| item 1: Square 2 from Full, spectrum less fixed | +0.007 (0.003) |
| Square 2 less Full, fixed | -0.033 (0.005) |
| Square 2 less Full+, fixed | +0.004 (0.002) |
| Square 2 less Full, auto | -0.030 (0.005) |
| Square 2 less Full+, auto | -0.002 (0.003) |
| Square 2 less Full, spectrum | -0.044 (0.004) |
| Square 2 less Full+, spectrum | -0.026 (0.003) |

### daily short: harmonics kept (cycles from short to long)

| rule | cycle 1, mean number | cycle 2, mean number | signals | share of series with harmonic (0.2 or more) |
| --- | --- | --- | --- | --- |
| fixed | 3.0 | 2.0 | 10.0 | 1: 1.00; 2: 1.00; 3: 1.00 / 1: 1.00; 2: 1.00 |
| auto | 2.4 | 3.6 | 12.0 | 1: 1.00; 2: 0.73; 3: 0.69 / 1: 1.00; 2: 0.84; 3: 0.25; 4: 0.34; 5: 0.24; 7: 0.20 |
| spectrum | 3.0 | 1.0 | 7.9 | 1: 1.00; 2: 0.99; 3: 0.97 / 1: 0.98 |

### daily short: spread of the forecasts, root mean square in units of the RMSSE

| between | arm | median | 90% point |
| --- | --- | --- | --- |
| other starts from the best | Square 2 [fixed] | 0.020 | 0.082 |
| the same, starts within 1% of the gain (0.78 of them) | Square 2 [fixed] | 0.016 | 0.062 |
| start from Full from the best of four (objective within 1% of the gain: 0.81, lower: 0.12) | Square 2 [fixed] | 0.022 | 0.089 |
| other starts from the best | Square 2 [auto] | 0.031 | 0.120 |
| the same, starts within 1% of the gain (0.72 of them) | Square 2 [auto] | 0.021 | 0.074 |
| start from Full from the best of four (objective within 1% of the gain: 0.74, lower: 0.05) | Square 2 [auto] | 0.025 | 0.115 |
| other starts from the best | Square 2 [spectrum] | 0.018 | 0.076 |
| the same, starts within 1% of the gain (0.88 of them) | Square 2 [spectrum] | 0.016 | 0.051 |
| start from Full from the best of four (objective within 1% of the gain: 0.90, lower: 0.13) | Square 2 [spectrum] | 0.023 | 0.076 |
| two sets of random starts | Square 2 | 0.000 | 0.022 |
| two sets of random starts | Square 2 average | 0.009 | 0.028 |
| first week of the sample left out | Basic | 0.006 | 0.008 |
| first week of the sample left out | Basic+ | 0.006 | 0.008 |
| first week of the sample left out | Full | 0.005 | 0.008 |
| first week of the sample left out | Full+ | 0.004 | 0.006 |
| first week of the sample left out | Square 2 | 0.015 | 0.048 |
| first week of the sample left out | Square 2 average | 0.014 | 0.035 |
| first week of the sample left out | Square 2 from Full | 0.017 | 0.059 |
| the same, nodes held, only head and level refitted | Square 2 | 0.005 | 0.008 |
| the same, nodes held, only head and level refitted | Square 2 average | 0.005 | 0.008 |
| the same, nodes held, only head and level refitted | Square 2 from Full | 0.005 | 0.009 |

### daily short: mean RMSSE by group

| group | series | Basic | Full [fixed] | Square 2 [fixed] | Square 2 average [fixed] | Square 2 from Full [fixed] | Full [auto] | Square 2 [auto] | Full [spectrum] | Square 2 [spectrum] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| amp 0.06 | 16 | 0.674 | 0.510 | 0.451 | 0.453 | 0.452 | 0.539 | 0.508 | 0.523 | 0.459 |
| drift | 16 | 0.630 | 0.623 | 0.608 | 0.606 | 0.610 | 0.660 | 0.632 | 0.624 | 0.595 |
| mult | 16 | 0.439 | 0.431 | 0.418 | 0.416 | 0.417 | 0.439 | 0.425 | 0.437 | 0.412 |
| node 0.06 | 16 | 0.638 | 0.493 | 0.489 | 0.489 | 0.496 | 0.512 | 0.511 | 0.526 | 0.486 |
| none | 16 | 0.508 | 0.509 | 0.469 | 0.467 | 0.468 | 0.523 | 0.477 | 0.510 | 0.466 |
| shape 0.06 | 16 | 0.585 | 0.476 | 0.417 | 0.416 | 0.419 | 0.510 | 0.470 | 0.498 | 0.438 |
| warp | 16 | 0.468 | 0.461 | 0.432 | 0.431 | 0.432 | 0.478 | 0.440 | 0.468 | 0.429 |
| week-year 0.06 | 16 | 0.633 | 0.491 | 0.447 | 0.442 | 0.445 | 0.517 | 0.478 | 0.527 | 0.479 |

## four: 28 series; S = 4 clocks

### four: accuracy and size

| arm | mean RMSSE | median RMSSE | less Full [fixed] (standard error) | less Basic (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 1.247 | 1.087 | +0.411 (0.109) |  | 29 | 0 | 176.3 | 0.14 |
| Basic+ [fixed] | 1.247 | 1.083 | +0.411 (0.110) | -0.000 (0.002) | 35 | 0 | 176.3 |  |
| Full [fixed] | 0.836 | 0.658 |  | -0.411 (0.109) | 205 | 0 | 176.6 |  |
| Full+ [fixed] | 0.834 | 0.646 | -0.002 (0.002) | -0.413 (0.109) | 211 | 0 | 176.6 |  |
| Square 1 [fixed] | 0.897 | 0.732 | +0.062 (0.032) | -0.349 (0.108) | 36 | 21 | 180.0 | 0.00 |
| Square 2 [fixed] | 0.848 | 0.695 | +0.013 (0.015) | -0.398 (0.108) | 37 | 42 | 189.1 | 0.00 |
| Square 3 [fixed] | 0.834 | 0.665 | -0.002 (0.011) | -0.413 (0.108) | 38 | 63 | 204.5 | 0.00 |
| Square 4 [fixed] | 0.819 | 0.643 | -0.017 (0.004) | -0.428 (0.108) | 39 | 84 | 226.3 | 0.00 |
| Square 5 [fixed] | 0.826 | 0.644 | -0.010 (0.004) | -0.421 (0.109) | 40 | 105 | 252.1 | 0.04 |
| Square-auto [fixed] | 0.836 | 0.665 | +0.000 (0.011) | -0.411 (0.109) | 38 | 51 | 205.1 | 0.00 |
| Square 4 average [fixed] | 0.818 | 0.640 | -0.018 (0.004) | -0.429 (0.108) | 157 | 336 | 226.3 | 0.00 |
| Square 4 from Full [fixed] | 0.819 | 0.639 | -0.017 (0.004) | -0.428 (0.109) | 39 | 84 | 183.3 | 0.00 |
| Basic+ [auto] | 1.246 | 1.088 | +0.410 (0.109) | -0.001 (0.001) | 32 | 0 | 176.5 |  |
| Full [auto] | 0.897 | 0.654 | +0.062 (0.047) | -0.350 (0.073) | 233 | 0 | 176.9 |  |
| Full+ [auto] | 0.896 | 0.647 | +0.060 (0.047) | -0.351 (0.073) | 237 | 0 | 176.9 |  |
| Square 4 [auto] | 0.884 | 0.639 | +0.049 (0.047) | -0.362 (0.072) | 36 | 96 | 260.1 | 0.04 |
| Square 4 average [auto] | 0.884 | 0.639 | +0.048 (0.047) | -0.363 (0.072) | 146 | 383 | 260.1 | 0.04 |
| Square 4 from Full [auto] | 0.887 | 0.639 | +0.051 (0.047) | -0.360 (0.072) | 36 | 96 | 188.5 | 0.04 |
| Basic+ [spectrum] | 1.246 | 1.084 | +0.411 (0.110) | -0.001 (0.002) | 35 | 0 | 176.4 |  |
| Full [spectrum] | 0.821 | 0.644 | -0.014 (0.018) | -0.426 (0.108) | 248 | 0 | 176.8 |  |
| Full+ [spectrum] | 0.820 | 0.639 | -0.016 (0.017) | -0.427 (0.107) | 254 | 0 | 176.8 |  |
| Square 4 [spectrum] | 0.814 | 0.624 | -0.021 (0.017) | -0.432 (0.107) | 39 | 98 | 249.8 | 0.04 |
| Square 4 average [spectrum] | 0.815 | 0.635 | -0.020 (0.018) | -0.431 (0.107) | 156 | 391 | 249.8 | 0.04 |
| Square 4 from Full [spectrum] | 0.814 | 0.626 | -0.022 (0.017) | -0.433 (0.107) | 39 | 98 | 186.9 | 0.00 |

### four: paired differences (standard error)

| difference | mean RMSSE |
| --- | --- |
| item 3: average less the best of four starts | -0.001 (0.002) |
| item 3: start from Full less best of four | +0.000 (0.003) |
| item 3: start from Full less the average | +0.001 (0.002) |
| item 2: one node fewer less S nodes | +0.015 (0.010) |
| item 2: one node more less S nodes | +0.007 (0.003) |
| item 2: rolling origins (0 to 3 nodes) less S nodes | +0.017 (0.010) |
| item 1: Basic+, auto less fixed | -0.001 (0.001) |
| item 1: Full, auto less fixed | +0.062 (0.047) |
| item 1: Full+, auto less fixed | +0.062 (0.046) |
| item 1: Square 4, auto less fixed | +0.066 (0.046) |
| item 1: Square 4 average, auto less fixed | +0.066 (0.046) |
| item 1: Square 4 from Full, auto less fixed | +0.068 (0.046) |
| item 1: Basic+, spectrum less fixed | -0.000 (0.000) |
| item 1: Full, spectrum less fixed | -0.014 (0.018) |
| item 1: Full+, spectrum less fixed | -0.014 (0.017) |
| item 1: Square 4, spectrum less fixed | -0.004 (0.018) |
| item 1: Square 4 average, spectrum less fixed | -0.002 (0.019) |
| item 1: Square 4 from Full, spectrum less fixed | -0.005 (0.018) |
| Square 4 less Full, fixed | -0.017 (0.004) |
| Square 4 less Full+, fixed | -0.015 (0.004) |
| Square 4 less Full, auto | -0.013 (0.004) |
| Square 4 less Full+, auto | -0.011 (0.003) |
| Square 4 less Full, spectrum | -0.007 (0.004) |
| Square 4 less Full+, spectrum | -0.005 (0.004) |

### four: harmonics kept (cycles from short to long)

| rule | cycle 1, mean number | cycle 2, mean number | cycle 3, mean number | cycle 4, mean number | signals | share of series with harmonic (0.2 or more) |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 4.0 | 3.0 | 2.0 | 2.0 | 22.0 | 1: 1.00; 2: 1.00; 3: 1.00; 4: 1.00 / 1: 1.00; 2: 1.00; 3: 1.00 / 1: 1.00; 2: 1.00 / 1: 1.00; 2: 1.00 |
| auto | 6.4 | 2.6 | 1.6 | 2.0 | 24.9 | 1: 1.00; 2: 0.75; 3: 1.00; 4: 0.82; 5: 0.93; 6: 0.86; 7: 0.29; 8: 0.29 / 1: 1.00; 2: 0.68; 3: 0.89 / 1: 1.00; 2: 0.57 / 1: 1.00; 2: 0.57 |
| spectrum | 6.0 | 3.0 | 2.0 | 1.7 | 25.4 | 1: 1.00; 2: 1.00; 3: 1.00; 4: 1.00; 5: 1.00; 6: 1.00 / 1: 1.00; 2: 1.00; 3: 1.00 / 1: 1.00; 2: 1.00 / 1: 0.93; 2: 0.79 |

### four: spread of the forecasts, root mean square in units of the RMSSE

| between | arm | median | 90% point |
| --- | --- | --- | --- |
| other starts from the best | Square 4 [fixed] | 0.030 | 0.157 |
| the same, starts within 1% of the gain (0.92 of them) | Square 4 [fixed] | 0.033 | 0.163 |
| start from Full from the best of four (objective within 1% of the gain: 0.96, lower: 0.21) | Square 4 [fixed] | 0.037 | 0.164 |
| other starts from the best | Square 4 [auto] | 0.048 | 0.138 |
| the same, starts within 1% of the gain (0.89 of them) | Square 4 [auto] | 0.053 | 0.139 |
| start from Full from the best of four (objective within 1% of the gain: 0.93, lower: 0.07) | Square 4 [auto] | 0.052 | 0.170 |
| other starts from the best | Square 4 [spectrum] | 0.040 | 0.210 |
| the same, starts within 1% of the gain (0.90 of them) | Square 4 [spectrum] | 0.040 | 0.223 |
| start from Full from the best of four (objective within 1% of the gain: 0.96, lower: 0.14) | Square 4 [spectrum] | 0.046 | 0.173 |
| two sets of random starts | Square 4 | 0.011 | 0.087 |
| two sets of random starts | Square 4 average | 0.023 | 0.080 |
| first week of the sample left out | Basic | 0.009 | 0.023 |
| first week of the sample left out | Basic+ | 0.012 | 0.028 |
| first week of the sample left out | Full | 0.016 | 0.067 |
| first week of the sample left out | Full+ | 0.018 | 0.070 |
| first week of the sample left out | Square 4 | 0.013 | 0.064 |
| first week of the sample left out | Square 4 average | 0.012 | 0.068 |
| first week of the sample left out | Square 4 from Full | 0.029 | 0.122 |
| the same, nodes held, only head and level refitted | Square 4 | 0.006 | 0.020 |
| the same, nodes held, only head and level refitted | Square 4 average | 0.006 | 0.020 |
| the same, nodes held, only head and level refitted | Square 4 from Full | 0.007 | 0.020 |

### four: mean RMSSE by group

| group | series | Basic | Full [fixed] | Square 4 [fixed] | Square 4 average [fixed] | Square 4 from Full [fixed] | Full [auto] | Square 4 [auto] | Full [spectrum] | Square 4 [spectrum] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| day-month 0.06 | 4 | 0.976 | 0.847 | 0.817 | 0.816 | 0.817 | 0.822 | 0.807 | 0.830 | 0.803 |
| day-month 0.2 | 4 | 1.893 | 0.921 | 0.922 | 0.913 | 0.914 | 1.185 | 1.186 | 0.916 | 0.932 |
| day-year 0.06 | 4 | 1.064 | 0.779 | 0.753 | 0.752 | 0.761 | 0.797 | 0.780 | 0.816 | 0.802 |
| day-year 0.2 | 4 | 1.582 | 0.926 | 0.911 | 0.910 | 0.904 | 0.968 | 0.964 | 0.870 | 0.863 |
| none | 4 | 0.804 | 0.810 | 0.784 | 0.782 | 0.781 | 0.818 | 0.795 | 0.809 | 0.792 |
| three pairs 0.06 | 4 | 1.010 | 0.728 | 0.713 | 0.716 | 0.716 | 0.735 | 0.710 | 0.726 | 0.735 |
| three pairs 0.2 | 4 | 1.398 | 0.837 | 0.831 | 0.835 | 0.839 | 0.957 | 0.949 | 0.782 | 0.774 |

## Two shapes

### hourly shapes, one shape, share 0.06: 20 series, S = 3

| arm | mean RMSSE | median RMSSE | less Full [fixed] (standard error) | less Full+ [fixed] (standard error) | less Square 3 [fixed] (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 1.064 | 0.824 | +0.298 (0.038) | +0.296 (0.039) | +0.301 (0.039) | 31 | 0 | 60.5 | 0.00 |
| Basic+ [fixed] | 1.064 | 0.824 | +0.299 (0.038) | +0.297 (0.038) | +0.302 (0.038) | 36 | 0 | 60.5 |  |
| Full [fixed] | 0.765 | 0.572 |  | -0.002 (0.002) | +0.003 (0.008) | 135 | 0 | 60.8 |  |
| Full+ [fixed] | 0.767 | 0.570 | +0.002 (0.002) |  | +0.005 (0.008) | 140 | 0 | 60.8 |  |
| Square 1 [fixed] | 0.814 | 0.649 | +0.048 (0.023) | +0.047 (0.023) | +0.052 (0.022) | 37 | 17 | 62.9 | 0.00 |
| Square 2 [fixed] | 0.775 | 0.569 | +0.009 (0.010) | +0.007 (0.010) | +0.012 (0.006) | 38 | 34 | 71.3 | 0.00 |
| Square 3 [fixed] | 0.762 | 0.566 | -0.003 (0.008) | -0.005 (0.008) |  | 39 | 51 | 87.0 | 0.00 |
| Square 4 [fixed] | 0.764 | 0.568 | -0.002 (0.005) | -0.003 (0.005) | +0.001 (0.006) | 40 | 68 | 118.8 | 0.05 |
| Square 5 [fixed] | 0.764 | 0.565 | -0.001 (0.004) | -0.003 (0.004) | +0.002 (0.007) | 41 | 85 | 164.3 | 0.05 |
| Square 3 average [fixed] | 0.762 | 0.567 | -0.003 (0.008) | -0.005 (0.008) | -0.000 (0.002) | 157 | 204 | 87.0 | 0.00 |
| Square 3 from Full [fixed] | 0.765 | 0.566 | -0.000 (0.006) | -0.002 (0.005) | +0.003 (0.003) | 39 | 51 | 67.1 | 0.00 |
| Square 4 from Full [fixed] | 0.764 | 0.567 | -0.001 (0.003) | -0.003 (0.004) | +0.002 (0.006) | 40 | 68 | 71.5 | 0.10 |
| Square 5 from Full [fixed] | 0.764 | 0.564 | -0.002 (0.004) | -0.003 (0.003) | +0.001 (0.006) | 41 | 85 | 73.2 | 0.10 |

### hourly shapes, two shapes, share 0.06: 20 series, S = 3

| arm | mean RMSSE | median RMSSE | less Full [fixed] (standard error) | less Full+ [fixed] (standard error) | less Square 3 [fixed] (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 1.094 | 0.835 | +0.302 (0.043) | +0.301 (0.045) | +0.302 (0.044) | 31 | 0 | 53.6 | 0.00 |
| Basic+ [fixed] | 1.090 | 0.832 | +0.299 (0.040) | +0.298 (0.041) | +0.298 (0.041) | 37 | 0 | 53.6 |  |
| Full [fixed] | 0.791 | 0.628 |  | -0.001 (0.003) | -0.001 (0.009) | 135 | 0 | 53.9 |  |
| Full+ [fixed] | 0.793 | 0.627 | +0.001 (0.003) |  | +0.000 (0.010) | 141 | 0 | 53.9 |  |
| Square 1 [fixed] | 1.008 | 0.785 | +0.217 (0.038) | +0.216 (0.040) | +0.216 (0.039) | 38 | 17 | 61.4 | 0.05 |
| Square 2 [fixed] | 0.799 | 0.623 | +0.007 (0.012) | +0.006 (0.012) | +0.007 (0.007) | 39 | 34 | 67.6 | 0.00 |
| Square 3 [fixed] | 0.792 | 0.624 | +0.001 (0.009) | -0.000 (0.010) |  | 40 | 51 | 88.2 | 0.00 |
| Square 4 [fixed] | 0.785 | 0.627 | -0.006 (0.007) | -0.007 (0.008) | -0.007 (0.005) | 41 | 68 | 111.7 | 0.00 |
| Square 5 [fixed] | 0.786 | 0.627 | -0.005 (0.005) | -0.006 (0.006) | -0.006 (0.008) | 42 | 85 | 149.9 | 0.05 |
| Square 3 average [fixed] | 0.791 | 0.619 | -0.000 (0.010) | -0.002 (0.010) | -0.001 (0.003) | 161 | 204 | 88.2 | 0.15 |
| Square 3 from Full [fixed] | 0.788 | 0.624 | -0.003 (0.009) | -0.004 (0.010) | -0.004 (0.004) | 40 | 51 | 60.0 | 0.05 |
| Square 4 from Full [fixed] | 0.791 | 0.641 | -0.001 (0.010) | -0.002 (0.010) | -0.002 (0.005) | 41 | 68 | 64.5 | 0.05 |
| Square 5 from Full [fixed] | 0.782 | 0.625 | -0.009 (0.006) | -0.010 (0.006) | -0.010 (0.007) | 42 | 85 | 69.2 | 0.10 |

### hourly shapes, one shape, share 0.2: 20 series, S = 3

| arm | mean RMSSE | median RMSSE | less Full [fixed] (standard error) | less Full+ [fixed] (standard error) | less Square 3 [fixed] (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 1.350 | 1.240 | +0.514 (0.065) | +0.524 (0.066) | +0.523 (0.065) | 26 | 0 | 56.7 | 0.15 |
| Basic+ [fixed] | 1.375 | 1.241 | +0.539 (0.070) | +0.549 (0.069) | +0.548 (0.069) | 32 | 0 | 56.7 |  |
| Full [fixed] | 0.835 | 0.680 |  | +0.010 (0.008) | +0.009 (0.012) | 130 | 0 | 56.9 |  |
| Full+ [fixed] | 0.826 | 0.681 | -0.010 (0.008) |  | -0.001 (0.006) | 136 | 0 | 56.9 |  |
| Square 1 [fixed] | 0.881 | 0.692 | +0.046 (0.019) | +0.055 (0.021) | +0.055 (0.021) | 34 | 17 | 59.4 | 0.00 |
| Square 2 [fixed] | 0.846 | 0.694 | +0.010 (0.016) | +0.020 (0.014) | +0.019 (0.012) | 34 | 34 | 69.0 | 0.00 |
| Square 3 [fixed] | 0.826 | 0.678 | -0.009 (0.012) | +0.001 (0.006) |  | 36 | 51 | 88.6 | 0.00 |
| Square 4 [fixed] | 0.837 | 0.682 | +0.001 (0.011) | +0.011 (0.009) | +0.010 (0.009) | 36 | 68 | 122.7 | 0.05 |
| Square 5 [fixed] | 0.812 | 0.677 | -0.024 (0.010) | -0.014 (0.007) | -0.015 (0.009) | 38 | 85 | 173.7 | 0.15 |
| Square 3 average [fixed] | 0.832 | 0.680 | -0.004 (0.014) | +0.006 (0.011) | +0.005 (0.007) | 142 | 204 | 88.6 | 0.05 |
| Square 3 from Full [fixed] | 0.853 | 0.681 | +0.018 (0.022) | +0.027 (0.018) | +0.027 (0.016) | 36 | 51 | 63.4 | 0.00 |
| Square 4 from Full [fixed] | 0.822 | 0.678 | -0.014 (0.012) | -0.004 (0.006) | -0.005 (0.004) | 36 | 68 | 67.3 | 0.10 |
| Square 5 from Full [fixed] | 0.823 | 0.679 | -0.013 (0.010) | -0.003 (0.009) | -0.004 (0.010) | 38 | 85 | 73.7 | 0.15 |

### hourly shapes, two shapes, share 0.2: 20 series, S = 3

| arm | mean RMSSE | median RMSSE | less Full [fixed] (standard error) | less Full+ [fixed] (standard error) | less Square 3 [fixed] (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 1.387 | 1.286 | +0.559 (0.065) | +0.569 (0.065) | +0.534 (0.066) | 27 | 0 | 64.1 | 0.10 |
| Basic+ [fixed] | 1.386 | 1.292 | +0.558 (0.062) | +0.568 (0.062) | +0.533 (0.062) | 34 | 0 | 64.1 |  |
| Full [fixed] | 0.828 | 0.696 |  | +0.010 (0.009) | -0.025 (0.020) | 131 | 0 | 64.3 |  |
| Full+ [fixed] | 0.818 | 0.695 | -0.010 (0.009) |  | -0.035 (0.017) | 138 | 0 | 64.3 |  |
| Square 1 [fixed] | 1.172 | 1.035 | +0.345 (0.050) | +0.354 (0.050) | +0.319 (0.052) | 35 | 17 | 72.8 | 0.00 |
| Square 2 [fixed] | 0.868 | 0.724 | +0.041 (0.018) | +0.051 (0.018) | +0.016 (0.016) | 36 | 34 | 78.4 | 0.00 |
| Square 3 [fixed] | 0.853 | 0.679 | +0.025 (0.020) | +0.035 (0.017) |  | 37 | 51 | 94.8 | 0.05 |
| Square 4 [fixed] | 0.821 | 0.676 | -0.007 (0.010) | +0.003 (0.005) | -0.032 (0.016) | 38 | 68 | 125.0 | 0.10 |
| Square 5 [fixed] | 0.810 | 0.674 | -0.017 (0.014) | -0.007 (0.007) | -0.042 (0.018) | 39 | 85 | 169.1 | 0.15 |
| Square 3 average [fixed] | 0.826 | 0.678 | -0.002 (0.010) | +0.008 (0.006) | -0.027 (0.014) | 149 | 204 | 94.8 | 0.15 |
| Square 3 from Full [fixed] | 0.825 | 0.675 | -0.003 (0.009) | +0.007 (0.006) | -0.028 (0.016) | 37 | 51 | 70.0 | 0.05 |
| Square 4 from Full [fixed] | 0.833 | 0.689 | +0.005 (0.010) | +0.015 (0.011) | -0.020 (0.016) | 38 | 68 | 74.6 | 0.00 |
| Square 5 from Full [fixed] | 0.817 | 0.675 | -0.011 (0.015) | -0.001 (0.007) | -0.036 (0.015) | 39 | 85 | 78.9 | 0.05 |

### daily shapes, one shape, share 0.06: 128 series, S = 2

| arm | mean RMSSE | median RMSSE | less Full [fixed] (standard error) | less Full+ [fixed] (standard error) | less Square 2 [fixed] (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 0.609 | 0.574 | +0.136 (0.006) | +0.187 (0.007) | +0.191 (0.007) | 5 | 0 | 0.3 | 0.03 |
| Basic+ [fixed] | 0.566 | 0.525 | +0.093 (0.007) | +0.144 (0.006) | +0.148 (0.006) | 10 | 0 | 0.3 |  |
| Full [fixed] | 0.473 | 0.462 |  | +0.051 (0.005) | +0.055 (0.005) | 29 | 0 | 0.3 |  |
| Full+ [fixed] | 0.422 | 0.400 | -0.051 (0.005) |  | +0.004 (0.002) | 34 | 0 | 0.3 |  |
| Square 1 [fixed] | 0.419 | 0.387 | -0.054 (0.005) | -0.003 (0.002) | +0.001 (0.001) | 11 | 9 | 0.3 | 0.00 |
| Square 2 [fixed] | 0.418 | 0.388 | -0.055 (0.005) | -0.004 (0.002) |  | 12 | 18 | 0.4 | 0.00 |
| Square 3 [fixed] | 0.418 | 0.388 | -0.055 (0.005) | -0.004 (0.002) | +0.001 (0.001) | 13 | 27 | 0.6 | 0.00 |
| Square 4 [fixed] | 0.419 | 0.388 | -0.054 (0.005) | -0.003 (0.002) | +0.001 (0.001) | 14 | 36 | 0.7 | 0.01 |
| Square 2 average [fixed] | 0.418 | 0.387 | -0.055 (0.005) | -0.004 (0.002) | -0.000 (0.001) | 48 | 72 | 0.4 | 0.04 |
| Square 2 from Full [fixed] | 0.421 | 0.387 | -0.052 (0.005) | -0.001 (0.001) | +0.004 (0.002) | 12 | 18 | 0.3 | 0.01 |
| Square 3 from Full [fixed] | 0.422 | 0.392 | -0.051 (0.005) | +0.000 (0.001) | +0.004 (0.002) | 13 | 27 | 0.3 | 0.01 |
| Square 4 from Full [fixed] | 0.423 | 0.400 | -0.050 (0.005) | +0.001 (0.001) | +0.005 (0.002) | 14 | 36 | 0.3 | 0.01 |

### daily shapes, two shapes, share 0.06: 128 series, S = 2

| arm | mean RMSSE | median RMSSE | less Full [fixed] (standard error) | less Full+ [fixed] (standard error) | less Square 2 [fixed] (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 0.594 | 0.568 | +0.128 (0.005) | +0.182 (0.007) | +0.187 (0.007) | 4 | 0 | 0.3 | 0.03 |
| Basic+ [fixed] | 0.548 | 0.505 | +0.082 (0.006) | +0.136 (0.006) | +0.141 (0.006) | 10 | 0 | 0.3 |  |
| Full [fixed] | 0.467 | 0.448 |  | +0.054 (0.005) | +0.060 (0.005) | 28 | 0 | 0.3 |  |
| Full+ [fixed] | 0.413 | 0.423 | -0.054 (0.005) |  | +0.005 (0.002) | 34 | 0 | 0.3 |  |
| Square 1 [fixed] | 0.480 | 0.440 | +0.013 (0.004) | +0.067 (0.004) | +0.073 (0.003) | 11 | 9 | 0.4 | 0.17 |
| Square 2 [fixed] | 0.407 | 0.376 | -0.060 (0.005) | -0.005 (0.002) |  | 12 | 18 | 0.5 | 0.01 |
| Square 3 [fixed] | 0.407 | 0.381 | -0.060 (0.005) | -0.005 (0.002) | -0.000 (0.001) | 13 | 27 | 0.7 | 0.01 |
| Square 4 [fixed] | 0.407 | 0.381 | -0.060 (0.005) | -0.005 (0.003) | -0.000 (0.001) | 14 | 36 | 0.9 | 0.02 |
| Square 2 average [fixed] | 0.406 | 0.380 | -0.061 (0.005) | -0.006 (0.002) | -0.001 (0.001) | 48 | 72 | 0.5 | 0.02 |
| Square 2 from Full [fixed] | 0.410 | 0.406 | -0.056 (0.005) | -0.002 (0.002) | +0.003 (0.001) | 12 | 18 | 0.3 | 0.02 |
| Square 3 from Full [fixed] | 0.412 | 0.413 | -0.054 (0.005) | -0.000 (0.001) | +0.005 (0.002) | 13 | 27 | 0.3 | 0.02 |
| Square 4 from Full [fixed] | 0.412 | 0.418 | -0.054 (0.005) | -0.000 (0.001) | +0.005 (0.002) | 14 | 36 | 0.3 | 0.02 |

### daily shapes, one shape, share 0.2: 128 series, S = 2

| arm | mean RMSSE | median RMSSE | less Full [fixed] (standard error) | less Full+ [fixed] (standard error) | less Square 2 [fixed] (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 0.731 | 0.683 | +0.289 (0.013) | +0.355 (0.013) | +0.361 (0.012) | 5 | 0 | 0.3 | 0.05 |
| Basic+ [fixed] | 0.699 | 0.640 | +0.257 (0.013) | +0.323 (0.012) | +0.329 (0.012) | 10 | 0 | 0.3 |  |
| Full [fixed] | 0.442 | 0.433 |  | +0.066 (0.011) | +0.072 (0.011) | 29 | 0 | 0.3 |  |
| Full+ [fixed] | 0.376 | 0.398 | -0.066 (0.011) |  | +0.006 (0.002) | 34 | 0 | 0.3 |  |
| Square 1 [fixed] | 0.381 | 0.395 | -0.062 (0.010) | +0.004 (0.003) | +0.010 (0.004) | 11 | 9 | 0.3 | 0.01 |
| Square 2 [fixed] | 0.370 | 0.365 | -0.072 (0.011) | -0.006 (0.002) |  | 12 | 18 | 0.5 | 0.02 |
| Square 3 [fixed] | 0.370 | 0.363 | -0.072 (0.011) | -0.006 (0.002) | -0.000 (0.001) | 13 | 27 | 0.7 | 0.03 |
| Square 4 [fixed] | 0.370 | 0.363 | -0.072 (0.011) | -0.006 (0.002) | -0.000 (0.001) | 14 | 36 | 0.8 | 0.02 |
| Square 2 average [fixed] | 0.372 | 0.363 | -0.070 (0.011) | -0.004 (0.002) | +0.002 (0.001) | 48 | 72 | 0.5 | 0.05 |
| Square 2 from Full [fixed] | 0.373 | 0.384 | -0.070 (0.011) | -0.004 (0.002) | +0.002 (0.001) | 12 | 18 | 0.3 | 0.00 |
| Square 3 from Full [fixed] | 0.373 | 0.386 | -0.069 (0.011) | -0.003 (0.002) | +0.003 (0.001) | 13 | 27 | 0.4 | 0.02 |
| Square 4 from Full [fixed] | 0.373 | 0.369 | -0.070 (0.011) | -0.004 (0.002) | +0.002 (0.001) | 14 | 36 | 0.3 | 0.02 |

### daily shapes, two shapes, share 0.2: 128 series, S = 2

| arm | mean RMSSE | median RMSSE | less Full [fixed] (standard error) | less Full+ [fixed] (standard error) | less Square 2 [fixed] (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 0.667 | 0.645 | +0.254 (0.008) | +0.309 (0.010) | +0.317 (0.010) | 4 | 0 | 0.3 | 0.04 |
| Basic+ [fixed] | 0.632 | 0.608 | +0.219 (0.008) | +0.274 (0.009) | +0.282 (0.009) | 10 | 0 | 0.3 |  |
| Full [fixed] | 0.413 | 0.403 |  | +0.055 (0.005) | +0.063 (0.005) | 28 | 0 | 0.3 |  |
| Full+ [fixed] | 0.358 | 0.394 | -0.055 (0.005) |  | +0.008 (0.002) | 34 | 0 | 0.3 |  |
| Square 1 [fixed] | 0.502 | 0.482 | +0.089 (0.006) | +0.144 (0.007) | +0.152 (0.006) | 11 | 9 | 0.5 | 0.27 |
| Square 2 [fixed] | 0.350 | 0.354 | -0.063 (0.005) | -0.008 (0.002) |  | 12 | 18 | 0.6 | 0.02 |
| Square 3 [fixed] | 0.348 | 0.344 | -0.065 (0.005) | -0.010 (0.002) | -0.003 (0.001) | 13 | 27 | 0.9 | 0.02 |
| Square 4 [fixed] | 0.348 | 0.344 | -0.065 (0.005) | -0.010 (0.002) | -0.002 (0.001) | 14 | 36 | 1.0 | 0.01 |
| Square 2 average [fixed] | 0.350 | 0.341 | -0.063 (0.005) | -0.008 (0.002) | -0.001 (0.000) | 48 | 72 | 0.6 | 0.07 |
| Square 2 from Full [fixed] | 0.366 | 0.409 | -0.047 (0.005) | +0.008 (0.003) | +0.015 (0.004) | 12 | 18 | 0.3 | 0.02 |
| Square 3 from Full [fixed] | 0.353 | 0.365 | -0.059 (0.005) | -0.005 (0.001) | +0.003 (0.002) | 13 | 27 | 0.3 | 0.02 |
| Square 4 from Full [fixed] | 0.355 | 0.368 | -0.058 (0.005) | -0.003 (0.001) | +0.004 (0.002) | 14 | 36 | 0.3 | 0.00 |

### Full's fitted cross-cycle table: median singular values as shares of the largest (they come in near pairs)

| data | family | share | rule | series | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | above 0.1 (at most 12 counted) | that hold 95% of the squares |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hourly shapes | one shape | 0.06 | fixed | 20 | 1.00 | 0.99 | 0.71 | 0.64 | 0.49 | 0.47 | 0.35 | 0.33 | 12 | 9 |
| hourly shapes | two shapes | 0.06 | fixed | 20 | 1.00 | 0.99 | 0.79 | 0.74 | 0.49 | 0.48 | 0.38 | 0.37 | 12 | 8 |
| hourly shapes | one shape | 0.2 | fixed | 20 | 1.00 | 0.98 | 0.80 | 0.77 | 0.51 | 0.49 | 0.36 | 0.36 | 12 | 9 |
| hourly shapes | two shapes | 0.2 | fixed | 20 | 1.00 | 0.95 | 0.80 | 0.75 | 0.55 | 0.53 | 0.40 | 0.37 | 12 | 9 |
| daily shapes | one shape | 0.06 | fixed | 128 | 1.00 | 1.00 | 0.06 | 0.06 | 0.02 | 0.02 | 0.01 | 0.01 | 2 | 2 |
| daily shapes | two shapes | 0.06 | fixed | 128 | 1.00 | 1.00 | 0.36 | 0.36 | 0.03 | 0.03 | 0.01 | 0.01 | 4 | 4 |
| daily shapes | one shape | 0.2 | fixed | 128 | 1.00 | 1.00 | 0.04 | 0.04 | 0.01 | 0.01 | 0.00 | 0.00 | 2 | 2 |
| daily shapes | two shapes | 0.2 | fixed | 128 | 1.00 | 1.00 | 0.36 | 0.36 | 0.02 | 0.02 | 0.00 | 0.00 | 4 | 4 |
| electricity | all |  | fixed | 121 | 1.00 | 0.97 | 0.78 | 0.75 | 0.61 | 0.58 | 0.46 | 0.43 | 12 | 10 |
| electricity | all |  | auto | 121 | 1.00 | 0.96 | 0.62 | 0.55 | 0.37 | 0.30 | 0.18 | 0.16 | 8 | 6 |
| electricity | all |  | spectrum | 121 | 1.00 | 1.00 | 0.67 | 0.65 | 0.44 | 0.43 | 0.33 | 0.32 | 12 | 9 |
| hourly | all |  | fixed | 88 | 1.00 | 1.00 | 0.70 | 0.67 | 0.44 | 0.43 | 0.29 | 0.28 | 10 | 7 |
| hourly | all |  | auto | 88 | 1.00 | 1.00 | 0.66 | 0.62 | 0.32 | 0.30 | 0.14 | 0.13 | 8 | 5 |
| hourly | all |  | spectrum | 88 | 1.00 | 1.00 | 0.72 | 0.71 | 0.41 | 0.40 | 0.25 | 0.24 | 11 | 7 |
| daily | all |  | fixed | 512 | 1.00 | 1.00 | 0.25 | 0.25 | 0.05 | 0.05 | 0.02 | 0.02 | 4 | 3 |
| daily | all |  | auto | 512 | 1.00 | 1.00 | 0.30 | 0.30 | 0.04 | 0.04 | 0.02 | 0.02 | 4 | 4 |
| daily | all |  | spectrum | 512 | 1.00 | 1.00 | 0.24 | 0.24 | 0.02 | 0.02 | 0.01 | 0.01 | 4 | 3 |
| hourly short | all |  | fixed | 40 | 1.00 | 1.00 | 0.66 | 0.65 | 0.41 | 0.41 | 0.27 | 0.26 | 11 | 8 |
| hourly short | all |  | auto | 40 | 1.00 | 1.00 | 0.55 | 0.54 | 0.30 | 0.28 | 0.17 | 0.17 | 8 | 6 |
| hourly short | all |  | spectrum | 40 | 1.00 | 1.00 | 0.70 | 0.68 | 0.32 | 0.32 | 0.18 | 0.18 | 10 | 6 |
| daily short | all |  | fixed | 128 | 1.00 | 1.00 | 0.26 | 0.26 | 0.07 | 0.07 | 0.02 | 0.02 | 4 | 3 |
| daily short | all |  | auto | 128 | 1.00 | 1.00 | 0.31 | 0.31 | 0.07 | 0.07 | 0.03 | 0.03 | 4 | 4 |
| daily short | all |  | spectrum | 128 | 1.00 | 1.00 | 0.19 | 0.19 | 0.00 | 0.00 | 0.00 | 0.00 | 4 | 2 |
| four | all |  | fixed | 28 | 1.00 | 1.00 | 0.47 | 0.46 | 0.19 | 0.19 | 0.10 | 0.10 | 8 | 4 |
| four | all |  | auto | 28 | 1.00 | 1.00 | 0.27 | 0.27 | 0.16 | 0.14 | 0.09 | 0.07 | 6 | 4 |
| four | all |  | spectrum | 28 | 1.00 | 1.00 | 0.52 | 0.50 | 0.20 | 0.18 | 0.10 | 0.09 | 6 | 4 |
