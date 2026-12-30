# A second layer of warps for the interactions of seasonal cycles in TwistTS

Exploration for Q1 of the study `twist-interactions` (lab record). The model code of the package is unchanged. Code: `claimset-code/twist-interactions/` (`second_layer.py` the prototype, `check_layers.py`, `dgp.py`, `simulate_layers.py`, `evaluate_layers.py`, `electricity_layers.py`).

## Findings

Runs of the lab record: RN8 checks, RN9 pilot, RN10 main simulation, RN11 its tables, RN12 electricity, RN13 diagnosis. No fit failed. Differences are in mean RMSSE, standard errors in brackets; negative is better.

**The second layer of warps does not pay for itself.** Its warps add next to nothing to plain cross terms with the same whole numbers, except where the simulated truth is a warped combined angle, and on the electricity data they add nothing at all. What helps is having enough cross terms, which needs one linear solve and no second layer.

| | hourly, 352 series | daily, 1,024 series | electricity hourly, 121 fits |
| --- | --- | --- | --- |
| A | 1.092 | 0.607 | 1.854 |
| Fa | 0.862 | 0.489 | 1.538 |
| FaY | 0.862 | 0.448 | 1.531 |
| W2 (sum and difference) | 0.989 | 0.500 | 1.753 |
| W2j (both layers trained) | 0.957 | 0.477 | 1.784 |
| W2-auto (`auto`) | 0.836 | 0.446 | 1.634 |
| `grow0`: growth without second-layer warps | 0.842 | 0.447 | 1.656 |
| Fa6Y | 0.845 | | 1.517 |
| K | 1.077 | 0.513 | 1.856 |
| W2 less Fa | +0.127 (0.012) | +0.011 (0.003) | +0.215 (0.073) |
| W2-auto less Fa | -0.026 (0.005) | -0.044 (0.0015) | +0.096 (0.065) |
| W2-auto less FaY | -0.026 (0.005) | -0.003 (0.0004) | |
| W2 less the same nodes without warps | -0.003 (0.001) | -0.0004 (0.0001) | 1.753 against 1.745 |
| W2-auto less `grow0` | -0.006 (0.003) | -0.001 (0.0003) | 1.634 against 1.656 |
| CPU seconds per fit, median: Fa / W2 / W2-auto / `grow0` | 20 / 25 / 59 / 30 | 0.24 / 0.30 / 0.70 / 0.33 | 9 / 12 / 42 / 15 |
| head columns: Fa / W2 / W2-auto | 127 / 71 / 119 | 29 / 21 / 35 | 119 / 63 / 114 |

* **Two nodes per pair are not enough.** W2 is worse than Fa by 0.127 hourly, and close to Fa only where the truth is one combined angle (process node, +0.027 (0.016)). Daily, W2 less FaY is +0.052 (0.002).
* **The advantage of W2-auto over Fa is not due to its warps.** The same growth without them gives most of it hourly (`grow0` less Fa -0.020 (0.004)), and so do all products with day harmonics up to 6 in place of 4 (Fa6Y less FaY -0.017 (0.003); `grow0` less Fa6Y -0.003 (0.004)). The simulated day curves have six harmonics, so this is partly built in. Daily, most of it is the yearly main effect (FaY less Fa -0.041 (0.001)).
* **Outside its own process the warps do nothing** (RN13). With both layers trained together, daily, the grown model with warps less the one without is -0.0002 (0.0004) over all processes but node, and -0.014 (0.002) on node. Hourly (176 series): -0.008 (0.005) and -0.045 (0.027).
* **Electricity.** W2 is worse than Fa. W2-auto is not better: +0.096 (0.065). Without its warps it is 1.625, with them 1.634.

**Does the warp supply `m·day + year`? No, and it cannot.** A node of day + year is a function of that single angle whatever its shape, so its waves are `m·day + m·year` only. `2·day + year` is orthogonal to all of them. In the process amp (a yearly wave of its own for each daily harmonic) W2 equals its nodes without warps (1.023 and 1.024 hourly; Fa 0.814), and the growth rule adds the missing nodes: `2·day ± year` in 83% to 88% of the series, `3·day ± year` in 77% to 83%; then 0.784.

**Joint or one after the other.** Joint training is better for the two-node model: W2j less W2 is -0.032 (0.007) hourly and -0.024 (0.002) daily, for 11 more CPU seconds hourly and 0.1 daily. Most of this is layer 1 adapting to the cross terms, not the second layer: training only layer 1, with the nodes unwarped, gives -0.027 (0.010) and -0.021 (0.002). After the growth joint training changes little: +0.000 (0.003) hourly, -0.0035 (0.0006) daily.

**Are the shapes of layer 2 identified? Mostly not.** With layer 1 held, a random start reaches the best objective in 7% of the cases hourly and 40% daily; the shapes lower the objective by about 0.1%. On node, whose true absolute log shape is 1.10, W2 gives a median of 0.27 to 0.48 and W2s 0.55 to 0.81, because the held clocks were bent to fit the main effects. Trained jointly with a location, the median is 0.92 to 1.19, so the shape can be recovered when it exists, but only 2 to 3 of 4 starts agree, and in 38% to 75% of the series equally good starts differ by more than 0.1 in some shape. A location per node changes the forecasts little (W2s less W2: -0.003 (0.001) hourly, -0.0005 (0.0002) daily).

**The growth rule** adds 8.9 nodes hourly on average (median 7, 20 the limit), 2.4 without interaction; daily 4.7 (median 5) and 1.8; electricity 9.1.

**The season-dependent shape K is not a rival either.** It is far better than W2 on its own process (0.984 against 1.249 hourly, 0.437 against 0.506 daily) but still not better than FaY there (+0.040 (0.029), +0.011 (0.003)), and worse than A on several others hourly (day-year +0.078 (0.026)). The search is not to blame: it reaches the objective found from the true parameters in 96% and 98% of the series. A possible cause, not tested, is that its harmonics are those chosen by the default fit. On electricity K equals A.

**Trained cross terms C.** Hourly on 8 series only: 0.737, Fa 0.769, W2-auto 0.758, at 630 CPU seconds a fit. Daily on 160 series: 0.429, FaY 0.437, W2-auto 0.435, `autoj` 0.428.

## Recommendation, for the supervisor to decide

**Do not add the second warp layer to the package.** Take the held-clock solve with all blocks (Fa) and give daily data the yearly main effect with it (FaY). If the number of cross terms must be chosen from the data, the growth rule without second-layer warps does the same as with them at half the cost, but on electricity it was worse than all blocks (`grow0` less Fa +0.118 (0.062)), so it is not recommended yet.

Weaknesses of this evidence:

* The three new processes were written with one arm each in mind, and their share of the grid is arbitrary; read the processes one by one, not only the mean.
* If combined angles that are truly warped are common in practice, the joint version is better than FaY: on node -0.061 (0.016) hourly and -0.025 (0.003) daily (`autoj`). Nothing in the electricity data suggests this.
* 45% of the hourly W2j fits, 50% of W2sj and 25% of `autoj` stopped at the limit of 50 steps (that of `twist/search.py`); more steps might change the joint arms. (They do not: see "More training steps" at the end.)
* The errors of electricity rest on 11 origins and about two independent series. Fa was suggested by these same data.
* RN13 uses the series of RN10, half of them hourly; the arms it adds were chosen after seeing RN11.
* CPU seconds are from 8 fits at a time; alone a fit is about 3 times faster.

## Untested

* Nodes of three cycles; more than two layers; a second layer on features.
* Combined angles of day and week, or week and year, as the truth hourly.
* Joint training inside the package's own training. (With up to 16 times the steps: "More training steps" at the end.)
* K with harmonics chosen for it, or with a season-dependent shift.
* Daily electricity; other real data; horizons beyond 48 hours and 14 days; less than three years of hourly data in the simulation.

## Checks

RN8, one series per frequency, differences of forecasts over the RMSSE scale.

| check | hourly | daily |
| --- | --- | --- |
| all shapes of layer 2 at 1 against the same cross terms from the package's own layer: columns | 3.5e-12 | 4.8e-13 |
| the same, forecasts from the same solve | 8.9e-12 | 1.1e-12 |
| the same, forecasts against `TwistTS.fit` with these cross terms and clocks held | 0.0043 | 0.0071 |
| A and Fa against `simulate.py` of the previous study | 9e-12 | 1e-12 |
| slopes of the objective against finite differences, relative | 2e-8 | 2e-6 |

The third row is not rounding: the package puts the ridge on y less its level, the prototype on one-step errors, as Fa always did. The smoothing parameter of the package fit is used there; estimated with the cross terms it is 0.04 (hourly) and 0.13 (daily) lower than that of A, which all arms here hold. On electricity, A repeats the cached RMSSE within 0.004.

## Design

```
layer 1: clock + warp per cycle, from the default fit (arm A); a yearly clock is added (shift 0, not warped)
layer 2: node = whole-number sum of layer-1 warped angles, then a tan warp with a shape kappa of its own
output:  cos/sin of the terms of A, two harmonics of the year, harmonics 1..H of every node
head:    ridge least squares, level as in the held-clock solve
```

Two nodes per pair of cycles, sum and difference. H is 4 for pairs with the day and 3 for the week with the year (the orders of the first clock in the blocks of Fa), less where harmonic H of a node would pass half the samples per cycle.

**Objective.** The shapes minimise the mean squared one-step error at the smoothing parameter of A, plus the ridge of the package, with the weights solved for every value of the shapes. The training objective of the package cannot be used as it is: at a smoothing parameter near 1 the level of the default fit already holds what the fit misses, the interaction included. Levenberg-Marquardt with exact slopes; bounds and tolerance are those of `twist/search.py`.

**A location per node (not in the agreed design, run next to it).** With a shape only, the place where a node is stretched follows from the shifts of layer 1, which the main effects fix. The variants with "s" give each node a location too, as every clock of layer 1 has.

**Growth rule.** Candidates: coprime multipliers, that of the shorter cycle up to two above the largest present, that of the longer cycle up to 2. The candidate with the largest drop of the training objective is added and all shapes of the layer are trained again. The number of nodes is chosen by the mean squared error over rolling origins inside the training sample (hourly 12, 31 days apart, 48 hours ahead; daily 26, 14 days apart, 14 days ahead), the growth stops after 4 nodes without a gain, at most 20: the rule, patience and limit of `twist/search.py`. The training objective alone cannot stop the growth, since it falls with every node. The shapes of each size come from the whole training sample, only the weights are solved again at the rolling origins.

| arm | what |
| --- | --- |
| A, AY | defaults; with two harmonics of the year |
| Fa, FaY, Fa6Y | all products of the clocks, clocks held (previous study); with the year; with day harmonics 1 to 6 in place of 1 to 4 |
| W2, W2 k=1 | second layer, layer 1 held; the same nodes without warps (plain cross terms) |
| W2j | then both layers trained together |
| W2s, W2sj | as W2 and W2j, a shape and a location per node |
| auto, auto k=1, autoj | W2-auto: W2 and the growth rule; its nodes without warps; then both layers trained together |
| autos | auto for W2s (daily only) |
| grow0 | the growth rule without any second-layer warp: plain cross terms chosen one by one |
| K | season-dependent shape: log k of day (and week) is a constant plus a cosine and sine of each longer cycle, trained with the shift |
| C | package fit, all clocks trained with forced cross terms (subset) |

AY is needed for a fair comparison: the design passes all layer-1 angles through, so W2 has the yearly harmonics, and the previous study found that part of the gain of Fa on daily data is this missing main effect. FaY is therefore the like-for-like rival of W2.

## Grid, fixed before the full run

* Training 1,095 days hourly, 1,826 days daily; 12 test origins 31 days apart; 48 hours and 14 days ahead. Shapes, terms and smoothing parameter from the training sample; weights and level solved again on the window of each origin, for all arms alike.
* Processes: none, mult, warp, drift; hourly day-year, day-week, week-year, daily week-year (all from the previous study); new: node (warped combined angle, k 3 or 1/3, random location and sign), shape (log k of the short cycle swings over the year), amp (a yearly wave of its own for the amplitude of each short harmonic).
* Sizes 0.015, 0.06, 0.2 of the variance; AR(1) noise 0 and 0.9; noise share 0.02 and 0.2. 88 cells hourly, 64 daily.
* Replications: 4 hourly (352 series), 16 daily (1,024). C on 8 random series hourly, 160 daily.
* Seeds: pilot 20261230, main run 20261231, both apart from those of the previous study.
* Real data: `explore_hourly.csv` only, 11 series at 11 origins of `rank_one_prototype.py`.

**Cut for time:** sizes 0.001 and 0.004 and AR 0.5 of the previous grid; hourly versions of the new processes for pairs other than day-year; arm `autos` hourly; C to a small subset (13 CPU minutes per hourly fit). 8 workers: a fit is about 3 times slower with 8 at a time than alone, through the memory.

**Decided after the pilot (60 series, seed 20261230), before the main run:** grow0, autoj and Fa6Y were added. In the pilot the nodes of auto did as well without their warps, joint training helped W2, and the growth rule reaches higher day harmonics than Fa; the three arms separate these effects.

**After the main run:** `diagnose_layers.py` (RN13), on the series of the main run (hourly the first two replications), trains layer 1 alone with the unwarped nodes, repeats W2sj from four starts on node, and starts K from the truth on shape.

# Tables

How to read them: rows are processes; "less B" is the paired difference to B, negative is better.

## hourly: 352 series, 88 cells

### Mean RMSSE

| process | series | A | AY | Fa | FaY | Fa6Y | W2 k=1 | W2 | W2j | W2s | W2sj | auto | auto k=1 | autoj | grow0 | K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 352 | 1.092 | 1.093 | 0.862 | 0.862 | 0.845 | 0.991 | 0.989 | 0.957 | 0.986 | 0.952 | 0.836 | 0.842 | 0.836 | 0.842 | 1.077 |
| none | 16 | 0.693 | 0.695 | 0.690 | 0.693 | 0.692 | 0.698 | 0.697 | 0.698 | 0.694 | 0.695 | 0.697 | 0.698 | 0.696 | 0.698 | 0.695 |
| mult | 16 | 0.969 | 0.970 | 0.968 | 0.969 | 0.969 | 0.972 | 0.973 | 0.971 | 0.969 | 0.973 | 0.968 | 0.967 | 0.968 | 0.967 | 0.980 |
| warp | 16 | 0.786 | 0.787 | 0.786 | 0.786 | 0.787 | 0.789 | 0.791 | 0.786 | 0.789 | 0.789 | 0.792 | 0.790 | 0.790 | 0.785 | 0.796 |
| drift | 16 | 1.245 | 1.246 | 1.207 | 1.208 | 1.222 | 1.235 | 1.237 | 1.207 | 1.231 | 1.241 | 1.222 | 1.228 | 1.202 | 1.238 | 1.226 |
| day-year | 48 | 1.139 | 1.139 | 0.829 | 0.829 | 0.788 | 0.985 | 0.982 | 0.998 | 0.983 | 1.000 | 0.778 | 0.790 | 0.796 | 0.814 | 1.217 |
| day-week | 48 | 0.913 | 0.912 | 0.794 | 0.793 | 0.767 | 0.889 | 0.877 | 0.881 | 0.861 | 0.866 | 0.743 | 0.757 | 0.746 | 0.749 | 0.926 |
| week-year | 48 | 1.088 | 1.090 | 0.835 | 0.836 | 0.835 | 0.977 | 0.977 | 0.932 | 0.978 | 0.933 | 0.826 | 0.825 | 0.821 | 0.820 | 1.063 |
| node | 48 | 1.230 | 1.230 | 0.886 | 0.886 | 0.878 | 0.915 | 0.913 | 0.837 | 0.911 | 0.832 | 0.847 | 0.856 | 0.824 | 0.846 | 1.254 |
| shape | 48 | 1.231 | 1.231 | 0.945 | 0.944 | 0.920 | 1.250 | 1.249 | 1.142 | 1.249 | 1.138 | 0.928 | 0.930 | 0.938 | 0.928 | 0.984 |
| amp | 48 | 1.178 | 1.180 | 0.814 | 0.815 | 0.788 | 1.024 | 1.023 | 1.010 | 1.021 | 0.978 | 0.784 | 0.787 | 0.789 | 0.788 | 1.222 |

### Less Fa (standard error); negative is better than Fa

| process | A | AY | FaY | Fa6Y | W2 k=1 | W2 | W2j | W2s | W2sj | auto | auto k=1 | autoj | grow0 | K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | +0.2304 (0.0154) | +0.2310 (0.0154) | +0.0001 (0.0003) | -0.0164 (0.0028) | +0.1296 (0.0119) | +0.1272 (0.0119) | +0.0954 (0.0101) | +0.1242 (0.0118) | +0.0898 (0.0092) | -0.0256 (0.0045) | -0.0202 (0.0043) | -0.0254 (0.0048) | -0.0198 (0.0044) | +0.2151 (0.0166) |
| none | +0.0022 (0.0035) | +0.0048 (0.0047) | +0.0025 (0.0022) | +0.0021 (0.0021) | +0.0079 (0.0051) | +0.0063 (0.0045) | +0.0074 (0.0051) | +0.0038 (0.0041) | +0.0043 (0.0046) | +0.0064 (0.0047) | +0.0077 (0.0052) | +0.0060 (0.0045) | +0.0081 (0.0051) | +0.0048 (0.0044) |
| mult | +0.0011 (0.0047) | +0.0020 (0.0046) | +0.0010 (0.0012) | +0.0017 (0.0014) | +0.0042 (0.0039) | +0.0049 (0.0045) | +0.0038 (0.0043) | +0.0014 (0.0040) | +0.0051 (0.0041) | -0.0002 (0.0054) | -0.0009 (0.0046) | +0.0005 (0.0051) | -0.0010 (0.0046) | +0.0125 (0.0099) |
| warp | +0.0002 (0.0051) | +0.0005 (0.0054) | -0.0002 (0.0017) | +0.0007 (0.0025) | +0.0027 (0.0058) | +0.0042 (0.0066) | +0.0002 (0.0054) | +0.0024 (0.0049) | +0.0024 (0.0050) | +0.0060 (0.0085) | +0.0033 (0.0067) | +0.0039 (0.0072) | -0.0008 (0.0051) | +0.0098 (0.0180) |
| drift | +0.0382 (0.0185) | +0.0387 (0.0190) | +0.0007 (0.0013) | +0.0150 (0.0116) | +0.0279 (0.0185) | +0.0296 (0.0221) | +0.0004 (0.0213) | +0.0242 (0.0176) | +0.0337 (0.0197) | +0.0146 (0.0198) | +0.0208 (0.0173) | -0.0052 (0.0208) | +0.0311 (0.0188) | +0.0194 (0.0340) |
| day-year | +0.3103 (0.0447) | +0.3105 (0.0450) | -0.0001 (0.0006) | -0.0409 (0.0117) | +0.1563 (0.0294) | +0.1529 (0.0302) | +0.1688 (0.0332) | +0.1543 (0.0292) | +0.1716 (0.0329) | -0.0506 (0.0157) | -0.0389 (0.0143) | -0.0327 (0.0145) | -0.0151 (0.0159) | +0.3879 (0.0568) |
| day-week | +0.1189 (0.0239) | +0.1180 (0.0243) | -0.0011 (0.0009) | -0.0267 (0.0059) | +0.0952 (0.0220) | +0.0829 (0.0198) | +0.0869 (0.0190) | +0.0673 (0.0181) | +0.0720 (0.0174) | -0.0507 (0.0135) | -0.0372 (0.0111) | -0.0482 (0.0132) | -0.0444 (0.0126) | +0.1317 (0.0262) |
| week-year | +0.2531 (0.0315) | +0.2549 (0.0316) | +0.0008 (0.0010) | -0.0001 (0.0016) | +0.1413 (0.0217) | +0.1413 (0.0217) | +0.0969 (0.0173) | +0.1429 (0.0219) | +0.0973 (0.0163) | -0.0094 (0.0135) | -0.0100 (0.0138) | -0.0145 (0.0151) | -0.0152 (0.0143) | +0.2276 (0.0256) |
| node | +0.3432 (0.0481) | +0.3434 (0.0483) | -0.0008 (0.0009) | -0.0083 (0.0078) | +0.0283 (0.0159) | +0.0266 (0.0164) | -0.0496 (0.0143) | +0.0247 (0.0172) | -0.0546 (0.0126) | -0.0396 (0.0120) | -0.0300 (0.0127) | -0.0620 (0.0159) | -0.0401 (0.0083) | +0.3675 (0.0534) |
| shape | +0.2860 (0.0448) | +0.2862 (0.0449) | -0.0006 (0.0012) | -0.0246 (0.0061) | +0.3050 (0.0526) | +0.3045 (0.0525) | +0.1970 (0.0362) | +0.3041 (0.0526) | +0.1931 (0.0306) | -0.0166 (0.0073) | -0.0151 (0.0071) | -0.0064 (0.0097) | -0.0169 (0.0076) | +0.0391 (0.0283) |
| amp | +0.3640 (0.0502) | +0.3658 (0.0503) | +0.0010 (0.0008) | -0.0261 (0.0104) | +0.2102 (0.0369) | +0.2094 (0.0371) | +0.1960 (0.0323) | +0.2070 (0.0371) | +0.1642 (0.0267) | -0.0296 (0.0136) | -0.0274 (0.0140) | -0.0245 (0.0132) | -0.0256 (0.0141) | +0.4079 (0.0534) |

### Less FaY (standard error); negative is better than FaY

| process | A | AY | Fa | Fa6Y | W2 k=1 | W2 | W2j | W2s | W2sj | auto | auto k=1 | autoj | grow0 | K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | +0.2303 (0.0154) | +0.2309 (0.0154) | -0.0001 (0.0003) | -0.0165 (0.0028) | +0.1296 (0.0119) | +0.1271 (0.0119) | +0.0954 (0.0101) | +0.1241 (0.0118) | +0.0897 (0.0092) | -0.0257 (0.0045) | -0.0203 (0.0043) | -0.0255 (0.0048) | -0.0198 (0.0044) | +0.2150 (0.0166) |
| none | -0.0002 (0.0034) | +0.0023 (0.0035) | -0.0025 (0.0022) | -0.0004 (0.0003) | +0.0055 (0.0038) | +0.0038 (0.0037) | +0.0050 (0.0045) | +0.0013 (0.0030) | +0.0018 (0.0035) | +0.0039 (0.0039) | +0.0052 (0.0039) | +0.0035 (0.0038) | +0.0056 (0.0038) | +0.0024 (0.0034) |
| mult | +0.0000 (0.0051) | +0.0010 (0.0047) | -0.0010 (0.0012) | +0.0007 (0.0003) | +0.0032 (0.0039) | +0.0039 (0.0046) | +0.0027 (0.0045) | +0.0004 (0.0042) | +0.0041 (0.0042) | -0.0012 (0.0058) | -0.0019 (0.0049) | -0.0006 (0.0055) | -0.0020 (0.0050) | +0.0114 (0.0095) |
| warp | +0.0004 (0.0055) | +0.0007 (0.0052) | +0.0002 (0.0017) | +0.0009 (0.0012) | +0.0029 (0.0054) | +0.0044 (0.0059) | +0.0004 (0.0048) | +0.0025 (0.0047) | +0.0025 (0.0047) | +0.0062 (0.0078) | +0.0035 (0.0063) | +0.0041 (0.0064) | -0.0006 (0.0043) | +0.0100 (0.0181) |
| drift | +0.0375 (0.0182) | +0.0380 (0.0186) | -0.0007 (0.0013) | +0.0143 (0.0115) | +0.0271 (0.0184) | +0.0288 (0.0218) | -0.0004 (0.0208) | +0.0234 (0.0173) | +0.0330 (0.0193) | +0.0139 (0.0198) | +0.0200 (0.0173) | -0.0059 (0.0202) | +0.0304 (0.0185) | +0.0187 (0.0333) |
| day-year | +0.3104 (0.0445) | +0.3106 (0.0449) | +0.0001 (0.0006) | -0.0408 (0.0117) | +0.1564 (0.0293) | +0.1531 (0.0301) | +0.1689 (0.0331) | +0.1544 (0.0292) | +0.1717 (0.0328) | -0.0505 (0.0157) | -0.0388 (0.0142) | -0.0326 (0.0144) | -0.0149 (0.0158) | +0.3880 (0.0567) |
| day-week | +0.1200 (0.0237) | +0.1191 (0.0240) | +0.0011 (0.0009) | -0.0256 (0.0060) | +0.0964 (0.0217) | +0.0840 (0.0195) | +0.0880 (0.0188) | +0.0684 (0.0178) | +0.0731 (0.0172) | -0.0496 (0.0137) | -0.0361 (0.0113) | -0.0471 (0.0134) | -0.0433 (0.0128) | +0.1329 (0.0262) |
| week-year | +0.2523 (0.0318) | +0.2541 (0.0318) | -0.0008 (0.0010) | -0.0009 (0.0009) | +0.1405 (0.0219) | +0.1405 (0.0219) | +0.0961 (0.0174) | +0.1421 (0.0222) | +0.0965 (0.0165) | -0.0103 (0.0137) | -0.0108 (0.0141) | -0.0153 (0.0152) | -0.0160 (0.0146) | +0.2268 (0.0258) |
| node | +0.3440 (0.0483) | +0.3442 (0.0484) | +0.0008 (0.0009) | -0.0076 (0.0078) | +0.0291 (0.0159) | +0.0274 (0.0164) | -0.0489 (0.0143) | +0.0255 (0.0171) | -0.0538 (0.0125) | -0.0389 (0.0120) | -0.0292 (0.0127) | -0.0612 (0.0159) | -0.0394 (0.0082) | +0.3683 (0.0536) |
| shape | +0.2865 (0.0449) | +0.2867 (0.0449) | +0.0006 (0.0012) | -0.0241 (0.0065) | +0.3056 (0.0527) | +0.3050 (0.0527) | +0.1976 (0.0361) | +0.3047 (0.0528) | +0.1936 (0.0306) | -0.0161 (0.0075) | -0.0146 (0.0074) | -0.0058 (0.0097) | -0.0164 (0.0079) | +0.0396 (0.0285) |
| amp | +0.3631 (0.0502) | +0.3648 (0.0503) | -0.0010 (0.0008) | -0.0271 (0.0107) | +0.2093 (0.0368) | +0.2084 (0.0370) | +0.1951 (0.0323) | +0.2061 (0.0370) | +0.1632 (0.0267) | -0.0305 (0.0139) | -0.0283 (0.0142) | -0.0255 (0.0134) | -0.0266 (0.0143) | +0.4069 (0.0534) |

### Less A (standard error); negative is better than A

| process | AY | Fa | FaY | Fa6Y | W2 k=1 | W2 | W2j | W2s | W2sj | auto | auto k=1 | autoj | grow0 | K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | +0.0006 (0.0004) | -0.2304 (0.0154) | -0.2303 (0.0154) | -0.2468 (0.0162) | -0.1007 (0.0112) | -0.1032 (0.0112) | -0.1349 (0.0122) | -0.1062 (0.0113) | -0.1406 (0.0125) | -0.2560 (0.0169) | -0.2506 (0.0168) | -0.2558 (0.0171) | -0.2501 (0.0168) | -0.0153 (0.0110) |
| none | +0.0025 (0.0022) | -0.0022 (0.0035) | +0.0002 (0.0034) | -0.0001 (0.0033) | +0.0057 (0.0031) | +0.0041 (0.0028) | +0.0052 (0.0033) | +0.0015 (0.0028) | +0.0020 (0.0027) | +0.0041 (0.0028) | +0.0054 (0.0031) | +0.0037 (0.0028) | +0.0058 (0.0032) | +0.0026 (0.0022) |
| mult | +0.0010 (0.0012) | -0.0011 (0.0047) | -0.0000 (0.0051) | +0.0007 (0.0051) | +0.0032 (0.0020) | +0.0039 (0.0028) | +0.0027 (0.0022) | +0.0004 (0.0019) | +0.0040 (0.0023) | -0.0013 (0.0040) | -0.0020 (0.0030) | -0.0006 (0.0033) | -0.0020 (0.0028) | +0.0114 (0.0086) |
| warp | +0.0003 (0.0018) | -0.0002 (0.0051) | -0.0004 (0.0055) | +0.0005 (0.0060) | +0.0025 (0.0049) | +0.0040 (0.0055) | -0.0000 (0.0053) | +0.0021 (0.0038) | +0.0021 (0.0041) | +0.0058 (0.0073) | +0.0031 (0.0057) | +0.0037 (0.0065) | -0.0010 (0.0070) | +0.0096 (0.0138) |
| drift | +0.0005 (0.0013) | -0.0382 (0.0185) | -0.0375 (0.0182) | -0.0232 (0.0135) | -0.0104 (0.0052) | -0.0087 (0.0055) | -0.0379 (0.0254) | -0.0141 (0.0040) | -0.0045 (0.0141) | -0.0236 (0.0127) | -0.0175 (0.0092) | -0.0434 (0.0256) | -0.0071 (0.0080) | -0.0188 (0.0305) |
| day-year | +0.0002 (0.0009) | -0.3103 (0.0447) | -0.3104 (0.0445) | -0.3512 (0.0457) | -0.1540 (0.0245) | -0.1573 (0.0247) | -0.1415 (0.0224) | -0.1560 (0.0246) | -0.1387 (0.0206) | -0.3609 (0.0490) | -0.3492 (0.0484) | -0.3430 (0.0456) | -0.3253 (0.0459) | +0.0776 (0.0259) |
| day-week | -0.0009 (0.0008) | -0.1189 (0.0239) | -0.1200 (0.0237) | -0.1456 (0.0285) | -0.0237 (0.0076) | -0.0361 (0.0084) | -0.0320 (0.0154) | -0.0516 (0.0105) | -0.0470 (0.0131) | -0.1697 (0.0344) | -0.1561 (0.0322) | -0.1671 (0.0342) | -0.1633 (0.0331) | +0.0128 (0.0242) |
| week-year | +0.0017 (0.0010) | -0.2531 (0.0315) | -0.2523 (0.0318) | -0.2532 (0.0320) | -0.1118 (0.0168) | -0.1118 (0.0167) | -0.1563 (0.0225) | -0.1102 (0.0165) | -0.1558 (0.0231) | -0.2626 (0.0358) | -0.2631 (0.0359) | -0.2676 (0.0372) | -0.2683 (0.0364) | -0.0255 (0.0133) |
| node | +0.0002 (0.0011) | -0.3432 (0.0481) | -0.3440 (0.0483) | -0.3515 (0.0475) | -0.3149 (0.0476) | -0.3165 (0.0476) | -0.3928 (0.0526) | -0.3185 (0.0492) | -0.3978 (0.0536) | -0.3828 (0.0503) | -0.3732 (0.0505) | -0.4051 (0.0531) | -0.3833 (0.0509) | +0.0243 (0.0167) |
| shape | +0.0002 (0.0013) | -0.2860 (0.0448) | -0.2865 (0.0449) | -0.3106 (0.0466) | +0.0191 (0.0293) | +0.0185 (0.0293) | -0.0889 (0.0330) | +0.0182 (0.0293) | -0.0929 (0.0334) | -0.3026 (0.0461) | -0.3011 (0.0460) | -0.2923 (0.0477) | -0.3029 (0.0465) | -0.2469 (0.0549) |
| amp | +0.0017 (0.0010) | -0.3640 (0.0502) | -0.3631 (0.0502) | -0.3902 (0.0563) | -0.1538 (0.0317) | -0.1546 (0.0318) | -0.1680 (0.0293) | -0.1570 (0.0318) | -0.1999 (0.0327) | -0.3936 (0.0563) | -0.3914 (0.0565) | -0.3885 (0.0570) | -0.3897 (0.0567) | +0.0439 (0.0191) |

### Less FaY by size of the interaction

| process | size | A | AY | Fa | Fa6Y | W2 k=1 | W2 | W2j | W2s | W2sj | auto | auto k=1 | autoj | grow0 | K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| day-year | 0.015 | +0.1038 (0.0196) | +0.1029 (0.0201) | +0.0015 (0.0011) | -0.0053 (0.0029) | +0.0408 (0.0119) | +0.0387 (0.0119) | +0.0470 (0.0099) | +0.0403 (0.0108) | +0.0546 (0.0125) | +0.0010 (0.0066) | +0.0028 (0.0054) | +0.0080 (0.0097) | +0.0047 (0.0056) | +0.0966 (0.0198) |
| day-year | 0.06 | +0.2676 (0.0563) | +0.2659 (0.0558) | +0.0001 (0.0008) | -0.0446 (0.0202) | +0.1261 (0.0270) | +0.1225 (0.0284) | +0.1334 (0.0358) | +0.1214 (0.0286) | +0.1236 (0.0259) | -0.0552 (0.0305) | -0.0469 (0.0294) | -0.0506 (0.0266) | -0.0404 (0.0294) | +0.3058 (0.0604) |
| day-year | 0.2 | +0.5598 (0.0893) | +0.5631 (0.0904) | -0.0012 (0.0012) | -0.0725 (0.0269) | +0.3023 (0.0695) | +0.2980 (0.0725) | +0.3263 (0.0786) | +0.3016 (0.0683) | +0.3370 (0.0799) | -0.0973 (0.0317) | -0.0723 (0.0286) | -0.0551 (0.0313) | -0.0091 (0.0372) | +0.7615 (0.1035) |
| day-week | 0.015 | +0.0219 (0.0096) | +0.0206 (0.0096) | +0.0011 (0.0017) | -0.0041 (0.0034) | +0.0119 (0.0112) | +0.0140 (0.0113) | +0.0282 (0.0216) | +0.0061 (0.0099) | +0.0086 (0.0077) | -0.0064 (0.0041) | +0.0039 (0.0074) | -0.0025 (0.0048) | -0.0016 (0.0043) | +0.0517 (0.0214) |
| day-week | 0.06 | +0.1222 (0.0330) | +0.1198 (0.0333) | +0.0028 (0.0013) | -0.0135 (0.0052) | +0.1113 (0.0324) | +0.0869 (0.0272) | +0.1003 (0.0293) | +0.0915 (0.0283) | +0.0970 (0.0295) | -0.0102 (0.0092) | -0.0023 (0.0077) | -0.0129 (0.0108) | -0.0024 (0.0080) | +0.1533 (0.0543) |
| day-week | 0.2 | +0.2161 (0.0531) | +0.2169 (0.0541) | -0.0006 (0.0015) | -0.0591 (0.0137) | +0.1659 (0.0496) | +0.1510 (0.0457) | +0.1355 (0.0398) | +0.1076 (0.0409) | +0.1136 (0.0376) | -0.1322 (0.0314) | -0.1098 (0.0234) | -0.1258 (0.0305) | -0.1259 (0.0280) | +0.1936 (0.0482) |
| week-year | 0.015 | +0.0998 (0.0183) | +0.0987 (0.0176) | +0.0006 (0.0018) | +0.0007 (0.0006) | +0.0525 (0.0123) | +0.0532 (0.0129) | +0.0398 (0.0090) | +0.0526 (0.0135) | +0.0453 (0.0124) | +0.0177 (0.0097) | +0.0190 (0.0089) | +0.0206 (0.0113) | +0.0174 (0.0085) | +0.1008 (0.0199) |
| week-year | 0.06 | +0.2050 (0.0446) | +0.2093 (0.0442) | -0.0028 (0.0015) | -0.0008 (0.0010) | +0.1100 (0.0275) | +0.1097 (0.0275) | +0.0834 (0.0269) | +0.1092 (0.0276) | +0.0894 (0.0242) | +0.0030 (0.0208) | +0.0004 (0.0208) | -0.0006 (0.0222) | -0.0070 (0.0206) | +0.2006 (0.0366) |
| week-year | 0.2 | +0.4522 (0.0530) | +0.4542 (0.0531) | -0.0002 (0.0019) | -0.0028 (0.0025) | +0.2590 (0.0457) | +0.2586 (0.0457) | +0.1650 (0.0388) | +0.2644 (0.0455) | +0.1548 (0.0374) | -0.0514 (0.0325) | -0.0518 (0.0344) | -0.0661 (0.0359) | -0.0583 (0.0362) | +0.3790 (0.0432) |
| node | 0.015 | +0.0904 (0.0231) | +0.0883 (0.0229) | +0.0018 (0.0016) | +0.0045 (0.0038) | -0.0009 (0.0088) | +0.0010 (0.0094) | -0.0200 (0.0129) | +0.0036 (0.0095) | -0.0222 (0.0089) | -0.0126 (0.0091) | -0.0022 (0.0166) | -0.0153 (0.0149) | -0.0209 (0.0081) | +0.1013 (0.0253) |
| node | 0.06 | +0.2830 (0.0629) | +0.2828 (0.0621) | -0.0012 (0.0016) | -0.0211 (0.0228) | +0.0288 (0.0259) | +0.0259 (0.0265) | -0.0375 (0.0222) | +0.0207 (0.0265) | -0.0362 (0.0191) | -0.0470 (0.0270) | -0.0404 (0.0274) | -0.0558 (0.0294) | -0.0309 (0.0139) | +0.3127 (0.0797) |
| node | 0.2 | +0.6585 (0.0792) | +0.6615 (0.0796) | +0.0017 (0.0011) | -0.0061 (0.0036) | +0.0594 (0.0389) | +0.0553 (0.0406) | -0.0890 (0.0329) | +0.0523 (0.0435) | -0.1030 (0.0277) | -0.0570 (0.0215) | -0.0451 (0.0207) | -0.1125 (0.0314) | -0.0663 (0.0172) | +0.6909 (0.0898) |
| shape | 0.015 | +0.0900 (0.0193) | +0.0881 (0.0189) | +0.0030 (0.0022) | -0.0093 (0.0032) | +0.1105 (0.0247) | +0.1089 (0.0250) | +0.0344 (0.0105) | +0.1064 (0.0257) | +0.0713 (0.0180) | -0.0022 (0.0051) | +0.0006 (0.0049) | +0.0018 (0.0071) | +0.0011 (0.0048) | +0.0902 (0.0447) |
| shape | 0.06 | +0.2422 (0.0448) | +0.2431 (0.0448) | +0.0004 (0.0020) | -0.0354 (0.0180) | +0.2540 (0.0794) | +0.2558 (0.0790) | +0.1696 (0.0448) | +0.2584 (0.0788) | +0.1750 (0.0411) | -0.0186 (0.0099) | -0.0199 (0.0100) | +0.0013 (0.0151) | -0.0176 (0.0095) | +0.0755 (0.0465) |
| shape | 0.2 | +0.5274 (0.0998) | +0.5288 (0.0996) | -0.0018 (0.0018) | -0.0276 (0.0065) | +0.5523 (0.1117) | +0.5505 (0.1117) | +0.3888 (0.0768) | +0.5492 (0.1120) | +0.3345 (0.0667) | -0.0274 (0.0194) | -0.0245 (0.0191) | -0.0205 (0.0241) | -0.0327 (0.0207) | -0.0469 (0.0521) |
| amp | 0.015 | +0.0865 (0.0190) | +0.0880 (0.0197) | -0.0011 (0.0012) | -0.0037 (0.0018) | +0.0387 (0.0097) | +0.0374 (0.0092) | +0.0346 (0.0163) | +0.0368 (0.0102) | +0.0441 (0.0113) | +0.0027 (0.0045) | +0.0050 (0.0050) | +0.0031 (0.0050) | +0.0055 (0.0037) | +0.1235 (0.0368) |
| amp | 0.06 | +0.2974 (0.0494) | +0.2994 (0.0502) | +0.0008 (0.0015) | -0.0033 (0.0012) | +0.1695 (0.0402) | +0.1674 (0.0404) | +0.1514 (0.0307) | +0.1638 (0.0413) | +0.1384 (0.0288) | -0.0062 (0.0050) | -0.0053 (0.0059) | -0.0121 (0.0065) | -0.0058 (0.0059) | +0.3400 (0.0588) |
| amp | 0.2 | +0.7053 (0.0876) | +0.7070 (0.0875) | -0.0026 (0.0011) | -0.0742 (0.0291) | +0.4196 (0.0778) | +0.4205 (0.0782) | +0.3993 (0.0632) | +0.4177 (0.0778) | +0.3071 (0.0581) | -0.0881 (0.0378) | -0.0846 (0.0391) | -0.0673 (0.0379) | -0.0795 (0.0399) | +0.7573 (0.0900) |

### Pairs that separate one feature

| process | W2 less W2 k=1 | W2j less W2 | W2s less W2 | W2sj less W2s | auto less W2 | auto less auto k=1 | autoj less auto | auto less grow0 | autoj less grow0 | grow0 less FaY | grow0 less Fa6Y | autoj less Fa6Y | W2 less K | AY less A | FaY less Fa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | -0.0025 (0.0010) | -0.0317 (0.0069) | -0.0030 (0.0014) | -0.0344 (0.0067) | -0.1528 (0.0129) | -0.0054 (0.0012) | +0.0002 (0.0026) | -0.0058 (0.0025) | -0.0057 (0.0030) | -0.0198 (0.0044) | -0.0034 (0.0037) | -0.0090 (0.0043) | -0.0879 (0.0162) | +0.0006 (0.0004) | +0.0001 (0.0003) |
| none | -0.0016 (0.0017) | +0.0011 (0.0014) | -0.0025 (0.0017) | +0.0005 (0.0012) | +0.0001 (0.0007) | -0.0013 (0.0018) | -0.0004 (0.0011) | -0.0017 (0.0019) | -0.0021 (0.0020) | +0.0056 (0.0038) | +0.0060 (0.0038) | +0.0039 (0.0038) | +0.0015 (0.0026) | +0.0025 (0.0022) | +0.0025 (0.0022) |
| mult | +0.0007 (0.0018) | -0.0012 (0.0016) | -0.0035 (0.0026) | +0.0036 (0.0013) | -0.0051 (0.0027) | +0.0007 (0.0017) | +0.0007 (0.0018) | +0.0008 (0.0019) | +0.0014 (0.0019) | -0.0020 (0.0050) | -0.0027 (0.0050) | -0.0013 (0.0055) | -0.0076 (0.0085) | +0.0010 (0.0012) | +0.0010 (0.0012) |
| warp | +0.0015 (0.0017) | -0.0040 (0.0023) | -0.0019 (0.0033) | -0.0000 (0.0007) | +0.0017 (0.0026) | +0.0027 (0.0026) | -0.0020 (0.0016) | +0.0068 (0.0051) | +0.0048 (0.0040) | -0.0006 (0.0043) | -0.0015 (0.0037) | +0.0032 (0.0059) | -0.0056 (0.0152) | +0.0003 (0.0018) | -0.0002 (0.0017) |
| drift | +0.0017 (0.0056) | -0.0292 (0.0278) | -0.0054 (0.0050) | +0.0095 (0.0121) | -0.0149 (0.0127) | -0.0061 (0.0078) | -0.0199 (0.0259) | -0.0165 (0.0119) | -0.0364 (0.0282) | +0.0304 (0.0185) | +0.0161 (0.0105) | -0.0202 (0.0275) | +0.0101 (0.0316) | +0.0005 (0.0013) | +0.0007 (0.0013) |
| day-year | -0.0033 (0.0025) | +0.0158 (0.0173) | +0.0014 (0.0031) | +0.0173 (0.0159) | -0.2035 (0.0347) | -0.0117 (0.0043) | +0.0179 (0.0093) | -0.0355 (0.0138) | -0.0176 (0.0113) | -0.0149 (0.0158) | +0.0259 (0.0133) | +0.0082 (0.0102) | -0.2349 (0.0379) | +0.0002 (0.0009) | -0.0001 (0.0006) |
| day-week | -0.0124 (0.0054) | +0.0040 (0.0137) | -0.0156 (0.0083) | +0.0047 (0.0093) | -0.1336 (0.0306) | -0.0135 (0.0046) | +0.0025 (0.0018) | -0.0063 (0.0041) | -0.0038 (0.0043) | -0.0433 (0.0128) | -0.0177 (0.0082) | -0.0215 (0.0087) | -0.0489 (0.0249) | -0.0009 (0.0008) | -0.0011 (0.0009) |
| week-year | +0.0000 (0.0009) | -0.0444 (0.0121) | +0.0016 (0.0020) | -0.0456 (0.0115) | -0.1507 (0.0257) | +0.0005 (0.0016) | -0.0051 (0.0034) | +0.0057 (0.0037) | +0.0006 (0.0048) | -0.0160 (0.0146) | -0.0150 (0.0151) | -0.0144 (0.0156) | -0.0863 (0.0159) | +0.0017 (0.0010) | +0.0008 (0.0010) |
| node | -0.0017 (0.0024) | -0.0763 (0.0174) | -0.0019 (0.0035) | -0.0793 (0.0171) | -0.0663 (0.0147) | -0.0096 (0.0049) | -0.0223 (0.0078) | +0.0005 (0.0079) | -0.0218 (0.0101) | -0.0394 (0.0082) | -0.0318 (0.0094) | -0.0536 (0.0151) | -0.3409 (0.0543) | +0.0002 (0.0011) | -0.0008 (0.0009) |
| shape | -0.0006 (0.0015) | -0.1075 (0.0288) | -0.0004 (0.0016) | -0.1111 (0.0287) | -0.3211 (0.0510) | -0.0015 (0.0016) | +0.0102 (0.0077) | +0.0003 (0.0031) | +0.0106 (0.0083) | -0.0164 (0.0079) | +0.0077 (0.0077) | +0.0183 (0.0117) | +0.2654 (0.0542) | +0.0002 (0.0013) | -0.0006 (0.0012) |
| amp | -0.0008 (0.0012) | -0.0133 (0.0223) | -0.0023 (0.0018) | -0.0429 (0.0235) | -0.2390 (0.0428) | -0.0022 (0.0016) | +0.0051 (0.0080) | -0.0040 (0.0032) | +0.0011 (0.0070) | -0.0266 (0.0143) | +0.0005 (0.0074) | +0.0016 (0.0062) | -0.1985 (0.0332) | +0.0017 (0.0010) | +0.0010 (0.0008) |

### Mean squared error against the true conditional mean, over that of FaY (geometric mean of the ratios)

| process | A | AY | Fa | FaY | Fa6Y | W2 k=1 | W2 | W2j | W2s | W2sj | auto | auto k=1 | autoj | grow0 | K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 2.71 | 2.63 | 1.05 | 1.00 | 0.90 | 1.82 | 1.81 | 1.59 | 1.78 | 1.56 | 0.82 | 0.86 | 0.82 | 0.85 | 2.32 |
| none | 1.22 | 0.92 | 1.26 | 1.00 | 1.03 | 0.98 | 0.99 | 1.04 | 0.99 | 1.00 | 1.02 | 1.00 | 1.07 | 1.01 | 0.93 |
| mult | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.01 | 0.99 | 0.99 | 1.00 | 0.99 | 1.02 |
| warp | 1.17 | 0.99 | 1.16 | 1.00 | 1.02 | 0.98 | 1.00 | 0.99 | 1.00 | 1.00 | 1.01 | 0.99 | 1.01 | 0.97 | 0.99 |
| drift | 1.07 | 1.07 | 1.01 | 1.00 | 1.02 | 1.04 | 1.04 | 1.04 | 1.04 | 1.08 | 0.99 | 1.02 | 0.97 | 1.05 | 1.04 |
| day-year | 3.49 | 3.45 | 1.05 | 1.00 | 0.78 | 2.10 | 2.08 | 2.10 | 2.08 | 2.09 | 0.74 | 0.77 | 0.80 | 0.83 | 3.83 |
| day-week | 1.78 | 1.69 | 1.07 | 1.00 | 0.78 | 1.56 | 1.47 | 1.45 | 1.36 | 1.35 | 0.55 | 0.68 | 0.56 | 0.62 | 1.66 |
| week-year | 4.47 | 4.50 | 1.01 | 1.00 | 1.01 | 2.79 | 2.80 | 2.19 | 2.82 | 2.24 | 0.87 | 0.86 | 0.84 | 0.84 | 3.95 |
| node | 3.08 | 3.06 | 1.02 | 1.00 | 0.98 | 1.05 | 1.04 | 0.71 | 1.01 | 0.69 | 0.78 | 0.81 | 0.68 | 0.79 | 3.25 |
| shape | 3.32 | 3.29 | 1.05 | 1.00 | 0.85 | 3.24 | 3.23 | 2.36 | 3.23 | 2.41 | 0.92 | 0.92 | 0.95 | 0.91 | 1.16 |
| amp | 4.60 | 4.60 | 1.02 | 1.00 | 0.89 | 2.64 | 2.63 | 2.61 | 2.63 | 2.40 | 0.93 | 0.94 | 0.95 | 0.94 | 5.04 |

### Size and cost

| arm | head columns | shapes beyond A | median CPU s beyond A | median CPU s | mean CPU s |
| --- | --- | --- | --- | --- | --- |
| A | 22.5 | 0.0 | 0.00 | 19.64 | 22.93 |
| AY | 26.5 | 0.0 | 0.00 | 19.64 | 22.93 |
| Fa | 126.5 | 0.0 | 0.00 | 19.64 | 22.93 |
| FaY | 130.5 | 0.0 | 0.00 | 19.64 | 22.93 |
| Fa6Y | 170.5 | 0.0 | 0.00 | 19.64 | 22.93 |
| W2 k=1 | 70.5 | 0.0 | 0.00 | 19.64 | 22.93 |
| W2 | 70.5 | 6.0 | 5.43 | 25.12 | 28.63 |
| W2j | 70.5 | 8.0 | 16.02 | 36.65 | 39.74 |
| W2s | 70.5 | 12.0 | 10.09 | 30.74 | 33.55 |
| W2sj | 70.5 | 14.0 | 17.11 | 37.63 | 40.80 |
| auto | 119.3 | 14.9 | 33.43 | 58.76 | 76.09 |
| autoj | 119.3 | 16.9 | 42.04 | 69.12 | 87.73 |
| grow0 | 116.9 | 0.0 | 8.61 | 29.94 | 33.17 |
| K | 26.5 | 6.0 | 5.91 | 26.77 | 30.07 |

### Agreement of the starts: random starts within 1% of the gain of the best; differences of log shapes among those; gain of the shapes in the objective

| arm | process | at the best | median difference | series with a difference over 0.1 | median gain over shapes 1 |
| --- | --- | --- | --- | --- | --- |
| W2 | all | 0.07 | 0.000 | 0.13 | 0.132% |
| W2 | none | 0.00 | 0.000 | 0.00 | 0.074% |
| W2 | mult | 0.02 | 0.000 | 0.06 | 0.061% |
| W2 | warp | 0.02 | 0.000 | 0.06 | 0.085% |
| W2 | drift | 0.06 | 0.000 | 0.12 | 0.529% |
| W2 | day-year | 0.07 | 0.000 | 0.15 | 0.079% |
| W2 | day-week | 0.07 | 0.000 | 0.21 | 2.142% |
| W2 | week-year | 0.03 | 0.000 | 0.06 | 0.089% |
| W2 | node | 0.21 | 0.000 | 0.29 | 0.579% |
| W2 | shape | 0.05 | 0.000 | 0.08 | 0.115% |
| W2 | amp | 0.03 | 0.000 | 0.06 | 0.083% |
| W2s | all | 0.05 | 0.000 | 0.11 | 0.244% |
| W2s | none | 0.00 | 0.000 | 0.00 | 0.129% |
| W2s | mult | 0.00 | 0.000 | 0.00 | 0.124% |
| W2s | warp | 0.04 | 0.000 | 0.12 | 0.153% |
| W2s | drift | 0.02 | 0.000 | 0.06 | 0.885% |
| W2s | day-year | 0.01 | 0.000 | 0.02 | 0.128% |
| W2s | day-week | 0.05 | 0.000 | 0.15 | 3.429% |
| W2s | week-year | 0.02 | 0.000 | 0.06 | 0.133% |
| W2s | node | 0.24 | 0.000 | 0.40 | 1.400% |
| W2s | shape | 0.01 | 0.000 | 0.04 | 0.216% |
| W2s | amp | 0.02 | 0.000 | 0.06 | 0.135% |

### K: share of the five starts at the best

| process | share |
| --- | --- |
| all | 0.58 |
| none | 0.54 |
| mult | 0.76 |
| warp | 0.60 |
| drift | 0.68 |
| day-year | 0.53 |
| day-week | 0.47 |
| week-year | 0.68 |
| node | 0.45 |
| shape | 0.75 |
| amp | 0.53 |

### Process node: absolute log shape (true 1.10) of the node with the true sign, and of the other

| arm | size | median | 10% to 90% | the other node, median |
| --- | --- | --- | --- | --- |
| W2 | 0.015 | 0.38 | 0.16 to 0.94 | 1.13 |
| W2 | 0.06 | 0.35 | 0.08 to 0.72 | 0.93 |
| W2 | 0.2 | 0.48 | 0.11 to 0.91 | 1.39 |
| W2s | 0.015 | 0.68 | 0.28 to 1.00 | 1.40 |
| W2s | 0.06 | 0.81 | 0.37 to 1.16 | 1.28 |
| W2s | 0.2 | 0.68 | 0.39 to 1.20 | 1.49 |

### Nodes added by the growth rule; the most common, with the share of series that have them (hourly: clocks, then multipliers)

| arm | process | mean | median | most | none added | most common |
| --- | --- | --- | --- | --- | --- | --- |
| auto | all | 8.9 | 7 | 20 | 0.07 | (0, 2, 2, 1) 0.48; (0, 2, 2, -1) 0.47; (0, 2, 3, 1) 0.39; (0, 2, 3, -1) 0.38; (0, 2, 4, 1) 0.32 |
| auto | none | 2.4 | 1 | 11 | 0.25 | (0, 1, 1, -2) 0.25; (0, 1, 2, 1) 0.25; (0, 1, 2, -1) 0.19; (0, 2, 5, 1) 0.12; (1, 2, 3, -2) 0.12 |
| auto | mult | 3.3 | 2 | 13 | 0.12 | (0, 2, 3, 1) 0.62; (0, 2, 1, 2) 0.44; (0, 2, 2, 1) 0.38; (0, 2, 2, -1) 0.31; (0, 2, 3, -1) 0.31 |
| auto | warp | 4.2 | 3 | 18 | 0.06 | (0, 1, 1, 2) 0.44; (0, 2, 1, -2) 0.38; (0, 1, 1, -2) 0.38; (0, 1, 3, 1) 0.25; (0, 2, 2, 1) 0.25 |
| auto | drift | 5.4 | 2 | 19 | 0.38 | (0, 2, 2, 1) 0.25; (0, 2, 4, 1) 0.25; (0, 1, 2, -1) 0.25; (0, 1, 3, -2) 0.25; (0, 1, 3, 1) 0.25 |
| auto | day-year | 13.2 | 15 | 20 | 0.06 | (0, 2, 3, 1) 0.88; (0, 2, 2, 1) 0.77; (0, 2, 3, -1) 0.75; (0, 2, 2, -1) 0.75; (0, 2, 4, 1) 0.71 |
| auto | day-week | 12.1 | 12 | 20 | 0.02 | (0, 1, 1, 2) 0.83; (0, 1, 2, 1) 0.83; (0, 1, 3, 1) 0.81; (0, 1, 2, -1) 0.77; (0, 1, 3, -1) 0.75 |
| auto | week-year | 8.9 | 8 | 20 | 0.06 | (1, 2, 2, -1) 0.77; (1, 2, 2, 1) 0.75; (1, 2, 3, -1) 0.73; (1, 2, 3, 1) 0.73; (1, 2, 4, 1) 0.46 |
| auto | node | 6.7 | 5 | 20 | 0.10 | (0, 2, 2, 1) 0.50; (0, 2, 2, -1) 0.48; (0, 2, 3, 2) 0.40; (0, 2, 1, -2) 0.38; (0, 2, 1, 2) 0.33 |
| auto | shape | 10.0 | 8 | 20 | 0.00 | (0, 2, 2, 1) 0.96; (0, 2, 2, -1) 0.92; (0, 2, 4, 1) 0.69; (0, 2, 3, -1) 0.69; (0, 2, 3, 1) 0.65 |
| auto | amp | 9.1 | 9 | 20 | 0.00 | (0, 2, 2, -1) 0.88; (0, 2, 2, 1) 0.83; (0, 2, 3, -1) 0.83; (0, 2, 3, 1) 0.77; (0, 2, 4, 1) 0.75 |
| grow0 | all | 8.4 | 7 | 20 | 0.08 | (0, 2, 2, 1) 0.46; (0, 2, 2, -1) 0.45; (0, 2, 3, 1) 0.38; (0, 2, 3, -1) 0.37; (0, 2, 4, 1) 0.30 |
| grow0 | none | 2.8 | 1 | 12 | 0.19 | (0, 1, 1, -2) 0.31; (0, 1, 2, 1) 0.25; (0, 2, 2, 1) 0.19; (0, 2, 3, -1) 0.19; (0, 1, 3, -1) 0.12 |
| grow0 | mult | 3.3 | 3 | 11 | 0.19 | (0, 2, 3, 1) 0.44; (0, 2, 2, 1) 0.38; (0, 2, 3, -1) 0.38; (0, 2, 2, -1) 0.31; (0, 2, 1, 2) 0.31 |
| grow0 | warp | 3.5 | 2 | 16 | 0.19 | (0, 1, 3, -2) 0.31; (0, 1, 1, -2) 0.31; (0, 2, 1, -2) 0.31; (0, 1, 2, -1) 0.31; (0, 1, 3, -1) 0.25 |
| grow0 | drift | 3.6 | 1 | 20 | 0.38 | (0, 2, 2, 1) 0.31; (0, 1, 2, 1) 0.25; (0, 2, 2, -1) 0.25; (0, 2, 1, -2) 0.25; (0, 2, 4, 1) 0.19 |
| grow0 | day-year | 11.0 | 12 | 20 | 0.08 | (0, 2, 3, 1) 0.83; (0, 2, 2, 1) 0.75; (0, 2, 2, -1) 0.73; (0, 2, 3, -1) 0.67; (0, 2, 4, -1) 0.67 |
| grow0 | day-week | 11.6 | 11 | 20 | 0.02 | (0, 1, 2, -1) 0.83; (0, 1, 1, 2) 0.79; (0, 1, 2, 1) 0.75; (0, 1, 3, 2) 0.71; (0, 1, 3, 1) 0.69 |
| grow0 | week-year | 9.4 | 8 | 20 | 0.06 | (1, 2, 2, -1) 0.77; (1, 2, 2, 1) 0.75; (1, 2, 3, -1) 0.75; (1, 2, 3, 1) 0.73; (1, 2, 4, 1) 0.50 |
| grow0 | node | 6.3 | 5 | 20 | 0.06 | (0, 2, 2, -1) 0.54; (0, 2, 2, 1) 0.46; (0, 2, 1, -2) 0.44; (0, 2, 3, 2) 0.38; (0, 2, 3, -2) 0.38 |
| grow0 | shape | 10.0 | 10 | 20 | 0.00 | (0, 2, 2, 1) 0.96; (0, 2, 2, -1) 0.92; (0, 2, 3, -1) 0.71; (0, 2, 3, 1) 0.69; (0, 2, 4, 1) 0.65 |
| grow0 | amp | 8.9 | 9 | 20 | 0.02 | (0, 2, 2, -1) 0.88; (0, 2, 2, 1) 0.85; (0, 2, 3, -1) 0.83; (0, 2, 3, 1) 0.77; (0, 2, 4, 1) 0.77 |

### Trained cross terms C on 8 series

| arm | mean RMSSE | less C | median CPU s |
| --- | --- | --- | --- |
| A | 0.934 | +0.1972 (0.0760) | 21.6 |
| AY | 0.938 | +0.2013 (0.0772) | 21.6 |
| Fa | 0.769 | +0.0328 (0.0199) | 21.6 |
| FaY | 0.771 | +0.0349 (0.0205) | 21.6 |
| Fa6Y | 0.764 | +0.0276 (0.0175) | 21.6 |
| W2 k=1 | 0.853 | +0.1169 (0.0556) | 21.6 |
| W2 | 0.845 | +0.1085 (0.0553) | 27.5 |
| W2j | 0.834 | +0.0975 (0.0463) | 37.5 |
| W2s | 0.853 | +0.1164 (0.0557) | 30.4 |
| W2sj | 0.835 | +0.0986 (0.0430) | 38.4 |
| auto | 0.758 | +0.0210 (0.0167) | 53.8 |
| auto k=1 | 0.765 | +0.0282 (0.0154) | 21.6 |
| autoj | 0.760 | +0.0237 (0.0161) | 60.3 |
| grow0 | 0.750 | +0.0130 (0.0157) | 30.4 |
| K | 0.786 | +0.0491 (0.0631) | 25.3 |
| C | 0.737 |  | 630.0 |

## daily: 1024 series, 64 cells

### Mean RMSSE

| process | series | A | AY | Fa | FaY | W2 k=1 | W2 | W2j | W2s | W2sj | auto | auto k=1 | autoj | autos | autos k=1 | grow0 | K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 1024 | 0.607 | 0.568 | 0.489 | 0.448 | 0.501 | 0.500 | 0.477 | 0.500 | 0.478 | 0.446 | 0.447 | 0.442 | 0.445 | 0.448 | 0.447 | 0.513 |
| none | 64 | 0.477 | 0.431 | 0.471 | 0.432 | 0.432 | 0.432 | 0.434 | 0.432 | 0.433 | 0.432 | 0.432 | 0.433 | 0.433 | 0.432 | 0.432 | 0.431 |
| mult | 64 | 0.566 | 0.524 | 0.568 | 0.529 | 0.526 | 0.527 | 0.530 | 0.527 | 0.528 | 0.527 | 0.527 | 0.529 | 0.529 | 0.528 | 0.527 | 0.524 |
| warp | 64 | 0.496 | 0.451 | 0.487 | 0.452 | 0.452 | 0.453 | 0.454 | 0.453 | 0.454 | 0.454 | 0.453 | 0.454 | 0.454 | 0.453 | 0.453 | 0.451 |
| drift | 64 | 0.730 | 0.691 | 0.725 | 0.694 | 0.693 | 0.693 | 0.698 | 0.693 | 0.697 | 0.694 | 0.694 | 0.696 | 0.694 | 0.695 | 0.694 | 0.694 |
| week-year | 192 | 0.623 | 0.587 | 0.452 | 0.411 | 0.493 | 0.493 | 0.464 | 0.494 | 0.465 | 0.412 | 0.412 | 0.410 | 0.413 | 0.413 | 0.412 | 0.513 |
| node | 192 | 0.644 | 0.610 | 0.479 | 0.441 | 0.479 | 0.476 | 0.433 | 0.472 | 0.434 | 0.428 | 0.436 | 0.416 | 0.422 | 0.435 | 0.434 | 0.568 |
| shape | 192 | 0.587 | 0.544 | 0.472 | 0.425 | 0.506 | 0.506 | 0.476 | 0.506 | 0.477 | 0.421 | 0.423 | 0.420 | 0.420 | 0.424 | 0.423 | 0.437 |
| amp | 192 | 0.626 | 0.589 | 0.455 | 0.410 | 0.492 | 0.492 | 0.465 | 0.492 | 0.467 | 0.412 | 0.411 | 0.408 | 0.413 | 0.411 | 0.411 | 0.518 |

### Less Fa (standard error); negative is better than Fa

| process | A | AY | FaY | W2 k=1 | W2 | W2j | W2s | W2sj | auto | auto k=1 | autoj | autos | autos k=1 | grow0 | K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | +0.1178 (0.0041) | +0.0788 (0.0045) | -0.0411 (0.0014) | +0.0117 (0.0026) | +0.0112 (0.0027) | -0.0123 (0.0020) | +0.0107 (0.0027) | -0.0115 (0.0020) | -0.0436 (0.0015) | -0.0421 (0.0014) | -0.0470 (0.0016) | -0.0444 (0.0015) | -0.0415 (0.0014) | -0.0424 (0.0014) | +0.0238 (0.0034) |
| none | +0.0065 (0.0024) | -0.0393 (0.0058) | -0.0387 (0.0056) | -0.0387 (0.0057) | -0.0390 (0.0057) | -0.0363 (0.0057) | -0.0386 (0.0058) | -0.0378 (0.0057) | -0.0382 (0.0057) | -0.0382 (0.0057) | -0.0378 (0.0057) | -0.0373 (0.0058) | -0.0383 (0.0057) | -0.0382 (0.0057) | -0.0395 (0.0057) |
| mult | -0.0021 (0.0014) | -0.0441 (0.0039) | -0.0393 (0.0041) | -0.0416 (0.0040) | -0.0413 (0.0040) | -0.0380 (0.0041) | -0.0408 (0.0041) | -0.0404 (0.0041) | -0.0406 (0.0040) | -0.0408 (0.0040) | -0.0390 (0.0039) | -0.0389 (0.0041) | -0.0399 (0.0040) | -0.0409 (0.0041) | -0.0439 (0.0039) |
| warp | +0.0095 (0.0028) | -0.0353 (0.0061) | -0.0343 (0.0060) | -0.0341 (0.0061) | -0.0340 (0.0061) | -0.0327 (0.0061) | -0.0339 (0.0061) | -0.0328 (0.0060) | -0.0328 (0.0061) | -0.0335 (0.0060) | -0.0323 (0.0061) | -0.0323 (0.0060) | -0.0333 (0.0059) | -0.0337 (0.0060) | -0.0352 (0.0060) |
| drift | +0.0044 (0.0023) | -0.0343 (0.0045) | -0.0310 (0.0043) | -0.0323 (0.0044) | -0.0320 (0.0044) | -0.0276 (0.0046) | -0.0321 (0.0044) | -0.0279 (0.0047) | -0.0311 (0.0044) | -0.0317 (0.0044) | -0.0298 (0.0045) | -0.0309 (0.0042) | -0.0302 (0.0044) | -0.0314 (0.0044) | -0.0318 (0.0044) |
| week-year | +0.1708 (0.0099) | +0.1346 (0.0107) | -0.0416 (0.0035) | +0.0411 (0.0069) | +0.0413 (0.0069) | +0.0121 (0.0047) | +0.0416 (0.0069) | +0.0132 (0.0048) | -0.0399 (0.0035) | -0.0400 (0.0035) | -0.0416 (0.0038) | -0.0393 (0.0035) | -0.0388 (0.0035) | -0.0397 (0.0035) | +0.0610 (0.0078) |
| node | +0.1646 (0.0119) | +0.1302 (0.0127) | -0.0383 (0.0029) | -0.0007 (0.0070) | -0.0034 (0.0071) | -0.0464 (0.0052) | -0.0069 (0.0074) | -0.0452 (0.0055) | -0.0512 (0.0036) | -0.0434 (0.0035) | -0.0632 (0.0042) | -0.0577 (0.0040) | -0.0439 (0.0035) | -0.0450 (0.0034) | +0.0887 (0.0100) |
| shape | +0.1152 (0.0057) | +0.0721 (0.0062) | -0.0467 (0.0035) | +0.0342 (0.0047) | +0.0341 (0.0047) | +0.0041 (0.0035) | +0.0341 (0.0047) | +0.0048 (0.0035) | -0.0504 (0.0037) | -0.0487 (0.0036) | -0.0522 (0.0038) | -0.0516 (0.0039) | -0.0475 (0.0036) | -0.0492 (0.0036) | -0.0353 (0.0048) |
| amp | +0.1713 (0.0093) | +0.1344 (0.0102) | -0.0447 (0.0032) | +0.0367 (0.0064) | +0.0367 (0.0064) | +0.0097 (0.0045) | +0.0370 (0.0064) | +0.0121 (0.0044) | -0.0432 (0.0033) | -0.0441 (0.0032) | -0.0475 (0.0034) | -0.0418 (0.0033) | -0.0438 (0.0033) | -0.0443 (0.0032) | +0.0627 (0.0077) |

### Less FaY (standard error); negative is better than FaY

| process | A | AY | Fa | W2 k=1 | W2 | W2j | W2s | W2sj | auto | auto k=1 | autoj | autos | autos k=1 | grow0 | K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | +0.1588 (0.0044) | +0.1199 (0.0044) | +0.0411 (0.0014) | +0.0527 (0.0024) | +0.0523 (0.0024) | +0.0288 (0.0017) | +0.0518 (0.0025) | +0.0296 (0.0018) | -0.0025 (0.0004) | -0.0010 (0.0003) | -0.0060 (0.0008) | -0.0033 (0.0006) | -0.0004 (0.0003) | -0.0014 (0.0003) | +0.0649 (0.0032) |
| none | +0.0452 (0.0053) | -0.0006 (0.0005) | +0.0387 (0.0056) | -0.0001 (0.0005) | -0.0003 (0.0005) | +0.0023 (0.0010) | +0.0000 (0.0006) | +0.0009 (0.0008) | +0.0005 (0.0006) | +0.0004 (0.0005) | +0.0008 (0.0008) | +0.0014 (0.0009) | +0.0004 (0.0005) | +0.0004 (0.0005) | -0.0008 (0.0007) |
| mult | +0.0373 (0.0042) | -0.0047 (0.0006) | +0.0393 (0.0041) | -0.0022 (0.0004) | -0.0020 (0.0005) | +0.0013 (0.0011) | -0.0014 (0.0005) | -0.0010 (0.0008) | -0.0013 (0.0005) | -0.0014 (0.0004) | +0.0003 (0.0009) | +0.0004 (0.0006) | -0.0006 (0.0005) | -0.0016 (0.0004) | -0.0046 (0.0007) |
| warp | +0.0438 (0.0058) | -0.0009 (0.0006) | +0.0343 (0.0060) | +0.0002 (0.0005) | +0.0003 (0.0006) | +0.0016 (0.0008) | +0.0004 (0.0007) | +0.0015 (0.0009) | +0.0015 (0.0006) | +0.0009 (0.0004) | +0.0021 (0.0008) | +0.0021 (0.0008) | +0.0010 (0.0004) | +0.0007 (0.0005) | -0.0009 (0.0005) |
| drift | +0.0354 (0.0042) | -0.0033 (0.0015) | +0.0310 (0.0043) | -0.0013 (0.0009) | -0.0009 (0.0009) | +0.0035 (0.0018) | -0.0011 (0.0010) | +0.0031 (0.0017) | -0.0001 (0.0008) | -0.0007 (0.0008) | +0.0012 (0.0010) | +0.0001 (0.0009) | +0.0008 (0.0008) | -0.0004 (0.0007) | -0.0008 (0.0013) |
| week-year | +0.2124 (0.0100) | +0.1761 (0.0104) | +0.0416 (0.0035) | +0.0826 (0.0061) | +0.0828 (0.0061) | +0.0536 (0.0040) | +0.0832 (0.0061) | +0.0548 (0.0041) | +0.0016 (0.0005) | +0.0016 (0.0004) | -0.0001 (0.0016) | +0.0023 (0.0004) | +0.0028 (0.0005) | +0.0018 (0.0005) | +0.1026 (0.0072) |
| node | +0.2030 (0.0120) | +0.1686 (0.0124) | +0.0383 (0.0029) | +0.0376 (0.0059) | +0.0350 (0.0061) | -0.0080 (0.0042) | +0.0314 (0.0064) | -0.0069 (0.0045) | -0.0128 (0.0018) | -0.0051 (0.0014) | -0.0248 (0.0031) | -0.0194 (0.0026) | -0.0056 (0.0014) | -0.0066 (0.0013) | +0.1271 (0.0096) |
| shape | +0.1619 (0.0068) | +0.1188 (0.0061) | +0.0467 (0.0035) | +0.0808 (0.0047) | +0.0807 (0.0046) | +0.0508 (0.0033) | +0.0807 (0.0046) | +0.0515 (0.0032) | -0.0038 (0.0009) | -0.0021 (0.0007) | -0.0056 (0.0014) | -0.0049 (0.0013) | -0.0009 (0.0007) | -0.0026 (0.0007) | +0.0113 (0.0031) |
| amp | +0.2159 (0.0101) | +0.1791 (0.0104) | +0.0447 (0.0032) | +0.0814 (0.0062) | +0.0814 (0.0062) | +0.0544 (0.0042) | +0.0817 (0.0062) | +0.0568 (0.0042) | +0.0015 (0.0003) | +0.0006 (0.0003) | -0.0028 (0.0018) | +0.0029 (0.0004) | +0.0009 (0.0002) | +0.0004 (0.0002) | +0.1074 (0.0074) |

### Less A (standard error); negative is better than A

| process | AY | Fa | FaY | W2 k=1 | W2 | W2j | W2s | W2sj | auto | auto k=1 | autoj | autos | autos k=1 | grow0 | K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | -0.0389 (0.0011) | -0.1178 (0.0041) | -0.1588 (0.0044) | -0.1061 (0.0030) | -0.1065 (0.0030) | -0.1300 (0.0038) | -0.1070 (0.0030) | -0.1293 (0.0038) | -0.1613 (0.0045) | -0.1598 (0.0044) | -0.1648 (0.0046) | -0.1622 (0.0045) | -0.1592 (0.0044) | -0.1602 (0.0044) | -0.0939 (0.0025) |
| none | -0.0458 (0.0054) | -0.0065 (0.0024) | -0.0452 (0.0053) | -0.0452 (0.0053) | -0.0455 (0.0053) | -0.0428 (0.0054) | -0.0451 (0.0054) | -0.0443 (0.0054) | -0.0447 (0.0053) | -0.0447 (0.0053) | -0.0443 (0.0053) | -0.0438 (0.0055) | -0.0448 (0.0053) | -0.0448 (0.0054) | -0.0460 (0.0054) |
| mult | -0.0420 (0.0040) | +0.0021 (0.0014) | -0.0373 (0.0042) | -0.0395 (0.0041) | -0.0393 (0.0041) | -0.0360 (0.0042) | -0.0387 (0.0042) | -0.0383 (0.0042) | -0.0386 (0.0040) | -0.0387 (0.0041) | -0.0369 (0.0040) | -0.0369 (0.0042) | -0.0379 (0.0041) | -0.0389 (0.0042) | -0.0419 (0.0040) |
| warp | -0.0448 (0.0059) | -0.0095 (0.0028) | -0.0438 (0.0058) | -0.0436 (0.0059) | -0.0435 (0.0060) | -0.0422 (0.0059) | -0.0434 (0.0059) | -0.0423 (0.0058) | -0.0423 (0.0059) | -0.0430 (0.0058) | -0.0418 (0.0059) | -0.0418 (0.0057) | -0.0428 (0.0058) | -0.0432 (0.0058) | -0.0447 (0.0059) |
| drift | -0.0387 (0.0040) | -0.0044 (0.0023) | -0.0354 (0.0042) | -0.0367 (0.0040) | -0.0364 (0.0041) | -0.0320 (0.0042) | -0.0365 (0.0040) | -0.0323 (0.0043) | -0.0355 (0.0042) | -0.0361 (0.0042) | -0.0342 (0.0044) | -0.0353 (0.0041) | -0.0346 (0.0042) | -0.0358 (0.0042) | -0.0362 (0.0040) |
| week-year | -0.0363 (0.0025) | -0.1708 (0.0099) | -0.2124 (0.0100) | -0.1298 (0.0059) | -0.1296 (0.0059) | -0.1588 (0.0081) | -0.1292 (0.0059) | -0.1576 (0.0081) | -0.2108 (0.0100) | -0.2108 (0.0100) | -0.2125 (0.0103) | -0.2101 (0.0101) | -0.2096 (0.0099) | -0.2105 (0.0100) | -0.1098 (0.0055) |
| node | -0.0344 (0.0024) | -0.1646 (0.0119) | -0.2030 (0.0120) | -0.1654 (0.0096) | -0.1680 (0.0098) | -0.2110 (0.0125) | -0.1716 (0.0101) | -0.2099 (0.0125) | -0.2158 (0.0125) | -0.2081 (0.0121) | -0.2278 (0.0129) | -0.2223 (0.0127) | -0.2086 (0.0121) | -0.2096 (0.0121) | -0.0759 (0.0043) |
| shape | -0.0431 (0.0027) | -0.1152 (0.0057) | -0.1619 (0.0068) | -0.0810 (0.0039) | -0.0811 (0.0039) | -0.1111 (0.0048) | -0.0811 (0.0039) | -0.1104 (0.0049) | -0.1656 (0.0073) | -0.1639 (0.0071) | -0.1674 (0.0076) | -0.1668 (0.0076) | -0.1627 (0.0071) | -0.1644 (0.0072) | -0.1505 (0.0072) |
| amp | -0.0368 (0.0024) | -0.1713 (0.0093) | -0.2159 (0.0101) | -0.1346 (0.0064) | -0.1346 (0.0064) | -0.1616 (0.0076) | -0.1342 (0.0064) | -0.1591 (0.0077) | -0.2145 (0.0102) | -0.2153 (0.0102) | -0.2188 (0.0103) | -0.2130 (0.0102) | -0.2150 (0.0102) | -0.2156 (0.0102) | -0.1086 (0.0056) |

### Less FaY by size of the interaction

| process | size | A | AY | Fa | W2 k=1 | W2 | W2j | W2s | W2sj | auto | auto k=1 | autoj | autos | autos k=1 | grow0 | K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| week-year | 0.015 | +0.1053 (0.0081) | +0.0575 (0.0056) | +0.0441 (0.0056) | +0.0227 (0.0029) | +0.0229 (0.0029) | +0.0318 (0.0049) | +0.0231 (0.0029) | +0.0313 (0.0044) | +0.0022 (0.0011) | +0.0014 (0.0009) | +0.0039 (0.0016) | +0.0023 (0.0008) | +0.0019 (0.0008) | +0.0014 (0.0007) | +0.0383 (0.0045) |
| week-year | 0.06 | +0.1919 (0.0109) | +0.1542 (0.0097) | +0.0466 (0.0070) | +0.0687 (0.0063) | +0.0690 (0.0062) | +0.0490 (0.0065) | +0.0690 (0.0062) | +0.0485 (0.0064) | +0.0017 (0.0007) | +0.0018 (0.0005) | +0.0029 (0.0014) | +0.0024 (0.0008) | +0.0030 (0.0008) | +0.0012 (0.0006) | +0.0937 (0.0073) |
| week-year | 0.2 | +0.3399 (0.0168) | +0.3166 (0.0175) | +0.0340 (0.0053) | +0.1565 (0.0121) | +0.1566 (0.0122) | +0.0801 (0.0080) | +0.1574 (0.0121) | +0.0845 (0.0082) | +0.0010 (0.0006) | +0.0015 (0.0006) | -0.0070 (0.0041) | +0.0020 (0.0006) | +0.0034 (0.0009) | +0.0030 (0.0013) | +0.1758 (0.0155) |
| node | 0.015 | +0.0897 (0.0083) | +0.0474 (0.0049) | +0.0457 (0.0058) | +0.0068 (0.0025) | +0.0063 (0.0025) | +0.0052 (0.0032) | +0.0064 (0.0026) | +0.0059 (0.0031) | -0.0020 (0.0013) | -0.0002 (0.0011) | -0.0026 (0.0016) | -0.0018 (0.0016) | +0.0003 (0.0012) | -0.0005 (0.0010) | +0.0378 (0.0043) |
| node | 0.06 | +0.1723 (0.0111) | +0.1339 (0.0103) | +0.0390 (0.0051) | +0.0251 (0.0066) | +0.0230 (0.0069) | -0.0040 (0.0054) | +0.0198 (0.0072) | -0.0045 (0.0060) | -0.0102 (0.0024) | -0.0037 (0.0021) | -0.0193 (0.0035) | -0.0165 (0.0029) | -0.0052 (0.0019) | -0.0058 (0.0019) | +0.1035 (0.0090) |
| node | 0.2 | +0.3469 (0.0237) | +0.3245 (0.0249) | +0.0304 (0.0040) | +0.0809 (0.0150) | +0.0755 (0.0155) | -0.0253 (0.0105) | +0.0680 (0.0168) | -0.0221 (0.0115) | -0.0264 (0.0041) | -0.0115 (0.0034) | -0.0525 (0.0071) | -0.0397 (0.0062) | -0.0119 (0.0035) | -0.0136 (0.0032) | +0.2399 (0.0200) |
| shape | 0.015 | +0.0862 (0.0056) | +0.0397 (0.0028) | +0.0424 (0.0056) | +0.0292 (0.0024) | +0.0294 (0.0024) | +0.0246 (0.0033) | +0.0298 (0.0024) | +0.0267 (0.0032) | +0.0012 (0.0005) | +0.0010 (0.0004) | +0.0034 (0.0014) | +0.0037 (0.0009) | +0.0023 (0.0008) | +0.0010 (0.0005) | +0.0073 (0.0017) |
| shape | 0.06 | +0.1609 (0.0093) | +0.1134 (0.0062) | +0.0524 (0.0062) | +0.0824 (0.0065) | +0.0830 (0.0064) | +0.0539 (0.0054) | +0.0831 (0.0064) | +0.0552 (0.0055) | +0.0010 (0.0007) | +0.0010 (0.0006) | +0.0006 (0.0014) | +0.0012 (0.0009) | +0.0015 (0.0007) | +0.0002 (0.0005) | +0.0155 (0.0039) |
| shape | 0.2 | +0.2384 (0.0111) | +0.2032 (0.0089) | +0.0451 (0.0061) | +0.1309 (0.0083) | +0.1299 (0.0081) | +0.0739 (0.0064) | +0.1293 (0.0081) | +0.0725 (0.0060) | -0.0135 (0.0022) | -0.0082 (0.0017) | -0.0207 (0.0028) | -0.0198 (0.0029) | -0.0064 (0.0018) | -0.0088 (0.0017) | +0.0112 (0.0083) |
| amp | 0.015 | +0.1019 (0.0063) | +0.0551 (0.0051) | +0.0431 (0.0047) | +0.0242 (0.0034) | +0.0239 (0.0034) | +0.0204 (0.0033) | +0.0246 (0.0034) | +0.0227 (0.0041) | +0.0018 (0.0007) | +0.0009 (0.0005) | +0.0031 (0.0013) | +0.0035 (0.0007) | +0.0013 (0.0004) | +0.0005 (0.0005) | +0.0345 (0.0046) |
| amp | 0.06 | +0.1935 (0.0109) | +0.1610 (0.0101) | +0.0407 (0.0064) | +0.0695 (0.0064) | +0.0697 (0.0064) | +0.0491 (0.0063) | +0.0701 (0.0064) | +0.0531 (0.0064) | +0.0014 (0.0005) | +0.0006 (0.0005) | +0.0013 (0.0013) | +0.0030 (0.0007) | +0.0009 (0.0004) | +0.0005 (0.0004) | +0.1038 (0.0083) |
| amp | 0.2 | +0.3524 (0.0162) | +0.3211 (0.0168) | +0.0502 (0.0055) | +0.1504 (0.0128) | +0.1505 (0.0128) | +0.0936 (0.0081) | +0.1504 (0.0128) | +0.0946 (0.0080) | +0.0012 (0.0005) | +0.0003 (0.0004) | -0.0129 (0.0050) | +0.0023 (0.0005) | +0.0005 (0.0004) | +0.0001 (0.0003) | +0.1838 (0.0152) |

### Pairs that separate one feature

| process | W2 less W2 k=1 | W2j less W2 | W2s less W2 | W2sj less W2s | auto less W2 | auto less auto k=1 | autos less autos k=1 | autos less auto | autoj less auto | auto less grow0 | autoj less grow0 | grow0 less FaY | W2 less K | AY less A | FaY less Fa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | -0.0004 (0.0001) | -0.0235 (0.0017) | -0.0005 (0.0002) | -0.0222 (0.0017) | -0.0548 (0.0024) | -0.0015 (0.0003) | -0.0029 (0.0004) | -0.0009 (0.0003) | -0.0035 (0.0006) | -0.0011 (0.0003) | -0.0046 (0.0007) | -0.0014 (0.0003) | -0.0126 (0.0027) | -0.0389 (0.0011) | -0.0411 (0.0014) |
| none | -0.0003 (0.0003) | +0.0027 (0.0010) | +0.0004 (0.0004) | +0.0008 (0.0006) | +0.0008 (0.0003) | +0.0000 (0.0003) | +0.0010 (0.0008) | +0.0009 (0.0009) | +0.0004 (0.0006) | +0.0000 (0.0004) | +0.0004 (0.0007) | +0.0004 (0.0005) | +0.0005 (0.0007) | -0.0458 (0.0054) | -0.0387 (0.0056) |
| mult | +0.0003 (0.0003) | +0.0033 (0.0010) | +0.0005 (0.0004) | +0.0004 (0.0006) | +0.0007 (0.0002) | +0.0001 (0.0004) | +0.0010 (0.0005) | +0.0017 (0.0005) | +0.0016 (0.0006) | +0.0003 (0.0005) | +0.0020 (0.0008) | -0.0016 (0.0004) | +0.0026 (0.0006) | -0.0420 (0.0040) | -0.0393 (0.0041) |
| warp | +0.0001 (0.0004) | +0.0013 (0.0007) | +0.0001 (0.0005) | +0.0011 (0.0007) | +0.0012 (0.0004) | +0.0007 (0.0004) | +0.0010 (0.0006) | +0.0005 (0.0007) | +0.0005 (0.0005) | +0.0009 (0.0004) | +0.0014 (0.0007) | +0.0007 (0.0005) | +0.0012 (0.0005) | -0.0448 (0.0059) | -0.0343 (0.0060) |
| drift | +0.0004 (0.0003) | +0.0044 (0.0014) | -0.0002 (0.0004) | +0.0042 (0.0013) | +0.0008 (0.0005) | +0.0006 (0.0003) | -0.0007 (0.0007) | +0.0002 (0.0007) | +0.0013 (0.0009) | +0.0003 (0.0004) | +0.0015 (0.0009) | -0.0004 (0.0007) | -0.0001 (0.0009) | -0.0387 (0.0040) | -0.0310 (0.0043) |
| week-year | +0.0002 (0.0001) | -0.0292 (0.0043) | +0.0003 (0.0002) | -0.0284 (0.0041) | -0.0812 (0.0062) | +0.0001 (0.0003) | -0.0005 (0.0005) | +0.0006 (0.0004) | -0.0017 (0.0015) | -0.0002 (0.0006) | -0.0019 (0.0016) | +0.0018 (0.0005) | -0.0198 (0.0042) | -0.0363 (0.0025) | -0.0416 (0.0035) |
| node | -0.0026 (0.0006) | -0.0430 (0.0053) | -0.0036 (0.0011) | -0.0383 (0.0052) | -0.0478 (0.0059) | -0.0077 (0.0011) | -0.0138 (0.0018) | -0.0065 (0.0014) | -0.0120 (0.0021) | -0.0062 (0.0011) | -0.0182 (0.0024) | -0.0066 (0.0013) | -0.0921 (0.0082) | -0.0344 (0.0024) | -0.0383 (0.0029) |
| shape | -0.0001 (0.0002) | -0.0299 (0.0029) | -0.0000 (0.0002) | -0.0292 (0.0029) | -0.0845 (0.0050) | -0.0017 (0.0004) | -0.0041 (0.0009) | -0.0012 (0.0007) | -0.0018 (0.0008) | -0.0012 (0.0005) | -0.0030 (0.0010) | -0.0026 (0.0007) | +0.0694 (0.0055) | -0.0431 (0.0027) | -0.0467 (0.0035) |
| amp | +0.0000 (0.0001) | -0.0270 (0.0042) | +0.0003 (0.0002) | -0.0249 (0.0045) | -0.0799 (0.0062) | +0.0009 (0.0002) | +0.0020 (0.0003) | +0.0014 (0.0004) | -0.0043 (0.0018) | +0.0011 (0.0003) | -0.0032 (0.0018) | +0.0004 (0.0002) | -0.0260 (0.0053) | -0.0368 (0.0024) | -0.0447 (0.0032) |

### Mean squared error against the true conditional mean, over that of FaY (geometric mean of the ratios)

| process | A | AY | Fa | FaY | W2 k=1 | W2 | W2j | W2s | W2sj | auto | auto k=1 | autoj | autos | autos k=1 | grow0 | K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 4.56 | 3.06 | 2.07 | 1.00 | 1.90 | 1.88 | 1.54 | 1.86 | 1.55 | 0.97 | 0.99 | 0.94 | 0.97 | 1.00 | 0.98 | 1.97 |
| none | 2.62 | 0.96 | 2.32 | 1.00 | 0.98 | 0.98 | 1.02 | 0.99 | 1.03 | 1.01 | 1.00 | 1.02 | 1.04 | 1.01 | 0.99 | 0.96 |
| mult | 1.38 | 0.96 | 1.39 | 1.00 | 0.98 | 0.99 | 1.01 | 0.99 | 0.99 | 1.00 | 0.99 | 1.01 | 1.00 | 1.00 | 0.99 | 0.96 |
| warp | 2.62 | 0.95 | 2.03 | 1.00 | 0.97 | 0.98 | 1.03 | 0.98 | 1.00 | 1.00 | 0.99 | 1.04 | 1.04 | 1.00 | 0.98 | 0.95 |
| drift | 1.26 | 0.97 | 1.21 | 1.00 | 0.99 | 0.99 | 1.02 | 0.99 | 1.01 | 1.00 | 1.00 | 1.01 | 1.01 | 1.00 | 1.00 | 0.99 |
| week-year | 8.10 | 6.13 | 2.35 | 1.00 | 3.07 | 3.09 | 2.40 | 3.11 | 2.41 | 1.06 | 1.05 | 1.07 | 1.09 | 1.08 | 1.04 | 3.59 |
| node | 4.34 | 3.25 | 1.72 | 1.00 | 1.31 | 1.23 | 0.82 | 1.15 | 0.82 | 0.81 | 0.92 | 0.69 | 0.75 | 0.92 | 0.91 | 2.70 |
| shape | 5.11 | 3.42 | 2.35 | 1.00 | 2.57 | 2.58 | 2.09 | 2.58 | 2.11 | 0.95 | 0.98 | 0.94 | 0.94 | 1.00 | 0.97 | 1.07 |
| amp | 7.95 | 6.01 | 2.56 | 1.00 | 3.02 | 3.02 | 2.42 | 3.04 | 2.45 | 1.04 | 1.02 | 1.01 | 1.08 | 1.02 | 1.01 | 3.73 |

### Size and cost

| arm | head columns | shapes beyond A | median CPU s beyond A | median CPU s | mean CPU s |
| --- | --- | --- | --- | --- | --- |
| A | 4.6 | 0.0 | 0.00 | 0.24 | 0.26 |
| AY | 8.6 | 0.0 | 0.00 | 0.24 | 0.26 |
| Fa | 28.6 | 0.0 | 0.00 | 0.24 | 0.26 |
| FaY | 32.6 | 0.0 | 0.00 | 0.24 | 0.26 |
| W2 k=1 | 20.6 | 0.0 | 0.00 | 0.24 | 0.26 |
| W2 | 20.6 | 2.0 | 0.05 | 0.30 | 0.32 |
| W2j | 20.6 | 4.0 | 0.15 | 0.40 | 0.43 |
| W2s | 20.6 | 4.0 | 0.07 | 0.32 | 0.33 |
| W2sj | 20.6 | 6.0 | 0.13 | 0.38 | 0.40 |
| auto | 34.7 | 6.7 | 0.45 | 0.70 | 0.75 |
| autoj | 34.7 | 8.7 | 0.58 | 0.83 | 0.87 |
| autos | 35.7 | 13.9 | 0.59 | 0.85 | 0.90 |
| grow0 | 33.5 | 0.0 | 0.10 | 0.33 | 0.35 |
| K | 8.6 | 2.0 | 0.10 | 0.35 | 0.37 |

### Agreement of the starts: random starts within 1% of the gain of the best; differences of log shapes among those; gain of the shapes in the objective

| arm | process | at the best | median difference | series with a difference over 0.1 | median gain over shapes 1 |
| --- | --- | --- | --- | --- | --- |
| W2 | all | 0.40 | 0.000 | 0.04 | 0.147% |
| W2 | none | 0.16 | 0.000 | 0.03 | 0.327% |
| W2 | mult | 0.27 | 0.000 | 0.02 | 0.204% |
| W2 | warp | 0.12 | 0.000 | 0.05 | 0.332% |
| W2 | drift | 0.36 | 0.001 | 0.02 | 0.095% |
| W2 | week-year | 0.45 | 0.001 | 0.01 | 0.038% |
| W2 | node | 0.45 | 0.000 | 0.13 | 1.158% |
| W2 | shape | 0.45 | 0.000 | 0.01 | 0.142% |
| W2 | amp | 0.50 | 0.001 | 0.01 | 0.063% |
| W2s | all | 0.16 | 0.000 | 0.07 | 0.358% |
| W2s | none | 0.08 | 0.000 | 0.03 | 0.641% |
| W2s | mult | 0.08 | 0.000 | 0.00 | 0.442% |
| W2s | warp | 0.05 | 0.000 | 0.06 | 0.706% |
| W2s | drift | 0.09 | 0.000 | 0.02 | 0.228% |
| W2s | week-year | 0.12 | 0.000 | 0.04 | 0.146% |
| W2s | node | 0.31 | 0.000 | 0.22 | 1.958% |
| W2s | shape | 0.23 | 0.000 | 0.09 | 0.292% |
| W2s | amp | 0.09 | 0.000 | 0.02 | 0.163% |

### K: share of the five starts at the best

| process | share |
| --- | --- |
| all | 0.66 |
| none | 0.74 |
| mult | 0.58 |
| warp | 0.68 |
| drift | 0.68 |
| week-year | 0.58 |
| node | 0.67 |
| shape | 0.76 |
| amp | 0.58 |

### Process node: absolute log shape (true 1.10) of the node with the true sign, and of the other

| arm | size | median | 10% to 90% | the other node, median |
| --- | --- | --- | --- | --- |
| W2 | 0.015 | 0.40 | 0.12 to 0.89 | 0.58 |
| W2 | 0.06 | 0.41 | 0.08 to 0.96 | 0.60 |
| W2 | 0.2 | 0.27 | 0.06 to 0.94 | 0.48 |
| W2s | 0.015 | 0.68 | 0.22 to 1.16 | 1.02 |
| W2s | 0.06 | 0.64 | 0.25 to 1.08 | 0.80 |
| W2s | 0.2 | 0.55 | 0.24 to 1.10 | 0.62 |

### Nodes added by the growth rule; the most common, with the share of series that have them (hourly: clocks, then multipliers)

| arm | process | mean | median | most | none added | most common |
| --- | --- | --- | --- | --- | --- | --- |
| auto | all | 4.7 | 5 | 8 | 0.13 | (3, 1) 0.70; (3, -1) 0.68; (2, 1) 0.67; (2, -1) 0.66; (1, 2) 0.60 |
| auto | none | 1.8 | 1 | 8 | 0.36 | (1, 2) 0.41; (1, -2) 0.34; (3, 2) 0.19; (2, 1) 0.19; (2, -1) 0.19 |
| auto | mult | 1.7 | 1 | 8 | 0.39 | (1, 2) 0.38; (2, -1) 0.28; (2, 1) 0.28; (1, -2) 0.22; (3, 1) 0.19 |
| auto | warp | 2.2 | 1 | 8 | 0.38 | (1, 2) 0.44; (1, -2) 0.42; (3, 2) 0.25; (3, 1) 0.23; (2, 1) 0.22 |
| auto | drift | 1.7 | 1 | 8 | 0.47 | (3, 1) 0.30; (3, -1) 0.27; (1, -2) 0.25; (2, 1) 0.23; (1, 2) 0.22 |
| auto | week-year | 6.4 | 7 | 8 | 0.01 | (3, 1) 0.95; (3, -1) 0.92; (2, -1) 0.90; (2, 1) 0.86; (1, 2) 0.85 |
| auto | node | 4.4 | 5 | 8 | 0.15 | (1, 2) 0.65; (1, -2) 0.63; (3, 1) 0.58; (3, -1) 0.56; (2, 1) 0.56 |
| auto | shape | 6.5 | 7 | 8 | 0.01 | (3, 1) 0.93; (2, 1) 0.93; (3, -1) 0.93; (2, -1) 0.92; (1, 2) 0.73 |
| auto | amp | 5.1 | 5 | 8 | 0.01 | (3, 1) 0.95; (3, -1) 0.93; (2, 1) 0.91; (2, -1) 0.88; (1, -2) 0.53 |
| autos | all | 4.9 | 5 | 8 | 0.10 | (3, -1) 0.72; (3, 1) 0.72; (2, 1) 0.68; (2, -1) 0.67; (1, 2) 0.67 |
| autos | none | 2.9 | 2 | 8 | 0.28 | (1, 2) 0.53; (1, -2) 0.52; (3, -1) 0.41; (3, 1) 0.31; (2, 1) 0.28 |
| autos | mult | 2.3 | 2 | 8 | 0.36 | (1, 2) 0.47; (2, 1) 0.36; (1, -2) 0.34; (2, -1) 0.33; (3, -1) 0.23 |
| autos | warp | 2.7 | 2 | 8 | 0.31 | (1, 2) 0.59; (1, -2) 0.52; (3, 1) 0.30; (3, -1) 0.30; (2, -1) 0.28 |
| autos | drift | 2.2 | 2 | 8 | 0.34 | (1, -2) 0.39; (3, 1) 0.36; (1, 2) 0.34; (3, -1) 0.33; (2, 1) 0.30 |
| autos | week-year | 6.1 | 7 | 8 | 0.01 | (3, 1) 0.94; (3, -1) 0.91; (2, -1) 0.87; (2, 1) 0.86; (1, 2) 0.80 |
| autos | node | 5.1 | 6 | 8 | 0.09 | (1, 2) 0.79; (1, -2) 0.77; (3, -1) 0.66; (3, 1) 0.63; (3, 2) 0.58 |
| autos | shape | 6.3 | 7 | 8 | 0.01 | (3, 1) 0.94; (3, -1) 0.93; (2, 1) 0.91; (2, -1) 0.89; (1, -2) 0.73 |
| autos | amp | 5.4 | 5 | 8 | 0.01 | (3, 1) 0.95; (3, -1) 0.94; (2, 1) 0.91; (2, -1) 0.87; (1, 2) 0.61 |
| grow0 | all | 4.3 | 4 | 8 | 0.15 | (3, 1) 0.63; (3, -1) 0.63; (2, 1) 0.62; (2, -1) 0.62; (1, 2) 0.52 |
| grow0 | none | 1.4 | 1 | 8 | 0.41 | (1, 2) 0.36; (1, -2) 0.27; (2, 1) 0.19; (3, -1) 0.17; (3, 2) 0.14 |
| grow0 | mult | 1.1 | 0 | 7 | 0.53 | (1, 2) 0.23; (1, -2) 0.20; (2, -1) 0.19; (2, 1) 0.16; (3, -1) 0.09 |
| grow0 | warp | 1.1 | 1 | 5 | 0.44 | (1, -2) 0.36; (1, 2) 0.33; (3, 1) 0.12; (3, -2) 0.09; (3, -1) 0.08 |
| grow0 | drift | 1.7 | 0 | 8 | 0.52 | (2, 1) 0.27; (3, 1) 0.27; (1, -2) 0.25; (2, -1) 0.25; (3, -1) 0.25 |
| grow0 | week-year | 6.5 | 8 | 8 | 0.01 | (3, -1) 0.90; (3, 1) 0.89; (2, -1) 0.88; (2, 1) 0.84; (1, 2) 0.82 |
| grow0 | node | 3.8 | 4 | 8 | 0.17 | (1, 2) 0.62; (1, -2) 0.59; (3, 2) 0.51; (3, -2) 0.51; (3, 1) 0.43 |
| grow0 | shape | 6.5 | 8 | 8 | 0.00 | (2, 1) 0.94; (3, -1) 0.93; (3, 1) 0.93; (2, -1) 0.92; (3, -2) 0.72 |
| grow0 | amp | 4.5 | 4 | 8 | 0.02 | (3, -1) 0.95; (3, 1) 0.92; (2, 1) 0.91; (2, -1) 0.87; (1, -2) 0.34 |

### Trained cross terms C on 160 series

| arm | mean RMSSE | less C | median CPU s |
| --- | --- | --- | --- |
| A | 0.595 | +0.1657 (0.0110) | 0.3 |
| AY | 0.554 | +0.1243 (0.0112) | 0.3 |
| Fa | 0.483 | +0.0538 (0.0050) | 0.3 |
| FaY | 0.437 | +0.0078 (0.0032) | 0.3 |
| W2 k=1 | 0.491 | +0.0617 (0.0074) | 0.3 |
| W2 | 0.491 | +0.0618 (0.0074) | 0.3 |
| W2j | 0.466 | +0.0368 (0.0053) | 0.5 |
| W2s | 0.491 | +0.0618 (0.0074) | 0.4 |
| W2sj | 0.467 | +0.0376 (0.0055) | 0.4 |
| auto | 0.435 | +0.0055 (0.0034) | 0.8 |
| auto k=1 | 0.436 | +0.0068 (0.0034) | 0.3 |
| autoj | 0.428 | -0.0008 (0.0032) | 0.9 |
| autos | 0.435 | +0.0055 (0.0035) | 1.0 |
| autos k=1 | 0.436 | +0.0072 (0.0034) | 0.3 |
| grow0 | 0.435 | +0.0061 (0.0034) | 0.4 |
| K | 0.495 | +0.0654 (0.0087) | 0.4 |
| C | 0.429 |  | 1.4 |

## Electricity, exploration data, hourly, 48 hours: 11 series x 11 origins (RN12)

Standard errors over origins. "Fa day-year", C (day-year only) and TBATS are the cached forecasts of `rank_one_prototype.csv`. CPU: seconds beyond A for the arms in chains (W2-auto needs W2 first).

| arm | mean RMSSE | median | GEF14 | New England | less Fa | less Fa day-year | less A | head columns | shapes beyond A |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1.854 | 1.360 | 3.318 | 1.708 | +0.316 (0.113) | +0.268 (0.084) |  | 15 | 0 |
| AY | 1.855 | 1.344 | 3.325 | 1.708 | +0.317 (0.112) | +0.270 (0.082) | +0.001 (0.012) | 19 | 0 |
| W2 k=1 | 1.745 | 1.345 | 2.616 | 1.658 | +0.207 (0.073) | +0.159 (0.066) | -0.109 (0.104) | 63 | 0 |
| W2 | 1.753 | 1.356 | 2.633 | 1.665 | +0.215 (0.073) | +0.167 (0.071) | -0.101 (0.106) | 63 | 6 |
| W2j | 1.784 | 1.440 | 2.230 | 1.739 | +0.245 (0.133) | +0.198 (0.090) | -0.070 (0.062) | 63 | 8 |
| auto | 1.634 | 1.228 | 1.988 | 1.599 | +0.096 (0.065) | +0.049 (0.060) | -0.220 (0.115) | 114 | 15 |
| auto k=1 | 1.625 | 1.219 | 1.964 | 1.591 | +0.087 (0.068) | +0.039 (0.056) | -0.229 (0.113) | 114 | 0 |
| autoj | 1.661 | 1.178 | 1.974 | 1.630 | +0.123 (0.092) | +0.075 (0.072) | -0.193 (0.102) | 114 | 17 |
| W2s | 1.739 | 1.339 | 2.621 | 1.651 | +0.201 (0.072) | +0.154 (0.066) | -0.115 (0.102) | 63 | 12 |
| grow0 | 1.656 | 1.241 | 1.995 | 1.622 | +0.118 (0.062) | +0.071 (0.051) | -0.198 (0.112) | 113 | 0 |
| K | 1.856 | 1.494 | 3.176 | 1.723 | +0.317 (0.123) | +0.270 (0.101) | +0.002 (0.066) | 19 | 6 |
| Fa | 1.538 | 1.034 | 1.820 | 1.510 |  | -0.047 (0.070) | -0.316 (0.113) | 119 | 0 |
| FaY | 1.531 | 1.062 | 1.818 | 1.503 | -0.007 (0.013) | -0.054 (0.070) | -0.323 (0.115) | 123 | 0 |
| Fa6Y | 1.517 | 1.064 | 1.869 | 1.482 | -0.021 (0.028) | -0.069 (0.073) | -0.337 (0.118) | 163 | 0 |
| Fa day-year | 1.586 | 1.098 | 1.990 | 1.545 | +0.047 (0.070) |  | -0.268 (0.084) |  |  |
| C | 1.601 | 1.182 | 1.987 | 1.563 | +0.063 (0.082) | +0.016 (0.032) | -0.253 (0.097) |  |  |
| TBATS | 1.594 | 1.098 | 1.924 | 1.561 | +0.056 (0.045) | +0.009 (0.053) | -0.260 (0.085) |  |  |

Median CPU seconds: A 8.6, W2 3.8, W2j 8.4, auto 23.4, autoj 7.9, W2s 5.4, grow0 5.5, K 4.3

Nodes added, auto: mean 9.1, median 8, from 0 to 20

Nodes added, grow0: mean 8.9, median 7, from 0 to 20

W2: random starts at the best objective 0.05; series whose equally good starts differ in a shape by over 0.1: 0.09

W2s: random starts at the best objective 0.02; series whose equally good starts differ in a shape by over 0.1: 0.07

## Diagnosis (RN13)

hourly: 176 series; largest difference of the repeated grow0: 5e-06

| process | W2 k=1 j less W2 k=1 | W2j less W2 k=1 j | W2sj less W2 k=1 j | grow0j less grow0 | autoj less grow0j | auto less grow0 | grow0j less FaY |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | -0.0274 (0.0104) | -0.0067 (0.0063) | -0.0086 (0.0068) | +0.0064 (0.0042) | -0.0126 (0.0056) | -0.0059 (0.0036) | -0.0123 (0.0071) |
| all but node | -0.0244 (0.0113) | -0.0023 (0.0070) | -0.0048 (0.0075) | +0.0059 (0.0041) | -0.0075 (0.0048) | -0.0054 (0.0038) | -0.0071 (0.0078) |
| amp | -0.0041 (0.0460) | -0.0277 (0.0219) | -0.0520 (0.0264) | +0.0137 (0.0157) | -0.0021 (0.0109) | -0.0002 (0.0040) | -0.0335 (0.0294) |
| day-week | -0.0307 (0.0264) | +0.0346 (0.0246) | +0.0059 (0.0244) | +0.0008 (0.0059) | -0.0045 (0.0052) | -0.0041 (0.0037) | -0.0390 (0.0157) |
| day-year | +0.0108 (0.0227) | +0.0086 (0.0180) | +0.0066 (0.0164) | +0.0121 (0.0118) | -0.0257 (0.0175) | -0.0348 (0.0209) | +0.0083 (0.0241) |
| drift | -0.0207 (0.0143) | -0.0526 (0.0470) | +0.0127 (0.0281) | -0.0019 (0.0129) | -0.0902 (0.0461) | -0.0245 (0.0175) | +0.0660 (0.0330) |
| mult | -0.0021 (0.0022) | +0.0048 (0.0038) | +0.0073 (0.0039) | +0.0026 (0.0032) | +0.0007 (0.0053) | +0.0030 (0.0025) | -0.0019 (0.0058) |
| node | -0.0468 (0.0272) | -0.0344 (0.0123) | -0.0326 (0.0146) | +0.0097 (0.0168) | -0.0445 (0.0270) | -0.0085 (0.0107) | -0.0451 (0.0170) |
| none | -0.0074 (0.0041) | +0.0067 (0.0045) | -0.0007 (0.0015) | -0.0072 (0.0044) | +0.0031 (0.0045) | -0.0053 (0.0033) | +0.0014 (0.0059) |
| shape | -0.0628 (0.0361) | -0.0242 (0.0143) | -0.0146 (0.0212) | +0.0154 (0.0145) | -0.0024 (0.0062) | -0.0024 (0.0022) | +0.0055 (0.0163) |
| warp | -0.0070 (0.0087) | +0.0043 (0.0067) | +0.0071 (0.0036) | +0.0016 (0.0084) | +0.0120 (0.0112) | +0.0173 (0.0086) | +0.0022 (0.0029) |
| week-year | -0.0553 (0.0207) | +0.0065 (0.0074) | +0.0147 (0.0100) | -0.0031 (0.0051) | +0.0119 (0.0094) | +0.0102 (0.0060) | -0.0091 (0.0162) |

Process node, W2sj from four starts

| size | starts at the best, of 4 | equally good starts differ by over 0.1 | absolute log shape of the true node, median | 10% to 90% |
| --- | --- | --- | --- | --- |
| 0.015 | 1.88 | 0.38 | 0.92 | 0.82 to 1.32 |
| 0.06 | 2.12 | 0.62 | 1.17 | 0.84 to 1.71 |
| 0.2 | 2.50 | 0.75 | 1.19 | 0.83 to 1.56 |

Process shape: the search of K reaches the objective from the true start in 0.96 of 24 series
K true start less K: +0.0297 (0.0297)
K true start less FaY: +0.0616 (0.0303)
K less FaY: +0.0319 (0.0301)

daily: 1024 series; largest difference of the repeated grow0: 5e-06

| process | W2 k=1 j less W2 k=1 | W2j less W2 k=1 j | W2sj less W2 k=1 j | grow0j less grow0 | autoj less grow0j | auto less grow0 | grow0j less FaY |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | -0.0206 (0.0015) | -0.0034 (0.0006) | -0.0026 (0.0007) | -0.0018 (0.0006) | -0.0028 (0.0005) | -0.0011 (0.0003) | -0.0032 (0.0007) |
| all but node | -0.0184 (0.0016) | -0.0005 (0.0005) | +0.0002 (0.0006) | -0.0013 (0.0006) | -0.0002 (0.0004) | +0.0000 (0.0002) | -0.0014 (0.0007) |
| amp | -0.0246 (0.0042) | -0.0023 (0.0015) | +0.0001 (0.0017) | -0.0043 (0.0019) | +0.0011 (0.0006) | +0.0011 (0.0003) | -0.0039 (0.0019) |
| drift | +0.0041 (0.0013) | +0.0006 (0.0010) | +0.0003 (0.0011) | +0.0042 (0.0015) | -0.0027 (0.0015) | +0.0003 (0.0004) | +0.0038 (0.0015) |
| mult | +0.0027 (0.0013) | +0.0009 (0.0010) | -0.0015 (0.0015) | +0.0022 (0.0011) | -0.0003 (0.0010) | +0.0003 (0.0005) | +0.0006 (0.0012) |
| node | -0.0298 (0.0042) | -0.0158 (0.0024) | -0.0147 (0.0024) | -0.0040 (0.0015) | -0.0142 (0.0022) | -0.0062 (0.0011) | -0.0106 (0.0019) |
| none | +0.0012 (0.0010) | +0.0012 (0.0012) | -0.0003 (0.0010) | +0.0011 (0.0009) | -0.0007 (0.0010) | +0.0000 (0.0004) | +0.0015 (0.0011) |
| shape | -0.0288 (0.0029) | -0.0012 (0.0010) | -0.0005 (0.0012) | -0.0016 (0.0010) | -0.0014 (0.0009) | -0.0012 (0.0005) | -0.0041 (0.0013) |
| warp | +0.0007 (0.0013) | +0.0007 (0.0014) | +0.0006 (0.0014) | +0.0005 (0.0009) | +0.0009 (0.0013) | +0.0009 (0.0004) | +0.0011 (0.0011) |
| week-year | -0.0293 (0.0042) | +0.0003 (0.0012) | +0.0015 (0.0010) | -0.0024 (0.0016) | +0.0005 (0.0008) | -0.0002 (0.0006) | -0.0006 (0.0016) |

Process node, W2sj from four starts

| size | starts at the best, of 4 | equally good starts differ by over 0.1 | absolute log shape of the true node, median | 10% to 90% |
| --- | --- | --- | --- | --- |
| 0.015 | 1.86 | 0.41 | 1.05 | 0.44 to 1.89 |
| 0.06 | 2.53 | 0.64 | 1.14 | 0.79 to 1.75 |
| 0.2 | 2.72 | 0.66 | 1.12 | 0.92 to 1.52 |

Process shape: the search of K reaches the objective from the true start in 0.98 of 192 series
K true start less K: +0.0019 (0.0011)
K true start less FaY: +0.0132 (0.0033)
K less FaY: +0.0113 (0.0031)

# More training steps

## Design, fixed before any new result

The supervisor asked for this run in the words "More training steps", because many joint fits above stopped at the limit of 50 steps. **It departs, on that request, from the rule of the repository against changing step counts.** The results above, at the default limits, stay as they are. Learning rates, tolerances, ridge, bounds, starts, the patience and the largest number of nodes of the growth rule are unchanged.

**Which limit stopped the fits** (RN14, from the outputs of RN10 and RN12; share of training runs that took all 50 steps of the Levenberg-Marquardt training of `second_layer.py`, `MOST_STEPS`):

| stage | trained | hourly | daily | electricity |
| --- | --- | --- | --- | --- |
| W2 | layer 2 | 0.001 | 0.007 | 0.010 |
| W2s | layer 2, with locations | 0.045 | 0.011 | 0.035 |
| W2j | both layers | 0.331 | 0.160 | 0.909 |
| W2sj | both layers, with locations | 0.497 | 0.290 | |
| autoj | both layers after the growth | 0.247 | 0.210 | 0.570 |
| Fa, FaY, Fa6Y, W2 k=1, grow0 | nothing beyond A: one linear solve | | | |
| A, and the runs inside the growth of W2-auto | | not recorded | not recorded | not recorded |

In 45% (hourly), 23% (daily) and 98% (electricity) of the W2j fits at least one of the two starts was stopped. So the limit bound the arms that train both layers, and hardly W2. The control of W2-auto without warps (`grow0`) trains nothing, so more steps cannot change it except through A.

**Limits.** All limits on training steps are multiplied by 1 (repeated with the same code), 4 and 16: the 50 steps of the second layer; in arm A, from which every arm starts, the 50 evaluations of each fit of the search of the package and the 200 iterations of its final L-BFGS. The same multiple holds for every arm. The package is not edited: the study code passes the limits.

**Arms.** A, AY, Fa, FaY, Fa6Y, W2, W2-auto (`auto`), `grow0`; and, because the limit binds in joint training, W2j and `autoj` with their controls: "W2 k=1 j" and `grow0j`, the same nodes without warps and layer 1 trained. Left out: W2s, W2sj, `autos`, K and C.

**Measures.** Per arm and limit: mean RMSSE; paired differences with standard errors (simulation over series, electricity over origins), above all `auto` less `grow0`, `autoj` less `grow0j`, `auto` and `autoj` less Fa; share of fits with a run stopped by the limit; the scaled gradient at the end, the largest of |g_i| / sqrt(J_ii f) over the trained parameters (0 at a minimum); the drop of the training objective from one limit to the next; agreement of the starts; CPU seconds.

**Series.** Those of the main run (seed 20261231), all processes, sizes and noises in equal numbers; the number of replications is set from the CPU time of a pilot with the pilot seed. Electricity: the same 121 fits of `explore_hourly.csv`.

**Reuse.** The training is deterministic. A stage that did not meet a lower limit, and whose inputs did not change, gives the same result at a higher one and is taken over, with its CPU time. RN14 checks this on 23 series against a run at 16 alone: no difference. At limit 1 the code repeats the RMSSE of RN10 and RN13 within rounding (5e-6).

**Size, fixed after the pilot (RN15; its CPU times and counts of stopped runs only).** The first two of the four replications of the main run hourly (176 series, those of RN13), all 16 daily (1,024 series), all 121 fits of electricity; the three limits on every one of them, so the limit 16 needs no subset. 12 workers. Cut for time: two hourly replications of the main run, and the arms named above.

## Results (RN16 simulation, RN17 its tables, RN18 electricity)

No fit failed. Everything is in `RN17/steps.md` and in the output of RN18; the main tables are below. Limit 1 repeats the earlier numbers.

**More steps change nothing that matters.** With 16 times the steps almost no run stops at the limit, and every conclusion above stands.

* **Convergence.** Fits with a W2j run stopped by the limit: hourly 45% at 1, 7% at 4, 0.6% at 16; daily 22%, 2%, 0.5%; electricity 98%, 54%, 7%. `autoj`: electricity 57%, 10%, 0; hourly 26%, 1%, 0. Arm A was limited too, which had not been recorded: in 41% of the hourly, 11% of the daily and 40% of the electricity fits at least one of the many small fits of the search of the package stopped at 50 evaluations. It does not matter: the mean RMSSE of A changes by at most 0.0004.
* **Do the warps of the second layer add anything to the same nodes without them?** Only what they added before. At limit 16, `auto` less `grow0`: hourly -0.0055 (0.0037), daily -0.0011 (0.0003), electricity -0.020 (0.017). With both layers trained, `autoj` less `grow0j`: hourly -0.010 (0.006), daily -0.0027 (0.0006), electricity -0.023 (0.028). Without the process node, whose truth is a warped combined angle: hourly -0.005 (0.004) and -0.005 (0.005), daily +0.0001 (0.0002) and -0.0001 (0.0004). On node: `autoj` less `grow0j` -0.046 (0.028) hourly and -0.014 (0.002) daily.
* **Does W2-auto beat Fa on the electricity data?** No. `auto` less Fa is +0.096 (0.065) at 1 and +0.098 (0.065) at 16; `autoj` less Fa +0.123 (0.092) and +0.116 (0.087). The point estimates favour Fa; the errors do not exclude equality.
* **In the simulation** W2-auto stays ahead of Fa (hourly -0.023 (0.006), daily -0.044 (0.002)), and so does the control without warps (-0.018 (0.006), -0.042 (0.001)).
* **From limit to limit** the mean RMSSE of any arm moves by at most 0.003 hourly and 0.0003 daily. From 4 to 16 it moves by at most 0.0011 hourly. On electricity the arms with two nodes per pair and joint training still move: "W2 k=1 j" +0.034 (0.034) from 1 to 16, W2j +0.015 (0.027) from 4 to 16. All moves on electricity are within about two standard errors, and none goes clearly in the direction of better forecasts.
* **The shapes are not better identified.** Starts other than the best that reach the best objective, W2j: hourly 17% at 1 and 20% at 16, daily 42% and 43%, electricity 10% and 13%; W2 is unchanged (6%, 40%, 5%).
* **Cost.** Mean CPU seconds at 16 against 1: W2j 83 against 70 hourly and 84 against 33 on electricity; `autoj` 156 against 145 and 107 against 88; Fa is A and one solve (42 and 13).

**The recommendation above is unchanged:** no second warp layer; all blocks of cross terms by the held-clock solve.

Limits of this run:

* "Converged" means that a step lowered the objective by less than 1e-7 of it (tolerance not changed) or that no step lowered it. On electricity 10% of the W2j fits still end with a scaled gradient above 0.025, and 7% at the limit, so W2j is not fully converged there; `autoj` is, by this rule.
* The scaled gradient shows the same: on electricity its median falls from 0.0087 to 0.0024 for W2j, from 0.0054 to 0.0002 for "W2 k=1 j" and from 0.0032 to 0.0019 for `autoj`; in the simulation it hardly moves.
* `autoj` trains the clocks with the cross terms and Fa does not; no arm trains the clocks with all blocks of Fa here (C did, on 8 hourly and 160 daily series).
* The growth rule still stops at 20 nodes; this is a limit on the size of the model, not on steps.
* The objective of arms that start from a changed A, or select another number of nodes, can rise with the limit; the drops in the runs are therefore not all positive.
* Hourly 176 of the 352 series; W2s, W2sj, `autos`, K and C were not repeated. The runs took 2.9 hours with up to 12 workers, fewer while other jobs needed the cores.

### More steps: mean RMSSE

| data | limit | A | Fa | FaY | W2 k=1 | W2 | W2 k=1 j | W2j | grow0 | auto | grow0j | autoj |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hourly | 1 | 1.097 | 0.870 | 0.871 | 1.001 | 0.999 | 0.973 | 0.967 | 0.852 | 0.846 | 0.858 | 0.846 |
| hourly | 4 | 1.096 | 0.870 | 0.870 | 1.001 | 0.999 | 0.975 | 0.968 | 0.852 | 0.846 | 0.857 | 0.847 |
| hourly | 16 | 1.096 | 0.870 | 0.870 | 1.001 | 0.999 | 0.976 | 0.967 | 0.852 | 0.846 | 0.857 | 0.847 |
| daily | 1 | 0.607 | 0.489 | 0.448 | 0.501 | 0.500 | 0.480 | 0.477 | 0.447 | 0.446 | 0.445 | 0.442 |
| daily | 4 | 0.607 | 0.489 | 0.448 | 0.501 | 0.500 | 0.480 | 0.477 | 0.447 | 0.446 | 0.445 | 0.442 |
| daily | 16 | 0.607 | 0.489 | 0.448 | 0.501 | 0.500 | 0.480 | 0.477 | 0.447 | 0.446 | 0.445 | 0.442 |
| electricity | 1 | 1.854 | 1.538 | 1.531 | 1.745 | 1.753 | 1.780 | 1.784 | 1.656 | 1.634 | 1.671 | 1.661 |
| electricity | 4 | 1.854 | 1.538 | 1.531 | 1.745 | 1.753 | 1.813 | 1.773 | 1.656 | 1.635 | 1.677 | 1.654 |
| electricity | 16 | 1.854 | 1.538 | 1.531 | 1.745 | 1.753 | 1.814 | 1.787 | 1.656 | 1.636 | 1.677 | 1.654 |

### More steps: paired differences (standard error); negative: the first arm is better

| data | limit | auto less grow0 | autoj less grow0j | W2 less W2 k=1 | W2j less W2 k=1 j | auto less Fa | autoj less Fa | grow0 less Fa | grow0j less Fa | W2 less Fa | W2j less Fa | autoj less auto | autoj less FaY |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hourly | 1 | -0.0059 (0.0036) | -0.0126 (0.0056) | -0.0020 (0.0017) | -0.0067 (0.0063) | -0.0240 (0.0063) | -0.0243 (0.0068) | -0.0182 (0.0060) | -0.0117 (0.0071) | +0.1288 (0.0175) | +0.0966 (0.0156) | -0.0003 (0.0045) | -0.0249 (0.0068) |
| hourly | 4 | -0.0055 (0.0037) | -0.0104 (0.0058) | -0.0023 (0.0017) | -0.0072 (0.0065) | -0.0234 (0.0062) | -0.0234 (0.0067) | -0.0179 (0.0060) | -0.0129 (0.0070) | +0.1286 (0.0175) | +0.0978 (0.0157) | +0.0001 (0.0044) | -0.0239 (0.0067) |
| hourly | 16 | -0.0055 (0.0037) | -0.0104 (0.0058) | -0.0023 (0.0017) | -0.0087 (0.0065) | -0.0234 (0.0062) | -0.0234 (0.0067) | -0.0179 (0.0060) | -0.0129 (0.0070) | +0.1286 (0.0175) | +0.0973 (0.0156) | +0.0001 (0.0044) | -0.0239 (0.0067) |
| daily | 1 | -0.0011 (0.0003) | -0.0028 (0.0005) | -0.0004 (0.0001) | -0.0034 (0.0006) | -0.0436 (0.0015) | -0.0470 (0.0016) | -0.0424 (0.0014) | -0.0442 (0.0015) | +0.0112 (0.0027) | -0.0123 (0.0020) | -0.0035 (0.0006) | -0.0060 (0.0008) |
| daily | 4 | -0.0011 (0.0003) | -0.0028 (0.0006) | -0.0004 (0.0001) | -0.0036 (0.0007) | -0.0436 (0.0015) | -0.0470 (0.0016) | -0.0425 (0.0014) | -0.0442 (0.0015) | +0.0110 (0.0026) | -0.0127 (0.0019) | -0.0034 (0.0006) | -0.0059 (0.0008) |
| daily | 16 | -0.0011 (0.0003) | -0.0027 (0.0006) | -0.0004 (0.0001) | -0.0034 (0.0007) | -0.0436 (0.0015) | -0.0470 (0.0016) | -0.0425 (0.0014) | -0.0442 (0.0015) | +0.0109 (0.0026) | -0.0127 (0.0019) | -0.0034 (0.0006) | -0.0059 (0.0008) |
| electricity | 1 | -0.0220 (0.0165) | -0.0104 (0.0303) | +0.0082 (0.0068) | +0.0035 (0.0453) | +0.0961 (0.0654) | +0.1227 (0.0924) | +0.1181 (0.0620) | +0.1331 (0.0737) | +0.2148 (0.0731) | +0.2454 (0.1330) | +0.0266 (0.0485) | +0.1298 (0.0874) |
| electricity | 4 | -0.0214 (0.0165) | -0.0235 (0.0282) | +0.0079 (0.0068) | -0.0402 (0.0258) | +0.0967 (0.0655) | +0.1157 (0.0873) | +0.1181 (0.0620) | +0.1392 (0.0729) | +0.2146 (0.0730) | +0.2347 (0.1291) | +0.0190 (0.0437) | +0.1227 (0.0819) |
| electricity | 16 | -0.0198 (0.0165) | -0.0233 (0.0280) | +0.0079 (0.0068) | -0.0266 (0.0316) | +0.0982 (0.0654) | +0.1159 (0.0872) | +0.1181 (0.0620) | +0.1392 (0.0729) | +0.2146 (0.0730) | +0.2492 (0.1382) | +0.0176 (0.0435) | +0.1229 (0.0816) |

### More steps: share of fits with a training run stopped by the limit, of the stage itself (share of all its runs)

| data | limit | W2 | W2j | auto | autoj | W2 k=1 j | grow0 | grow0j | A search | A polish |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hourly | 1 | 0.006 (0.001) | 0.455 (0.315) | 0.136 (0.014) | 0.256 (0.256) | 0.278 (0.278) | 0.000 (0.000) | 0.085 (0.085) | 0.415 (0.013) | 0.085 (0.085) |
| hourly | 4 | 0.000 (0.000) | 0.074 (0.043) | 0.006 (0.000) | 0.011 (0.011) | 0.080 (0.080) | 0.000 (0.000) | 0.011 (0.011) | 0.051 (0.001) | 0.011 (0.011) |
| hourly | 16 | 0.000 (0.000) | 0.006 (0.003) | 0.000 (0.000) | 0.000 (0.000) | 0.006 (0.006) | 0.000 (0.000) | 0.000 (0.000) | 0.006 (0.000) | 0.006 (0.006) |
| daily | 1 | 0.020 (0.007) | 0.223 (0.154) | 0.199 (0.020) | 0.207 (0.207) | 0.118 (0.118) | 0.000 (0.000) | 0.034 (0.034) | 0.112 (0.011) | 0.023 (0.023) |
| daily | 4 | 0.001 (0.000) | 0.022 (0.014) | 0.043 (0.004) | 0.040 (0.040) | 0.017 (0.017) | 0.000 (0.000) | 0.001 (0.001) | 0.024 (0.002) | 0.004 (0.004) |
| daily | 16 | 0.000 (0.000) | 0.005 (0.002) | 0.009 (0.001) | 0.006 (0.006) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.010 (0.001) | 0.000 (0.000) |
| electricity | 1 | 0.041 (0.010) | 0.983 (0.909) | 0.198 (0.018) | 0.570 (0.570) | 0.876 (0.876) | 0.000 (0.000) | 0.306 (0.306) | 0.405 (0.007) | 0.058 (0.058) |
| electricity | 4 | 0.000 (0.000) | 0.537 (0.343) | 0.033 (0.003) | 0.099 (0.099) | 0.198 (0.198) | 0.000 (0.000) | 0.025 (0.025) | 0.033 (0.001) | 0.017 (0.017) |
| electricity | 16 | 0.000 (0.000) | 0.074 (0.037) | 0.008 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.017 (0.001) | 0.008 (0.008) |

### More steps: scaled gradient at the end, median, 90% point

| data | limit | W2 | W2 k=1 j | W2j | auto | grow0j | autoj |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hourly | 1 | 3.8e-04, 1.6e-03 | 1.5e-04, 3.8e-03 | 9.8e-04, 5.7e-03 | 6.8e-04, 3.9e-03 | 1.1e-04, 6.9e-04 | 1.2e-03, 7.5e-03 |
| hourly | 4 | 3.8e-04, 1.5e-03 | 1.5e-04, 3.1e-03 | 8.6e-04, 4.1e-03 | 6.8e-04, 3.3e-03 | 1.1e-04, 2.2e-04 | 1.1e-03, 8.3e-03 |
| hourly | 16 | 3.8e-04, 1.5e-03 | 1.5e-04, 2.2e-03 | 7.8e-04, 3.9e-03 | 6.9e-04, 3.3e-03 | 1.1e-04, 2.1e-04 | 1.1e-03, 8.3e-03 |
| daily | 1 | 1.1e-04, 7.4e-04 | 1.1e-04, 2.8e-03 | 2.9e-04, 5.7e-03 | 4.0e-04, 5.9e-03 | 8.3e-05, 3.5e-04 | 8.7e-04, 1.0e-02 |
| daily | 4 | 1.1e-04, 7.5e-04 | 1.1e-04, 1.2e-03 | 2.1e-04, 3.2e-03 | 4.0e-04, 5.9e-03 | 8.2e-05, 2.8e-04 | 7.5e-04, 7.9e-03 |
| daily | 16 | 1.1e-04, 7.4e-04 | 1.1e-04, 1.1e-03 | 2.1e-04, 3.1e-03 | 4.0e-04, 6.4e-03 | 8.2e-05, 2.8e-04 | 7.2e-04, 8.0e-03 |
| electricity | 1 | 3.6e-04, 2.3e-03 | 5.4e-03, 2.9e-02 | 8.7e-03, 3.5e-02 | 4.4e-04, 3.4e-03 | 1.7e-04, 1.1e-02 | 3.2e-03, 2.7e-02 |
| electricity | 4 | 3.4e-04, 2.3e-03 | 2.1e-04, 2.2e-02 | 3.0e-03, 2.6e-02 | 4.4e-04, 4.0e-03 | 1.5e-04, 2.7e-03 | 2.0e-03, 1.3e-02 |
| electricity | 16 | 3.4e-04, 2.3e-03 | 2.0e-04, 2.2e-02 | 2.4e-03, 2.5e-02 | 4.4e-04, 4.0e-03 | 1.5e-04, 2.7e-03 | 1.9e-03, 1.1e-02 |

### More steps: change of the mean RMSSE with the limit, same arm (standard error)

| data | limit | A | Fa | W2 | W2 k=1 j | W2j | grow0 | auto | grow0j | autoj |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hourly | 4 less 1 | -0.0004 (0.0004) | -0.0002 (0.0001) | -0.0003 (0.0002) | +0.0015 (0.0016) | +0.0010 (0.0015) | +0.0001 (0.0001) | +0.0004 (0.0006) | -0.0014 (0.0010) | +0.0008 (0.0016) |
| hourly | 16 less 1 | -0.0004 (0.0004) | -0.0002 (0.0001) | -0.0003 (0.0002) | +0.0026 (0.0019) | +0.0005 (0.0014) | +0.0001 (0.0001) | +0.0004 (0.0006) | -0.0014 (0.0010) | +0.0008 (0.0016) |
| hourly | 16 less 4 | -0.0000 (0.0000) | -0.0000 (0.0000) | +0.0000 (0.0000) | +0.0011 (0.0008) | -0.0005 (0.0008) | -0.0000 (0.0000) | -0.0000 (0.0000) | -0.0000 (0.0001) | -0.0000 (0.0000) |
| daily | 4 less 1 | -0.0000 (0.0001) | +0.0002 (0.0002) | -0.0000 (0.0001) | +0.0000 (0.0003) | -0.0002 (0.0004) | +0.0001 (0.0002) | +0.0002 (0.0002) | +0.0002 (0.0002) | +0.0003 (0.0002) |
| daily | 16 less 1 | -0.0000 (0.0001) | +0.0002 (0.0002) | -0.0000 (0.0001) | -0.0001 (0.0004) | -0.0002 (0.0004) | +0.0001 (0.0002) | +0.0002 (0.0002) | +0.0002 (0.0002) | +0.0003 (0.0002) |
| daily | 16 less 4 | +0.0000 (0.0000) | +0.0000 (0.0000) | -0.0000 (0.0000) | -0.0001 (0.0001) | -0.0000 (0.0000) | -0.0000 (0.0000) | +0.0000 (0.0000) | -0.0000 (0.0000) | +0.0000 (0.0001) |
| electricity | 4 less 1 | -0.0000 (0.0000) | -0.0000 (0.0000) | -0.0002 (0.0002) | +0.0330 (0.0331) | -0.0107 (0.0212) | +0.0000 (0.0000) | +0.0006 (0.0005) | +0.0060 (0.0035) | -0.0071 (0.0087) |
| electricity | 16 less 1 | -0.0000 (0.0000) | -0.0000 (0.0000) | -0.0002 (0.0002) | +0.0339 (0.0342) | +0.0038 (0.0357) | +0.0000 (0.0000) | +0.0021 (0.0020) | +0.0060 (0.0035) | -0.0069 (0.0091) |
| electricity | 16 less 4 | -0.0000 (0.0000) | -0.0000 (0.0000) | -0.0000 (0.0000) | +0.0009 (0.0038) | +0.0145 (0.0267) | +0.0000 (0.0000) | +0.0015 (0.0015) | +0.0000 (0.0000) | +0.0002 (0.0009) |

### More steps: agreement of the starts (W2: four, W2j: two)

| data | limit | arm | other starts at the best | fits whose equally good starts differ in a shape by over 0.1 |
| --- | --- | --- | --- | --- |
| hourly | 1 | W2 | 0.062 | 0.125 |
| hourly | 1 | W2j | 0.170 | 0.165 |
| hourly | 4 | W2 | 0.061 | 0.125 |
| hourly | 4 | W2j | 0.193 | 0.193 |
| hourly | 16 | W2 | 0.061 | 0.125 |
| hourly | 16 | W2j | 0.199 | 0.193 |
| daily | 1 | W2 | 0.403 | 0.036 |
| daily | 1 | W2j | 0.419 | 0.299 |
| daily | 4 | W2 | 0.404 | 0.037 |
| daily | 4 | W2j | 0.427 | 0.300 |
| daily | 16 | W2 | 0.404 | 0.037 |
| daily | 16 | W2j | 0.427 | 0.300 |
| electricity | 1 | W2 | 0.050 | 0.091 |
| electricity | 1 | W2j | 0.099 | 0.091 |
| electricity | 4 | W2 | 0.047 | 0.083 |
| electricity | 4 | W2j | 0.099 | 0.074 |
| electricity | 16 | W2 | 0.047 | 0.083 |
| electricity | 16 | W2j | 0.132 | 0.099 |

### More steps: CPU seconds of a fit, all its stages, with up to 12 fits at a time: median, mean

| data | limit | W2 | W2 k=1 j | W2j | grow0 | auto | grow0j | autoj | A |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hourly | 1 | 44.75, 50.88 | 41.66, 46.96 | 64.70, 69.72 | 50.71, 56.65 | 98.89, 126.40 | 57.80, 63.11 | 116.03, 144.80 | 35.39, 41.04 |
| hourly | 4 | 45.87, 51.34 | 45.37, 51.34 | 68.57, 79.18 | 51.90, 56.76 | 99.49, 133.90 | 58.38, 64.03 | 121.82, 156.16 | 35.78, 41.43 |
| hourly | 16 | 44.88, 51.74 | 45.08, 56.88 | 68.38, 82.62 | 52.21, 57.19 | 99.49, 133.23 | 58.84, 64.76 | 121.82, 155.73 | 34.99, 41.83 |
| daily | 1 | 0.32, 0.34 | 0.30, 0.32 | 0.43, 0.46 | 0.36, 0.38 | 0.76, 0.81 | 0.41, 0.43 | 0.91, 0.95 | 0.26, 0.28 |
| daily | 4 | 0.33, 0.37 | 0.30, 0.35 | 0.45, 0.51 | 0.37, 0.40 | 0.77, 0.92 | 0.41, 0.46 | 0.94, 1.14 | 0.26, 0.30 |
| daily | 16 | 0.33, 0.39 | 0.30, 0.38 | 0.45, 0.55 | 0.37, 0.43 | 0.77, 1.02 | 0.41, 0.48 | 0.94, 1.30 | 0.26, 0.33 |
| electricity | 1 | 18.10, 18.93 | 17.71, 18.27 | 32.65, 33.15 | 20.79, 22.16 | 59.24, 74.58 | 26.31, 28.98 | 72.63, 88.46 | 11.41, 12.19 |
| electricity | 4 | 17.57, 19.20 | 25.42, 26.36 | 53.90, 57.62 | 20.28, 22.26 | 59.24, 79.86 | 28.97, 32.08 | 86.34, 102.57 | 10.72, 12.33 |
| electricity | 16 | 17.81, 19.77 | 25.42, 30.22 | 69.91, 84.31 | 20.35, 22.86 | 59.24, 82.26 | 28.97, 32.90 | 87.19, 107.08 | 10.83, 12.94 |

### More steps: differences by group at limit 16

| data | group | limit | auto less grow0 | autoj less grow0j | W2 less W2 k=1 | W2j less W2 k=1 j | auto less Fa | autoj less Fa | grow0 less Fa | grow0j less Fa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hourly | all but node | 16 | -0.0051 (0.0040) | -0.0048 (0.0049) | -0.0022 (0.0019) | -0.0049 (0.0072) | -0.0169 (0.0065) | -0.0125 (0.0063) | -0.0119 (0.0065) | -0.0077 (0.0076) |
| hourly | amp | 16 | +0.0040 (0.0074) | +0.0047 (0.0162) | -0.0003 (0.0020) | -0.0380 (0.0227) | -0.0401 (0.0247) | -0.0257 (0.0226) | -0.0441 (0.0250) | -0.0303 (0.0289) |
| hourly | day-week | 16 | -0.0050 (0.0037) | -0.0028 (0.0050) | -0.0193 (0.0101) | +0.0344 (0.0244) | -0.0457 (0.0169) | -0.0435 (0.0171) | -0.0407 (0.0165) | -0.0407 (0.0156) |
| hourly | day-year | 16 | -0.0350 (0.0210) | -0.0292 (0.0161) | -0.0006 (0.0027) | +0.0033 (0.0173) | -0.0394 (0.0159) | -0.0200 (0.0152) | -0.0044 (0.0177) | +0.0092 (0.0243) |
| hourly | drift | 16 | -0.0227 (0.0158) | -0.0671 (0.0422) | +0.0103 (0.0097) | -0.0534 (0.0474) | +0.0469 (0.0217) | -0.0052 (0.0306) | +0.0696 (0.0284) | +0.0619 (0.0309) |
| hourly | mult | 16 | +0.0030 (0.0025) | +0.0007 (0.0053) | +0.0024 (0.0025) | +0.0047 (0.0039) | -0.0011 (0.0100) | -0.0008 (0.0097) | -0.0040 (0.0077) | -0.0015 (0.0047) |
| hourly | node | 16 | -0.0085 (0.0107) | -0.0460 (0.0282) | -0.0025 (0.0040) | -0.0332 (0.0120) | -0.0646 (0.0183) | -0.0923 (0.0245) | -0.0561 (0.0124) | -0.0464 (0.0175) |
| hourly | none | 16 | -0.0053 (0.0033) | +0.0031 (0.0045) | -0.0035 (0.0033) | +0.0067 (0.0045) | +0.0068 (0.0075) | +0.0080 (0.0082) | +0.0120 (0.0086) | +0.0048 (0.0063) |
| hourly | shape | 16 | -0.0037 (0.0022) | +0.0027 (0.0068) | +0.0000 (0.0016) | -0.0282 (0.0161) | -0.0122 (0.0105) | -0.0001 (0.0119) | -0.0086 (0.0098) | -0.0028 (0.0144) |
| hourly | warp | 16 | +0.0171 (0.0087) | +0.0115 (0.0111) | +0.0047 (0.0021) | +0.0043 (0.0067) | +0.0197 (0.0143) | +0.0156 (0.0115) | +0.0026 (0.0091) | +0.0041 (0.0032) |
| hourly | week-year | 16 | +0.0102 (0.0060) | +0.0116 (0.0093) | +0.0016 (0.0013) | +0.0102 (0.0077) | +0.0061 (0.0141) | +0.0045 (0.0168) | -0.0041 (0.0131) | -0.0071 (0.0157) |
| daily | all but node | 16 | +0.0001 (0.0002) | -0.0001 (0.0004) | +0.0001 (0.0001) | -0.0006 (0.0005) | -0.0418 (0.0016) | -0.0433 (0.0017) | -0.0420 (0.0016) | -0.0432 (0.0017) |
| daily | amp | 16 | +0.0011 (0.0003) | +0.0012 (0.0006) | +0.0000 (0.0001) | -0.0032 (0.0015) | -0.0432 (0.0033) | -0.0476 (0.0034) | -0.0444 (0.0032) | -0.0488 (0.0034) |
| daily | drift | 16 | +0.0001 (0.0003) | -0.0029 (0.0018) | +0.0003 (0.0002) | +0.0005 (0.0010) | -0.0313 (0.0043) | -0.0300 (0.0045) | -0.0314 (0.0043) | -0.0270 (0.0046) |
| daily | mult | 16 | +0.0003 (0.0005) | -0.0003 (0.0010) | +0.0003 (0.0003) | +0.0008 (0.0009) | -0.0406 (0.0040) | -0.0390 (0.0039) | -0.0409 (0.0041) | -0.0387 (0.0039) |
| daily | node | 16 | -0.0062 (0.0011) | -0.0140 (0.0022) | -0.0027 (0.0006) | -0.0160 (0.0028) | -0.0512 (0.0036) | -0.0629 (0.0042) | -0.0450 (0.0034) | -0.0489 (0.0034) |
| daily | none | 16 | +0.0002 (0.0004) | -0.0005 (0.0010) | -0.0002 (0.0003) | +0.0012 (0.0012) | -0.0381 (0.0057) | -0.0379 (0.0056) | -0.0382 (0.0057) | -0.0374 (0.0057) |
| daily | shape | 16 | -0.0013 (0.0005) | -0.0015 (0.0009) | -0.0001 (0.0002) | -0.0013 (0.0011) | -0.0504 (0.0037) | -0.0522 (0.0038) | -0.0491 (0.0036) | -0.0506 (0.0037) |
| daily | warp | 16 | +0.0009 (0.0004) | +0.0009 (0.0013) | +0.0001 (0.0004) | +0.0009 (0.0014) | -0.0328 (0.0061) | -0.0322 (0.0061) | -0.0337 (0.0060) | -0.0332 (0.0060) |
| daily | week-year | 16 | +0.0002 (0.0005) | +0.0007 (0.0010) | +0.0002 (0.0001) | +0.0010 (0.0012) | -0.0401 (0.0035) | -0.0415 (0.0038) | -0.0402 (0.0035) | -0.0422 (0.0037) |
| electricity | GEF14 | 16 | -0.0065 (0.0449) | +0.0035 (0.0764) | +0.0142 (0.0283) | -0.0602 (0.1196) | +0.1690 (0.1140) | +0.1520 (0.1145) | +0.1755 (0.1212) | +0.1485 (0.1028) |
| electricity | New England | 16 | -0.0212 (0.0167) | -0.0260 (0.0286) | +0.0073 (0.0077) | -0.0232 (0.0399) | +0.0911 (0.0746) | +0.1123 (0.0977) | +0.1123 (0.0738) | +0.1382 (0.0825) |
