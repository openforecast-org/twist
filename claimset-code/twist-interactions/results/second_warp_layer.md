# A second layer of warps for the interactions of seasonal cycles in TwistTS

Exploration for Q1 of the study `twist-interactions` (lab record). The model code of the package is unchanged. Code: `claimset-code/twist-interactions/` (`second_layer.py` the prototype, `check_layers.py`, `dgp.py`, `simulate_layers.py`, `evaluate_layers.py`, `electricity_layers.py`).

<!-- findings -->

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
