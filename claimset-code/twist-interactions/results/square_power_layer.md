# A second layer that mixes signals and squares them, or raises them to a power, in TwistTS

Prototype in study code; the package is unchanged. The supervisor proposed the design ("What if instead of tan, we use square as a function for the second layer? Or a power function?") and agreed to the test. Lab record: study `twist-interactions`, question Q1, exploration only.

## Findings

Limit on training steps: 4 times the default, unless said. Differences are paired, standard errors in brackets; negative is better. Everything is exploratory.

* **Square works. Three nodes give the accuracy of Full in the simulation, and about the same on electricity, where the comparison is not precise.** Square 3 less Full: hourly -0.006 (0.006), 1.5 years hourly -0.016 (0.008), four cycles -0.001 (0.010), electricity +0.019 (0.088). Mean / median RMSSE on electricity: Square 3 1.558 / 1.108, Square-auto 1.585 / 1.136, Full 1.538 / 1.034, TBATS 1.594 / 1.098, Grown 1.656 / 1.241, Basic 1.854 / 1.360.
* On daily data Square 3 is far ahead of Full (-0.044 (0.002)), but only because its head has the yearly harmonics. With the same head (Full+) the difference is +0.001 (0.001), and +0.005 (0.002) on 1.5 years.
* **One node is not enough, two nearly are in the simulation, electricity needs three or more.** Square 1 less Full is +0.061 (0.015) hourly and +0.370 (0.185) on electricity, where it is no better than Basic. On electricity Square 3 has the point estimate of Full with a wide error; from five nodes the match is close (Square 6 less Full -0.005 (0.021)), and by then the nodes have as many trained numbers (102) as Full has products (104).
* **Parameters.** Square 3 has 51 trained mixing weights and 3 head weights in place of the 104 products of Full with three cycles, and 63 and 3 in place of 176 with four. So for four cycles it needs about a third, for three about half. **Daily, with two cycles, it saves nothing:** 27 and 3 against 24. For a fixed number of nodes the count grows in proportion to the signals, that of Full with the square of the number of cycles.
* **Cost: Square is slower than Full, not faster.** Full is one linear solve after Basic. Square-auto, with four starts for each of three sizes, adds 34 CPU seconds hourly to the 47 of Basic, 21 to 14 on electricity and 38 to 191 with four cycles. The time added hardly grows from three cycles to four.
* **Power does not earn its exponent.** One power node less one square node: hourly +0.021 (0.011), daily +0.002 (0.001), four cycles -0.006 (0.020), electricity -0.058 (0.032); one power node is worse than Full by +0.083 (0.020) hourly and +0.311 (0.173) on electricity. Three power nodes against three square nodes: daily 0.000 (0.001), electricity +0.038 (0.050), at the default limit hourly -0.006 (0.006) and four cycles -0.014 (0.021). They cost 3 to 13 times the training time of the squares, and 97% of them on electricity are still at the limit with 4 times the steps.
* **The exponent is not identified.** Its median is 1.5 to 7 depending on the data, 30% to 60% of the values lie on a bound (0.1 or 10), at most 8% are within 10% of 2, and among the four starts of one series the largest exponent is typically 21 to 100 times the smallest.
* **Agreement of the starts, Square 3:** 82% to 95% of the other starts come within 1% of the gain of the best (four cycles 86%, 1.5 years hourly 78%). Their forecasts differ from those of the best by a median of 0.01 to 0.03 RMSSE in the simulation, but by **0.23 on electricity, also when the training error is the same** (0.22). Power: 17% to 52% of the starts.
* **Number of nodes.** Square-auto is as good as always three (hourly 0.000 (0.003), electricity +0.028 (0.018)), so the rule saves nodes, not errors. It takes three in 50% to 79% of the fits and none in 0 to 17%. Without a true interaction of cycles (none, warp, mult, drift; hourly, 4 series each) three nodes are at most 0.003 worse than Basic. Allowed up to eight nodes it takes 5.5 on electricity and is no better there.
* **Training layer 1 too** (Square-auto joint less Square-auto): hourly -0.013 (0.007), four cycles -0.056 (0.023), electricity -0.017 (0.039), daily +0.001 (0.000), 1.5 years daily +0.008 (0.002). Without nodes it does nothing, so the clocks of Basic are not the best ones for the nodes. It is the candidate for long hourly data only.
* **Against Grown:** hourly +0.014 (0.008), daily -0.001 (0.001), electricity -0.071 (0.073). Square loses to Full and Grown where the truth is a warped combined angle ("node"), which needs many products, and to Grown for day-week.
* **Limits.** At the default limit the best run of Square 3 is stopped in 14% to 23% of the fits, at 4 times in at most 2%; the mean RMSSE moves by at most 0.002. Power: 46% to 66% at the default, 12% to 39% at 4 times, and it does move (one node on electricity from 1.880 to 1.850, three from 1.651 to 1.595).

## Recommendation, for the supervisor to decide

* **Take the square forward, drop the power.** Square-auto with at most three nodes, layer 1 held and the level recomputed does what was wanted: the layer mixes the signals itself, with nothing listed by hand except the harmonics, and reaches the accuracy of Full in these simulations and TBATS on electricity (-0.009 (0.074)).
* **Not yet a default.** Its case over Full is a design without a list of interactions, and fewer numbers from three cycles on; it is not more accurate and it is slower. If accuracy per CPU second is the only criterion, Full remains the choice.

**Weaknesses**

* The electricity result does not show equality with Full: the standard error (0.088) is over a quarter of the whole gain of Full over Basic (0.316). On GEF14, one of the 11 series, Square 3 is worse than Full (1.964 against 1.820). Ten of the series are from New England and close to each other.
* On electricity the forecasts depend on the start, as above. Four starts are part of the method, not a check.
* The simulated interactions are mostly one or two products per pair of cycles, which suits two or three squares.
* Two weights with the same products give the same node, and several nodes can be rotated: the mixing weights must not be interpreted.
* The nodes also hold squares of signals of the same cycle, higher harmonics of day and week that Full lacks; how much of the result comes from them was not separated.

**Untested:** the holdout data; the square with layer 1 trained from the start; other harmonics as inputs; nodes chosen with their weights fitted again at every rolling origin (they come from the whole training sample, which favours more nodes); starts other than these four; missing values; a second layer in `TwistGlobal`; more replications for four cycles (28 series).

## Design

```
layer 1: clock -> tan warp -> sine and cosine of each harmonic            (Basic; the year is added, shift 0, not warped)
layer 2: node = g(s), s = sum of w_i x_i over the p signals x_i of layer 1
         square: g(s) = s^2            power: g(s) = (1 + s)^d, d trained
head:    ridge solve on the terms of Basic, all signals of layer 1 and the nodes; level recomputed
```

| choice | what | why |
| --- | --- | --- |
| signals x_i | the harmonics that Full multiplies: day 1 to 4, week 1 to 3, year (and month) 1 to 2; p = 18 hourly, 10 daily, 22 with four cycles | the same inputs as Full, so that only the layer differs. Basic often keeps one or two harmonics of a cycle |
| head | the terms of Basic, all x_i, the nodes | without nodes this is **Basic+**, the fair control: part of any gain could come from the yearly harmonics that Basic lacks. **Full+** is Full with the same head |
| training | first the nodes with layer 1 held (all main arms); then, as arms "joint", the shifts and shapes of layer 1 too | layer 1 held is cheap, and is how Full works. The control of "joint" is Basic+ joint |
| objective | mean squared one-step error at the smoothing parameter of Basic, plus the ridge, head and level solved for every value of the weights | the level of Basic already holds what Basic misses, the interaction included, so the level must be free. The training objective of the package keeps that level |
| optimiser | Levenberg-Marquardt with exact slopes; tolerance 1e-7 and 50 steps, as in `second_layer.py` | variable projection as in the package; nothing tuned |
| scale of w, square | length 1 after every step | the head takes the scale. A sign flip changes nothing. The nodes are not unique (any rotation that keeps the quadratic form gives the same), so forecasts are compared over starts, not weights |
| offset, square | none | (s + b)^2 differs from s^2 only by columns of the head |
| inside of the power | 1 + s = 2 x a weighted mean of the inputs (1 + x_i)/2 and (1 - x_i)/2, weights positive with sum 1 (softmax); floor 1e-300 counted; weights from 1e-9; d within [0.1, 10] | the first layer and the limits of `Twist` (two mirrored inputs per feature). So the sum of \|w_i\| is at most 1 and 1 + s is never negative |
| starts | four per number of nodes: the best smaller model and a new node at the eigenvector with the largest or the smallest eigenvalue of sum of q_t x_t x_t' (q: errors of the model so far, passed back through the filter of the level), or at a random direction; and all nodes random. Power: d = 2 at the eigenvectors, 1/2 at random | w'Mw is the inner product of the errors with a new square node, so its extremes are the best first guesses. d = 1 is no start: there the node is in the head already |
| number of nodes, **Square-auto** | 0 to 3, the smallest mean squared error over the rolling origins of the previous studies (hourly 12, 31 days apart; daily 26, 14 days apart; short 5 and 12) inside the training sample; weights w from the whole training sample, head and level solved again | the training objective falls with every node, so it cannot choose alone |

A square contains the products of its signals: (a + b)^2 - (a - b)^2 = 4ab. So one product of a yearly and a daily curve takes **two** square nodes in general, or one when the head holds the squares a^2 and b^2 (they are higher harmonics of the same cycle). For large d, (1 + s)^d is close to exp(ds), a product of curves of the cycles; at d = 2 it is one square node.

## Checks (RN19, `check_mixing.py`)

Largest difference of forecasts, in standard deviations of the series, hourly / daily:

| check | ridge of the package | no ridge |
| --- | --- | --- |
| Power at d = 1 against Basic (signals of Basic only) | 1.8e-7 / 6.1e-6 | 1.7e-13 / 1.9e-14 |
| Power at d = 1 against Basic+ (all signals) | 3.6e-7 / 1.1e-6 | 3.5e-13 / 4.4e-14 |
| Power at d = 2 against a square node with the same weights | 1.0e-5 / 1.7e-5 | |
| one square node set by hand, a + b, against a fit on the product column ab | 2.5e-7 / 1.9e-6 | 5.0e-13 / 5.8e-14 |
| two square nodes, a + b and a - b, against a fit on a^2 + b^2 and ab | 1.1e-7 / 2.8e-6 | 6.8e-13 / 2.8e-14 |
| Basic of this code against `TwistTS.predict` | 8.2e-7 / 2.4e-5 | |

The differences with the ridge come from the ridge alone: it depends on how the same space is written in columns. Exact slopes agree with central differences to 6e-5 of the largest slope. The floor of the power was never hit.

## Grid, fixed before the full run

* **Arms:** Basic, Basic+, Full, Full+, Square 1, 2, 3, Square-auto, Power (one node, "Power 1"); extras: Power 2 and 3; joint training for Basic+, Square-auto and Power 1. Diagnostic: Square 4 to 8 and the rule with up to 8 nodes ("Square-auto 8"), two starts per size, to see how many squares are needed if three are not enough.
* **hourly:** 88 series, the first replication of the 88 cells of `second_warp_layer.md` ("More training steps"), seed 20261231, so Grown and Grown + warp of that run are on the same series.
* **daily:** the same 64 cells, 8 replications (512 series), seed 20261231.
* **four cycles:** hourly with 24, 168, 730.5 and 8766; interactions day-year, day-month, or day-year, day-month and week-year together, share 0.06 or 0.2, or none; AR 0 and 0.9, noise 0.02 and 0.2; 28 cells, 1 replication.
* **short:** 548 days (1.5 years, under two yearly cycles) of the hourly (40 cells, 1 replication) and daily (32 cells, 4 replications) processes at interaction share 0.06.
* **Test:** 12 origins 31 days apart, 48 hours or 14 days; electricity: the 121 exploration fits (11 series, 11 origins, 48 hours) with TBATS from the cache.
* **Limits on training steps:** the default (50) and 4 times it, for all arms and for Basic itself (its search and final polish), as in the last run.
* **Seeds:** pilot 20261233, used for run time only (RN20: 8 series of every data set); nothing about the arms was changed after it. The design was not chosen on the series of seed 20261231, but earlier designs were assessed on them.
* **Cut for time** (at most about 3 hours): 8 instead of 16 daily replications; one hourly replication; hourly without Square 4 to 8; Power 2 and 3 only at the default limit for hourly and four cycles (they cost 2 to 5 times the default fit at the higher one).
* **Second cut, for run time only:** the plan was two hourly replications. The first 10 electricity fits took about 9 CPU minutes each, twice the estimate, so the second was dropped before the simulation started and before any error of the main runs was looked at.
* **Suspension:** the electricity run was suspended for about 1 h 50 min at the supervisor's request and then resumed in place. Its wall-clock times are not usable; CPU times are.
* **Run time:** the simulation took 1 h 39 min, the electricity run about 1 h 50 min without the suspension, so about 3.5 hours together, above the 3 hours aimed at.

# Tables

RN21 electricity, RN22 simulation, RN23 these tables; all of them, both limits, are in `RN23/mixing.md`. "Power 1" is Power with one node. Electricity standard errors are over the 11 origins, simulation over series. CPU seconds with 12 fits at a time.

## hourly: 88 series

### hourly, limit 4

| arm | mean RMSSE | median RMSSE | less Full (standard error) | less Basic (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 1.125 | 0.989 | +0.250 (0.035) |  | 23 | 0 | 47.4 | 0.05 |
| Basic+ | 1.124 | 0.987 | +0.249 (0.035) | -0.001 (0.006) | 30 | 0 | 47.4 |  |
| Full | 0.875 | 0.659 |  | -0.250 (0.035) | 127 | 0 | 47.4 |  |
| Full+ | 0.869 | 0.656 | -0.006 (0.003) | -0.256 (0.035) | 134 | 0 | 47.4 |  |
| Square 1 | 0.936 | 0.701 | +0.061 (0.015) | -0.189 (0.029) | 31 | 17 | 52.6 | 0.02 |
| Square 2 | 0.877 | 0.669 | +0.002 (0.007) | -0.247 (0.035) | 32 | 34 | 61.6 | 0.00 |
| Square 3 | 0.869 | 0.664 | -0.006 (0.006) | -0.256 (0.036) | 33 | 51 | 80.7 | 0.01 |
| Square-auto | 0.869 | 0.660 | -0.006 (0.007) | -0.256 (0.036) | 32 | 38 | 81.2 | 0.00 |
| Power 1 | 0.957 | 0.694 | +0.083 (0.020) | -0.167 (0.030) | 31 | 19 | 84.4 | 0.19 |
| Basic+ joint | 1.120 | 0.979 | +0.245 (0.033) | -0.004 (0.007) | 30 | 6 | 48.7 | 0.00 |
| Square-auto joint | 0.856 | 0.646 | -0.019 (0.010) | -0.269 (0.038) | 32 | 44 | 94.5 | 0.05 |
| Power 1 joint | 0.944 | 0.696 | +0.069 (0.019) | -0.180 (0.030) | 31 | 25 | 111.4 | 0.32 |
| Grown | 0.855 | 0.644 | -0.020 (0.007) | -0.270 (0.037) | 113 | 0 | 55.5 (earlier run) |  |
| Grown + warp | 0.856 | 0.635 | -0.019 (0.008) | -0.268 (0.038) | 116 | 14 | 126.9 (earlier run) |  |

### hourly, limit 4: mean RMSSE by group

| group | series | Basic | Full | Full+ | Square 1 | Square 2 | Square 3 | Square-auto | Power 1 | Square-auto joint | Grown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| amp 0.015 | 4 | 0.851 | 0.756 | 0.754 | 0.790 | 0.748 | 0.749 | 0.752 | 0.792 | 0.751 | 0.759 |
| amp 0.06 | 4 | 0.975 | 0.716 | 0.709 | 0.760 | 0.695 | 0.689 | 0.685 | 0.764 | 0.680 | 0.713 |
| amp 0.2 | 4 | 1.619 | 0.932 | 0.923 | 1.090 | 0.846 | 0.814 | 0.815 | 1.164 | 0.744 | 0.830 |
| day-week 0.015 | 4 | 0.802 | 0.774 | 0.776 | 0.774 | 0.775 | 0.768 | 0.782 | 0.769 | 0.785 | 0.782 |
| day-week 0.06 | 4 | 0.869 | 0.785 | 0.769 | 0.806 | 0.787 | 0.791 | 0.787 | 0.806 | 0.796 | 0.789 |
| day-week 0.2 | 4 | 1.098 | 0.869 | 0.844 | 0.906 | 0.853 | 0.842 | 0.809 | 1.089 | 0.791 | 0.697 |
| day-year 0.015 | 4 | 0.819 | 0.723 | 0.720 | 0.730 | 0.717 | 0.721 | 0.733 | 0.728 | 0.731 | 0.720 |
| day-year 0.06 | 4 | 1.322 | 0.986 | 0.957 | 0.957 | 0.911 | 0.914 | 0.921 | 0.955 | 0.918 | 0.992 |
| day-year 0.2 | 4 | 1.432 | 0.777 | 0.749 | 0.897 | 0.760 | 0.747 | 0.746 | 0.933 | 0.694 | 0.746 |
| drift | 4 | 1.408 | 1.352 | 1.363 | 1.389 | 1.390 | 1.394 | 1.341 | 1.399 | 1.400 | 1.407 |
| mult | 4 | 1.151 | 1.145 | 1.144 | 1.143 | 1.140 | 1.143 | 1.150 | 1.150 | 1.147 | 1.142 |
| node 0.015 | 4 | 0.737 | 0.689 | 0.691 | 0.732 | 0.702 | 0.697 | 0.697 | 0.733 | 0.701 | 0.685 |
| node 0.06 | 4 | 1.148 | 0.816 | 0.801 | 1.080 | 0.933 | 0.888 | 0.892 | 1.065 | 0.885 | 0.749 |
| node 0.2 | 4 | 1.717 | 0.992 | 0.980 | 1.289 | 1.071 | 1.024 | 1.024 | 1.470 | 1.024 | 0.935 |
| none | 4 | 0.654 | 0.651 | 0.651 | 0.653 | 0.657 | 0.656 | 0.654 | 0.654 | 0.652 | 0.659 |
| shape 0.015 | 4 | 1.073 | 0.981 | 0.976 | 0.984 | 0.978 | 0.977 | 0.976 | 1.008 | 0.965 | 0.975 |
| shape 0.06 | 4 | 1.269 | 1.077 | 1.080 | 1.096 | 1.088 | 1.071 | 1.086 | 1.091 | 0.978 | 1.056 |
| shape 0.2 | 4 | 1.541 | 0.845 | 0.842 | 0.983 | 0.845 | 0.845 | 0.845 | 0.949 | 0.836 | 0.815 |
| warp | 4 | 0.905 | 0.902 | 0.906 | 0.907 | 0.913 | 0.908 | 0.908 | 0.907 | 0.908 | 0.896 |
| week-year 0.015 | 4 | 0.853 | 0.716 | 0.715 | 0.738 | 0.725 | 0.728 | 0.723 | 0.760 | 0.720 | 0.733 |
| week-year 0.06 | 4 | 1.012 | 0.740 | 0.745 | 0.808 | 0.751 | 0.738 | 0.778 | 0.816 | 0.772 | 0.746 |
| week-year 0.2 | 4 | 1.485 | 1.019 | 1.023 | 1.079 | 1.011 | 1.013 | 1.013 | 1.058 | 0.954 | 0.982 |

### hourly: other paired differences (standard error)

| difference | limit 1 | limit 4 |
| --- | --- | --- |
| Square 3 less Full+ | -0.001 (0.006) | -0.000 (0.006) |
| Square-auto less Full+ | -0.001 (0.006) | -0.000 (0.006) |
| Power 1 less Square 1 | +0.020 (0.010) | +0.021 (0.011) |
| Power 3 less Square 3 | -0.006 (0.006) |  |
| Square-auto less Square 3 | +0.000 (0.003) | +0.000 (0.003) |
| Basic+ less Basic | -0.001 (0.006) | -0.001 (0.006) |
| Full+ less Full | -0.006 (0.003) | -0.006 (0.003) |
| Square-auto joint less Square-auto | -0.016 (0.008) | -0.013 (0.007) |
| Power 1 joint less Power 1 | -0.012 (0.004) | -0.013 (0.007) |
| Basic+ joint less Basic+ | -0.004 (0.010) | -0.003 (0.010) |
| Square-auto less Grown | +0.013 (0.008) | +0.014 (0.008) |
| Power 3 less Grown | +0.007 (0.009) |  |

### hourly: agreement of the starts, forecasts

| limit | arm | other starts within 1% of the gain of the best | forecast difference from the best, median | 90% point | the same, starts within 1%: median | 90% point |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Square 1 | 0.693 | 0.021 | 0.369 | 0.007 | 0.220 |
| 1 | Square 2 | 0.856 | 0.026 | 0.134 | 0.026 | 0.132 |
| 1 | Square 3 | 0.875 | 0.023 | 0.130 | 0.022 | 0.125 |
| 1 | Power 1 | 0.269 | 0.103 | 0.759 | 0.034 | 0.210 |
| 1 | Power 2 | 0.277 | 0.098 | 0.655 | 0.057 | 0.171 |
| 1 | Power 3 | 0.333 | 0.085 | 0.491 | 0.043 | 0.139 |
| 4 | Square 1 | 0.727 | 0.018 | 0.322 | 0.007 | 0.220 |
| 4 | Square 2 | 0.852 | 0.025 | 0.134 | 0.026 | 0.133 |
| 4 | Square 3 | 0.875 | 0.023 | 0.111 | 0.021 | 0.104 |
| 4 | Power 1 | 0.292 | 0.093 | 0.684 | 0.034 | 0.175 |

Limit 1, Power 1: ratio of the largest to the smallest exponent among the four starts, median 20.65.

Limit 4, Power 1: ratio of the largest to the smallest exponent among the four starts, median 21.38.

### hourly: exponents d

| limit | arm | 10% | 25% | median | 75% | 90% | at 0.1 | at 10 | within 10% of 2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Power 1 | 0.10 | 0.31 | 2.51 | 9.94 | 10.00 | 0.20 | 0.25 | 0.03 |
| 1 | Power 2 | 0.10 | 1.12 | 2.86 | 8.99 | 10.00 | 0.12 | 0.19 | 0.03 |
| 1 | Power 3 | 0.13 | 1.46 | 4.38 | 10.00 | 10.00 | 0.09 | 0.29 | 0.06 |
| 1 | Power 1 joint | 0.10 | 0.51 | 2.67 | 10.00 | 10.00 | 0.15 | 0.27 | 0.06 |
| 4 | Power 1 | 0.10 | 0.93 | 2.99 | 10.00 | 10.00 | 0.19 | 0.32 | 0.05 |
| 4 | Power 1 joint | 0.10 | 0.51 | 3.29 | 10.00 | 10.00 | 0.14 | 0.31 | 0.06 |

### hourly: number of nodes chosen, shares

| arm | limit | series | mean | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Square-auto | 1 | 88 | 2.26 | 0.07 | 0.11 | 0.31 | 0.51 |  |  |  |  |  |
| Square-auto | 4 | 88 | 2.23 | 0.07 | 0.14 | 0.30 | 0.50 |  |  |  |  |  |

Values at the floor of the power: 0.

## daily: 512 series

### daily, limit 4

| arm | mean RMSSE | median RMSSE | less Full (standard error) | less Basic (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 0.607 | 0.603 | +0.117 (0.006) |  | 5 | 0 | 0.3 | 0.03 |
| Basic+ | 0.566 | 0.565 | +0.076 (0.006) | -0.041 (0.002) | 10 | 0 | 0.3 |  |
| Full | 0.490 | 0.492 |  | -0.117 (0.006) | 29 | 0 | 0.3 |  |
| Full+ | 0.445 | 0.467 | -0.045 (0.002) | -0.162 (0.006) | 34 | 0 | 0.3 |  |
| Square 1 | 0.472 | 0.493 | -0.018 (0.004) | -0.135 (0.005) | 11 | 9 | 0.4 | 0.04 |
| Square 2 | 0.449 | 0.468 | -0.042 (0.002) | -0.159 (0.006) | 12 | 18 | 0.5 | 0.00 |
| Square 3 | 0.446 | 0.465 | -0.044 (0.002) | -0.161 (0.006) | 13 | 27 | 0.7 | 0.02 |
| Square-auto | 0.446 | 0.465 | -0.045 (0.002) | -0.162 (0.006) | 12 | 21 | 0.7 | 0.02 |
| Power 1 | 0.474 | 0.495 | -0.016 (0.004) | -0.133 (0.005) | 11 | 11 | 0.7 | 0.28 |
| Power 2 | 0.451 | 0.473 | -0.040 (0.002) | -0.157 (0.006) | 12 | 22 | 1.9 | 0.54 |
| Power 3 | 0.446 | 0.466 | -0.044 (0.002) | -0.161 (0.006) | 13 | 33 | 4.1 | 0.77 |
| Basic+ joint | 0.566 | 0.560 | +0.076 (0.006) | -0.041 (0.002) | 10 | 4 | 0.3 | 0.00 |
| Square-auto joint | 0.446 | 0.466 | -0.044 (0.002) | -0.161 (0.006) | 12 | 25 | 0.8 | 0.02 |
| Power 1 joint | 0.474 | 0.493 | -0.016 (0.004) | -0.134 (0.005) | 11 | 15 | 0.9 | 0.27 |
| Grown | 0.446 | 0.469 | -0.044 (0.002) | -0.161 (0.006) | 33 | 0 | 0.4 (earlier run) |  |
| Grown + warp | 0.446 | 0.468 | -0.044 (0.002) | -0.161 (0.006) | 34 | 7 | 0.8 (earlier run) |  |
| Square 4 | 0.443 | 0.465 | -0.047 (0.002) | -0.164 (0.006) | 14 | 36 | 0.7 | 0.00 |
| Square 5 | 0.443 | 0.466 | -0.047 (0.002) | -0.164 (0.006) | 15 | 45 | 0.7 | 0.00 |
| Square 6 | 0.443 | 0.465 | -0.047 (0.002) | -0.164 (0.006) | 16 | 54 | 0.7 | 0.00 |
| Square 7 | 0.443 | 0.465 | -0.047 (0.002) | -0.164 (0.006) | 17 | 63 | 0.8 | 0.00 |
| Square 8 | 0.443 | 0.465 | -0.047 (0.002) | -0.164 (0.006) | 18 | 72 | 0.8 | 0.00 |
| Square-auto 8 | 0.443 | 0.464 | -0.047 (0.002) | -0.165 (0.006) | 13 | 26 | 0.8 | 0.00 |

### daily, limit 4: mean RMSSE by group

| group | series | Basic | Full | Full+ | Square 1 | Square 2 | Square 3 | Square-auto | Power 1 | Power 3 | Square-auto joint | Grown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| amp 0.015 | 32 | 0.550 | 0.487 | 0.442 | 0.445 | 0.440 | 0.441 | 0.440 | 0.447 | 0.445 | 0.439 | 0.444 |
| amp 0.06 | 32 | 0.610 | 0.465 | 0.421 | 0.442 | 0.418 | 0.418 | 0.419 | 0.447 | 0.420 | 0.420 | 0.425 |
| amp 0.2 | 32 | 0.739 | 0.427 | 0.371 | 0.417 | 0.358 | 0.359 | 0.359 | 0.430 | 0.363 | 0.359 | 0.377 |
| drift | 32 | 0.738 | 0.736 | 0.697 | 0.696 | 0.696 | 0.695 | 0.696 | 0.699 | 0.701 | 0.698 | 0.701 |
| mult | 32 | 0.579 | 0.579 | 0.535 | 0.532 | 0.535 | 0.535 | 0.535 | 0.533 | 0.537 | 0.541 | 0.534 |
| node 0.015 | 32 | 0.508 | 0.465 | 0.416 | 0.441 | 0.427 | 0.420 | 0.420 | 0.442 | 0.420 | 0.421 | 0.417 |
| node 0.06 | 32 | 0.600 | 0.471 | 0.433 | 0.509 | 0.460 | 0.443 | 0.445 | 0.512 | 0.440 | 0.445 | 0.432 |
| node 0.2 | 32 | 0.791 | 0.464 | 0.431 | 0.633 | 0.476 | 0.449 | 0.449 | 0.633 | 0.448 | 0.449 | 0.418 |
| none | 32 | 0.490 | 0.481 | 0.442 | 0.442 | 0.443 | 0.444 | 0.444 | 0.441 | 0.444 | 0.444 | 0.443 |
| shape 0.015 | 32 | 0.507 | 0.462 | 0.420 | 0.420 | 0.421 | 0.420 | 0.419 | 0.420 | 0.424 | 0.420 | 0.421 |
| shape 0.06 | 32 | 0.579 | 0.470 | 0.425 | 0.437 | 0.422 | 0.424 | 0.423 | 0.441 | 0.424 | 0.423 | 0.425 |
| shape 0.2 | 32 | 0.666 | 0.473 | 0.422 | 0.475 | 0.422 | 0.422 | 0.422 | 0.466 | 0.397 | 0.420 | 0.419 |
| warp | 32 | 0.493 | 0.483 | 0.443 | 0.444 | 0.444 | 0.444 | 0.444 | 0.444 | 0.446 | 0.443 | 0.446 |
| week-year 0.015 | 32 | 0.561 | 0.489 | 0.439 | 0.438 | 0.438 | 0.439 | 0.439 | 0.440 | 0.438 | 0.439 | 0.444 |
| week-year 0.06 | 32 | 0.593 | 0.462 | 0.400 | 0.401 | 0.402 | 0.403 | 0.402 | 0.402 | 0.402 | 0.403 | 0.403 |
| week-year 0.2 | 32 | 0.713 | 0.426 | 0.384 | 0.388 | 0.376 | 0.375 | 0.375 | 0.392 | 0.387 | 0.374 | 0.391 |

### daily: other paired differences (standard error)

| difference | limit 1 | limit 4 |
| --- | --- | --- |
| Square 3 less Full+ | +0.001 (0.001) | +0.001 (0.001) |
| Square-auto less Full+ | +0.001 (0.001) | +0.000 (0.001) |
| Power 1 less Square 1 | +0.002 (0.001) | +0.002 (0.001) |
| Power 3 less Square 3 | +0.001 (0.001) | +0.000 (0.001) |
| Square-auto less Square 3 | -0.000 (0.000) | -0.000 (0.000) |
| Basic+ less Basic | -0.041 (0.002) | -0.041 (0.002) |
| Full+ less Full | -0.045 (0.002) | -0.045 (0.002) |
| Square-auto joint less Square-auto | +0.001 (0.000) | +0.001 (0.000) |
| Power 1 joint less Power 1 | -0.001 (0.000) | -0.001 (0.000) |
| Basic+ joint less Basic+ | -0.000 (0.000) | -0.000 (0.000) |
| Square-auto less Grown | -0.000 (0.001) | -0.001 (0.001) |
| Power 3 less Grown | +0.001 (0.001) | -0.000 (0.001) |

### daily: agreement of the starts, forecasts

| limit | arm | other starts within 1% of the gain of the best | forecast difference from the best, median | 90% point | the same, starts within 1%: median | 90% point |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Square 1 | 0.846 | 0.008 | 0.092 | 0.004 | 0.041 |
| 1 | Square 2 | 0.886 | 0.009 | 0.045 | 0.008 | 0.036 |
| 1 | Square 3 | 0.941 | 0.008 | 0.051 | 0.008 | 0.036 |
| 1 | Power 1 | 0.451 | 0.036 | 0.183 | 0.022 | 0.080 |
| 1 | Power 2 | 0.453 | 0.039 | 0.142 | 0.025 | 0.077 |
| 1 | Power 3 | 0.461 | 0.046 | 0.152 | 0.032 | 0.085 |
| 4 | Square 1 | 0.885 | 0.006 | 0.062 | 0.004 | 0.037 |
| 4 | Square 2 | 0.887 | 0.008 | 0.044 | 0.007 | 0.034 |
| 4 | Square 3 | 0.946 | 0.008 | 0.038 | 0.007 | 0.029 |
| 4 | Power 1 | 0.519 | 0.032 | 0.148 | 0.022 | 0.083 |
| 4 | Power 2 | 0.490 | 0.040 | 0.132 | 0.026 | 0.077 |
| 4 | Power 3 | 0.506 | 0.045 | 0.133 | 0.035 | 0.085 |

Limit 1, Power 1: ratio of the largest to the smallest exponent among the four starts, median 39.79.

Limit 4, Power 1: ratio of the largest to the smallest exponent among the four starts, median 46.68.

### daily: exponents d

| limit | arm | 10% | 25% | median | 75% | 90% | at 0.1 | at 10 | within 10% of 2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Power 1 | 0.10 | 1.89 | 4.65 | 10.00 | 10.00 | 0.15 | 0.33 | 0.07 |
| 1 | Power 2 | 0.10 | 1.52 | 5.09 | 10.00 | 10.00 | 0.13 | 0.31 | 0.04 |
| 1 | Power 3 | 0.10 | 1.38 | 5.75 | 10.00 | 10.00 | 0.12 | 0.33 | 0.03 |
| 1 | Power 1 joint | 0.10 | 1.89 | 4.70 | 10.00 | 10.00 | 0.12 | 0.31 | 0.06 |
| 4 | Power 1 | 0.10 | 1.86 | 4.92 | 10.00 | 10.00 | 0.15 | 0.34 | 0.08 |
| 4 | Power 2 | 0.10 | 1.25 | 5.54 | 10.00 | 10.00 | 0.11 | 0.33 | 0.04 |
| 4 | Power 3 | 0.10 | 1.19 | 6.73 | 10.00 | 10.00 | 0.11 | 0.37 | 0.04 |
| 4 | Power 1 joint | 0.10 | 1.83 | 4.66 | 10.00 | 10.00 | 0.13 | 0.31 | 0.05 |

### daily: number of nodes chosen, shares

| arm | limit | series | mean | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Square-auto | 1 | 512 | 2.28 | 0.07 | 0.13 | 0.25 | 0.55 |  |  |  |  |  |
| Square-auto | 4 | 512 | 2.29 | 0.07 | 0.13 | 0.25 | 0.55 |  |  |  |  |  |
| Square-auto 8 | 1 | 512 | 2.92 | 0.07 | 0.13 | 0.22 | 0.21 | 0.25 | 0.05 | 0.02 | 0.03 | 0.01 |
| Square-auto 8 | 4 | 512 | 2.92 | 0.07 | 0.13 | 0.22 | 0.22 | 0.25 | 0.04 | 0.02 | 0.03 | 0.02 |

Values at the floor of the power: 0.

## hourly short: 40 series

### hourly short, limit 4

| arm | mean RMSSE | median RMSSE | less Full (standard error) | less Basic (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 1.002 | 0.823 | +0.152 (0.034) |  | 24 | 0 | 10.5 | 0.12 |
| Basic+ | 0.992 | 0.806 | +0.142 (0.035) | -0.010 (0.009) | 30 | 0 | 10.5 |  |
| Full | 0.851 | 0.644 |  | -0.152 (0.034) | 128 | 0 | 10.5 |  |
| Full+ | 0.841 | 0.626 | -0.009 (0.005) | -0.161 (0.034) | 134 | 0 | 10.5 |  |
| Square 1 | 0.870 | 0.673 | +0.020 (0.016) | -0.132 (0.027) | 31 | 17 | 12.2 | 0.00 |
| Square 2 | 0.842 | 0.641 | -0.009 (0.010) | -0.160 (0.031) | 32 | 34 | 17.0 | 0.00 |
| Square 3 | 0.834 | 0.641 | -0.016 (0.008) | -0.168 (0.032) | 33 | 51 | 26.0 | 0.00 |
| Square-auto | 0.844 | 0.641 | -0.006 (0.013) | -0.158 (0.032) | 32 | 36 | 26.2 | 0.00 |
| Power 1 | 0.868 | 0.671 | +0.018 (0.019) | -0.134 (0.028) | 31 | 19 | 23.9 | 0.17 |
| Power 2 | 0.822 | 0.626 | -0.028 (0.015) | -0.180 (0.035) | 32 | 38 | 65.6 | 0.35 |
| Power 3 | 0.823 | 0.626 | -0.028 (0.015) | -0.179 (0.036) | 33 | 57 | 139.9 | 0.68 |
| Basic+ joint | 0.983 | 0.778 | +0.132 (0.037) | -0.019 (0.013) | 30 | 6 | 10.9 | 0.00 |
| Square-auto joint | 0.831 | 0.628 | -0.020 (0.019) | -0.171 (0.036) | 32 | 42 | 31.6 | 0.05 |
| Power 1 joint | 0.865 | 0.666 | +0.015 (0.021) | -0.137 (0.029) | 31 | 25 | 33.5 | 0.23 |
| Square 4 | 0.829 | 0.626 | -0.022 (0.007) | -0.173 (0.034) | 34 | 68 | 30.3 | 0.03 |
| Square 5 | 0.829 | 0.628 | -0.022 (0.007) | -0.173 (0.034) | 35 | 85 | 37.0 | 0.00 |
| Square 6 | 0.830 | 0.628 | -0.020 (0.007) | -0.172 (0.034) | 36 | 102 | 43.0 | 0.00 |
| Square 7 | 0.833 | 0.628 | -0.017 (0.007) | -0.169 (0.035) | 37 | 119 | 53.4 | 0.00 |
| Square 8 | 0.835 | 0.628 | -0.015 (0.007) | -0.167 (0.034) | 38 | 136 | 61.0 | 0.03 |
| Square-auto 8 | 0.839 | 0.628 | -0.012 (0.012) | -0.163 (0.034) | 35 | 87 | 61.4 | 0.03 |

### hourly short, limit 4: mean RMSSE by group

| group | series | Basic | Full | Full+ | Square 1 | Square 2 | Square 3 | Square-auto | Power 1 | Power 3 | Square-auto joint |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| amp 0.06 | 4 | 1.157 | 0.795 | 0.791 | 0.862 | 0.794 | 0.789 | 0.788 | 0.887 | 0.774 | 0.776 |
| day-week 0.06 | 4 | 0.804 | 0.779 | 0.752 | 0.753 | 0.728 | 0.726 | 0.734 | 0.759 | 0.715 | 0.725 |
| day-year 0.06 | 4 | 1.071 | 0.848 | 0.819 | 0.853 | 0.806 | 0.796 | 0.791 | 0.868 | 0.794 | 0.797 |
| drift | 4 | 1.020 | 1.003 | 0.973 | 0.953 | 0.969 | 0.953 | 0.956 | 0.915 | 0.930 | 0.928 |
| mult | 4 | 0.708 | 0.728 | 0.725 | 0.705 | 0.706 | 0.710 | 0.708 | 0.707 | 0.708 | 0.708 |
| node 0.06 | 4 | 1.141 | 0.739 | 0.738 | 0.954 | 0.849 | 0.794 | 0.894 | 0.939 | 0.791 | 0.891 |
| none | 4 | 0.840 | 0.850 | 0.849 | 0.841 | 0.844 | 0.845 | 0.845 | 0.837 | 0.843 | 0.840 |
| shape 0.06 | 4 | 1.180 | 0.965 | 0.955 | 0.949 | 0.930 | 0.938 | 0.934 | 0.909 | 0.821 | 0.831 |
| warp | 4 | 0.926 | 0.913 | 0.920 | 0.928 | 0.933 | 0.927 | 0.926 | 0.931 | 0.927 | 0.922 |
| week-year 0.06 | 4 | 1.173 | 0.886 | 0.890 | 0.904 | 0.857 | 0.866 | 0.866 | 0.932 | 0.922 | 0.888 |

### hourly short: other paired differences (standard error)

| difference | limit 1 | limit 4 |
| --- | --- | --- |
| Square 3 less Full+ | -0.007 (0.006) | -0.007 (0.005) |
| Square-auto less Full+ | +0.003 (0.012) | +0.003 (0.012) |
| Power 1 less Square 1 | -0.004 (0.007) | -0.002 (0.008) |
| Power 3 less Square 3 | -0.018 (0.009) | -0.012 (0.011) |
| Square-auto less Square 3 | +0.010 (0.008) | +0.010 (0.008) |
| Basic+ less Basic | -0.010 (0.009) | -0.010 (0.009) |
| Full+ less Full | -0.009 (0.005) | -0.009 (0.005) |
| Square-auto joint less Square-auto | -0.015 (0.010) | -0.014 (0.011) |
| Power 1 joint less Power 1 | -0.001 (0.005) | -0.003 (0.005) |
| Basic+ joint less Basic+ | -0.009 (0.007) | -0.009 (0.007) |

### hourly short: agreement of the starts, forecasts

| limit | arm | other starts within 1% of the gain of the best | forecast difference from the best, median | 90% point | the same, starts within 1%: median | 90% point |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Square 1 | 0.725 | 0.016 | 0.121 | 0.004 | 0.115 |
| 1 | Square 2 | 0.700 | 0.023 | 0.122 | 0.019 | 0.103 |
| 1 | Square 3 | 0.775 | 0.029 | 0.161 | 0.031 | 0.163 |
| 1 | Power 1 | 0.175 | 0.093 | 0.409 | 0.049 | 0.224 |
| 1 | Power 2 | 0.250 | 0.086 | 0.392 | 0.064 | 0.210 |
| 1 | Power 3 | 0.275 | 0.069 | 0.393 | 0.051 | 0.125 |
| 4 | Square 1 | 0.733 | 0.015 | 0.132 | 0.004 | 0.118 |
| 4 | Square 2 | 0.683 | 0.023 | 0.122 | 0.019 | 0.102 |
| 4 | Square 3 | 0.775 | 0.029 | 0.134 | 0.029 | 0.136 |
| 4 | Power 1 | 0.233 | 0.077 | 0.288 | 0.057 | 0.160 |
| 4 | Power 2 | 0.267 | 0.071 | 0.346 | 0.051 | 0.209 |
| 4 | Power 3 | 0.317 | 0.060 | 0.364 | 0.041 | 0.113 |

Limit 1, Power 1: ratio of the largest to the smallest exponent among the four starts, median 44.11.

Limit 4, Power 1: ratio of the largest to the smallest exponent among the four starts, median 44.24.

### hourly short: exponents d

| limit | arm | 10% | 25% | median | 75% | 90% | at 0.1 | at 10 | within 10% of 2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Power 1 | 0.10 | 1.73 | 6.94 | 10.00 | 10.00 | 0.12 | 0.35 | 0.05 |
| 1 | Power 2 | 0.13 | 1.27 | 4.92 | 10.00 | 10.00 | 0.10 | 0.28 | 0.03 |
| 1 | Power 3 | 0.18 | 1.41 | 5.86 | 10.00 | 10.00 | 0.06 | 0.28 | 0.01 |
| 1 | Power 1 joint | 0.19 | 1.78 | 4.43 | 10.00 | 10.00 | 0.07 | 0.30 | 0.07 |
| 4 | Power 1 | 0.10 | 2.03 | 7.22 | 10.00 | 10.00 | 0.12 | 0.40 | 0.05 |
| 4 | Power 2 | 0.16 | 1.99 | 6.14 | 10.00 | 10.00 | 0.09 | 0.34 | 0.04 |
| 4 | Power 3 | 0.18 | 1.27 | 6.90 | 10.00 | 10.00 | 0.06 | 0.40 | 0.02 |
| 4 | Power 1 joint | 0.17 | 1.78 | 4.58 | 10.00 | 10.00 | 0.10 | 0.33 | 0.07 |

### hourly short: number of nodes chosen, shares

| arm | limit | series | mean | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Square-auto | 1 | 40 | 2.17 | 0.17 | 0.05 | 0.20 | 0.57 |  |  |  |  |  |
| Square-auto | 4 | 40 | 2.12 | 0.17 | 0.07 | 0.20 | 0.55 |  |  |  |  |  |
| Square-auto 8 | 1 | 40 | 5.17 | 0.12 | 0.00 | 0.05 | 0.07 | 0.07 | 0.15 | 0.12 | 0.15 | 0.25 |
| Square-auto 8 | 4 | 40 | 5.10 | 0.12 | 0.00 | 0.05 | 0.07 | 0.10 | 0.15 | 0.10 | 0.17 | 0.23 |

Values at the floor of the power: 0.

## daily short: 128 series

### daily short, limit 4

| arm | mean RMSSE | median RMSSE | less Full (standard error) | less Basic (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 0.555 | 0.557 | +0.071 (0.008) |  | 5 | 0 | 0.3 | 0.03 |
| Basic+ | 0.515 | 0.515 | +0.030 (0.009) | -0.040 (0.003) | 10 | 0 | 0.3 |  |
| Full | 0.485 | 0.497 |  | -0.071 (0.008) | 29 | 0 | 0.3 |  |
| Full+ | 0.445 | 0.484 | -0.040 (0.004) | -0.110 (0.010) | 34 | 0 | 0.3 |  |
| Square 1 | 0.461 | 0.489 | -0.024 (0.005) | -0.095 (0.008) | 11 | 9 | 0.3 | 0.02 |
| Square 2 | 0.450 | 0.482 | -0.035 (0.004) | -0.106 (0.009) | 12 | 18 | 0.4 | 0.01 |
| Square 3 | 0.450 | 0.481 | -0.035 (0.004) | -0.105 (0.009) | 13 | 27 | 0.5 | 0.01 |
| Square-auto | 0.448 | 0.482 | -0.036 (0.004) | -0.107 (0.009) | 12 | 20 | 0.5 | 0.02 |
| Power 1 | 0.463 | 0.493 | -0.022 (0.006) | -0.093 (0.008) | 11 | 11 | 0.6 | 0.39 |
| Power 2 | 0.452 | 0.486 | -0.033 (0.004) | -0.104 (0.009) | 12 | 22 | 1.2 | 0.70 |
| Power 3 | 0.453 | 0.480 | -0.032 (0.005) | -0.103 (0.010) | 13 | 33 | 2.3 | 0.87 |
| Basic+ joint | 0.521 | 0.514 | +0.036 (0.009) | -0.035 (0.004) | 10 | 4 | 0.3 | 0.00 |
| Square-auto joint | 0.456 | 0.493 | -0.028 (0.005) | -0.099 (0.010) | 12 | 24 | 0.6 | 0.05 |
| Power 1 joint | 0.466 | 0.494 | -0.019 (0.006) | -0.089 (0.009) | 11 | 15 | 0.7 | 0.40 |
| Square 4 | 0.448 | 0.476 | -0.037 (0.004) | -0.107 (0.009) | 14 | 36 | 0.5 | 0.01 |
| Square 5 | 0.448 | 0.475 | -0.037 (0.004) | -0.107 (0.009) | 15 | 45 | 0.5 | 0.00 |
| Square 6 | 0.448 | 0.474 | -0.037 (0.004) | -0.108 (0.009) | 16 | 54 | 0.5 | 0.01 |
| Square 7 | 0.448 | 0.474 | -0.037 (0.004) | -0.107 (0.009) | 17 | 63 | 0.6 | 0.00 |
| Square 8 | 0.448 | 0.475 | -0.037 (0.004) | -0.107 (0.010) | 18 | 72 | 0.6 | 0.00 |
| Square-auto 8 | 0.446 | 0.476 | -0.039 (0.004) | -0.109 (0.009) | 13 | 25 | 0.6 | 0.02 |

### daily short, limit 4: mean RMSSE by group

| group | series | Basic | Full | Full+ | Square 1 | Square 2 | Square 3 | Square-auto | Power 1 | Power 3 | Square-auto joint |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| amp 0.06 | 16 | 0.621 | 0.454 | 0.407 | 0.431 | 0.410 | 0.413 | 0.411 | 0.435 | 0.410 | 0.413 |
| drift | 16 | 0.578 | 0.596 | 0.565 | 0.562 | 0.563 | 0.567 | 0.561 | 0.562 | 0.575 | 0.584 |
| mult | 16 | 0.422 | 0.416 | 0.387 | 0.385 | 0.391 | 0.391 | 0.390 | 0.388 | 0.392 | 0.400 |
| node 0.06 | 16 | 0.635 | 0.499 | 0.463 | 0.558 | 0.491 | 0.483 | 0.483 | 0.555 | 0.477 | 0.484 |
| none | 16 | 0.497 | 0.500 | 0.466 | 0.460 | 0.460 | 0.462 | 0.458 | 0.462 | 0.472 | 0.474 |
| shape 0.06 | 16 | 0.599 | 0.478 | 0.429 | 0.446 | 0.430 | 0.430 | 0.432 | 0.457 | 0.433 | 0.431 |
| warp | 16 | 0.482 | 0.469 | 0.438 | 0.438 | 0.439 | 0.440 | 0.438 | 0.433 | 0.442 | 0.448 |
| week-year 0.06 | 16 | 0.609 | 0.467 | 0.408 | 0.405 | 0.414 | 0.415 | 0.415 | 0.409 | 0.420 | 0.418 |

### daily short: other paired differences (standard error)

| difference | limit 1 | limit 4 |
| --- | --- | --- |
| Square 3 less Full+ | +0.005 (0.002) | +0.005 (0.002) |
| Square-auto less Full+ | +0.003 (0.002) | +0.003 (0.002) |
| Power 1 less Square 1 | +0.003 (0.001) | +0.002 (0.001) |
| Power 3 less Square 3 | +0.004 (0.002) | +0.002 (0.002) |
| Square-auto less Square 3 | -0.002 (0.001) | -0.002 (0.001) |
| Basic+ less Basic | -0.040 (0.003) | -0.040 (0.003) |
| Full+ less Full | -0.040 (0.004) | -0.040 (0.004) |
| Square-auto joint less Square-auto | +0.008 (0.002) | +0.008 (0.002) |
| Power 1 joint less Power 1 | +0.002 (0.002) | +0.004 (0.002) |
| Basic+ joint less Basic+ | +0.005 (0.002) | +0.006 (0.002) |

### daily short: agreement of the starts, forecasts

| limit | arm | other starts within 1% of the gain of the best | forecast difference from the best, median | 90% point | the same, starts within 1%: median | 90% point |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Square 1 | 0.786 | 0.006 | 0.083 | 0.001 | 0.052 |
| 1 | Square 2 | 0.820 | 0.021 | 0.084 | 0.016 | 0.062 |
| 1 | Square 3 | 0.901 | 0.022 | 0.071 | 0.020 | 0.058 |
| 1 | Power 1 | 0.312 | 0.048 | 0.188 | 0.027 | 0.083 |
| 1 | Power 2 | 0.260 | 0.060 | 0.139 | 0.030 | 0.095 |
| 1 | Power 3 | 0.326 | 0.064 | 0.178 | 0.041 | 0.093 |
| 4 | Square 1 | 0.815 | 0.005 | 0.073 | 0.001 | 0.052 |
| 4 | Square 2 | 0.826 | 0.021 | 0.087 | 0.015 | 0.061 |
| 4 | Square 3 | 0.917 | 0.022 | 0.071 | 0.020 | 0.053 |
| 4 | Power 1 | 0.328 | 0.047 | 0.168 | 0.027 | 0.081 |
| 4 | Power 2 | 0.318 | 0.060 | 0.136 | 0.035 | 0.093 |
| 4 | Power 3 | 0.326 | 0.073 | 0.178 | 0.057 | 0.127 |

Limit 1, Power 1: ratio of the largest to the smallest exponent among the four starts, median 92.01.

Limit 4, Power 1: ratio of the largest to the smallest exponent among the four starts, median 100.00.

### daily short: exponents d

| limit | arm | 10% | 25% | median | 75% | 90% | at 0.1 | at 10 | within 10% of 2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Power 1 | 0.10 | 0.42 | 5.92 | 10.00 | 10.00 | 0.18 | 0.40 | 0.07 |
| 1 | Power 2 | 0.10 | 1.34 | 7.37 | 10.00 | 10.00 | 0.12 | 0.40 | 0.02 |
| 1 | Power 3 | 0.10 | 1.29 | 7.00 | 10.00 | 10.00 | 0.14 | 0.39 | 0.03 |
| 1 | Power 1 joint | 0.10 | 0.59 | 4.46 | 10.00 | 10.00 | 0.17 | 0.40 | 0.05 |
| 4 | Power 1 | 0.10 | 1.46 | 6.80 | 10.00 | 10.00 | 0.16 | 0.43 | 0.08 |
| 4 | Power 2 | 0.10 | 1.43 | 6.66 | 10.00 | 10.00 | 0.11 | 0.41 | 0.04 |
| 4 | Power 3 | 0.10 | 1.13 | 6.87 | 10.00 | 10.00 | 0.10 | 0.41 | 0.02 |
| 4 | Power 1 joint | 0.10 | 1.19 | 5.02 | 10.00 | 10.00 | 0.16 | 0.39 | 0.05 |

### daily short: number of nodes chosen, shares

| arm | limit | series | mean | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Square-auto | 1 | 128 | 2.19 | 0.08 | 0.15 | 0.28 | 0.49 |  |  |  |  |  |
| Square-auto | 4 | 128 | 2.19 | 0.08 | 0.15 | 0.28 | 0.49 |  |  |  |  |  |
| Square-auto 8 | 1 | 128 | 2.72 | 0.08 | 0.14 | 0.24 | 0.21 | 0.24 | 0.05 | 0.01 | 0.02 | 0.01 |
| Square-auto 8 | 4 | 128 | 2.73 | 0.08 | 0.14 | 0.24 | 0.23 | 0.21 | 0.06 | 0.01 | 0.02 | 0.01 |

Values at the floor of the power: 0.

## four: 28 series

### four, limit 4

| arm | mean RMSSE | median RMSSE | less Full (standard error) | less Basic (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 1.141 | 1.005 | +0.309 (0.063) |  | 27 | 0 | 190.7 | 0.25 |
| Basic+ | 1.142 | 1.028 | +0.310 (0.063) | +0.001 (0.003) | 33 | 0 | 190.7 |  |
| Full | 0.832 | 0.638 |  | -0.309 (0.063) | 203 | 0 | 190.7 |  |
| Full+ | 0.824 | 0.644 | -0.008 (0.005) | -0.317 (0.066) | 209 | 0 | 190.7 |  |
| Square 1 | 0.924 | 0.725 | +0.092 (0.030) | -0.217 (0.058) | 34 | 21 | 195.8 | 0.00 |
| Square 2 | 0.850 | 0.651 | +0.018 (0.011) | -0.292 (0.063) | 35 | 42 | 207.7 | 0.00 |
| Square 3 | 0.831 | 0.638 | -0.001 (0.010) | -0.310 (0.066) | 36 | 63 | 228.4 | 0.00 |
| Square-auto | 0.833 | 0.637 | +0.001 (0.011) | -0.308 (0.066) | 36 | 56 | 228.9 | 0.00 |
| Power 1 | 0.918 | 0.704 | +0.086 (0.034) | -0.223 (0.064) | 34 | 23 | 235.4 | 0.21 |
| Basic+ joint | 1.137 | 1.013 | +0.305 (0.062) | -0.005 (0.006) | 33 | 8 | 191.7 | 0.00 |
| Square-auto joint | 0.777 | 0.629 | -0.055 (0.019) | -0.365 (0.072) | 36 | 64 | 249.8 | 0.04 |
| Power 1 joint | 0.889 | 0.700 | +0.057 (0.036) | -0.253 (0.070) | 34 | 31 | 277.6 | 0.43 |
| Square 4 | 0.817 | 0.634 | -0.015 (0.008) | -0.324 (0.066) | 37 | 84 | 239.1 | 0.04 |
| Square 5 | 0.822 | 0.640 | -0.010 (0.008) | -0.319 (0.066) | 38 | 105 | 258.0 | 0.07 |
| Square 6 | 0.823 | 0.654 | -0.009 (0.007) | -0.318 (0.066) | 39 | 126 | 282.1 | 0.07 |
| Square 7 | 0.821 | 0.644 | -0.011 (0.007) | -0.320 (0.066) | 40 | 147 | 300.8 | 0.04 |
| Square 8 | 0.821 | 0.645 | -0.011 (0.007) | -0.321 (0.067) | 41 | 168 | 319.2 | 0.00 |
| Square-auto 8 | 0.821 | 0.644 | -0.011 (0.007) | -0.320 (0.066) | 39 | 119 | 320.6 | 0.00 |

### four, limit 4: mean RMSSE by group

| group | series | Basic | Full | Full+ | Square 1 | Square 2 | Square 3 | Square-auto | Power 1 | Square-auto joint |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| day-month 0.06 | 4 | 0.684 | 0.658 | 0.654 | 0.690 | 0.634 | 0.637 | 0.637 | 0.615 | 0.602 |
| day-month 0.2 | 4 | 1.309 | 0.744 | 0.743 | 0.871 | 0.732 | 0.732 | 0.732 | 0.789 | 0.688 |
| day-year 0.06 | 4 | 1.071 | 0.816 | 0.813 | 0.810 | 0.806 | 0.801 | 0.803 | 0.857 | 0.757 |
| day-year 0.2 | 4 | 1.536 | 0.892 | 0.852 | 0.888 | 0.867 | 0.841 | 0.841 | 0.855 | 0.765 |
| none | 4 | 0.938 | 0.927 | 0.928 | 0.936 | 0.939 | 0.940 | 0.940 | 0.940 | 0.953 |
| three pairs 0.06 | 4 | 0.996 | 0.748 | 0.754 | 0.939 | 0.834 | 0.767 | 0.767 | 0.935 | 0.742 |
| three pairs 0.2 | 4 | 1.456 | 1.040 | 1.026 | 1.337 | 1.136 | 1.103 | 1.111 | 1.435 | 0.932 |

### four: other paired differences (standard error)

| difference | limit 1 | limit 4 |
| --- | --- | --- |
| Square 3 less Full+ | +0.007 (0.009) | +0.007 (0.009) |
| Square-auto less Full+ | +0.006 (0.009) | +0.009 (0.010) |
| Power 1 less Square 1 | -0.003 (0.021) | -0.006 (0.020) |
| Power 3 less Square 3 | -0.014 (0.021) |  |
| Square-auto less Square 3 | -0.000 (0.001) | +0.002 (0.001) |
| Basic+ less Basic | +0.001 (0.003) | +0.001 (0.003) |
| Full+ less Full | -0.008 (0.005) | -0.008 (0.005) |
| Square-auto joint less Square-auto | -0.055 (0.022) | -0.056 (0.023) |
| Power 1 joint less Power 1 | -0.018 (0.010) | -0.029 (0.017) |
| Basic+ joint less Basic+ | -0.006 (0.007) | -0.006 (0.007) |

### four: agreement of the starts, forecasts

| limit | arm | other starts within 1% of the gain of the best | forecast difference from the best, median | 90% point | the same, starts within 1%: median | 90% point |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Square 1 | 0.774 | 0.076 | 0.846 | 0.046 | 0.925 |
| 1 | Square 2 | 0.821 | 0.032 | 0.155 | 0.034 | 0.155 |
| 1 | Square 3 | 0.857 | 0.035 | 0.214 | 0.038 | 0.216 |
| 1 | Power 1 | 0.214 | 0.206 | 0.987 | 0.118 | 0.836 |
| 1 | Power 2 | 0.119 | 0.146 | 0.812 | 0.055 | 0.131 |
| 1 | Power 3 | 0.190 | 0.139 | 0.762 | 0.048 | 0.178 |
| 4 | Square 1 | 0.786 | 0.076 | 0.901 | 0.046 | 1.056 |
| 4 | Square 2 | 0.821 | 0.033 | 0.155 | 0.034 | 0.155 |
| 4 | Square 3 | 0.857 | 0.032 | 0.139 | 0.035 | 0.140 |
| 4 | Power 1 | 0.310 | 0.185 | 0.837 | 0.080 | 0.835 |

Limit 1, Power 1: ratio of the largest to the smallest exponent among the four starts, median 23.59.

Limit 4, Power 1: ratio of the largest to the smallest exponent among the four starts, median 25.55.

### four: exponents d

| limit | arm | 10% | 25% | median | 75% | 90% | at 0.1 | at 10 | within 10% of 2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Power 1 | 0.14 | 1.09 | 3.67 | 10.00 | 10.00 | 0.11 | 0.36 | 0.07 |
| 1 | Power 2 | 0.18 | 1.58 | 6.01 | 10.00 | 10.00 | 0.07 | 0.27 | 0.05 |
| 1 | Power 3 | 0.21 | 1.76 | 6.76 | 10.00 | 10.00 | 0.05 | 0.27 | 0.04 |
| 1 | Power 1 joint | 0.16 | 0.99 | 2.11 | 10.00 | 10.00 | 0.11 | 0.32 | 0.11 |
| 4 | Power 1 | 0.14 | 1.09 | 5.15 | 10.00 | 10.00 | 0.11 | 0.36 | 0.07 |
| 4 | Power 1 joint | 0.10 | 0.99 | 2.63 | 10.00 | 10.00 | 0.14 | 0.39 | 0.07 |

### four: number of nodes chosen, shares

| arm | limit | series | mean | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Square-auto | 1 | 28 | 2.68 | 0.04 | 0.04 | 0.14 | 0.79 |  |  |  |  |  |
| Square-auto | 4 | 28 | 2.68 | 0.04 | 0.04 | 0.14 | 0.79 |  |  |  |  |  |
| Square-auto 8 | 1 | 28 | 5.50 | 0.04 | 0.00 | 0.07 | 0.14 | 0.14 | 0.07 | 0.04 | 0.21 | 0.29 |
| Square-auto 8 | 4 | 28 | 5.68 | 0.04 | 0.00 | 0.07 | 0.07 | 0.18 | 0.07 | 0.04 | 0.25 | 0.29 |

Values at the floor of the power: 0.

## electricity: 121 fits, 11 series at 11 origins

### electricity, limit 1

| arm | mean RMSSE | median RMSSE | less Full (standard error) | less Basic (standard error) | less TBATS (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 1.854 | 1.360 | +0.316 (0.113) |  | +0.260 (0.085) | 15 | 0 | 14.2 | 0.43 |
| Basic+ | 1.869 | 1.400 | +0.331 (0.124) | +0.015 (0.024) | +0.274 (0.095) | 25 | 0 | 14.2 |  |
| Full | 1.538 | 1.034 |  | -0.316 (0.113) | -0.056 (0.045) | 119 | 0 | 14.2 |  |
| Full+ | 1.531 | 1.063 | -0.007 (0.013) | -0.323 (0.114) | -0.064 (0.048) | 129 | 0 | 14.2 |  |
| Square 1 | 1.908 | 1.550 | +0.370 (0.185) | +0.054 (0.095) | +0.313 (0.158) | 26 | 17 | 16.7 | 0.02 |
| Square 2 | 1.662 | 1.292 | +0.124 (0.139) | -0.192 (0.065) | +0.067 (0.110) | 27 | 34 | 22.1 | 0.02 |
| Square 3 | 1.556 | 1.108 | +0.018 (0.090) | -0.298 (0.086) | -0.038 (0.070) | 28 | 51 | 31.7 | 0.17 |
| Square-auto | 1.590 | 1.136 | +0.052 (0.088) | -0.264 (0.096) | -0.004 (0.075) | 27 | 46 | 31.9 | 0.10 |
| Power 1 | 1.880 | 1.522 | +0.341 (0.187) | +0.026 (0.088) | +0.285 (0.159) | 26 | 19 | 25.3 | 0.60 |
| Power 2 | 1.682 | 1.303 | +0.144 (0.160) | -0.172 (0.069) | +0.088 (0.130) | 27 | 38 | 49.6 | 0.97 |
| Power 3 | 1.651 | 1.229 | +0.112 (0.134) | -0.203 (0.052) | +0.056 (0.103) | 28 | 57 | 86.8 | 1.00 |
| Basic+ joint | 1.871 | 1.411 | +0.333 (0.112) | +0.017 (0.030) | +0.277 (0.087) | 25 | 6 | 15.9 | 0.06 |
| Square-auto joint | 1.584 | 1.104 | +0.045 (0.087) | -0.270 (0.071) | -0.011 (0.070) | 27 | 52 | 38.2 | 0.54 |
| Power 1 joint | 1.812 | 1.472 | +0.274 (0.175) | -0.042 (0.074) | +0.217 (0.147) | 26 | 25 | 32.5 | 0.95 |
| Grown | 1.656 | 1.241 | +0.118 (0.062) | -0.198 (0.112) | +0.062 (0.066) | 113 | 0 | 22.2 (earlier run) |  |
| Grown + warp | 1.634 | 1.228 | +0.096 (0.065) | -0.220 (0.115) | +0.040 (0.071) | 114 | 15 | 74.6 (earlier run) |  |
| TBATS | 1.594 | 1.098 | +0.056 (0.045) | -0.260 (0.085) |  |  |  |  |  |
| Square 4 | 1.547 | 1.056 | +0.009 (0.046) | -0.307 (0.103) | -0.047 (0.049) | 29 | 68 | 39.7 | 0.51 |
| Square 5 | 1.534 | 1.095 | -0.005 (0.033) | -0.320 (0.105) | -0.061 (0.045) | 30 | 85 | 51.9 | 0.88 |
| Square 6 | 1.532 | 1.029 | -0.006 (0.025) | -0.322 (0.107) | -0.063 (0.041) | 31 | 102 | 67.1 | 0.88 |
| Square 7 | 1.539 | 1.077 | +0.001 (0.016) | -0.315 (0.107) | -0.055 (0.042) | 32 | 119 | 84.5 | 0.87 |
| Square 8 | 1.528 | 1.033 | -0.011 (0.018) | -0.326 (0.110) | -0.067 (0.044) | 33 | 136 | 103.4 | 0.83 |
| Square-auto 8 | 1.582 | 1.077 | +0.043 (0.030) | -0.272 (0.114) | -0.013 (0.058) | 30 | 92 | 103.8 | 0.63 |

### electricity, limit 4

| arm | mean RMSSE | median RMSSE | less Full (standard error) | less Basic (standard error) | less TBATS (standard error) | head columns | trained beyond Basic | CPU seconds with Basic | stopped by the limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Basic | 1.854 | 1.360 | +0.316 (0.113) |  | +0.260 (0.085) | 15 | 0 | 14.1 | 0.05 |
| Basic+ | 1.869 | 1.400 | +0.331 (0.124) | +0.015 (0.024) | +0.274 (0.095) | 25 | 0 | 14.1 |  |
| Full | 1.538 | 1.034 |  | -0.316 (0.113) | -0.056 (0.045) | 119 | 0 | 14.1 |  |
| Full+ | 1.531 | 1.063 | -0.007 (0.013) | -0.323 (0.114) | -0.064 (0.048) | 129 | 0 | 14.1 |  |
| Square 1 | 1.908 | 1.550 | +0.370 (0.185) | +0.054 (0.095) | +0.313 (0.158) | 26 | 17 | 16.7 | 0.00 |
| Square 2 | 1.663 | 1.292 | +0.125 (0.136) | -0.191 (0.062) | +0.068 (0.108) | 27 | 34 | 22.9 | 0.01 |
| Square 3 | 1.558 | 1.108 | +0.019 (0.088) | -0.296 (0.084) | -0.037 (0.067) | 28 | 51 | 34.6 | 0.01 |
| Square-auto | 1.585 | 1.136 | +0.047 (0.087) | -0.269 (0.093) | -0.009 (0.074) | 27 | 46 | 34.8 | 0.01 |
| Power 1 | 1.850 | 1.522 | +0.311 (0.173) | -0.004 (0.086) | +0.255 (0.150) | 26 | 19 | 36.5 | 0.12 |
| Power 2 | 1.649 | 1.251 | +0.111 (0.156) | -0.205 (0.071) | +0.054 (0.127) | 27 | 38 | 123.6 | 0.85 |
| Power 3 | 1.595 | 1.200 | +0.057 (0.103) | -0.259 (0.063) | +0.001 (0.077) | 28 | 57 | 266.8 | 0.97 |
| Basic+ joint | 1.880 | 1.434 | +0.342 (0.112) | +0.026 (0.033) | +0.285 (0.089) | 25 | 6 | 15.8 | 0.00 |
| Square-auto joint | 1.568 | 1.118 | +0.030 (0.093) | -0.286 (0.064) | -0.026 (0.073) | 27 | 52 | 46.5 | 0.09 |
| Power 1 joint | 1.736 | 1.347 | +0.198 (0.150) | -0.118 (0.068) | +0.141 (0.129) | 26 | 25 | 55.4 | 0.39 |
| Grown | 1.656 | 1.241 | +0.118 (0.062) | -0.198 (0.112) | +0.062 (0.066) | 113 | 0 | 22.2 (earlier run) |  |
| Grown + warp | 1.634 | 1.228 | +0.096 (0.065) | -0.220 (0.115) | +0.040 (0.071) | 114 | 15 | 74.6 (earlier run) |  |
| TBATS | 1.594 | 1.098 | +0.056 (0.045) | -0.260 (0.085) |  |  |  |  |  |
| Square 4 | 1.557 | 1.070 | +0.019 (0.046) | -0.297 (0.102) | -0.037 (0.047) | 29 | 68 | 47.7 | 0.03 |
| Square 5 | 1.538 | 1.100 | -0.001 (0.025) | -0.316 (0.107) | -0.057 (0.046) | 30 | 85 | 77.9 | 0.26 |
| Square 6 | 1.533 | 1.040 | -0.005 (0.021) | -0.321 (0.110) | -0.061 (0.046) | 31 | 102 | 116.3 | 0.28 |
| Square 7 | 1.529 | 1.050 | -0.009 (0.019) | -0.325 (0.107) | -0.065 (0.045) | 32 | 119 | 157.7 | 0.28 |
| Square 8 | 1.531 | 1.031 | -0.007 (0.016) | -0.323 (0.112) | -0.063 (0.046) | 33 | 136 | 195.9 | 0.21 |
| Square-auto 8 | 1.593 | 1.133 | +0.055 (0.027) | -0.261 (0.113) | -0.002 (0.056) | 30 | 94 | 196.3 | 0.21 |

### electricity, limit 4: mean RMSSE by group

| group | series | Basic | Full | Full+ | Square 1 | Square 2 | Square 3 | Square-auto | Power 1 | Power 3 | Square-auto joint | Grown | TBATS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| New England | 110 | 1.708 | 1.510 | 1.502 | 1.863 | 1.618 | 1.517 | 1.539 | 1.815 | 1.564 | 1.528 | 1.622 | 1.561 |
| GEF14 | 11 | 3.318 | 1.820 | 1.814 | 2.360 | 2.113 | 1.964 | 2.043 | 2.190 | 1.905 | 1.973 | 1.995 | 1.924 |

### electricity: other paired differences (standard error)

| difference | limit 1 | limit 4 |
| --- | --- | --- |
| Square 3 less Full+ | +0.025 (0.084) | +0.027 (0.082) |
| Square-auto less Full+ | +0.059 (0.082) | +0.055 (0.080) |
| Power 1 less Square 1 | -0.028 (0.025) | -0.058 (0.032) |
| Power 3 less Square 3 | +0.094 (0.073) | +0.038 (0.050) |
| Square-auto less Square 3 | +0.034 (0.018) | +0.028 (0.018) |
| Basic+ less Basic | +0.015 (0.024) | +0.015 (0.024) |
| Full+ less Full | -0.007 (0.013) | -0.007 (0.013) |
| Square-auto joint less Square-auto | -0.007 (0.033) | -0.017 (0.039) |
| Power 1 joint less Power 1 | -0.068 (0.026) | -0.114 (0.050) |
| Basic+ joint less Basic+ | +0.003 (0.039) | +0.011 (0.043) |
| Square-auto less Grown | -0.066 (0.073) | -0.071 (0.073) |
| Power 3 less Grown | -0.006 (0.119) | -0.061 (0.089) |

### electricity: agreement of the starts, forecasts

| limit | arm | other starts within 1% of the gain of the best | forecast difference from the best, median | 90% point | the same, starts within 1%: median | 90% point |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Square 1 | 0.380 | 0.862 | 2.976 | 0.001 | 0.968 |
| 1 | Square 2 | 0.457 | 0.283 | 0.955 | 0.002 | 0.693 |
| 1 | Square 3 | 0.815 | 0.229 | 0.736 | 0.223 | 0.696 |
| 1 | Power 1 | 0.107 | 1.087 | 2.918 | 0.136 | 2.331 |
| 1 | Power 2 | 0.041 | 0.451 | 0.979 | 0.155 | 0.503 |
| 1 | Power 3 | 0.107 | 0.360 | 0.954 | 0.203 | 0.524 |
| 4 | Square 1 | 0.391 | 0.849 | 2.975 | 0.001 | 0.956 |
| 4 | Square 2 | 0.455 | 0.281 | 0.989 | 0.002 | 0.696 |
| 4 | Square 3 | 0.818 | 0.229 | 0.728 | 0.223 | 0.707 |
| 4 | Power 1 | 0.171 | 1.063 | 3.074 | 0.078 | 3.870 |
| 4 | Power 2 | 0.105 | 0.429 | 1.023 | 0.185 | 0.480 |
| 4 | Power 3 | 0.193 | 0.328 | 0.885 | 0.173 | 0.577 |

Limit 1, Power 1: ratio of the largest to the smallest exponent among the four starts, median 25.26.

Limit 4, Power 1: ratio of the largest to the smallest exponent among the four starts, median 25.85.

### electricity: exponents d

| limit | arm | 10% | 25% | median | 75% | 90% | at 0.1 | at 10 | within 10% of 2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Power 1 | 0.10 | 0.18 | 1.41 | 3.91 | 7.61 | 0.20 | 0.07 | 0.02 |
| 1 | Power 2 | 0.10 | 0.25 | 3.27 | 10.00 | 10.00 | 0.18 | 0.29 | 0.01 |
| 1 | Power 3 | 0.10 | 1.14 | 5.38 | 10.00 | 10.00 | 0.19 | 0.33 | 0.01 |
| 1 | Power 1 joint | 0.10 | 0.13 | 1.22 | 5.13 | 10.00 | 0.23 | 0.12 | 0.00 |
| 4 | Power 1 | 0.10 | 0.30 | 1.51 | 4.16 | 10.00 | 0.19 | 0.14 | 0.02 |
| 4 | Power 2 | 0.10 | 0.30 | 5.19 | 10.00 | 10.00 | 0.19 | 0.37 | 0.02 |
| 4 | Power 3 | 0.10 | 0.22 | 7.06 | 10.00 | 10.00 | 0.19 | 0.41 | 0.02 |
| 4 | Power 1 joint | 0.10 | 0.17 | 1.24 | 5.67 | 10.00 | 0.20 | 0.19 | 0.01 |

### electricity: number of nodes chosen, shares

| arm | limit | series | mean | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Square-auto | 1 | 121 | 2.69 | 0.00 | 0.08 | 0.14 | 0.78 |  |  |  |  |  |
| Square-auto | 4 | 121 | 2.72 | 0.00 | 0.07 | 0.13 | 0.79 |  |  |  |  |  |
| Square-auto 8 | 1 | 121 | 5.40 | 0.00 | 0.04 | 0.03 | 0.15 | 0.12 | 0.14 | 0.16 | 0.14 | 0.21 |
| Square-auto 8 | 4 | 121 | 5.54 | 0.00 | 0.04 | 0.03 | 0.14 | 0.10 | 0.14 | 0.18 | 0.09 | 0.27 |

Values at the floor of the power: 0.
