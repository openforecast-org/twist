# One product A(year) x P(day) in place of the day-by-year cross terms of TwistTS

Exploration data only; the package is unchanged and the holdout was not read. Script: `experiments/electricity/rank_one_prototype.py`; numbers: `rank_one_prototype.json` (all tables) and `rank_one_prototype.csv` (one row per series and origin).

## Findings

**The cost of arm C is in training the clocks, not in the number of cross terms.** With the clocks taken from an ordinary fit and held, the full matrix of 32 cross-term weights is one linear solve of a fraction of a second, and it forecasts as well as arm C. The product of two curves then saves parameters but no time, and for hourly data it tends to be less accurate.

A: defaults. C: forced cross terms, clocks trained with them. R: one product, clocks held from a fit with a yearly clock. Ra: the same on the fit of A, yearly clock not warped. F and Fa: all 32 weights (daily 24) at the clocks of R and of Ra.

| hourly, 48 hours, 11 series x 11 origins | A | C | R | Ra | F | Fa | TBATS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mean RMSSE | 1.854 | 1.601 | 1.679 | 1.657 | 1.610 | 1.586 | 1.594 |
| median RMSSE | 1.360 | 1.182 | 1.295 | 1.272 | 1.162 | 1.098 | 1.098 |
| share of the gap closed (90% interval) | | 97% (58 to 157) | 67% (35 to 118) | 76% (48 to 125) | 94% (60 to 147) | 103% (74 to 155) | |
| less C (standard error) | 0.253 (0.097) | | 0.078 (0.045) | 0.055 (0.050) | 0.009 (0.018) | -0.016 (0.032) | -0.007 (0.068) |
| hours 13-19: mean RMSSE | 2.461 | 2.002 | 2.193 | 2.171 | 2.011 | 1.984 | 1.988 |
| hours 13-19: share closed (90% interval) | | 97% (57 to 156) | 57% (19 to 107) | 61% (26 to 115) | 95% (56 to 153) | 101% (69 to 163) | |
| CPU seconds per fit, 22 common fits | 9.8 | 113.8 | 55.9 | 9.9 | as R | as Ra | |
| weights and warps | 19 | 58 | 37 | 30 | 58 | 51 | |

* **R is better than A and probably worse than C.** R less A is -0.175 (0.067). R less C is 0.078 (0.045), and 0.191 (0.102) at hours 13-19: a little under two standard errors, so not established by these 11 origins alone. C is better in 67% of the single fits. Against F, which differs from R in the rank only, the loss is the same: 0.069 (0.039).
* **GEF14 loses nothing with rank one, New England does.** GEF14: C 1.987, R 2.013, TBATS 1.924. New England: A 1.708, C 1.563, R 1.646, TBATS 1.561; there R is not distinguishable from A either: -0.062 (0.072).
* **Daily, 14 days, 11 series x 50 origins: rank one is enough, but nothing beats A clearly.** A 1.198, C 1.149, R 1.147, Ra 1.158, TBATS 1.116. R less C is -0.002 (0.004). R closes 62% of the gap, interval -16% to 245%.

**Rank two is needed for hourly data, not for daily data (training fits only).** Hourly, one product gives 81% of the reduction of the one-step MSE that the full matrix gives (97% in GEF14, 66% in VT, 80% to 86% in the other series), two products 98%; BIC prefers two to one in all 121 fits. Daily: 78% and 93%, and BIC prefers one in all 550 fits. BIC treats the one-step errors as independent, which they are not. No forecast error of rank two was computed. The earlier "93% in the first component" counted squares of the coefficients. The fit is made on hour-to-hour changes, where the high harmonics of the day weigh more, and there the first component has less.

**The estimated product is the first component of C, except in VT.** Median cosine with it: 0.96 for the yearly and 0.99 for the daily curve; size 0.97 of it (daily data 0.999, 1.000 and 0.995). In VT the median is 0.55 and 0.72: its first two components are of similar size, and the fit on changes probably mixes or swaps them.

**Convergence is not a problem.** All 11 starts of every fit of R and Ra (one from a linear solve, ten random) converged to the same objective. Hourly: 5 to 30 sweeps, weights equal to 1e-5. Daily: up to 152 sweeps, weights equal to 3e-4. The scale and sign of A and P cannot reach the forecasts, because the objective and the forecasts depend on their product only.

**Cost.** The product step, with 11 starts, takes 0.09 s hourly and 0.02 s daily. The rest of R is the ordinary fit with a yearly clock, so R costs half of C and five to six times A. Ra costs the same as A. Daily: A 0.37 s, C 0.97, R 0.59, Ra 0.39. All times: one thread per fit, 8 fits at a time in random order, about 2 to 3 other cores busy on the machine.

**The level had to be handled differently from the brief.** The values of the level of the ordinary fit cannot be kept. With alpha at 0.9999 the level is y less the fitted waves, so whatever the waves miss, the interaction included, is already in the level. With those values kept (variant L) the product comes out at 0.003% of its size in R, and the forecasts are those of the fit without a product: hourly 1.872. R keeps the smoother and its alpha, estimates the weights from one-step errors, as the package itself does for C, and then recomputes the level.

**The warp of the yearly clock is only partly identified, and is not needed.** In the fits, k or 1/k is 1.2 to 1.4 for the middle half of the fits. The mirror image (1/k and half a cycle of shift) fits the same, and in GEF14 k is near 1, where the shift is arbitrary. The harmonics 1 and 2 of an unwarped year do as well: Ra less R is -0.022 (0.018) hourly and 0.010 (0.024) daily.

**What went worse.** No fit failed. R is worse than C by more than 0.3 in 14 of 121 hourly fits and better by as much in 2; the worst is 0.94. The loss is largest in spring and summer, and at steps 1-6, 13-18 and 37-48. At steps 7-12 and in autumn R is not worse than C.

## Specification, fixed before any forecast error

Committed with the evaluation code before the fits (9eb15ba) and not changed since; the full text is the docstring of the script.

* **Terms.** The additive part of the ordinary fit, plus A P. P: daily harmonics 1-4 (daily data: weekly 1-3); A: yearly harmonics 1-2; sines and centred cosines of the warped clocks, the orders of arm C. 11 free numbers against 32 (daily 9 against 24).
* **Clocks.** R: from `TwistTS` with a yearly clock and its own harmonics 1-2, no cross terms (arm C0). Ra: from arm A, the yearly clock with k = 1.
* **Estimation.** Alternating ridge least squares on one-step errors at the alpha of the ordinary fit; the additive weights are solved again in every step (eliminated by a Schur complement).
* **Ridge.** 1e-6, the package's default, on every weight times the size of its column, for the product on the squares of the elements of b a'. It does not depend on how the size is split between A and P.
* **Start.** The first singular pair of the full linear solve at the same clocks (arm C is not used), and 10 random starts; the lowest objective is taken.
* **Stop.** A sweep gains less than 1e-12 of the objective without a product; at most 5000 sweeps.
* **Normalisation, for reporting only.** A has root mean square 1 over the year and is positive on average in July and August.
* **Arms.** R is the primary arm. Ra, F, Fa and L were declared in the same commit.

Checks before the fits: a known product is recovered; at the cached clocks of C the calculation repeats the cached forecasts of C within 3e-5 of the RMSSE scale hourly and 0.012 daily (six fits). All refits of A, C0 and C repeat the cached forecasts wherever these exist.

## Limits

* Eleven hourly origins, all Sundays at midnight, and about two independent series. The intervals and standard errors resample or compare origins only.
* The hypothesis (C, rank one) came from the same origins. Fa has the lowest mean of eight methods, but its differences from C, F and TBATS are far inside their errors; it is a candidate, not a winner.
* That the clocks need not be trained with the cross terms is shown for these series only, whose daily clocks are well determined without them.
* The window holds each season twice; a yearly change that does not repeat is not tested.
* The orders 4 and 2 were taken over from C; no others were tried.
* CPU seconds of C come from 22 of its 121 fits (two origins per series), compared with the other arms on the same 22.
* The numbers of parameters leave out the level (alpha, start, drift). Those of F and Fa follow from the tables: the full matrix in place of the product.

## How to read the tables

As in `interaction_diagnostic.md`. "Pairs": negative means the first is better. "Gain of rank r / full": share of the reduction of the training one-step MSE, from no product to the full matrix, that rank r gives. "Yearly curve", "daily curve", "surface": cosine with the first component of arm C. "First start is not the best", "BIC prefers": 0 or 1 per fit.

<!-- tables below are written by rank_one_prototype.py evaluate -->

## Hourly data, 48 hours ahead: 11 series x 11 origins

### all steps, all series (121 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1.854 | 1.360 | 0.000 | 0.000 | 0.000 | 5.023 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| C | 1.601 | 1.182 | -0.253 | 0.097 | 0.603 | 3.624 | 0.974 | 0.58 to 1.57 | 1.315 | 0.81 to 1.88 |
| R | 1.679 | 1.295 | -0.175 | 0.067 | 0.587 | 3.921 | 0.674 | 0.35 to 1.18 | 1.036 | 0.60 to 1.58 |
| TBATS | 1.594 | 1.098 | -0.259 | 0.085 | 0.612 | 3.959 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |
| Ra | 1.657 | 1.272 | -0.197 | 0.064 | 0.570 | 3.866 | 0.761 | 0.48 to 1.25 | 1.088 | 0.74 to 1.62 |
| F | 1.610 | 1.162 | -0.244 | 0.089 | 0.620 | 3.726 | 0.939 | 0.60 to 1.47 | 1.220 | 0.81 to 1.67 |
| Fa | 1.586 | 1.098 | -0.268 | 0.084 | 0.694 | 3.683 | 1.034 | 0.74 to 1.55 | 1.260 | 0.91 to 1.68 |
| L | 1.872 | 1.324 | 0.018 | 0.017 | 0.380 | 5.073 | -0.068 | -0.24 to 0.03 | -0.047 | -0.25 to 0.05 |

### Paired differences of the RMSSE, all steps, all series

|  | mean | s.e. | share of fits better | worst single fit |
| --- | --- | --- | --- | --- |
| R less C | 0.078 | 0.045 | 0.331 | 0.938 |
| R less TBATS | 0.085 | 0.070 | 0.380 | 1.242 |
| R less A | -0.175 | 0.067 | 0.587 | 0.644 |
| Ra less C | 0.055 | 0.050 | 0.488 | 1.341 |
| Ra less R | -0.022 | 0.018 | 0.612 | 0.725 |
| Ra less TBATS | 0.062 | 0.066 | 0.455 | 1.242 |
| F less C | 0.009 | 0.018 | 0.430 | 0.797 |
| R less F | 0.069 | 0.039 | 0.281 | 0.440 |
| Fa less C | -0.016 | 0.032 | 0.587 | 1.283 |
| Ra less Fa | 0.071 | 0.039 | 0.298 | 0.416 |
| L less A | 0.018 | 0.017 | 0.380 | 0.570 |

### all steps, GEF14 (11 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 3.318 | 3.651 | 0.000 | 0.000 | 0.000 | 13.397 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| C | 1.987 | 2.181 | -1.330 | 0.276 | 0.909 | 4.925 | 0.955 | 0.79 to 1.25 | 0.993 | 0.86 to 1.19 |
| R | 2.013 | 2.163 | -1.305 | 0.292 | 0.909 | 5.099 | 0.936 | 0.78 to 1.20 | 0.972 | 0.83 to 1.15 |
| TBATS | 1.924 | 1.624 | -1.393 | 0.409 | 0.909 | 4.863 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |
| Ra | 2.002 | 2.095 | -1.315 | 0.275 | 0.909 | 5.043 | 0.944 | 0.79 to 1.22 | 0.979 | 0.85 to 1.16 |
| F | 1.996 | 2.181 | -1.321 | 0.276 | 0.909 | 4.958 | 0.948 | 0.79 to 1.23 | 0.989 | 0.85 to 1.19 |
| Fa | 1.990 | 2.116 | -1.328 | 0.261 | 0.909 | 4.938 | 0.953 | 0.79 to 1.26 | 0.991 | 0.86 to 1.19 |
| L | 3.326 | 3.716 | 0.008 | 0.019 | 0.545 | 13.404 | -0.006 | -0.04 to 0.01 | -0.001 | -0.04 to 0.02 |

### Paired differences of the RMSSE, all steps, GEF14

|  | mean | s.e. | share of fits better | worst single fit |
| --- | --- | --- | --- | --- |
| R less C | 0.026 | 0.026 | 0.455 | 0.205 |
| R less TBATS | 0.089 | 0.189 | 0.545 | 1.242 |
| R less A | -1.305 | 0.292 | 0.909 | 0.420 |
| Ra less C | 0.015 | 0.018 | 0.364 | 0.147 |
| Ra less R | -0.011 | 0.023 | 0.545 | 0.141 |
| Ra less TBATS | 0.078 | 0.191 | 0.636 | 1.242 |
| F less C | 0.009 | 0.004 | 0.273 | 0.029 |
| R less F | 0.017 | 0.027 | 0.545 | 0.209 |
| Fa less C | 0.002 | 0.023 | 0.636 | 0.146 |
| Ra less Fa | 0.013 | 0.025 | 0.545 | 0.185 |
| L less A | 0.008 | 0.019 | 0.545 | 0.133 |

### all steps, New England (10) (110 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1.708 | 1.282 | 0.000 | 0.000 | 0.000 | 4.186 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| C | 1.563 | 1.163 | -0.145 | 0.103 | 0.573 | 3.494 | 0.992 | -0.65 to 3.39 | 2.183 | -2.66 to 7.00 |
| R | 1.646 | 1.288 | -0.062 | 0.072 | 0.555 | 3.804 | 0.425 | -1.07 to 1.97 | 1.206 | -2.10 to 4.52 |
| TBATS | 1.561 | 1.080 | -0.146 | 0.102 | 0.582 | 3.869 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |
| Ra | 1.622 | 1.202 | -0.086 | 0.065 | 0.536 | 3.748 | 0.586 | -0.45 to 2.07 | 1.382 | -1.92 to 4.50 |
| F | 1.572 | 1.150 | -0.136 | 0.095 | 0.591 | 3.602 | 0.931 | -0.46 to 2.94 | 1.842 | -2.05 to 5.74 |
| Fa | 1.545 | 1.078 | -0.162 | 0.087 | 0.673 | 3.558 | 1.112 | -0.48 to 3.37 | 1.983 | -2.59 to 6.32 |
| L | 1.726 | 1.302 | 0.019 | 0.020 | 0.364 | 4.239 | -0.128 | -0.89 to 0.41 | -0.170 | -1.35 to 1.39 |

### Paired differences of the RMSSE, all steps, New England (10)

|  | mean | s.e. | share of fits better | worst single fit |
| --- | --- | --- | --- | --- |
| R less C | 0.083 | 0.051 | 0.318 | 0.938 |
| R less TBATS | 0.084 | 0.083 | 0.364 | 1.084 |
| R less A | -0.062 | 0.072 | 0.555 | 0.644 |
| Ra less C | 0.059 | 0.056 | 0.500 | 1.341 |
| Ra less R | -0.024 | 0.022 | 0.618 | 0.725 |
| Ra less TBATS | 0.060 | 0.078 | 0.436 | 1.028 |
| F less C | 0.009 | 0.020 | 0.445 | 0.797 |
| R less F | 0.074 | 0.044 | 0.255 | 0.440 |
| Fa less C | -0.017 | 0.036 | 0.582 | 1.283 |
| Ra less Fa | 0.077 | 0.043 | 0.273 | 0.416 |
| L less A | 0.019 | 0.020 | 0.364 | 0.570 |

### Mean RMSSE per series, all steps

|  | A | C | R | TBATS | Ra | F | Fa | L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 3.318 | 1.987 | 2.013 | 1.924 | 2.002 | 1.996 | 1.990 | 3.326 |
| ME | 1.179 | 1.100 | 1.119 | 1.063 | 1.122 | 1.044 | 1.034 | 1.181 |
| NH | 1.530 | 1.394 | 1.482 | 1.415 | 1.481 | 1.409 | 1.406 | 1.531 |
| VT | 1.395 | 1.313 | 1.404 | 1.236 | 1.393 | 1.291 | 1.268 | 1.406 |
| CT | 2.025 | 1.786 | 1.908 | 1.755 | 1.836 | 1.863 | 1.789 | 2.076 |
| RI | 1.897 | 1.691 | 1.787 | 1.761 | 1.765 | 1.712 | 1.694 | 1.906 |
| SEMASS | 1.903 | 1.702 | 1.783 | 1.656 | 1.794 | 1.699 | 1.698 | 1.917 |
| WCMASS | 1.695 | 1.570 | 1.702 | 1.592 | 1.620 | 1.635 | 1.555 | 1.755 |
| NEMASSBOST | 1.992 | 1.817 | 1.882 | 1.851 | 1.929 | 1.823 | 1.872 | 1.936 |
| MASS | 1.761 | 1.689 | 1.768 | 1.691 | 1.687 | 1.690 | 1.613 | 1.840 |
| TOTAL | 1.698 | 1.565 | 1.620 | 1.596 | 1.592 | 1.548 | 1.521 | 1.714 |

### hours 13-19, all series (121 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 2.461 | 1.795 | 0.000 | 0.000 | 0.000 | 9.518 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| C | 2.002 | 1.467 | -0.459 | 0.204 | 0.653 | 5.882 | 0.970 | 0.57 to 1.56 | 1.185 | 0.75 to 1.94 |
| R | 2.193 | 1.714 | -0.268 | 0.143 | 0.570 | 6.716 | 0.567 | 0.19 to 1.07 | 0.913 | 0.47 to 1.60 |
| TBATS | 1.988 | 1.451 | -0.473 | 0.203 | 0.612 | 6.449 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |
| Ra | 2.171 | 1.717 | -0.290 | 0.140 | 0.554 | 6.631 | 0.612 | 0.26 to 1.15 | 0.941 | 0.55 to 1.67 |
| F | 2.011 | 1.488 | -0.449 | 0.197 | 0.661 | 5.993 | 0.950 | 0.56 to 1.53 | 1.149 | 0.73 to 1.89 |
| Fa | 1.984 | 1.408 | -0.477 | 0.187 | 0.702 | 5.910 | 1.007 | 0.69 to 1.63 | 1.176 | 0.86 to 1.92 |
| L | 2.478 | 1.857 | 0.017 | 0.022 | 0.413 | 9.559 | -0.036 | -0.23 to 0.03 | -0.013 | -0.18 to 0.04 |

### Paired differences of the RMSSE, hours 13-19, all series

|  | mean | s.e. | share of fits better | worst single fit |
| --- | --- | --- | --- | --- |
| R less C | 0.191 | 0.102 | 0.339 | 1.128 |
| R less TBATS | 0.205 | 0.141 | 0.322 | 2.209 |
| R less A | -0.268 | 0.143 | 0.570 | 1.364 |
| Ra less C | 0.169 | 0.110 | 0.380 | 1.576 |
| Ra less R | -0.021 | 0.021 | 0.595 | 0.806 |
| Ra less TBATS | 0.184 | 0.141 | 0.380 | 2.105 |
| F less C | 0.009 | 0.020 | 0.463 | 0.673 |
| R less F | 0.181 | 0.095 | 0.289 | 1.050 |
| Fa less C | -0.018 | 0.040 | 0.562 | 1.443 |
| Ra less Fa | 0.187 | 0.093 | 0.289 | 1.049 |
| L less A | 0.017 | 0.022 | 0.413 | 0.692 |

### hours 13-19, GEF14 (11 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 4.859 | 5.241 | 0.000 | 0.000 | 0.000 | 29.974 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| C | 2.613 | 2.907 | -2.246 | 0.523 | 0.909 | 8.757 | 0.778 | 0.65 to 0.93 | 0.877 | 0.78 to 0.97 |
| R | 2.713 | 2.865 | -2.146 | 0.548 | 0.909 | 9.442 | 0.744 | 0.61 to 0.88 | 0.849 | 0.75 to 0.93 |
| TBATS | 1.973 | 1.726 | -2.886 | 0.695 | 0.909 | 5.781 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |
| Ra | 2.680 | 2.761 | -2.179 | 0.525 | 0.909 | 9.269 | 0.755 | 0.64 to 0.89 | 0.856 | 0.77 to 0.93 |
| F | 2.655 | 2.907 | -2.204 | 0.531 | 0.909 | 8.908 | 0.764 | 0.64 to 0.91 | 0.871 | 0.77 to 0.96 |
| Fa | 2.624 | 2.797 | -2.235 | 0.509 | 0.909 | 8.768 | 0.774 | 0.66 to 0.92 | 0.877 | 0.79 to 0.97 |
| L | 4.877 | 5.361 | 0.018 | 0.028 | 0.455 | 29.995 | -0.006 | -0.03 to 0.01 | -0.001 | -0.03 to 0.02 |

### Paired differences of the RMSSE, hours 13-19, GEF14

|  | mean | s.e. | share of fits better | worst single fit |
| --- | --- | --- | --- | --- |
| R less C | 0.099 | 0.054 | 0.364 | 0.346 |
| R less TBATS | 0.740 | 0.292 | 0.364 | 2.209 |
| R less A | -2.146 | 0.548 | 0.909 | 1.364 |
| Ra less C | 0.066 | 0.048 | 0.364 | 0.380 |
| Ra less R | -0.033 | 0.031 | 0.636 | 0.195 |
| Ra less TBATS | 0.707 | 0.293 | 0.364 | 2.105 |
| F less C | 0.041 | 0.031 | 0.455 | 0.342 |
| R less F | 0.058 | 0.048 | 0.455 | 0.334 |
| Fa less C | 0.011 | 0.043 | 0.455 | 0.269 |
| Ra less Fa | 0.056 | 0.048 | 0.364 | 0.311 |
| L less A | 0.018 | 0.028 | 0.455 | 0.146 |

### hours 13-19, New England (10) (110 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 2.221 | 1.648 | 0.000 | 0.000 | 0.000 | 7.473 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| C | 1.941 | 1.442 | -0.280 | 0.213 | 0.627 | 5.594 | 1.208 | -1.24 to 3.74 | 1.964 | -2.52 to 4.73 |
| R | 2.141 | 1.683 | -0.081 | 0.148 | 0.536 | 6.443 | 0.347 | -1.57 to 2.03 | 1.076 | -2.04 to 3.05 |
| TBATS | 1.989 | 1.436 | -0.232 | 0.226 | 0.582 | 6.516 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |
| Ra | 2.121 | 1.657 | -0.101 | 0.142 | 0.518 | 6.367 | 0.434 | -1.17 to 1.93 | 1.155 | -1.66 to 2.94 |
| F | 1.947 | 1.438 | -0.274 | 0.208 | 0.636 | 5.701 | 1.181 | -1.38 to 3.58 | 1.852 | -2.34 to 4.50 |
| Fa | 1.920 | 1.360 | -0.301 | 0.194 | 0.682 | 5.624 | 1.297 | -1.37 to 4.04 | 1.933 | -2.49 to 4.66 |
| L | 2.238 | 1.702 | 0.017 | 0.025 | 0.409 | 7.516 | -0.074 | -0.69 to 0.47 | -0.045 | -0.61 to 0.57 |

### Paired differences of the RMSSE, hours 13-19, New England (10)

|  | mean | s.e. | share of fits better | worst single fit |
| --- | --- | --- | --- | --- |
| R less C | 0.200 | 0.112 | 0.336 | 1.128 |
| R less TBATS | 0.151 | 0.156 | 0.318 | 1.620 |
| R less A | -0.081 | 0.148 | 0.536 | 1.290 |
| Ra less C | 0.180 | 0.120 | 0.382 | 1.576 |
| Ra less R | -0.020 | 0.025 | 0.591 | 0.806 |
| Ra less TBATS | 0.131 | 0.154 | 0.382 | 1.644 |
| F less C | 0.006 | 0.021 | 0.464 | 0.673 |
| R less F | 0.193 | 0.106 | 0.273 | 1.050 |
| Fa less C | -0.021 | 0.045 | 0.573 | 1.443 |
| Ra less Fa | 0.200 | 0.103 | 0.282 | 1.049 |
| L less A | 0.017 | 0.025 | 0.409 | 0.692 |

### Mean RMSSE per series, hours 13-19

|  | A | C | R | TBATS | Ra | F | Fa | L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 4.859 | 2.613 | 2.713 | 1.973 | 2.680 | 2.655 | 2.624 | 4.877 |
| ME | 1.370 | 1.168 | 1.344 | 1.182 | 1.332 | 1.140 | 1.113 | 1.387 |
| NH | 2.016 | 1.765 | 1.963 | 1.836 | 1.982 | 1.773 | 1.783 | 2.009 |
| VT | 1.766 | 1.538 | 1.820 | 1.521 | 1.810 | 1.551 | 1.528 | 1.774 |
| CT | 2.656 | 2.283 | 2.449 | 2.239 | 2.396 | 2.314 | 2.244 | 2.700 |
| RI | 2.515 | 2.152 | 2.350 | 2.270 | 2.329 | 2.164 | 2.142 | 2.518 |
| SEMASS | 2.531 | 2.131 | 2.323 | 2.197 | 2.401 | 2.136 | 2.171 | 2.514 |
| WCMASS | 2.249 | 2.013 | 2.250 | 2.075 | 2.161 | 2.061 | 1.966 | 2.312 |
| NEMASSBOST | 2.542 | 2.247 | 2.418 | 2.339 | 2.429 | 2.249 | 2.296 | 2.488 |
| MASS | 2.337 | 2.146 | 2.339 | 2.217 | 2.259 | 2.132 | 2.053 | 2.425 |
| TOTAL | 2.228 | 1.967 | 2.150 | 2.015 | 2.108 | 1.952 | 1.906 | 2.256 |

### MSE by season (origins)

|  | winter (2) | spring (3) | summer (3) | autumn (3) |
| --- | --- | --- | --- | --- |
| A | 2.965 | 3.083 | 9.893 | 3.465 |
| C | 2.012 | 1.770 | 6.919 | 3.259 |
| R | 2.159 | 2.185 | 7.741 | 3.013 |
| TBATS | 1.446 | 1.789 | 8.190 | 3.575 |
| Ra | 2.079 | 2.099 | 7.605 | 3.084 |
| F | 1.953 | 1.777 | 7.320 | 3.261 |
| Fa | 1.856 | 1.682 | 7.225 | 3.361 |
| L | 2.997 | 3.104 | 10.064 | 3.434 |

### Scaled RMSE by step

| steps | A | C | R | TBATS | Ra | F | Fa | L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1-6 | 0.806 | 0.457 | 0.556 | 0.583 | 0.515 | 0.524 | 0.489 | 0.825 |
| 7-12 | 1.404 | 1.196 | 1.185 | 1.181 | 1.206 | 1.200 | 1.220 | 1.391 |
| 13-18 | 2.579 | 1.781 | 1.903 | 1.943 | 1.931 | 1.808 | 1.840 | 2.545 |
| 19-24 | 1.932 | 1.773 | 1.814 | 1.933 | 1.808 | 1.779 | 1.781 | 1.945 |
| 25-30 | 1.480 | 1.443 | 1.453 | 1.564 | 1.454 | 1.477 | 1.479 | 1.477 |
| 31-36 | 2.169 | 2.085 | 2.109 | 2.170 | 2.071 | 2.133 | 2.104 | 2.205 |
| 37-42 | 3.685 | 2.960 | 3.120 | 3.000 | 3.097 | 2.994 | 2.970 | 3.701 |
| 43-48 | 2.590 | 2.419 | 2.540 | 2.504 | 2.492 | 2.442 | 2.398 | 2.638 |

### CPU seconds per fit, one thread, the 22 fits that all arms share

|  | mean | median | max | median ratio to A | median ratio to C |
| --- | --- | --- | --- | --- | --- |
| A | 9.810 | 9.627 | 17.294 | 1.000 | 0.085 |
| C | 113.816 | 114.151 | 224.371 | 11.827 | 1.000 |
| R | 55.941 | 53.274 | 112.380 | 5.571 | 0.465 |
| Ra | 9.876 | 9.703 | 17.359 | 1.007 | 0.085 |
| product step of R alone | 0.087 | 0.085 | 0.167 | 0.009 | 0.001 |

### Mean number of parameters: weights and warps (the level apart)

|  | weights | of these, interaction with the year | warps | total |
| --- | --- | --- | --- | --- |
| A | 15.0 | 0.0 | 4.0 | 19.0 |
| C | 52.4 | 32.0 | 6.0 | 58.4 |
| R | 30.9 | 11.0 | 6.0 | 36.9 |
| Ra | 26.0 | 11.0 | 4.0 | 30.0 |

### R: convergence, rank and likeness to the first component of arm C, medians per series

|  | not converged | sweeps, first start | sweeps, most | starts at the best objective | first start is not the best | largest distance of M | MSE, rank 1 / rank 0 | gain of rank 1 / full | gain of rank 2 / full | BIC prefers rank 2 to 1 | BIC prefers full to 2 | rank 2: starts at the best | rank 0 repeats the package to | yearly curve | daily curve | surface | size ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 0.000 | 5.000 | 7.000 | 1.000 | 0.000 | 0.000 | 0.473 | 0.965 | 0.993 | 1.000 | 1.000 | 1.000 | 0.000 | 0.999 | 1.000 | 0.999 | 0.999 |
| ME | 0.000 | 10.000 | 13.000 | 1.000 | 0.000 | 0.000 | 0.799 | 0.799 | 0.975 | 1.000 | 1.000 | 1.000 | 0.000 | 0.888 | 0.971 | 0.863 | 0.917 |
| NH | 0.000 | 10.000 | 12.000 | 1.000 | 0.000 | 0.000 | 0.737 | 0.806 | 0.987 | 1.000 | 0.000 | 1.000 | 0.000 | 0.937 | 0.990 | 0.928 | 0.955 |
| VT | 0.000 | 18.000 | 20.000 | 1.000 | 0.000 | 0.000 | 0.870 | 0.663 | 0.973 | 1.000 | 0.000 | 1.000 | 0.000 | 0.548 | 0.720 | 0.395 | 0.796 |
| CT | 0.000 | 8.000 | 10.000 | 1.000 | 0.000 | 0.000 | 0.669 | 0.859 | 0.992 | 1.000 | 0.000 | 1.000 | 0.000 | 0.981 | 0.999 | 0.980 | 0.989 |
| RI | 0.000 | 9.000 | 12.000 | 1.000 | 0.000 | 0.000 | 0.693 | 0.821 | 0.987 | 1.000 | 1.000 | 1.000 | 0.000 | 0.967 | 0.996 | 0.961 | 0.970 |
| SEMASS | 0.000 | 10.000 | 13.000 | 1.000 | 0.000 | 0.000 | 0.696 | 0.800 | 0.989 | 1.000 | 0.000 | 1.000 | 0.000 | 0.962 | 0.997 | 0.959 | 0.973 |
| WCMASS | 0.000 | 10.000 | 13.000 | 1.000 | 0.000 | 0.000 | 0.718 | 0.807 | 0.987 | 1.000 | 0.000 | 1.000 | 0.000 | 0.953 | 0.994 | 0.947 | 0.965 |
| NEMASSBOST | 0.000 | 8.000 | 11.000 | 1.000 | 0.000 | 0.000 | 0.732 | 0.847 | 0.985 | 1.000 | 0.000 | 1.000 | 0.000 | 0.977 | 0.998 | 0.975 | 0.980 |
| MASS | 0.000 | 9.000 | 12.000 | 1.000 | 0.000 | 0.000 | 0.706 | 0.820 | 0.990 | 1.000 | 0.000 | 1.000 | 0.000 | 0.963 | 0.996 | 0.959 | 0.976 |
| TOTAL | 0.000 | 9.000 | 13.000 | 1.000 | 0.000 | 0.000 | 0.710 | 0.821 | 0.990 | 1.000 | 0.000 | 1.000 | 0.000 | 0.963 | 0.996 | 0.959 | 0.974 |

### R: the same over all fits

|  | mean | 10% | median | 90% | min | max |
| --- | --- | --- | --- | --- | --- | --- |
| not converged | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| sweeps, first start | 10.264463 | 8.000000 | 10.000000 | 13.000000 | 5.000000 | 29.000000 |
| sweeps, most | 12.826446 | 9.000000 | 12.000000 | 17.000000 | 6.000000 | 29.000000 |
| starts at the best objective | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| first start is not the best | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| largest distance of M | 0.000001 | 0.000000 | 0.000000 | 0.000002 | 0.000000 | 0.000008 |
| MSE, rank 1 / rank 0 | 0.718734 | 0.634399 | 0.717711 | 0.833562 | 0.431800 | 0.897178 |
| gain of rank 1 / full | 0.807667 | 0.724654 | 0.812573 | 0.868289 | 0.594827 | 0.975425 |
| gain of rank 2 / full | 0.983028 | 0.971933 | 0.987296 | 0.991766 | 0.922766 | 0.995353 |
| BIC prefers rank 2 to 1 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| BIC prefers full to 2 | 0.495868 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 1.000000 |
| rank 2: starts at the best | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| rank 0 repeats the package to | 0.000849 | 0.000008 | 0.000017 | 0.000522 | 0.000003 | 0.026239 |
| yearly curve | 0.916463 | 0.824372 | 0.961100 | 0.987314 | 0.021025 | 0.999309 |
| daily curve | 0.961832 | 0.937685 | 0.994964 | 0.999164 | 0.028255 | 0.999995 |
| surface | 0.899950 | 0.773001 | 0.956054 | 0.985562 | 0.000594 | 0.999304 |
| size ratio | 0.949220 | 0.877979 | 0.967637 | 0.993038 | 0.742906 | 1.000285 |

### Ra: convergence, rank and likeness to the first component of arm C, medians per series

|  | not converged | sweeps, first start | sweeps, most | starts at the best objective | first start is not the best | largest distance of M | MSE, rank 1 / rank 0 | gain of rank 1 / full | gain of rank 2 / full | BIC prefers rank 2 to 1 | BIC prefers full to 2 | rank 2: starts at the best | rank 0 repeats the package to | yearly curve | daily curve | surface | size ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 0.000 | 5.000 | 6.000 | 1.000 | 0.000 | 0.000 | 0.473 | 0.965 | 0.993 | 1.000 | 1.000 | 1.000 | 0.000 | 0.999 | 1.000 | 0.999 | 1.000 |
| ME | 0.000 | 10.000 | 14.000 | 1.000 | 0.000 | 0.000 | 0.799 | 0.795 | 0.973 | 1.000 | 1.000 | 1.000 | 0.000 | 0.882 | 0.970 | 0.856 | 0.914 |
| NH | 0.000 | 10.000 | 12.000 | 1.000 | 0.000 | 0.000 | 0.746 | 0.808 | 0.986 | 1.000 | 0.000 | 1.000 | 0.000 | 0.940 | 0.991 | 0.927 | 0.959 |
| VT | 0.000 | 18.000 | 22.000 | 1.000 | 0.000 | 0.000 | 0.873 | 0.661 | 0.975 | 1.000 | 0.000 | 1.000 | 0.000 | 0.541 | 0.726 | 0.389 | 0.798 |
| CT | 0.000 | 8.000 | 10.000 | 1.000 | 0.000 | 0.000 | 0.667 | 0.860 | 0.991 | 1.000 | 0.000 | 1.000 | 0.000 | 0.980 | 0.999 | 0.975 | 0.992 |
| RI | 0.000 | 9.000 | 11.000 | 1.000 | 0.000 | 0.000 | 0.712 | 0.824 | 0.986 | 1.000 | 1.000 | 1.000 | 0.000 | 0.964 | 0.995 | 0.955 | 0.978 |
| SEMASS | 0.000 | 10.000 | 12.000 | 1.000 | 0.000 | 0.000 | 0.692 | 0.801 | 0.989 | 1.000 | 1.000 | 1.000 | 0.000 | 0.950 | 0.997 | 0.947 | 0.969 |
| WCMASS | 0.000 | 10.000 | 12.000 | 1.000 | 0.000 | 0.000 | 0.722 | 0.817 | 0.990 | 1.000 | 0.000 | 1.000 | 0.000 | 0.953 | 0.995 | 0.950 | 0.974 |
| NEMASSBOST | 0.000 | 8.000 | 12.000 | 1.000 | 0.000 | 0.000 | 0.734 | 0.852 | 0.985 | 1.000 | 0.000 | 1.000 | 0.000 | 0.976 | 0.998 | 0.972 | 0.983 |
| MASS | 0.000 | 9.000 | 11.000 | 1.000 | 0.000 | 0.000 | 0.714 | 0.826 | 0.989 | 1.000 | 0.000 | 1.000 | 0.000 | 0.962 | 0.996 | 0.957 | 0.980 |
| TOTAL | 0.000 | 9.000 | 12.000 | 1.000 | 0.000 | 0.000 | 0.709 | 0.824 | 0.988 | 1.000 | 0.000 | 1.000 | 0.000 | 0.957 | 0.996 | 0.954 | 0.978 |

### Ra: the same over all fits

|  | mean | 10% | median | 90% | min | max |
| --- | --- | --- | --- | --- | --- | --- |
| not converged | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| sweeps, first start | 10.016529 | 8.000000 | 9.000000 | 13.000000 | 5.000000 | 30.000000 |
| sweeps, most | 12.462810 | 9.000000 | 12.000000 | 16.000000 | 6.000000 | 30.000000 |
| starts at the best objective | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| first start is not the best | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| largest distance of M | 0.000001 | 0.000000 | 0.000000 | 0.000002 | 0.000000 | 0.000009 |
| MSE, rank 1 / rank 0 | 0.719076 | 0.658723 | 0.718680 | 0.826415 | 0.431676 | 0.899006 |
| gain of rank 1 / full | 0.812614 | 0.720911 | 0.818744 | 0.870087 | 0.585620 | 0.975532 |
| gain of rank 2 / full | 0.982895 | 0.968999 | 0.987014 | 0.991067 | 0.919963 | 0.995224 |
| BIC prefers rank 2 to 1 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| BIC prefers full to 2 | 0.471074 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 1.000000 |
| rank 2: starts at the best | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| rank 0 repeats the package to | 0.000689 | 0.000010 | 0.000014 | 0.000140 | 0.000002 | 0.026501 |
| yearly curve | 0.918741 | 0.835441 | 0.957238 | 0.986030 | 0.021445 | 0.999292 |
| daily curve | 0.965445 | 0.942113 | 0.994848 | 0.999254 | 0.032152 | 0.999995 |
| surface | 0.901512 | 0.788726 | 0.953356 | 0.984967 | 0.000690 | 0.999287 |
| size ratio | 0.954095 | 0.884045 | 0.973711 | 0.997593 | 0.740048 | 1.006225 |

## Daily data, 14 days ahead: 11 series x 50 origins

### all steps, all series (550 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1.198 | 1.054 | 0.000 | 0.000 | 0.000 | 1.908 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| C | 1.149 | 0.987 | -0.049 | 0.033 | 0.585 | 1.791 | 0.594 | -0.19 to 2.44 | 0.363 | -0.38 to 1.28 |
| R | 1.147 | 0.984 | -0.051 | 0.033 | 0.596 | 1.773 | 0.618 | -0.16 to 2.45 | 0.416 | -0.29 to 1.37 |
| TBATS | 1.116 | 1.006 | -0.082 | 0.042 | 0.578 | 1.585 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |
| Ra | 1.158 | 1.042 | -0.040 | 0.028 | 0.584 | 1.728 | 0.490 | -0.20 to 1.47 | 0.556 | 0.06 to 1.21 |
| F | 1.149 | 0.987 | -0.049 | 0.033 | 0.591 | 1.788 | 0.600 | -0.18 to 2.44 | 0.372 | -0.36 to 1.28 |
| Fa | 1.160 | 1.033 | -0.038 | 0.029 | 0.598 | 1.746 | 0.465 | -0.26 to 1.40 | 0.500 | -0.06 to 1.08 |
| L | 1.194 | 0.975 | -0.004 | 0.027 | 0.527 | 1.997 | 0.050 | -0.51 to 1.17 | -0.275 | -0.85 to 0.38 |

### Paired differences of the RMSSE, all steps, all series

|  | mean | s.e. | share of fits better | worst single fit |
| --- | --- | --- | --- | --- |
| R less C | -0.002 | 0.004 | 0.531 | 0.205 |
| R less TBATS | 0.031 | 0.052 | 0.453 | 2.145 |
| R less A | -0.051 | 0.033 | 0.596 | 1.144 |
| Ra less C | 0.009 | 0.024 | 0.451 | 0.551 |
| Ra less R | 0.010 | 0.024 | 0.455 | 0.641 |
| Ra less TBATS | 0.042 | 0.038 | 0.464 | 1.795 |
| F less C | -0.000 | 0.001 | 0.515 | 0.164 |
| R less F | -0.001 | 0.003 | 0.509 | 0.129 |
| Fa less C | 0.011 | 0.024 | 0.467 | 0.651 |
| Ra less Fa | -0.002 | 0.006 | 0.544 | 0.526 |
| L less A | -0.004 | 0.027 | 0.527 | 0.940 |

### all steps, GEF14 (50 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1.602 | 1.628 | 0.000 | 0.000 | 0.000 | 3.269 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| C | 1.616 | 1.487 | 0.014 | 0.031 | 0.460 | 3.404 | -0.134 | -1.25 to 1.40 | -0.283 | -1.24 to 0.82 |
| R | 1.612 | 1.486 | 0.010 | 0.039 | 0.480 | 3.333 | -0.096 | -1.63 to 1.75 | -0.134 | -1.23 to 1.42 |
| TBATS | 1.496 | 1.369 | -0.107 | 0.085 | 0.540 | 2.793 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |
| Ra | 1.587 | 1.559 | -0.015 | 0.015 | 0.560 | 3.212 | 0.138 | -0.51 to 1.03 | 0.120 | -0.36 to 0.72 |
| F | 1.616 | 1.460 | 0.014 | 0.035 | 0.500 | 3.383 | -0.130 | -1.42 to 1.50 | -0.239 | -1.26 to 0.99 |
| Fa | 1.598 | 1.573 | -0.004 | 0.023 | 0.520 | 3.306 | 0.035 | -0.80 to 1.22 | -0.077 | -0.79 to 0.76 |
| L | 1.615 | 1.474 | 0.013 | 0.044 | 0.480 | 3.343 | -0.123 | -1.89 to 1.85 | -0.154 | -1.28 to 1.71 |

### Paired differences of the RMSSE, all steps, GEF14

|  | mean | s.e. | share of fits better | worst single fit |
| --- | --- | --- | --- | --- |
| R less C | -0.004 | 0.015 | 0.460 | 0.205 |
| R less TBATS | 0.117 | 0.104 | 0.460 | 2.145 |
| R less A | 0.010 | 0.039 | 0.480 | 0.662 |
| Ra less C | -0.029 | 0.032 | 0.560 | 0.551 |
| Ra less R | -0.025 | 0.039 | 0.540 | 0.641 |
| Ra less TBATS | 0.092 | 0.084 | 0.520 | 1.795 |
| F less C | -0.000 | 0.009 | 0.540 | 0.164 |
| R less F | -0.004 | 0.011 | 0.400 | 0.129 |
| Fa less C | -0.018 | 0.030 | 0.560 | 0.651 |
| Ra less Fa | -0.011 | 0.019 | 0.480 | 0.526 |
| L less A | 0.013 | 0.044 | 0.480 | 0.683 |

### all steps, New England (10) (500 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1.157 | 1.018 | 0.000 | 0.000 | 0.000 | 1.772 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| C | 1.103 | 0.970 | -0.055 | 0.037 | 0.598 | 1.629 | 0.692 | -0.35 to 3.20 | 0.463 | -0.40 to 1.90 |
| R | 1.101 | 0.970 | -0.057 | 0.037 | 0.608 | 1.617 | 0.714 | -0.30 to 3.30 | 0.501 | -0.33 to 1.97 |
| TBATS | 1.078 | 0.984 | -0.079 | 0.045 | 0.582 | 1.464 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |
| Ra | 1.115 | 1.023 | -0.043 | 0.031 | 0.586 | 1.580 | 0.537 | -0.34 to 1.77 | 0.623 | 0.06 to 1.53 |
| F | 1.102 | 0.970 | -0.055 | 0.037 | 0.600 | 1.628 | 0.698 | -0.34 to 3.21 | 0.467 | -0.40 to 1.91 |
| Fa | 1.116 | 1.019 | -0.041 | 0.032 | 0.606 | 1.590 | 0.523 | -0.40 to 1.81 | 0.589 | -0.05 to 1.47 |
| L | 1.152 | 0.949 | -0.006 | 0.031 | 0.532 | 1.862 | 0.073 | -0.61 to 1.57 | -0.294 | -0.93 to 0.53 |

### Paired differences of the RMSSE, all steps, New England (10)

|  | mean | s.e. | share of fits better | worst single fit |
| --- | --- | --- | --- | --- |
| R less C | -0.002 | 0.004 | 0.538 | 0.099 |
| R less TBATS | 0.023 | 0.057 | 0.452 | 1.949 |
| R less A | -0.057 | 0.037 | 0.608 | 1.144 |
| Ra less C | 0.012 | 0.027 | 0.440 | 0.521 |
| Ra less R | 0.014 | 0.027 | 0.446 | 0.513 |
| Ra less TBATS | 0.037 | 0.041 | 0.458 | 1.168 |
| F less C | -0.000 | 0.000 | 0.512 | 0.025 |
| R less F | -0.001 | 0.004 | 0.520 | 0.098 |
| Fa less C | 0.013 | 0.026 | 0.458 | 0.540 |
| Ra less Fa | -0.001 | 0.006 | 0.550 | 0.278 |
| L less A | -0.006 | 0.031 | 0.532 | 0.940 |

### Mean RMSSE per series, all steps

|  | A | C | R | TBATS | Ra | F | Fa | L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 1.602 | 1.616 | 1.612 | 1.496 | 1.587 | 1.616 | 1.598 | 1.615 |
| ME | 1.144 | 1.142 | 1.130 | 1.102 | 1.161 | 1.142 | 1.172 | 1.142 |
| NH | 1.081 | 1.042 | 1.039 | 1.008 | 1.060 | 1.042 | 1.045 | 1.081 |
| VT | 1.085 | 0.995 | 1.000 | 1.007 | 1.032 | 0.995 | 1.031 | 1.056 |
| CT | 1.196 | 1.140 | 1.142 | 1.118 | 1.157 | 1.141 | 1.161 | 1.194 |
| RI | 1.190 | 1.127 | 1.125 | 1.101 | 1.138 | 1.127 | 1.145 | 1.177 |
| SEMASS | 1.290 | 1.219 | 1.216 | 1.205 | 1.241 | 1.218 | 1.234 | 1.280 |
| WCMASS | 1.107 | 1.054 | 1.055 | 1.028 | 1.064 | 1.053 | 1.063 | 1.106 |
| NEMASSBOST | 1.143 | 1.088 | 1.085 | 1.061 | 1.072 | 1.087 | 1.080 | 1.148 |
| MASS | 1.172 | 1.111 | 1.110 | 1.071 | 1.110 | 1.111 | 1.111 | 1.170 |
| TOTAL | 1.168 | 1.106 | 1.104 | 1.080 | 1.115 | 1.105 | 1.119 | 1.161 |

### MSE by season (origins)

|  | winter (11) | spring (13) | summer (13) | autumn (13) |
| --- | --- | --- | --- | --- |
| A | 1.530 | 1.204 | 3.748 | 1.091 |
| C | 1.447 | 1.093 | 3.463 | 1.106 |
| R | 1.431 | 1.080 | 3.431 | 1.099 |
| TBATS | 1.363 | 1.153 | 2.529 | 1.260 |
| Ra | 1.468 | 1.136 | 3.050 | 1.219 |
| F | 1.445 | 1.095 | 3.454 | 1.104 |
| Fa | 1.483 | 1.142 | 3.095 | 1.225 |
| L | 1.512 | 1.038 | 4.271 | 1.091 |

### Scaled RMSE by step

| steps | A | C | R | TBATS | Ra | F | Fa | L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.742 | 0.754 | 0.743 | 0.700 | 0.745 | 0.750 | 0.742 | 0.745 |
| 2 | 1.301 | 1.231 | 1.205 | 1.198 | 1.212 | 1.228 | 1.231 | 1.317 |
| 3 | 1.442 | 1.345 | 1.321 | 1.270 | 1.316 | 1.342 | 1.326 | 1.459 |
| 4 | 1.575 | 1.455 | 1.456 | 1.342 | 1.444 | 1.450 | 1.437 | 1.596 |
| 5 | 1.465 | 1.439 | 1.439 | 1.252 | 1.414 | 1.441 | 1.432 | 1.490 |
| 6 | 1.240 | 1.240 | 1.241 | 1.116 | 1.220 | 1.240 | 1.234 | 1.262 |
| 7 | 1.297 | 1.310 | 1.312 | 1.195 | 1.295 | 1.312 | 1.296 | 1.314 |
| 8 | 1.404 | 1.414 | 1.405 | 1.288 | 1.406 | 1.414 | 1.404 | 1.415 |
| 9 | 1.536 | 1.477 | 1.453 | 1.464 | 1.457 | 1.477 | 1.481 | 1.572 |
| 10 | 1.536 | 1.429 | 1.412 | 1.431 | 1.405 | 1.427 | 1.392 | 1.575 |
| 11 | 1.589 | 1.464 | 1.468 | 1.445 | 1.439 | 1.462 | 1.428 | 1.646 |
| 12 | 1.366 | 1.346 | 1.351 | 1.263 | 1.290 | 1.347 | 1.311 | 1.442 |
| 13 | 1.326 | 1.344 | 1.349 | 1.232 | 1.294 | 1.342 | 1.316 | 1.390 |
| 14 | 1.305 | 1.323 | 1.323 | 1.248 | 1.304 | 1.323 | 1.310 | 1.332 |

### CPU seconds per fit, one thread, the 550 fits that all arms share

|  | mean | median | max | median ratio to A | median ratio to C |
| --- | --- | --- | --- | --- | --- |
| A | 0.370 | 0.357 | 1.753 | 1.000 | 0.384 |
| C | 0.969 | 0.934 | 2.238 | 2.605 | 1.000 |
| R | 0.589 | 0.556 | 1.950 | 1.547 | 0.595 |
| Ra | 0.390 | 0.376 | 1.770 | 1.052 | 0.407 |
| product step of R alone | 0.019 | 0.017 | 0.179 | 0.048 | 0.019 |

### Mean number of parameters: weights and warps (the level apart)

|  | weights | of these, interaction with the year | warps | total |
| --- | --- | --- | --- | --- |
| A | 3.8 | 0.0 | 2.0 | 5.8 |
| C | 31.9 | 24.0 | 4.0 | 35.9 |
| R | 16.8 | 9.0 | 4.0 | 20.8 |
| Ra | 12.8 | 9.0 | 2.0 | 14.8 |

### R: convergence, rank and likeness to the first component of arm C, medians per series

|  | not converged | sweeps, first start | sweeps, most | starts at the best objective | first start is not the best | largest distance of M | MSE, rank 1 / rank 0 | gain of rank 1 / full | gain of rank 2 / full | BIC prefers rank 2 to 1 | BIC prefers full to 2 | rank 2: starts at the best | rank 0 repeats the package to | yearly curve | daily curve | surface | size ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 0.000 | 12.500 | 13.500 | 1.000 | 0.000 | 0.000 | 0.987 | 0.712 | 0.917 | 0.000 | 0.000 | 1.000 | 0.000 | 0.826 | 0.933 | 0.754 | 0.868 |
| ME | 0.000 | 12.000 | 15.500 | 1.000 | 0.000 | 0.000 | 0.962 | 0.665 | 0.905 | 0.000 | 0.000 | 1.000 | 0.000 | 0.991 | 0.997 | 0.990 | 0.983 |
| NH | 0.000 | 9.000 | 11.000 | 1.000 | 0.000 | 0.000 | 0.946 | 0.770 | 0.924 | 0.000 | 0.000 | 1.000 | 0.000 | 0.998 | 1.000 | 0.997 | 0.995 |
| VT | 0.000 | 11.000 | 15.000 | 1.000 | 0.000 | 0.000 | 0.933 | 0.726 | 0.951 | 0.000 | 0.000 | 1.000 | 0.000 | 0.998 | 1.000 | 0.998 | 0.993 |
| CT | 0.000 | 8.000 | 10.000 | 1.000 | 0.000 | 0.000 | 0.946 | 0.793 | 0.912 | 0.000 | 0.000 | 1.000 | 0.000 | 0.997 | 1.000 | 0.997 | 0.995 |
| RI | 0.000 | 8.500 | 10.000 | 1.000 | 0.000 | 0.000 | 0.945 | 0.799 | 0.929 | 0.000 | 0.000 | 1.000 | 0.000 | 0.999 | 1.000 | 0.999 | 0.997 |
| SEMASS | 0.000 | 8.000 | 9.500 | 1.000 | 0.000 | 0.000 | 0.943 | 0.822 | 0.939 | 0.000 | 0.000 | 1.000 | 0.000 | 0.999 | 1.000 | 0.999 | 1.001 |
| WCMASS | 0.000 | 8.000 | 10.000 | 1.000 | 0.000 | 0.000 | 0.939 | 0.804 | 0.932 | 0.000 | 0.000 | 1.000 | 0.000 | 0.999 | 1.000 | 0.999 | 0.993 |
| NEMASSBOST | 0.000 | 7.000 | 8.000 | 1.000 | 0.000 | 0.000 | 0.932 | 0.854 | 0.941 | 0.000 | 0.000 | 1.000 | 0.000 | 0.999 | 0.999 | 0.998 | 0.999 |
| MASS | 0.000 | 7.000 | 9.000 | 1.000 | 0.000 | 0.000 | 0.935 | 0.848 | 0.943 | 0.000 | 0.000 | 1.000 | 0.000 | 0.999 | 1.000 | 0.999 | 1.000 |
| TOTAL | 0.000 | 8.000 | 9.000 | 1.000 | 0.000 | 0.000 | 0.937 | 0.830 | 0.940 | 0.000 | 0.000 | 1.000 | 0.000 | 0.999 | 1.000 | 0.998 | 0.999 |

### R: the same over all fits

|  | mean | 10% | median | 90% | min | max |
| --- | --- | --- | --- | --- | --- | --- |
| not converged | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| sweeps, first start | 9.510909 | 7.000000 | 8.000000 | 13.000000 | 4.000000 | 113.000000 |
| sweeps, most | 11.794545 | 8.000000 | 10.000000 | 16.000000 | 6.000000 | 152.000000 |
| starts at the best objective | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| first start is not the best | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| largest distance of M | 0.000003 | 0.000000 | 0.000001 | 0.000004 | 0.000000 | 0.000227 |
| MSE, rank 1 / rank 0 | 0.927584 | 0.877966 | 0.938101 | 0.964103 | 0.854346 | 0.996133 |
| gain of rank 1 / full | 0.781010 | 0.670318 | 0.791849 | 0.872469 | 0.437046 | 0.972187 |
| gain of rank 2 / full | 0.926640 | 0.871313 | 0.936069 | 0.966789 | 0.773896 | 0.999991 |
| BIC prefers rank 2 to 1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| BIC prefers full to 2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| rank 2: starts at the best | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| rank 0 repeats the package to | 0.000512 | 0.000002 | 0.000006 | 0.001221 | 0.000000 | 0.021050 |
| yearly curve | 0.977700 | 0.975081 | 0.998658 | 0.999594 | 0.261752 | 0.999918 |
| daily curve | 0.986235 | 0.986253 | 0.999645 | 0.999955 | 0.184847 | 0.999999 |
| surface | 0.968680 | 0.966315 | 0.997736 | 0.999452 | 0.048384 | 0.999862 |
| size ratio | 0.982628 | 0.944990 | 0.995425 | 1.005411 | 0.602056 | 1.404608 |

### Ra: convergence, rank and likeness to the first component of arm C, medians per series

|  | not converged | sweeps, first start | sweeps, most | starts at the best objective | first start is not the best | largest distance of M | MSE, rank 1 / rank 0 | gain of rank 1 / full | gain of rank 2 / full | BIC prefers rank 2 to 1 | BIC prefers full to 2 | rank 2: starts at the best | rank 0 repeats the package to | yearly curve | daily curve | surface | size ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 0.000 | 15.000 | 17.000 | 1.000 | 0.000 | 0.000 | 0.987 | 0.609 | 0.890 | 0.000 | 0.000 | 1.000 | 0.000 | 0.772 | 0.887 | 0.679 | 0.865 |
| ME | 0.000 | 11.000 | 14.000 | 1.000 | 0.000 | 0.000 | 0.959 | 0.696 | 0.906 | 0.000 | 0.000 | 1.000 | 0.000 | 0.958 | 0.996 | 0.953 | 0.999 |
| NH | 0.000 | 9.000 | 12.000 | 1.000 | 0.000 | 0.000 | 0.948 | 0.742 | 0.923 | 0.000 | 0.000 | 1.000 | 0.000 | 0.984 | 0.998 | 0.981 | 0.969 |
| VT | 0.000 | 13.000 | 15.500 | 1.000 | 0.000 | 0.000 | 0.935 | 0.700 | 0.947 | 0.000 | 0.000 | 1.000 | 0.000 | 0.989 | 0.998 | 0.987 | 0.979 |
| CT | 0.000 | 9.000 | 11.000 | 1.000 | 0.000 | 0.000 | 0.950 | 0.727 | 0.900 | 0.000 | 0.000 | 1.000 | 0.000 | 0.987 | 0.999 | 0.986 | 0.969 |
| RI | 0.000 | 9.000 | 11.000 | 1.000 | 0.000 | 0.000 | 0.952 | 0.748 | 0.910 | 0.000 | 0.000 | 1.000 | 0.000 | 0.981 | 0.997 | 0.978 | 0.947 |
| SEMASS | 0.000 | 8.000 | 10.000 | 1.000 | 0.000 | 0.000 | 0.950 | 0.777 | 0.918 | 0.000 | 0.000 | 1.000 | 0.000 | 0.979 | 0.998 | 0.976 | 0.950 |
| WCMASS | 0.000 | 9.000 | 11.000 | 1.000 | 0.000 | 0.000 | 0.945 | 0.757 | 0.919 | 0.000 | 0.000 | 1.000 | 0.000 | 0.988 | 0.998 | 0.986 | 0.962 |
| NEMASSBOST | 0.000 | 7.000 | 8.500 | 1.000 | 0.000 | 0.000 | 0.938 | 0.835 | 0.931 | 0.000 | 0.000 | 1.000 | 0.000 | 0.986 | 0.999 | 0.982 | 0.955 |
| MASS | 0.000 | 8.000 | 10.000 | 1.000 | 0.000 | 0.000 | 0.942 | 0.802 | 0.930 | 0.000 | 0.000 | 1.000 | 0.000 | 0.987 | 0.999 | 0.986 | 0.959 |
| TOTAL | 0.000 | 8.000 | 10.000 | 1.000 | 0.000 | 0.000 | 0.943 | 0.773 | 0.925 | 0.000 | 0.000 | 1.000 | 0.000 | 0.987 | 0.998 | 0.983 | 0.964 |

### Ra: the same over all fits

|  | mean | 10% | median | 90% | min | max |
| --- | --- | --- | --- | --- | --- | --- |
| not converged | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| sweeps, first start | 10.160000 | 7.000000 | 9.000000 | 14.000000 | 5.000000 | 115.000000 |
| sweeps, most | 12.585455 | 9.000000 | 11.000000 | 17.000000 | 7.000000 | 135.000000 |
| starts at the best objective | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| first start is not the best | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| largest distance of M | 0.000004 | 0.000000 | 0.000001 | 0.000004 | 0.000000 | 0.000250 |
| MSE, rank 1 / rank 0 | 0.932518 | 0.885437 | 0.943120 | 0.961421 | 0.863198 | 0.995960 |
| gain of rank 1 / full | 0.748762 | 0.647863 | 0.751090 | 0.852264 | 0.435470 | 0.919697 |
| gain of rank 2 / full | 0.915921 | 0.865375 | 0.921968 | 0.959779 | 0.783029 | 0.995912 |
| BIC prefers rank 2 to 1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| BIC prefers full to 2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| rank 2: starts at the best | 0.997851 | 1.000000 | 1.000000 | 1.000000 | 0.272727 | 1.000000 |
| rank 0 repeats the package to | 0.000422 | 0.000002 | 0.000003 | 0.001125 | 0.000000 | 0.018576 |
| yearly curve | 0.958897 | 0.945067 | 0.982095 | 0.993525 | 0.162171 | 0.996420 |
| daily curve | 0.982677 | 0.984395 | 0.997837 | 0.999380 | 0.172277 | 0.999891 |
| surface | 0.947794 | 0.941658 | 0.979440 | 0.992656 | 0.028312 | 0.996238 |
| size ratio | 0.955329 | 0.907921 | 0.965620 | 0.989141 | 0.571845 | 1.416605 |
