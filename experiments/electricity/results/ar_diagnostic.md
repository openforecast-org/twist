# Would an AR correction of the residuals improve TwistTS at short horizons?

A diagnostic on the exploration data; the package is unchanged and the holdout was not read. Script: `experiments/electricity/ar_diagnostic.py`; numbers: `ar_diagnostic.json` (summaries, all steps) and `ar_diagnostic.csv` (one row per series and origin).

## Answer

No. The one-step errors are autocorrelated (strongly in hourly data, weakly in daily), but correcting for it helps only the first few hours and closes little or none of the gap to TBATS.

* **Autocorrelation.** Mean lag 1: 0.55 hourly, 0.12 daily. Hourly errors are even more correlated at lags 24 (0.74) and 168 (0.76): the daily and weekly pattern is not fully captured by the network. Daily errors are negatively correlated at lag 2 (-0.26).
* **48 hours.** Mean RMSSE 1.675 for plain TwistTS. AR(1) and AR(p) as asked for: 1.674 and 1.675. AR with lags 1 and 24: 1.648, the best of all variants, 1.6% better.
* **14 days.** Mean RMSSE 1.198 for plain TwistTS. As asked for, no variant improves it (1.198 to 1.200). AR(p) with the level update gives 1.176, but the difference (-0.022) is one standard error.
* **Gap to TBATS.** Hourly 0.395 (8 origins), daily 0.082 (50 origins). Correction as asked for: AR(1) closes 0.3% hourly and -0.2% daily, AR with the seasonal lag 5% and -2%, AR(p) 0.2% and -2%. With the level update the hourly shares are all negative; daily AR(p) closes 27%, not distinguishable from zero.
* **Where the gain sits.** Hourly, step 1 improves by about 30% (scaled RMSE 0.253 to 0.178 with AR(1)), but the errors there are small: from step 12 on they are 5 to 14 times larger and dominate the RMSSE. By step 6 the gain of AR(1) is about 1%. On the TBATS origins, TBATS gains most over TwistTS at steps 13 to 19 and 36 to 43 (the afternoon and evening of both days), out of reach of an AR correction that dies out.

## Why the premise does not hold as stated

TwistTS does already model autocorrelation, through its level. The smoothing parameter alpha of the default smoother ("theta") is at its upper bound (0.9999) in every hourly fit, and 0.998 on average in daily ones. The level is then practically a random walk: the forecast starts from the last observation less the network, and the one-step errors are those of a model in first differences. An AR(1) on top, in its form consistent with the model (`level` below), is in effect an ARIMA(1,1,0) error.

It follows, but was not tested, that the remaining gap is more likely to be about the level taking all of the last error (including the part that is seasonal misfit or passes quickly) and about the seasonal pattern being fixed over the window, than about a missing short AR term. The autocorrelation at lags 24 and 168 points the same way.

## Definitions

**The last residual** is the last one-step error under the forecast rule of the fitted model, e_n = y_n - (L_{n-1} + slope + network_n), where L is the filtered level and slope the one the forecasts carry (half the drift). The in-sample residual y_n - L_n - network_n is not used: L_n has already taken in alpha e_n, so it is about (1 - alpha) e_n, here 0.0001 of the one-step error. The parameters are those of the whole window, so e_n is an in-sample error.

**AR models** of e, least squares without a constant: `ar1`; `ar1s` with lags 1 and 24 (hourly) or 1 and 7 (daily); `arp` of order 1 to 3 by AIC. They forecast the errors recursively: ehat_1, ehat_2, ... (phi^h e_n for `ar1`).

**Two ways to use them,** both fixed before any forecast error was computed:

* `added`, the correction asked for: ehat_h is added to the forecast of step h.
* `level`, an addition of this diagnostic: also alpha (ehat_1 + ... + ehat_{h-1}), because in the model the level takes in alpha times every error. With alpha near 1 this is the version consistent with the model. It does better at steps 2 to 9 and worse later, as the shift of the level never dies out.

**RMSSE** as in the experiment: RMSE over the scored steps over the root mean square of the one-step naive errors in the training window. The standard errors are over origins, after averaging over the series, which are strongly dependent; daily horizons of neighbouring origins overlap, so the daily ones are probably too small.

## Origins and what was not done

* **Origins:** the last 50 weekly origins (midnight, 7 days apart) of each series, the last one 14 days before the end of the exploration data, the same dates hourly and daily. 50 is the most that leaves the ten GEFCom2017-D zones (1,090 days) a full two-year window (17,520 hours, 730 days).
* **VIC is left out,** so there are eleven series, not twelve: its exploration data have 725 days (17,400 hours), less than one two-year window. The window was not shortened.
* **TBATS** (`smooth::tbats` through `methods.R`, as in the experiment) hourly at every 7th origin only (8 origins, 88 fits; fixed in advance from the expected cost), daily at all 50. The hourly gap therefore rests on few origins; its standard error is 0.078.
* **TwistTS** with the defaults of 0.37.3 and one seed (the first of the experiment), where the experiment used five.
* The results are not comparable in level with those of the experiment: other dates, eleven series.

<!-- tables below are written by ar_diagnostic.py evaluate -->

## Hourly data, 48 hours ahead

### Autocorrelation of the one-step errors

Mean over the origins of each series; `phi` is the AR(1) coefficient, `alpha` the smoothing parameter.

| series | lag 1 | lag 2 | lag 24 | lag 168 | phi | alpha |
| --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 0.724 | 0.399 | 0.798 | 0.768 | 0.724 | 1.000 |
| ME | 0.395 | -0.108 | 0.649 | 0.717 | 0.395 | 1.000 |
| NH | 0.536 | 0.003 | 0.743 | 0.777 | 0.536 | 1.000 |
| VT | 0.358 | -0.140 | 0.669 | 0.759 | 0.358 | 1.000 |
| CT | 0.603 | 0.113 | 0.761 | 0.776 | 0.603 | 1.000 |
| RI | 0.563 | 0.094 | 0.758 | 0.740 | 0.563 | 1.000 |
| SEMASS | 0.594 | 0.093 | 0.774 | 0.769 | 0.594 | 1.000 |
| WCMASS | 0.561 | 0.050 | 0.728 | 0.755 | 0.561 | 1.000 |
| NEMASSBOST | 0.567 | 0.059 | 0.722 | 0.749 | 0.567 | 1.000 |
| MASS | 0.590 | 0.092 | 0.746 | 0.762 | 0.590 | 1.000 |
| TOTAL | 0.569 | 0.051 | 0.768 | 0.797 | 0.569 | 1.000 |
| mean | 0.551 | 0.064 | 0.738 | 0.761 | 0.551 | 1.000 |
| median | 0.567 | 0.059 | 0.746 | 0.762 | 0.567 | 1.000 |

alpha from 0.9999 to 0.9999. Orders chosen by AIC (order: fits): {'2': 47, '3': 503}. Explosive AR models: 0. For comparison, y less the in-sample fit (not used) has mean autocorrelations 0.608, 0.176, 0.601, 0.796 at the same lags.

### RMSSE, 550 series x origins

|  | mean | median | mean difference from plain | s.e. | share better than plain |
| --- | --- | --- | --- | --- | --- |
| plain | 1.675 | 1.321 | 0.000 | 0.000 | 0.000 |
| ar1_added | 1.674 | 1.321 | -0.001 | 0.000 | 0.742 |
| ar1s_added | 1.648 | 1.303 | -0.027 | 0.004 | 0.711 |
| arp_added | 1.675 | 1.320 | -0.001 | 0.000 | 0.747 |
| ar1_level | 1.759 | 1.355 | 0.083 | 0.020 | 0.396 |
| ar1s_level | 1.847 | 1.441 | 0.171 | 0.084 | 0.456 |
| arp_level | 1.707 | 1.337 | 0.032 | 0.009 | 0.478 |

Mean RMSSE per series:

| series | plain | ar1_added | ar1s_added | arp_added | ar1_level | ar1s_level | arp_level |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 3.103 | 3.095 | 3.018 | 3.099 | 3.789 | 3.334 | 3.428 |
| ME | 1.104 | 1.104 | 1.091 | 1.104 | 1.113 | 1.274 | 1.109 |
| NH | 1.369 | 1.369 | 1.345 | 1.369 | 1.382 | 1.478 | 1.378 |
| VT | 1.254 | 1.254 | 1.241 | 1.254 | 1.261 | 1.359 | 1.247 |
| CT | 1.726 | 1.725 | 1.698 | 1.725 | 1.778 | 1.921 | 1.736 |
| RI | 1.674 | 1.673 | 1.645 | 1.674 | 1.720 | 1.811 | 1.685 |
| SEMASS | 1.688 | 1.687 | 1.655 | 1.688 | 1.724 | 1.796 | 1.707 |
| WCMASS | 1.606 | 1.605 | 1.585 | 1.605 | 1.611 | 1.838 | 1.589 |
| NEMASSBOST | 1.754 | 1.754 | 1.741 | 1.754 | 1.774 | 1.964 | 1.758 |
| MASS | 1.630 | 1.629 | 1.611 | 1.630 | 1.634 | 1.822 | 1.622 |
| TOTAL | 1.520 | 1.519 | 1.498 | 1.520 | 1.560 | 1.717 | 1.517 |

Median RMSSE per series:

| series | plain | ar1_added | ar1s_added | arp_added | ar1_level | ar1s_level | arp_level |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 2.942 | 2.928 | 2.850 | 2.935 | 3.683 | 2.501 | 3.473 |
| ME | 0.991 | 0.991 | 0.976 | 0.991 | 0.981 | 1.099 | 1.021 |
| NH | 1.147 | 1.145 | 1.119 | 1.147 | 1.176 | 1.257 | 1.152 |
| VT | 1.200 | 1.199 | 1.205 | 1.200 | 1.205 | 1.283 | 1.194 |
| CT | 1.495 | 1.495 | 1.490 | 1.495 | 1.595 | 1.540 | 1.547 |
| RI | 1.284 | 1.283 | 1.250 | 1.284 | 1.305 | 1.382 | 1.281 |
| SEMASS | 1.364 | 1.363 | 1.335 | 1.363 | 1.440 | 1.417 | 1.429 |
| WCMASS | 1.367 | 1.366 | 1.374 | 1.366 | 1.417 | 1.679 | 1.389 |
| NEMASSBOST | 1.350 | 1.351 | 1.345 | 1.350 | 1.377 | 1.649 | 1.390 |
| MASS | 1.299 | 1.296 | 1.279 | 1.298 | 1.347 | 1.461 | 1.327 |
| TOTAL | 1.260 | 1.259 | 1.246 | 1.260 | 1.381 | 1.392 | 1.293 |

### Scaled RMSE by step (root mean square over series and origins)

| step | plain | ar1_added | ar1s_added | arp_added | ar1_level | ar1s_level | arp_level |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.253 | 0.178 | 0.174 | 0.164 | 0.178 | 0.174 | 0.164 |
| 2 | 0.451 | 0.382 | 0.322 | 0.418 | 0.331 | 0.297 | 0.343 |
| 3 | 0.621 | 0.567 | 0.476 | 0.611 | 0.430 | 0.352 | 0.522 |
| 4 | 0.875 | 0.838 | 0.690 | 0.861 | 0.644 | 0.453 | 0.791 |
| 6 | 1.236 | 1.221 | 1.093 | 1.229 | 1.004 | 0.622 | 1.180 |
| 9 | 1.044 | 1.040 | 1.282 | 1.044 | 0.931 | 0.838 | 1.003 |
| 12 | 1.357 | 1.359 | 1.187 | 1.357 | 1.708 | 1.524 | 1.511 |
| 18 | 2.320 | 2.321 | 2.339 | 2.320 | 2.647 | 2.073 | 2.460 |
| 24 | 1.441 | 1.441 | 1.466 | 1.441 | 1.590 | 1.846 | 1.505 |
| 30 | 1.620 | 1.620 | 1.529 | 1.620 | 1.466 | 1.867 | 1.586 |
| 36 | 2.426 | 2.426 | 2.291 | 2.426 | 2.671 | 3.194 | 2.512 |
| 48 | 1.839 | 1.839 | 1.856 | 1.839 | 1.972 | 3.079 | 1.901 |

### Gap to TBATS, 88 series x origins (8 origins)

|  | mean | median | mean difference from plain | s.e. | share better than plain | share of gap closed |
| --- | --- | --- | --- | --- | --- | --- |
| plain | 2.052 | 1.389 | 0.000 | 0.000 | 0.000 | 0.000 |
| ar1_added | 2.051 | 1.388 | -0.001 | 0.000 | 0.750 | 0.003 |
| ar1s_added | 2.032 | 1.363 | -0.020 | 0.009 | 0.670 | 0.051 |
| arp_added | 2.052 | 1.389 | -0.001 | 0.000 | 0.716 | 0.002 |
| ar1_level | 2.133 | 1.477 | 0.081 | 0.053 | 0.375 | -0.205 |
| ar1s_level | 2.405 | 1.710 | 0.353 | 0.186 | 0.409 | -0.892 |
| arp_level | 2.081 | 1.400 | 0.029 | 0.022 | 0.568 | -0.073 |
| tbats | 1.657 | 1.007 | -0.395 | 0.078 | 0.852 | 1.000 |

Mean RMSSE per series on these origins:

| series | plain | ar1_added | ar1s_added | arp_added | ar1_level | ar1s_level | arp_level | tbats |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 3.342 | 3.334 | 3.337 | 3.337 | 4.080 | 4.811 | 3.733 | 2.223 |
| ME | 1.266 | 1.266 | 1.264 | 1.266 | 1.299 | 1.582 | 1.288 | 1.064 |
| NH | 1.908 | 1.907 | 1.884 | 1.907 | 1.911 | 2.068 | 1.900 | 1.649 |
| VT | 1.411 | 1.411 | 1.399 | 1.411 | 1.402 | 1.642 | 1.399 | 1.233 |
| CT | 2.003 | 2.002 | 1.969 | 2.002 | 2.033 | 2.129 | 1.984 | 1.612 |
| RI | 2.041 | 2.041 | 2.012 | 2.041 | 2.113 | 2.224 | 2.077 | 1.666 |
| SEMASS | 2.079 | 2.078 | 2.034 | 2.078 | 2.093 | 2.051 | 2.074 | 1.543 |
| WCMASS | 1.979 | 1.978 | 1.956 | 1.978 | 1.981 | 2.345 | 1.963 | 1.734 |
| NEMASSBOST | 2.481 | 2.481 | 2.477 | 2.481 | 2.499 | 2.953 | 2.465 | 1.982 |
| MASS | 2.126 | 2.125 | 2.106 | 2.125 | 2.059 | 2.454 | 2.077 | 1.850 |
| TOTAL | 1.939 | 1.939 | 1.916 | 1.939 | 1.996 | 2.195 | 1.932 | 1.673 |

Scaled RMSE by step on these origins:

| step | plain | ar1_added | ar1s_added | arp_added | ar1_level | ar1s_level | arp_level | tbats |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.269 | 0.188 | 0.186 | 0.184 | 0.188 | 0.186 | 0.184 | 0.146 |
| 2 | 0.480 | 0.414 | 0.348 | 0.447 | 0.348 | 0.330 | 0.368 | 0.299 |
| 3 | 0.608 | 0.560 | 0.475 | 0.599 | 0.432 | 0.393 | 0.505 | 0.446 |
| 4 | 0.723 | 0.691 | 0.586 | 0.709 | 0.545 | 0.457 | 0.648 | 0.640 |
| 6 | 0.988 | 0.975 | 0.813 | 0.983 | 0.804 | 0.669 | 0.939 | 0.795 |
| 9 | 1.036 | 1.032 | 1.215 | 1.035 | 0.908 | 1.042 | 0.951 | 0.958 |
| 12 | 1.826 | 1.828 | 1.672 | 1.826 | 2.091 | 2.010 | 1.932 | 1.632 |
| 18 | 2.903 | 2.903 | 2.934 | 2.903 | 3.148 | 2.988 | 3.008 | 2.210 |
| 24 | 1.954 | 1.954 | 1.969 | 1.954 | 2.066 | 2.493 | 1.994 | 2.026 |
| 30 | 1.569 | 1.569 | 1.458 | 1.569 | 1.441 | 2.253 | 1.531 | 1.683 |
| 36 | 3.222 | 3.222 | 3.180 | 3.222 | 3.376 | 4.177 | 3.264 | 2.885 |
| 48 | 2.469 | 2.469 | 2.505 | 2.469 | 2.579 | 4.290 | 2.525 | 2.425 |

## Daily data, 14 days ahead

### Autocorrelation of the one-step errors

Mean over the origins of each series; `phi` is the AR(1) coefficient, `alpha` the smoothing parameter.

| series | lag 1 | lag 2 | lag 7 | phi | alpha |
| --- | --- | --- | --- | --- | --- |
| GEF14 | 0.140 | -0.301 | -0.068 | 0.140 | 1.000 |
| ME | 0.021 | -0.219 | 0.059 | 0.021 | 0.974 |
| NH | 0.136 | -0.240 | 0.058 | 0.136 | 1.000 |
| VT | 0.078 | -0.243 | 0.073 | 0.078 | 1.000 |
| CT | 0.109 | -0.258 | 0.008 | 0.109 | 1.000 |
| RI | 0.115 | -0.255 | 0.011 | 0.115 | 1.000 |
| SEMASS | 0.141 | -0.276 | 0.009 | 0.142 | 1.000 |
| WCMASS | 0.137 | -0.253 | 0.045 | 0.137 | 1.000 |
| NEMASSBOST | 0.163 | -0.264 | 0.062 | 0.163 | 1.000 |
| MASS | 0.159 | -0.265 | 0.044 | 0.159 | 1.000 |
| TOTAL | 0.152 | -0.261 | 0.038 | 0.152 | 1.000 |
| mean | 0.123 | -0.258 | 0.031 | 0.123 | 0.998 |
| median | 0.137 | -0.258 | 0.044 | 0.137 | 1.000 |

alpha from 0.9237 to 0.9999. Orders chosen by AIC (order: fits): {'3': 550}. Explosive AR models: 0. For comparison, y less the in-sample fit (not used) has mean autocorrelations 0.075, -0.254, 0.193 at the same lags.

### RMSSE, 550 series x origins

|  | mean | median | mean difference from plain | s.e. | share better than plain |
| --- | --- | --- | --- | --- | --- |
| plain | 1.198 | 1.054 | 0.000 | 0.000 | 0.000 |
| ar1_added | 1.198 | 1.050 | 0.000 | 0.000 | 0.478 |
| ar1s_added | 1.199 | 1.057 | 0.002 | 0.001 | 0.420 |
| arp_added | 1.200 | 1.052 | 0.002 | 0.002 | 0.476 |
| ar1_level | 1.212 | 1.064 | 0.015 | 0.007 | 0.385 |
| ar1s_level | 1.225 | 1.074 | 0.027 | 0.008 | 0.375 |
| arp_level | 1.176 | 1.052 | -0.022 | 0.022 | 0.553 |

Mean RMSSE per series:

| series | plain | ar1_added | ar1s_added | arp_added | ar1_level | ar1s_level | arp_level |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 1.602 | 1.601 | 1.600 | 1.604 | 1.643 | 1.611 | 1.511 |
| ME | 1.144 | 1.144 | 1.146 | 1.146 | 1.145 | 1.165 | 1.138 |
| NH | 1.081 | 1.081 | 1.083 | 1.083 | 1.090 | 1.110 | 1.078 |
| VT | 1.085 | 1.085 | 1.086 | 1.086 | 1.097 | 1.115 | 1.067 |
| CT | 1.196 | 1.196 | 1.197 | 1.197 | 1.209 | 1.214 | 1.183 |
| RI | 1.190 | 1.190 | 1.192 | 1.192 | 1.200 | 1.213 | 1.163 |
| SEMASS | 1.290 | 1.289 | 1.291 | 1.292 | 1.303 | 1.319 | 1.253 |
| WCMASS | 1.107 | 1.107 | 1.109 | 1.109 | 1.118 | 1.134 | 1.098 |
| NEMASSBOST | 1.143 | 1.143 | 1.146 | 1.145 | 1.160 | 1.185 | 1.130 |
| MASS | 1.172 | 1.172 | 1.174 | 1.174 | 1.188 | 1.208 | 1.154 |
| TOTAL | 1.168 | 1.168 | 1.170 | 1.170 | 1.183 | 1.200 | 1.156 |

Median RMSSE per series:

| series | plain | ar1_added | ar1s_added | arp_added | ar1_level | ar1s_level | arp_level |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 1.628 | 1.615 | 1.631 | 1.652 | 1.744 | 1.695 | 1.374 |
| ME | 1.079 | 1.078 | 1.078 | 1.065 | 1.075 | 1.069 | 1.120 |
| NH | 0.938 | 0.943 | 0.944 | 0.924 | 0.938 | 0.942 | 0.928 |
| VT | 1.026 | 1.028 | 1.034 | 1.023 | 1.048 | 1.065 | 0.993 |
| CT | 1.170 | 1.170 | 1.178 | 1.166 | 1.196 | 1.201 | 1.189 |
| RI | 0.897 | 0.899 | 0.900 | 0.895 | 0.942 | 0.942 | 0.872 |
| SEMASS | 1.129 | 1.129 | 1.129 | 1.129 | 1.118 | 1.128 | 1.030 |
| WCMASS | 0.970 | 0.968 | 0.957 | 0.953 | 0.984 | 0.994 | 1.010 |
| NEMASSBOST | 0.917 | 0.921 | 0.921 | 0.915 | 0.963 | 0.977 | 0.888 |
| MASS | 0.990 | 0.994 | 0.994 | 0.994 | 1.057 | 1.056 | 0.960 |
| TOTAL | 0.997 | 1.002 | 1.002 | 1.004 | 1.076 | 1.075 | 1.002 |

### Scaled RMSE by step (root mean square over series and origins)

| step | plain | ar1_added | ar1s_added | arp_added | ar1_level | ar1s_level | arp_level |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.742 | 0.742 | 0.738 | 0.725 | 0.742 | 0.738 | 0.725 |
| 2 | 1.301 | 1.303 | 1.290 | 1.287 | 1.319 | 1.301 | 1.270 |
| 3 | 1.442 | 1.443 | 1.455 | 1.423 | 1.475 | 1.464 | 1.350 |
| 4 | 1.575 | 1.575 | 1.583 | 1.603 | 1.606 | 1.602 | 1.471 |
| 5 | 1.465 | 1.465 | 1.479 | 1.483 | 1.488 | 1.496 | 1.410 |
| 6 | 1.240 | 1.240 | 1.243 | 1.239 | 1.258 | 1.276 | 1.219 |
| 7 | 1.297 | 1.297 | 1.295 | 1.294 | 1.311 | 1.332 | 1.296 |
| 8 | 1.404 | 1.404 | 1.403 | 1.403 | 1.419 | 1.443 | 1.391 |
| 9 | 1.536 | 1.536 | 1.535 | 1.537 | 1.554 | 1.576 | 1.514 |
| 10 | 1.536 | 1.536 | 1.537 | 1.537 | 1.552 | 1.573 | 1.510 |
| 11 | 1.589 | 1.589 | 1.590 | 1.589 | 1.609 | 1.628 | 1.535 |
| 12 | 1.366 | 1.366 | 1.367 | 1.365 | 1.390 | 1.415 | 1.317 |
| 13 | 1.326 | 1.326 | 1.327 | 1.326 | 1.347 | 1.368 | 1.292 |
| 14 | 1.305 | 1.305 | 1.306 | 1.306 | 1.318 | 1.326 | 1.286 |

### Gap to TBATS, 550 series x origins (50 origins)

|  | mean | median | mean difference from plain | s.e. | share better than plain | share of gap closed |
| --- | --- | --- | --- | --- | --- | --- |
| plain | 1.198 | 1.054 | 0.000 | 0.000 | 0.000 | 0.000 |
| ar1_added | 1.198 | 1.050 | 0.000 | 0.000 | 0.478 | -0.002 |
| ar1s_added | 1.199 | 1.057 | 0.002 | 0.001 | 0.420 | -0.020 |
| arp_added | 1.200 | 1.052 | 0.002 | 0.002 | 0.476 | -0.024 |
| ar1_level | 1.212 | 1.064 | 0.015 | 0.007 | 0.385 | -0.178 |
| ar1s_level | 1.225 | 1.074 | 0.027 | 0.008 | 0.375 | -0.330 |
| arp_level | 1.176 | 1.052 | -0.022 | 0.022 | 0.553 | 0.273 |
| tbats | 1.116 | 1.006 | -0.082 | 0.042 | 0.578 | 1.000 |

Mean RMSSE per series on these origins:

| series | plain | ar1_added | ar1s_added | arp_added | ar1_level | ar1s_level | arp_level | tbats |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 1.602 | 1.601 | 1.600 | 1.604 | 1.643 | 1.611 | 1.511 | 1.496 |
| ME | 1.144 | 1.144 | 1.146 | 1.146 | 1.145 | 1.165 | 1.138 | 1.102 |
| NH | 1.081 | 1.081 | 1.083 | 1.083 | 1.090 | 1.110 | 1.078 | 1.008 |
| VT | 1.085 | 1.085 | 1.086 | 1.086 | 1.097 | 1.115 | 1.067 | 1.007 |
| CT | 1.196 | 1.196 | 1.197 | 1.197 | 1.209 | 1.214 | 1.183 | 1.118 |
| RI | 1.190 | 1.190 | 1.192 | 1.192 | 1.200 | 1.213 | 1.163 | 1.101 |
| SEMASS | 1.290 | 1.289 | 1.291 | 1.292 | 1.303 | 1.319 | 1.253 | 1.205 |
| WCMASS | 1.107 | 1.107 | 1.109 | 1.109 | 1.118 | 1.134 | 1.098 | 1.028 |
| NEMASSBOST | 1.143 | 1.143 | 1.146 | 1.145 | 1.160 | 1.185 | 1.130 | 1.061 |
| MASS | 1.172 | 1.172 | 1.174 | 1.174 | 1.188 | 1.208 | 1.154 | 1.071 |
| TOTAL | 1.168 | 1.168 | 1.170 | 1.170 | 1.183 | 1.200 | 1.156 | 1.080 |

Scaled RMSE by step on these origins:

| step | plain | ar1_added | ar1s_added | arp_added | ar1_level | ar1s_level | arp_level | tbats |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.742 | 0.742 | 0.738 | 0.725 | 0.742 | 0.738 | 0.725 | 0.700 |
| 2 | 1.301 | 1.303 | 1.290 | 1.287 | 1.319 | 1.301 | 1.270 | 1.198 |
| 3 | 1.442 | 1.443 | 1.455 | 1.423 | 1.475 | 1.464 | 1.350 | 1.270 |
| 4 | 1.575 | 1.575 | 1.583 | 1.603 | 1.606 | 1.602 | 1.471 | 1.342 |
| 5 | 1.465 | 1.465 | 1.479 | 1.483 | 1.488 | 1.496 | 1.410 | 1.252 |
| 6 | 1.240 | 1.240 | 1.243 | 1.239 | 1.258 | 1.276 | 1.219 | 1.116 |
| 7 | 1.297 | 1.297 | 1.295 | 1.294 | 1.311 | 1.332 | 1.296 | 1.195 |
| 8 | 1.404 | 1.404 | 1.403 | 1.403 | 1.419 | 1.443 | 1.391 | 1.288 |
| 9 | 1.536 | 1.536 | 1.535 | 1.537 | 1.554 | 1.576 | 1.514 | 1.464 |
| 10 | 1.536 | 1.536 | 1.537 | 1.537 | 1.552 | 1.573 | 1.510 | 1.431 |
| 11 | 1.589 | 1.589 | 1.590 | 1.589 | 1.609 | 1.628 | 1.535 | 1.445 |
| 12 | 1.366 | 1.366 | 1.367 | 1.365 | 1.390 | 1.415 | 1.317 | 1.263 |
| 13 | 1.326 | 1.326 | 1.327 | 1.326 | 1.347 | 1.368 | 1.292 | 1.232 |
| 14 | 1.305 | 1.305 | 1.306 | 1.306 | 1.318 | 1.326 | 1.286 | 1.248 |
