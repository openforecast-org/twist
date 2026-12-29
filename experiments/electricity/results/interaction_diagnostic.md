# Can a log transform or day-by-year cross terms close the gap of TwistTS to TBATS?

Exploration data only; the package is unchanged and the holdout was not read. Script: `experiments/electricity/interaction_diagnostic.py`; numbers: `interaction_diagnostic.json` (all tables) and `interaction_diagnostic.csv` (one row per series and origin).

## Findings

**Hourly: the cross terms close the gap, the log transform does not.** Eleven series x 11 origins, 48 hours ahead:

| | A defaults | B log | C cross terms | D both | TBATS |
| --- | --- | --- | --- | --- | --- |
| mean RMSSE | 1.854 | 1.823 | 1.601 | 1.636 | 1.594 |
| median RMSSE | 1.360 | 1.327 | 1.182 | 1.175 | 1.098 |
| less A (standard error) | | -0.031 (0.065) | -0.253 (0.097) | -0.218 (0.114) | -0.259 (0.085) |
| share of the gap closed (90% interval) | | 12% (-45 to 42) | 97% (58 to 157) | 84% (26 to 124) | |
| hours 13-19: mean RMSSE | 2.461 | 2.369 | 2.002 | 2.055 | 1.988 |
| hours 13-19: share closed (90% interval) | | 19% (-29 to 48) | 97% (57 to 156) | 86% (32 to 120) | |

* C and TBATS cannot be told apart: C less TBATS is 0.007 (standard error 0.068). The log on top of C does not help: D less C is 0.034 (0.035).
* **The evidence is GEF14.** There C goes from 3.318 to 1.987 (TBATS 1.924), and at all 22 origins from 3.295 to 2.181 (TBATS 2.221). B is worse than A there. At hours 13-19 of GEF14 C closes 78% of the gap (83% at 22 origins), so TBATS keeps a lead in the afternoon.
* **New England:** C is better than A in all ten series, but by 0.145 with a standard error of 0.103, and the gap to TBATS is itself only 0.146 (0.102) at these origins. The shares closed mean little there. The ten series are strongly dependent and are not ten confirmations.
* The gain is where it was expected: the error in the shape of the day falls from 2.06 to 0.92 in MSE (TBATS 0.91).
* **It is the interaction, not the yearly clock.** The control C0 (yearly clock with its own two harmonics, no cross terms) is the same as A: a difference of 0.005 (0.013) on 6 origins.

**Daily: nothing is established.** Eleven series x 50 origins, 14 days ahead: A 1.198, B 1.224, C 1.149, D 1.179, TBATS 1.116. C closes 59% of the gap, but the 90% interval is -19% to 244%, and it does not help GEF14 (1.616 against 1.602). B is slightly but clearly worse than A: 0.027 (0.008).

**The default fits have no term with the year.** The periods of the experiment are (24, 168) hourly and (7) daily: without a yearly clock the search cannot find such a term. The cross terms that the hourly defaults do choose are day-by-week (0.6 per fit in GEF14, 2.4 to 3.6 in New England).

**Amplitude is only loosely proportional to the level, so a transform cannot do the job.** Over months, the slope of log amplitude on log daily mean is 1.55 in GEF14 and between 0.50 and 1.45 in New England (mean 1.02); a log transform needs 1. With the slope at 1, the level explains 63% of the variation of the log amplitude in GEF14, 0% to 58% in New England (mean 31%). More important, the profile changes its form: in GEF14 the mean of hours 13-19 is 28% above the mean of the day in summer and 5% below it in winter. Taking logs keeps that change of sign. In GEF14, 56% of the squares of the monthly profiles is variation around the mean profile, and 48% still is after taking logs.

**The interaction is close to one yearly curve times one daily curve, but not the daily curve of the average day.**

* Hourly, arm C: the first component of the coefficient matrix has 99% of the squares in GEF14, 86% to 95% in nine New England series and 69% in VT (median of all fits 93%). For the fitted profiles, which do not depend on how the waves are written, the median is 91%. The data without any model agree: 98% in GEF14, 61% to 91% in New England.
* The average daily profile, made larger and smaller through the year, explains only 52% of the interaction in GEF14 and 24% to 53% in New England. A layer that multiplies the whole profile by one amplitude would therefore miss about half; one yearly curve times a daily curve of its own would keep about 90% or more.
* The leading daily curve leans to the afternoon but is not confined to it: hours 13-19 have 46% of its squares in GEF14 and 26% to 44% in New England, against 29% if spread evenly.
* Daily data: the first component has 98% of the squares of the coefficients and 90% of those of the fitted profiles. Use the second number: the coefficients are very large and nearly cancel, because three harmonics saturate the seven days.

**Cost.** Mean CPU seconds per fit, hourly: A 15, B 11, C 144, D 119, C0 51; daily: 0.3, 0.3, 0.7, 0.7, 0.4. C is about ten times A, because with a yearly clock the hours no longer repeat and the search works on 17,520 rows instead of 168. Memory traffic of the parallel fits is in these times: one ME fit took 66 s with 4 light jobs and about 300 s with 13.

**What went wrong.** No fit failed. A warp shape outside [0.1, 10] occurs in 3% to 4% of the hourly fits of B, C and D (never the daily clock) and in about 10% of the daily fits of every arm, A included. C is not worse than A in any six-hour block of the 48 hours. For daily data C is slightly worse than A at steps 1, 7, 8, 13 and 14 and better in between.

## Specification, fixed before any forecast error

Committed before the fits (6c410e2); the reduction of the origins was committed while they ran (274e970), before any forecast error was computed.

* **A:** `TwistTS(periods=(24, 168))`, daily `(7,)`, from the cache. The package has not changed since; refits repeated the cached forecasts at one origin per series (hourly) and at all origins (daily).
* **B:** A fitted to log(y), forecasts exp(), no bias correction. `TwistTS` has no `transform` argument (only `TwistGlobal` has); this is the same calculation.
* **C:** a clock of one year added (8766 hours; 365.25 days) with its own harmonics 1 and 2, and forced cross terms: hourly, daily harmonics 1 to 4 by yearly harmonics 1 and 2, both signs (16 terms); daily, weekly harmonics 1 to 3 by yearly harmonics 1 and 2, both signs (12 terms). Public API: `periods=(24, 168, 8766), harmonics=["auto", "auto", 2], cross_terms=[{0: 1, 2: 1}, {0: 1, 2: -1}, ...]`. The daily and weekly harmonics are searched again. Ridge (1e-6) and all other settings are the defaults.
* **D:** C fitted to log(y). **C0:** C without the cross terms, a control that was not asked for.
* The yearly clock has its own harmonics because the first smoothing of the package takes yearly harmonics out of the level as soon as there is a yearly clock; otherwise the cross terms would have to imitate them.

**Departure from the plan:** C and D cost more than estimated. They were run at every second of the 22 hourly origins (GEF14: all 22), C0 at every fourth. The main tables use the 11 origins common to all arms; the gap in mean RMSSE is 0.259 there, 0.299 on all 22.

## Limits

* Eleven hourly origins, all Sundays at midnight, so the 48 hours are always a Sunday and a Monday. About two independent series, one year of origins each.
* The hypothesis came from the errors of A and TBATS on the same origins (`error_analysis.md`). The specification was fixed in advance, but the question was not independent of these data.
* The window of two years holds each season twice. A yearly change that does not repeat would hurt C; that is not tested here.
* The orders 4 and 2 are one choice; no others were tried. Standard errors treat the origins as independent.
* The amplitude is the standard deviation of the 24 hours of a working day; months are calendar months, and holidays were not removed.
* Shares of the gap are ratios with a noisy denominator: read them with their intervals.

## How to read the tables

"Gap closed" is given in RMSSE and in MSE. Intervals resample the origins for all series together. In the tables of singular values, "coefficients" are shares of the squared singular values of the matrix (waves of the day by waves of the year). The other columns describe the fitted profiles: "varying" is the share of squares that is not the mean profile; "first" and "second" are the components of that part; "total first" is the first component of the whole; "mean profile" is the share of the varying part that a changing size of the mean profile explains; "curve at 13-19" is the share of the squares of the leading daily curve at these hours.

<!-- tables below are written by interaction_diagnostic.py evaluate -->

## Hourly data, 48 hours ahead: 11 series x 11 origins

### all steps, all series (121 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1.854 | 1.360 | 0.000 | 0.000 | 0.000 | 5.023 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| B | 1.823 | 1.327 | -0.031 | 0.065 | 0.529 | 4.928 | 0.120 | -0.45 to 0.42 | 0.089 | -0.88 to 0.62 |
| C | 1.601 | 1.182 | -0.253 | 0.097 | 0.603 | 3.624 | 0.974 | 0.58 to 1.57 | 1.315 | 0.81 to 1.88 |
| D | 1.636 | 1.175 | -0.218 | 0.114 | 0.603 | 3.856 | 0.841 | 0.26 to 1.24 | 1.097 | 0.27 to 1.54 |
| TBATS | 1.594 | 1.098 | -0.259 | 0.085 | 0.612 | 3.959 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |

### all steps, GEF14 (11 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 3.318 | 3.651 | 0.000 | 0.000 | 0.000 | 13.397 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| B | 3.506 | 3.814 | 0.188 | 0.149 | 0.455 | 15.733 | -0.135 | -0.31 to 0.02 | -0.274 | -0.53 to -0.05 |
| C | 1.987 | 2.181 | -1.330 | 0.276 | 0.909 | 4.925 | 0.955 | 0.79 to 1.25 | 0.993 | 0.86 to 1.19 |
| D | 2.059 | 2.266 | -1.258 | 0.277 | 0.909 | 5.409 | 0.903 | 0.73 to 1.20 | 0.936 | 0.78 to 1.14 |
| TBATS | 1.924 | 1.624 | -1.393 | 0.409 | 0.909 | 4.863 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |

### all steps, New England (10) (110 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1.708 | 1.282 | 0.000 | 0.000 | 0.000 | 4.186 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| B | 1.655 | 1.310 | -0.053 | 0.066 | 0.536 | 3.848 | 0.363 | -0.67 to 1.65 | 1.067 | -2.16 to 4.62 |
| C | 1.563 | 1.163 | -0.145 | 0.103 | 0.573 | 3.494 | 0.992 | -0.65 to 3.39 | 2.183 | -2.66 to 7.00 |
| D | 1.593 | 1.167 | -0.114 | 0.125 | 0.573 | 3.701 | 0.783 | -1.58 to 2.87 | 1.531 | -2.62 to 6.33 |
| TBATS | 1.561 | 1.080 | -0.146 | 0.102 | 0.582 | 3.869 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |

### hours 13-19, all series (121 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 2.461 | 1.795 | 0.000 | 0.000 | 0.000 | 9.518 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| B | 2.369 | 1.641 | -0.092 | 0.106 | 0.562 | 9.141 | 0.194 | -0.29 to 0.48 | 0.123 | -0.66 to 0.48 |
| C | 2.002 | 1.467 | -0.459 | 0.204 | 0.653 | 5.882 | 0.970 | 0.57 to 1.56 | 1.185 | 0.75 to 1.94 |
| D | 2.055 | 1.464 | -0.406 | 0.226 | 0.603 | 6.211 | 0.857 | 0.32 to 1.20 | 1.078 | 0.56 to 1.39 |
| TBATS | 1.988 | 1.451 | -0.473 | 0.203 | 0.612 | 6.449 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |

### hours 13-19, GEF14 (11 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 4.859 | 5.241 | 0.000 | 0.000 | 0.000 | 29.974 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| B | 5.028 | 5.291 | 0.169 | 0.210 | 0.455 | 34.423 | -0.059 | -0.16 to 0.06 | -0.184 | -0.34 to -0.04 |
| C | 2.613 | 2.907 | -2.246 | 0.523 | 0.909 | 8.757 | 0.778 | 0.65 to 0.93 | 0.877 | 0.78 to 0.97 |
| D | 2.621 | 2.995 | -2.238 | 0.567 | 0.909 | 8.903 | 0.775 | 0.63 to 0.91 | 0.871 | 0.76 to 0.96 |
| TBATS | 1.973 | 1.726 | -2.886 | 0.695 | 0.909 | 5.781 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |

### hours 13-19, New England (10) (110 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 2.221 | 1.648 | 0.000 | 0.000 | 0.000 | 7.473 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| B | 2.103 | 1.557 | -0.118 | 0.107 | 0.573 | 6.612 | 0.509 | -0.69 to 2.08 | 0.899 | -1.50 to 2.49 |
| C | 1.941 | 1.442 | -0.280 | 0.213 | 0.627 | 5.594 | 1.208 | -1.24 to 3.74 | 1.964 | -2.52 to 4.73 |
| D | 1.999 | 1.443 | -0.222 | 0.240 | 0.573 | 5.942 | 0.959 | -0.82 to 2.47 | 1.600 | -1.27 to 3.19 |
| TBATS | 1.989 | 1.436 | -0.232 | 0.226 | 0.582 | 6.516 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |

### With the control C0, all steps (66 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 2.128 | 1.507 | 0.000 | 0.000 | 0.000 | 6.784 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| B | 2.152 | 1.610 | 0.024 | 0.098 | 0.379 | 6.649 | -0.137 | -2.20 to 1.78 | 0.130 | -2.74 to 1.17 |
| C | 1.850 | 1.215 | -0.278 | 0.156 | 0.606 | 4.919 | 1.579 | -1.00 to 3.91 | 1.794 | 0.40 to 2.88 |
| D | 1.926 | 1.341 | -0.201 | 0.181 | 0.576 | 5.291 | 1.144 | -0.72 to 2.48 | 1.436 | -0.13 to 2.20 |
| C0 | 2.133 | 1.500 | 0.005 | 0.013 | 0.455 | 6.765 | -0.028 | -0.22 to 0.17 | 0.018 | -0.13 to 0.13 |
| TBATS | 1.952 | 1.335 | -0.176 | 0.125 | 0.591 | 5.745 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |

### GEF14 at all 22 origins, all steps

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 3.295 | 3.277 | 0.000 | 0.000 | 0.000 | 12.866 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| B | 3.413 | 3.462 | 0.117 | 0.094 | 0.409 | 14.013 | -0.109 | -0.27 to 0.03 | -0.170 | -0.38 to 0.01 |
| C | 2.181 | 2.031 | -1.114 | 0.200 | 0.864 | 5.842 | 1.037 | 0.82 to 1.48 | 1.043 | 0.82 to 1.46 |
| D | 2.308 | 2.249 | -0.987 | 0.187 | 0.864 | 6.484 | 0.919 | 0.71 to 1.34 | 0.948 | 0.74 to 1.33 |
| TBATS | 2.221 | 2.112 | -1.074 | 0.272 | 0.818 | 6.134 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |

### A, B and TBATS at all 22 origins, all steps (242 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1.833 | 1.400 | 0.000 | 0.000 | 0.000 | 4.696 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| B | 1.817 | 1.368 | -0.016 | 0.050 | 0.471 | 4.722 | 0.055 | -0.30 to 0.27 | -0.025 | -0.66 to 0.31 |
| TBATS | 1.534 | 1.096 | -0.299 | 0.070 | 0.682 | 3.659 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |

### With the control C0, hours 13-19 (66 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 2.772 | 1.930 | 0.000 | 0.000 | 0.000 | 12.677 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| B | 2.813 | 2.106 | 0.041 | 0.149 | 0.379 | 12.310 | -0.114 | -1.85 to 1.18 | 0.107 | -1.34 to 1.25 |
| C | 2.233 | 1.698 | -0.540 | 0.311 | 0.727 | 7.592 | 1.506 | -0.72 to 5.92 | 1.492 | -0.76 to 3.22 |
| D | 2.328 | 1.539 | -0.445 | 0.363 | 0.621 | 8.089 | 1.241 | 0.27 to 2.68 | 1.346 | 0.60 to 1.90 |
| C0 | 2.767 | 1.879 | -0.005 | 0.014 | 0.515 | 12.602 | 0.015 | -0.11 to 0.14 | 0.022 | -0.10 to 0.11 |
| TBATS | 2.414 | 1.619 | -0.358 | 0.320 | 0.576 | 9.269 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |

### GEF14 at all 22 origins, hours 13-19

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 4.711 | 4.549 | 0.000 | 0.000 | 0.000 | 27.142 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| B | 4.846 | 4.771 | 0.135 | 0.138 | 0.409 | 29.570 | -0.058 | -0.16 to 0.04 | -0.125 | -0.26 to 0.00 |
| C | 2.773 | 2.816 | -1.939 | 0.381 | 0.864 | 9.493 | 0.832 | 0.68 to 1.02 | 0.912 | 0.78 to 1.04 |
| D | 2.918 | 3.055 | -1.793 | 0.382 | 0.864 | 10.399 | 0.770 | 0.62 to 0.95 | 0.865 | 0.73 to 0.99 |
| TBATS | 2.382 | 1.853 | -2.329 | 0.446 | 0.818 | 7.787 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |

### A, B and TBATS at all 22 origins, hours 13-19 (242 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 2.431 | 1.800 | 0.000 | 0.000 | 0.000 | 8.673 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| B | 2.386 | 1.905 | -0.046 | 0.085 | 0.475 | 8.598 | 0.082 | -0.21 to 0.28 | 0.025 | -0.42 to 0.28 |
| TBATS | 1.875 | 1.386 | -0.556 | 0.132 | 0.686 | 5.752 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |

### Mean RMSSE per series, all steps (11 origins each)

|  | A | B | C | D | TBATS |
| --- | --- | --- | --- | --- | --- |
| GEF14 | 3.318 | 3.506 | 1.987 | 2.059 | 1.924 |
| ME | 1.179 | 1.168 | 1.100 | 1.137 | 1.063 |
| NH | 1.530 | 1.440 | 1.394 | 1.445 | 1.415 |
| VT | 1.395 | 1.369 | 1.313 | 1.306 | 1.236 |
| CT | 2.025 | 1.930 | 1.786 | 1.825 | 1.755 |
| RI | 1.897 | 1.864 | 1.691 | 1.709 | 1.761 |
| SEMASS | 1.903 | 1.755 | 1.702 | 1.647 | 1.656 |
| WCMASS | 1.695 | 1.703 | 1.570 | 1.637 | 1.592 |
| NEMASSBOST | 1.992 | 1.894 | 1.817 | 1.896 | 1.851 |
| MASS | 1.761 | 1.738 | 1.689 | 1.704 | 1.691 |
| TOTAL | 1.698 | 1.686 | 1.565 | 1.625 | 1.596 |

### RMSSE of A less that of each method, per series, all steps: mean (s.e. over the origins)

|  | B | C | D | TBATS |
| --- | --- | --- | --- | --- |
| GEF14 | -0.188 (0.149) | 1.330 (0.276) | 1.258 (0.277) | 1.393 (0.409) |
| ME | 0.011 (0.025) | 0.079 (0.065) | 0.042 (0.070) | 0.116 (0.077) |
| NH | 0.091 (0.107) | 0.137 (0.082) | 0.085 (0.169) | 0.116 (0.117) |
| VT | 0.026 (0.032) | 0.081 (0.074) | 0.089 (0.078) | 0.159 (0.111) |
| CT | 0.095 (0.129) | 0.238 (0.143) | 0.199 (0.146) | 0.270 (0.168) |
| RI | 0.033 (0.094) | 0.207 (0.110) | 0.188 (0.148) | 0.136 (0.146) |
| SEMASS | 0.148 (0.114) | 0.201 (0.223) | 0.256 (0.261) | 0.247 (0.093) |
| WCMASS | -0.007 (0.079) | 0.126 (0.132) | 0.058 (0.111) | 0.103 (0.124) |
| NEMASSBOST | 0.099 (0.128) | 0.176 (0.111) | 0.096 (0.139) | 0.141 (0.160) |
| MASS | 0.024 (0.072) | 0.073 (0.122) | 0.057 (0.133) | 0.070 (0.137) |
| TOTAL | 0.012 (0.071) | 0.132 (0.121) | 0.073 (0.118) | 0.102 (0.123) |

### Mean RMSSE per series, hours 13-19 (11 origins each)

|  | A | B | C | D | TBATS |
| --- | --- | --- | --- | --- | --- |
| GEF14 | 4.859 | 5.028 | 2.613 | 2.621 | 1.973 |
| ME | 1.370 | 1.334 | 1.168 | 1.293 | 1.182 |
| NH | 2.016 | 1.871 | 1.765 | 1.829 | 1.836 |
| VT | 1.766 | 1.700 | 1.538 | 1.561 | 1.521 |
| CT | 2.656 | 2.503 | 2.283 | 2.338 | 2.239 |
| RI | 2.515 | 2.420 | 2.152 | 2.182 | 2.270 |
| SEMASS | 2.531 | 2.293 | 2.131 | 2.049 | 2.197 |
| WCMASS | 2.249 | 2.192 | 2.013 | 2.118 | 2.075 |
| NEMASSBOST | 2.542 | 2.351 | 2.247 | 2.374 | 2.339 |
| MASS | 2.337 | 2.230 | 2.146 | 2.184 | 2.217 |
| TOTAL | 2.228 | 2.136 | 1.967 | 2.060 | 2.015 |

### RMSSE of A less that of each method, per series, hours 13-19: mean (s.e. over the origins)

|  | B | C | D | TBATS |
| --- | --- | --- | --- | --- |
| GEF14 | -0.169 (0.210) | 2.246 (0.523) | 2.238 (0.567) | 2.886 (0.695) |
| ME | 0.036 (0.046) | 0.202 (0.129) | 0.077 (0.125) | 0.188 (0.146) |
| NH | 0.146 (0.143) | 0.252 (0.176) | 0.187 (0.261) | 0.180 (0.234) |
| VT | 0.066 (0.058) | 0.228 (0.129) | 0.205 (0.127) | 0.245 (0.189) |
| CT | 0.153 (0.206) | 0.373 (0.275) | 0.319 (0.317) | 0.417 (0.334) |
| RI | 0.095 (0.161) | 0.364 (0.232) | 0.333 (0.287) | 0.245 (0.286) |
| SEMASS | 0.238 (0.177) | 0.400 (0.358) | 0.482 (0.420) | 0.334 (0.212) |
| WCMASS | 0.056 (0.117) | 0.236 (0.250) | 0.131 (0.233) | 0.174 (0.263) |
| NEMASSBOST | 0.192 (0.144) | 0.295 (0.228) | 0.168 (0.282) | 0.203 (0.296) |
| MASS | 0.107 (0.113) | 0.192 (0.250) | 0.153 (0.263) | 0.120 (0.290) |
| TOTAL | 0.092 (0.124) | 0.261 (0.241) | 0.168 (0.243) | 0.213 (0.271) |

### Other paired differences of the RMSSE, all series

|  | mean | s.e. |
| --- | --- | --- |
| C less TBATS | 0.007 | 0.068 |
| C less B | -0.222 | 0.077 |
| D less C | 0.034 | 0.035 |

### MSE: level and shape of a day

|  | level | shape | level, GEF14 | shape, GEF14 | level, New England | shape, New England |
| --- | --- | --- | --- | --- | --- | --- |
| A | 2.961 | 2.062 | 4.975 | 8.422 | 2.760 | 1.426 |
| B | 2.887 | 2.041 | 5.888 | 9.845 | 2.587 | 1.261 |
| C | 2.701 | 0.923 | 3.214 | 1.711 | 2.649 | 0.845 |
| D | 2.896 | 0.960 | 3.566 | 1.843 | 2.829 | 0.872 |
| TBATS | 3.049 | 0.910 | 3.512 | 1.351 | 3.003 | 0.866 |

### MSE by season (origins)

|  | winter (2) | spring (3) | summer (3) | autumn (3) |
| --- | --- | --- | --- | --- |
| A | 2.965 | 3.083 | 9.893 | 3.465 |
| B | 3.772 | 3.150 | 8.540 | 3.864 |
| C | 2.012 | 1.770 | 6.919 | 3.259 |
| D | 2.274 | 1.705 | 7.036 | 3.882 |
| TBATS | 1.446 | 1.789 | 8.190 | 3.575 |

### Scaled RMSE by step

| steps | A | B | C | D | TBATS |
| --- | --- | --- | --- | --- | --- |
| 1-6 | 0.806 | 0.864 | 0.457 | 0.493 | 0.583 |
| 7-12 | 1.404 | 1.405 | 1.196 | 1.236 | 1.181 |
| 13-18 | 2.579 | 2.566 | 1.781 | 1.869 | 1.943 |
| 19-24 | 1.932 | 1.999 | 1.773 | 1.883 | 1.933 |
| 25-30 | 1.480 | 1.504 | 1.443 | 1.452 | 1.564 |
| 31-36 | 2.169 | 2.167 | 2.085 | 2.185 | 2.170 |
| 37-42 | 3.685 | 3.536 | 2.960 | 2.972 | 3.000 |
| 43-48 | 2.590 | 2.582 | 2.419 | 2.515 | 2.504 |

### Bias: mean error by step (actual less forecast, scaled)

| steps | A | B | C | D | TBATS |
| --- | --- | --- | --- | --- | --- |
| 1-6 | 0.063 | 0.133 | 0.064 | 0.132 | 0.273 |
| 7-12 | -0.354 | -0.280 | -0.376 | -0.253 | 0.129 |
| 13-18 | 0.114 | 0.094 | 0.117 | 0.092 | 0.145 |
| 19-24 | -0.056 | -0.043 | -0.117 | -0.101 | 0.098 |
| 25-30 | -0.102 | -0.061 | -0.157 | -0.042 | 0.029 |
| 31-36 | -0.083 | -0.134 | -0.154 | -0.181 | 0.005 |
| 37-42 | -0.561 | -0.618 | -0.567 | -0.651 | -0.394 |
| 43-48 | -0.366 | -0.438 | -0.437 | -0.496 | -0.327 |

### Terms of arm A: share of fits with each harmonic h of the first clock, and mean numbers of the others

|  | fits | h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8 | weekly harmonics | day-by-week terms | terms with the year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 22.00 | 1.00 | 0.32 | 0.32 | 0.50 | 0.36 | 0.00 | 0.05 | 0.05 | 1.27 | 0.59 | 0.00 |
| ME | 22.00 | 1.00 | 0.32 | 1.00 | 1.00 | 0.32 | 0.45 | 0.41 | 0.00 | 1.82 | 2.86 | 0.00 |
| NH | 22.00 | 1.00 | 0.23 | 0.91 | 0.82 | 0.18 | 0.45 | 0.41 | 0.05 | 1.55 | 3.05 | 0.00 |
| VT | 22.00 | 1.00 | 0.14 | 0.86 | 1.00 | 0.14 | 0.14 | 0.14 | 0.00 | 1.27 | 3.18 | 0.00 |
| CT | 22.00 | 1.00 | 0.23 | 0.64 | 0.73 | 0.14 | 0.23 | 0.23 | 0.00 | 1.36 | 2.41 | 0.00 |
| RI | 22.00 | 1.00 | 0.23 | 0.86 | 0.77 | 0.00 | 0.23 | 0.09 | 0.00 | 1.41 | 3.27 | 0.00 |
| SEMASS | 22.00 | 1.00 | 0.14 | 0.77 | 0.77 | 0.09 | 0.00 | 0.00 | 0.00 | 1.23 | 2.45 | 0.00 |
| WCMASS | 22.00 | 1.00 | 0.23 | 0.77 | 0.95 | 0.14 | 0.36 | 0.32 | 0.05 | 1.55 | 3.55 | 0.00 |
| NEMASSBOST | 22.00 | 1.00 | 0.36 | 0.64 | 0.09 | 0.00 | 0.09 | 0.09 | 0.00 | 1.86 | 3.27 | 0.00 |
| MASS | 22.00 | 1.00 | 0.18 | 0.82 | 0.82 | 0.09 | 0.14 | 0.14 | 0.14 | 1.64 | 3.55 | 0.00 |
| TOTAL | 22.00 | 1.00 | 0.32 | 0.68 | 0.68 | 0.09 | 0.23 | 0.23 | 0.00 | 1.50 | 2.77 | 0.00 |

### Cost and warps (hourly A: the check refits; its CPU time from the cache)

|  | fits | failed | CPU s, mean | CPU s, median | CPU s, max | terms, mean | share with an extreme warp | of the first clock | smallest alpha |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 11.000 | 0.000 | 14.681 | 13.035 | 35.980 | 7.818 | 0.000 | 0.000 | 1.000 |
| B | 121.000 | 0.000 | 10.763 | 9.318 | 35.156 | 7.934 | 0.041 | 0.000 | 1.000 |
| C | 121.000 | 0.000 | 143.506 | 131.731 | 318.545 | 26.223 | 0.033 | 0.000 | 1.000 |
| D | 121.000 | 0.000 | 119.108 | 116.687 | 216.282 | 26.273 | 0.033 | 0.000 | 1.000 |
| C0 | 66.000 | 0.000 | 50.715 | 45.984 | 110.288 | 10.697 | 0.030 | 0.000 | 1.000 |

### Arm C: singular values s and shares of the interaction, medians over the 11 origins

|  | s1 | s2 | s3 | s4 | coefficients, first | coefficients, second | varying | first | second | total first | mean profile | curve ~ mean profile | curve at 13-19 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 34.112 | 3.119 | 1.575 | 0.657 | 0.989 | 0.008 | 0.552 | 0.990 | 0.009 | 0.858 | 0.517 | 0.722 | 0.464 |
| ME | 61.277 | 22.856 | 6.071 | 4.915 | 0.861 | 0.125 | 0.047 | 0.820 | 0.169 | 0.970 | 0.342 | 0.624 | 0.258 |
| NH | 86.098 | 26.826 | 5.313 | 2.702 | 0.908 | 0.089 | 0.060 | 0.880 | 0.116 | 0.966 | 0.412 | 0.675 | 0.378 |
| VT | 21.229 | 12.615 | 3.154 | 1.408 | 0.685 | 0.293 | 0.032 | 0.710 | 0.278 | 0.976 | 0.238 | 0.512 | 0.408 |
| CT | 304.830 | 66.813 | 13.091 | 8.579 | 0.951 | 0.046 | 0.106 | 0.936 | 0.062 | 0.951 | 0.512 | 0.737 | 0.436 |
| RI | 75.021 | 19.694 | 4.054 | 1.410 | 0.935 | 0.061 | 0.085 | 0.913 | 0.085 | 0.963 | 0.534 | 0.765 | 0.441 |
| SEMASS | 152.400 | 39.164 | 7.583 | 2.786 | 0.931 | 0.066 | 0.099 | 0.919 | 0.079 | 0.955 | 0.533 | 0.760 | 0.413 |
| WCMASS | 125.859 | 36.152 | 5.707 | 3.427 | 0.916 | 0.082 | 0.074 | 0.898 | 0.100 | 0.957 | 0.409 | 0.667 | 0.399 |
| NEMASSBOST | 180.761 | 44.527 | 8.976 | 5.277 | 0.939 | 0.059 | 0.072 | 0.921 | 0.077 | 0.967 | 0.529 | 0.752 | 0.414 |
| MASS | 463.400 | 119.037 | 20.745 | 11.824 | 0.931 | 0.066 | 0.080 | 0.910 | 0.088 | 0.961 | 0.501 | 0.735 | 0.413 |
| TOTAL | 986.256 | 261.025 | 48.225 | 29.190 | 0.931 | 0.066 | 0.077 | 0.911 | 0.085 | 0.960 | 0.472 | 0.715 | 0.398 |
| median of all | 125.859 | 36.589 | 6.625 | 3.776 | 0.929 | 0.067 | 0.075 | 0.908 | 0.089 | 0.961 | 0.483 | 0.716 | 0.413 |
| 10% of all | 33.183 | 11.447 | 2.095 | 0.974 | 0.799 | 0.044 | 0.033 | 0.786 | 0.053 | 0.948 | 0.252 | 0.525 | 0.357 |
| 90% of all | 485.786 | 153.339 | 39.297 | 14.639 | 0.953 | 0.181 | 0.111 | 0.945 | 0.206 | 0.977 | 0.544 | 0.770 | 0.464 |

### Arm D: singular values s and shares of the interaction, medians over the 11 origins

|  | s1 | s2 | s3 | s4 | coefficients, first | coefficients, second | varying | first | second | total first | mean profile | curve ~ mean profile | curve at 13-19 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 0.201 | 0.030 | 0.015 | 0.007 | 0.973 | 0.021 | 0.461 | 0.979 | 0.016 | 0.855 | 0.507 | 0.716 | 0.431 |
| ME | 0.044 | 0.014 | 0.012 | 0.004 | 0.846 | 0.085 | 0.044 | 0.821 | 0.121 | 0.974 | 0.380 | 0.655 | 0.208 |
| NH | 0.056 | 0.019 | 0.015 | 0.003 | 0.838 | 0.104 | 0.040 | 0.832 | 0.098 | 0.977 | 0.437 | 0.692 | 0.310 |
| VT | 0.033 | 0.018 | 0.013 | 0.003 | 0.674 | 0.201 | 0.028 | 0.674 | 0.198 | 0.981 | 0.340 | 0.592 | 0.330 |
| CT | 0.075 | 0.023 | 0.014 | 0.003 | 0.884 | 0.080 | 0.078 | 0.887 | 0.070 | 0.964 | 0.514 | 0.745 | 0.367 |
| RI | 0.060 | 0.018 | 0.014 | 0.004 | 0.851 | 0.090 | 0.051 | 0.843 | 0.106 | 0.972 | 0.449 | 0.709 | 0.373 |
| SEMASS | 0.066 | 0.018 | 0.016 | 0.003 | 0.876 | 0.067 | 0.056 | 0.872 | 0.081 | 0.968 | 0.428 | 0.682 | 0.363 |
| WCMASS | 0.056 | 0.018 | 0.014 | 0.002 | 0.860 | 0.083 | 0.057 | 0.858 | 0.080 | 0.968 | 0.426 | 0.675 | 0.351 |
| NEMASSBOST | 0.054 | 0.017 | 0.013 | 0.004 | 0.854 | 0.092 | 0.049 | 0.856 | 0.079 | 0.977 | 0.473 | 0.719 | 0.406 |
| MASS | 0.056 | 0.018 | 0.014 | 0.002 | 0.861 | 0.083 | 0.054 | 0.859 | 0.080 | 0.971 | 0.459 | 0.705 | 0.352 |
| TOTAL | 0.058 | 0.019 | 0.014 | 0.002 | 0.864 | 0.085 | 0.056 | 0.861 | 0.078 | 0.971 | 0.461 | 0.706 | 0.346 |
| median of all | 0.058 | 0.019 | 0.014 | 0.003 | 0.860 | 0.085 | 0.053 | 0.855 | 0.087 | 0.971 | 0.436 | 0.687 | 0.357 |
| 10% of all | 0.042 | 0.017 | 0.012 | 0.002 | 0.802 | 0.062 | 0.026 | 0.782 | 0.063 | 0.914 | 0.340 | 0.617 | 0.293 |
| 90% of all | 0.083 | 0.025 | 0.016 | 0.006 | 0.892 | 0.130 | 0.137 | 0.898 | 0.147 | 0.983 | 0.523 | 0.756 | 0.431 |

## Daily data, 14 days ahead: 11 series x 50 origins

### all steps, all series (550 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1.198 | 1.054 | 0.000 | 0.000 | 0.000 | 1.908 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| B | 1.224 | 1.111 | 0.027 | 0.008 | 0.396 | 1.991 | -0.324 | -1.05 to -0.13 | -0.259 | -0.73 to -0.12 |
| C | 1.149 | 0.987 | -0.049 | 0.033 | 0.585 | 1.791 | 0.594 | -0.19 to 2.44 | 0.363 | -0.38 to 1.28 |
| D | 1.179 | 1.009 | -0.019 | 0.035 | 0.553 | 1.897 | 0.235 | -0.72 to 1.57 | 0.033 | -0.95 to 0.78 |
| TBATS | 1.116 | 1.006 | -0.082 | 0.042 | 0.578 | 1.585 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |

### all steps, GEF14 (50 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1.602 | 1.628 | 0.000 | 0.000 | 0.000 | 3.269 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| B | 1.605 | 1.635 | 0.003 | 0.003 | 0.480 | 3.281 | -0.028 | -0.22 to 0.13 | -0.024 | -0.20 to 0.12 |
| C | 1.616 | 1.487 | 0.014 | 0.031 | 0.460 | 3.404 | -0.134 | -1.25 to 1.40 | -0.283 | -1.24 to 0.82 |
| D | 1.623 | 1.466 | 0.021 | 0.034 | 0.420 | 3.454 | -0.196 | -1.47 to 1.23 | -0.387 | -1.61 to 1.01 |
| TBATS | 1.496 | 1.369 | -0.107 | 0.085 | 0.540 | 2.793 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |

### all steps, New England (10) (500 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1.157 | 1.018 | 0.000 | 0.000 | 0.000 | 1.772 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| B | 1.186 | 1.077 | 0.029 | 0.009 | 0.388 | 1.862 | -0.364 | -1.35 to -0.12 | -0.295 | -0.99 to -0.13 |
| C | 1.103 | 0.970 | -0.055 | 0.037 | 0.598 | 1.629 | 0.692 | -0.35 to 3.20 | 0.463 | -0.40 to 1.90 |
| D | 1.134 | 0.996 | -0.023 | 0.039 | 0.566 | 1.742 | 0.293 | -0.90 to 2.06 | 0.098 | -1.06 to 1.18 |
| TBATS | 1.078 | 0.984 | -0.079 | 0.045 | 0.582 | 1.464 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |

### With the control C0, all steps (550 series x origins)

|  | mean RMSSE | median RMSSE | less A | s.e. | share better than A | MSE | gap closed, RMSSE | 90% interval, RMSSE | gap closed, MSE | 90% interval, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1.198 | 1.054 | 0.000 | 0.000 | 0.000 | 1.908 | 0.000 | 0.00 to 0.00 | 0.000 | 0.00 to 0.00 |
| B | 1.224 | 1.111 | 0.027 | 0.008 | 0.396 | 1.991 | -0.324 | -1.05 to -0.13 | -0.259 | -0.73 to -0.12 |
| C | 1.149 | 0.987 | -0.049 | 0.033 | 0.585 | 1.791 | 0.594 | -0.19 to 2.44 | 0.363 | -0.38 to 1.28 |
| D | 1.179 | 1.009 | -0.019 | 0.035 | 0.553 | 1.897 | 0.235 | -0.72 to 1.57 | 0.033 | -0.95 to 0.78 |
| C0 | 1.194 | 0.975 | -0.004 | 0.027 | 0.529 | 1.997 | 0.050 | -0.51 to 1.17 | -0.275 | -0.85 to 0.38 |
| TBATS | 1.116 | 1.006 | -0.082 | 0.042 | 0.578 | 1.585 | 1.000 | 1.00 to 1.00 | 1.000 | 1.00 to 1.00 |

### Mean RMSSE per series, all steps (50 origins each)

|  | A | B | C | D | TBATS |
| --- | --- | --- | --- | --- | --- |
| GEF14 | 1.602 | 1.605 | 1.616 | 1.623 | 1.496 |
| ME | 1.144 | 1.161 | 1.142 | 1.161 | 1.102 |
| NH | 1.081 | 1.113 | 1.042 | 1.074 | 1.008 |
| VT | 1.085 | 1.125 | 0.995 | 1.014 | 1.007 |
| CT | 1.196 | 1.229 | 1.140 | 1.174 | 1.118 |
| RI | 1.190 | 1.208 | 1.127 | 1.161 | 1.101 |
| SEMASS | 1.290 | 1.310 | 1.219 | 1.253 | 1.205 |
| WCMASS | 1.107 | 1.147 | 1.054 | 1.090 | 1.028 |
| NEMASSBOST | 1.143 | 1.172 | 1.088 | 1.126 | 1.061 |
| MASS | 1.172 | 1.202 | 1.111 | 1.149 | 1.071 |
| TOTAL | 1.168 | 1.196 | 1.106 | 1.140 | 1.080 |

### RMSSE of A less that of each method, per series, all steps: mean (s.e. over the origins)

|  | B | C | D | TBATS |
| --- | --- | --- | --- | --- |
| GEF14 | -0.003 (0.003) | -0.014 (0.031) | -0.021 (0.034) | 0.107 (0.085) |
| ME | -0.017 (0.005) | 0.001 (0.037) | -0.017 (0.038) | 0.041 (0.044) |
| NH | -0.032 (0.009) | 0.040 (0.035) | 0.007 (0.038) | 0.074 (0.045) |
| VT | -0.040 (0.010) | 0.089 (0.038) | 0.071 (0.038) | 0.077 (0.044) |
| CT | -0.032 (0.012) | 0.056 (0.040) | 0.022 (0.045) | 0.078 (0.048) |
| RI | -0.018 (0.010) | 0.062 (0.040) | 0.029 (0.043) | 0.089 (0.050) |
| SEMASS | -0.020 (0.009) | 0.070 (0.046) | 0.036 (0.047) | 0.084 (0.057) |
| WCMASS | -0.040 (0.012) | 0.053 (0.035) | 0.017 (0.038) | 0.079 (0.046) |
| NEMASSBOST | -0.030 (0.010) | 0.055 (0.038) | 0.016 (0.041) | 0.082 (0.049) |
| MASS | -0.031 (0.010) | 0.060 (0.039) | 0.023 (0.042) | 0.101 (0.051) |
| TOTAL | -0.029 (0.010) | 0.061 (0.040) | 0.028 (0.043) | 0.088 (0.049) |

### Other paired differences of the RMSSE, all series

|  | mean | s.e. |
| --- | --- | --- |
| C less TBATS | 0.033 | 0.052 |
| C less B | -0.075 | 0.034 |
| D less C | 0.029 | 0.006 |

### MSE: level and shape of a week

|  | level | shape | level, GEF14 | shape, GEF14 | level, New England | shape, New England |
| --- | --- | --- | --- | --- | --- | --- |
| A | 1.341 | 0.567 | 2.386 | 0.884 | 1.236 | 0.535 |
| B | 1.421 | 0.570 | 2.391 | 0.890 | 1.324 | 0.538 |
| C | 1.257 | 0.534 | 2.501 | 0.903 | 1.132 | 0.497 |
| D | 1.358 | 0.539 | 2.534 | 0.920 | 1.241 | 0.501 |
| TBATS | 1.032 | 0.553 | 1.966 | 0.827 | 0.938 | 0.526 |

### MSE by season (origins)

|  | winter (11) | spring (13) | summer (13) | autumn (13) |
| --- | --- | --- | --- | --- |
| A | 1.530 | 1.204 | 3.748 | 1.091 |
| B | 1.708 | 1.271 | 3.830 | 1.113 |
| C | 1.447 | 1.093 | 3.463 | 1.106 |
| D | 1.517 | 1.169 | 3.694 | 1.151 |
| TBATS | 1.363 | 1.153 | 2.529 | 1.260 |

### Scaled RMSE by step

| steps | A | B | C | D | TBATS |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.742 | 0.735 | 0.754 | 0.744 | 0.700 |
| 2 | 1.301 | 1.325 | 1.231 | 1.265 | 1.198 |
| 3 | 1.442 | 1.487 | 1.345 | 1.413 | 1.270 |
| 4 | 1.575 | 1.623 | 1.455 | 1.527 | 1.342 |
| 5 | 1.465 | 1.514 | 1.439 | 1.503 | 1.252 |
| 6 | 1.240 | 1.279 | 1.240 | 1.284 | 1.116 |
| 7 | 1.297 | 1.297 | 1.310 | 1.315 | 1.195 |
| 8 | 1.404 | 1.393 | 1.414 | 1.405 | 1.288 |
| 9 | 1.536 | 1.569 | 1.477 | 1.525 | 1.464 |
| 10 | 1.536 | 1.582 | 1.429 | 1.496 | 1.431 |
| 11 | 1.589 | 1.634 | 1.464 | 1.531 | 1.445 |
| 12 | 1.366 | 1.408 | 1.346 | 1.388 | 1.263 |
| 13 | 1.326 | 1.364 | 1.344 | 1.377 | 1.232 |
| 14 | 1.305 | 1.305 | 1.323 | 1.320 | 1.248 |

### Bias: mean error by step (actual less forecast, scaled)

| steps | A | B | C | D | TBATS |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.096 | 0.087 | 0.076 | 0.068 | -0.039 |
| 2 | 0.119 | 0.131 | 0.089 | 0.084 | 0.128 |
| 3 | 0.135 | 0.159 | 0.101 | 0.100 | -0.020 |
| 4 | 0.097 | 0.123 | 0.071 | 0.076 | 0.097 |
| 5 | 0.018 | 0.033 | -0.002 | 0.004 | -0.105 |
| 6 | -0.011 | -0.011 | -0.023 | -0.023 | -0.111 |
| 7 | -0.018 | -0.018 | -0.007 | -0.007 | -0.070 |
| 8 | 0.092 | 0.082 | 0.090 | 0.081 | -0.084 |
| 9 | 0.108 | 0.119 | 0.102 | 0.100 | 0.108 |
| 10 | 0.081 | 0.106 | 0.080 | 0.082 | -0.105 |
| 11 | 0.035 | 0.060 | 0.036 | 0.044 | 0.028 |
| 12 | -0.072 | -0.059 | -0.073 | -0.066 | -0.219 |
| 13 | -0.104 | -0.105 | -0.105 | -0.103 | -0.217 |
| 14 | -0.090 | -0.091 | -0.072 | -0.071 | -0.160 |

### Terms of arm A: share of fits with each harmonic h of the first clock, and mean numbers of the others

|  | fits | h1 | h2 | h3 | terms with the year |
| --- | --- | --- | --- | --- | --- |
| GEF14 | 50.00 | 1.00 | 0.32 | 0.24 | 0.00 |
| ME | 50.00 | 1.00 | 0.48 | 0.40 | 0.00 |
| NH | 50.00 | 1.00 | 0.52 | 0.44 | 0.00 |
| VT | 50.00 | 1.00 | 0.50 | 0.42 | 0.00 |
| CT | 50.00 | 1.00 | 0.60 | 0.58 | 0.00 |
| RI | 50.00 | 1.00 | 0.48 | 0.40 | 0.00 |
| SEMASS | 50.00 | 1.00 | 0.50 | 0.42 | 0.00 |
| WCMASS | 50.00 | 1.00 | 0.38 | 0.46 | 0.00 |
| NEMASSBOST | 50.00 | 1.00 | 0.54 | 0.40 | 0.00 |
| MASS | 50.00 | 1.00 | 0.46 | 0.40 | 0.00 |
| TOTAL | 50.00 | 1.00 | 0.48 | 0.38 | 0.00 |

### Cost and warps (hourly A: the check refits; its CPU time from the cache)

|  | fits | failed | CPU s, mean | CPU s, median | CPU s, max | terms, mean | share with an extreme warp | of the first clock | smallest alpha |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 550.000 | 0.000 | 0.298 | 0.294 | 0.545 | 1.891 | 0.096 | 0.096 | 0.924 |
| B | 550.000 | 0.000 | 0.295 | 0.265 | 0.867 | 1.956 | 0.095 | 0.095 | 0.913 |
| C | 550.000 | 0.000 | 0.701 | 0.707 | 1.298 | 15.955 | 0.102 | 0.102 | 0.875 |
| D | 550.000 | 0.000 | 0.714 | 0.686 | 1.354 | 16.022 | 0.100 | 0.100 | 0.868 |
| C0 | 550.000 | 0.000 | 0.438 | 0.431 | 0.786 | 3.902 | 0.093 | 0.093 | 0.916 |

### Arm C: singular values s and shares of the interaction, medians over the 50 origins

|  | s1 | s2 | s3 | s4 | coefficients, first | coefficients, second | varying | first | second | total first | mean profile | curve ~ mean profile |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 5211.553 | 610.768 | 254.703 | 37.558 | 0.956 | 0.041 | 0.770 | 0.748 | 0.225 | 0.730 | 0.319 | 0.591 |
| ME | 10346.078 | 2413.686 | 267.970 | 79.936 | 0.990 | 0.007 | 0.110 | 0.785 | 0.138 | 0.965 | 0.680 | 0.909 |
| NH | 25072.714 | 698.412 | 395.764 | 172.490 | 0.974 | 0.023 | 0.087 | 0.867 | 0.093 | 0.968 | 0.655 | 0.868 |
| VT | 610.128 | 254.152 | 81.048 | 40.930 | 0.920 | 0.065 | 0.098 | 0.878 | 0.089 | 0.956 | 0.512 | 0.765 |
| CT | 27108.522 | 1822.964 | 1386.620 | 366.830 | 0.990 | 0.009 | 0.100 | 0.909 | 0.057 | 0.964 | 0.632 | 0.829 |
| RI | 13165.235 | 401.782 | 292.637 | 103.028 | 0.992 | 0.007 | 0.105 | 0.908 | 0.057 | 0.964 | 0.695 | 0.861 |
| SEMASS | 20724.774 | 740.954 | 632.562 | 138.701 | 0.985 | 0.013 | 0.143 | 0.919 | 0.050 | 0.948 | 0.664 | 0.843 |
| WCMASS | 18099.376 | 762.593 | 435.763 | 233.382 | 0.994 | 0.005 | 0.079 | 0.888 | 0.070 | 0.968 | 0.625 | 0.821 |
| NEMASSBOST | 88334.372 | 2017.540 | 801.408 | 477.689 | 0.989 | 0.009 | 0.110 | 0.928 | 0.041 | 0.962 | 0.687 | 0.852 |
| MASS | 131538.353 | 3060.432 | 1969.565 | 911.973 | 0.991 | 0.007 | 0.106 | 0.918 | 0.049 | 0.961 | 0.669 | 0.842 |
| TOTAL | 270450.457 | 9021.620 | 4968.062 | 1848.509 | 0.989 | 0.010 | 0.099 | 0.923 | 0.054 | 0.964 | 0.668 | 0.841 |
| median of all | 17706.653 | 1174.590 | 473.554 | 184.001 | 0.985 | 0.012 | 0.120 | 0.901 | 0.064 | 0.961 | 0.645 | 0.840 |
| 10% of all | 833.640 | 268.850 | 97.523 | 38.036 | 0.797 | 0.001 | 0.083 | 0.779 | 0.033 | 0.923 | 0.506 | 0.763 |
| 90% of all | 163750.720 | 16988.101 | 4633.851 | 1266.505 | 0.999 | 0.182 | 0.223 | 0.955 | 0.168 | 0.971 | 0.725 | 0.895 |

### Arm D: singular values s and shares of the interaction, medians over the 50 origins

|  | s1 | s2 | s3 | s4 | coefficients, first | coefficients, second | varying | first | second | total first | mean profile | curve ~ mean profile |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 1.282 | 0.174 | 0.068 | 0.010 | 0.953 | 0.043 | 0.773 | 0.691 | 0.251 | 0.650 | 0.292 | 0.517 |
| ME | 0.487 | 0.087 | 0.008 | 0.002 | 0.991 | 0.009 | 0.099 | 0.768 | 0.156 | 0.966 | 0.635 | 0.906 |
| NH | 0.990 | 0.029 | 0.012 | 0.003 | 0.989 | 0.009 | 0.071 | 0.828 | 0.146 | 0.972 | 0.634 | 0.884 |
| VT | 0.082 | 0.018 | 0.007 | 0.002 | 0.940 | 0.050 | 0.101 | 0.869 | 0.111 | 0.959 | 0.547 | 0.794 |
| CT | 0.531 | 0.026 | 0.017 | 0.003 | 0.991 | 0.007 | 0.078 | 0.844 | 0.117 | 0.967 | 0.584 | 0.811 |
| RI | 0.724 | 0.018 | 0.012 | 0.006 | 0.988 | 0.011 | 0.066 | 0.834 | 0.120 | 0.968 | 0.585 | 0.811 |
| SEMASS | 0.636 | 0.020 | 0.014 | 0.004 | 0.993 | 0.006 | 0.096 | 0.847 | 0.110 | 0.951 | 0.556 | 0.787 |
| WCMASS | 0.508 | 0.024 | 0.010 | 0.004 | 0.993 | 0.006 | 0.066 | 0.826 | 0.141 | 0.972 | 0.616 | 0.832 |
| NEMASSBOST | 1.416 | 0.045 | 0.011 | 0.005 | 0.993 | 0.005 | 0.078 | 0.899 | 0.082 | 0.966 | 0.627 | 0.820 |
| MASS | 0.987 | 0.038 | 0.019 | 0.006 | 0.989 | 0.009 | 0.076 | 0.862 | 0.111 | 0.964 | 0.613 | 0.809 |
| TOTAL | 0.883 | 0.028 | 0.016 | 0.004 | 0.988 | 0.010 | 0.074 | 0.871 | 0.111 | 0.967 | 0.611 | 0.820 |
| median of all | 0.644 | 0.026 | 0.012 | 0.004 | 0.989 | 0.010 | 0.096 | 0.856 | 0.117 | 0.965 | 0.595 | 0.821 |
| 10% of all | 0.031 | 0.013 | 0.006 | 0.002 | 0.787 | 0.001 | 0.065 | 0.723 | 0.061 | 0.930 | 0.461 | 0.709 |
| 90% of all | 1.802 | 0.288 | 0.066 | 0.009 | 0.999 | 0.170 | 0.161 | 0.927 | 0.224 | 0.975 | 0.679 | 0.898 |

## Amplitude and level in the data (hourly, Monday to Friday, all exploration data, no model)

### Log amplitude on log daily mean

|  | slope, months | R2 | R2 with slope 1 | slope, days | R2, days | s.d. of log amplitude | the same of log y | months |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 1.554 | 0.718 | 0.627 | 1.439 | 0.581 | 0.349 | 0.229 | 72.000 |
| ME | 0.798 | 0.155 | 0.145 | 0.889 | 0.163 | 0.114 | 0.113 | 36.000 |
| NH | 0.971 | 0.292 | 0.292 | 1.141 | 0.356 | 0.140 | 0.123 | 36.000 |
| VT | 0.503 | 0.168 | 0.004 | 0.679 | 0.158 | 0.092 | 0.099 | 36.000 |
| CT | 1.075 | 0.293 | 0.292 | 1.206 | 0.352 | 0.199 | 0.174 | 36.000 |
| RI | 1.323 | 0.539 | 0.507 | 1.396 | 0.515 | 0.189 | 0.136 | 36.000 |
| SEMASS | 1.451 | 0.636 | 0.575 | 1.498 | 0.581 | 0.204 | 0.139 | 36.000 |
| WCMASS | 0.875 | 0.250 | 0.245 | 1.142 | 0.321 | 0.152 | 0.137 | 36.000 |
| NEMASSBOST | 0.997 | 0.293 | 0.293 | 1.184 | 0.356 | 0.166 | 0.142 | 36.000 |
| MASS | 1.134 | 0.387 | 0.381 | 1.283 | 0.417 | 0.171 | 0.139 | 36.000 |
| TOTAL | 1.093 | 0.336 | 0.333 | 1.232 | 0.379 | 0.167 | 0.142 | 36.000 |
| mean | 1.070 | 0.370 | 0.336 | 1.190 | 0.380 | 0.177 | 0.143 | 39.273 |

### Mean of hours 13-19 over the mean of the day, less 1

|  | winter | spring | summer | autumn |
| --- | --- | --- | --- | --- |
| GEF14 | -0.046 | 0.049 | 0.283 | 0.122 |
| ME | 0.098 | 0.077 | 0.123 | 0.108 |
| NH | 0.120 | 0.106 | 0.172 | 0.144 |
| VT | 0.093 | 0.071 | 0.114 | 0.106 |
| CT | 0.108 | 0.103 | 0.195 | 0.147 |
| RI | 0.118 | 0.104 | 0.180 | 0.145 |
| SEMASS | 0.126 | 0.100 | 0.189 | 0.150 |
| WCMASS | 0.104 | 0.092 | 0.162 | 0.129 |
| NEMASSBOST | 0.106 | 0.104 | 0.162 | 0.139 |
| MASS | 0.111 | 0.099 | 0.170 | 0.139 |
| TOTAL | 0.109 | 0.098 | 0.170 | 0.137 |
| mean | 0.095 | 0.091 | 0.175 | 0.133 |

### How the mean profile of a month varies

|  | varying | first | second | total first | mean profile | curve ~ mean profile | curve at 13-19 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, y | 0.564 | 0.977 | 0.015 | 0.803 | 0.378 | 0.619 | 0.450 |
| GEF14, log y | 0.480 | 0.961 | 0.020 | 0.766 | 0.305 | 0.557 | 0.435 |
| ME, y | 0.048 | 0.778 | 0.167 | 0.965 | 0.276 | 0.563 | 0.328 |
| ME, log y | 0.040 | 0.769 | 0.129 | 0.972 | 0.306 | 0.588 | 0.306 |
| NH, y | 0.058 | 0.846 | 0.122 | 0.963 | 0.360 | 0.641 | 0.428 |
| NH, log y | 0.042 | 0.797 | 0.114 | 0.973 | 0.344 | 0.620 | 0.397 |
| VT, y | 0.039 | 0.608 | 0.221 | 0.970 | 0.232 | 0.522 | 0.385 |
| VT, log y | 0.034 | 0.598 | 0.178 | 0.976 | 0.294 | 0.595 | 0.362 |
| CT, y | 0.096 | 0.913 | 0.066 | 0.951 | 0.465 | 0.710 | 0.466 |
| CT, log y | 0.066 | 0.854 | 0.084 | 0.963 | 0.427 | 0.683 | 0.430 |
| RI, y | 0.083 | 0.884 | 0.090 | 0.959 | 0.495 | 0.742 | 0.474 |
| RI, log y | 0.049 | 0.808 | 0.115 | 0.969 | 0.360 | 0.641 | 0.456 |
| SEMASS, y | 0.097 | 0.884 | 0.086 | 0.952 | 0.484 | 0.732 | 0.426 |
| SEMASS, log y | 0.056 | 0.814 | 0.108 | 0.962 | 0.327 | 0.604 | 0.401 |
| WCMASS, y | 0.070 | 0.866 | 0.100 | 0.956 | 0.364 | 0.637 | 0.450 |
| WCMASS, log y | 0.052 | 0.820 | 0.099 | 0.967 | 0.344 | 0.614 | 0.418 |
| NEMASSBOST, y | 0.062 | 0.900 | 0.074 | 0.968 | 0.480 | 0.725 | 0.462 |
| NEMASSBOST, log y | 0.043 | 0.825 | 0.088 | 0.976 | 0.440 | 0.700 | 0.429 |
| MASS, y | 0.073 | 0.886 | 0.086 | 0.961 | 0.446 | 0.702 | 0.448 |
| MASS, log y | 0.048 | 0.821 | 0.096 | 0.970 | 0.376 | 0.645 | 0.419 |
| TOTAL, y | 0.072 | 0.884 | 0.090 | 0.959 | 0.425 | 0.687 | 0.444 |
| TOTAL, log y | 0.050 | 0.826 | 0.096 | 0.969 | 0.378 | 0.646 | 0.414 |
