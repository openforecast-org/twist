# Where do the errors of TwistTS and TBATS differ?

An analysis of the cached forecasts of `ar_diagnostic.py` on the exploration data; the package is unchanged and the holdout was not read. Script: `experiments/electricity/error_analysis.py`; numbers: `error_analysis.json` (all tables) and `error_analysis.csv` (one row per series and origin).

## Findings

**Hourly: the gap is in the shape of the day, in the afternoon, and largest in GEF14.** The daily pattern of electricity demand changes through the year. TwistTS forecasts nearly the same pattern in every season; TBATS follows it.

* **Where.** The hours 13 to 19 hold 82% of the gap (90% interval 65% to 105%), and are 29% of the hours. One series, GEF14, holds 59% (37% to 102%); the ten New England series together hold the other 41%. The 10% of series and origins with the largest gap hold 83%. No season is free of a gap: spring and summer hold 34% each, autumn 17%, winter 14%. In GEF14 summer is the worst.
* **What kind.** The shape of the day carries all of the gap: 108% (83% to 156%). The daily level carries -8%, which is not distinguishable from zero. Averaged over the year there is almost no bias at any hour, so the gap counts as variance (98%). Within a season it is largely bias: a constant error per series, season and hour makes up 61% of the shape error of TwistTS in GEF14 and 45% in New England.
* **Predictable from recent data: yes, for the shape.** The mean residual shape of the last 4 weeks before the origin has a correlation of 0.81 (GEF14) and 0.66 (New England) with the shape of the forecast error. Two weeks do as well, one week slightly worse. For the level the correlations are 0.50 and 0.30. The single one-step residual one day or one week before says little (0.13 and 0.14).
* **It is a yearly cycle more than a drift.** Residuals from a year before the origin predict the shape of the error as well as those of the last month (0.80 to 0.82 in GEF14, 0.67 to 0.72 in New England). In GEF14 those from half a year before have the opposite sign (-0.76); in New England they are near zero or weakly negative.
* **TBATS departs from TwistTS where these residuals say it should:** the correlation of the difference of the two forecasts with the recent residuals is 0.92 in GEF14 and 0.85 in New England. Subtracting the recent mean residual shape from the errors of TwistTS brings the MSE from 4.70 to 3.57, against 3.66 for TBATS.

**The profile of TwistTS is stale and wrong in amplitude; not mainly too smooth or shifted.**

* On Mondays at 13 to 19 h in GEF14, demand is above its daily mean by 5.7 (summer) and below it by 0.7 (winter), in units of the RMSSE scale. TwistTS forecasts 1.6 to 1.7 in every season; TBATS 5.1 and -0.8.
* Changing only the amplitude, with hindsight, would remove 60% of the shape error in GEF14 and 49% in New England. The best shift in time would remove 4% and 11%.
* 90% (GEF14) and 79% (New England) of the shape error is in the first daily harmonic, which the model has. TwistTS does use few harmonics (2.7 daily ones on average in GEF14), but over the whole window its mean residual path is small: a mean square of 0.36 against an MSE of 11.7 in GEF14, 0.14 against 3.1 in New England. It fits the average pattern of two years well, and that pattern is wrong for most of the year.

**Daily: a different and weaker story.** The gap (0.32 in MSE, two standard errors) is in the weekly level, not in the weekday shape (4%). Summer origins hold 98% of it, and three of the 50 origins (5 July, 26 July and 9 August 2015 in New England) hold 65%. By weekday it is largest from Tuesday to Thursday. Recent residuals predict the errors poorly (0.23), and subtracting them does not help. There is no stale-profile problem to find here; the origins are too few to say more than "some summer weeks".

## What this points to

The guess that the daily profile is fixed over the window while the seasonal states of TBATS move is supported for hourly data, with one refinement: what the fixed profile misses is mostly a regular yearly change in the daily pattern, above all in the size of the afternoon rise, and not a random drift. The findings point to a daily pattern that can change with the time of year or that weights recent weeks more. They do not say which of the two would forecast better, and neither was tested. An AR correction could not find this, because it dies out before the afternoon.

## Definitions

* **Errors** are actual less forecast, over the RMSSE scale. **The gap** is the difference in mean squared error, which adds up over cells; the mean RMSSE does not. In RMSSE the hourly gap is 0.299 on the 22 origins (0.395 on the first 8).
* **Level and shape:** the mean error of a day (daily data: of a week), and the error less that mean.
* **Recent residuals:** the errors the fitted model would have made from earlier midnights, with the parameters of the whole window, on the same weekdays. They are known at the origin. For daily data the most recent path starts two weeks back.
* **Bias** is per series and step over the origins, corrected for chance.

## Limits

* **TBATS at more origins.** `ar_diagnostic.py` had 8 hourly origins. Every 7th origin from the 3rd and from the 6th was added by the same rule before looking at any result of them: 14 origins, 154 fits, 53 minutes on 13 cores. The numbers above use all 22 (242 series and origins). What concerns TwistTS alone uses 50 (550).
* **The first 8 origins overstate the gap.** On the 14 new ones it is 0.72 (standard error 0.38) against 1.59, and in New England 0.16 (0.41), which is not distinguishable from zero. The location holds on the new origins: hours 13 to 19 have 79% of the gap. In New England TBATS is better in shape at the new origins too, but loses most of that in the level.
* **All origins are Sundays at midnight.** The 48 hours are always a Sunday and a Monday, so the day of the week cannot be told from the day of the forecast. Residuals suggest that the stale shape is there on all weekdays (table below), but no forecasts of other weekdays were compared.
* **Few independent cases.** The New England series are strongly dependent and include two totals, so there are about two independent series, each over one year of origins (2010 and 2015). Whether the yearly cycle repeats beyond that is seen only through the two-year windows.
* **Holidays.** Some origins fall on holiday weekends; neither method knows about them, and they were not removed.
* The amplitude and shift figures use the actual values and show the kind of error, not an achievable gain.

<!-- tables below are written by error_analysis.py evaluate -->

## Hourly data, 48 steps ahead: 11 series x 22 origins with TBATS, 50 for TwistTS alone

### Summary: size of the gap, level against shape, bias against variance

|  | all | GEF14 | New England (10) | 8 origins of ar_diagnostic | 14 new origins | GEF14, new | New England, new |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RMSSE TwistTS | 1.833 | 3.295 | 1.687 | 2.052 | 1.708 | 3.268 | 1.552 |
| RMSSE TBATS | 1.534 | 2.221 | 1.465 | 1.657 | 1.463 | 2.219 | 1.388 |
| MSE TwistTS | 4.696 | 12.866 | 3.879 | 6.289 | 3.785 | 12.398 | 2.924 |
| MSE TBATS | 3.659 | 6.134 | 3.412 | 4.696 | 3.067 | 6.102 | 2.763 |
| gap | 1.037 | 6.732 | 0.467 | 1.593 | 0.719 | 6.296 | 0.161 |
| gap, s.e. | 0.290 | 1.737 | 0.295 | 0.403 | 0.376 | 2.316 | 0.411 |
| shape TwistTS | 2.038 | 7.490 | 1.493 | 2.508 | 1.770 | 7.694 | 1.177 |
| shape TBATS | 0.923 | 2.077 | 0.808 | 1.104 | 0.820 | 2.037 | 0.698 |
| gap in shape | 1.115 | 5.413 | 0.685 | 1.404 | 0.950 | 5.657 | 0.479 |
| gap in shape, s.e. | 0.264 | 1.138 | 0.247 | 0.549 | 0.281 | 1.470 | 0.275 |
| gap in level | -0.078 | 1.319 | -0.218 | 0.189 | -0.231 | 0.639 | -0.318 |
| gap in level, s.e. | 0.180 | 0.980 | 0.207 | 0.182 | 0.260 | 1.302 | 0.276 |
| share of gap: shape | 1.076 | 0.804 | 1.467 | 0.881 | 1.322 | 0.899 | 2.979 |
| bias^2 TwistTS | -0.063 | -0.382 | -0.031 | -0.563 | -0.070 | -0.458 | -0.031 |
| bias^2 TBATS | -0.088 | 0.035 | -0.100 | -0.373 | -0.081 | 0.411 | -0.131 |
| share of gap: bias^2 | 0.024 | -0.062 | 0.148 | -0.119 | 0.016 | -0.138 | 0.617 |

### By series

|  | TwistTS | TBATS | gap | share of cells | share of gap |
| --- | --- | --- | --- | --- | --- |
| GEF14 | 12.866 | 6.134 | 6.732 | 0.091 | 0.590 |
| ME | 1.583 | 1.351 | 0.233 | 0.091 | 0.020 |
| NH | 3.323 | 3.182 | 0.141 | 0.091 | 0.012 |
| VT | 2.047 | 1.635 | 0.412 | 0.091 | 0.036 |
| CT | 4.538 | 3.610 | 0.928 | 0.091 | 0.081 |
| RI | 4.753 | 4.145 | 0.607 | 0.091 | 0.053 |
| SEMASS | 4.775 | 3.601 | 1.174 | 0.091 | 0.103 |
| WCMASS | 3.778 | 3.600 | 0.179 | 0.091 | 0.016 |
| NEMASSBOST | 5.854 | 5.108 | 0.746 | 0.091 | 0.065 |
| MASS | 4.481 | 4.380 | 0.101 | 0.091 | 0.009 |
| TOTAL | 3.657 | 3.505 | 0.152 | 0.091 | 0.013 |

### By day (the forecast day and the day of the week are the same thing here)

|  | TwistTS | TBATS | gap | share of cells | share of gap |
| --- | --- | --- | --- | --- | --- |
| Sunday | 2.880 | 1.985 | 0.894 | 0.500 | 0.431 |
| Monday | 6.512 | 5.333 | 1.179 | 0.500 | 0.569 |

### By day and part of the day

|  | TwistTS | TBATS | gap | share of cells | share of gap |
| --- | --- | --- | --- | --- | --- |
| Sunday 00-03 h | 0.337 | 0.162 | 0.175 | 0.083 | 0.014 |
| Sunday 04-07 h | 1.847 | 0.760 | 1.086 | 0.083 | 0.087 |
| Sunday 08-11 h | 1.358 | 1.097 | 0.261 | 0.083 | 0.021 |
| Sunday 12-15 h | 4.940 | 2.469 | 2.471 | 0.083 | 0.199 |
| Sunday 16-19 h | 5.489 | 3.853 | 1.636 | 0.083 | 0.131 |
| Sunday 20-23 h | 3.306 | 3.570 | -0.264 | 0.083 | -0.021 |
| Monday 00-03 h | 2.074 | 2.489 | -0.415 | 0.083 | -0.033 |
| Monday 04-07 h | 2.945 | 2.915 | 0.030 | 0.083 | 0.002 |
| Monday 08-11 h | 4.925 | 4.769 | 0.156 | 0.083 | 0.013 |
| Monday 12-15 h | 11.872 | 7.604 | 4.268 | 0.083 | 0.343 |
| Monday 16-19 h | 11.194 | 8.365 | 2.829 | 0.083 | 0.227 |
| Monday 20-23 h | 6.064 | 5.856 | 0.208 | 0.083 | 0.017 |

### Share of the gap by hour of the day

| hour | all | GEF14 | New England |
| --- | --- | --- | --- |
| 0 | -0.007 | -0.010 | -0.002 |
| 1 | -0.007 | -0.011 | -0.000 |
| 2 | -0.005 | -0.010 | 0.001 |
| 3 | -0.000 | -0.004 | 0.006 |
| 4 | 0.010 | 0.002 | 0.021 |
| 5 | 0.021 | 0.004 | 0.046 |
| 6 | 0.037 | 0.007 | 0.079 |
| 7 | 0.022 | -0.000 | 0.053 |
| 8 | -0.003 | -0.007 | 0.003 |
| 9 | -0.009 | -0.001 | -0.021 |
| 10 | 0.007 | 0.019 | -0.010 |
| 11 | 0.039 | 0.051 | 0.021 |
| 12 | 0.079 | 0.087 | 0.067 |
| 13 | 0.121 | 0.119 | 0.125 |
| 14 | 0.160 | 0.147 | 0.180 |
| 15 | 0.181 | 0.166 | 0.204 |
| 16 | 0.165 | 0.163 | 0.167 |
| 17 | 0.125 | 0.126 | 0.122 |
| 18 | 0.059 | 0.079 | 0.030 |
| 19 | 0.011 | 0.039 | -0.031 |
| 20 | -0.003 | 0.022 | -0.038 |
| 21 | 0.003 | 0.013 | -0.012 |
| 22 | -0.000 | 0.003 | -0.005 |
| 23 | -0.005 | -0.003 | -0.007 |

### By forecast step

| step | TwistTS | TBATS | gap | share of cells | share of gap |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.067 | 0.017 | 0.050 | 0.021 | 0.001 |
| 2 | 0.220 | 0.071 | 0.149 | 0.021 | 0.003 |
| 3 | 0.387 | 0.175 | 0.212 | 0.021 | 0.004 |
| 4 | 0.675 | 0.387 | 0.288 | 0.021 | 0.006 |
| 5 | 1.093 | 0.562 | 0.531 | 0.021 | 0.011 |
| 6 | 1.461 | 0.531 | 0.930 | 0.021 | 0.019 |
| 7 | 2.393 | 0.907 | 1.486 | 0.021 | 0.030 |
| 8 | 2.440 | 1.041 | 1.399 | 0.021 | 0.028 |
| 9 | 1.292 | 0.690 | 0.603 | 0.021 | 0.012 |
| 10 | 0.777 | 0.878 | -0.100 | 0.021 | -0.002 |
| 11 | 1.178 | 1.208 | -0.030 | 0.021 | -0.001 |
| 12 | 2.185 | 1.613 | 0.573 | 0.021 | 0.012 |
| 13 | 3.357 | 1.981 | 1.376 | 0.021 | 0.028 |
| 14 | 4.532 | 2.336 | 2.196 | 0.021 | 0.044 |
| 15 | 5.552 | 2.628 | 2.924 | 0.021 | 0.059 |
| 16 | 6.319 | 2.932 | 3.387 | 0.021 | 0.068 |
| 17 | 6.763 | 3.511 | 3.251 | 0.021 | 0.065 |
| 18 | 6.481 | 3.988 | 2.493 | 0.021 | 0.050 |
| 19 | 5.003 | 4.041 | 0.961 | 0.021 | 0.019 |
| 20 | 3.708 | 3.871 | -0.163 | 0.021 | -0.003 |
| 21 | 3.553 | 3.960 | -0.407 | 0.021 | -0.008 |
| 22 | 3.760 | 3.918 | -0.157 | 0.021 | -0.003 |
| 23 | 3.228 | 3.435 | -0.207 | 0.021 | -0.004 |
| 24 | 2.684 | 2.969 | -0.285 | 0.021 | -0.006 |
| 25 | 2.261 | 2.648 | -0.386 | 0.021 | -0.008 |
| 26 | 2.043 | 2.532 | -0.489 | 0.021 | -0.010 |
| 27 | 1.953 | 2.438 | -0.485 | 0.021 | -0.010 |
| 28 | 2.038 | 2.336 | -0.298 | 0.021 | -0.006 |
| 29 | 2.324 | 2.371 | -0.047 | 0.021 | -0.001 |
| 30 | 2.684 | 2.552 | 0.132 | 0.021 | 0.003 |
| 31 | 3.501 | 3.151 | 0.350 | 0.021 | 0.007 |
| 32 | 3.272 | 3.588 | -0.316 | 0.021 | -0.006 |
| 33 | 3.039 | 3.785 | -0.746 | 0.021 | -0.015 |
| 34 | 3.948 | 4.317 | -0.369 | 0.021 | -0.007 |
| 35 | 5.463 | 5.075 | 0.388 | 0.021 | 0.008 |
| 36 | 7.249 | 5.897 | 1.352 | 0.021 | 0.027 |
| 37 | 9.204 | 6.659 | 2.545 | 0.021 | 0.051 |
| 38 | 11.148 | 7.317 | 3.831 | 0.021 | 0.077 |
| 39 | 13.022 | 7.963 | 5.059 | 0.021 | 0.102 |
| 40 | 14.114 | 8.479 | 5.635 | 0.021 | 0.113 |
| 41 | 13.840 | 8.897 | 4.942 | 0.021 | 0.099 |
| 42 | 12.685 | 8.973 | 3.712 | 0.021 | 0.075 |
| 43 | 10.260 | 8.294 | 1.966 | 0.021 | 0.040 |
| 44 | 7.990 | 7.296 | 0.694 | 0.021 | 0.014 |
| 45 | 7.384 | 7.113 | 0.272 | 0.021 | 0.005 |
| 46 | 6.925 | 6.616 | 0.309 | 0.021 | 0.006 |
| 47 | 5.548 | 5.356 | 0.192 | 0.021 | 0.004 |
| 48 | 4.400 | 4.341 | 0.060 | 0.021 | 0.001 |

### By season of the origin

|  | TwistTS | TBATS | gap | share of cells | share of gap |
| --- | --- | --- | --- | --- | --- |
| winter | 3.141 | 2.497 | 0.644 | 0.227 | 0.141 |
| spring | 3.969 | 2.672 | 1.297 | 0.273 | 0.341 |
| summer | 8.880 | 7.295 | 1.585 | 0.227 | 0.347 |
| autumn | 3.232 | 2.585 | 0.646 | 0.273 | 0.170 |

### By season, New England

|  | TwistTS | TBATS | gap | share of cells | share of gap |
| --- | --- | --- | --- | --- | --- |
| winter | 1.679 | 1.609 | 0.069 | 0.227 | 0.034 |
| spring | 3.142 | 2.208 | 0.934 | 0.273 | 0.545 |
| summer | 8.133 | 7.683 | 0.450 | 0.227 | 0.219 |
| autumn | 2.905 | 2.559 | 0.346 | 0.273 | 0.202 |

### By season, GEF14

|  | TwistTS | TBATS | gap | share of cells | share of gap |
| --- | --- | --- | --- | --- | --- |
| winter | 17.769 | 11.374 | 6.395 | 0.227 | 0.216 |
| spring | 12.245 | 7.312 | 4.933 | 0.273 | 0.200 |
| summer | 16.348 | 3.418 | 12.930 | 0.227 | 0.437 |
| autumn | 6.499 | 2.853 | 3.646 | 0.273 | 0.148 |

### By origin

|  | New England date | GEF14 date | TwistTS | TBATS | gap | share of cells | share of gap | gap, New England | gap, GEF14 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e01 | 2015-01-04 | 2010-01-03 | 2.994 | 1.585 | 1.409 | 0.045 | 0.062 | 0.591 | 9.596 |
| e03 | 2015-01-18 | 2010-01-17 | 4.404 | 6.087 | -1.683 | 0.045 | -0.074 | -0.768 | -10.836 |
| e06 | 2015-02-08 | 2010-02-07 | 2.936 | 1.306 | 1.629 | 0.045 | 0.071 | 0.011 | 17.809 |
| e08 | 2015-02-22 | 2010-02-21 | 3.151 | 1.780 | 1.371 | 0.045 | 0.060 | 0.404 | 11.034 |
| e10 | 2015-03-08 | 2010-03-07 | 5.224 | 3.111 | 2.113 | 0.045 | 0.093 | 1.192 | 11.324 |
| e13 | 2015-03-29 | 2010-03-28 | 3.462 | 0.846 | 2.616 | 0.045 | 0.115 | 1.509 | 13.689 |
| e15 | 2015-04-12 | 2010-04-11 | 2.615 | 0.786 | 1.830 | 0.045 | 0.080 | 2.084 | -0.714 |
| e17 | 2015-04-26 | 2010-04-25 | 0.914 | 0.255 | 0.659 | 0.045 | 0.029 | 0.791 | -0.661 |
| e20 | 2015-05-17 | 2010-05-16 | 1.410 | 1.469 | -0.059 | 0.045 | -0.003 | -0.109 | 0.442 |
| e22 | 2015-05-31 | 2010-05-30 | 10.189 | 9.566 | 0.624 | 0.045 | 0.027 | 0.134 | 5.517 |
| e24 | 2015-06-14 | 2010-06-13 | 5.665 | 5.484 | 0.181 | 0.045 | 0.008 | -1.351 | 15.505 |
| e27 | 2015-07-05 | 2010-07-04 | 9.032 | 9.551 | -0.520 | 0.045 | -0.023 | -2.597 | 20.256 |
| e29 | 2015-07-19 | 2010-07-18 | 21.715 | 18.063 | 3.652 | 0.045 | 0.160 | 1.670 | 23.476 |
| e31 | 2015-08-02 | 2010-08-01 | 5.688 | 2.353 | 3.335 | 0.045 | 0.146 | 3.722 | -0.536 |
| e34 | 2015-08-23 | 2010-08-22 | 2.299 | 1.023 | 1.276 | 0.045 | 0.056 | 0.809 | 5.948 |
| e36 | 2015-09-06 | 2010-09-05 | 6.394 | 3.576 | 2.818 | 0.045 | 0.124 | 2.434 | 6.659 |
| e38 | 2015-09-20 | 2010-09-19 | 6.927 | 8.177 | -1.250 | 0.045 | -0.055 | -1.529 | 1.538 |
| e41 | 2015-10-11 | 2010-10-10 | 1.185 | 0.515 | 0.670 | 0.045 | 0.029 | 0.568 | 1.693 |
| e43 | 2015-10-25 | 2010-10-24 | 1.032 | 0.485 | 0.547 | 0.045 | 0.024 | 0.600 | 0.023 |
| e45 | 2015-11-08 | 2010-11-07 | 1.416 | 0.696 | 0.721 | 0.045 | 0.032 | 0.489 | 3.042 |
| e48 | 2015-11-29 | 2010-11-28 | 2.435 | 2.063 | 0.372 | 0.045 | 0.016 | -0.483 | 8.923 |
| e50 | 2015-12-13 | 2010-12-12 | 2.223 | 1.727 | 0.496 | 0.045 | 0.022 | 0.109 | 4.371 |

Of the 242 series x origin cells TwistTS is worse in 68%; the 10% with the largest gap hold 83% of the net gap, the top 25% 115% (the rest includes negative gaps). The mean gap is positive at 18 of 22 origins.

Share of the MSE of TwistTS that is a constant error per series, season and step (all 50 origins, corrected for chance): New England 30% (shape part 45%); GEF14 47% (shape part 61%).

### Mean residual path of the last weeks (same weekdays) against the forecast error, all series, 50 origins

| weeks | corr | corr shape | corr level | slope shape | MSE of the residual path mean | MSE left, all | MSE left, shape |
| --- | --- | --- | --- | --- | --- | --- | --- |
| last 1 | 0.470 | 0.683 | 0.271 | 0.686 | 3.810 | 1.047 | 0.632 |
| last 2 | 0.562 | 0.732 | 0.380 | 0.803 | 2.775 | 0.763 | 0.496 |
| last 4 | 0.546 | 0.718 | 0.347 | 0.839 | 2.218 | 0.745 | 0.504 |
| last 8 | 0.463 | 0.611 | 0.284 | 0.778 | 1.750 | 0.828 | 0.658 |
| last 13 | 0.319 | 0.433 | 0.175 | 0.615 | 1.364 | 0.971 | 0.886 |
| whole window | 0.122 | 0.165 | 0.065 | 0.678 | 0.155 | 0.990 | 0.979 |

### Mean residual path of the last weeks (same weekdays) against the forecast error, GEF14, 50 origins

| weeks | corr | corr shape | corr level | slope shape | MSE of the residual path mean | MSE left, all | MSE left, shape |
| --- | --- | --- | --- | --- | --- | --- | --- |
| last 1 | 0.652 | 0.808 | 0.385 | 0.811 | 11.300 | 0.677 | 0.383 |
| last 2 | 0.694 | 0.818 | 0.455 | 0.860 | 9.354 | 0.552 | 0.349 |
| last 4 | 0.708 | 0.813 | 0.500 | 0.892 | 8.349 | 0.512 | 0.349 |
| last 8 | 0.642 | 0.722 | 0.485 | 0.842 | 7.426 | 0.604 | 0.496 |
| last 13 | 0.514 | 0.556 | 0.436 | 0.699 | 6.458 | 0.777 | 0.748 |
| whole window | 0.065 | 0.076 | 0.043 | 0.460 | 0.359 | 0.990 | 1.002 |

### Mean residual path of the last weeks (same weekdays) against the forecast error, New England, 50 origins

| weeks | corr | corr shape | corr level | slope shape | MSE of the residual path mean | MSE left, all | MSE left, shape |
| --- | --- | --- | --- | --- | --- | --- | --- |
| last 1 | 0.401 | 0.615 | 0.239 | 0.619 | 3.061 | 1.185 | 0.765 |
| last 2 | 0.508 | 0.684 | 0.356 | 0.768 | 2.117 | 0.841 | 0.574 |
| last 4 | 0.476 | 0.663 | 0.299 | 0.805 | 1.605 | 0.831 | 0.586 |
| last 8 | 0.380 | 0.544 | 0.211 | 0.732 | 1.182 | 0.911 | 0.744 |
| last 13 | 0.219 | 0.357 | 0.066 | 0.547 | 0.854 | 1.043 | 0.960 |
| whole window | 0.128 | 0.198 | 0.037 | 0.720 | 0.135 | 0.990 | 0.967 |

### Correlation of the shape of the forecast error with that of the residuals, by their age in weeks, 50 origins

| weeks back | GEF14 | New England |
| --- | --- | --- |
| 1-4 | 0.813 | 0.663 |
| 5-8 | 0.556 | 0.320 |
| 9-12 | 0.227 | -0.023 |
| 13-16 | -0.158 | -0.187 |
| 17-20 | -0.491 | -0.214 |
| 21-24 | -0.693 | -0.144 |
| 25-28 | -0.761 | -0.079 |
| 29-32 | -0.618 | -0.106 |
| 33-36 | -0.363 | -0.163 |
| 37-40 | -0.002 | -0.164 |
| 41-44 | 0.326 | 0.042 |
| 45-48 | 0.646 | 0.383 |
| 49-52 | 0.804 | 0.669 |
| 53-56 | 0.815 | 0.718 |
| 57-60 | 0.551 | 0.436 |
| 61-64 | 0.278 | 0.041 |
| 65-68 | -0.073 | -0.215 |
| 69-72 | -0.418 | -0.237 |
| 73-76 | -0.673 | -0.152 |
| 77-80 | -0.695 | -0.068 |
| 81-84 | -0.632 | -0.082 |
| 85-88 | -0.378 | -0.151 |
| 89-92 | -0.077 | -0.164 |
| 93-96 | 0.350 | 0.006 |
| 97-100 | 0.642 | 0.284 |

### Correlation of the error at an hour of the first day with the residual at that hour before the origin, 50 origins

|  | 1 day | 1 week |
| --- | --- | --- |
| one-step residual | 0.133 | 0.141 |
| residual since midnight | 0.463 | 0.568 |
| its shape | 0.686 | 0.676 |

### Is it only Sunday and Monday? Mean square of the mean residual shape of the last 4 weeks before the origin, by weekday, 50 origins

| day | GEF14 | New England |
| --- | --- | --- |
| Sun | 6.022 | 0.710 |
| Mon | 5.908 | 1.113 |
| Tue | 4.571 | 1.148 |
| Wed | 4.415 | 1.211 |
| Thu | 5.425 | 0.742 |
| Fri | 4.242 | 0.712 |
| Sat | 4.552 | 0.524 |

### Does TBATS depart from TwistTS where the recent residuals say so? (last 4 weeks; origins with TBATS)

The adjusted columns measure how much of the gap the recent residuals account for; they are not a proposed method.

|  | corr(TBATS - TwistTS, recent residual), shape | MSE TwistTS | less recent residual, shape only | less recent residual | MSE TBATS |
| --- | --- | --- | --- | --- | --- |
| all | 0.880 | 4.696 | 3.574 | 3.026 | 3.659 |
| GEF14 | 0.922 | 12.866 | 7.710 | 5.512 | 6.134 |
| New England | 0.851 | 3.879 | 3.161 | 2.777 | 3.412 |

### Root mean square distance between within-day profiles

|  | GEF14 | New England |
| --- | --- | --- |
| TwistTS - last 4 weeks | 2.432 | 0.936 |
| TBATS - last 4 weeks | 0.940 | 0.493 |
| actual - last 4 weeks | 1.528 | 0.880 |
| TwistTS - actual | 2.737 | 1.222 |
| TBATS - actual | 1.441 | 0.899 |

### Monday profile less its daily mean, GEF14, by season of the origin (origins)

|  | TwistTS | TBATS | last 4 weeks | actual |
| --- | --- | --- | --- | --- |
| winter (5), 03-06 h | -2.187 | 0.361 | 1.294 | 0.570 |
| winter (5), 07-10 h | 0.275 | 1.409 | 1.610 | 1.561 |
| winter (5), 13-19 h | 1.641 | -0.824 | -1.272 | -0.678 |
| spring (6), 03-06 h | -2.115 | -1.407 | -0.643 | -1.808 |
| spring (6), 07-10 h | 0.165 | 1.053 | 0.666 | 0.333 |
| spring (6), 13-19 h | 1.616 | 0.754 | 0.340 | 1.237 |
| summer (5), 03-06 h | -1.829 | -6.096 | -6.054 | -6.501 |
| summer (5), 07-10 h | -0.196 | -1.808 | -1.850 | -2.067 |
| summer (5), 13-19 h | 1.674 | 5.127 | 5.072 | 5.676 |
| autumn (6), 03-06 h | -2.061 | -2.803 | -2.972 | -1.615 |
| autumn (6), 07-10 h | -0.083 | -0.409 | -0.492 | -0.101 |
| autumn (6), 13-19 h | 1.641 | 2.367 | 2.844 | 1.880 |

### Monday profile less its daily mean, New England, by season of the origin (origins)

|  | TwistTS | TBATS | last 4 weeks | actual |
| --- | --- | --- | --- | --- |
| winter (5), 03-06 h | -3.885 | -3.371 | -3.259 | -3.705 |
| winter (5), 07-10 h | 1.185 | 1.384 | 1.331 | 1.101 |
| winter (5), 13-19 h | 2.916 | 2.684 | 2.700 | 2.912 |
| spring (6), 03-06 h | -3.885 | -3.064 | -2.879 | -2.786 |
| spring (6), 07-10 h | 1.224 | 1.753 | 1.673 | 1.824 |
| spring (6), 13-19 h | 2.903 | 1.990 | 1.923 | 1.801 |
| summer (5), 03-06 h | -3.788 | -5.164 | -5.134 | -5.670 |
| summer (5), 07-10 h | 1.151 | 0.792 | 0.698 | 0.650 |
| summer (5), 13-19 h | 2.871 | 3.825 | 3.803 | 4.315 |
| autumn (6), 03-06 h | -3.918 | -3.894 | -3.996 | -3.596 |
| autumn (6), 07-10 h | 1.110 | 0.957 | 0.894 | 0.680 |
| autumn (6), 13-19 h | 2.972 | 3.079 | 3.204 | 2.984 |

### Kind of fault: MSE of the within-day shape left after the best amplitude or shift, with hindsight

|  | as forecast | best amplitude | best shift | both | amplitude 10% | amplitude 90% | mean |shift|, hours |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TwistTS, GEF14 | 7.490 | 2.968 | 7.214 | 2.508 | -0.474 | 2.739 | 0.670 |
| TBATS, GEF14 | 2.077 | 1.412 | 1.883 | 1.196 | 0.552 | 1.359 | 0.420 |
| TwistTS, New England | 1.493 | 0.766 | 1.323 | 0.558 | 0.691 | 1.432 | 0.368 |
| TBATS, New England | 0.808 | 0.383 | 0.687 | 0.260 | 0.738 | 1.255 | 0.259 |

### MSE of the within-day shape by daily harmonic

| harmonic | TwistTS, GEF14 | TBATS, GEF14 | TwistTS, New England | TBATS, New England |
| --- | --- | --- | --- | --- |
| 1 | 6.742 | 1.564 | 1.176 | 0.622 |
| 2 | 0.485 | 0.302 | 0.165 | 0.080 |
| 3 | 0.091 | 0.074 | 0.062 | 0.052 |
| 4 | 0.079 | 0.048 | 0.046 | 0.020 |
| 5 | 0.029 | 0.026 | 0.017 | 0.011 |
| 6 | 0.023 | 0.022 | 0.009 | 0.007 |
| 7 | 0.011 | 0.010 | 0.006 | 0.004 |
| 8 | 0.009 | 0.009 | 0.003 | 0.003 |
| 9 | 0.008 | 0.008 | 0.003 | 0.003 |
| 10 | 0.006 | 0.006 | 0.002 | 0.002 |
| 11 | 0.006 | 0.006 | 0.002 | 0.002 |
| 12 | 0.003 | 0.004 | 0.001 | 0.001 |

### Harmonics chosen by TwistTS, 50 origins

|  | daily, mean | daily, range | weekly, mean | cross, mean |
| --- | --- | --- | --- | --- |
| GEF14 | 2.660 | 1-6 | 1.260 | 0.540 |
| ME | 4.540 | 3-11 | 1.820 | 3.060 |
| NH | 4.340 | 1-8 | 1.660 | 3.020 |
| VT | 3.460 | 2-11 | 1.320 | 3.080 |
| CT | 3.080 | 1-5 | 1.200 | 2.420 |
| RI | 3.300 | 1-8 | 1.540 | 3.360 |
| SEMASS | 2.740 | 1-5 | 1.200 | 2.400 |
| WCMASS | 3.720 | 2-9 | 1.640 | 3.380 |
| NEMASSBOST | 2.380 | 2-8 | 1.920 | 3.340 |
| MASS | 3.700 | 2-9 | 1.660 | 3.680 |
| TOTAL | 3.320 | 2-5 | 1.580 | 2.940 |

Shares of the gap with 90% intervals (origins resampled): GEF14 59% (37% to 102%); shape 108% (83% to 156%); steps 13-19 and 36-43 92% (71% to 122%); steps 13-19 and 36-43, new origins 93%; hours 13-19 of both days 82% (65% to 105%); hours 13-19 of both days, new origins 79%; Monday 57% (39% to 68%); Monday, new origins 49%.

## Daily data, 14 steps ahead: 11 series x 50 origins with TBATS, 50 for TwistTS alone

### Summary: size of the gap, level against shape, bias against variance

|  | all | GEF14 | New England (10) |
| --- | --- | --- | --- |
| RMSSE TwistTS | 1.198 | 1.602 | 1.157 |
| RMSSE TBATS | 1.116 | 1.496 | 1.078 |
| MSE TwistTS | 1.908 | 3.269 | 1.772 |
| MSE TBATS | 1.585 | 2.793 | 1.464 |
| gap | 0.323 | 0.477 | 0.308 |
| gap, s.e. | 0.152 | 0.357 | 0.158 |
| shape TwistTS | 0.567 | 0.884 | 0.535 |
| shape TBATS | 0.553 | 0.827 | 0.526 |
| gap in shape | 0.014 | 0.057 | 0.010 |
| gap in shape, s.e. | 0.009 | 0.023 | 0.010 |
| gap in level | 0.309 | 0.420 | 0.298 |
| gap in level, s.e. | 0.147 | 0.342 | 0.154 |
| share of gap: shape | 0.043 | 0.119 | 0.031 |
| bias^2 TwistTS | -0.028 | -0.060 | -0.024 |
| bias^2 TBATS | -0.012 | -0.040 | -0.010 |
| share of gap: bias^2 | -0.047 | -0.041 | -0.048 |

### By series

|  | TwistTS | TBATS | gap | share of cells | share of gap |
| --- | --- | --- | --- | --- | --- |
| GEF14 | 3.269 | 2.793 | 0.477 | 0.091 | 0.134 |
| ME | 1.588 | 1.402 | 0.185 | 0.091 | 0.052 |
| NH | 1.573 | 1.279 | 0.294 | 0.091 | 0.083 |
| VT | 1.355 | 1.165 | 0.191 | 0.091 | 0.054 |
| CT | 1.796 | 1.544 | 0.252 | 0.091 | 0.071 |
| RI | 1.998 | 1.627 | 0.371 | 0.091 | 0.104 |
| SEMASS | 2.398 | 1.955 | 0.443 | 0.091 | 0.125 |
| WCMASS | 1.528 | 1.276 | 0.252 | 0.091 | 0.071 |
| NEMASSBOST | 1.832 | 1.457 | 0.375 | 0.091 | 0.105 |
| MASS | 1.864 | 1.469 | 0.396 | 0.091 | 0.111 |
| TOTAL | 1.786 | 1.466 | 0.320 | 0.091 | 0.090 |

### By forecast step (the first is a Sunday)

| step | TwistTS | TBATS | gap | share of cells | share of gap |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.551 | 0.490 | 0.060 | 0.071 | 0.013 |
| 2 | 1.692 | 1.435 | 0.257 | 0.071 | 0.057 |
| 3 | 2.080 | 1.612 | 0.468 | 0.071 | 0.104 |
| 4 | 2.480 | 1.800 | 0.679 | 0.071 | 0.150 |
| 5 | 2.146 | 1.569 | 0.577 | 0.071 | 0.128 |
| 6 | 1.539 | 1.246 | 0.292 | 0.071 | 0.065 |
| 7 | 1.683 | 1.429 | 0.254 | 0.071 | 0.056 |
| 8 | 1.970 | 1.659 | 0.311 | 0.071 | 0.069 |
| 9 | 2.359 | 2.143 | 0.216 | 0.071 | 0.048 |
| 10 | 2.359 | 2.048 | 0.311 | 0.071 | 0.069 |
| 11 | 2.524 | 2.088 | 0.435 | 0.071 | 0.096 |
| 12 | 1.865 | 1.594 | 0.271 | 0.071 | 0.060 |
| 13 | 1.759 | 1.517 | 0.242 | 0.071 | 0.054 |
| 14 | 1.704 | 1.556 | 0.147 | 0.071 | 0.033 |

### By day of the week

|  | TwistTS | TBATS | gap | share of cells | share of gap |
| --- | --- | --- | --- | --- | --- |
| Sun | 1.260 | 1.075 | 0.186 | 0.143 | 0.082 |
| Mon | 2.025 | 1.789 | 0.237 | 0.143 | 0.105 |
| Tue | 2.220 | 1.830 | 0.390 | 0.143 | 0.172 |
| Wed | 2.502 | 1.944 | 0.557 | 0.143 | 0.247 |
| Thu | 2.005 | 1.581 | 0.424 | 0.143 | 0.188 |
| Fri | 1.649 | 1.381 | 0.267 | 0.143 | 0.118 |
| Sat | 1.694 | 1.493 | 0.201 | 0.143 | 0.089 |

### By season of the origin

|  | TwistTS | TBATS | gap | share of cells | share of gap |
| --- | --- | --- | --- | --- | --- |
| winter | 1.458 | 1.244 | 0.214 | 0.202 | 0.134 |
| spring | 1.277 | 1.253 | 0.024 | 0.278 | 0.021 |
| summer | 3.748 | 2.529 | 1.219 | 0.260 | 0.981 |
| autumn | 1.091 | 1.260 | -0.169 | 0.260 | -0.136 |

### By season, New England

|  | TwistTS | TBATS | gap | share of cells | share of gap |
| --- | --- | --- | --- | --- | --- |
| winter | 1.068 | 0.865 | 0.203 | 0.200 | 0.132 |
| spring | 1.196 | 1.176 | 0.021 | 0.280 | 0.019 |
| summer | 3.733 | 2.518 | 1.215 | 0.260 | 1.027 |
| autumn | 0.971 | 1.181 | -0.211 | 0.260 | -0.178 |

### By season, GEF14

|  | TwistTS | TBATS | gap | share of cells | share of gap |
| --- | --- | --- | --- | --- | --- |
| winter | 5.003 | 4.691 | 0.312 | 0.220 | 0.144 |
| spring | 2.149 | 2.085 | 0.064 | 0.260 | 0.035 |
| summer | 3.897 | 2.641 | 1.255 | 0.260 | 0.685 |
| autumn | 2.296 | 2.045 | 0.251 | 0.260 | 0.137 |

Of the 550 series x origin cells TwistTS is worse in 58%; the 10% with the largest gap hold 106% of the net gap, the top 25% 154% (the rest includes negative gaps). The mean gap is positive at 29 of 50 origins.

Share of the MSE of TwistTS that is a constant error per series, season and step (all 50 origins, corrected for chance): New England 12% (shape part 10%); GEF14 -3% (shape part -3%).

### Mean residual path of the last weeks (same weekdays) against the forecast error, all series, 50 origins

| weeks | corr | corr shape | corr level | slope shape | MSE of the residual path mean | MSE left, all | MSE left, shape |
| --- | --- | --- | --- | --- | --- | --- | --- |
| last 1 | 0.111 | 0.084 | 0.122 | 0.084 | 2.000 | 1.820 | 1.823 |
| last 2 | 0.193 | 0.116 | 0.225 | 0.164 | 1.008 | 1.247 | 1.339 |
| last 4 | 0.231 | 0.143 | 0.266 | 0.271 | 0.576 | 1.048 | 1.128 |
| last 8 | 0.218 | 0.144 | 0.246 | 0.348 | 0.394 | 1.008 | 1.052 |
| last 13 | 0.124 | 0.091 | 0.137 | 0.262 | 0.272 | 1.049 | 1.057 |
| whole window | -0.055 | -0.040 | -0.065 | -1.477 | 0.001 | 1.003 | 1.003 |

### Mean residual path of the last weeks (same weekdays) against the forecast error, GEF14, 50 origins

| weeks | corr | corr shape | corr level | slope shape | MSE of the residual path mean | MSE left, all | MSE left, shape |
| --- | --- | --- | --- | --- | --- | --- | --- |
| last 1 | -0.217 | -0.117 | -0.251 | -0.120 | 3.549 | 2.538 | 2.186 |
| last 2 | -0.107 | -0.104 | -0.108 | -0.160 | 1.624 | 1.648 | 1.565 |
| last 4 | -0.002 | -0.115 | 0.039 | -0.273 | 0.584 | 1.180 | 1.274 |
| last 8 | 0.003 | -0.040 | 0.016 | -0.139 | 0.334 | 1.100 | 1.106 |
| last 13 | -0.032 | -0.103 | -0.008 | -0.461 | 0.187 | 1.071 | 1.095 |
| whole window | 0.039 | 0.026 | 0.047 | 0.684 | 0.003 | 0.998 | 0.999 |

### Mean residual path of the last weeks (same weekdays) against the forecast error, New England, 50 origins

| weeks | corr | corr shape | corr level | slope shape | MSE of the residual path mean | MSE left, all | MSE left, shape |
| --- | --- | --- | --- | --- | --- | --- | --- |
| last 1 | 0.172 | 0.116 | 0.196 | 0.116 | 1.845 | 1.688 | 1.764 |
| last 2 | 0.247 | 0.150 | 0.288 | 0.208 | 0.947 | 1.173 | 1.302 |
| last 4 | 0.264 | 0.176 | 0.299 | 0.324 | 0.575 | 1.023 | 1.104 |
| last 8 | 0.247 | 0.165 | 0.278 | 0.384 | 0.400 | 0.991 | 1.043 |
| last 13 | 0.142 | 0.111 | 0.154 | 0.308 | 0.281 | 1.045 | 1.050 |
| whole window | -0.086 | -0.058 | -0.102 | -2.356 | 0.001 | 1.004 | 1.003 |

### Correlation of the shape of the forecast error with that of the residuals, by their age in weeks, 50 origins

| weeks back | GEF14 | New England |
| --- | --- | --- |
| 1-4 | -0.115 | 0.176 |
| 5-8 | 0.057 | 0.084 |
| 9-12 | -0.075 | -0.007 |
| 13-16 | 0.072 | -0.042 |
| 17-20 | -0.034 | -0.022 |
| 21-24 | 0.181 | -0.129 |
| 25-28 | -0.037 | -0.129 |
| 29-32 | -0.014 | -0.185 |
| 33-36 | -0.037 | -0.135 |
| 37-40 | -0.049 | -0.119 |
| 41-44 | -0.069 | -0.081 |
| 45-48 | -0.073 | 0.092 |
| 49-52 | 0.090 | 0.219 |
| 53-56 | 0.123 | 0.221 |
| 57-60 | -0.054 | 0.152 |
| 61-64 | -0.097 | 0.066 |
| 65-68 | -0.028 | -0.042 |
| 69-72 | 0.055 | 0.021 |
| 73-76 | 0.020 | -0.027 |
| 77-80 | 0.040 | -0.178 |
| 81-84 | -0.073 | -0.001 |
| 85-88 | 0.047 | 0.006 |
| 89-92 | 0.037 | -0.091 |
| 93-96 | -0.015 | 0.062 |
| 97-100 | 0.057 | -0.005 |

### Does TBATS depart from TwistTS where the recent residuals say so? (last 4 weeks; origins with TBATS)

The adjusted columns measure how much of the gap the recent residuals account for; they are not a proposed method.

|  | corr(TBATS - TwistTS, recent residual), shape | MSE TwistTS | less recent residual, shape only | less recent residual | MSE TBATS |
| --- | --- | --- | --- | --- | --- |
| all | 0.084 | 1.908 | 1.980 | 1.999 | 1.585 |
| GEF14 | -0.018 | 3.269 | 3.511 | 3.858 | 2.793 |
| New England | 0.099 | 1.772 | 1.827 | 1.813 | 1.464 |

Shares of the gap with 90% intervals (origins resampled): GEF14 13% (-3% to 41%); shape 4% (-0% to 11%); summer origins 98% (62% to 186%).
