# Computational time in the electricity experiment

Mean CPU seconds per series, from the deciding runs RN41 (12 series) and RN38 (ten zones) of the study
`twistts-design-eval`, code 5bf1c84. One TwistGlobal fit covers all ten zones, so its time is the time
of the fit divided by ten; every other method fits one series at a time. The runs used 28 workers on
16 physical cores, so the times include contention and are comparable between methods, not absolute.
Stochastic methods: mean over 5 seeds. Each fit uses a two-year window. Full precision, and the time
per fit, are in `computational_time.csv`.

## 12 series

| Method | Hourly, monthly origins | Hourly, weekly origins | Daily, monthly origins | Daily, weekly origins |
|---|---|---|---|---|
| snaive | 7.7e-05 | 0.00033 | 4.1e-05 | 4.9e-05 |
| lr | 0.17 | 0.31 | 0.00036 | 0.00033 |
| lgbm | 7.9 | 12.5 | 2.1 | 2.3 |
| rf | 58.1 | 71.0 | 5.3 | 5.7 |
| twistts_tan | 102 | 97.8 | 0.61 | 0.6 |
| twistts | 105 | 101 | 0.78 | 0.8 |
| adam | 252 | 262 | 0.12 | 0.12 |
| gam | 268 | 368 | 0.61 | 0.68 |
| tbats | 700 | 639 | 2.7 | 2.7 |
| dhr | 1700 | 2540 | 4.5 | 4.8 |

## Ten zones

| Method | Hourly, monthly origins | Hourly, weekly origins | Daily, monthly origins | Daily, weekly origins |
|---|---|---|---|---|
| snaive | 7.7e-05 | 0.00035 | 4.1e-05 | 4.7e-05 |
| lr | 0.16 | 0.32 | 0.00036 | 0.00033 |
| lgbm | 7.9 | 12.5 | 2.0 | 2.3 |
| rf | 57.8 | 69.0 | 5.3 | 5.7 |
| twistglobal_tan | 91.2 | 90.5 | 0.92 | 0.88 |
| twistglobal | 106 | 78.2 | 1.1 | 1.1 |
| twistts_tan | 105 | 98.1 | 0.62 | 0.61 |
| twistts | 109 | 107 | 0.81 | 0.81 |
| adam | 255 | 268 | 0.12 | 0.12 |
| gam | 285 | 401 | 0.61 | 0.7 |
| tbats | 718 | 646 | 2.9 | 2.8 |
| dhr | 1964 | 2972 | 5.1 | 5.5 |
