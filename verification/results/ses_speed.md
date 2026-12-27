# Speed of smoother 'theta' (SSOE), 'theta_msoe' and 'ses' (simulated)

twist 0.33.0, `verification/ses_speed.py` (design in its docstring). CPU seconds (`time.process_time`), one process, one thread per library, nice 19, one fit each.

| series | smoother | CPU s of the fit | ratio to theta_msoe | forecast RMSE | alpha | lambda | slope |
|---|---|---|---|---|---|---|---|
| hourly, 2 years | theta | 13.5 | 0.25 | 1.611 | 0.04798 | nan | -0.00029 |
| hourly, 2 years | theta_msoe | 54.1 | 1.00 | 1.286 | nan | 405 | -0.000289 |
| hourly, 2 years | ses | 14.0 | 0.26 | 1.538 | 0.04853 | nan | 0 |
| daily, 3 years | theta | 0.7 | 0.70 | 1.024 | 0.0897 | nan | 0.00756 |
| daily, 3 years | theta_msoe | 1.0 | 1.00 | 1.083 | nan | 89.29 | 0.00745 |
| daily, 3 years | ses | 0.6 | 0.64 | 1.139 | 0.1196 | nan | 0 |
| TwistGlobal, 5 x 8 weeks | theta | 7.1 | 0.58 | 0.499 | | | |
| TwistGlobal, 5 x 8 weeks | theta_msoe | 12.3 | 1.00 | 0.504 | | | |
| TwistGlobal, 5 x 8 weeks | ses | 6.8 | 0.55 | 0.483 | | | |

Level alone on the hourly series (one smoothing of y): `ses_fit` with drift and the first-pass columns (the REML set) 0.03 s; `fit_level(trend='theta')` (REML, the same harmonics) 1.43 s.
