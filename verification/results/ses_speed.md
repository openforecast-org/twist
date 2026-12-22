# Speed of smoother 'theta' (SSOE), 'theta_msoe' and 'ses' (simulated)

twist 0.32.0, `verification/ses_speed.py` (design in its docstring). CPU seconds (`time.process_time`), one process, one thread per library, nice 19, one fit each.

| series | smoother | CPU s of the fit | ratio to theta_msoe | forecast RMSE | alpha | lambda | slope |
|---|---|---|---|---|---|---|---|
| hourly, 2 years | theta | 25.4 | 0.47 | 1.552 | 0.04828 | nan | -0.000289 |
| hourly, 2 years | theta_msoe | 54.0 | 1.00 | 1.283 | nan | 402.7 | -0.000289 |
| hourly, 2 years | ses | 23.8 | 0.44 | 1.590 | 0.04839 | nan | 0 |
| daily, 3 years | theta | 1.1 | 0.73 | 1.053 | 0.08881 | nan | 0.00752 |
| daily, 3 years | theta_msoe | 1.5 | 1.00 | 1.071 | nan | 90.26 | 0.00747 |
| daily, 3 years | ses | 1.3 | 0.86 | 1.096 | 0.1188 | nan | 0 |
| TwistGlobal, 5 x 8 weeks | theta | 9.2 | 0.61 | 0.499 | | | |
| TwistGlobal, 5 x 8 weeks | theta_msoe | 15.1 | 1.00 | 0.504 | | | |
| TwistGlobal, 5 x 8 weeks | ses | 10.3 | 0.68 | 0.483 | | | |

Level alone on the hourly series (one smoothing of y): `ses_fit` with drift and the first-pass columns (the REML set) 0.07 s; `fit_level(trend='theta')` (REML, the same harmonics) 1.34 s.
