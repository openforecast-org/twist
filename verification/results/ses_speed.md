# Speed of smoother 'theta' (SSOE, 0.31.0), 'theta_msoe' and 'ses' (simulated)

twist 0.31.0, `verification/ses_speed.py` (design in its docstring). CPU seconds (`time.process_time`), one process, one thread per library, nice 19, one fit each.

| series | smoother | CPU s of the fit | ratio to theta_msoe | forecast RMSE | alpha | lambda | slope |
|---|---|---|---|---|---|---|---|
| hourly, 2 years | theta | 91.5 | 0.99 | 1.598 | 0.04812 | nan | -0.00029 |
| hourly, 2 years | theta_msoe | 92.3 | 1.00 | 1.287 | nan | 402.7 | -0.000289 |
| hourly, 2 years | ses | 114.9 | 1.24 | 1.540 | 0.04848 | nan | 0 |
| daily, 3 years | theta | 1.4 | 0.92 | 1.024 | 0.0897 | nan | 0.00756 |
| daily, 3 years | theta_msoe | 1.5 | 1.00 | 1.071 | nan | 90.26 | 0.00747 |
| daily, 3 years | ses | 1.3 | 0.88 | 1.096 | 0.1186 | nan | 0 |
| TwistGlobal, 5 x 8 weeks | theta | 13.6 | 0.98 | 0.499 | | | |
| TwistGlobal, 5 x 8 weeks | theta_msoe | 13.8 | 1.00 | 0.504 | | | |
| TwistGlobal, 5 x 8 weeks | ses | 14.4 | 1.04 | 0.483 | | | |

Level alone on the hourly series (one smoothing of y): `ses_fit` with drift and the first-pass columns (the REML set) 0.76 s; `fit_level(trend='theta')` (REML, the same harmonic set) 1.48 s.

Reading: the fit is dominated by training the network; the level is a small part of it. The SSOE
theta takes 0.92 to 0.99 of the time of theta_msoe (one fit each, so differences of a few percent
are within run-to-run noise, and ses at 1.24 on the hourly series reflects its own search path, not
the smoother). The level alone is about twice as fast (0.76 s against 1.48 s on the hourly series).
The forecast RMSEs are of one series each, not an evaluation (see H20, H21).
