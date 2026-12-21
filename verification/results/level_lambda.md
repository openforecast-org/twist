# REML lambda of the theta level under autocorrelated errors (simulated)

twist 0.27.5, `verification/level_lambda.py` (design in its docstring). n = 17532 hourly, periods (24, 168, 8766), harmonics [2, 1, 3], noise marginal sd 1, random-walk step sd 0.05, AR(1) phi = 0.9. Seeds SeedSequence([20261221, cell, rep]). Lambda bounds (0.0001, 100000000.0); reference lambda of the walk cells sigma_eps^2 / sigma_eta^2 = 400 (marginal variance of the errors; for AR(1) errors the local level model is misspecified and this is only a reference). Lambda: the final REML (second pass, used for forecasts); the first pass (on y) in the JSON. edf: of the random-walk smoother alone at that lambda (n = 1 is flat, n is interpolation). RMSE of the fitted level and seasonal part (network) against the true ones; offset: mean of fitted minus true seasonal part (a constant the two parts can trade). Median [min, max] over 10 series.

| level | errors | lambda | first-pass lambda | bound hits | edf | RMSE level | RMSE seasonal | offset | RMSE level+seasonal | ref lambda | fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| constant | white | 1e+08 [6.54e+05, 1e+08] | 1e+08 [6.54e+05, 1e+08] | 8/10 (upper) | 1.43 [1.43, 11.3] | 0.0111 [0.00443, 0.0333] | 0.0338 [0.027, 0.0434] | -0.0053 [-0.0053, -0.0053] | 0.0344 [0.0284, 0.047] | - | 51 [49, 69] |
| constant | ar1 | 0.0625 [0.0457, 0.083] | 0.0625 [0.0458, 0.083] | 0/10 | 1.57e+04 [1.52e+04, 1.61e+04] | 1.01 [0.968, 1.07] | 0.261 [0.167, 0.496] | -0.0053 [-0.0053, -0.0053] | 0.979 [0.958, 1.01] | - | 49 [48, 68] |
| walk | white | 406 [342, 453] | 410 [345, 452] | 0/10 | 435 [412, 474] | 0.8 [0.388, 1.17] | 0.752 [0.322, 1.11] | -0.0053 [-0.0053, -0.0053] | 0.286 [0.233, 0.373] | 400 | 51 [48, 55] |
| walk | ar1 | 0.0547 [0.0416, 0.0768] | 0.0547 [0.0416, 0.0768] | 0/10 | 1.59e+04 [1.53e+04, 1.62e+04] | 1.24 [1.14, 2.03] | 0.757 [0.536, 1.79] | -0.0053 [-0.0053, -0.0053] | 0.994 [0.982, 1.05] | 400 | 50 [49, 52] |

## Findings

* White noise: REML is right. Constant level: lambda at the upper bound (flat level) in 8 of 10
  fits, at 6.5e5 and 3.3e6 in the other two. Random walk: median lambda 406 (range 342 to 453)
  against the true 400.
* AR(1) errors, phi = 0.9: REML undersmooths badly, as Opsomer, Wang & Yang (2001) predict. Median
  lambda 0.06 (constant level) and 0.05 (walk), about 9 orders of magnitude below the flat
  level the constant cell needs and about 4 below the reference 400. The lower bound (1e-4) is
  not reached in any fit (0/20), so the bound is not what stops it. The level's edf is about
  15,700 of 17,532: the level follows the AR(1) errors themselves. Its RMSE against the true
  level is about 1.0, the sd of the errors, against 0.01 under white noise (constant level).
  The seasonal part absorbs less of this: its RMSE is 0.26 (constant level) and 0.76 (walk).
* The two REML passes (on y, and on y less the network) give almost the same lambda. The second
  pass is the one the forecasts use.
* Random walk with white noise: even with lambda close to the truth, the level and the seasonal
  part trade a slow component. The RMSE of the level (0.80) and of the seasonal part (0.75) is
  far above that of their sum (0.29). This is consistent with the annual cycle (3 harmonics,
  two cycles in the sample) being confounded with the walk, but it was not tested separately.
* The offset is the same in every fit (-0.0053) because the fitted seasonal part has mean 0 and
  the true one does not: 17,532 hours are not a whole number of weeks or days. It is not an
  estimation error.
