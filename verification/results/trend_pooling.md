# TwistGlobal(smoother="twist"): pooled against separate trends (0.30.0)

Simulated data only. Script `verification/trend_pooling.py 10 trend_pooling.json` (10 panels per
design, seeds 20261221 + rep; raw per-series RMSE, chosen terms and lambdas in
`trend_pooling.json`). Hourly, daily cycle (two harmonics, a shift per series), noise sd 0.3,
every series ending at the panel's end, horizon 48, default settings (`harmonics="auto"`).
`trend_pooling=True` (beta + gamma_i, lambda_trend_ by GCV) against `False` (per-series trend
coefficients). Both use the frozen calendar clock (d = 1) and the per-series band.

## Mean forecast RMSE per series (h = 1..48)

| design | series | pooled | separate |
|---|---|---|---|
| common trend | four long (40 days), mean | 0.341 | 0.341 |
| common trend | short (8 days) | 0.443 | 0.417 |
| common trend | short, median | 0.359 | 0.391 |
| unrelated trends | four long, mean | 0.364 | 0.362 |

* Common trend, short series: pooled lower in 7 of 10 panels, higher on average. The two bad
  panels (rep 0: 0.94 against 0.37; rep 2: 0.72 against 0.35) have `lambda_trend_` 0 and 0.003:
  the long series' deviations are then free, so beta is set by the short series alone, whose
  deviations are fixed at 0 outside its band (here every chosen harmonic, 2 and 3): beta becomes
  the short series' own unpenalised fit of waves covering a tenth of their cycle, collinear with
  its line, and freezing them leaves its b_i wrong. The scale s_i (sd of y less its line, about
  the seasonal part and noise) also sets beta's size for the series, a weak proxy of its trend
  amplitude (the simulated amplitudes vary by 0.7 to 1.3).
* Unrelated trends: no harm to the long series (0.364 against 0.362; GCV chose
  `lambda_trend_` 0.001 to 0.32, little pooling, with `lambda_` 3 to 316 for the seasonal shape).

## Before the band (cap k <= K_max_i by index)

The first run capped the short series' deviations by index (k <= K_max_i = 14), which leaves it
free in the low harmonics 2 and 3. Short series, common trend: mean RMSE 17.4 pooled (56 and 115
in reps 0 and 3, `lambda_trend_` 0) against 0.59 separate. The band `1 <= k M_i / M <= K_max_i`
(the frequencies of the series' own trend clock) replaced it; the numbers above are with the band.

## Not settled

Pooling helps the short series in most panels but not on average; the failure is a mechanism
(beta identified by the capped series when lambda_trend_ is small), not noise. Candidates, not
implemented: estimate beta only from the series whose deviation is free in that harmonic (a
capped series receives beta, as a new group gets the group mean in a multilevel model), or bound
lambda_trend_ away from 0; and an amplitude of beta per series instead of the scale s_i.
