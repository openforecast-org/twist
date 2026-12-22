# theta_msoe, ses against 'theta' on the cells of level_lambda.py (simulated)

twist 0.31.0, `verification/level_lambda.py confirm-ses` (design in its docstring), master seed 20261230, 10 series per cell. Mean (MCSE) over the cell's series; regret = mean / the lowest of the arms.

| level | errors | loss | theta | theta_msoe | ses | regret theta | regret theta_msoe | regret ses |
|---|---|---|---|---|---|---|---|---|
| constant | white | RMSSE | 0.6272 (0.0099) | 0.6275 (0.0099) | 0.6274 (0.0098) | 1.000 | 1.000 | 1.000 |
| constant | white | RMSE of the fitted level | 0.0102 (0.0014) | 0.0109 (0.0018) | 0.0076 (0.0012) | 1.344 | 1.445 | 1.000 |
| constant | ar1 | RMSSE | 1.5828 (0.1612) | 1.5569 (0.1514) | 1.5889 (0.1654) | 1.017 | 1.000 | 1.021 |
| constant | ar1 | RMSE of the fitted level | 1.0063 (0.0093) | 0.9900 (0.0096) | 1.0077 (0.0109) | 1.016 | 1.000 | 1.018 |
| walk | white | RMSSE | 0.6728 (0.0171) | 0.6750 (0.0150) | 0.6744 (0.0174) | 1.000 | 1.003 | 1.002 |
| walk | white | RMSE of the fitted level | 0.9676 (0.0930) | 0.9688 (0.0937) | 0.9609 (0.0924) | 1.007 | 1.008 | 1.000 |
| walk | ar1 | RMSSE | 1.5077 (0.1667) | 1.5161 (0.1962) | 1.4885 (0.1663) | 1.013 | 1.019 | 1.000 |
| walk | ar1 | RMSE of the fitted level | 1.4104 (0.0953) | 1.3475 (0.0767) | 1.4813 (0.0935) | 1.047 | 1.000 | 1.099 |

| smoother | loss | maximum regret | mean regret |
|---|---|---|---|
| theta | RMSSE | 1.017 | 1.007 |
| theta_msoe | RMSSE | 1.019 | 1.006 |
| ses | RMSSE | 1.021 | 1.006 |
| theta | RMSE of the fitted level | 1.344 | 1.104 |
| theta_msoe | RMSE of the fitted level | 1.445 | 1.113 |
| ses | RMSE of the fitted level | 1.099 | 1.029 |
