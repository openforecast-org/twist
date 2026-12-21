# smoother='twist' against 'theta' on the cells of level_lambda.py (simulated)

twist 0.29.1, `verification/level_lambda.py confirm-twist` (design in its docstring), master seed 20261224, 10 series per cell. Mean (MCSE) over the cell's series; regret = mean / the lower of the two arms.

| level | errors | loss | theta | twist | regret theta | regret twist |
|---|---|---|---|---|---|---|
| constant | white | RMSSE | 0.6269 (0.0092) | 0.6289 (0.0091) | 1.000 | 1.003 |
| constant | white | RMSE of the fitted level | 0.0133 (0.0019) | 0.0177 (0.0039) | 1.000 | 1.330 |
| constant | ar1 | RMSSE | 1.6828 (0.2532) | 1.1338 (0.0783) | 1.484 | 1.000 |
| constant | ar1 | RMSE of the fitted level | 0.9841 (0.0094) | 0.0615 (0.0105) | 16.008 | 1.000 |
| walk | white | RMSSE | 0.6797 (0.0158) | 0.7604 (0.0539) | 1.000 | 1.119 |
| walk | white | RMSE of the fitted level | 0.9783 (0.0784) | 1.7297 (0.2384) | 1.000 | 1.768 |
| walk | ar1 | RMSSE | 1.6645 (0.1365) | 1.9344 (0.1193) | 1.000 | 1.162 |
| walk | ar1 | RMSE of the fitted level | 1.2936 (0.0637) | 1.2957 (0.1632) | 1.000 | 1.002 |

| smoother | loss | maximum regret | mean regret |
|---|---|---|---|
| theta | RMSSE | 1.484 | 1.121 |
| twist | RMSSE | 1.162 | 1.071 |
| theta | RMSE of the fitted level | 16.008 | 4.752 |
| twist | RMSE of the fitted level | 1.768 | 1.275 |
