# twist full, twist half against 'theta' on the cells of level_lambda.py (simulated)

twist 0.30.1, `verification/level_lambda.py confirm-frozen` (design in its docstring), master seed 20261227, 10 series per cell. Mean (MCSE) over the cell's series; regret = mean / the lowest of the arms.

| level | errors | loss | theta | twist full | twist half | regret theta | regret twist full | regret twist half |
|---|---|---|---|---|---|---|---|---|
| constant | white | RMSSE | 0.6171 (0.0042) | 0.6183 (0.0044) | 0.6182 (0.0044) | 1.000 | 1.002 | 1.002 |
| constant | white | RMSE of the fitted level | 0.0126 (0.0024) | 0.0154 (0.0036) | 0.0154 (0.0036) | 1.000 | 1.220 | 1.220 |
| constant | ar1 | RMSSE | 1.8125 (0.2314) | 1.1481 (0.0517) | 1.1481 (0.0517) | 1.579 | 1.000 | 1.000 |
| constant | ar1 | RMSE of the fitted level | 0.9917 (0.0145) | 0.0614 (0.0115) | 0.0614 (0.0115) | 16.163 | 1.000 | 1.000 |
| walk | white | RMSSE | 0.7346 (0.0395) | 0.9863 (0.0965) | 0.9110 (0.0856) | 1.000 | 1.343 | 1.240 |
| walk | white | RMSE of the fitted level | 0.7803 (0.0608) | 1.5047 (0.2208) | 1.5047 (0.2208) | 1.000 | 1.928 | 1.928 |
| walk | ar1 | RMSSE | 1.6138 (0.2451) | 1.7075 (0.2492) | 1.5248 (0.1863) | 1.058 | 1.120 | 1.000 |
| walk | ar1 | RMSE of the fitted level | 1.4582 (0.0933) | 1.6364 (0.1908) | 1.6364 (0.1908) | 1.000 | 1.122 | 1.122 |

| smoother | loss | maximum regret | mean regret |
|---|---|---|---|
| theta | RMSSE | 1.579 | 1.159 |
| twist full | RMSSE | 1.343 | 1.116 |
| twist half | RMSSE | 1.240 | 1.060 |
| theta | RMSE of the fitted level | 16.163 | 4.791 |
| twist full | RMSE of the fitted level | 1.928 | 1.318 |
| twist half | RMSE of the fitted level | 1.928 | 1.318 |
