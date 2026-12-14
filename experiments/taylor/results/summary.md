| model | parameters | holdout RMSE | in-sample RMSE | fitted d (day, week) | t0 (day, week) |
|---|---|---|---|---|---|
| Seasonal naive (m=336) | 0 | 489 | 759 | — | — |
| TWIST (ro, diff y, 49 terms) | 103 | 747 | 239 | 1.280, 0.856 | 32.59, 96.83 |
| MLP (H64, diff y, chosen by rolling origin) | 385 | 762 | 205 | — | — |
| Fourier (ro, diff y, 49 terms) | 99 | 793 | 275 | — | — |
| Fourier (ro, y, 71 terms) | 143 | 795 | 800 | — | — |
| MLP (H16-8, diff y, two-layer check) | 225 | 805 | 219 | — | — |
| MLP (H32, y, chosen by rolling origin) | 193 | 809 | 787 | — | — |
| TWIST (ro, y, 71 terms) | 147 | 810 | 788 | 1.233, 1.069 | 32.22, 98.81 |
| MLP (H16-8, y, two-layer check) | 225 | 810 | 791 | — | — |
| TWIST (informed, y, 14 terms) | 33 | 917 | 930 | 1.328, 1.502 | 32.52, 284.08 |
| Fourier (informed, y, 14 terms) | 29 | 1014 | 1161 | — | — |
| TWIST (informed, diff y, 14 terms) | 33 | 1117 | 373 | 0.654, 11.878 | 5.11, 336.35 |
| Fourier (informed, diff y, 14 terms) | 29 | 1378 | 521 | — | — |
| TWIST (small, y, 2 terms) | 9 | 1409 | 1562 | 2.478, 4.425 | 26.78, 298.44 |
| TWIST (small, diff y, 2 terms) | 9 | 1889 | 559 | 3.719, 0.072 | 28.43, 89.00 |
| Fourier (small, y, 2 terms) | 5 | 2706 | 2692 | — | — |
| Fourier (small, diff y, 2 terms) | 5 | 2772 | 746 | — | — |
