# Rounding and the search of harmonics='auto' (0.31.0 against 0.32.0, simulated)

12 daily series, three years, periods (7, 365.25), harmonics ['auto', 3], smoother 'theta', the design of `daily()` in
`verification/ses_speed.py` with seeds SeedSequence([20261228, s]), s = 1 ... 12; noise sd 1, forecasts of 28 days.
Each column against 0.31.0: the largest change of a forecast, and whether the search chose the same terms.
'0.31.0, y + 1e-10' is 0.31.0 itself with y changed by normal noise of sd 1e-10.

| s | 0.31.0, y + 1e-10 | 0.32.0, waves only | 0.32.0 |
|---|---|---|---|
| 1 | 0.00039 (same terms) | 0 (same terms) | 5.3e-06 (same terms) |
| 2 | 0.052 (other terms) | 0 (same terms) | 0.078 (other terms) |
| 3 | 0.24 (other terms) | 0 (same terms) | 3.6e-05 (other terms) |
| 4 | 0.022 (same terms) | 0 (same terms) | 0.019 (other terms) |
| 5 | 0.077 (same terms) | 0 (same terms) | 0.072 (same terms) |
| 6 | 0.036 (same terms) | 0 (same terms) | 0.046 (same terms) |
| 7 | 0.079 (other terms) | 0 (same terms) | 0.0014 (other terms) |
| 8 | 0.22 (same terms) | 0 (same terms) | 0.0001 (same terms) |
| 9 | 0.0097 (same terms) | 0 (same terms) | 0.005 (same terms) |
| 10 | 0.13 (other terms) | 0 (same terms) | 0.03 (other terms) |
| 11 | 0.016 (same terms) | 0 (same terms) | 0.18 (same terms) |
| 12 | 0.062 (same terms) | 0 (same terms) | 0.063 (other terms) |

The change of 0.32.0 is no larger than the response of 0.31.0 to rounding noise in y. The search itself is unstable to
rounding: near-ties between terms, and flat directions of the warps, are decided by the last digits. Geometric mean ratio
of the holdout RMSE to 0.31.0: 0.999 (0.32.0), 1.005 (y + 1e-10).
