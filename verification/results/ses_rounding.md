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

## 0.33.0 against 0.32.0

The same design, s = 101 ... 140 (exact derivatives in the search, _ses_line).

| s | largest change of a forecast | terms | holdout RMSE ratio | in-sample MSE ratio |
|---|---|---|---|---|
| 101 | 0.069 | other | 0.9796 | 0.99905 |
| 102 | 0.022 | other | 1.0004 | 0.99952 |
| 103 | 0.26 | other | 1.0443 | 1.00793 |
| 104 | 0.029 | other | 0.9973 | 1.00048 |
| 105 | 0.15 | same | 1.0130 | 1.00032 |
| 106 | 0.3 | same | 0.8989 | 0.99824 |
| 107 | 0.041 | other | 1.0071 | 1.00255 |
| 108 | 1.7e-07 | same | 1.0000 | 1.00000 |
| 109 | 0.0031 | same | 1.0003 | 1.00003 |
| 110 | 0.0032 | same | 1.0003 | 1.00003 |
| 111 | 0.17 | other | 0.9663 | 0.99761 |
| 112 | 0.065 | same | 0.9828 | 1.00212 |
| 113 | 0.077 | same | 0.9947 | 1.00085 |
| 114 | 0.086 | same | 1.0009 | 0.99889 |
| 115 | 0.28 | other | 1.0340 | 1.00073 |
| 116 | 0.00081 | same | 1.0000 | 0.99998 |
| 117 | 0.058 | other | 0.9830 | 0.99915 |
| 118 | 0.069 | same | 0.9864 | 0.99947 |
| 119 | 0.17 | same | 1.0188 | 1.00368 |
| 120 | 0.14 | other | 1.0077 | 1.00269 |
| 121 | 0.043 | same | 0.9979 | 1.00098 |
| 122 | 0.41 | same | 0.9342 | 1.00078 |
| 123 | 0.062 | same | 0.9969 | 0.99997 |
| 124 | 0.0086 | other | 0.9991 | 0.99999 |
| 125 | 0.068 | other | 1.0135 | 0.99843 |
| 126 | 0.012 | same | 0.9996 | 1.00325 |
| 127 | 0.037 | same | 0.9911 | 1.00044 |
| 128 | 0.0014 | same | 0.9997 | 0.99999 |
| 129 | 0.0018 | other | 1.0002 | 0.99994 |
| 130 | 0.0093 | other | 1.0020 | 0.99999 |
| 131 | 0.14 | same | 1.0143 | 0.99676 |
| 132 | 0.0048 | same | 1.0014 | 1.00002 |
| 133 | 0.078 | same | 0.9959 | 1.00405 |
| 134 | 0.13 | other | 0.9608 | 1.00119 |
| 135 | 0.26 | other | 0.9376 | 1.00079 |
| 136 | 0.0027 | other | 0.9996 | 0.99999 |
| 137 | 0.087 | other | 0.9658 | 1.00006 |
| 138 | 0.00078 | same | 1.0000 | 1.00000 |
| 139 | 0.12 | other | 1.0353 | 0.99929 |
| 140 | 0.02 | same | 0.9999 | 0.99950 |

Geometric mean ratio of the holdout RMSE 0.9937 (standard error 0.0043), mean in-sample MSE ratio 1.0005, the same terms in 22 of 40.
