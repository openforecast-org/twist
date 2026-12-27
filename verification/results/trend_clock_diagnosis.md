# Why `smoother="twist"` (trend clock) loses to "theta" in RN15: diagnosis

Simulated data only (the 18 cells of `verification/level_trends.py`, RN15 draws, master seed
20261223). Code 0.29.1 (8fce2fe) for every number below; 0.29.2 changes only an error message.
Script: `verification/trend_clock_diagnosis.py`; raw per-series RMSSE in
`verification/results/trend_clock_diagnosis/` (`ablation_n48.json`, `ablation_auto.json`).

## Verdict

No bug: the code does what docs/details.md ("Trend clock") describes. Reproducing RN15 gives the
same per-series RMSSE (shift n = 48 rep 42: 83.96; slow_rw n = 48 rep 44: 49.00; the six n = 48 cells and the six n >= 96
cells rerun below: every cell mean to three decimals). K_max follows the stated formula (n = 48, m = 24: K_max = 2), the
clock is anchored at t_min with M = 2 n, not wrapped, and forecasts continue it. The loss is the
**design**: the trend harmonics are extrapolated from a sample that covers only half a cycle of
the first one, with the warp d free and almost no ridge. Removing the trend harmonics
(`a + b t` only) brings n = 48 back to theta's level; what remains at n >= 96 is the stiffness
of a global line on local level changes.

The one defect found is the error message of `harmonics="auto"` on three or fewer cycles: for
`smoother="twist"` it suggested `harmonics=[3]`, which leaves the trend clock "auto" and raises
again. Fixed in 0.29.2 (it now suggests `[3, K]`, K from 0 to K_max); no result changes.

## Mechanism, worst series

shift, n = 48, rep 42 (RMSSE 83.96, theta cell mean 1.30): d = 3.93, head coefficients
intercept +122.7 and trend cosine -123.4 (trend sine -17.1, slope 0.033 per t). In the sample
`u = t / 96 < 0.5`, so `u ** 3.93 < 0.066` and the trend phase stays below 0.41 rad: `cos` is
`1 - 2 pi^2 u^7.9 + ...`, `sin` is about `2 pi u^3.9`. The two waves act as polynomial terms
in u of degree about 4 and 8, which the fit uses through a cancellation of two coefficients of
size 120. Over the horizon u reaches 0.75, `u ** d` 0.32, the phase 2.0 rad, the cancellation
fails, and the forecast error grows to 112 by h = 21. Same picture in slow_rw rep 44 (d = 4.12,
coefficients -62.0 and +61.8; RMSSE 49.0) and constant rep 7 (d = 3.94, -43.2 and +42.8; 27.7).
In RN15, d at n = 48 ranges 0.01 to 4.7 (never 1).

## Ablations at n = 48 (50 series per cell, mean RMSSE; RN15 used harmonics [1, 1])

| level | theta | default [1, 1] | [1, 0]: a + b t | [1, 1], trend d = 1 | [1, 2] | [1, 2], d = 1 |
|---|---|---|---|---|---|---|
| constant | 0.779 | 3.191 | **0.764** | 2.168 | 23.35 | 21.91 |
| slow_rw | 0.818 | 6.229 | **0.847** | 2.215 | 34.09 | 29.67 |
| fast_rw | 1.562 | 8.525 | 2.004 | 3.766 | 38.26 | 42.01 |
| trend | 0.763 | 3.235 | **0.755** | 1.715 | 26.54 | 26.88 |
| shift | 1.304 | 8.633 | 1.616 | 3.622 | 39.86 | 33.05 |
| slope_break | 0.978 | 5.550 | 1.041 | 2.273 | 27.17 | 19.94 |

Without trend harmonics the maximum regret at n = 48 falls from 7.61 to 1.28 (fast_rw); the
worst single series from 84 to 4.9. Holding d at 1 halves the loss but leaves regret 2.2-2.8:
a free d makes it worse, but the trend harmonic itself is the main cause. K = 2 (allowed:
K_max = 2) is 20-40 times worse than theta, with or without d.

## Why: extrapolation variance of the trend harmonics

Forecast sd of the fitted mean from the noise alone (sqrt of the mean over h = 1..24 of
`h' (X'X)^-1 h`, in noise sds; columns 1, u, the daily first harmonic and trend harmonics 1..K
of `u ** d`; no ridge, as the ridge `1e-6 n` is negligible):

| n | line (K = 0) | K = 1, d = 1 | K = 1, d = 4 | K = 2, d = 1 | K = 2, d = 4 | K = 4, d = 1 |
|---|---|---|---|---|---|---|
| 48 | 0.48 | 2.72 | 24.6 | 46.7 | 5964 | 585 |
| 96 | 0.29 | 0.95 | 3.97 | 3.69 | 144 | 92 |
| 240 | 0.17 | 0.36 | 0.79 | 0.83 | 6.46 | 5.17 |

The sample covers `u` in [0, 1/2): half a cycle of harmonic 1, whose cosine has R^2 = 0.985 on
the line a + b u (design condition number 38 with d = 1, 776 with d = 4, 3e5 for K = 2, d = 4).
Extrapolating it a quarter of the sample ahead is polynomial extrapolation. The Rayleigh bound
K_max = floor(2 n / m_max - 2) guarantees that trend and seasonal frequencies are told apart in
the sample; it does not bound the forecast variance, which it lets reach 47 noise sds at
n = 48 (K = 2) and 92 at n = 96 (K = 4 <= K_max = 6). Nothing else limits it: the ridge on
the trend waves is `1e-6 n` and `lambda_exponent` is 0, so d is free (0.01-4.7 observed).

## n >= 96: 'auto' search (50 series per cell, mean RMSSE)

| cell | theta | default 'auto' | ['auto', 0]: a + b t | 'auto', trend d = 1 |
|---|---|---|---|---|
| shift 96 | 0.894 | 2.947 | 1.222 | 1.491 |
| shift 240 | 0.719 | 1.689 | 1.186 | 1.158 |
| fast_rw 96 | 1.563 | 2.571 | 1.868 | 2.212 |
| fast_rw 240 | 1.416 | 2.414 | 2.183 | 2.611 |
| slope_break 96 | 1.001 | 1.135 | 1.110 | 1.076 |
| slope_break 240 | 0.950 | 1.134 | 1.650 | 1.049 |

The worst series again have one trend harmonic with large d chosen by the search (shift 96: reps
49, 0, 20, 37, RMSSE 11-17, d = 4.0-4.4, trend K = 1), or several trend harmonics (fast_rw 96
rep 33: trend harmonics 1, 2, 3, 5 of K_max = 6, RMSSE 15.9). The rolling-origin search admits
them because its origins forecast from shorter samples with their own clocks; it does not stop
a harmonic whose in-sample fit is a cancellation. Without the trend harmonics the loss falls
(shift 96 regret 3.30 -> 1.37) but does not vanish: a global `a + b t` cannot follow a level
shift or a random walk, so regrets of 1.2-1.7 against theta remain on shift and fast_rw. That
part is the stiffness of a global curve; slope_break 240 is the one cell where the trend
harmonics help (1.65 without, 1.13 with).

## Consequences for the design (not changed here)

1. The trend harmonics need a bound tied to extrapolation, not only to frequency resolution
   (for example the forecast variance above, or K = 0 at three or fewer cycles), or a real
   ridge on the trend waves.
2. The trend warp d should not be free: d far from 1 turns the waves into high powers of u with
   cancelling coefficients (a prior on log d via `lambda_exponent`, or d fixed at 1 for the
   trend clock).
3. Even with both, a global trend loses to a local level on shifts and random walks (regret
   1.2-1.7); smoother="twist" cannot replace "theta" as a default on such series.
