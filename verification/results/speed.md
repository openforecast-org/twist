# Speed of TwistTS / TwistGlobal on the electricity experiment (0.27.3)

Single thread, `nice -n 19`, one fit each, last monthly origin, two-year window (17,520 h),
default arguments as in `experiments/electricity/methods.py`. Script: `verification/speed.py`.

## Profile before (0.27.2, cProfile)

TwistTS hourly, GEF14 (84.4 s): `fit_level` (Whittaker REML of the theta smoother) 79.8 s = 94.5 %,
of which the banded solves `cho_solve_banded` with 47 right-hand sides 50.2 s (59 %), the rest of
`reml_criterion` (column_stack, products, gemm) 20.8 s (25 %), `seasonal_columns` 3.1 s (4 %).
75 REML fits, 46 criterion evaluations each (25 grid + ~21 Brent); 60 of them come from
`Path.forecast` in the harmonics search. Network training (search `least_squares` 2.1 s, final
L-BFGS polish 2.2 s) is under 6 %; Adam/restarts do not run (auto: 1 restart, 0 Adam steps).

TwistGlobal hourly, 10 GEF17 zones (1,450 s): REML in the pooled search 1,030 s = 71 %
(banded solves 690 s = 48 %), `moments` 257 s = 18 % (a 175,200 x 11 x 11 temporary per call),
`_grid_shifts` 243 s (incl. moments), L-BFGS 81 s = 6 %, `seasonal_columns` 43 s = 3 %.

## Bit-identical changes

* REML grid: everything at a grid lambda that does not depend on y (Cholesky factor of Z'MZ,
  log|A|) is cached per (w, gaps, Z); at a cached lambda only the y column is solved and the
  gemm keeps its shape (other columns zero) so its column of y is identical. [y Z] and W[y Z]
  are formed once per REML fit.
* `fit_level` memoised (LRU 64): the search smooths the same y three times per origin.
* `seasonal_columns`: the SVD cached (LRU 64).
* `panel.moments`: outer products by blocks of 4096 rows (same index_add_ order): 3-7x faster.

np.array_equal on all forecasts, old vs new: TwistTS daily (theta, whittaker, local, rw, None,
ma, drift, lowess, fixed harmonics with 365.25), TwistGlobal daily (theta, local, rw),
TwistTS hourly (GEF14 theta, VIC whittaker, ME theta other origin, CT drift), TwistGlobal hourly
theta: all identical. Tests: 265 passed.

| fit | before s | after s | x |
|---|---|---|---|
| TwistTS hourly, 4 fits | 528.8 | 294.9 | 1.79 |
| TwistGlobal hourly (cProfile) | 1450 | 755 | 1.92 |
| daily battery (12 fits) | 58.7 | 53.4 | 1.10 |

The brief's 343 s / 2,500 s per fit are 2-4x these single-process times: the experiment ran
many workers at once, and the banded solves are memory-bound.

## Result-changing options (not implemented)

Estimated on the profiles above (fraction of the new fit time saved).

1. REML by the DCT when there are no gaps and one observation per time (A = I + lambda D'D has the
   DCT-II eigenbasis): every criterion evaluation O(n k) on transformed columns, ~10x faster
   REML; TwistTS ~4x, TwistGlobal ~2.5x. Rounding-level changes only (needs a fallback for gaps).
2. In the search, keep lambda of each origin fixed at that of its first level (no REML in
   `Path.forecast`, 60 of 75 REML fits): TwistTS ~4x, TwistGlobal ~2.5x. Changes the search.
3. Brent `xatol` 1e-4 -> 1e-2 and a 13-point grid: ~-35 % of REML, TwistTS ~1.4x.
4. Search PATIENCE 4 -> 2: ~-35 % of the search forecasts, ~1.3x; may stop before a later gain.
5. Search ORIGINS 4 -> 2: ~1.8x for TwistTS; noisier selection.
6. TwistGlobal: SHIFT_GRID halved / n_finish 2 -> 1: ~-10 % each.
7. float32, fewer restarts or Adam steps: <5 % (training is not the cost); not worth it.

## Annual cycle (periods 24, 168, 8766) on two years

`search.origins` needs the sample to hold three longest cycles plus the steps between four
origins before the first origin, and each test window is one longest cycle:
by = (17520 - 3 x 8766) / 3 < 0, so origins is None and harmonics="auto" falls back to one
harmonic per clock with a warning (3 terms; the 24/168 harmonics are then not searched either).
Fixed harmonics work. GEF14, RMSE of the scored month (`speed_annual.json`):

| origin | auto (24,168) | auto (24,168,8766) = 1 harmonic each | fixed [2,1,3] (24,168,8766) |
|---|---|---|---|
| 2010-11 | 30.78 | 30.86 | 29.30 |
| 2010-05 | 29.58 | 25.53 | 27.41 |

Proposed fix (not applied): when the sample holds fewer than three longest cycles, choose the
terms of the cycles that do fit (24, 168) by the rolling origin as now with test windows of the
longest period that has three cycles, and the annual harmonics by an information criterion on
the whole sample (AIC, as TBATS chooses its Fourier K: De Livera, Hyndman & Snyder 2011, JASA
106:1513-1527), or by blocked cross-validation over contiguous blocks of the sample, valid for
deterministic-regressor models with uncorrelated errors (Bergmeir, Hyndman & Koo 2018,
CSDA 120:70-83).
