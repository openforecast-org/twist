# TWIST: implementation details

This page holds the details that the README leaves out. The notation follows the README:
`w_j` for warped positions, `g_i` for phases, and `c_0`, `c_{1,i}`, `c_{2,i}` for the head.
In the code the head coefficients are `c0`, `a` and `e`, and the seasonal multipliers
`n_{i,j}` are `N`.

## General model (`twist.Twist`)

**Inputs.**

* A feature is scaled to `[-(1-eps), 1-eps]` with the training minimum and maximum (clipped
  at prediction time) and enters as two inputs, `theta / pi` and `(pi - theta) / pi`, with
  `theta = arccos(x)`. The mirror lets positive weights express both increasing and
  decreasing dependence.
* A time index is scaled to `tau` in `[0, 1]` over the training sample and is not clipped.
  First-layer unit `j` sees `(tau + s_j) / (1 + s_j)`, where `s_j > 0` is a learned origin
  shift.

Every first-layer input therefore lies in `(0, 1]` on the training data.

**Layers.**

* First hidden layer: `h_j = A_j * z_j^d_j + b_j`, with `z_j = sum_k p_jk x_k`. The mixing
  weights `p_jk` are positive and sum to 1, so `z_j <= 1` on the training data. The amplitude
  `A_j` is the largest phase the unit reaches, and `d_j` only bends the curve.
* Later hidden layers: `h_j = (sum_k w_jk h_k)^d_j + b_j`, with positive weights.
* The last hidden layer has no offset; its outputs are the phases `g_i`.
* Offsets `b >= 0` are kept by projection after each optimiser step.
* Exponents are `d = exp(mu_layer + deviation_unit)`. A layer is `"individual"` or
  `"shared"` (`sharing`); by default the first layer is individual and later layers shared.
  `fix_exponents` holds them at 1 in every layer (`True`) or in listed layers (`[1]`).
  `lambda_mu` and `lambda_dev` are optional ridges on the layer means and deviations.
* The positivity map (`positivity`) is `"exp"` (default), `"softplus"` or a
  `twist.Positivity`. It is used for `A`, `w`, `s` and, normalised, for `p`.

**Starting amplitudes.** `init="spread"` starts the units between 0.5 and `max_cycles`
cycles over the data (default 10). `init="periodogram"` uses the largest periodogram peaks of
`y`, one for each unit of the narrowest hidden layer, and passes them through the later layers
unmixed. `"auto"` (default) uses the periodogram whenever there is a time index. The
periodogram is computed on a regular grid with the median gap as its step: duplicates are
averaged and gaps filled with the mean of `y`, so missing rows and clock changes do no harm.

With features next to time, the peaks are those of `y` less a rough additive effect of the
features (least squares on `cos(k theta)`, `k` up to 3). They go to half as many units as the
narrowest hidden layer has. Those units start with a feature share of about 1e-7, since at many
cycles even a small share scrambles the phase. The other units start as in `"spread"`. Results
(`verification/auto_start.py`):

* Cycles far above `max_cycles` are found: 45 of 60 restarts on three simulated hourly series,
  against 0 of 60 with `"spread"`.
* On the noise-free 4-2 recovery network fewer restarts reach 1e-4 of the variance (4 of 20
  against 15), and `init="spread"` is the better choice for signals with only slow movement.
* Raising `max_cycles` to the aliasing limit instead does not work: it found the cycle in 1 of
  40 restarts and lost two thirds of the successes on slow signals (branch `spread-range`).
* With one row or 20% of the rows missing, or a clock change, fits are as good as on complete
  data (`verification/design_checks.py`).
* With time alone, the units of a wider first layer beyond the narrowest layer's width start
  with weights of about 1e-7 in the next layer and add almost nothing: 16-8 starts as 8
  frequencies. Giving only half the phases a frequency, so that the others mix the spare units,
  fitted worse in all four Taylor cases. One wide hidden layer fits better than two layers.
* Restarts differ only by up to half a frequency bin in those units. With time alone they can all
  end at the same fit (Taylor's demand in differences, 16-8), and then an ensemble of restarts
  gains nothing.

## Seasonal model (`twist.SeasonalTwist`)

* `u_j = ((t + t0_j) mod m_j) / m_j`, `w_j = u_j^d_j` (exactly 0 at `u_j = 0`), and
  `g_i = 2 pi * sum_j n_{i,j} w_j` with fixed whole numbers `n_{i,j}`.
* Restart `r` of `R` starts clock `j` at `t0_j = m_j * (q + 0.5) / R`, evenly spread over the
  cycle in an order shuffled independently for each clock. `off_grid=True` moves any start
  that puts a sample exactly on a cycle boundary by half a sampling step.
* Each shift is learned as a fraction of its period, `t0_j = m_j * phi_j`
  (`shift_units="period"`, the default), so the optimiser moves every clock by the same share
  of its cycle; with `"time"` a yearly shift could move only about 17 hours during Adam.
  `get_params` and `set_params` give `t0` in time units.
* `warp="tan"` replaces `u^d` by `w(u) = 1/2 + atan(k tan(pi (u - 1/2))) / pi`, computed as
  `1/2 + atan2(-k cos(pi u), sin(pi u)) / pi` so that `w(0) = 0` exactly. It equals `u` at
  `k = 1` and has slope `1/k` at both ends of the cycle (`k` in the middle), so the fit has no
  kink at cycle boundaries; `k < 1` stretches the middle of the cycle, `k > 1` its ends.
  `(k, t0)` and `(1/k, t0 + m/2)` give the same fit. Restarts start at `k = 1/2`: at `k = 1`
  the warp is the identity, the head absorbs any shift, and every restart would start at the
  same function and follow, to first order, the same path (on simulated data all 20 restarts
  then ended at one wrong optimum, 2.4 to 4.1 times the noise variance). Results:
  `verification/smooth_warp.py`. The NumPy reference does not cover this warp yet.

## Both models

* **Head.** Each phase enters as a sine and cosine pair. The coefficients are solved by ridge
  least squares (`ridge`, default `1e-4` in `Twist` and `1e-6`
  in `SeasonalTwist`) at every step, and training differentiates through
  the solve. The intercept is not penalised.
* **Loss.** Mean squared error on standardised `y`, plus optional penalties: a ridge on every
  log-exponent (`lambda_exponent`, default 0), the layer ridges above, and an aliasing penalty
  (`alias_penalty`). Because `y` is standardised, penalty weights do not depend on its units.
  Predictions and `diagnostics_["mse"]` are in the original units.
* **Switching units off** (`unit_penalty`, in `Twist` with Rprop). The objective becomes
  `rmse + lam * sum_k r_k`, with `r_k` the amplitude of unit k and
  `lam = unit_penalty * sqrt(log(n / 0.1) / n)`. In white noise with standard deviation s, a
  given frequency has an amplitude above `2 s lam` with probability `exp(-n lam^2)` (for
  `unit_penalty=1`, 0.1 / n), so over the n / 2 frequencies noise passes with a chance of at
  most 5%. Autocorrelated errors, and the search over exponents and shifts, make it more likely.
  Using the RMSE, not the MSE, makes `lam` free of the noise level. The units that stay on are
  refitted with the ridge alone. Units with the same phase share an amplitude at no extra cost,
  so the penalty leaves duplicates on. They are dropped after training, one at a time: the unit
  whose removal raises the MSE least, while this is below `2 lam^2 MSE`, what a noise peak of
  amplitude `2 s lam` explains. See `verification/switch_off.py` and `duplicates.py`.
  **Autocorrelated errors.** `lam` assumes white noise. In a similar search for harmonics the same
  limit added false terms to 4-7% of the series with an autocorrelation of 0.3 and to 55-62% with
  0.8 (`verification/limit_size.py`), so units that stay on are not evidence of a cycle.
* **Level** (`level`, `span`). With `"lowess"` or `"supsmu"`, `y = level + network`, the level
  with a coefficient of 1: smooth `y`, fit the network to the rest, smooth `y` less the network,
  and fit once more from there (one restart; the first fit is in
  `diagnostics_["first_pass"]`). Outside the sample the level is flat. `lowess` runs without its
  robust iterations, which would take seasonal peaks for outliers. On a sine, a window of one
  cycle leaves 45% of it in the level with `lowess` and nothing with `supsmu`; 1.75 cycles leave
  2% with `lowess`, and forecast better than one cycle in the comparison. `Twist` finds the
  longest cycle from the periodogram of the differences of `y`; without one, the window is two
  thirds of the sample. With 1000 hours, a weekly cycle on a random walk was found in 13% of
  simulated series, so set `span` where the cycle is known.
  With `"diff"`, the network is differenced too: `y(t) - y(t-1) = drift + g(t) - g(t-1)`, over
  the observations one time step apart. The drift is estimated and then left out, so forecasts
  are `y(T) + g(T+h) - g(T)`. Differencing multiplies a cycle of period m by `2 sin(pi / m)`
  (0.037 for m = 168), so the ridge and `unit_penalty` act on the amplitude of the changes a
  unit makes; otherwise they would shrink slow cycles far more than fast ones.
  Differences suit short horizons: forecasts start from a single observation with its noise, and
  an error in the slope of a slow unit would add up over the horizon (not tested). In the comparisons they
  were worse on average than lowess, and than no level in `Twist`.
  In-sample errors are not comparable
  between levels: a smoother sees both sides of every observation. See `verification/level.py`.
  `SeasonalTwist` uses `"lowess"` by default. It knows its longest period m, so nothing has to be found: the window of `lowess`
  is that of the trend in R's `stl(s.window="periodic")`, the next odd number from 1.5 m, and
  that of `supsmu` is m. The network is trained once; after the second smoothing only the head
  is solved again, which was as good as training again. See `verification/seasonal_level.py`.
* **Training.**
  1. Full-batch Adam with gradient clipping (`lr=0.01`, `n_steps=2000`, `clip=10`). For the
     first `stage1_fraction` (25%) of the steps, exponents and shifts are held fixed.
     `SeasonalTwist` has no stage 1: its only trained parameters are the exponents and
     shifts, so all of its steps are active.
     `optimizer="rprop"` replaces Adam by Rprop (first step `lr=1e-4`), which steps by the signs
     of the gradients with a step size per parameter and keeps the parameters of `Twist` within
     wide limits. It trains much better with fast cycles, where Adam's steps are too large, but
     with 16-8 units it overfits: lower in-sample errors in all nine test cases and holdout
     errors 43% higher over five origins (branch `optimiser-steps`).
  2. An L-BFGS polish (`lbfgs=True`, `lbfgs_iter=200`), kept only if the objective improves.
* **Restart screening** (`SeasonalTwist`). All restarts run for `screen_steps=200` Adam steps,
  then only the `n_finish=2` with the lowest objective are finished. From the same 20 starts
  this gave the same fit as finishing all of them in 26 of 27 cases, 5 to 7.5 times faster. The
  exception was Taylor's demand in differences with too few harmonics (MSE 3% higher, holdout
  RMSE 15% higher): its best restart took the lead only between steps 400 and 600.
  `screen_steps=None` finishes every restart, and is the default in `Twist`, where screening
  is untested. See `verification/screening.py` and `verification/screening_compare.py`.

  The fit runs `n_restarts=20` restarts and keeps the best. Within a restart the best iterate
  is kept.
* **Natural parameters.** `get_params()` and `set_params()` read and write the parameters as
  plain arrays. `fit(..., start=params)` starts from given values, and `refit_head()`
  re-solves the head on new data.
* **Diagnostics** (`model.diagnostics_`, `model.report()`): the loss path and final
  parameters of every restart, the range of each phase, the floor hits under `z`, and the
  largest phase change per time step compared with `pi`. A change above `pi` means aliasing.
  In the general model it is the derivative of each phase with respect to time alone, times
  the gap to the next time point; in the seasonal model it is the advance within the current
  cycle.
