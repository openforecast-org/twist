# TWIST: implementation details

This page holds the details that the README leaves out. The notation follows the README:
`w_j` for warped positions, `g_i` for phases, and `c_0`, `c_{1,i}`, `c_{2,i}` for the head.
In the code the head coefficients are `c0`, `a` and `e`, and the seasonal multipliers
`n_{i,j}` are `N`.

## Cross-sectional model (`twist.Twist`)

**Inputs.**

* A feature is scaled to `[-(1-eps), 1-eps]` with the training minimum and maximum (clipped
  at prediction time) and enters as two inputs, `theta / pi` and `(pi - theta) / pi`, with
  `theta = arccos(x)`. The mirror lets positive weights express both increasing and
  decreasing dependence.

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
  `twist.Positivity`. It is used for `A`, `w` and, normalised, for `p`.

**Growing the layer** (`hidden="auto"`, the default; `twist/growth.py`). One hidden layer, built
unit by unit:

1. A new unit starts as the pattern that explains most of the residuals, next to the units that
   are there: a wave of 1/4 to 3 cycles in the angle of one feature, plain or bent
   (`d` = 0.5, 1, 2), or a wave in the angles of two features, added or subtracted.
2. All units are trained again by Levenberg-Marquardt on their weights and exponents, with the
   head solved at every value (variable projection, Kaufman's approximation). Weights may be
   exactly zero; exponents stay in [0.1, 10].
3. The number of units is the one with the lowest MSE in five-fold cross-validation. The folds are
   random and scaled on their own training rows. Growth stops after 4 units without an
   improvement, or at 30. Then the layer is grown on the whole sample. No units is a possible
   answer: the mean of `y`.

There are no random starts; `seed` only sets the folds. The trace is in
`diagnostics_["search"]["mse"]`. Cross-validation assumes exchangeable rows: for time series or
grouped rows it is too optimistic.

In `verification/cross_section.py` (eight real and seven simulated data sets, ten random splits
each, 80% for training), the ratio of the holdout RMSE to that of the alternatives is, as a
geometric mean over the data sets with its 95% interval:

| to | all 15 | 8 real | 7 simulated | better on |
|---|---|---|---|---|
| one layer of 16 with `unit_penalty=1` (up to 0.16.0) | 0.91 (0.87-0.95) | 0.92 (0.85-0.99) | 0.90 (0.85-0.96) | 15 of 15 |
| 16-8 with Adam (the previous default) | 0.70 (0.60-0.81) | 0.66 (0.49-0.90) | 0.73 (0.69-0.79) | 15 of 15 |
| linear regression | 0.69 (0.56-0.84) | 0.73 (0.53-1.02) | 0.63 (0.46-0.87) | 13 of 15 |
| GAM without interactions (mgcv) | 0.86 (0.75-0.99) | 0.96 (0.90-1.02) | 0.76 (0.56-1.03) | 11 of 15 |
| random forest | 0.81 (0.71-0.94) | 0.92 (0.80-1.08) | 0.70 (0.56-0.89) | 12 of 15 |

On the real data alone the differences to the GAM, the random forest and linear regression are
within the uncertainty. The random forest was better on three real sets (Boston, cpus, mpg). The GAM had no
interactions and the forest was not tuned. The pairs of features and the simulated interactions are
of the same kind, which favours growth there.

**Given widths** (`hidden=(16, 8)`). The units start between 0.5 and `max_cycles` cycles over the
data (default 10) with random weights, and are trained by gradients with restarts, see
[Training](#both-models).

## Time-series model (`twist.TwistTS`)

* With `warp="tan"` (the default since 0.36.0), for cycle `j` with period `m_j`, shift `tau_j` and
  shape `k_j > 0`:

      psi_j(t)  = pi (t + tau_j) / m_j          the input rotation; one cycle is pi
      psi'_j(t) = atan(k_j tan(psi_j(t)))       the warp, from -pi/2 to pi/2
      g_i(t)    = 2 sum_j n_{i,j} psi'_j(t)     the phases, n_{i,j} fixed whole numbers

  so harmonic `n` of a cycle is `cos(2 n psi'_j)`, `sin(2 n psi'_j)`, and a cross term takes a
  whole-number sum of the angles `2 psi'_j`.
* With `warp="power"`, `u_j = ((t + tau_j) mod m_j) / m_j`, `w_j = u_j^d_j` (exactly 0 at
  `u_j = 0`) and `g_i = 2 pi sum_j n_{i,j} w_j`.
* Restart `r` of `R` starts clock `j` at `tau_j = m_j * (q + 0.5) / R` (less `m_j / 2` with "tan",
  so between `-m_j / 2` and `m_j / 2`), evenly spread over the
  cycle in an order shuffled independently for each clock. `off_grid=True` moves any start
  that puts a sample exactly on a cycle boundary by half a sampling step.
* Each shift is learned as a fraction of its period, `tau_j = m_j * phi_j`
  (`shift_units="period"`, the default), so the optimiser moves every clock by the same share
  of its cycle; with `"time"` a yearly shift could move only about 17 hours during Adam.
  `get_params` and `set_params` give `tau_j` as `t0`, in time units.
* **The tan warp and its shift** (the form above since 0.38.0; `"power"` was the default until
  0.35.1). The warp is computed as `atan2(k sin(psi), cos(psi))`, with whole cycles taken off `psi`,
  so `tan` is never evaluated at its pole. It equals `psi` at `k = 1`. Its slope is `k` at `psi = 0`,
  that is at `t = -tau` and every `m` later, and `1/k` half a period away, and it is smooth
  everywhere, so the fit has no kink. For `k < 1` the cycle is stretched most (the warped angle
  moves slowest) at `t = -tau`; for `k > 1` it is squeezed most there and stretched most half a
  period away. `(k, tau)` and `(1/k, tau + m/2)` give the same fit, so of the two forms the one with
  `k < 1` has its shift at the time of most stretching. The code holds the clocks in cycles,
  `psi' / pi`, which is what `hidden_values()` returns first. Versions before 0.38.0 placed the
  zero of the clock half a period away: the same function, with `tau` larger by `m/2` and the
  opposite signs of the head coefficients of terms whose `n_{i,j}` add up to an odd number.
  Parameters saved by them are not converted.
* **Starting shape of the tan warp.** Restarts start at `k = 1/2`: at `k = 1` the warp is the identity, the head absorbs any shift, and every restart would start at the
  same function and follow, to first order, the same path (on simulated data all 20 restarts
  then ended at one wrong optimum, 2.4 to 4.1 times the noise variance). With `fix_exponents=True`
  the warp is held at `k = 1`, the identity. Results:
  `verification/smooth_warp.py`. The NumPy reference does not cover this warp yet.
* **Centred waves with `warp="tan"`** (0.37.0; also in `TwistGlobal`). Under a warp the sines and
  cosines of a cycle do not average to zero over it. With "tan" their mean has a closed form, and
  the head's columns are the waves less this mean, so the cycles average to zero over whole cycles
  and `c_0` is the mean level (of `y` less `level_` where a smoother is used; with
  `smoother="twist"`, `c_0 + b t` is the trend without a part of the cycles). `exp(2 i psi')`
  is a Moebius map of `z = exp(2 i psi)`, analytic inside the unit circle, with the value

      rho = (1 - k) / (1 + k)

  at `z = 0`; so `exp(2 i n psi')` has the mean `rho^n`: `cos(2 n psi')` has the mean `rho^n`
  and `sin(2 n psi')` the mean 0, whatever the shift (a shift only moves the start of the average
  over the cycle). It is differentiated in training. A cross term `2 (n_1 psi'_1 + n_2 psi'_2)` has the mean
  `rho_1^|n_1| rho_2^|n_2|` over independent phases of its clocks. When one period divides the
  other (24 and 168) the phases are not independent: the mean over the longer cycle is still this
  product when `n_1` and `n_2` have the same sign, but differs when the signs are opposite (by up
  to 0.07 times the amplitude in the cases tried, k from 0.4 to 3), and `c_0` carries that
  remainder. The waves of the trend clock are not centred. The ridge weights and the intercept,
  which is not penalised, are as without centring, so it moves `c_0` (or the level), not the
  minimum of the objective or its fitted values. With `warp="power"` nothing is centred and `c_0`
  also carries minus the mean of the cycles. Coefficients `c0` saved under "tan" before 0.37.0
  are on the old convention and are not converted. The search of `harmonics="auto"`
  (`twist/search.py`) works with the waves as they are: its heads are centred by the sample and its
  forecasts do not depend on the convention.
* **harmonics="auto"** (`twist/search.py`). Terms are added one at a time, the one that lowers
  the in-sample MSE most first, with the warps trained so far ("warped") or without them
  ("plain"), and the way and number of terms with the lowest forecast MSE over four rolling
  origins are kept. The warps are trained by least squares with the head solved for every warp and
  exact derivatives (variable projection, Golub and Pereyra 1973; differences with `"rw"`). The forecasts cover the longest searched cycle; the sample must hold more
  than three of every searched cycle (3 cycles plus 3 sampling steps), else `fit` raises a
  ValueError that names the periods: with fewer cycles the data cannot separate the level from
  the cycle, and there is no fallback. Such a cycle's harmonics are then the user's choice:
  `harmonics` takes one entry per clock, a number (or list of numbers) or `"auto"`, for example
  `["auto", "auto", 3]` for periods `(24, 168, 8766)` on two years of hourly data. Only the
  clocks marked `"auto"` get new harmonics; the given ones, and the given `cross_terms`, are in
  every fit of the search (every origin and both ways, their warps trained with the others) and
  in the final fit, and the origins come from the longest searched cycle (here a week). Cross
  terms are searched among the searched clocks only: none involving a clock with given
  harmonics is added (give it in `cross_terms` if wanted). The REML of the Whittaker level
  takes harmonics 1 ... min(floor(m_1 / 2), m / 2) of every period as fixed effects (m_1 the
  shortest period; 12 until 0.30.x) whatever `harmonics` says, so given harmonics up to that cap
  are among its unpenalised columns. A list of only `"auto"`
  is `"auto"`, and a list of only numbers is no search; both fit exactly as before.

* **Hidden layer** (`hidden`, since 0.39.0; `twist/hidden.py`; `None` by default, and then nothing changes).
  Nodes above the waves of layer 1 let the shape of one cycle follow another:

      x(t)      = (sin 2 n psi'_j(t), cos 2 n psi'_j(t))    the signals, n = 1, ..., H_j, every cycle j
      s_q(t)    = sum_i w_{q,i} x_i(t)                      the mixture of node q
      node_q(t) = g(s_q(t))
      s_hat(t)  = c_0 + waves of the terms and of all signals + sum_q h_q node_q(t)

  The waves in the head are centred as above, the signals inside the nodes are not. The square of a sum holds
  the products of its parts, `4 a b = (a + b)^2 - (a - b)^2`, which is what cross terms are, so few
  nodes can stand for many cross terms.
  * *Activations.* `"square"`: `g(s) = s^2`, `w` of length 1, as the head takes the scale. No offset:
    `(s + b)^2` differs from `s^2` by columns of the head. `"power"`: `g(s) = (1 + s)^d`.
    `"tan"`: `g(s) = (2 / pi) atan(k tan(pi s / 2) + c)`, computed as
    `atan2(k sin(a) + c cos(a), cos(a))`, `a = pi s / 2`, so that neither the value nor a slope has a pole
    at `s = +-1` (the slope there is `1 / k`). For these two `w = p - q`, where `(p, q)` are positive and
    add up to 1, as if every signal came with its mirror image, like the two angles of a feature in `Twist`;
    so `s` lies in (-1, 1). Limits as in `Twist`: `d` and `k` in [0.1, 10], `p` and `q` from 1e-9; `c` in
    [-10, 10]. At `d = 1`, and at `k = 1`, `c = 0`, a node is in the head already. The location `c` is needed:
    without it `g` is odd and has no part in `s^2`, so no product of two signals.
    **Only `"square"` has been evaluated on forecasts.** The other two are tested for correctness alone; in one
    trial fit most of their starts still lowered the training objective after 200 steps.
  * *Signals.* `hidden_harmonics` gives `H_j`. By default up to 4 per cycle and up to 2 for the longest of
    them, never above a cap: below half the observations per cycle for the shortest cycle, half the ratio
    to the next shorter cycle for the others, and at least 1. This gives 4, 3, 2 for (24, 168, 8766) and 3, 2 for
    (7, 365.25), the numbers that were evaluated; the rule for other periods is untested.
  * *Fit.* Layer 1 is fitted as without the hidden layer, then its clocks and the `alpha` of its level are held.
    A cycle that has no harmonics there (0 in `harmonics`) is left out of that fit, and its clock is not
    warped; so a year that repeats too few times for `"auto"` can still feed the nodes. The nodes minimise the mean
    squared one-step error at that `alpha` plus the ridge, with the head, the starting level and the
    drift solved for every value of the weights (with `smoother=None`: the squared error about a
    constant). The ridge weight of a node is twice its mean square, that of a wave the mean square of its sine and
    cosine added. Levenberg-Marquardt with exact slopes (variable projection), up to 200 steps, stops at
    a relative gain of 1e-7. Then the level is computed again from `y` less the seasonal part.
  * *Starts.* `hidden_starts` (4) starts are trained in one computation, all at the final number of nodes. With
    `q` the errors of the model without nodes passed back through the filter of the level, `w' M w`,
    `M = sum_t q_t x_t x_t'`, says how well the square of `w'x` fits these errors. Start 1 takes the eigenvectors of
    `M` with the largest eigenvalues, start 2 those with the smallest, the others random directions. The
    forecasts are averaged over the starts: `a`, `e` and `c0` are averages, and `get_params()["hidden"]` keeps
    `w` (starts x nodes x signals, sines first), the shapes and `h` of every start.
    `diagnostics_["hidden"]` has the objectives, steps, reasons to stop and heads of the starts.
  * The weights of the nodes are not unique: other nodes can span the same space or fit nearly as well. Do not
    read them one by one.
  * `refit_head` solves the head again on `y` less the stored level, without the filter, so on the training
    sample it changes a model with a hidden layer slightly.
  * Not available: several hidden layers (`NotImplementedError`), features `X`, other smoothers, `TwistGlobal`
    (it has no such argument).

  Record of the design and its evaluation: `claimset-code/twist-interactions/results/hidden_layer_package.md`. The NumPy
  reference (`tests/REFERENCE_SPEC.md`) does not cover this layer.

* **Features** (`fit(t, y, X)`; `twist/features.py`). `y = level + cycles + features`, the features
  as units grown as in `Twist`. A smoother applied to `y` first would take slow effects, such as
  that of temperature, into the level. So `y`, the waves of the units and the waves of the cycles all
  go through the same smoother `S`, and `(I - S) y` is fitted by `(I - S) Z`; the level is
  `S (y - Z b)`. This is the estimator for partially linear models of Robinson (1988, Econometrica)
  and Speckman (1988, JRSS B). With `"rw"`, differences take the place of `I - S`. With `"ses"` and
  `"theta"` (alpha held at that of the fit of the cycles), `S` is the filtered SES level with the start
  (and the drift) solved for every column, so `(I - S) z` is `1 - alpha` times the one-step errors of
  z less their projection on the start (and drift) columns: fitting `(I - S) y` by `(I - S) Z` gives the
  coefficients of ETS(A,N,N) with `Z` (and the drift) among its regressors at that alpha
  (Frisch-Waugh-Lovell); `tests/test_level_ses.py` checks it. The steps:
  1. Fit the cycles without the features, as above.
  2. Grow the units next to these cycles, whose warps stay fixed while their coefficients are
     solved again. The number of units has the lowest MSE over four rolling origins, a tenth of
     the sample apart, with a horizon of one longest cycle or a tenth of the sample, whichever is
     shorter. The warps are those of the whole sample, for every number alike.
  3. Fit the cycles again (with `harmonics="auto"`, search again) to `y` less the features, which
     they could have imitated. Train the units and solve the head once more next to them.

  In `verification/ts_features.py` (default level and harmonics, features known over the holdout) the
  ratio of the holdout RMSE is, with 95% intervals over origins or draws:

  | series | to no features | to linear effects | to the true effect known |
  |---|---|---|---|
  | Victoria's demand, hourly (10 origins) | 0.69 (0.57-0.83) | 0.84 (0.67-1.04) | |
  | Victoria's demand, daily (10 origins) | 0.50 (0.41-0.60) | 0.45 (0.35-0.58) | |
  | UK road casualties, monthly (6 origins) | 1.08 (0.91-1.27) | 0.96 (0.68-1.36) | |
  | simulated: temperature, quadratic | 0.50 (0.38-0.67) | 0.51 (0.43-0.61) | 1.01 (0.96-1.07) |
  | simulated: linear | 0.52 (0.40-0.69) | 0.99 (0.94-1.03) | 1.00 (0.94-1.08) |
  | simulated: holidays | 0.59 (0.49-0.71) | 0.93 (0.86-1.01) | 1.00 (0.96-1.04) |
  | simulated: interaction | 0.49 (0.43-0.56) | 0.47 (0.40-0.56) | 0.97 (0.93-1.01) |
  | simulated: irrelevant features | 0.99 (0.96-1.02) | 0.99 (0.98-1.00) | 0.99 (0.96-1.02) |
  | simulated: irrelevant features that wander | 1.07 (0.98-1.16) | 1.05 (0.96-1.16) | 1.07 (0.98-1.16) |

  Units were added in 2 of 10 series with irrelevant features and in 5 of 10 with those that
  wander. The NumPy reference does not cover features in `TwistTS` yet.

## Global model (`twist.TwistGlobal`)

Many series that share the time unit and the periods, in long form: `fit(t, y, series)`,
`predict(t, series)`. Series may differ in length and start, and have gaps; missing `y` are
dropped. For series i,

    y_i(t) = l_i(t) + s_i * (c0_i + W_i(t) (b + delta_i)).

* **Per series:** the level l_i (by `smoother`, as in `TwistTS`, estimated again after the
  fit), the scale s_i (standard deviation of y_i - l_i, so that no series weighs more for its
  units), clock shifts t0_i (one per period), the intercept c0_i and a deviation delta_i
  from the common head. With `smoother="rw"` everything is fitted to the changes of every
  series between its own observations one time step apart (never across series), as in
  `TwistTS`: s_i is the standard deviation of the changes, W_i(t) - W_i(t-1) takes the place of
  W_i(t), c0_i is the drift (estimated, then left out), the ridge on b weighs every unit by its
  mean power in the pooled changes, and the starts, the grid of the shifts, the rounds and GCV
  are the same on the changes. The forecasts are y_i(T_i) + s_i (W_i(T_i+h) - W_i(T_i))
  (b + delta_i) from the series' last observation T_i; with `transform="log"`, of log y.
  There is no amplitude per series (before 0.23.0, b_i = alpha_i b +
  delta_i): with the shift, alpha_i and delta_i were redundant (a shift rotates each sine and
  cosine pair, delta can rotate and scale), which left shifts unidentified at small lambda and
  allowed the common shape inverted (alpha_i < 0). A series without the cycle flattens its
  seasonal part through delta_i alone, against the lambda shared by all series.
* **Shared:** the multipliers, the warp exponents and the common head b. W_i(t) holds the sines
  and cosines of the phases at the series' own clocks, with `warp="tan"` less their means over
  whole cycles (as in `TwistTS`; the same for every series, since the shifts do not enter), so
  c0_i is the mean of the standardised series.
* **Heads.** Given the phases, the heads minimise the pooled sum of squared errors of
  z_i = (y_i - l_i) / s_i plus lambda * sum_i |delta_i|^2 (and the tiny `ridge` on b): one
  linear ridge problem, solved in closed form through the Schur complement of the per-series
  blocks (c0_i, delta_i) for b. lambda = inf gives delta = 0 (b common, c0_i per series);
  lambda = 0 gives a head of its own to every series. A shift is identified through the common
  head only: at small lambda delta_i can stand in for it (harmless for forecasts).
* **Moments and merged rows** (0.35.0). The heads need only the moments of every series:
  X'X, X'z, z'z and the number of observations, X = [1, W]. Rows of a series at the same
  position of every cycle (equal t mod m for every period m, compared exactly) have the same X
  whatever the shifts and warps, so they are merged into one row with their mean zbar and count
  n: X'X = sum n x x', X'z = sum n x zbar, and the sum of squared errors is
  sum n (zbar - fit)^2 plus the sum of squares within the positions, a constant. N stays the number
  of observations. Objective, gradient, heads and GCV are those of all rows up to rounding; ten
  hourly series of two years (175,200 rows) with periods 24 and 168 need 1,680 rows.
  The merge is used for the grid of the shifts, the training and GCV; the level, the final
  heads and the diagnostics of the head use all rows. It applies when all periods are whole
  numbers and some position repeats within a series, with every `smoother` except `"rw"` (its
  rows are changes) and `"twist"` (its trend columns differ between the rows of one position).
  Otherwise all rows are used, as before. Where the training stops before it has converged,
  rounding moves the point where it stops, so fits differ slightly from those before 0.35.0, as
  they do when the rows are given in another order.
* **Training.** The shifts and exponents are trained by L-BFGS on this loss divided by N, the
  heads solved again at every evaluation (variable projection); no Adam steps:
  1. every series is aligned by the phase of its own first harmonic of each clock (least
     squares on a constant, sine and cosine), which puts the first harmonics of all series in
     phase with a positive amplitude;
  2. 10 starts: the aligned shifts plus a common shift spread over the cycle (as the starts of
     `TwistTS`), the warps at k = 1/2 (d = 1 for "power");
  3. in every start the shift of every series (one clock at a time) is chosen on a grid of 48
     points over the period, the shared shape (warps, multipliers, common head b) held and the
     series fitted by c0_i alone; then 20 iterations of L-BFGS;
  4. the best `n_finish` (2) starts by the objective are trained: L-BFGS, then the grid again,
     now with the series' whole head (c0_i, delta_i) at the current lambda, and
     L-BFGS again while the grid moves a series (at most 3 trainings); the best is kept.
  A series moves on the grid only to a point that lowers its loss and lies more than one grid
  step away. Without the grid, a series could stay in a local optimum with its shift about
  half a cycle off (the inverted shape, then alpha_i < 0). With `lbfgs=False` the
  trainings are `n_steps` Adam steps; `n_restarts`, `screen_steps`, `lr` and `optimizer` are
  not used.
* **lambda** by generalised cross-validation given the trained phases (training runs at
  lambda = 1; at the chosen value the grid and the trainings of step 4 are run again). The
  grid is even in
  log(lambda) = logit(w), where w = lambda / (1 + lambda) is the weight of the penalty in
  (1 - w) loss + w penalty: 19 values 10^-3 ... 10^6 and both ends, w = 0 (lambda = 0, a head
  for every series) and w = 1 (delta = 0, the common head, solved without delta).
  `diagnostics_["weight"]` gives the chosen w.
* **harmonics="auto"**: the growth rule of `TwistTS`, one term for all series at a time,
  chosen and stopped by the rolling-origin error pooled over the standardised series. A list
  with `"auto"` entries searches those clocks only, as in `TwistTS`. A series with too few cycles
  of a searched period takes no part in the search; if no series has enough, ValueError.
* **transform="log"** fits log y and forecasts exp of it (no bias correction).
* **Diagnostics** (after the fit, not used in it): `diagnostics_["lambda"]`, `["gcv"]`, the
  per-series effective degrees of freedom of the head `["edf"]`, and
  `["kappa"]` = tr(I_g) / tr(I_i) with I_i = W_i' W_i and I_g = sum_j I_j, how many times more
  data inform the common head than the series alone (sum_j n_j / n_i).
* With one series it is `TwistTS` up to the placement of the tiny ridge (on b, and lambda on
  delta, instead of on the head).

The decisions where the design was silent are in `verification/global_plan.md`
("Implementation decisions").

**Trend clock** (`smoother="twist"`; 0.30.0, a calendar clock with partial pooling). As in
`TwistTS` (frozen, not warped, `trend_slope`), with the trend clock on the panel's calendar:

    y_i(t) = s_i * (a_i + b_i u(t) + P_i(t) (beta + gamma_i) + W_i(t) (b + delta_i)),
    u(t) = (t - start) / M,  P_i = [sin and cos of 2 pi k min(u(t), u(end_i)), k in the trend terms].

* **Calendar.** `start` is the panel's first time, `M = 2 n` with n the panel's span: one clock
  for all series. Series may start and end at different times. No level (`l_i = 0`).
* **Frozen at the series' own end** (0.34.0; before, series with different ends were refused).
  `end_i` (`level_[i]["end"]`) is the last observed time of series i: beyond it its trend waves
  stay at their values at `end_i` and its line continues with the slope `b_i` times the factor of
  `trend_slope`. So a series that stops before the panel is forecast from its own origin, not
  along the part of the trend that only the others have reached. In the sample `t <= end_i`,
  so the ends do not enter the fit, only the forecasts. The shared parameters (`beta`, `b`, the
  warps, the lambdas) are fitted to all series over the whole panel, hence also to observations
  of other series later than `end_i`: for a forecast made at `end_i` in real time, cut the
  whole panel there.
* `a_i`, `b_i` (`own_`; `c0_` is `a_i`, `slope_` is `b_i` per unit of t) are per series and
  unpenalised: they form the per-series block of the closed-form head with the seasonal
  deviations.
* **Partial pooling** (`trend_pooling=True`, default). The trend waves are shared columns, as
  the seasonal ones: `beta` (`beta_`) is common and, as `b`, in the units of the standardised
  series (so scaled by `s_i`); `gamma_i` (`trend_delta_`) is the series' deviation, under the
  penalty `lambda_T |gamma_i|^2`; `trend_coef_` = `beta + gamma_i`. This is the varying-
  coefficient model of Gelman & Hill (2007, *Data Analysis Using Regression and
  Multilevel/Hierarchical Models*, ch. 12): `lambda_T` = infinity is complete pooling (one
  trend shape), 0 no pooling, and in between a short series is pulled to `beta` more than a
  long one, since its own data say less. The same closed-form solve (Schur complement for
  `(beta, b)`), the same GCV as `lambda`.
* **A lambda of its own for the trend.** `lambda_trend_` is chosen separately from the seasonal
  `lambda_`: in a multilevel model every batch of varying coefficients has its own variance
  (Gelman & Hill 2007, ch. 12), and seasonal shapes and trends need not be shared to the same
  degree; with one lambda, unrelated trends would pull the seasonal pooling down with them, or
  a common seasonal shape force a common trend. GCV, coordinatewise on the same grid: first one
  lambda for both (as before), then `lambda_trend_` given `lambda_`, then `lambda_` given
  `lambda_trend_` (63 evaluations instead of 441 for the full grid; `diagnostics_["gcv"]`,
  `["gcv_trend"]`, `["gcv_seasonal"]`, `["lambda_trend"]`). The rounds of shifts and training
  are run again at the chosen pair.
* **K.** The trend terms are shared; their harmonics are at most the panel's `K_max` (the
  Rayleigh limit of the panel's span; a number above it is a ValueError, "auto" drops them).
* **Per-series band.** Series i estimates its deviation (or, without pooling, its trend
  coefficient) for calendar harmonic k only if `1 <= k M_i / M <= K_max_i`, M_i = 2 n_i and
  `K_max_i` from its own span: the band of frequencies its own trend clock in `TwistTS` would
  have, from half a cycle over its span to its Rayleigh limit. Outside the band the
  coefficient is 0 (the series follows `beta`). A series spanning the panel has the band
  1..K_max. The lower end matters: with the clock frozen, a trend wave that covers less than
  half a cycle of a series is nearly collinear with its line, and an unpenalised deviation there
  cancels against `b_i` in the sample and leaves `b_i` wrong in the forecasts. Capping by the
  index alone (`k <= K_max_i`) did that: on the "common" panels below (`lambda_trend_` chosen 0
  in two of ten), the short series' mean RMSE was 17.4, with 56 and 115 in those two.
  `level_[i]["K_max"]` is `K_max_i`, `["K_max_panel"]` the panel's.
* **No pooling** (`trend_pooling=False`): the trend coefficients are the series' own block (the
  ridge `ridge * n_i`, as in `TwistTS`), within the same band; no `beta`, no `lambda_trend_`.
* **Search** (`harmonics="auto"`): as before, with every series' rolling origins on its own
  clock (M_i, frozen at the origin); a trend harmonic is a candidate when any series offers it
  and is added only to the paths whose sample resolves it (`k <= K_max` of the path), so a short
  series does not limit the others; trend harmonics above the panel's `K_max` are dropped.
* Scale `s_i`: the standard deviation of `y_i` less its least-squares line in t. It sets the
  units of `beta` for the series, which is a weak proxy of a trend's amplitude: a series whose
  trend is larger or smaller relative to its seasonal-and-noise sd gets `beta` at the wrong
  size, which its deviation corrects only within its band.
* `transform="log"`: the model is fitted to log y, so the trend is multiplicative.
* `"rw"` and `"twist"` are alternative values of `smoother`; they are not combined.
* The series are aligned for the starts by least squares on `[1, t, sin, cos]`.
* **Simulations** (`verification/trend_pooling.py`, results in
  `verification/results/trend_pooling.md`; 10 panels each, default settings): with a common
  trend, the short series (8 of 40 days) had a lower forecast RMSE pooled in 7 of 10 panels,
  but a higher mean (0.443 against 0.417 separate; 0.94 and 0.72 against 0.37 and 0.35 in two
  panels where `lambda_trend_` was small and `beta` took the short series' own fit); with
  unrelated trends the long series were not hurt (mean RMSE 0.364 pooled, 0.362 separate).

## Both models

* **Head.** Each phase enters as a sine and cosine pair. The coefficients are solved by ridge
  least squares (`ridge`, default `1e-4` in `Twist` and `1e-6`
  in `TwistTS`) at every step, and training differentiates through
  the solve. `TwistGlobal` holds the head fixed in the gradient instead, which gives the same
  slopes at the optimum. The intercept is not penalised.
* **Loss.** Mean squared error on standardised `y`, plus optional penalties: a ridge on every
  log-exponent (`lambda_exponent`, default 0), the layer ridges above, and an aliasing penalty
  (`alias_penalty`, in `TwistTS`). Because `y` is standardised, penalty weights do not depend on its units.
  Predictions and `diagnostics_["mse"]` are in the original units.
* **Smoother** (`smoother`, `span`, in `TwistTS`; the level or trend as in STL). Values: `"theta"` (default; 0.31.0, see **SES level and theta** below), `"ses"`, `"theta_msoe"`, `"drift"`, `"local"`, `"whittaker"`, `"lowess"`, `"supsmu"`, `"ma"`, `"rw"`, `"twist"` (see **Trend clock** below) or `None`, listed in the [wiki](https://github.com/openforecast-org/twist/wiki/Smoother-options). With `"lowess"` or `"supsmu"`, `y = level + network`, the level
  with a coefficient of 1: smooth `y`, fit the network to the rest, smooth `y` less the network
  and solve the head again, which was as good
  as training again. Outside the sample the level is flat. `lowess` runs without its
  robust iterations, which would take seasonal peaks for outliers. On a sine, a window of one
  cycle leaves 45% of it in the level with `lowess` and nothing with `supsmu`; 1.75 cycles leave
  2% with `lowess`, and forecast better than one cycle in the comparison.
  With `"rw"` (random walk, the level is the last observation), the network is differenced too: `y(t) - y(t-1) = drift + g(t) - g(t-1)`, over
  the observations one time step apart. The drift is estimated and then left out, so forecasts
  are `y(T) + g(T+h) - g(T)`. Differencing multiplies a cycle of period m by `2 sin(pi / m)`
  (0.037 for m = 168), so the ridge acts on the amplitude of the changes a
  unit makes; otherwise it would shrink slow cycles far more than fast ones.
  Differences suit short horizons: forecasts start from a single observation with its noise, and
  an error in the slope of a slow unit would add up over the horizon (not tested). In the comparisons they
  were worse on average than lowess.
  In-sample errors are not comparable
  between levels: a smoother sees both sides of every observation. See `verification/level.py`.
  With m the longest period, the window of `lowess`
  is that of the trend in R's `stl(s.window="periodic")`, the next odd number from 1.5 m, and
  that of `supsmu` is m. See `verification/seasonal_level.py`. The smoothers take the window
  as a share of the observations; it is the number of observations a span holds at the usual
  spacing (the median step between distinct times), so a gap in the times does not narrow it.
  Missing values of `y` (NaN) are dropped in `fit` and `refit_head`, leaving a gap.
* **Trend clock** (`smoother="twist"`, 0.29.0; `twist/ts.py`, `twist.search.trend_clock`). No
  smoother: `y = a + b t + T(t) + network + noise`, the trend `T` itself a TWIST clock.
  * `a` and `b` are columns of the head (`[1, waves, (t - start) / M]`), not penalised by the
    ridge; they are solved with the waves in the same variable projection, so nothing is fitted
    before the network and there is no REML.
  * The trend clock has period `M = 2 n`, n the length of the sample in time units
    (`t_max - t_min + step`, step the median step), and starts at `t_min`; its shift is fixed,
    not trained. Its position `u = (min(t, end) - start) / M` is not wrapped: it covers [0, 1/2)
    over the sample. **Frozen** (0.30.0): the clock stops at `end`, the last training time, so
    the trend waves are held at their last value in the forecasts, and only `a + b t`
    extrapolates. In the search of `harmonics="auto"` every training sample (one per rolling
    origin) has its own n, start, M and end (the clock is frozen at that origin's last training
    time). Before `start` the clock stays at 0.
  * **No warp** (0.30.0): the trend clock is `u` itself (d = 1), for every `warp`; it has no
    trained exponent (`level_["d"]` is 1). Before 0.30.0 d was trained with the other shapes;
    the diagnosis (`verification/results/trend_clock_diagnosis.md`) found d free and in effect
    unregularised (0.01 to 4.7 at n = 48), with d far from 1 turning the trend waves into high
    powers of u fitted by cancelling coefficients of size 120, which failed out of the sample.
    A trained warp for the trend clock (for example under a prior on log d) may be revisited.
  * **Why frozen.** Over the sample the trend waves cover half a cycle of their first harmonic,
    so continuing them is polynomial extrapolation: from the noise alone, the forecast sd of the
    fitted mean at n = 48 (m = 24, h = 1..24) is 0.48 noise sds for a line, 2.7 with one trend
    harmonic and 47 with two (the diagnosis). Holding the waves at their last value leaves the
    waves to describe the trend in the sample and the line to carry it forward, as a local
    level carries a smoother's last value.
  * **Slope of the forecasts** (`trend_slope`, 0.30.0): `"full"` (default) or `"half"`; the
    forecasts are the fitted trend at `end` plus `f b (t - end)`, f = 1 or 1/2. Half the slope
    is the theta method's choice (Hyndman & Billah 2003, *IJF* 19(2), the theta line's drift is
    half the slope of the regression line). It changes the forecasts only (and those of the
    origins of the search, which choose the harmonics); the fit is the same.
  * Harmonics `k = 1..K` of the trend clock enter the head as sine-cosine pairs (ridge as the
    other waves). The trend clock is the last clock: `N` has one more column, and the list form
    of `harmonics` may have one more entry for it (a number K, 0 for none, a list of
    harmonics, or "auto"). Without that entry (an int, or one entry per period) it is "auto".
    "auto" starts from no trend harmonic and offers the harmonics up to two above the highest
    one as candidates in the same growth search (by the same rolling origins) as the seasonal
    terms; when only the trend clock is searched the origins use the longest period, which
    then needs more than three cycles as usual. No cross terms with the trend clock
    (ValueError).
  * Upper limit (Rayleigh): harmonic k has frequency k / M; it is resolved from the lowest
    seasonal frequency 1 / m_max only if they differ by at least the Rayleigh resolution 1 / n
    of a record of length n (Priestley 1981, *Spectral Analysis and Time Series*, section 6.1):
    `k / (2 n) <= 1 / m_max - 1 / n`, so `K_max = floor(2 n / m_max - 2)` on unwarped
    frequencies, and 0 when that is negative (then the trend is `a + b t`). The search
    never offers more than the K_max of the sample it runs on; a number above the K_max of
    the whole sample is a ValueError. Two years of hourly data with an annual cycle give
    K_max = 2; with a weekly cycle as the longest, 206.
  * Forecasts: `a + b end + f b (t - end)`, the trend waves at their value at `end`, plus the
    cycles. `level_` holds `start`, `M`, `K_max`, `end` and `d` (1); `get_params()["b"]` is the
    slope per unit of t and `"c0"` the value of `a + b t` at `start`. `refit_head` keeps the
    clock of the fit (times after `end` are forecasts there too).
  * Features (`X`) are not available with it (ValueError): the trend clock would have to be
    refitted against them by the backfitting of the features, which is not designed.
  * On a simulated hourly series of 30 days (a line plus two slow waves, a daily cycle with two
    harmonics, noise sd 0.2; `tests/test_twist_trend.py`) the default fit (0.30.0) chose the
    trend harmonics 1, 3, 4, 5, 6, 8, 9, 10 and 12 (K_max = 58), recovered the trend with an
    RMSE of 0.032 in the sample, and its 48-hour forecast RMSE was 0.19 (0.29.x, trained warp,
    not frozen: harmonics 1 and 3, 0.015 and 0.18).
* **Whittaker level** (`smoother="whittaker"`, `twist/level.py`). The local level model
  `y_i = l(t_i) + e_i`, `e ~ N(0, s2)`, `l_j - l_{j-1} ~ N(0, s2 g_j / lambda)` over the sorted
  distinct times `tau_1 < ... < tau_n`, the gaps `g_j = (tau_j - tau_{j-1}) / step` in usual steps
  (the median step), with a diffuse (flat) prior on `l_1`. Let `w_j` be the number of observations
  at `tau_j` (0 if all are missing), `ybar_j` their mean, `SSW` the squares within times, `N = sum w_j`,
  `W = diag(w)`, `D` the n-1 x n difference matrix, `G = diag(g)` and
  `A = W + lambda D' G^-1 D` (tridiagonal). For fixed lambda the posterior mean of `l` is
  `lhat = A^-1 W ybar`, the minimiser of `sum w_j (ybar_j - l_j)^2 + lambda sum (l_j - l_{j-1})^2 / g_j`;
  it is the Kalman (fixed-interval) smoother of the model, one banded Cholesky solve
  (`scipy.linalg.cholesky_banded`), no recursion over time.
  *Restricted likelihood.* The joint density of `y` and `l` is
  `(2 pi s2)^-(N/2) exp(-Q / (2 s2))` times `(2 pi s2 / lambda)^-((n-1)/2) prod g_j^-1/2`, with
  `Q = SSW + sum w_j (ybar_j - l_j)^2 + lambda sum (l_j - l_{j-1})^2 / g_j`. `Q` is quadratic in `l`
  with Hessian `2 A`; integrating `l` over R^n (the flat prior on `l_1` makes this the diffuse
  likelihood) gives `(2 pi s2)^(n/2) |A|^-1/2 exp(-S / (2 s2))`, `S = Q(lhat)`. So, up to constants,
  `-2 log L(lambda, s2) = (N - 1) log s2 + S / s2 + log|A| - (n - 1) log lambda`, and with
  `s2 = S / (N - 1)` profiled out,
  `-2 log L(lambda) = (N - 1) log(S / (N - 1)) + log|A| - (n - 1) log lambda`. `log|A|` is twice
  the sum of the logs of the diagonal of the banded Cholesky factor. At lambda -> infinity
  the criterion stays finite (`|A| ~ lambda^(n-1) N` times the gap terms) and the level is flat.
  The diffuse start: `l_1` is not given a large finite variance; it is integrated with a flat
  prior, exactly as REML integrates a fixed effect, and the result equals the exact diffuse
  likelihood of Durbin and Koopman (2012), where the filter starts at the first observation with
  level `y_1` and variance `s2` and this first step does not enter the likelihood, up to a constant
  (`tests/test_level_whittaker.py` checks both, with gaps, NaN, irregular and repeated times).
  *The cycle.* Applied to y, this model takes the cycle for the level (lambda small). So the
  harmonics of the periods enter as fixed effects `Z b` (sines and cosines of harmonics
  1 ... min(floor(m_1/2), m/2) of every period m, m_1 the shortest period (0.31.0, the
  supervisor's rule, AC2 2026-12-22, for all the Whittaker smoothers; until 0.30.x the cap was 12,
  so results change where m_1 / 2 differs from 12 and binds, such as daily data with a weekly
  cycle, m_1 = 7, or a shortest period above 25 steps), centred, orthonormal; fewer if more than (N - 3)/2
  columns). Integrating `b` with a flat prior too (Harville 1974) gives
  `-2 log L(lambda) = (N - 1 - k) log(S / (N - 1 - k)) + log|A| + log|Z' M Z| - (n - 1) log lambda`,
  `M = W - W A^-1 W`, k the columns of Z, S the minimum of Q over `l` and `b`. The level is the
  smoother of `ybar - Z bhat`, `bhat = (Z' M Z)^-1 Z' M ybar`. lambda is chosen on a grid of 25
  points of log lambda over [1e-4, 1e8] and refined by Brent's bounded search; fewer than three
  observed times or a constant y give 1e8 (flat). In `TwistTS`, lambda is estimated at every
  smoothing (of y, then of y less the network, as the window of lowess is used); with features
  the smoother must be one linear map, so lambda is that of the fit of the cycles, held fixed, and
  the plain smoother (no harmonics; the cycles are fitted there) is used. `span` is not used.
  `level_["lambda"]` records it. Kitagawa and Gersch (1996), Harvey (1989).
* **Whittaker level with a trend** (`smoother="drift"`, `"theta_msoe"`, `"local"`; `twist/level.py`,
  `whittaker_trend`). `smoother="drift"`: the local level model with drift,
  `l_j = l_{j-1} + g_j d + eta_j`. With `l_j = d tau_j + r_j`, `tau_j = (tau_j - tau_1) / step`
  the time in usual steps and `r` a random walk, the drift is one more fixed effect beside the
  harmonics: lambda by the REML above with the columns `[Z, tau]` (k + 1 of them), `(bhat, dhat)`
  by GLS, the level `A^-1 W (ybar - Z bhat - tau dhat) + tau dhat`. Forecasts: the last level plus
  `dhat (t - t_n) / step`. `smoother="theta_msoe"` (the `"theta"` of 0.30.x and before, the default
  until 0.31.0; internally the pair ("whittaker", "theta")): the same fit and level, forecasts with `dhat / 2`
  (the Theta method is exponential smoothing with half the OLS slope as drift; Hyndman and
  Billah 2003). `smoother="local"`: the local linear trend model `l_j = l_{j-1} + g_j b_{j-1} + eta_j`,
  `b_j = b_{j-1} + zeta_j`, `var(eta_j) = s2 g_j / lambda1`, `var(zeta_j) = s2 g_j / lambda2`, `l_1`, `b_1`
  diffuse. With the states interleaved, `x = (l_1, b_1, ..., l_n, b_n)`, the posterior mean minimises
  `sum w_j (ybar_j - l_j)^2 + lambda1 sum (l_j - l_{j-1} - g_j b_{j-1})^2 / g_j + lambda2 sum (b_j - b_{j-1})^2 / g_j`,
  whose matrix `A = H' W H + P` (H picks the levels) has two bands above the diagonal: one banded
  Cholesky solve gives the Kalman smoother of the model (the penalty `lambda1 sum (Delta l)^2 +
  lambda2 sum (Delta^2 l)^2` on the levels alone is not this model: under it `Delta^2 l` is an
  MA(1), not banded). Forecasts: the last level plus the smoothed last slope `b_n (t - t_n) / step`,
  the Kalman forecast. REML as above with `N - 2 - k`, `log|A|` from the banded factor and
  `- sum log(lambda1 / g_j) - sum log(lambda2 / g_j)` from the prior (`- (n - 1) log lambda` and the
  gap terms dropped for the drift model): the two criteria then join, the drift model being the
  limit lambda2 -> infinity. The search: a 7 x 7 grid of (log lambda1, log lambda2) over [1e-4, 1e8]^2
  and the drift model (lambda2 = infinity, exactly) at the same lambda1, then Nelder-Mead within
  the neighbouring grid cells and Brent on the boundary; the lower criterion wins. At lambda1 = 1e8
  the model is practically the smooth trend (integrated random walk), and with lambda2 = infinity
  as well a straight line. `level_["slope"]` holds the forecast slope per unit of t,
  `level_["lambda2"]` lambda2. For gaps the disturbance variances are proportional to the gap (a
  simple discretisation). The level and slope are linear in y for fixed lambdas: with features
  the lambdas of the fit of the cycles are held and the plain smoother (with the drift column or
  the slope states, without harmonics) is used. Before the first time the level is flat.
  `tests/test_level_trends.py` checks both against a Kalman filter and disturbance smoother with de
  Jong's (1991) augmented diffuse start. Details and the comparison in `verification/level_plan.md`.
* **SES level and theta** (`smoother="ses"`, `"theta"`; 0.31.0, `twist/level.py`, `ses_fit`).
  `"theta"` is the default from 0.31.0 and replaces the Whittaker theta (now `"theta_msoe"`); this
  changes the default's results. ETS(A,N,N) with regressors (Hyndman, Koehler, Ord & Snyder 2008):
  `y_t = l_{t-1} + d tau_t + H_t b + e_t`, `l_t = l_{t-1} + alpha e_t`, `tau_t` the time in steps
  and `H` the model's own harmonic columns; `"ses"` has no `d`. A regressor `tau` is the same as a
  drift in the state equation (`l_t = l_{t-1} + d + alpha e_t`, shift the level by `d tau`), so this is
  SES with drift, the theta method in single-source-of-error form (Hyndman & Billah 2003, *IJF*
  19(2)). For a given alpha the one-step errors are linear in `(l0, d, b)`: `y`, `tau` and the
  columns of `H` are filtered once (`scipy.signal.lfilter`, the recursion `p_t = (1 - alpha)
  p_{t-1} + alpha z_{t-1}`), the start enters as the column `(1 - alpha)^t`, and least squares on
  them is the exact maximum likelihood (the GLS) of `(l0, d, b)` given alpha, the errors being the
  innovations. alpha minimises the one-step MSE over [1e-4, 1 - 1e-4] (Brent, bounded). The level
  at `t_i` is the filtered level of `y - tau d - H b` plus `tau_i d` (one linear filter, no loop in
  Python); forecasts are the last level plus `d / 2` per step (`level_["slope"]`, per unit of t;
  `level_["drift"]` the full `d`), flat with `"ses"`. `level_["alpha"]` records alpha.
  *The drift.* In `"theta_msoe"` the drift is the GLS coefficient of `tau` beside the harmonics
  under the local level model with lambda by REML (multiple sources of error); here it is the GLS
  coefficient of `tau` under the SSOE model at the alpha of the one-step MSE, the same role in the
  other state-space form. Both fit the full drift in the sample and forecast with half of it.
  *The columns.* Before the warps are learned (the first smoothing of y, and the levels of the
  search of `harmonics="auto"`), `H` is the set that the REML of `"theta_msoe"` takes as fixed
  effects (`first_pass_columns`): harmonics 1 ... min(floor(m_1 / 2), m_j / 2) of every period m_j,
  m_1 the shortest period in usual steps (the cap is the supervisor's rule, AC2, 2026-12-22, for
  every smoother; for daily data with a week, m_1 = 7, it is 3 harmonics of every period), fewer
  if more than (N - 3) / 2 columns. After training,
  when y less the network is smoothed, it is the model's own waves (the columns of the head). The
  level must not absorb cycles that the network has not yet learned: the model's own unwarped
  columns miss a warped shape (and a clock that is all "auto" has none), and the causal filter then
  carries the rest of the cycle into the level with a lag, which the network fits as a shifted
  cycle. With the model's own unwarped columns in the first pass (tried while building 0.31.0),
  the first level of a series of `tests/test_global.py::test_many_lagged_series_get_their_shifts`
  ranged over 47 (series sd 15.8; Whittaker 5.8), the lags were found to 1.71 hours (limit 1.0)
  and `test_auto_finds_the_harmonics_and_a_cross_term` found 8 terms (limit 7); with the REML set,
  0.87 hours and 5 terms (the choice of the REML-type set in the first pass is AC1's design choice;
  the cap is AC2's). It is the same device as in `"theta_msoe"`. In `TwistGlobal` every
  series has its own fit, with its rows of the waves.
  *Missing times.* At a time without an observation there is no error, so the level net of the
  drift line does not move: SES runs over the observed times only, `tau` being the time itself in
  usual steps (the median step), which is the SSOE model with missing observations. Gaps and
  missing values of `y` (dropped by `fit`) need nothing more; repeated times raise a ValueError. `span` is not used. `tests/test_level_ses.py` checks the fit against the recursion over
  time with all parameters by a general optimiser (alpha to 1e-5, levels to 1e-4).
  On evenly spaced times the profile over alpha needs one factorisation only: a linear filter turns
  a sinusoid into one of the same frequency plus a multiple of the start-up term (1 - alpha)^t, a
  constant into that term, and the time into a constant plus that term, so the filtered regressors
  span fixed columns and (1 - alpha)^t for every alpha. Each alpha then costs one filter of y and a
  projection (`_ses_mse`); the coefficients at the chosen alpha are those of the fixed columns
  divided by the transfer function of the filter at their frequencies (`_ses_line`). With gaps the least squares problem is solved for every alpha.
* **Moving average level** (`smoother="ma"`). The centred moving average of one period on the means
  at the sorted distinct times, by index: 2 x m for even m (weights 1/(2m), 1/m, ..., 1/(2m)),
  m terms for odd m, m the longest period (or `span`) in usual steps; at each end the mean of the
  first or last m values; with fewer than 2 floor(m/2) + 1 values, the mean. Linear in y.
  See `verification/level_plan.md` and `verification/level_methods.py` for the comparison of the levels.
* **Training.**
  1. Full-batch Adam with gradient clipping (`lr=0.01`, `n_steps=2000`, `clip=10`). For the
     first `stage1_fraction` (25%) of the steps, exponents and shifts are held fixed.
     `TwistTS` has no stage 1: its only trained parameters are the exponents and
     shifts, so all of its steps are active.
     `optimizer="rprop"` replaces Adam by Rprop (first step `lr=1e-4`), which steps by the signs
     of the gradients with a step size per parameter and keeps the parameters of `Twist` within
     wide limits. It trains much better with fast cycles, where Adam's steps are too large, but
     with 16-8 units it overfits: lower in-sample errors in all nine test cases and holdout
     errors 43% higher over five origins (branch `optimiser-steps`). That was the old `Twist` with a time index.
     Where Adam is the default now, Rprop is as good on average: with `hidden=(16, 8)` on the 15
     data sets of `verification/cross_section.py`, the holdout RMSE is 0.98 times that with Adam
     (95% interval 0.93-1.04), at 21% more time; in `TwistTS` with 3 or 6 harmonics, 0.998 and
     0.999, at 2-3% more time (`verification/rprop.py`).
  2. An L-BFGS polish (`lbfgs=True`, `lbfgs_iter=200`), kept only if the objective improves.
* **Restart screening** (`TwistTS`). All restarts run for `screen_steps=200` Adam steps,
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
  (`TwistTS`) largest phase change per time step, within a cycle, compared with `pi`. A change
  above `pi` means aliasing.

### Stopping at a kink of the power warp

With `warp="power"` (not the default since 0.36.0) the objective has a kink wherever an observation sits exactly on a cycle boundary of a term (a whole value of the shifted time). When a fitted shift lands on such a point, the line search of L-BFGS returns a zero step and training ends on its change tolerance although the gradient is not small (largest component about 1e-4 to 1e-2). This is an unfinished descent, not a flat direction. In a check on 100 simulated panels `TwistGlobal` stopped this way in 48, and in 12 of 20 series for `TwistTS`; with `warp="tan"` it happened in none of 100. Continuing the descent past the kinks changed the out-of-sample error by a factor of 0.9992 (interval 0.9975 to 1.0008, 90 panels), so training is left as it is. One consequence: on such fits the result depends on rounding, so the same panel with its rows in another order can give forecasts that differ (by more than 1e-6 in 18 of the 100 panels, up to about 1e-2). Compare such fits with a tolerance, not bit for bit.
