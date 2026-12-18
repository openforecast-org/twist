# TwistGlobal: design and simulation plan

Written on 2026-12-18, before any code or results. Changes after results are recorded below
under "Changes after results", with the reason.

## Model

One model for many time series that share the time unit and the periods. Data in long form:
`fit(t, y, series)` and `predict(t, series)`, one label per observation, so series may have
different lengths, different starts, gaps and missing values (NaN dropped, as in `TwistTS`).

For series i, with level l_i and scale s_i:

    y_i(t) = l_i(t) + s_i * W_i(t) b_i,      b_i = alpha_i * b + delta_i

* **Per series (local).**
  * `l_i`: the level, lowess of y_i as in `TwistTS` (same span rule).
  * `s_i`: the scale, the standard deviation of y_i - l_i. The model is fitted to
    z_i = (y_i - l_i) / s_i, so that no series weighs more because of its units
    (preprocessing as in the global-models literature: centre, scale, remove the level).
  * `t0_i`: shifts of the clocks, one per period, so that series with the same shape but
    lagged share it. Started per series as in `TwistTS.start_shifts`.
  * `alpha_i`: a free amplitude for the common head (no penalty); a series without
    seasonality gets alpha_i near 0 at no cost.
  * `delta_i`: a deviation of the head, with a ridge penalty lambda (shrunk to the common head).
* **Shared (global).** The multipliers N (harmonics), the warp exponents d (one per period)
  and the common head b. W_i(t) is the matrix of sines and cosines of the phases at the
  series' own clocks.
* **Estimation.** The pooled loss is the sum over all observations of all series of the
  squared error of z, plus lambda * sum_i |delta_i|^2. Given the phases, the heads are linear
  in (b, alpha, delta) except for the product alpha_i * b: solve by alternating least squares
  (b given alpha and delta; alpha_i and delta_i given b, per series) to convergence. The
  exponents and shifts are trained by the same optimiser as `TwistTS` on the pooled loss, with
  the heads re-solved (variable projection).
* **lambda** by generalised cross-validation on the linear head given the phases (Golub,
  Heath and Wahba 1979), over a fixed grid of 13 values 10^-3 ... 10^3. No holdout.
* **Harmonics** `"auto"`: the same growth rule as `TwistTS` (twist/search.py), with the
  rolling-origin error pooled over the standardised series.
* **Transform** `transform=None` (default) or `"log"` (all series positive), applied before
  everything and inverted for forecasts (no bias correction in this version).
* **Diagnostics only** (not used in fitting or selection): per-series effective degrees of
  freedom of the head and kappa_i = tr(I_g) / tr(I_i), from the linear head given the phases.
* **Not in this version:** features, clustering, supsmu, Box-Cox, series with different
  periods, forecasting new series without refitting.

## Simulation

No real data (GEFCom2017 is reserved for the later claimset study).

* **Data.** Period m = 24. Seasonal shape: s(u) = sin(2 pi u^2) + 0.4 cos(4 pi u^2)
  (a warped shape, d = 2), amplitude 1 before scaling. Level: a random walk with
  innovation sd 0.05. Noise: N(0, 0.5^2). Each series is then given a mean U(10, 100) and a
  scale U(1, 20), so the series differ in location and units.
* **Scenarios.**
  1. *Same shape*: all series as above, clock shifts 0.
  2. *Different shapes*: per series warp d_i ~ U(0.5, 2), second-harmonic weight ~ U(-0.6, 0.6).
  3. *Seasonal and non-seasonal*: half of the series as scenario 1, half without the seasonal part.
  4. *Lags*: scenario 1 with shifts tau_i ~ U(0, 24).
  5. *Starts and gaps*: scenario 1; series start at U(0, n) on a common clock, have one gap of
     a quarter of their length at a random place, and 5% of values missing at random.
  6. *Multiplicative*: a positive level with a trend (mean 50, slope U(0, 0.1) per step); the
     seasonal part multiplies the level (amplitude 0.2 of it). Fitted with transform None and
     "log".
* **Grid.** Number of series K in {2, 10, 50}; in-sample length n in {48, 240} (2 and 10
  cycles); 10 replications per cell. Horizon 24 (one cycle) after the end of each series, one
  origin per series.
* **Models.** TwistGlobal (defaults), TwistTS fitted to each series (defaults, periods [24]),
  and the oracle (the true mean of the process, without noise). TwistTS and TwistGlobal use
  the same periods, level method and span rule.
* **Measure.** RMSE over the horizon, per series. Main summary: the geometric mean over series
  and replications of RMSE(TwistGlobal) / RMSE(TwistTS), with a 95% percentile bootstrap
  interval that resamples replications. Also both relative to the oracle.
* **Computational time.** Wall time of fitting and forecasting, one core, threads pinned to
  1: TwistGlobal for the whole set of K series against the sum of the K TwistTS fits, per
  cell; reported as the ratio (geometric mean over replications, with the same bootstrap
  interval) and as seconds per series. Timing runs never share the machine with another of
  our jobs (workers within the core limit, each fit timed inside its own process).
* **Reading the results (fixed now).** In a cell, TwistGlobal is better if the whole interval
  is below 1, worse if it is above 1, otherwise no difference is shown. The ten worst series
  over all cells are inspected by plot before any conclusion. No setting is changed to pass;
  a change after results goes into "Changes after results" with its reason and the results
  before it.
* **Expectations (written before the run).** Better in scenarios 1, 4 and 5 for short
  series and many of them; little difference for long series; scenario 2 is where shared
  warps may hurt (misspecification); scenario 3 tests alpha; scenario 6 tests the log
  transform, and transform None is expected to lose there.

## Implementation decisions

Written while implementing the model (`twist/panel.py`, version 0.20.0), before the
simulation. Where "Model" is silent or had to be made precise:

* **Intercept.** Each series has an unpenalised intercept c0_i in its head, as `TwistTS` has:
  z_i is centred by the level only roughly, and without it the head would have to imitate a
  constant.
* **Scale of the loss and of lambda.** The loss is a sum over observations, as written in
  "Model", so lambda is on that scale (with n_i observations, lambda = n_i / 2 shrinks a
  term's coefficient about as much as its own data inform it). The optimiser works on this
  loss divided by N, the mean scale of `TwistTS`.
* **Tiny ridge.** `TwistTS`'s `ridge` (1e-6, mean scale) is put on b (weight N) and on every
  alpha_i (weight n_i), not on the per-series head. It keeps the solves non-singular (b = 0,
  lambda small). Since alpha_i b is unchanged by (alpha k, b / k), the ridge also fixes that
  scale; the sweeps set it to its optimum in closed form, k^4 = N |b|^2 / sum n_i alpha_i^2.
  Without this step the sweeps crept along that almost flat direction and hit the cap of 100
  on every evaluation (a fit 6 times slower). Reported alpha_ is rescaled to a mean square
  of 1 and a positive mean (fitted values unchanged).
* **Alternating least squares.** The blocks are not (b) and (alpha_i, delta_i) as in "Model"
  but (b, c0_i, delta_i) given alpha (one linear ridge problem, solved through the Schur
  complement of the per-series blocks) and (c0_i, alpha_i, delta_i) given b. With b and
  delta in separate blocks the trade between them converges at rate n / (n + lambda) per
  sweep, which is close to 1 for small lambda. Stop when the penalised loss drops by less
  than 1e-10 of itself, at most 100 sweeps; each evaluation starts from the alpha of the
  previous one (the first from alpha = 1). The most sweeps used is in
  `diagnostics_["als_sweeps_most"]`.
* **Variable projection.** The heads are solved without gradient and held fixed when
  differentiating: at their minimum their own gradient is zero, so the gradient for the
  shifts and exponents is that of the projected loss (to the ALS tolerance).
* **When lambda is chosen.** Training (all restarts) runs at lambda = 1, the geometric middle
  of the grid; then lambda is chosen by GCV given the trained phases; if it differs, the
  phases are polished by L-BFGS at the chosen lambda (one run, no Adam steps, as `TwistTS`
  after its search). Then the level is smoothed again and the heads solved again at that
  lambda, as in `TwistTS`. The scale s_i stays that of the first level (it is a weight).
* **GCV.** GCV(lambda) = N RSS / (N - edf)^2, with edf the trace of the hat matrix of the
  linear problem (b, c0_i, delta_i) given alpha (the part that lambda acts on) plus S - 1 for
  the alphas (they share one scale with b). This is exact at large lambda and for S = 1 and
  overcounts by up to S - 1 at small lambda, where the alphas become redundant with delta;
  it leans towards more shrinkage. Ties go to the smaller lambda.
* **Diagnostics.** The per-series edf is the share of that series' rows in the trace above.
  kappa_i = tr(I_g) / tr(I_i), with I_i = W_i' W_i (the information on series i's head from
  its own data, standardised scale) and I_g = sum_j alpha_j^2 W_j' W_j (on the common head).
  Since sin^2 + cos^2 = 1, tr(W_i' W_i) = n_i * terms, so kappa_i = sum_j alpha_j^2 n_j / n_i:
  how many times more data inform b than series i alone. It depends on alpha's scaling
  (mean square 1). Not used in fitting.
* **Restarts.** As in `TwistTS`: restart r starts every series at the same shifts
  (`start_shifts`, evenly spread over the cycle), the warps at d = 1 (k = 1/2 for "tan");
  screening and finishing as `TwistTS`. Lagged series must therefore find their shifts by
  training. With `harmonics="auto"` the global model still runs all restarts after the search
  (`TwistTS` starts from the warps of its search instead): the search's warps are per series
  and have no single shared value to start from.
* **harmonics="auto" pooled** (`twist/search.py`, `choose_terms_pooled`). Every series has its
  own rolling origins (from its own end, as `TwistTS`) and its own search paths (warps and
  heads of its own, so the search is local); all paths grow by the same term, the one with the
  largest gain summed over all paths, among the candidates common to all paths; the size and
  the kind (warped or plain) are chosen by the forecast MSE averaged over the series, each
  weighted by 1 / s_i^2 and 1 / its number of origins. Series too short for the origins
  take no part; if none is long enough, one harmonic per clock is used with a warning (as
  `TwistTS`). The terms used are the ones evaluated, in their order (no regrowing on the
  whole sample, unlike `TwistTS`).
* **Level.** `level` may also be "supsmu" or None (not "diff": differences of a global head
  are left for later). The span rule is that of `TwistTS`, per series from its own times.
* **Missing values, labels.** NaN in y are dropped; series labels may be of any kind; each
  series needs at least three observed values. `predict` refuses unseen series.
* **Not available:** `alias_penalty` (the rows of different series are not one sequence, so
  phase steps are not computed), features, `refit_head`, `set_params`, `off_grid`.
* **Tests, after a failure.** `tests/test_global.py`: the non-seasonal series first had to have
  |alpha| < 0.2 and got 0.204; the standard error of alpha under no seasonality there is 0.155
  (1 / |W_i b|), so 0.204 is noise, and the bound 0.2 was arbitrary. The test now requires
  |alpha| < 3 standard errors. Recovery test (2) passes on its seed (holdout RMSE in units of
  the series' scale, mean over 10 series: 0.542 global, 0.549 `TwistTS`), but on three more
  seeds, run while checking, the global model was not consistently better: 0.650 vs 0.648,
  0.567 vs 0.562, 0.612 vs 0.614 (one harmonic chosen in both, two cycles; the level, the same
  in both models, dominates the error). The test is kept as written; the simulation decides.

## Changes after results

* **Recovery test (2) of tests/test_global.py** (2026-12-18). As first written it compared
  the holdout RMSE and passed on its seed only. On 10 seeds (K = 10, n = 48, the test's
  generator, 100 series), in units of each series' scale against the true mean: noise floor
  RMSE 0.484; TwistTS 0.584, TwistGlobal 0.574 (ratio of means per seed 0.933 to 1.021, mean
  0.984, below 1 on 7 of 10). The excess mean square splits into the level, 0.061 (TwistTS)
  and 0.065 (global), with errors correlated 0.95 between the models since the level is
  per series in both, and the seasonal shape, 0.057 and 0.042 (26% less with the global
  model; less on 9 of 10 seeds). So the noise dominates, half of what is left is the level,
  which pooling cannot touch, and the shape, which is pooled, gains as expected. The test now
  compares the shape error. The level of two cycles by lowess has an error about 12 times
  that of the mean of a constant level (0.061 against 0.005): a question for TwistTS, not
  for pooling, left for later.
* **lambda grid** (same day). GCV chose lambda = 10^3, the top of the grid, on 6 of the 10
  seeds above. The grid is now even in logit(w), w = lambda / (1 + lambda), over
  10^-3 ... 10^6, plus both ends: w = 0 (lambda = 0) and w = 1 (delta = 0, solved without
  delta). On seed 1, GCV now chooses w = 1, the fully pooled head; the GCV values are
  continuous into both ends (edf 39 at w = 0, 21 at w = 1).
