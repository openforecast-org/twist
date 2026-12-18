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

## Changes after results

(none yet)
