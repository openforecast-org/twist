# Level methods: Whittaker (local level model) against lowess, moving average and supsmu

Written on 2026-12-18 on branch `level-whittaker`, before any code or results. Changes after
results go under "Changes after results", with the reason and the results before them.

## The method

`level="whittaker"` in `twist/level.py`: the level l minimises

    sum_t w_t (y_t - l_t)^2 + lambda * sum_t (l_t - l_{t-1})^2 / (t - t_{t-1})

over the sorted distinct times (w_t the number of observations at a time, 0 where missing).
This is the Kalman smoother of the local level model (random walk plus noise, diffuse start)
with lambda = sigma^2_noise / sigma^2_level (Whittaker 1923; Harvey 1989; Kitagawa and Gersch
1996). It is one tridiagonal solve (no recursion). lambda by restricted maximum likelihood of
the local level model, computed from the banded Cholesky factor (log-determinants), by a 1-D
search over log(lambda) in [log 1e-4, log 1e8]; at the upper bound the level is flat.
Linear in y for a fixed lambda, so it enters the features (Speckman, Robinson) and TwistGlobal
as the other smoothers do. In TwistTS lambda is estimated on y less the network, as the span
of lowess is used now (the same backfitting: smooth y, fit, smooth y less the network).

**Reference.** For fixed lambda the level matches the Kalman smoother of the local level model
in `../muse` (or, if muse has no Python entry point for it, a direct NumPy Kalman filter and
smoother written in the test from Harvey 1989), to rounding; the REML lambda matches the
maximum of its diffuse likelihood.

## Experiment

Simulated data only.

* **Data.** Period m = 24; seasonal shape s(u) = sin(2 pi u^2) + 0.4 cos(4 pi u^2); noise
  N(0, 0.5^2); horizon 24. Level dynamics (the true level l_t is known):
  1. *constant*: l_t = 0;
  2. *slow random walk*: innovations N(0, 0.05^2);
  3. *fast random walk*: innovations N(0, 0.3^2);
  4. *trend*: l_t = 0.02 t;
  5. *shift*: a step of +2 at a time drawn uniformly in the second half of the sample.
* **Lengths.** n in {48, 96, 240} (2, 4 and 10 cycles). 50 series per cell (5 x 3 = 15
  cells, 750 series), one origin per series.
* **Methods** (all inside `TwistTS(periods=[24])`, defaults otherwise):
  `"lowess"` (current default), `"ma"` (the centred moving average of one period, 2 x 24 for
  the even period, as in classical decomposition; at each end, where the centred average is
  not available, the average of the first or last full period), `"supsmu"` (benchmark only),
  `"whittaker"`. The moving average is added for this experiment (in `twist/level.py`, as a
  level method); whether it stays is decided after.
* **Measures.**
  * *Level*: RMSE of the fitted level against the true level over the sample, and the absolute
    error at the origin (the last time), in units of the noise sd.
  * *Forecast*: RMSSE over the horizon (RMSE over the root mean square of the in-sample
    one-step naive errors).
  * *Time*: seconds of the level estimate alone (one call on y) and of the whole TwistTS fit
    and forecast, one core, threads pinned to 1, each fit timed in its own worker.
* **Summary.** Per cell and method: mean and median of each measure; for forecasts and level
  RMSE also the geometric mean ratio to lowess with a 95% percentile bootstrap interval over
  series. Reading: better if the whole interval is below 1, worse if above, otherwise no
  difference shown. The ten worst series of whittaker (ratio to lowess) are inspected by plot.
* **Expectations (written before the run).** Whittaker better than lowess for the constant and
  slow random-walk levels on short series (lowess's end point has high variance); about equal
  for the fast random walk; worse than lowess right after a shift (it smooths over the step
  unless lambda is small); trend: all methods poor in forecasts (the level is flat outside the
  sample), whittaker lagging the trend at the origin. Moving average: low variance, lags at the
  end. Whittaker slower than lowess by its search over lambda, but within a small factor.

## Changes after results

(none yet)
