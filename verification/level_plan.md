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

## Implementation decisions

Written before the experiment was run, after the code and its tests (and one smoke fit, below).

1. **Time unit of the penalty.** The gaps t - t_{t-1} are counted in usual steps (the median
   step between distinct times), so that lambda does not depend on the units of t; for a regular
   series this is the formula above.
2. **Repeated times and missing values.** w_t is the number of observations at a time; REML
   uses all N observations (the squares within a time enter S). A time whose y are all NaN has
   w_t = 0 and its level is interpolated by the smoother (TwistTS drops NaN before, as now).
3. **Diffuse start.** The first level has a flat (improper) prior and is integrated out with
   the others: the restricted likelihood is the marginal likelihood of y with all levels
   integrated out, sigma^2 profiled out. It equals the diffuse likelihood of Durbin and Koopman
   (the filter started at the first observation with its value and variance sigma^2, which
   does not enter the likelihood) up to a constant; both are checked in the tests. The
   derivation is in `docs/details.md`.
4. **Search.** 25 points equally spaced in log lambda over [1e-4, 1e8], both ends included,
   then Brent's bounded search between the neighbours of the best point; the better of the two
   is kept. Fewer than three observed times or a constant y: lambda = 1e8 (flat).
5. **The cycle in the REML model (departure from the plan's wording, found before the run).**
   As written (REML of the local level model on y, then the smoother of y), the first smoothing
   of y takes the cycle for the level: in a smoke fit (n = 120, a sine of amplitude 1 and period
   24, trend 0.05 per step, noise 0.3) lambda was 0.16, the level kept almost the whole cycle and
   the forecast was nearly flat. The plan says lambda is estimated "on y less the network", but
   the first smoothing comes before any network. Decision: the Whittaker level is that of the
   local level model with the harmonics of the periods as fixed effects (sines and cosines of
   harmonics 1 ... min(12, m/2) of every period m, the whole seasonal pattern for m = 24;
   fewer if they would exceed (N - 3)/2 columns): lambda by REML of this model (the fixed
   effects integrated out with the level, Harville 1974), and the level the Whittaker smoother
   of y less the fitted harmonics. This is applied at every smoothing, of y and of y less the
   network (where the harmonics take what the network left of the cycle), in TwistTS, in its
   harmonics search and in TwistGlobal. For a fixed lambda the level is still linear in y. In
   the smoke fit lambda became 2.9 and the forecast kept the cycle.
6. **Features (Robinson/Speckman).** They need one fixed linear smoother. lambda is that of the
   fit of the cycles before the features (on y less the network), held fixed, and the same
   lambda is used at the rolling origins that choose the number of units, as the span of
   lowess is fixed there. The smoother is the plain Whittaker smoother (no harmonics: the
   cycles are among the columns fitted there).
7. **span** is not used by whittaker; giving one is an error. `level_["lambda"]` records the
   lambda of the last smoothing.
8. **Moving average.** On the means at the sorted distinct times, by index (as in classical
   decomposition; gaps are not looked at). m = the longest period in usual steps, rounded; even
   m: weights 1/(2m), 1/m, ..., 1/m, 1/(2m); odd m: m weights 1/m. The first floor(m/2)
   positions take the mean of the first m values, the last floor(m/2) that of the last m. With
   fewer than 2 floor(m/2) + 1 values, every position takes the mean. `span` sets the period
   as for supsmu (default: the longest period).
9. **Experiment details.** t = 0, ..., n - 1, the seasonal position u = (t mod 24) / 24; random
   walks start at 0; the shift time is a whole number drawn uniformly from n/2, ..., n - 1;
   the horizon continues the same level process (the random walk keeps moving, the trend
   keeps rising) with fresh noise. Series r of cell c uses the seed (c, r); TwistTS uses
   seed = r. The same y and future values for every method.
   *Level measure:* the level and the network share a constant, so both sides are centred:
   the fitted level is the level plus the mean of the network over the 24 sampled positions of
   a cycle, the true level is l_t plus the mean of s over the same 24 positions. RMSE over the sample and
   absolute error at the last time, both divided by 0.5.
   *Time:* CPU seconds of the process (`time.process_time`) in a single-threaded worker; the
   level alone is one call of the level on y (`twist.level.smooth`, for whittaker with the
   period, as TwistTS calls it). Fits run as separate tasks in a pool of workers, each warmed up first (imports and one call
   of every level on a short series) so that no timing holds an import.
   *Bootstrap:* 2000 resamples of the series of a cell, seed 0, percentile interval of the
   geometric mean ratio exp(mean log(ratio)).
   *Ten worst series of whittaker:* by the ratio of its RMSSE to that of lowess.
   *Verdicts* per cell and measure (RMSSE, level RMSE): better / worse / no difference by the
   rule above, and compared with the expectations.

## Changes after results

(none yet)
