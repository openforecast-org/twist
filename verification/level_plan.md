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

## Results

Run on 0.24.0 (commit 0d2da5c), 750 series, 3000 fits, 12 single-threaded workers;
`verification/results/level_methods.md` and `.json` (per-fit rows in `level_methods_runs.jsonl`).
The expectations above are compared as written; the whittaker level is that of the
implementation decisions (harmonics as fixed effects in REML, decision 5).

RMSSE, geometric mean ratio to lowess [95% bootstrap] (n = 48 / 96 / 240):

| level | ma | supsmu | whittaker |
|---|---|---|---|
| constant | 0.89 / 0.96 / 0.95, better at all n | 1.04 / 1.02 / 1.00, worse at 48, 96 | 0.89 / 0.95 / 0.93, better at all n |
| slow rw | 0.91 better / 0.98 / 0.99 | 1.05 worse / 1.01 / 1.00 | 0.91 better / 0.97 better / 0.99 |
| fast rw | 1.08 / 1.01 / 1.06, no difference | 1.00 / 1.02 worse / 1.02 worse | 1.02 / 0.97 / 0.97, no difference |
| trend | 1.04 / 1.12 / 1.13, worse at all n | 1.08 worse / 1.01 / 0.98 better | 0.97 better / 1.02 / 1.03 worse |
| shift | 1.30 worse / 1.11 worse / 0.98 | 1.02 worse / 1.02 worse / 1.01 | 0.95 better [0.909, 1.000] / 0.97 / 0.98 |

* **Constant and slow random walk, short series: whittaker better than lowess — confirmed.**
  RMSSE 0.886 [0.850, 0.923] (constant, n = 48) and 0.908 [0.881, 0.936] (slow, n = 48);
  also better for the constant level at n = 240 (0.933) and the slow walk at n = 96 (0.966);
  no difference for the slow walk at n = 240. The level itself is far better for a constant
  (level RMSE ratio 0.53 / 0.27 / 0.25: REML mostly picks the flat level, lambda 1e8) and
  better for the slow walk (0.84 / 0.88 / 0.94). Origin error: 0.18 against 0.46 (constant,
  n = 48).
* **Fast random walk: about equal — confirmed for the forecasts** (no difference at any n,
  ratios 1.02 / 0.97 / 0.97). Not expected: the level is clearly better with whittaker (level
  RMSE ratio 0.92 / 0.78 / 0.70; origin error 0.58 against 0.93 at n = 96), since lowess's
  1.5-period window lags a fast walk. The better origin does not show in the forecasts because
  the walk moves by 0.3 x sqrt(24) = 1.5 over the horizon. Eight of the ten worst whittaker
  series are of this kind (whittaker on the true level at the origin, lowess lagging, the walk
  then moving towards lowess's level).
* **Shift: whittaker worse than lowess — not confirmed.** RMSSE 0.952 [0.909, 1.000] at n = 48
  (better, at the edge), no difference at 96 and 240; level RMSE better at every n (0.87 /
  0.87 / 0.92). The expected failure occurs in single series: a step a few observations before
  the end is smoothed over (flat level, worst series 10), and a small lambda after an early step
  can overshoot (worst series 2).
* **Trend: all methods poor in forecasts, whittaker lagging at the origin — partly confirmed.**
  The forecasts of every method miss the rise over the horizon (flat level), but RMSSE is not
  much worse than for a constant level (0.81-0.93 for lowess), since the rise of 0.48 over the
  horizon is about one noise sd. Whittaker's origin error is lower than lowess's at n = 48 and 96
  (0.35 / 0.32 against 0.39 / 0.34) and higher at 240 (0.31 against 0.28); RMSSE better at 48
  (0.968), no difference at 96, worse at 240 (1.030 [1.014, 1.048]); level RMSE worse at 96 and
  240 (1.06, 1.09). REML takes the trend for a random walk with lambda about 29.
* **Moving average: low variance, lags at the end — confirmed.** Lowest origin error for the
  constant and slow levels (0.17-0.30 against 0.33-0.49 for lowess), and RMSSE better for the
  constant level at every n and the slow walk at n = 48; worst origin error for the fast walk
  (1.1), the trend (0.44-0.47) and an early shift (2.1 at n = 48); RMSSE worse for the trend at
  every n (up to 1.13) and the shift at n = 48 and 96 (1.30, 1.11).
* **Speed: whittaker slower than lowess by its search, within a small factor — confirmed for
  the fit, not for the level alone.** The level alone takes 5-12 ms against 0.2 ms for lowess
  (28-53 times, median per cell: 25 points of the grid plus Brent, each a banded Cholesky with
  23 harmonic columns). The whole fit and forecast takes 0.9-1.2 times as long at n = 48 and
  1.4-2.0 times at n = 96 and 240 (median 1.0-1.3 s against 0.6-0.7 s), most of it in the
  harmonic search, which smooths at every step.
* supsmu (benchmark): never better than lowess in level RMSE, mostly worse or no difference in
  RMSSE (better only for the trend at n = 240, 0.984).

Overall: whittaker is not worse than lowess in RMSSE in 14 of the 15 cells (better in 7), worse
in one (trend, n = 240, 3%); its level is better in 12 cells. The moving average is
better on stable levels and clearly worse on trends and shifts. No default is changed here;
whether whittaker becomes the default and whether "ma" stays are left to a decision.

## Second experiment: trends (written 2026-12-18, before code or results)

**Methods added** (all with lambda by REML as before, the harmonics as fixed effects):

* `whittaker` with `trend="drift"`: the local level model with drift. The time t is one more
  fixed effect beside the harmonics; the drift is its GLS coefficient (estimated with lambda in
  the same REML fit). The level in the sample is the smoother of y less the harmonics and the
  drift line, plus that line. Outside the sample the level is its value at the last time plus
  drift * (t - t_last).
* `trend="theta"`: the same fit; the forecast carries half the drift (the Theta method is
  simple exponential smoothing with drift equal to half the OLS slope; Hyndman and Billah 2003;
  Assimakopoulos and Nikolopoulos 2000). Here half the GLS drift.
* `trend="local"`: the local linear trend model, penalty lambda_1 sum (Delta l)^2 +
  lambda_2 sum (Delta^2 l)^2 (gaps scaled as for the first penalty), one pentadiagonal solve;
  (lambda_1, lambda_2) by REML over a 2-D search. Outside the sample: the level at the last
  time plus the last slope (l_T - l_{T-1}, per usual step) times the steps ahead.
* `trend=None` is the Whittaker level of the first experiment. `trend` applies only to
  `level="whittaker"`.

**Data:** the five level settings of the first experiment plus 6. *slope break*: slope 0 up to
a time drawn uniformly in the second half of the sample, then 0.03 per step (the trend
continues over the horizon). Same lengths, 50 series per cell, same seeds for settings 1 to 5.

**Methods compared:** lowess, ma, supsmu, whittaker, whittaker+drift, whittaker+theta,
whittaker+local (7 methods, 6 x 3 cells).

**Measures and summary:** per cell and method: mean and median RMSSE, mean seconds of the
whole TwistTS fit and forecast and of the level alone; geometric mean RMSSE ratio to lowess and
to whittaker with 95% bootstrap intervals over series, read by the same rule.

**Expectations:** drift and theta better than whittaker for trend and slope break, about equal
for constant and slow random walk (the GLS drift is near 0), theta better than drift on short
series, drift better on long trending ones; local best for the slope break, worst on short
series without a trend (spurious slopes); local the slowest (2-D search).

### Implementation decisions (second experiment)

Written before the experiment was run, after the code and its tests (`tests/test_level_trends.py`).

1. **The local linear trend is the model of Harvey, not the penalty in l alone (departure from
   the plan's wording).** The plan writes the penalty lambda_1 sum (Delta l)^2 + lambda_2 sum
   (Delta^2 l)^2 on the levels. That is not the smoother of the local linear trend model
   (l_t = l_{t-1} + b_{t-1} + eta_t, b_t = b_{t-1} + zeta_t): there Delta^2 l_t = zeta_{t-1} +
   eta_t - eta_{t-1}, an MA(1), whose precision in l is not banded; and the penalty's own
   extension beyond the sample is a damped slope (lambda_1 pulls the slope to 0), not the last
   slope. The test asked for (equality with the Kalman smoother of the local linear trend) and
   the forecast rule (last slope) are those of the model, so the model is implemented: the states
   interleaved as (l_1, b_1, ..., l_n, b_n), the penalty lambda_1 sum (l_t - l_{t-1} - g_t
   b_{t-1})^2 / g_t + lambda_2 sum (b_t - b_{t-1})^2 / g_t (lambda_1 = var(noise) / var(eta),
   lambda_2 = var(noise) / var(zeta) per usual step), which is pentadiagonal in these states:
   one banded Cholesky solve, as the plan intends. l_1 and b_1 are diffuse (flat).
2. **The last slope** of the forecasts is the smoothed slope state at the last time, b_T (per
   usual step, divided by the step for a slope per unit of t), which is the Kalman forecast
   l_T + h b_T. The plan's l_T - l_{T-1} is b_{T-1} + eta_T: it adds the last level shock to the
   slope; the model's forecast does not.
3. **Gaps** (irregular times, all-NaN times): g_t is the gap in usual steps (as decision 1 of the
   first experiment); the transition is l_t = l_{t-1} + g_t b_{t-1} + eta_t with both
   disturbance variances proportional to g_t. For regular times this is Harvey's model exactly;
   for gaps it is a simple discretisation (not the exact one of the continuous-time model, which
   would correlate eta and zeta and add g^3 / 3 to the level variance). The NumPy Kalman reference
   in the tests uses the same transition.
4. **Drift and theta.** The fixed effects are the harmonics of the first experiment (decision 5)
   and the time in usual steps from the first time (the cumulative gaps, centred); lambda by
   REML of this model (the same 25-point grid and Brent's search); the level in the sample is
   the Whittaker smoother of y less the fitted harmonics and drift line, plus the line. This is
   the Kalman smoother of the local level model with drift (the slope a constant state with a
   flat prior; checked in the tests). theta: the same lambda and level in the sample; its
   forecasts carry half the GLS drift. Fewer than three observed times: lambda 1e8 (a line);
   fewer than two: slope 0.
5. **REML of the local linear trend.** -2 log restricted likelihood (N - 2 - k) log(S / (N - 2 - k))
   + log|A| + log|Z' M Z| - (n - 1)(log lambda_1 + log lambda_2) + sum log g_t, with the constant
   chosen so that it is continuous with the criterion of the drift model, its limit as lambda_2
   goes to infinity (checked in the tests; both differ from the de Jong diffuse likelihood of the
   augmented Kalman filter by the same constant). Search: a 7 x 7 grid over (log lambda_1, log
   lambda_2) in [1e-4, 1e8]^2, and the boundary lambda_2 = infinity (the drift model, exactly) at
   the same 7 values of lambda_1; then Nelder-Mead within the neighbouring cells of the best
   interior grid point (xatol 1e-3, fatol 1e-6, at most 80 evaluations) and Brent over lambda_1
   on the boundary around its best point; the lower of the two is kept. **The boundary models:**
   lambda_2 = infinity: no slope changes, the local level model with drift (trend "drift");
   lambda_1 = 1e8 (upper bound): practically no level shocks, the smooth trend model (integrated
   random walk; the level a cubic-spline-like curve); both: a straight line plus the harmonics;
   lambda_1 or lambda_2 = 1e-4: the level or the slope follows the data almost freely. Fewer than
   four observed times, N - 3 - k < 1 or a constant y: (1e8, infinity), a straight line.
6. **Outside the sample.** After the last time the level is the last level plus slope * (t -
   t_last), the slope per unit of t (`level_["slope"]`; half the drift for theta); before the
   first time it stays flat (no back-casting rule is asked for); between times, linear
   interpolation as before. The same extension is used by `refit_head`, the harmonic search
   (every rolling origin's forecasts carry the slope of its own level) and TwistGlobal (per
   series).
7. **Features.** As decision 6 of the first experiment: lambda (or both lambdas, lambda_2 possibly
   infinite) of the fit of the cycles, held fixed, and the plain smoother without harmonics,
   here with the drift column (drift, theta) or the slope states (local): level and slope are
   both linear in y (`smoother(..., trend=...)`, with a `slope` attribute), and the forecasts at
   the rolling origins carry the slope.
8. **trend=None** is the code of 0.24.0, untouched: fits with lowess, ma and whittaker are
   bit-identical (checked on TwistTS with and without features and on TwistGlobal).
9. **Experiment details.** `verification/level_trends.py`, which imports the data of settings 1-5
   from `verification/level_methods.py` (cells 0-14, the same seeds (c, r)). Setting 6 (cells
   15-17): the break time is a whole number drawn uniformly from n/2, ..., n - 1 by the generator
   seeded (c, r), then the level rises by 0.03 per step through the horizon. TwistTS seed = r;
   the same y for every method. Seconds: CPU time in a single-threaded worker, as before (warm-up
   first); "level alone" is one call of `fit_level` (whittaker, with the period) or `smooth`.
   Bootstrap: 2000 resamples, one generator seeded 0 drawn in the order cells x methods x
   (lowess, whittaker). Ratios to whittaker are reported for the three new methods (ratios to
   lowess for all). Ten worst series of each new method: by its RMSSE ratio to whittaker.
   Overall table: the mean over the 18 cells of the cell means, the cell medians and the mean
   seconds. The level RMSE is recorded per fit but not summarised (not a measure of this plan).

## Results of the second experiment

Run on 0.25.0 (commit eda44c2), 900 series, 6300 fits, 12 single-threaded workers;
`verification/results/level_trends.md` and `.json` (per-fit rows in `level_trends_runs.jsonl`).
The RMSSE of lowess, ma, supsmu and whittaker in settings 1-5 equals that of the first experiment
in all 3000 fits (same data, same code without a trend). The expectations above are compared as
written.

RMSSE, geometric mean ratio to whittaker [95% bootstrap] (n = 48 / 96 / 240):

| level | drift | theta | local |
|---|---|---|---|
| constant | 1.107 worse / 1.012 / 1.007 worse | 1.076 worse / 1.008 / 1.006 | 1.155 worse / 1.024 worse / 1.008 worse |
| slow rw | 1.064 worse / 1.033 worse / 1.014 | 1.036 worse / 1.019 / 1.009 | 1.158 worse / 1.047 worse / 1.025 worse |
| fast rw | 1.050 / 1.041 / 1.051 worse | 0.990 / 1.015 / 1.016 | 1.093 / 1.090 / 1.068 worse |
| trend | 0.823 / 0.845 / 0.785, better at all n | 0.832 / 0.856 / 0.814, better | 0.829 / 0.855 / 0.789, better |
| shift | 1.200 worse / 1.159 worse / 1.009 | 1.044 / 1.053 worse / 0.996 | 1.404 worse / 1.227 worse / 1.041 |
| slope break | 0.871 / 0.874 / 0.883, better | 0.897 / 0.909 / 0.924, better | 0.868 / 0.820 / 0.737, better |

Against lowess, theta is better in 8 of 18 cells and worse in one (slope break, n = 240, 1.060);
drift better in 7, worse in 2 (shift, n = 48 and 96); local better in 8, worse in 3 (fast walk
n = 48; shift n = 48, 96); whittaker better in 7, worse in 3 (trend n = 240; slope break n = 96
and 240). Averaged over the 18 cells (mean RMSSE / median / seconds of fit and
forecast): lowess 0.981 / 0.925 / 0.52 s, whittaker 0.962 / 0.904 / 0.82 s, drift 0.956 / 0.900 /
0.84 s, theta 0.935 / 0.880 / 0.84 s, local 0.989 / 0.905 / 1.77 s.

* **Drift and theta better than whittaker for trend and slope break — confirmed** in all six
  cells for both (ratios 0.79-0.92).
* **About equal for constant and slow random walk (GLS drift near 0) — confirmed for n = 96 and
  240 only.** At n = 48 both are worse (drift 1.107 and 1.064, theta 1.076 and 1.036): with two
  cycles a GLS drift of a few hundredths per step is common, and carried over 24 steps it costs
  more than it saves. Adding the drift column also changes the REML lambda in single series (from
  1e8, flat, to 1-10: the level then ends on the last noise; worst series of theta).
* **Theta better than drift on short series, drift better on long trending ones — partly
  confirmed.** Theta is ahead of drift wherever there is no trend (all constant, walk and shift
  cells, most clearly n = 48: 1.076 against 1.107, shift 1.044 against 1.200), and drift is ahead
  on the long trending series (trend n = 240: 0.785 against 0.814; slope break n = 240: 0.883
  against 0.924), as expected; but on short *trending* series drift is also ahead (trend n = 48:
  0.823 against 0.832; slope break n = 48: 0.871 against 0.897). No interval of theta against drift
  was computed (not in the plan); these are point estimates.
* **Local best for the slope break — confirmed at n = 96 and 240** (0.820 and 0.737 against
  0.874 / 0.883 for drift), not at n = 48 (0.868, as drift 0.871).
* **Local worst on short series without a trend — confirmed**: worst of the three new methods in
  every constant, walk and shift cell at n = 48 (1.155, 1.158, 1.093, 1.404), and worse than
  whittaker in all constant and slow-walk cells. Not expected in this form: the largest failure is
  the shift, where the step is fitted as a slope (all ten worst series of local are shifts, ratios
  2.6-5.0, last slopes 0.07-0.28 per step); drift shares this failure at n = 48 (1.200).
* **Local the slowest — confirmed**: 1.77 s for the fit and forecast on average (2-3.4 s at n =
  96 and 240) against 0.84 s for drift and theta and 0.82 s for whittaker; the level alone 30 ms
  against 7.5 ms (local: a 7 x 7 grid plus the drift boundary and Nelder-Mead). Drift and theta
  cost about as much as whittaker.
* REML chose the boundary lambda2 = infinity (the drift model) for local in 48-90% of the series
  of every cell except the long slope breaks (32% at n = 96, 12% at n = 240), where local then
  departs from drift and gains.

Overall: theta has the lowest mean and median RMSSE of the seven methods averaged over the cells
(0.935 / 0.880 against 0.962 / 0.904 for whittaker and 0.981 / 0.925 for lowess), gains 8-19% on
the trending settings and loses 4-8% only on two-cycle series without a trend. Local wins clearly
only on long slope breaks and loses most on shifts and short series. No default is changed here;
whether a trend becomes a default is left to a decision.
