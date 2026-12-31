# TWIST: Trainable Warps Inside Sinusoidal Terms

TWIST is a Python package of regression and forecasting models that describe a response as a sum
of sines and cosines whose phases are learned from the data. An ordinary Fourier model uses
sinusoids of a fixed shape; TWIST also learns a *warp*, a smooth increasing curve that makes each
sinusoid run faster in one part of its range and slower in another. The package is a research
prototype, written in PyTorch with double precision, and has three models:

| Data | Model | `fit` and `predict` |
|---|---|---|
| Cross-sectional: features and a response, rows in any order | [`Twist`](#twist-regression-on-features) | `fit(X, y)`, `predict(X)` |
| One time series with known cycles (day, week, year), with or without features | [`TwistTS`](#twistts-forecasting-one-time-series) | `fit(t, y, X=None)`, `predict(t, X=None)` |
| Many time series with the same cycles, in long format | [`TwistGlobal`](#twistglobal-forecasting-many-time-series) | `fit(t, y, series)`, `predict(t, series)` |

## Installation

TWIST needs Python 3.9 or later. From the root of a copy of this repository:

```
pip install .
```

This also installs the dependencies: `torch`, `numpy`, `scipy` and `greybox`.

## `Twist`: regression on features

`Twist` predicts a response from numeric features. The effects can be non-linear and the features
can interact.

### Model of `Twist`

With the default settings, the network has one hidden layer. Hidden unit `i` computes a phase
`g_i`, and the prediction is a linear function of the sines and cosines of the phases:

```
z_i   = sum_k p_ik x_k                                  weighted mean of the inputs
g_i   = A_i z_i^d_i                                     phase
y_hat = c_0 + sum_i (c_1i sin(g_i) + c_2i cos(g_i))     prediction
```

* `x_k` are the inputs. Each feature is scaled to between -1 and 1 and gives two inputs,
  `arccos(feature) / pi` and `1 - arccos(feature) / pi`, both between 0 and 1.
* `p_ik` are learned non-negative weights, which sum to 1 in each unit.
* `A_i` is the learned amplitude of the phase, in radians.
* `d_i` is the learned warp exponent. `d_i = 1` means no warp.
* `c_0`, `c_1i` and `c_2i` are the head coefficients, solved by ridge least squares.

### Example of `Twist`

```python
import numpy as np
from twist import Twist

rng = np.random.default_rng(0)
X = rng.uniform(size=(300, 2))                       # 300 rows, 2 features
y = np.sin(4 * X[:, 0] * X[:, 1]) + rng.normal(0, 0.1, 300)

model = Twist()
model.fit(X[:250], y[:250])
prediction = model.predict(X[250:])                  # array of 50 predictions

model.hidden                                         # number of hidden units chosen, as a tuple
model.report()["exponents"]                          # warp exponents d_i, one array per hidden layer
```

`X` is an array or a pandas DataFrame of numbers, one row per observation and one column per
feature, without missing values. Code a categorical feature as 0/1 columns. To use only some of the
columns, give their positions or names: `fit(X, y, features=[0, 2])`.

### Main arguments of `Twist`

| Argument | Default | Meaning |
|---|---|---|
| `hidden` | `"auto"` | `"auto"`: one hidden layer, with the number of units (0 to 30) chosen by five-fold cross-validation. A tuple such as `(16, 8)`: the widths of the hidden layers, trained by gradient descent from random starts. |
| `ridge` | `1e-4` | Ridge penalty on the head coefficients, for a standardised response. |
| `n_restarts` | `20` | Number of random starts. Not used with `hidden="auto"`. |
| `seed` | `0` | Random seed of the cross-validation folds, or of the random starts. |

### Limits of `Twist`

* `Twist` does not extrapolate: a feature value outside its training range is replaced by the
  nearest end of that range.
* The cross-validation of `hidden="auto"` assumes that the rows are exchangeable. It is too
  optimistic for rows that are ordered in time or grouped.
* With `hidden="auto"`, `Twist` can choose zero units. The prediction is then the mean of `y`.

## `TwistTS`: forecasting one time series

`TwistTS` forecasts a regularly sampled time series with one or more cycles of known period, for
example hourly data with a daily and a weekly cycle.

### Model of `TwistTS`

The forecast is the sum of a level, which can change over time, and a seasonal part. For cycle `j`
of period `m_j` and phase `i`:

```
psi_j   = pi (t + tau_j) / m_j                                     angle of the cycle, pi per cycle
psi'_j  = atan(k_j tan(psi_j))                                     warped angle, -pi/2 to pi/2
g_i     = 2 sum_j n_ij psi'_j                                      phase
s_t     = c_0 + sum_i (c_1i sin(g_i) + c_2i (cos(g_i) - r_i))      seasonal part
y_hat_t = level_t + s_t                                            prediction
```

* `tau_j` is the learned shift of the cycle, in the units of `t`. It sets where the warp acts: at
  `t = -tau_j`, and every `m_j` later, the warped angle moves `k_j` times as fast as the angle; half a
  period away it moves `1 / k_j` times as fast.
* `k_j` is the learned warp shape. `k_j = 1` means no warp. With `k_j < 1` the cycle is stretched most
  at `t = -tau_j`; with `k_j > 1` it is squeezed there and stretched most half a period away.
* `n_ij` are fixed whole numbers. A phase that uses one cycle is a harmonic of that cycle; a phase
  that uses two or more cycles is a cross term.
* `r_i` is the mean of `cos(g_i)` over whole cycles. Subtracting `r_i` makes the cycles average to
  zero, so `level_t + c_0` is the mean level of the series.
* `c_0`, `c_1i` and `c_2i` are the head coefficients, solved by ridge least squares.

With every `k_j = 1`, the seasonal part is an ordinary harmonic regression.

The figure shows the model for hourly data with three cycles and three harmonics per cycle. Its
values are an illustration, not a fit.

![Structure of TwistTS for hourly data, from left to right: the time t; one clock per cycle (day, week, year) giving the angle psi_j; the warp of each angle with shape k_j, giving psi'_j; the phases g_i; the head, a weighted sum of sines and centred cosines, giving s_t; and the output, level_t plus s_t](docs/twist_hourly_explainer.png)

### Example of `TwistTS`

```python
import numpy as np
from twist import TwistTS

rng = np.random.default_rng(0)
t = np.arange(24 * 7 * 6)                            # six weeks, in hours
y = (50 + 10 * np.sin(2 * np.pi * t / 24) + 4 * np.cos(2 * np.pi * t / 168)
     + rng.normal(0, 1, len(t)))

model = TwistTS(periods=[24, 168])                   # a day and a week, in hours
model.fit(t[:-168], y[:-168])
forecast = model.predict(t[-168:])                   # the last week

model.term_labels                                    # terms chosen, as {position in periods: multiplier}
model.report()["exponents"]                          # warp shapes k_j, one per period
```

The periods have to be in the same unit as `t`. Missing values of `y` (`NaN`) are dropped. At times
inside the training sample, `predict` gives fitted values.

### Features in `TwistTS`

`fit` takes optional features, one row per time. Their effect, which can be non-linear, is added to
the level and the seasonal part. Forecasts then need the values of the features at the forecast
times.

```python
import numpy as np
from twist import TwistTS

rng = np.random.default_rng(0)
t = np.arange(24 * 7 * 4)                            # four weeks, in hours
temperature = 15 + 5 * np.sin(2 * np.pi * t / 400) + rng.normal(0, 2, len(t))
X = temperature[:, None]                             # one column per feature
y = 50 + 10 * np.sin(2 * np.pi * t / 24) + 0.2 * (X[:, 0] - 15) ** 2 + rng.normal(0, 1, len(t))

model = TwistTS(periods=[24])
model.fit(t[:-24], y[:-24], X[:-24])
forecast = model.predict(t[-24:], X[-24:])           # needs the features at these times
effect = model.feature_effect(X)                     # the effect of the features, up to a constant
```

### Main arguments of `TwistTS`

| Argument | Default | Meaning |
|---|---|---|
| `periods` | `(24,)` | Periods of the cycles, in the units of `t`. |
| `harmonics` | `"auto"` | `"auto"`: `fit` chooses the harmonics and cross terms by their forecasts from four rolling origins inside the training sample. A whole number `K`: harmonics 1 to `K` of every cycle. A list: one entry per period, each a whole number, a list of harmonics or `"auto"`. |
| `cross_terms` | `()` | Cross terms that are always in the model, given as `{position in periods: multiplier}`, with positions counted from 0. For example, `[{0: 1, 1: 1}]` adds the phase `2 (psi'_j + psi'_l)` of the first period `j` and the second period `l`, with `psi'` the warped clock (with `warp="power"`: `2 pi (u_j^d_j + u_l^d_l)`). |
| `warp` | `"tan"` | `"tan"`: the warp above. `"power"`: `g_i = 2 pi sum_j n_ij u_j^d_j` with the position in the cycle `u_j = ((t + tau_j) mod m_j) / m_j` and a learned exponent `d_j`, and without `r_i`. |
| `smoother` | `"theta"` | How the level is estimated and forecast. `"theta"`: simple exponential smoothing (SES) with drift; the forecasts continue with half of the drift. `"ses"`: SES without drift; the forecasts of the level are flat. `None`: no level. The wiki describes the [other options](https://github.com/openforecast-org/twist/wiki/Smoother-options). |
| `hidden` | `None` | A hidden layer that lets the shape of one cycle follow another, such as the daily profile through the year. `"clocks"`: as many nodes as periods. A whole number: so many nodes. Example: `TwistTS(periods=[24, 168, 8766], harmonics=["auto", "auto", 0], hidden="clocks")`. Needs at least two periods and `smoother` `"theta"`, `"ses"` or `None`. |
| `activation` | `"square"` | What a node does to its weighted sum of sines and cosines: `"square"`, `"power"` or `"tan"`. Only `"square"` has been evaluated on forecasts. |
| `hidden_harmonics` | `None` | Harmonics of every cycle that feed the hidden layer: a whole number or one per period. `None`: up to 4 per cycle, 2 for the longest. |
| `hidden_starts` | `4` | Number of starting values of the hidden layer; the forecasts are averaged over them. |
| `ridge` | `1e-6` | Ridge penalty on the head coefficients, for a standardised response. |
| `n_restarts` | `20` | Number of starting values of the shifts `tau_j`. Not used when `harmonics` contains `"auto"`. |
| `seed` | `0` | Random seed of the starting values. |

`harmonics="auto"` needs more than three full cycles of every period in the training sample;
otherwise `fit` raises a `ValueError`. Give the harmonics of a longer cycle yourself, for example
`TwistTS(periods=[24, 168, 8766], harmonics=["auto", "auto", 3])` for two years of hourly data. See
[Choosing harmonics](https://github.com/openforecast-org/twist/wiki/Choosing-harmonics) in the wiki.

## `TwistGlobal`: forecasting many time series

`TwistGlobal` fits one model to many time series that have the same time unit and the same periods.
The series share the shape of the seasonal part, so a short or noisy series borrows information from
the others. `TwistGlobal` does not take features.

### Model of `TwistGlobal`

For series `q`:

```
y_hat_q(t) = level_q(t) + scale_q (c0_q + W_q(t) (b + delta_q))
```

* `W_q(t)` is the row of the terms `sin(g_i)` and `cos(g_i) - r_i`, defined as in `TwistTS`.
* Shared by all series: the warp shapes `k_j`, the multipliers `n_ij` and the common head
  coefficients `b`.
* Separate for each series: `level_q(t)`, `scale_q`, the shifts `tau_j`, the intercept `c0_q` and the
  deviation `delta_q` from the common head coefficients.
* A ridge penalty `lambda` shrinks every `delta_q` towards zero. `fit` chooses `lambda` by generalised
  cross-validation. A large `lambda` gives all series the same seasonal shape; `lambda = 0` gives each
  series its own head coefficients.

### Example of `TwistGlobal`

The data are in long format: one row per observation, with its time, its value and the label of its
series.

```python
import numpy as np
from twist import TwistGlobal

rng = np.random.default_rng(0)
n = 24 * 14                                          # two weeks, in hours
t = np.tile(np.arange(n), 3)
series = np.repeat(["a", "b", "c"], n)
size = np.repeat([10.0, 20.0, 40.0], n)
y = size * (5 + np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.1, len(t)))

model = TwistGlobal(periods=[24])
model.fit(t, y, series)

t_new = np.tile(np.arange(n, n + 24), 3)             # the next day for each series
series_new = np.repeat(["a", "b", "c"], 24)
forecast = model.predict(t_new, series_new)          # one forecast per row

model.lambda_                                        # the penalty chosen
model.get_params()["k"]                              # shared warp shapes k_j, one per period
```

The rows can be in any order. The series can differ in length, start and end, and can have gaps;
rows with a missing `y` are dropped. `predict` works only for series that were in `fit`.

### Main arguments of `TwistGlobal`

`periods`, `harmonics`, `cross_terms`, `warp`, `smoother` and `ridge` have the same meaning and
defaults as in `TwistTS`. With `harmonics="auto"`, the forecast errors are pooled over the series, and at
least one series needs more than three full cycles of every period.

| Argument | Default | Meaning |
|---|---|---|
| `transform` | `None` | `None`: the model is fitted to `y`. `"log"`: the model is fitted to `log(y)`, which needs positive `y`, and the forecasts are transformed back without a bias correction. |

## Results of a fit

`fit` returns the fitted model itself, so `model = TwistTS(periods=[24]).fit(t, y)` also works.
`predict` returns a NumPy array of point forecasts in the units of `y`; the package does not give
prediction intervals. A fitted model also has:

| Method or attribute | Models | Content |
|---|---|---|
| `get_params()` | all | Dictionary of the fitted parameters. |
| `diagnostics_` | all | Dictionary of training diagnostics, including the in-sample mean squared error `"mse"`. |
| `report()` | `Twist`, `TwistTS` | The parameters, the exponents or warp shapes, and the diagnostics in one dictionary. |
| `set_params(params)` | `Twist`, `TwistTS` | Loads parameters saved by `get_params()`. |
| `refit_head(...)` | `Twist`, `TwistTS` | Solves the head coefficients again on new data, given as in `fit`; all other parameters stay as they are. Not available with `smoother="rw"`. |
| `term_labels` | `TwistTS`, `TwistGlobal` | The harmonics and cross terms in the model. |
| `level_` | `TwistTS`, `TwistGlobal` | The estimated level; a list with one entry per series in `TwistGlobal`. |
| `labels_` | `TwistGlobal` | The labels of the series, in the order of the parameters of the series. |

In `get_params()` of `Twist` and `TwistTS`, `c_0`, `c_1i` and `c_2i` are named `c0`, `a` and `e`. In
`TwistTS` and `TwistGlobal`, the periods `m_j` are `m`, the shifts `tau_j` are `t0`, the warp shapes `k_j`
are `k` (`d` with `warp="power"`) and the multipliers `n_ij` are `N`.

## Further reading

* [`docs/details.md`](docs/details.md): full description of the models, the training and all settings.
* [Wiki](https://github.com/openforecast-org/twist/wiki): guides on the
  [smoother options](https://github.com/openforecast-org/twist/wiki/Smoother-options),
  [choosing harmonics](https://github.com/openforecast-org/twist/wiki/Choosing-harmonics) and
  [checking a fit](https://github.com/openforecast-org/twist/wiki/Checking-a-fit).
* [`NEWS`](NEWS): changes in each version.
* [`examples/example.py`](examples/example.py): fits `Twist` and `TwistTS` to simulated data and plots
  the results (needs `matplotlib`).
* [`verification/`](verification/) and [`experiments/`](experiments/): checks on simulated data and
  applications to real data, with their results.

## Citation and licence

To cite TWIST, use [`CITATION.cff`](CITATION.cff) or the "Cite this repository" button on GitHub.

Copyright 2026 OpenForecast Ltd. Licensed under the Apache License, Version 2.0; see
[`LICENSE`](LICENSE).
