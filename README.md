# TWIST: Trainable Warps Inside Sinusoidal Terms

TWIST is a research prototype of a neural network that models a response as a sum of
sinusoids whose phases are learned, power-law functions of the inputs:

    y_hat = c_0 + sum_i (c_{1,i} * sin(g_i) + c_{2,i} * cos(g_i))

The hidden layers compute the phases `g_i`. Each hidden unit raises a positive weighted sum of
its inputs to a learned power `d`: with `d > 1` the oscillation speeds up along the input,
with `d < 1` it slows down, and with `d = 1` it is an ordinary sinusoid. With every `d = 1`
the model is a Fourier-type model, and training starts there. Everything inside the hidden
layers is positive, so the powers are always defined.

The package uses PyTorch in double precision. It aims to be correct and readable, not fast.

## Install

From the root of the repository:

```
pip install .                        # with torch, numpy and greybox
pip install matplotlib pytest        # only for the example and the tests
```

`python examples/example.py` fits both models to simulated data and plots the fits. `pytest -q`
runs the tests (a few minutes on one core).

## Which model?

| Your data | Model |
|---|---|
| Cross-sectional: features and a response, rows in any order | `Twist` |
| A regularly sampled series with known cycles (day, week, year), with or without features | `TwistTS` |
| Many series with the same cycles, in long form (time, value, series label), sharing one seasonal shape | `TwistGlobal` |

## How to use it

### `TwistTS`

```python
import numpy as np
from twist import TwistTS

t = np.arange(len(y))                                  # hours
s = TwistTS(periods=[24, 168])
s.fit(t, y)
forecast = s.predict(np.arange(len(y), len(y) + 168))  # the week ahead
s.term_labels                                          # the harmonics and cross terms chosen
s.report()["exponents"]                                # one warp shape (k) per clock
```

You choose the periods, in the units of `t`. The harmonics and cross terms are chosen for you by
how well they forecast (`harmonics="auto"`, see
[Choosing the cycles and harmonics](#choosing-the-cycles-and-harmonics)). The defaults are the
recommended settings.
By default a changing level is taken out by the theta method in state-space form, simple exponential smoothing with
half its drift (`smoother="theta"`, see
[The smoother](#the-smoother-level-or-trend)).

**With features**, such as temperature and holidays, one row per time:

```python
s = TwistTS(periods=[24, 168])
s.fit(t, y, X)
forecast = s.predict(t_new, X_new)                     # needs the features at the new times
s.feature_effect(X)                                    # what they add, up to a constant
```

Their effect is added to the level and the cycles. It can be non-linear, with interactions, and
units are added as long as they improve the forecasts; there may be none. A feature does not change
the shape of a cycle. On electricity demand in Victoria, temperature and holidays cut the
error by 31% (hourly) and 50% (daily) when they were known in advance; with forecasts of the temperature
the gain will be smaller. Leave out features that merely wander or trend and have no reason to
matter: they can look useful by chance.

### `Twist`

```python
from twist import Twist

m = Twist()
m.fit(X, y)                                            # X: one column per feature
prediction = m.predict(X_new)                          # the same columns as X
m.hidden                                               # the number of units chosen
m.report()["exponents"]                                # one warp exponent per unit
```

`X` can be an array or a pandas DataFrame of numbers; `features=[0, 2]` or
`features=["price", "size"]` uses only these columns. Code categories as numbers yourself, e.g.
one 0/1 column each.

The defaults are the recommended settings. The network has one hidden layer that grows unit by
unit, and five-fold cross-validation chooses the number of units (`hidden="auto"`). It may
choose none, which means that the features did not help and the prediction is the mean.

* **It is fast**: up to about 10 seconds with 200 to 1,500 observations on one core, without restarts.
* **How good is it?** On eight real data sets it was about as good as a GAM and a random forest (4%
  and 8% lower error on average, within the uncertainty). It was clearly better where features
  interact smoothly, in simulations. A random forest was better on three of the real sets. See
  [`docs/details.md`](docs/details.md).
* **Predictions do not extrapolate.** A feature outside its training range is moved to the end of it.
* **The rows have to be exchangeable.** With a time order or groups, cross-validation is too
  optimistic.
* **Setting the layers yourself**, e.g. `hidden=(16, 8)`, trains a network of that size by
  gradients from 20 random starts. It takes longer, and on 15 data sets the default was better
  on all of them than `(16, 8)`. Other depths have not been compared with it.

### After the fit

Both models have the same methods:

| Method | What it does |
|---|---|
| `predict()` | fitted values and forecasts, including the level |
| `report()` | parameters, exponents, head coefficients and diagnostics |
| `diagnostics_["restarts"]` | the objective and exponents of every restart |
| `get_params()`, `set_params()` | save the parameters and load them into another model |
| `refit_head()` | update the head coefficients on new data, without training (not with `smoother="rw"`) |

## The smoother: level or trend

A sum of sinusoids moves around a constant, so a level that wanders, such as a random
walk, needs its own term. The argument `smoother` sets how the non-seasonal component (the level
or trend, as in STL) is estimated and extrapolated: `y = level + network`. The level never
enters the phases, and forecasts keep its last value, except for the smoothers with a drift or
slope (`"theta"`, `"theta_msoe"`, `"drift"`, `"local"`). `TwistGlobal` takes the same values.

| `smoother` | What it does |
|---|---|
| `"theta"` (default) | SES with drift (ETS(A,N,N) with the drift and harmonic columns as regressors, single source of error); forecasts with half the drift (Hyndman & Billah 2003). |
| `"ses"` | the same without the drift: flat forecasts |
| `"theta_msoe"` | the default before 0.31.0: Whittaker level (Kalman smoother of the local level model with drift, lambda by REML); forecasts with half the GLS drift |
| `"drift"` | the Whittaker level of `"theta_msoe"`; forecasts with the full GLS drift |
| `"local"` | Harvey's local linear trend; forecasts with the smoothed last slope |
| `"whittaker"` | flat; local level model smoother, lambda by REML |
| `"lowess"` | lowess smoother of the greybox package |
| `"supsmu"` | Friedman's super smoother of the greybox package |
| `"ma"` | centred moving average of one period |
| `"rw"` | random walk: the level is the last observation; the changes of `y` are fitted by the changes of the network (in `TwistGlobal` within every series) |
| `"twist"` | no smoother: `a + b t` and a trend clock of period twice the sample, harmonics up to a Rayleigh limit, fitted with the cycles, frozen at the end of the sample (forecasts continue the line; `trend_slope="half"` halves its slope; not with features `X`; docs/details.md, "Trend clock") |
| `None` | no non-seasonal component |

```python
s = TwistTS(periods=[24, 168])                              # theta
s = TwistTS(periods=[24, 168], smoother="lowess")              # lowess
s = TwistTS(periods=[24, 168], smoother=None)                  # no level
```

**How lowess is used.** `y` is smoothed, the network is fitted to the rest, and then `y` less the
network is smoothed again, because a part of the cycles stays in the first level, above all at
the end of the sample. Then the head is solved again.

**The window (`span`).** It is in the units of the time index and has to be wider than the
longest cycle, or the level takes over a part of that cycle.

* For `"lowess"` it comes from the longest period, as the trend window of R's
  `stl(s.window="periodic")`: the next odd number of observations from 1.5 periods, e.g. 253 for
  168. With a yearly cycle the window is 1.5 years, so the level can only follow slow changes;
  set `span` yourself if it has to be faster.
* For `"supsmu"` it is the longest period.

**Does it help?** Lowess cut the holdout error by about half on average over
simulated series and Taylor's electricity demand, and cost almost nothing when the level was
constant. Differences were worse than lowess on average, but were the best for the first day of
Taylor's demand.

With `"rw"`, the first observation has no fitted value (`NaN`).

## How it works

**Cross-sectional model (`Twist`).** A feature is scaled to `[-1, 1]` and enters as two angles,
`arccos(x)` and its mirror, so that positive weights can express both increasing and decreasing
effects. Each unit bends a weighted mix of these inputs with its own exponent, which gives a phase
`g_i`. With more than one layer, the units of the first feed the next, and the last one gives the
phases.

**Time-series model (`TwistTS`).** It is for regularly sampled series with fixed calendar
cycles. The figure shows it on hourly data, with the default warp and level (the shapes `k_j` and
the output are an illustration, not a fit):

![How TwistTS works on hourly data](docs/twist_hourly_explainer.png)

1. **Clocks.** Each cycle's position is `u_j = ((t + t0_j) mod m_j) / m_j`.
2. **Hidden layer 1 (warps).** Each position is bent by a learned shape `k_j`,
   `w_j = 1/2 + atan(k_j tan(pi (u_j - 1/2))) / pi`, which is smooth where one cycle meets the next
   (`warp="tan"`, the default). The slope is `k_j` in the middle of the cycle and `1/k_j` at its ends;
   `k_j = 1` is no warp. `warp="power"` uses a learned exponent instead, `w_j = u_j^d_j`.
3. **Hidden layer 2 (phases).** `g_i = 2 pi * sum_j n_{i,j} * w_j`, with fixed whole numbers
   `n_{i,j}`. Whole numbers keep every cycle boundary seamless. A cross term uses more than
   one clock in the same phase.
4. **Head.** The coefficients `c_0, c_{1,i}, c_{2,i}` are solved by least squares at every
   training step. With the tan warp each cosine enters less its mean over the cycle (`r_i` in the
   figure), so every cycle averages to zero.

By default the level is taken out of the data before the cycles are fitted, estimated once more after, and
added back in the output ([The smoother](#the-smoother-level-or-trend)).

With every `k_j = 1` (or `d_j = 1`) this is exactly multiple-seasonal harmonic regression.

In the code the head coefficients are `c0`, `a` and `e`, and the multipliers `n_{i,j}` are
`N`. All settings and the diagnostics
are described in [`docs/details.md`](docs/details.md); the figure is drawn by
`docs/twist_hourly_explainer.py`, which writes `docs/twist_hourly_explainer.svg`.

## Choosing the cycles and harmonics

For `TwistTS`. **With `harmonics="auto"`** (the default), terms are added one at a time, the most useful
first: the next harmonics of each cycle, and cross terms of two cycles. Their number is the one
with the lowest average MSE when the next longest cycle is forecast from four rolling origins.

* It needs more than three of every cycle it searches; with fewer, `fit` raises an error. Give
  the harmonics of such a cycle yourself and search the others, e.g.
  `harmonics=["auto", "auto", 3]` for periods `(24, 168, 8766)` on two years of hourly data.
* It chooses a model that forecasts well, not necessarily the true structure: in simulations it
  found exactly the right terms in about two thirds of the series, and otherwise mostly added a few.
* It costs little: 1 to 2 seconds with 1,000 hourly observations. With a cycle that is not a
  whole number of observations, or a very long one, it takes longer.
* `diagnostics_["search"]` has the validation MSE for every number of terms.

**If you set the harmonics yourself**, e.g. `harmonics=[3, 2], cross_terms=[{0: 1, 1: 1}]`:

> These rules come from reasoning about the design. They have not yet been tested on data.

* **Size.** Layer 1 has one warp per cycle (two if one bend cannot describe the cycle's shape;
  repeat the period, `periods=[24, 24, 168]`). Layer 2 has one phase per harmonic plus one per
  cross term, and each phase gives the head a sine and a cosine.
* **Harmonics per clock.** At least one, and at most half the observations per cycle. Stay
  well below that ceiling: near it, the harmonics fit any cycle shape and the exponent is no
  longer identified.
* **Nested cycles.** When one period is a whole multiple of another (168 = 7 × 24), drop the
  longer cycle's harmonics at multiples of the ratio (weekly 7, 14, …); they duplicate the
  shorter cycle's.
* **Long cycles.** Include a cycle only if the data cover at least two repetitions of it, and
  keep its harmonics few.
* **Cross terms.** Add one when a cycle's shape changes with another, for example a daily
  profile that differs by weekday: `cross_terms=[{0: 1, 1: 1}]`.
* **Choosing.** Start at the minimum design and add phases one at a time, keeping those that
  improve rolling-origin validation.

| Data | Cycles (observations per cycle) | Minimum design | Ceiling on harmonics per cycle |
|---|---|---|---|
| Hourly | day 24, week 168, year 8,766 | 3-3 | 12; 72 (after dropping duplicates); limited by data |
| Daily | week 7, year 365.25 | 2-2 | 3; limited by data |
| Weekly | year 52.18 | 1-1 | 26 |
| Monthly | year 12 | 1-1 | 6 |
| Quarterly | year 4 | 1-1 | 2 |

Periods need not be whole numbers; only the multipliers must be. The top harmonic of an even
period (the 12th daily one) has nearly collinear sine and cosine, so keep the head's `ridge`
above zero if you use it.

```python
TwistTS(periods=[24, 168, 8766], harmonics=1)                 # minimum hourly design
TwistTS(periods=[24, 168, 8766],
              harmonics=[range(1, 5), [h for h in range(1, 10) if h % 7], [1, 2]],
              cross_terms=[{0: 1, 1: 1}])
```

## Practical notes

From verification runs on simulated data; the numbers are in
[`verification/results/summary.md`](verification/results/summary.md).

* **If you set the harmonics or layers yourself, compare the restarts** (`diagnostics_["restarts"]`).
  They often disagree, and failed ones can end at extreme exponents.
* **Interpret `d` with care in `Twist`.** With several units many exponent
  combinations fit equally well, so `d` describes the fit, not the process.
* **Leave the exponent penalty off** (`lambda_exponent=0`). It biases `d` towards 1.
* **With `warp="power"`, seasonal start shifts can stick** where a sample sits exactly on a cycle boundary, because
  `u^d` has a kink there. It happens to weekly and yearly clocks alike; starting off the grid
  did not help. `warp="tan"` (the default) is smooth across the boundary and no shift stuck with it, but it
  bends the cycle differently: on data from one warp the other fitted 1.7 to 4.7 times the
  noise variance out of sample. Try both and compare them on held-out data.

## Verification

The models are checked against an independent NumPy implementation written only from
[`tests/REFERENCE_SPEC.md`](tests/REFERENCE_SPEC.md), by `torch.autograd.gradcheck` on the
full objective, and by identities that must hold exactly (layer collapse, permutation,
seasonal periodicity and continuity). `verification/self_recovery.py` refits data simulated
from known TWIST models (it needs version 0.16.0, which had a time index in `Twist`).

## How to cite

If you use TWIST in academic work, please cite it as described in
[`CITATION.cff`](CITATION.cff), or use GitHub's "Cite this repository" button.

## Licence

Copyright 2026 OpenForecast Ltd. Licensed under the Apache License, Version 2.0; see
[`LICENSE`](LICENSE).
