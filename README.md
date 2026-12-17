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
| A regularly sampled series with known cycles (day, week, year), no features | `SeasonalTwist` |
| Features, with or without a time index; or cycles with unknown or drifting frequency | `Twist` |

## How to use it

### `SeasonalTwist`

```python
import numpy as np
from twist import SeasonalTwist

t = np.arange(len(y))                                  # hours
s = SeasonalTwist(periods=[24, 168], harmonics="auto")
s.fit(t, y)
forecast = s.predict(np.arange(len(y), len(y) + 168))  # the week ahead
s.term_labels                                          # the harmonics and cross terms chosen
s.report()["exponents"]                                # one warp exponent per clock
```

You choose the periods, in the units of `t`. **We recommend `harmonics="auto"`**, which chooses the
harmonics and cross terms by how well they forecast (see
[Choosing the cycles and harmonics](#choosing-the-cycles-and-harmonics)). The default is three
harmonics per cycle. The other defaults are the recommended settings.
By default a changing level is taken out with lowess (see
[Changing level](#changing-level-lowess-supsmu-and-differences)).

### `Twist`

```python
from twist import Twist

# columns 0 and 2 of X are features, column 1 is the time index
m = Twist(hidden=(16,), optimizer="rprop", unit_penalty=1, n_restarts=10)
m.fit(X, y, features=[0, 2], time=1)
forecast = m.predict(X_new)                            # the same columns as X
m.report()["units_on"]                                 # which units are in use
```

`X` can be an array or a pandas DataFrame, with column names instead of numbers. Without
`features`, every column except `time` is a feature; `features=[]` uses the time index alone.

**Recommended settings.** These are not the defaults yet, so set them yourself:

* **One hidden layer of 16 units, with `unit_penalty=1` and `optimizer="rprop"`.** The penalty
  switches off the units that are not needed, so 16 is an upper limit and need not be tuned: 24
  units did about as well. If all 16 stay on (`units_on`), try more. Over eight test series, the
  holdout error was 26% lower than with the defaults (`hidden=(16, 8)`, Adam, no penalty), but
  the penalty was developed on the same series.
* **Two layers, e.g. `hidden=(16, 8)`, only if you expect a feature to shift the timing of a
  cycle non-linearly**, such as a daily peak that moves with temperature. One layer cannot
  follow that: on a simulated example the second layer halved the holdout error. On the other
  eight series it made it 37% higher on average. The penalty does not choose the number of
  layers, so compare both on held-out data.
* **`unit_penalty` without `optimizer="rprop"` is an error, and Rprop without the penalty
  overfits.** Use them together.
* **A level only where it is needed.** `level=None` is the default.

One restart takes about 7 seconds with 1,000 observations on one core.

### After the fit

Both models have the same methods:

| Method | What it does |
|---|---|
| `predict()` | fitted values and forecasts, including the level |
| `report()` | parameters, exponents, head coefficients and diagnostics |
| `diagnostics_["restarts"]` | the objective and exponents of every restart |
| `get_params()`, `set_params()` | save the parameters and load them into another model |
| `refit_head()` | update the head coefficients on new data, without training (not with `level="diff"`) |

## Changing level: lowess, supsmu and differences

A sum of sinusoids moves around a constant, so a level that wanders, such as a random
walk, needs its own term. `level` adds one to either model. The level never enters the phases,
and forecasts keep its last value: there is no trend.

| `level` | What it does | When |
|---|---|---|
| `"lowess"` | `y = level + network`, the level from a lowess smoother | the default in `SeasonalTwist`; the first one to try in `Twist` |
| `"supsmu"` | the same with Friedman's super smoother | an alternative to lowess |
| `"diff"` | the changes of `y` are fitted by the changes of the network | short horizons |
| `None` | no level | the default in `Twist`; `y` with a constant level |

```python
s = SeasonalTwist(periods=[24, 168])                              # lowess
s = SeasonalTwist(periods=[24, 168], level=None)                  # no level
m = Twist(hidden=(16,), optimizer="rprop", unit_penalty=1,
          level="lowess", span=1.75 * 168)                        # longest cycle: 168
```

**How lowess is used.** `y` is smoothed, the network is fitted to the rest, and then `y` less the
network is smoothed again, because a part of the cycles stays in the first level, above all at
the end of the sample. `SeasonalTwist` then only solves the head again; `Twist` trains once more.

**The window (`span`).** It is in the units of the time index and has to be wider than the
longest cycle, or the level takes over a part of that cycle.

* `SeasonalTwist` takes it from the longest period, as the trend window of R's
  `stl(s.window="periodic")`: the next odd number of observations from 1.5 periods, e.g. 253 for
  168. With a yearly cycle the window is 1.5 years, so the level can only follow slow changes;
  set `span` yourself if it has to be faster.
* `Twist` looks for the longest cycle in the data and takes 1.75 of it. It often misses a long
  cycle on top of a random walk, so **set `span` if you know the cycle**.
* For `"supsmu"` the window is one cycle in both models.

**Does it help?** In `SeasonalTwist`, lowess cut the holdout error by about half on average over
simulated series and Taylor's electricity demand, and cost almost nothing when the level was
constant. In `Twist` it helped with a random walk and with demand on time alone, and did harm on
most of the other series, where the network managed without it.
Differences were worse than lowess on average in both, but were the best for the first day of
Taylor's demand in `SeasonalTwist`.

With `"diff"`, the first observation has no fitted value (`NaN`).

## How it works

**General model (`Twist`).** It takes any mix of features and a time index. A feature is
scaled to `[-1, 1]` and enters as two angles, `arccos(x)` and its mirror, so that positive
weights can express both increasing and decreasing effects. A time index is scaled to
`[0, 1]` and enters with a learned origin shift. The first hidden layer bends a weighted mix
of the inputs with its own exponent per unit; later layers share one exponent each. The last
hidden layer gives the phases `g_i`. With one layer, the first is also the last.

**Seasonal model (`SeasonalTwist`).** It is for regularly sampled series with fixed calendar
cycles. The figure shows it on hourly data:

![How the seasonal TWIST model works on hourly data](docs/twist_hourly_explainer.png)

1. **Clocks.** Each cycle's position is `u_j = ((t + t0_j) mod m_j) / m_j`.
2. **Hidden layer 1 (warps).** Each position is bent by a learned exponent, `w_j = u_j^d_j`.
3. **Hidden layer 2 (phases).** `g_i = 2 pi * sum_j n_{i,j} * w_j`, with fixed whole numbers
   `n_{i,j}`. Whole numbers keep every cycle boundary seamless. A cross term uses more than
   one clock in the same phase.
4. **Head.** The coefficients `c_0, c_{1,i}, c_{2,i}` are solved by least squares at every
   training step.

With every `d_j = 1` this is exactly multiple-seasonal harmonic regression.

In the code the head coefficients are `c0`, `a` and `e`, and the multipliers `n_{i,j}` are
`N`. Training uses Adam (or Rprop) and then L-BFGS, with 20 restarts, of which the seasonal model finishes only
the best two. All settings and the diagnostics
are described in [`docs/details.md`](docs/details.md); an editable figure is in
`docs/twist_hourly_explainer.svg`.

## Choosing the cycles and harmonics

For `SeasonalTwist`. **With `harmonics="auto"`**, terms are added one at a time, the most useful
first: the next harmonics of each cycle, and cross terms of two cycles. Their number is the one
with the lowest average MSE when the next longest cycle is forecast from four rolling origins.

* It needs more than three of the longest cycles. With less, it uses one harmonic per cycle.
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
SeasonalTwist(periods=[24, 168, 8766], harmonics=1)                 # minimum hourly design
SeasonalTwist(periods=[24, 168, 8766],
              harmonics=[range(1, 5), [h for h in range(1, 10) if h % 7], [1, 2]],
              cross_terms=[{0: 1, 1: 1}])
```

## Practical notes

From verification runs on simulated data; the numbers are in
[`verification/results/summary.md`](verification/results/summary.md).

* **Prefer the periodogram start** (the default when there is a time index). With time alone it found the
  true exponent in every restart, the spread start in a third to a half. Next to features it
  finds fast cycles that the spread start misses; for slow movement only, try `init="spread"`.
* **Drifting frequencies.** With `d > 1` the frequency of a `Twist` unit keeps rising beyond the
  sample, so forecasts are only sensible over a short horizon.
* **Use restarts and compare them** (`diagnostics_["restarts"]`). They often disagree, and
  failed ones can end at extreme exponents.
* **Interpret `d` only in one-hidden-layer models.** In wider networks many exponent
  combinations fit equally well, so `d` describes the fit, not the process.
* **Leave the exponent penalty off** (`lambda_exponent=0`). It biases `d` towards 1.
* **Seasonal start shifts can stick** where a sample sits exactly on a cycle boundary, because
  `u^d` has a kink there. It happens to weekly and yearly clocks alike; starting off the grid
  did not help. `warp="tan"` is smooth across the boundary and no shift stuck with it, but it
  bends the cycle differently: on data from one warp the other fitted 1.7 to 4.7 times the
  noise variance out of sample. Try both and compare them on held-out data.

## Verification

The models are checked against an independent NumPy implementation written only from
[`tests/REFERENCE_SPEC.md`](tests/REFERENCE_SPEC.md), by `torch.autograd.gradcheck` on the
full objective, and by identities that must hold exactly (layer collapse, permutation,
seasonal periodicity and continuity). `verification/self_recovery.py` refits data simulated
from known TWIST models.

## How to cite

If you use TWIST in academic work, please cite it as described in
[`CITATION.cff`](CITATION.cff), or use GitHub's "Cite this repository" button.

## Licence

Copyright 2026 OpenForecast Ltd. Licensed under the Apache License, Version 2.0; see
[`LICENSE`](LICENSE).
