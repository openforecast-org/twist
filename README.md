# TWIST: Trainable Warps Inside Sinusoidal Terms

TWIST is a research prototype of a neural network that models a response as a sum of
sinusoids. Their phases are learned, monotone, power-law functions of the inputs:

    y_hat = c_0 + sum_k c_k * sin(g_k(inputs))

The hidden layers compute the phases `g_k`. Each hidden unit takes a positive weighted sum of
its inputs and raises it to a learned power, `out = (sum_i w_i x_i)^d + b`. With `d > 1` the
oscillation speeds up along the input, with `d < 1` it slows down, and with `d = 1` it is an
ordinary sinusoid. With every exponent equal to 1 the model reduces to a Fourier-type model,
and training starts there. Every quantity inside the hidden layers is positive by
construction, so the powers are always defined. Angles are never wrapped between layers; only
the final sine is periodic.

The package is written in PyTorch and runs in double precision. It aims to be correct and
readable, not fast.

## What is implemented

**`twist.Twist`: the general model.** It accepts any mix of:

* **ordinary features.** Each is scaled to `[-1+eps, 1-eps]` using the training minimum and
  maximum (clipped at prediction time), then encoded as `theta = arccos(x)` and its mirror
  `pi - theta`. The mirror lets positive weights express both increasing and decreasing
  dependence.
* **a time index.** It is rescaled so that the training sample runs from 0 to 1. Each
  first-layer unit sees `t + s_j`, where `s_j > 0` is a learned origin shift. Time may run
  past 1 at prediction time.

Hidden units have positive weights. The positivity map is swappable: `"exp"`, `"softplus"` or
your own `twist.Positivity`. Each exponent is `d = exp(mu_layer + deviation_unit)`. A layer is
either `"individual"` (each unit has its own exponent) or `"shared"` (one exponent for the
layer). By default the first layer is individual and later layers are shared. Offsets are
`b >= 0`, except in the last hidden layer, where `b` is a free phase offset. Optional ridge
penalties can be put on the layer means (`lambda_mu`) and on the deviations (`lambda_dev`).

**`twist.SeasonalTwist`: the seasonal variant.** It is for regularly sampled series with
fixed calendar periods such as 24, 168 and 8766 hours. Each clock is a warped position in its
cycle, `u^d` with `u = ((t + t0) mod m) / m`. Each component has the phase
`2 pi * sum_c n_c * clock_c + b`, where the multipliers `n` are fixed whole numbers. A whole
number keeps the sine continuous at cycle boundaries for any `d`. With every `d = 1` the
model is exactly multiple-seasonal harmonic regression.

**Both models**

* **Head.** The coefficients `c` are not learned by gradient descent. They are solved by
  ridge least squares at every step, and training differentiates through the solve. The
  intercept is not penalised.
* **Training.** Training is full-batch Adam on MSE plus the penalties, with gradient
  clipping. The model is fitted from several random restarts, and the best one is kept.
* **Diagnostics** (in `model.diagnostics_` and `model.report()`):
  * the loss path of every restart, and the exponents and shifts each restart reached
  * the range of each phase `g_k` over the training data
  * how often the floor under `z` was hit
  * the largest phase change between consecutive time steps, compared with `pi`. A change
    above `pi` per step means aliasing; an optional penalty (`alias_penalty`) discourages it.

## Usage

```python
import numpy as np
from twist import Twist, SeasonalTwist

# general model: columns 0 and 2 are features, column 1 is the time index
m = Twist(hidden=(16, 8), n_restarts=5, n_steps=3000, lr=0.005)
m.fit(X, y, features=[0, 2], time=1)
y_hat = m.predict(X_new)
rep = m.report()          # exponents, shifts, coefficients, weights, diagnostics

# seasonal model on an hourly series
s = SeasonalTwist(periods=[24, 168], harmonics=[3, 2], cross_terms=[{0: 1, 1: 1}])
s.fit(t, y)
s.report()["exponents"]   # one warp exponent per clock
```

`examples/example.py` fits both models to simulated data and plots each fit with its
diagnostics. Run the tests with `pytest -q`; they take about 2 minutes on one core.

Install the dependencies with `pip install torch numpy matplotlib pytest`.

## Choosing clocks and terms for the seasonal model

> These rules come from reasoning about the design. They have not yet been tested on data.

`SeasonalTwist` has two layers. Layer 1 holds the **clocks**, and layer 2 holds the **terms**.
A design written as "3-3" means 3 clocks and 3 terms.

* **Layer 1 width.** The number of clocks is the number of seasonal cycles times the clocks per
  cycle. The default is one clock per cycle. Use two when a single bend cannot describe the
  cycle's shape; each clock then has its own exponent and start shift. In code, repeat the
  period: `periods=[24, 24, 168]`.
* **Layer 2 width.** The number of terms is the sum of the harmonics over all clocks, plus any
  cross terms. Each term is a sine–cosine pair (`pairs=True`), so the head has
  `2 × terms + 1` coefficients.
* **Lower bound.** Use at least one harmonic per clock.
* **Upper bound per clock.** Use at most half the observations per cycle. Above that,
  harmonics alias.
* **Stay well below the upper bound.** Near it, the harmonics can fit any cycle shape whatever
  the clock does, so the exponent is no longer identified. A warp is worth estimating only
  when a few harmonics have to carry the shape.
* **Nested cycles.** When one period is a whole multiple of another (168 = 7 × 24), drop the
  longer cycle's harmonics at multiples of that ratio (weekly harmonics 7, 14, …). They
  duplicate the shorter cycle's harmonics.
* **Long cycles are limited by data, not by aliasing.** Include a cycle only if the data cover
  at least two full repetitions of it, and keep its harmonics few.
* **Cross terms are optional.** Add one when one cycle's shape changes with another, such as a
  daily profile that differs by weekday: `cross_terms=[{0: 1, 1: 1}]`.
* **Choosing within the range.** Start at the minimum design, and add terms one at a time,
  keeping those that improve rolling-origin validation.

| Data | Cycles (observations per cycle) | Minimum design | Cap on harmonics per cycle |
|---|---|---|---|
| Hourly | day 24, week 168, year 8,766 | 3-3 | 12; 84 (72 after dropping duplicates); limited by data |
| Daily | week 7, year 365.25 | 2-2 | 3; limited by data |
| Weekly | year 52.18 | 1-1 | 26 |
| Monthly | year 12 | 1-1 | 6 |
| Quarterly | year 4 | 1-1 | 2 |

The caps are ceilings, not targets: see "Stay well below the upper bound" above.

Two details:

* **Non-integer periods** such as 8,766 or 52.18 are fine. Only the multipliers have to be
  whole numbers; the periods do not.
* **The top harmonic of an even period** (the 12th daily harmonic, for example) has only a
  cosine when the clock is unwarped. Its sine and cosine are then collinear, and nearly so
  when the clock is warped. The ridge in the head (`ridge`, default `1e-6`) deals with this,
  so do not set it to zero if you use that harmonic.

For example, the minimum hourly design, and a larger one that drops the duplicated weekly
harmonics:

```python
SeasonalTwist(periods=[24, 168, 8766], harmonics=1)
SeasonalTwist(periods=[24, 168, 8766],
              harmonics=[range(1, 5), [h for h in range(1, 10) if h % 7], [1, 2]],
              cross_terms=[{0: 1, 1: 1}])
```

## Practical notes

* **Use restarts and expect them to disagree.** The loss is highly non-convex in the
  frequencies. On `sin(w t^1.5)`, between two and four of eight restarts find the true
  exponent; the others stop in other local optima. Compare restarts in
  `diagnostics_["restarts"]`.
* **The weight, exponent, origin shift and offset trade off along a narrow valley**, because
  `(w (t + s))^d + b` can bend in several nearly equivalent ways. Adam follows this valley
  only with a small learning rate (about 0.005) and several thousand steps. With larger
  learning rates, single-unit fits often stall.

## How to cite

If you use TWIST in academic work, please cite it as described in
[`CITATION.cff`](CITATION.cff). GitHub's "Cite this repository" button shows the same
information.

## Licence

Copyright 2026 OpenForecast Ltd. Licensed under the Apache License, Version 2.0; see
[`LICENSE`](LICENSE).
