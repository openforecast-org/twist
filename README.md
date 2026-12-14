# TWIST: Trainable Warps Inside Sinusoidal Terms

TWIST is a research prototype of a neural network that models a response as a sum of
sinusoids. Their phases are learned, monotone, power-law functions of the inputs:

    y_hat = c_0 + sum_k (a_k * sin(g_k) + e_k * cos(g_k)),   g_k = g_k(inputs)

The hidden layers compute the phases `g_k`. Each hidden unit raises a positive weighted sum of
its inputs to a learned power `d`. With `d > 1` the oscillation speeds up along the input,
with `d < 1` it slows down, and with `d = 1` it is an ordinary sinusoid. With every exponent
equal to 1 the model reduces to a Fourier-type model, and training starts there. Every
quantity inside the hidden layers is positive by construction, so the powers are always
defined. Angles are never wrapped between layers; only the final sine and cosine are periodic.

The package is written in PyTorch and runs in double precision. It aims to be correct and
readable, not fast.

## What is implemented

**`twist.Twist`: the general model.** It accepts any mix of:

* **ordinary features.** Each is scaled to `[-(1-eps), 1-eps]` using the training minimum and
  maximum (clipped at prediction time), then encoded as `theta = arccos(x)` and its mirror
  `pi - theta`, both divided by `pi`. The mirror lets positive weights express both
  increasing and decreasing dependence.
* **a time index**, scaled to `tau` in `[0, 1]` over the training sample and not clipped, so
  it may run past 1 at prediction time. First-layer unit `j` sees `(tau + s_j) / (1 + s_j)`,
  where `s_j > 0` is a learned origin shift.

Every first-layer input therefore lies in `(0, 1]` on the training data.

* **First hidden layer:** `h_j = A_j * z_j^d_j + b_j`, with `z_j = sum_i p_ji x_i`. The
  mixing weights `p_ji` are positive and sum to 1, so `z_j <= 1` on the training data. The
  amplitude `A_j > 0` is then the largest phase the unit reaches, and `d_j` only bends the
  curve: size and shape are separate parameters.
* **Later hidden layers:** `h_j = (sum_i w_ji h_i)^d_j + b_j`, with `w > 0`.
* **Offsets** `b >= 0` are kept by projection after each optimiser step. The last hidden layer
  has no offset, because the sine and cosine pair in the output already sets each phase.
* **Exponents** are `d = exp(mu_layer + deviation_unit)`. A layer is `"individual"` (each
  unit has its own exponent) or `"shared"` (one exponent for the layer); by default the first
  layer is individual and later layers are shared. `fix_exponents` holds them at 1 in every
  layer (`True`) or in the listed layers (for example `[1]`). Optional ridge penalties act on the layer
  means (`lambda_mu`) and on the deviations (`lambda_dev`).
* **Positivity map:** `"exp"` (the default), `"softplus"` or your own `twist.Positivity`. It
  is used for `A`, `w`, `s` and, normalised, for `p`.
* **Starting amplitudes:** `init="spread"` spreads them so that the units start between 0.5
  and `max_cycles` cycles over the data. `init="periodogram"` takes them from the largest
  periodogram peaks of `y`, and needs a regularly sampled time index as the only input. The
  default, `"auto"`, uses the periodogram whenever it applies and the spread otherwise.

**`twist.SeasonalTwist`: the seasonal variant.** It is for regularly sampled series with
fixed calendar periods such as 24, 168 and 8766 hours. Each clock is a warped position in its
cycle, `u^d` with `u = ((t + t0) mod m) / m`, and exactly 0 at `u = 0`. Each term has the
phase `2 pi * sum_c n_c * clock_c`, where the multipliers `n` are fixed whole numbers. A
whole number keeps the sine continuous at cycle boundaries for any `d`. With every `d = 1`
the model is exactly multiple-seasonal harmonic regression.

**Both models**

* **Head.** Each phase enters the output as a sine and cosine pair. The coefficients
  `c_0, a, e` are solved by ridge least squares at every step, and training differentiates
  through the solve. The intercept is not penalised.
* **Loss.** The loss is the MSE on standardised `y`, plus the optional penalties: a ridge on
  every log-exponent (`lambda_exponent`, default 0, shrinks `d` towards 1), on layer means
  and deviations, and on aliasing. Because `y` is standardised, the penalty weights do not
  depend on the units of `y`.
  Predictions and `diagnostics_["mse"]` are in the original units.
* **Training** has two stages:
  1. Full-batch Adam with gradient clipping. For the first `stage1_fraction` of the
     `n_steps` (default 25% of 2000), every exponent stays at its starting value (1) and
     every origin or start shift stays fixed; then all are released.
  2. An L-BFGS polish of the same objective (`lbfgs=True`, `lbfgs_iter=200`). Its result is
     kept only if the objective improved.

  The model is fitted from several restarts (`n_restarts=20`) and the best one is kept. In
  the seasonal model, restart `r` of `R` starts each clock's shift at
  `m * (q + 0.5) / R`: evenly spread over the cycle, in an order shuffled independently for
  each clock.
* **Natural parameters.** `get_params()` and `set_params()` read and write the natural
  parameter values (amplitudes, mixing weights, weights, exponents, shifts, offsets, head
  coefficients) as plain arrays. `fit(..., start=params)` starts training from given values,
  and `refit_head()` re-solves the head on new data.
* **Diagnostics** (in `model.diagnostics_` and `model.report()`):
  * the loss path of every restart, and the exponents and shifts each restart reached
  * the range of each phase `g_k` over the training data
  * how often the floor under `z` was hit
  * the largest phase change per time step, compared with `pi`. A change above `pi` per step
    means aliasing; an optional penalty (`alias_penalty`) discourages it. In the general
    model this is the derivative of the phase with respect to time alone, times the gap to
    the next time point, so changes in feature values between rows do not count. In the
    seasonal model it is the advance within the current cycle.

## Usage

```python
import numpy as np
from twist import Twist, SeasonalTwist

# general model: columns 0 and 2 are features, column 1 is the time index
m = Twist(hidden=(16, 8))
m.fit(X, y, features=[0, 2], time=1)
y_hat = m.predict(X_new)
rep = m.report()          # natural parameters, head coefficients, diagnostics

# seasonal model on an hourly series
s = SeasonalTwist(periods=[24, 168], harmonics=[3, 2], cross_terms=[{0: 1, 1: 1}])
s.fit(t, y)
s.report()["exponents"]   # one warp exponent per clock
```

`examples/example.py` fits both models to simulated data and plots each fit with its
diagnostics. Run the tests with `pytest -q`; they take about 5 minutes on one core.

Install the dependencies with `pip install torch numpy matplotlib pytest`.

## TWIST for time series

For a regularly sampled series with fixed calendar cycles, use `SeasonalTwist`. The figure
shows it on hourly data with three cycles (hour of day, day of week, week of year):

![How the seasonal TWIST model works on hourly data](docs/twist_hourly_explainer.png)

1. **Clocks.** The time index gives each cycle's position, `u_j = ((t + t0_j) mod m_j) / m_j`.
2. **Hidden layer 1 (warps).** Each position is bent by a learned exponent, `w_j = u_j^d_j`.
3. **Hidden layer 2 (phases).** Each phase is `g_i = 2 pi * sum_j n_ij * w_j`, with fixed
   whole numbers `n_ij`. Cross terms use more than one clock in the same phase.
4. **Head.** `y_hat = c_0 + sum_i (c_1i * sin g_i + c_2i * cos g_i)`, solved by least squares.

In the code, `t0`, `d` and `N` are `t0_j`, `d_j` and `n_ij`, and the head's `a` and `e` are
`c_1i` and `c_2i`. An editable version of the figure is in `docs/twist_hourly_explainer.svg`.

### Choosing clocks and terms for the seasonal model

> These rules come from reasoning about the design. They have not yet been tested on data.

`SeasonalTwist` has two layers. Layer 1 holds the **clocks**, and layer 2 holds the **terms**.
A design written as "3-3" means 3 clocks and 3 terms.

* **Layer 1 width.** The number of clocks is the number of seasonal cycles times the clocks per
  cycle. The default is one clock per cycle. Use two when a single bend cannot describe the
  cycle's shape; each clock then has its own exponent and start shift. In code, repeat the
  period: `periods=[24, 24, 168]`.
* **Layer 2 width.** The number of terms is the sum of the harmonics over all clocks, plus any
  cross terms. Each term is a sine–cosine pair, so the head has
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

## Verification

* `tests/test_reference.py` compares the models with an independent NumPy implementation
  (`tests/reference_numpy.py`). That implementation was written from
  `tests/REFERENCE_SPEC.md` alone, without access to this code. The comparison uses 25
  random parameter sets per model, loaded through `set_params`.
* `tests/test_gradcheck.py` runs `torch.autograd.gradcheck` on the full training objective,
  including the differentiated least-squares solve.
* `tests/test_identities.py` checks identities that must hold exactly: layer collapse, the
  old against the new first-layer form, pairs, permutation, seasonal periodicity and
  continuity, the mirror and clipping, and positivity.
* `verification/self_recovery.py` fits data simulated from TWIST with known parameters.
  Its results are in `verification/results/summary.md`.

## Practical notes

These come from the verification runs in `verification/` (December 2026, simulated data).

* **Starting frequencies matter most.** On `sin(2 pi 3 t^1.5)` and `sin(2 pi 6 t^1.6)`
  with a time index as the only input, the periodogram start brings all 20 of 20 restarts
  to the true exponent. The spread start brings 10/20 and 6/20. With features present only
  the spread start is available, which is why the default is 20 restarts.
* **Use restarts and expect them to disagree.** On noise-free data simulated from TWIST,
  between 5 and 6 of 20 default restarts reach the true exponents in the small models.
  Without a penalty, failed restarts can end at extreme exponents (from below 0.01 to
  above 30). Compare restarts in `diagnostics_["restarts"]`.
* **First-layer exponents of wider networks are not identified,** even with the later
  layer linear. On a 4-2 network with a feature and time, 10 of 20 restarts fit the
  function to within 1e-4 of its variance, but none at the true exponents: the two best
  fits (1.6e-7 of the variance each) have first-layer exponents (1.03, 0.93, 2.06, 1.22)
  and (0.38, 2.37, 1.02, 1.21) against the true (1.3, 0.8, 1.1, 1.6). This holds with the
  second-layer exponent free or fixed at 1. Read the exponents of a wide model as a
  description of one fit, not as estimates.
* **The exponent penalty biases `d` towards 1**, which is why it is off by default. Started
  next to the truth on noise-free data, `lambda_exponent=1e-3` leaves exponent errors of
  up to 0.49.
* **Seasonal start shifts stick at sampling-grid points.** Where a sampled time sits
  exactly on a cycle boundary, the objective has a kink in `t0` for any `d != 1`. For
  `d < 1` the kink has an infinite slope, because `u^d` does at `u = 0`. In a 20-restart
  fit of the example series, 17 restarts ended with the weekly shift exactly on the grid,
  and their median MSE was 17% above that of the others. The best restart was not stuck.
  Starting every shift off the grid (`off_grid=True`) did not help (16 of 20 still ended on
  the grid), because the optimiser walks into the kinks from anywhere nearby. Rely on
  restarts and compare them.

## How to cite

If you use TWIST in academic work, please cite it as described in
[`CITATION.cff`](CITATION.cff). GitHub's "Cite this repository" button shows the same
information.

## Licence

Copyright 2026 OpenForecast Ltd. Licensed under the Apache License, Version 2.0; see
[`LICENSE`](LICENSE).
