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

## Install and quick start

```
pip install torch numpy greybox matplotlib pytest
```

```python
from twist import Twist, SeasonalTwist

# general model: columns 0 and 2 are features, column 1 is the time index
m = Twist(hidden=(16, 8))
m.fit(X, y, features=[0, 2], time=1)
y_hat = m.predict(X_new)
m.report()                # parameters, head coefficients, diagnostics

# seasonal model on an hourly series
s = SeasonalTwist(periods=[24, 168], harmonics=[3, 2], cross_terms=[{0: 1, 1: 1}])
s.fit(t, y)
s.report()["exponents"]   # one warp exponent per clock
```

`examples/example.py` fits both models to simulated data and plots the fits. `pytest -q` runs
the tests (about 5 minutes on one core).

## How it works

**General model (`Twist`).** It takes any mix of features and a time index. A feature is
scaled to `[-1, 1]` and enters as two angles, `arccos(x)` and its mirror, so that positive
weights can express both increasing and decreasing effects. A time index is scaled to
`[0, 1]` and enters with a learned origin shift. The first hidden layer bends a weighted mix
of the inputs with its own exponent per unit; later layers share one exponent each. The last
hidden layer gives the phases `g_i`.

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
`N`. Training uses Adam and then L-BFGS, with 20 restarts, of which the seasonal model finishes only
the best two. All settings and the diagnostics
are described in [`docs/details.md`](docs/details.md); an editable figure is in
`docs/twist_hourly_explainer.svg`.

## Time series

**With the general model**, a time index alone is enough for signals whose frequency drifts.
Each first-layer unit has a learned origin shift, because a power law depends on where time
starts. The starting frequencies come from the periodogram, also when there are features or
gaps in time. With time alone, prefer one hidden layer. With `d > 1` the frequency keeps rising beyond the sample, so forecasts
are only sensible over a short horizon.

**With the seasonal model**, choose the clocks and phases as follows.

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
