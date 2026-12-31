# The square second layer in the package: `TwistTS(hidden=...)`, version 0.39.0

Follows `square_layer_rules.md`. Lab record: study `twist-interactions`, decision DC11, runs RN35 (checks), RN36 (comparison), RN37 (year clock). Exploration only: exploration part of the electricity data and simulated series; no holdout was read.

## Findings

* **The package forecasts as well as the prototype's "Square 3 average", in less time.** Mean / median RMSSE, 48 hours; differences are paired, standard errors over the 11 origins (electricity) or the 88 series (hourly).

| | electricity, 121 fits | simulated hourly, 88 series |
| --- | --- | --- |
| Basic (no hidden layer, no year) | 1.847 / 1.339 | 1.053 / 0.901 |
| prototype, average of four starts | 1.553 / 1.068 | 0.816 / 0.666 |
| **package, average of four starts** | **1.526 / 1.056** | **0.821 / 0.668** |
| package less prototype | -0.027 (0.029) | +0.005 (0.004) |
| package, start with the lowest objective | 1.546 / 1.110 | 0.818 / 0.668 |
| CPU seconds per fit, prototype / package | 23.9 / 15.6 | 65.6 / 46.5 |
| of them layer 1, prototype / package | 11.8 / 10.7 | 39.0 / 35.6 |
| so the nodes, prototype / package | 12.1 / 4.9 | 26.6 / 11.0 |

* Neither speed change costs accuracy beyond the error. One hourly series (week-year, 0.2) carries +0.316 of the hourly difference; without it the mean difference is +0.001. The median difference is +0.0001 hourly and -0.020 on electricity.
* **Training the starts in one batch saves no time.** The same starts one after another take 4.5 against 4.8 CPU seconds on electricity and 9.4 against 10.5 hourly, with the same objectives (largest relative difference 0). The gain comes from starting at three nodes and from filtering in blocks that fit the processor's cache. The batch is kept, as agreed; a loop would be as good.
* **The year.** The prototype had no yearly clock in layer 1 and added it afterwards, shift 0, not warped. The brief's wording, "its clock as layer 1 leaves it", would not do the same: with 0 harmonics the yearly clock is never trained and stays at its starting value, k = 1/2 at an arbitrary shift; it also takes yearly harmonics out of the first level and stops the search from merging hours. The package therefore leaves such a cycle out of the fit of layer 1 and does not warp it, as the prototype. Difference at the last origin of the 11 electricity series (RN37): forecasts apart by 0.385 on average (root mean square, scaled); mean RMSSE 1.078 against 0.955 as built; 58 against 18 CPU seconds.

## What was built (`twist/hidden.py`, `twist/ts.py`)

* Arguments `hidden`, `activation`, `hidden_harmonics`, `hidden_starts=4`. Equations, limits and rules: `docs/details.md`, "Hidden layer".
* Smoothers `"theta"`, `"ses"` and `None`; other smoothers and features `X` raise a `ValueError`; several layers a `NotImplementedError`. `TwistGlobal` has no such argument (`TypeError`).
* **Starts at the final number of nodes** (chosen before any comparison): two at eigenvectors of the residual form, those with the largest and those with the smallest eigenvalues, and two at random directions. The prototype grew 1, 2, 3 nodes, with each new node at either end or at random, or all nodes at random.
* **tan.** The definition proposed in the brief is sound as it stands. Written as (2/pi) atan2(k sin a + c cos a, cos a), a = pi s / 2, it has slope k / ((k sin a + c cos a)^2 + cos^2 a) by s, 1/k at the ends, and no pole. Starts at k = 1, c = 1, since k = 1, c = 0 is in the head already.
* **Change to the slopes.** The prototype left the movement of a node's ridge weight out of its slopes. With the ridge of the package one of four descents of a trial fit then stopped with "no step" short of the minimum. The package includes it.
* The default of `hidden_harmonics` keeps at least one harmonic per cycle, also where the cap would give 0 (periods 12 and 12.5).
* `refit_head` on the training sample changes a model with a hidden layer slightly: it works on y less the stored level, without the filter.

## Checks (RN35 and the tests)

| check | result |
| --- | --- |
| `hidden=None` against version 0.38.2, 11 fits (`tests/default_cases.py` and two with all defaults) | bit for bit |
| layer 1 of a model with a hidden layer against the ordinary fit | bit for bit (test) |
| square of a + b against the product column ab, ridge 1e-6 / 1e-12, in standard deviations of the series | 1.5e-7 / 1.5e-13 |
| three power nodes at d = 1, three tan nodes at k = 1, c = 0, against no nodes, ridge 1e-6 / 1e-12 | 4.2e-7 / 4.2e-13 |
| slopes against central differences, share of the largest: square, power, tan | 6e-9, 5e-9, 3e-9 |
| `torch.autograd.gradcheck` for each activation, with and without a level | passes |
| starts together against one by one | equal objectives in all 209 fits |
| `predict` against the window solver of the study | 1e-10 |

New tests: `tests/test_hidden.py`, `test_gradcheck_hidden` in `tests/test_gradcheck.py`. `tests/REFERENCE_SPEC.md` covers the power warp of the clocks, not this layer; it and `tests/reference_numpy.py` are untouched.

## Conditions of the comparison

Same series, origins, windows and random seeds as RN31 and RN32, whose means the prototype repeats (1.553 / 1.068, 0.816 / 0.666). The package ran with its defaults; layer 1 of the prototype had four times the default limits on training steps, so in 2 of 88 hourly series the terms of layer 1 differ. Nodes: at most 200 steps in both; the limit stopped 1.4% of the starts on electricity and 3.7% hourly. For the simulated series the clocks, alpha and nodes of the first window are held over the 12 origins and the head and level solved again by the study's code, for both. 30 minutes with 10 processes; no fit failed.

## Untested

* Forecasts with `"power"` and `"tan"`. In one trial fit most of their starts reached the limit of 200 steps.
* More than one hidden layer (not implemented).
* The default of `hidden_harmonics` for other periods than (24, 168, 8766) and (7, 365.25), and daily data or four cycles with the package itself.
* Short series, such as 1.5 years of hourly data, with the package itself.
* `smoother="ses"` and `None`: tested for correctness only.
* The holdout data.
