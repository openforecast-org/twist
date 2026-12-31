# A second layer that mixes signals and squares them, or raises them to a power, in TwistTS

Prototype in study code; the package is unchanged. The supervisor proposed the design ("What if instead of tan, we use square as a function for the second layer? Or a power function?") and agreed to the test. Lab record: study `twist-interactions`, question Q1, exploration only.

## Design

```
layer 1: clock -> tan warp -> sine and cosine of each harmonic            (Basic; the year is added, shift 0, not warped)
layer 2: node = g(s), s = sum of w_i x_i over the p signals x_i of layer 1
         square: g(s) = s^2            power: g(s) = (1 + s)^d, d trained
head:    ridge solve on the terms of Basic, all signals of layer 1 and the nodes; level recomputed
```

| choice | what | why |
| --- | --- | --- |
| signals x_i | the harmonics that Full multiplies: day 1 to 4, week 1 to 3, year (and month) 1 to 2; p = 18 hourly, 10 daily, 22 with four cycles | the same inputs as Full, so that only the layer differs. Basic often keeps one or two harmonics of a cycle |
| head | the terms of Basic, all x_i, the nodes | without nodes this is **Basic+**, the fair control: part of any gain could come from the yearly harmonics that Basic lacks. **Full+** is Full with the same head |
| training | first the nodes with layer 1 held (all main arms); then, as arms "joint", the shifts and shapes of layer 1 too | layer 1 held is cheap, and is how Full works. The control of "joint" is Basic+ joint |
| objective | mean squared one-step error at the smoothing parameter of Basic, plus the ridge, head and level solved for every value of the weights | the level of Basic already holds what Basic misses, the interaction included, so the level must be free. The training objective of the package keeps that level |
| optimiser | Levenberg-Marquardt with exact slopes; tolerance 1e-7 and 50 steps, as in `second_layer.py` | variable projection as in the package; nothing tuned |
| scale of w, square | length 1 after every step | the head takes the scale. A sign flip changes nothing. The nodes are not unique (any rotation that keeps the quadratic form gives the same), so forecasts are compared over starts, not weights |
| offset, square | none | (s + b)^2 differs from s^2 only by columns of the head |
| inside of the power | 1 + s = 2 x a weighted mean of the inputs (1 + x_i)/2 and (1 - x_i)/2, weights positive with sum 1 (softmax); floor 1e-300 counted; weights from 1e-9; d within [0.1, 10] | the first layer and the limits of `Twist` (two mirrored inputs per feature). So the sum of \|w_i\| is at most 1 and 1 + s is never negative |
| starts | four per number of nodes: the best smaller model and a new node at the eigenvector with the largest or the smallest eigenvalue of sum of q_t x_t x_t' (q: errors of the model so far, passed back through the filter of the level), or at a random direction; and all nodes random. Power: d = 2 at the eigenvectors, 1/2 at random | w'Mw is the inner product of the errors with a new square node, so its extremes are the best first guesses. d = 1 is no start: there the node is in the head already |
| number of nodes, **Square-auto** | 0 to 3, the smallest mean squared error over the rolling origins of the previous studies (hourly 12, 31 days apart; daily 26, 14 days apart; short 5 and 12) inside the training sample; weights w from the whole training sample, head and level solved again | the training objective falls with every node, so it cannot choose alone |

A square contains the products of its signals: (a + b)^2 - (a - b)^2 = 4ab. So one product of a yearly and a daily curve takes **two** square nodes in general, or one when the head holds the squares a^2 and b^2 (they are higher harmonics of the same cycle). For large d, (1 + s)^d is close to exp(ds), a product of curves of the cycles; at d = 2 it is one square node.

## Checks (RN19, `check_mixing.py`)

Largest difference of forecasts, in standard deviations of the series, hourly / daily:

| check | ridge of the package | no ridge |
| --- | --- | --- |
| Power at d = 1 against Basic (signals of Basic only) | 1.8e-7 / 6.1e-6 | 1.7e-13 / 1.9e-14 |
| Power at d = 1 against Basic+ (all signals) | 3.6e-7 / 1.1e-6 | 3.5e-13 / 4.4e-14 |
| Power at d = 2 against a square node with the same weights | 1.0e-5 / 1.7e-5 | |
| one square node set by hand, a + b, against a fit on the product column ab | 2.5e-7 / 1.9e-6 | 5.0e-13 / 5.8e-14 |
| two square nodes, a + b and a - b, against a fit on a^2 + b^2 and ab | 1.1e-7 / 2.8e-6 | 6.8e-13 / 2.8e-14 |
| Basic of this code against `TwistTS.predict` | 8.2e-7 / 2.4e-5 | |

The differences with the ridge come from the ridge alone: it depends on how the same space is written in columns. Exact slopes agree with central differences to 6e-5 of the largest slope. The floor of the power was never hit.

## Grid, fixed before the full run

* **Arms:** Basic, Basic+, Full, Full+, Square 1, 2, 3, Square-auto, Power (one node, "Power 1"); extras: Power 2 and 3; joint training for Basic+, Square-auto and Power 1. Diagnostic: Square 4 to 8 and the rule with up to 8 nodes ("Square-auto 8"), two starts per size, to see how many squares are needed if three are not enough.
* **hourly:** 88 series, the first replication of the 88 cells of `second_warp_layer.md` ("More training steps"), seed 20261231, so Grown and Grown + warp of that run are on the same series.
* **daily:** the same 64 cells, 8 replications (512 series), seed 20261231.
* **four cycles:** hourly with 24, 168, 730.5 and 8766; interactions day-year, day-month, or day-year, day-month and week-year together, share 0.06 or 0.2, or none; AR 0 and 0.9, noise 0.02 and 0.2; 28 cells, 1 replication.
* **short:** 548 days (1.5 years, under two yearly cycles) of the hourly (40 cells, 1 replication) and daily (32 cells, 4 replications) processes at interaction share 0.06.
* **Test:** 12 origins 31 days apart, 48 hours or 14 days; electricity: the 121 exploration fits (11 series, 11 origins, 48 hours) with TBATS from the cache.
* **Limits on training steps:** the default (50) and 4 times it, for all arms and for Basic itself (its search and final polish), as in the last run.
* **Seeds:** pilot 20261233, used for run time only (RN20: 8 series of every data set); nothing about the arms was changed after it. The design was not chosen on the series of seed 20261231, but earlier designs were assessed on them.
* **Cut for time** (at most about 3 hours): 8 instead of 16 daily replications; one hourly replication; hourly without Square 4 to 8; Power 2 and 3 only at the default limit for hourly and four cycles (they cost 2 to 5 times the default fit at the higher one).
* **Second cut, for run time only:** the plan was two hourly replications. The first 10 electricity fits took about 9 CPU minutes each, twice the estimate, so the second was dropped before the simulation started and before any error of the main runs was looked at.
* **Suspension:** the electricity run was suspended for about 1 h 50 min at the supervisor's request and then resumed in place. Its wall-clock times are not usable; CPU times are.
