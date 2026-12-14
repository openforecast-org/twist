# TWIST: changes and verification

Thank you for the first implementation of TWIST and for the clear report. The conditioning problem you found (weight, exponent, origin shift and offset trading off along a narrow valley) is the main thing I want to fix. This task has two parts: make the changes in Part 1, then run the verification in Part 2 and report the results.

One rule for the whole task: if a check fails, tell me and show the numbers. Please do not loosen a tolerance, or hand-tune learning rates and step counts for a single test, to make it pass. A failing check is useful information for me; a check adjusted until it passes is not.

## Part 1: changes

### 1. Separate size from shape in the first hidden layer

At present a first-layer unit computes (sum of w * x)^d, so changing d also changes how many cycles the unit makes. Reparameterise the first hidden layer so that these are separate:

- Normalise every first-layer input to lie in (0, 1] on the training data: angles are divided by pi, and time for unit j becomes (tau + s_j) / (1 + s_j), where tau is time scaled to [0, 1] and s_j > 0 is the unit's origin shift.
- Replace the free positive weights by mixing weights p_ji that are positive and sum to 1 within each unit (for example a softmax of free parameters).
- The unit is then h_j = A_j * z_j^d_j + b_j, with z_j = sum_i p_ji * x_i and an amplitude A_j > 0.

Now z_j is at most 1 on the training data, A_j is the largest phase the unit can reach, and d_j only bends the curve. This is the same function class as before. Later hidden layers keep the existing form (z^d + b with positive weights).

Adapt the initialisation accordingly: the spread of initial frequencies is now a spread of A_j.

### 2. Sine and cosine pairs in both models, no last-layer offset

You already use pairs in the seasonal model. Use them in the general model as well: each phase g_k contributes a_k * sin(g_k) + e_k * cos(g_k) to the output, with both coefficients solved by the ridge least-squares head. A pair is equivalent to one sine with a free phase offset, so remove the trainable offset b from the last hidden layer in both models. Hidden layers before the last keep b >= 0.

### 3. Two-stage training

Stage 1 holds every exponent at 1 and every origin shift (and seasonal start shift) fixed, and trains the rest. Stage 2 releases them. Make the split configurable, with a sensible default.

### 4. Data-driven starting frequencies

When the general model has a regularly sampled time index as its only input, add an initialisation option that sets the starting amplitudes A_j from the largest peaks of the periodogram of y. Keep the existing spread initialisation as the alternative, and use it whenever features are present.

### 5. Second-order polish

After Adam, run L-BFGS on the same objective and keep the result if the objective improved. Make it possible to switch this off.

### 6. Exponent penalty on by default

Two of your restarts ended near d = 0.2, which is a unit that has almost stopped responding to its input. Turn on a small default ridge penalty on the log-exponents. So that the penalty weight does not depend on the units of y, compute the training loss on standardised y internally; predictions stay in the original units.

### 7. Smaller fixes

- When initialising a feature's two angles, choose which one is dominant at random for each unit, so that units are not all biased in the same direction.
- In the general model, measure aliasing as the derivative of each phase with respect to time alone, so that changes in feature values between consecutive rows do not contaminate it.
- In the seasonal model, make sure gradients are finite when a clock position is exactly 0 and its exponent is below 1.
- Add get_params and set_params methods to both models that read and write the natural parameter values (amplitudes, mixing weights, exponents, shifts, offsets, head coefficients) as plain arrays. Part 2 needs these.

## Part 2: verification

Your existing tests show that the code agrees with your reading of the design. I need checks that are independent of that reading.

### A. Independent reference implementation

Have a separate subagent with a fresh context write a plain NumPy forward pass for both models. Give it only the "Reference specification" section at the end of this file. It must not see the twist/ source or your tests. Then, for at least 20 random parameter sets per model (several layer configurations, exponents on both sides of 1, times beyond the training range), load the same parameters into both implementations through set_params and compare predictions. They should agree to 1e-10.

If the two disagree, work out which one departs from the reference specification and tell me. If the specification itself is ambiguous at that point, tell me that instead of picking a side.

### B. Gradient check

Run torch.autograd.gradcheck in double precision on the full training objective of both models, including the differentiated least-squares solve, at several random parameter values.

### C. Identities that must hold exactly

Each of these should hold to about 1e-10.

- Layer collapse: a network with a middle layer at d = 1 and b = 0 gives the same predictions as the network with that layer removed and the two weight matrices multiplied.
- Reparameterisation: the new first-layer form matches the old (sum of w * x)^d form under the corresponding change of parameters.
- Pairs: a sine and cosine pair matches a single sine with the equivalent amplitude and phase offset.
- Permutation: reordering the units of a hidden layer, with their parameters, leaves predictions unchanged.
- Periodicity: a seasonal model with one clock satisfies y_hat(t + m) = y_hat(t) for exponents both above and below 1.
- Continuity: seasonal predictions just before and just after a cycle boundary agree to within the step taken.
- Mirror: the two angles of every feature sum to pi, and features outside the training range are clipped at prediction time.
- Positivity: every hidden value is positive for random parameters, and all gradients are finite.

### D. Self-recovery

Simulate noise-free data from a TWIST with known parameters, for both models and for at least two layer configurations.

- Started from the true parameters perturbed by a few per cent, the fit should reduce the loss to essentially zero.
- Started from the default initialisation with the default settings, report how many of 20 restarts reach the true exponents, and the spread of the exponents they end at.

Repeat the second experiment on the two signals from your first report, sin(2*pi*3*t^1.5) and sin(2*pi*6*t^1.6), with default settings. The purpose is to see whether the changes in Part 1 fixed the conditioning problem, so report the result whatever it is.

### E. Specification review

Have a second fresh subagent read the reference specification and the code, and produce a table that maps each clause of the specification to the file and line that implements it, listing every clause it could not find or that is implemented differently.

### What to report

A table with one row per check: what was compared, the largest discrepancy or the success rate, and pass or fail. Then a short list of anything that failed or that you had to decide yourself. Lead with the failures.

## Reference specification

This describes the models after the changes in Part 1. It is the only thing the independent subagents should be given.

### General model

Inputs.

- Feature x with training minimum lo and maximum hi: xs = (1 - eps) * (2 * (x - lo) / (hi - lo) - 1), clipped to [-(1 - eps), 1 - eps], with eps = 0.01 by default. It gives two inputs: theta / pi and (pi - theta) / pi, where theta = arccos(xs).
- Time t with training minimum t_lo and maximum t_hi: tau = (t - t_lo) / (t_hi - t_lo), not clipped. For first-layer unit j it gives the input (tau + s_j) / (1 + s_j), with s_j > 0.

First hidden layer, unit j.

- z_j = sum_i p_ji * x_i, where the x_i are the inputs above, p_ji > 0 and sum_i p_ji = 1.
- h_j = A_j * z_j^d_j + b_j, with A_j > 0, d_j > 0 and b_j >= 0.

Later hidden layers, unit j.

- z_j = sum_i w_ji * h_i over the previous layer's outputs, with w_ji > 0.
- h_j = z_j^d_j + b_j, with d_j > 0 and b_j >= 0.

In the last hidden layer, whichever form applies, b_j = 0. Its outputs are the phases g_1, ..., g_K.

Output.

- y_hat = c_0 + sum_k (a_k * sin(g_k) + e_k * cos(g_k)).

Head. Given the phases on the training data, c_0, a and e minimise mean((y - y_hat)^2) + ridge * sum_k (a_k^2 + e_k^2). The intercept is not penalised.

### Seasonal model

For each clock s with period m_s, start shift t0_s and exponent d_s > 0:

- u_s = ((t + t0_s) mod m_s) / m_s, which lies in [0, 1).
- clock_s = u_s^d_s, and exactly 0 when u_s = 0.

For each component k with fixed whole-number multipliers n_ks:

- g_k = 2 * pi * sum_s n_ks * clock_s.

The output and the head are the same as in the general model.
