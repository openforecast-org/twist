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

Exponent sharing. In the first hidden layer every unit has its own exponent d_j. In every later hidden layer all units share one exponent: d_j is the same for every j in that layer.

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

## Interface contract (parameter layout only; it adds no modelling rules)

Write `ref_twist.py` (NumPy only) with these four functions. All arrays are float64 NumPy arrays.

    general_predict(params, Xf, t) -> yhat (n,)
    general_head(params, Xf, t, y, ridge) -> (c0, a, e)      # ignores params' c0/a/e
    seasonal_predict(params, t) -> yhat (n,)
    seasonal_head(params, t, y, ridge) -> (c0, a, e)

General `params` dict:
- "eps": float
- "feat_lo", "feat_hi": arrays (F,) of training min/max per feature, or None when there are no features
- "t_lo", "t_hi": floats, or None when there is no time input
- "layers": list of dicts, first hidden layer first.
  - layers[0]: {"p": (H1, n_in), "A": (H1,), "d": (H1,), "b": (H1,), "s": (H1,) or None}
    Input order i for p: for each feature f in order, theta_f/pi then (pi - theta_f)/pi; then the time input last (if any).
  - layers[l>0]: {"w": (H_l, H_{l-1}), "d": (H_l,), "b": (H_l,)}
  - The last hidden layer's "b" is supplied as zeros.
- "c0": float, "a": (K,), "e": (K,)
`Xf` is (n, F) or None; `t` is (n,) or None.

Seasonal `params` dict: "m": (S,), "t0": (S,), "d": (S,), "N": (K, S) whole numbers, "c0", "a": (K,), "e": (K,).
