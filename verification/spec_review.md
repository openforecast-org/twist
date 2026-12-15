# TWIST spec review: REFERENCE_SPEC.md ("General model", "Seasonal model") vs twist/

Paths are relative to twist/twist/. Verdicts: IMPLEMENTED / DIFFERENT / NOT FOUND.
Totals: 40 IMPLEMENTED, 1 DIFFERENT, 0 NOT FOUND (41 clauses).

## General model

| # | clause | file:line | verdict | note |
|---|---|---|---|---|
| G1 | lo, hi = training min and max of each feature | general.py:294 | IMPLEMENTED | `xf.min(0), xf.max(0)` on the fit data; set_params takes feat_lo/feat_hi (345-346) |
| G2 | xs = (1-eps)*(2*(x-lo)/(hi-lo) - 1) | general.py:164-167 | IMPLEMENTED | s=(x-lo)/(hi-lo); xs=(1-eps)*(2s-1). Same order of operations. Edge case: if hi==lo, s=0.5 for every x (so xs=0, theta=pi/2, both inputs 0.5). The spec would divide by zero here |
| G3 | xs clipped to [-(1-eps), 1-eps] | general.py:168 | IMPLEMENTED | np.clip after scaling, applied at fit and predict time |
| G4 | eps = 0.01 by default | general.py:112 | IMPLEMENTED | `eps=0.01`; set_params overrides it from params["eps"] (343) |
| G5 | theta = arccos(xs) | general.py:169 | IMPLEMENTED | np.arccos |
| G6 | two inputs theta/pi and (pi-theta)/pi | general.py:171 | IMPLEMENTED | interleaved per feature (0::2 theta/pi, 1::2 (pi-theta)/pi). Matches the interface's input order |
| G7 | t_lo, t_hi = training min and max of t | general.py:297-298, 333 | IMPLEMENTED | Edge case: a zero time range is replaced by 1.0 (`or 1.0`), so tau = t - t_lo, and get_params then reports t_hi = t_lo + 1 rather than the training max. set_params (351) does not apply this fallback, so hi==lo there divides by zero (inf/nan) |
| G8 | tau = (t - t_lo)/(t_hi - t_lo) | general.py:176 | IMPLEMENTED | t_range_ = t_hi - t_lo |
| G9 | tau not clipped | general.py:176 | IMPLEMENTED | no clip anywhere on tau |
| G10 | time input for first-layer unit j = (tau + s_j)/(1 + s_j) | layers.py:169 | IMPLEMENTED | `(t[:, None] + s) / (1 + s)`, per unit; the time input is last (p[:, -1]) |
| G11 | s_j > 0 | layers.py:156-157 | IMPLEMENTED | parameterised as pos(raw_s), where pos is exp or softplus. Mathematically > 0, but it can underflow to 0 for extreme raw values |
| G12 | z_j = sum_i p_ji x_i | layers.py:162-169 | IMPLEMENTED | `x @ p[:, :-1].T + p[:, -1]*time_input`, or `x @ p.T` when there is no time input |
| G13 | p_ji > 0 | layers.py:149-151 | IMPLEMENTED | enforced by parameterisation (pos(raw)), with the same underflow caveat as G11. set_params (372) does not validate: negative p gives log(neg) = NaN silently, and p=0 is accepted under exp |
| G14 | sum_i p_ji = 1 | layers.py:151 | IMPLEMENTED | enforced by normalising q/q.sum. set_params silently renormalises rows that do not sum to 1, and does not reject them |
| G15 | h_j = A_j * z_j^d_j + b_j | layers.py:173, 64-69 | IMPLEMENTED | z^d computed as exp(d*log(max(z, floor))), with floor = 1e-300. Edge case: for z <= floor the code returns floor^d, where the spec gives 0 (z=0) or is undefined (z<0). This is reachable: the time input is negative when tau < -s_j, i.e. predicting before t_lo - s_j*(t_hi-t_lo). For small d, floor^d is not ~0 (d=0.01 gives 1e-3). Floor hits are counted (FloorCounter) |
| G16 | A_j > 0 | layers.py:153-154 | IMPLEMENTED | parameterised as pos(raw_A) |
| G17 | d_j > 0 (first layer) | layers.py:86-90 | IMPLEMENTED | d = exp(mu + dev). First layer defaults to 'individual' (general.py:132) |
| G18 | b_j >= 0 (first layer, when not last) | layers.py:119-122; base.py:95,123; general.py:384-386 | IMPLEMENTED | enforced by projection (clamp_ after each Adam step and after L-BFGS), not by parameterisation. Inside an L-BFGS line search, b can be briefly negative while the objective is evaluated, but the final iterate is projected. set_params rejects b<0 |
| G19 | later layers: z_j = sum_i w_ji h_i | layers.py:196-197 | IMPLEMENTED | `x @ W.T` over the previous layer's outputs |
| G20 | w_ji > 0 | layers.py:190-191 | IMPLEMENTED | parameterised as pos(raw_w). set_params does not validate (negative w gives NaN) |
| G21 | later layers: h_j = z_j^d_j + b_j | layers.py:200 | IMPLEMENTED | no amplitude; same z floor as G15 |
| G22 | later layers: d_j > 0, one per unit j | layers.py:73-104; general.py:131-132 | DIFFERENT | Positivity holds (exp). But by default (sharing=None) every layer after the first is 'shared': dev is fixed at 0 (layers.py:84), so all d_j in the layer are equal. That restricts the model below the spec's per-unit d_j. set_params with unequal later-layer d raises ValueError (layers.py:99-100) unless sharing='individual' is passed. Per-unit d_j is available but is not the default |
| G23 | later layers: b_j >= 0 | same as G18 | IMPLEMENTED | enforced by projection |
| G24 | last hidden layer: b_j = 0 (whichever form) | general.py:24, 28; layers.py:116-117; general.py:380-382 | IMPLEMENTED | bias='none' registers b as a zero buffer (not trainable) for the last layer, including when it is the first layer (L=1). set_params rejects nonzero b |
| G25 | last hidden layer outputs are the phases g_1..g_K | general.py:42-43 | IMPLEMENTED | |
| G26 | y_hat = c_0 + sum_k (a_k sin g_k + e_k cos g_k) | layers.py:204-207; base.py:198 | IMPLEMENTED | design matrix [1, sin g, cos g] @ (c0, a, e) |
| G27 | head: c_0, a, e minimise mean((y - y_hat)^2) + ridge * sum_k (a_k^2 + e_k^2) | layers.py:210-222; base.py:50,100,191-194 | IMPLEMENTED | solves (X'X/n + ridge*P) c = X'y/n, which is the exact normal equation of the stated objective. In fit, the head is solved on standardised y and then rescaled (c*sd, c0+=mean). The objective is then exactly (1/sd^2) times the spec objective in original units (P excludes the intercept), so the minimiser is identical. refit_head does the same with the mean and sd of the y it is given |
| G28 | intercept not penalised | layers.py:218-219 | IMPLEMENTED | P = I with P[0,0] = 0 |
| G29 | head computed from the phases on the training data | base.py:100, 157 | IMPLEMENTED | head re-solved at the final hidden parameters on the training prep |

## Seasonal model

| # | clause | file:line | verdict | note |
|---|---|---|---|---|
| S1 | one clock per s with period m_s | seasonal.py:31, 124 | IMPLEMENTED | m is a fixed buffer (not trained). m > 0 is not validated |
| S2 | start shift t0_s per clock | seasonal.py:34 | IMPLEMENTED | free, trainable, unconstrained |
| S3 | d_s > 0 | seasonal.py:35-38 | IMPLEMENTED | d = exp(delta), by parameterisation |
| S4 | u_s = ((t + t0_s) mod m_s) / m_s | seasonal.py:40-41 | IMPLEMENTED | torch.remainder takes the sign of the divisor (floored mod, like Python %), so negative t+t0 maps into [0, m) |
| S5 | u_s lies in [0, 1) | seasonal.py:41 | IMPLEMENTED | Edge case: in floating point, a tiny negative t+t0 gives remainder == m, so u = 1.0 exactly (clock 1, not 0). The phases then differ by 2*pi*n_ks with n_ks whole, so sin/cos and y_hat are unaffected |
| S6 | clock_s = u_s^d_s | seasonal.py:17-21, 44 | IMPLEMENTED | exp(d*log u) for u>0. No floor |
| S7 | clock_s exactly 0 when u_s = 0 | seasonal.py:19-21 | IMPLEMENTED | torch.where(u>0, ..., 0). The log argument is masked to 1, so there is no NaN gradient |
| S8 | multipliers n_ks fixed | seasonal.py:32 | IMPLEMENTED | N is a buffer, not trained |
| S9 | n_ks whole numbers | seasonal.py:86-87, 95-96, 184-185 | IMPLEMENTED | checked in build_multipliers and set_params. Edge case: fit(start=...) (131 -> 193) casts N with astype(int) without checking, so 1.5 is silently truncated to 1. It also replaces the model's own periods and multipliers with start's, and does not check that they match (the docstring says they must) |
| S10 | g_k = 2*pi*sum_s n_ks * clock_s | seasonal.py:48 | IMPLEMENTED | `TWO_PI * c @ N.T`. There is no offset |
| S11 | output same as general | base.py:198 | IMPLEMENTED | shared _predict_prepared |
| S12 | head same as general (unpenalised intercept, ridge on a, e) | base.py:50,100; layers.py:210-222 | IMPLEMENTED | shared ridge_head, with the same standardisation equivalence as G27 |

## Edge cases the spec does not state (summary)
- Constant feature (hi==lo): both inputs are fixed at 0.5 (general.py:164-166).
- Zero time range: fit uses a range of 1.0 and reports t_hi = t_lo + 1. set_params divides by zero (general.py:298, 351).
- Floor under z (1e-300): z <= floor gives floor^d, not 0 or NaN. This is reachable when extrapolating time before t_lo - s_j*range (layers.py:69).
- set_params does not validate positivity of p, A, s, w (NaN on negatives), and silently renormalises p.
- y standardisation (sd falls back to 1 for constant y) is applied in fit; the head is equivalent, see G27.
- Seasonal: u can be exactly 1.0 from fp remainder (harmless). fit(start=) truncates non-integer N.

Training-only features not in spec (not findings): two-stage Adam with frozen exponents and shifts, L-BFGS polish, restarts, log-exponent ridge, lambda_mu/lambda_dev, alias penalty, grad clipping, inits (spread/periodogram, random t0), floor counter and diagnostics.
