# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Training shared by both TWIST models: standardised y, two-stage Adam, L-BFGS polish,
restarts and diagnostics."""

import math

import numpy as np
import torch

from .layers import DTYPE, FloorCounter, design, ridge_head
from .level import LEVELS, WIDTH, last_before, longest_cycle, neighbours, smooth


FIRST_STEP = {"adam": 0.01, "rprop": 1e-4}      # default lr


class _TwistBase:
    """Subclasses provide:
        _build(rng, prep, restart) -> network with forward(prep) -> phases (n, K),
            hidden_values(prep), project_(), exponent_params(), shift_params(),
            log_exponents_all(), phase_steps(prep, create_graph) -> (n_steps, K) or None
        _extra_penalty(net) -> tensor (optional)
        _restart_summary(net) -> dict
    """

    def __init__(self, ridge=1e-6, lr=None, n_steps=2000, stage1_fraction=0.25, clip=10.0,
                 n_restarts=20, lambda_exponent=0.0, alias_penalty=0.0, fix_exponents=False,
                 lbfgs=True, lbfgs_iter=200, seed=0, verbose=False,
                 screen_steps=None, n_finish=2, optimizer="adam", level=None, span=None):
        if optimizer not in FIRST_STEP:
            raise ValueError("optimizer must be 'adam' or 'rprop'")
        if level not in LEVELS:
            raise ValueError("level must be None, 'lowess', 'supsmu' or 'diff'")
        if span is not None and not span > 0:
            raise ValueError("span must be positive")
        self.optimizer = optimizer
        self.level = level
        self.span = span
        self.ridge = ridge
        self.lr = lr
        self.n_steps = n_steps
        self.stage1_fraction = stage1_fraction
        self.clip = clip
        self.n_restarts = n_restarts
        self.lambda_exponent = lambda_exponent
        self.alias_penalty = alias_penalty
        self.fix_exponents = fix_exponents
        self.lbfgs = lbfgs
        self.lbfgs_iter = lbfgs_iter
        self.seed = seed
        self.verbose = verbose
        self.screen_steps = screen_steps
        self.n_finish = n_finish
        self.counter = FloorCounter()

    def _fixed_exponent_params(self, net):
        """Exponent parameters held at their starting values for the whole fit."""
        if self.fix_exponents is True:
            return net.exponent_params()
        if not self.fix_exponents:
            return []
        raise ValueError("fix_exponents must be True or False for this model")

    # ------------------------------------------------------------ objective
    def _extra_penalty(self, net):
        return torch.zeros((), dtype=DTYPE)

    def _head_objective(self, g, net, prep):
        """Solve the head for the phases g. Returns (its objective, mse, coef)."""
        c, fitted = ridge_head(g, prep["y"], self.ridge, prep.get("pairs"))
        mse = torch.mean((prep["y"] - fitted) ** 2)
        return mse, mse, c

    def _objective(self, net, prep):
        """Objective on standardised y: MSE + penalties. Returns (objective, mse, coef)."""
        obj, mse, c = self._head_objective(net(prep), net, prep)
        obj = obj + self._extra_penalty(net)
        if self.lambda_exponent > 0:
            obj = obj + self.lambda_exponent * (net.log_exponents_all() ** 2).sum()
        if self.alias_penalty > 0:
            steps = net.phase_steps(prep, create_graph=True)
            if steps is not None:
                obj = obj + self.alias_penalty * torch.mean(torch.relu(steps.abs() - math.pi) ** 2)
        return obj, mse, c

    # ------------------------------------------------------------ one restart
    @staticmethod
    @torch.no_grad()
    def _save(net, into=None):
        """Copy of the parameters, written over the copy `into` if given. The buffers of a
        network never change in training."""
        if into is None:
            return [p.detach().clone() for p in net.parameters()]
        for kept, p in zip(into, net.parameters()):
            kept.copy_(p)
        return into

    @staticmethod
    @torch.no_grad()
    def _restore(net, saved):
        for p, kept in zip(net.parameters(), saved):
            p.copy_(kept)

    def _train_one(self, net, prep):
        """A complete run: all Adam steps, then the L-BFGS polish."""
        st = self._start_training(net)
        self._advance(st, prep, self.n_steps)
        return self._finish(st, prep)

    def _start_training(self, net):
        """Optimiser and bookkeeping of one restart, to be advanced in pieces."""
        exp_params = net.exponent_params()
        for p in self._fixed_exponent_params(net):
            p.requires_grad_(False)
        frozen = {id(p) for p in exp_params + net.shift_params()}
        params = [p for p in net.parameters() if p.requires_grad]
        n1 = int(round(self.stage1_fraction * self.n_steps))
        if all(id(p) in frozen for p in params):
            n1 = 0      # stage 1 would freeze everything (e.g. SeasonalTwist): skip it, so
            #             all n_steps are active
        return dict(net=net, params=params, stage1_frozen=frozen, stage1_steps=n1,
                    opt=self._optimiser(params), step=0, best=(math.inf, None),
                    path_mse=[], path_obj=[], nonfinite=False)

    def _optimiser(self, params):
        lr = FIRST_STEP[self.optimizer] if self.lr is None else self.lr
        if self.optimizer == "adam":
            return torch.optim.Adam(params, lr=lr)
        # the loss uses all the data, so the sign of a gradient is not noisy and can set the step
        return torch.optim.Rprop(params, lr=lr, etas=(0.5, 1.2), step_sizes=(1e-9, 1.0))

    def _project(self, net, prep):
        """Back to the allowed values after a step. Rprop's steps grow while a sign lasts, so a
        parameter that hardly matters would run away without limits."""
        net.project_()
        if self.optimizer == "rprop":
            net.limit_(len(prep["y"]))

    def _advance(self, st, prep, until):
        """Adam steps until step `until` (or a non-finite objective or gradient)."""
        net, params, opt = st["net"], st["params"], st["opt"]
        while st["step"] < until and not st["nonfinite"]:
            opt.zero_grad()
            obj, mse, _ = self._objective(net, prep)
            if not torch.isfinite(obj):
                st["nonfinite"] = True
                break
            st["path_mse"].append(mse.item())
            st["path_obj"].append(obj.item())
            if obj.item() < st["best"][0]:   # keep the best iterate, not the last one
                st["best"] = (obj.item(), self._save(net, st["best"][1]))
            obj.backward()
            if st["step"] < st["stage1_steps"]:   # stage 1: exponents and shifts held fixed
                for p in params:
                    if id(p) in st["stage1_frozen"]:
                        p.grad = None
            live = [p for p in params if p.grad is not None]
            if not all(torch.isfinite(p.grad).all() for p in live):
                st["nonfinite"] = True
                break
            torch.nn.utils.clip_grad_norm_(live, self.clip)
            opt.step()
            self._project(net, prep)
            st["step"] += 1

    def _finish(self, st, prep, polish=True):
        """Best iterate, L-BFGS polish (if polish) and the final objective."""
        net, params = st["net"], st["params"]
        if st["best"][1] is not None:
            self._restore(net, st["best"][1])
        before_polish = self._restart_summary(net)       # state after Adam, for diagnostics
        lbfgs_gain = self._polish(net, prep, params) if polish and self.lbfgs and params else 0.0
        with torch.set_grad_enabled(self.alias_penalty > 0):   # the alias term needs dg/dt
            obj, mse, c = self._objective(net, prep)
        return dict(net=net, coef_std=c.detach(), objective=obj.item(), mse_std=mse.item(),
                    loss_path=np.array(st["path_mse"]), objective_path=np.array(st["path_obj"]),
                    nonfinite=st["nonfinite"], lbfgs_gain=lbfgs_gain,
                    stage1_steps=st["stage1_steps"], before_polish=before_polish,
                    finished=polish)

    def _polish(self, net, prep, params):
        """L-BFGS on the same objective; kept only if the objective improved."""
        def value():
            return self._objective(net, prep)[0]
        with torch.set_grad_enabled(self.alias_penalty > 0):
            before = value().item()
        saved = self._save(net)
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=self.lbfgs_iter, history_size=20,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-12,
                                tolerance_change=1e-15)

        def closure():
            opt.zero_grad()
            obj = value()
            obj.backward()
            return obj
        try:
            opt.step(closure)
            self._project(net, prep)
            after = value().item()
        except RuntimeError:          # e.g. a singular solve on a wild line-search step
            after = math.nan
        if np.isfinite(after) and after < before:
            return before - after
        self._restore(net, saved)
        return 0.0

    # ------------------------------------------------------------ level
    _fit_again = True      # train the network again after the second smoothing

    def _default_span(self, t, y):
        cycle = longest_cycle(t, y)
        return (t.max() - t.min()) * 2 / 3 if cycle is None else WIDTH[self.level] * cycle

    def _fit_with_level(self, encode, t, y):
        """Fit the network to y less its level; encode(rows) gives the inputs of these rows.

        With a smoother: smooth y, fit; smooth y less the network, and fit again from there, or
        only solve the head again if not _fit_again. The first level still contains a part of
        the cycles, above all at the end of the sample."""
        y = np.asarray(y, dtype=float).ravel()
        self.level_ = None
        everything = slice(None)
        if self.level is None:
            return self._fit_to(encode(everything), y)
        if t is None:
            raise ValueError("a level needs a time index")
        t = np.asarray(t, dtype=float).ravel()
        if self.level == "diff":
            # y(t) - y(t-1) = drift + g(t) - g(t-1), g the network
            now, before = neighbours(t)
            prep = encode(everything)
            prep["pairs"] = torch.as_tensor(now), torch.as_tensor(before)
            self._fit_to(prep, y[now] - y[before])
            self.coef_[0] = 0.0                                        # no drift: a flat level
            order = np.argsort(t, kind="stable")
            self.level_ = {"method": "diff", "t": t[order],
                           "values": (y - self._predict_prepared(prep))[order]}
            return self
        span = self._default_span(t, y) if self.span is None else self.span
        prep = encode(everything)

        def level_of(z):
            times, values = smooth(self.level, t, z, span)
            return {"method": self.level, "span": float(span), "t": times, "values": values}
        level = level_of(y)
        self._fit_to(prep, y - np.interp(t, level["t"], level["values"]))
        first, restart = self.diagnostics_, self.best_restart_
        level = level_of(y - self._predict_prepared(prep))
        if not self._fit_again:
            rest = y - np.interp(t, level["t"], level["values"])
            self._refit_head_prepared(prep, rest)
            self.diagnostics_["mse"] = float(np.mean((rest - self._predict_prepared(prep)) ** 2))
            self.level_ = level
            return self
        start, n_restarts = self._start, self.n_restarts
        try:
            self._start, self.n_restarts = self.get_params(), 1
            self._fit_to(prep, y - np.interp(t, level["t"], level["values"]))
        finally:
            self._start, self.n_restarts = start, n_restarts
        self.diagnostics_["first_pass"], self.best_restart_ = first, restart
        self.level_ = level
        return self

    def _fit_to(self, prep, y):
        prep["y"] = self._standardise(y)
        self._prep_train = prep
        return self._fit_prepared(prep)

    def _add_level(self, t, fitted):
        """The level at t plus the network. The level is flat outside the sample; with
        differences it is y less the network at the observation before t."""
        level = getattr(self, "level_", None)
        if level is None:
            return fitted
        t = np.asarray(t, dtype=float).ravel()
        if level["method"] == "diff":
            return last_before(t, level["t"], level["values"]) + fitted
        return np.interp(t, level["t"], level["values"]) + fitted

    def _less_level(self, t, y):
        level = getattr(self, "level_", None)
        if level is None:
            return y
        if level["method"] == "diff":
            raise ValueError("refit_head is not available with level='diff'")
        return np.asarray(y, dtype=float).ravel() - np.interp(np.asarray(t, dtype=float).ravel(),
                                                              level["t"], level["values"])

    def _level_params(self):
        return {} if getattr(self, "level_", None) is None else {"level": dict(self.level_)}

    def _set_level(self, params):
        self.level_ = params.get("level")
        self.level = None if self.level_ is None else self.level_["method"]

    # ------------------------------------------------------------ restarts
    def _standardise(self, y):
        y = np.asarray(y, dtype=float).ravel()
        self.y_mean_ = float(y.mean())
        self.y_sd_ = float(y.std()) or 1.0
        return torch.tensor((y - self.y_mean_) / self.y_sd_, dtype=DTYPE)

    def _fit_prepared(self, prep):
        self.counter.reset()
        screen = (self.screen_steps is not None and 0 < self.screen_steps < self.n_steps
                  and 0 < self.n_finish < self.n_restarts)
        runs, states = [], []
        for r in range(self.n_restarts):
            torch.manual_seed(self.seed + r)
            rng = np.random.default_rng(self.seed + r)
            net = self._build(rng, prep, restart=r)
            if screen:                 # a short run of every restart, then finish the best
                st = self._start_training(net)
                self._advance(st, prep, self.screen_steps)
                states.append(st)
            else:
                runs.append(self._train_one(net, prep))
        if screen:
            order = np.argsort([st["best"][0] for st in states], kind="stable")
            keep = set(order[:self.n_finish].tolist())
            for r, st in enumerate(states):
                if r in keep:
                    self._advance(st, prep, self.n_steps)
                runs.append(self._finish(st, prep, polish=r in keep))
        for r, run in enumerate(runs):
            run["restart"] = r
            run["mse"] = run["mse_std"] * self.y_sd_ ** 2
            run["summary"] = self._restart_summary(run["net"])
            if self.verbose:
                print(f"restart {r}: mse={run['mse']:.6g} objective={run['objective']:.6g} "
                      f"lbfgs gain={run['lbfgs_gain']:.3g} finished={run['finished']}")
        training_floor_hits = self.counter.hits
        best = min(runs, key=lambda d: d["objective"] if np.isfinite(d["objective"]) else math.inf)
        self.net_ = best["net"]
        self._set_coef_from_std(best["coef_std"])
        self.best_restart_ = best["restart"]
        self.runs_ = runs
        self.net_.eval()

        self.counter.reset()
        with torch.no_grad():
            g = self.net_(prep)
        steps = self.net_.phase_steps(prep, create_graph=False)
        final_floor_hits = self.counter.hits
        diag = {
            "best_restart": best["restart"],
            "mse": best["mse"],
            "objective_standardised": best["objective"],
            "loss_path": best["loss_path"],
            "stage1_steps": best["stage1_steps"],
            "lbfgs_gain": best["lbfgs_gain"],
            "phase_range": torch.stack([g.min(0).values, g.max(0).values], 1).numpy(),
            "floor_hits_training": training_floor_hits,
            "floor_hits_final": final_floor_hits,
            "restarts": [dict(restart=r["restart"], mse=r["mse"], objective=r["objective"],
                              nonfinite=r["nonfinite"], lbfgs_gain=r["lbfgs_gain"],
                              finished=r["finished"],
                              loss_path=r["loss_path"], before_polish=r["before_polish"],
                              **r["summary"]) for r in runs],
        }
        if steps is not None:
            per_unit = steps.detach().abs().max(0).values.numpy()
            diag["max_phase_step"] = float(per_unit.max())
            diag["max_phase_step_per_unit"] = per_unit
            diag["max_phase_step_over_pi"] = float(per_unit.max() / math.pi)
            diag["aliasing"] = bool(per_unit.max() > math.pi)
        self.diagnostics_ = diag
        return self

    # ------------------------------------------------------------ head in original units
    def _set_coef_from_std(self, c):
        c = c.detach().clone() * self.y_sd_
        c[0] += self.y_mean_
        self.coef_ = c

    def _predict_prepared(self, prep):
        with torch.no_grad():
            return (design(self.net_(prep)) @ self.coef_).numpy()

    def _solve_head(self, g, y):
        return ridge_head(g, y, self.ridge)[0]

    def _refit_head_prepared(self, prep, y):
        """Re-solve the head for the current hidden parameters on (inputs, y).

        As in fit, the solve is on y standardised by its own mean and sd, then converted back.
        The scaling cancels: it multiplies the squared error and the ridge term alike, and the
        unpenalised intercept takes the mean. It only limits rounding error, and the new data's
        own values do that best and exist after set_params too."""
        y = np.asarray(y, dtype=float).ravel()
        mean, sd = float(y.mean()), float(y.std()) or 1.0
        with torch.no_grad():
            c = self._solve_head(self.net_(prep), torch.tensor((y - mean) / sd, dtype=DTYPE))
            c = c * sd
            c[0] += mean
        self.coef_ = c
        return self

    def _head_dict(self):
        c = self.coef_.numpy()
        K = (len(c) - 1) // 2
        return {"c0": float(c[0]), "a": c[1:K + 1].copy(), "e": c[K + 1:].copy()}

    def _set_head(self, params):
        a = np.asarray(params["a"], dtype=float)
        e = np.asarray(params["e"], dtype=float)
        self.coef_ = torch.tensor(np.concatenate([[float(params["c0"])], a, e]), dtype=DTYPE)
