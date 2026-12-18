# CLAUDE.md: working in the twist repository

TWIST (Trainable Warps Inside Sinusoidal Terms) is a research prototype in PyTorch. It must be
correct and readable; speed and packaging come second. Everything runs in double precision.

## Layout

* `twist/`: the package. `layers.py` (positivity maps, hidden layers, least-squares head),
  `general.py` (`Twist`), `growth.py` (its `hidden="auto"`), `ts.py` (`TwistTS`), `search.py`
  (its `harmonics="auto"`), `features.py` (its features), `panel.py` (`TwistGlobal`), `level.py`,
  `base.py` (training shared by all).
* `tests/`: pytest suite. `reference_numpy.py` is an independent NumPy implementation written
  only from `tests/REFERENCE_SPEC.md`; `test_reference.py`, `test_gradcheck.py` and
  `test_identities.py` are the verification checks.
* `verification/`: self-recovery and diagnostic experiments; results in `verification/results/`.
* `experiments/`: applications to real data (for example `experiments/taylor/`).
* `docs/details.md`: the full description of the models and training. `README.md` stays lean.
* `NEWS`: change log, R style.

## Environment

* Use the repository's virtual environment: `.venv/bin/python` (gitignored; CPU PyTorch).
* The full test suite takes about 5 minutes on one core (`.venv/bin/python -m pytest -q`). For
  quick checks run `tests/test_reference.py tests/test_identities.py tests/test_gradcheck.py`
  (about 10 seconds).
* Pin the numerical libraries to one thread in every worker (`OMP_NUM_THREADS=1`,
  `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `torch.set_num_threads(1)`). Before starting
  parallel jobs, check what is already running; keep the total under the core count.
* Long fits (minutes to an hour) run in the background and write a sentinel file when done.

## Do

* **Report results as they are.** When a check fails, say so and show the numbers.
* **Keep defaults fixed before an experiment.** If a default changes after seeing results,
  say so explicitly and why.
* **Record each user-visible change in `NEWS`,** and bump the version for each change set:
  `pyproject.toml`, `twist/__init__.py` (`__version__`) and `CITATION.cff` together.
  Versions follow Semantic Versioning (https://semver.org) as it applies before 1.0.0:
  * **patch** (0.3.0 -> 0.3.1): bug fixes and minor changes that leave results and the API
    as they were, such as removing idle work, documentation, diagnostics, or new experiments;
  * **minor** (0.3.x -> 0.4.0): new features, and any change to a default, an argument or
    to what a fit returns, since before 1.0.0 these may break existing code or results;
  * **major** (1.0.0): only when the user decides the API is stable.
  Each version gets its own NEWS section; a change set adds to the top section only while
  that version is uncommitted.
* **Update `docs/details.md`** when model or training behaviour changes; touch `README.md` only
  for what a new user needs.
* **Start every new source file with the header:**
  ```
  # Copyright 2026 OpenForecast Ltd
  # SPDX-License-Identifier: Apache-2.0
  # Licensed under the Apache License, Version 2.0; see the LICENSE file.
  ```
* **Commit finished, checked work without asking,** on the `twist-prototype` branch, with a
  descriptive message and the `Co-Authored-By` trailer. Commit the result files (JSON,
  markdown) that back reported numbers.
* **Compare like with like:** Fourier with the same terms as TWIST, the same rolling origin and
  holdout for every model, the same targets (levels and first differences).
* **Treat fitted exponents of wide networks as descriptions of one fit,** not estimates (they
  are not identified), and compare restarts (`diagnostics_["restarts"]`).

## Do not

* **Do not tune learning rates, step counts, tolerances or test settings to make a check
  pass.** The recovery tests and the example run on the default settings on purpose.
* **Do not edit `tests/reference_numpy.py` to agree with the package.** A disagreement is a
  finding: work out which side departs from `tests/REFERENCE_SPEC.md`, or whether the
  specification is ambiguous, and report it. Changes to the specification are made in
  `REFERENCE_SPEC.md` first.
* **Do not commit generated figures** (`*.png` under `experiments/` and `verification/`); the
  scripts regenerate them. Figures under `docs/` are hand-made and are committed.
* **Do not commit to `main`, merge into it, push, force-push or rewrite history** without
  asking.
* **Do not commit the virtual environment,** caches or secrets.
* **Do not pick the best restart, width or harmonic count by the holdout.** Selection uses the
  training objective or a rolling origin inside the training sample.
