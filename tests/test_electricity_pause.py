# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Order, pause and resume of experiments/electricity/run_experiment.py: the whole script in a process of
its own, on synthetic data, with cheap fake fits and a fake Rscript (nothing is fitted)."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="process handling of Linux")
EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "electricity"
METHODS = ["dhr", "snaive", "rf", "gam"]                # dhr named first on purpose
N_FITS = 2 * 4 * 2 * (3 + 2)                            # series, sets, origins, (methods + a second seed of rf)

# Shared by the fake fits in Python and the fake Rscript. EVENTS gets "start|end method pid" per fit.
# KILL = "method n": the first n fits of that method kill their own process.
FAKE = '''
import os, signal, sys, time
def event(what, method):
    with open(os.environ["EVENTS"], "a") as f:
        f.write(f"{what} {method} {os.getpid()}\\n")
def fit(method, y, H, seed):
    event("start", method)
    who, n = os.environ.get("KILL", "none 0").split()
    if method == who and open(os.environ["EVENTS"]).read().count(f"start {method} ") <= int(n):
        os.kill(os.getpid(), signal.SIGKILL)
    slow = open(os.environ["EVENTS"]).read().count("start ") > int(os.environ.get("SLOW_AFTER", "1000"))
    time.sleep(60 if slow else float(os.environ.get("FIT_SECONDS", "0")))
    k = sum(map(ord, method)) + seed % 97
    fc = [float(y[-1]) + ((k * (h + 1)) % 13) / 7 for h in range(H)]
    event("end", method)
    return fc
'''
RSCRIPT = '''#!{python}
import json, os, sys
sys.path.insert(0, {here!r})
from fake import fit
task = json.load(open(sys.argv[2]))
for o in task["origins"]:
    if os.path.exists(o["out"]):
        continue
    if os.path.exists(task["pause"]):
        sys.exit(task["pause_status"])
    fc = fit(task["method"], task["y"][:o["origin"]], o["H"], 0)
    with open(o["out"] + ".tmp", "w") as f:
        json.dump(dict(method=task["method"], failed=False, error=None, forecast=fc, info={{}},
                       cpu_seconds=1.0, wall_seconds=1.0), f)
    os.rename(o["out"] + ".tmp", o["out"])
'''
DRIVER = '''
import sys
sys.path[:0] = [{here!r}, {experiment!r}]
import numpy as np, pandas as pd, torch
import run_experiment, methods
from fake import fit
def load(files):
    daily = "_daily" in files[0]
    t = pd.date_range("2010-01-01", "2011-12-31" if daily else "2011-12-31 23:00", freq="D" if daily else "h")
    rng = np.random.default_rng(3)
    return {{s: (t, rng.normal(size=len(t))) for s in ("ME", "NH")}}
run_experiment.load = load
run_experiment.POLL = 0.05
for m in ("snaive", "rf"):
    methods.PY_METHODS[m] = lambda t, y, t_new, freq, seed=0, m=m: (np.array(fit(m, y, len(t_new), seed)), {{}})
sys.exit(run_experiment.main())
'''


def alive(pid):
    try:                                                # a zombie (nobody has collected it) is dead
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


class Run:
    """One cache directory and the runs of the script on it."""

    def __init__(self, path):
        self.path, self.cache, self.events = path, path / "cache", path / "events"
        path.mkdir(exist_ok=True)
        (path / "fake.py").write_text(FAKE)
        (path / "driver.py").write_text(DRIVER.format(here=str(path), experiment=str(EXPERIMENT)))
        (path / "Rscript").write_text(RSCRIPT.format(python=sys.executable, here=str(path)))
        (path / "Rscript").chmod(0o755)

    def start(self, **env):
        env = dict(os.environ, PATH=f"{self.path}:{os.environ['PATH']}", EVENTS=str(self.events),
                   CLAIMSET_RUN_DIR=str(self.cache), OMP_NUM_THREADS="1", **env)
        env.pop("CLAIMSET_RESULTS", None)
        return subprocess.Popen(
            [sys.executable, str(self.path / "driver.py"), "--question", "Q2", "--data", "x_hourly.csv",
             "--cache", str(self.cache), "--workers", "3", "--max-origins", "2", "--seeds", "2",
             "--series", "ME", "NH", "--methods", *METHODS],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)

    def finish(self, p, code):
        out = p.communicate(timeout=120)[0]
        assert p.returncode == code, out[-3000:]
        return out

    def log(self):
        return [x.split() for x in self.events.read_text().splitlines()] if self.events.exists() else []

    def count(self, what):
        return sum(e[0] == what for e in self.log())

    def wait_for(self, what, n):
        end = time.time() + 60
        while self.count(what) < n:
            assert time.time() < end, "the fits did not start"
            time.sleep(0.02)

    def records(self):
        return [json.loads(f.read_text()) for f in self.cache.glob("fc/*/*/*.json")]

    def no_results(self):
        return not list(self.cache.glob("results*")) and not list(self.cache.glob("rmsse*"))

    def results(self):
        res = json.loads((self.cache / "results_Q2.json").read_text())
        df = pd.read_csv(self.cache / "rmsse_per_origin_Q2.csv").drop(columns="cpu")
        return json.dumps([r for r in res if not r["variable"].startswith("CPU")]), df

    def assert_same(self, other):
        (a, x), (b, y) = self.results(), other.results()
        assert a == b
        pd.testing.assert_frame_equal(x, y)

    def assert_no_process_left(self):
        end = time.time() + 10
        pids = {e[2] for e in self.log()}
        while any(alive(pid) for pid in pids):
            assert time.time() < end, "a fit outlived the script"
            time.sleep(0.05)


@pytest.fixture(scope="module")
def whole(tmp_path_factory):
    """An uninterrupted run."""
    r = Run(tmp_path_factory.mktemp("whole"))
    r.out = r.finish(r.start(), 0)
    return r


@pytest.fixture
def run(tmp_path):
    return Run(tmp_path / "run")


def test_dhr_starts_after_all_other_methods(whole):
    log = whole.log()
    first = min(i for i, e in enumerate(log) if e[:2] == ["start", "dhr"])
    assert first > max(i for i, e in enumerate(log) if e[1] != "dhr")
    assert sum(e[0] == "end" and e[1] != "dhr" for e in log[:first]) == N_FITS * 4 // 5
    assert whole.count("end") == N_FITS == len(whole.records())
    assert "progress: 40/40 tasks done" in whole.out and "dhr 8/8" in whole.out


@pytest.mark.parametrize("how", ["file", "SIGTERM", "SIGINT to the group"])
def test_pause_and_resume(how, run, whole):
    p = run.start(FIT_SECONDS="0.3")
    run.wait_for("end", 4)
    if how == "file":
        (run.cache / "PAUSE").touch()
    elif how == "SIGTERM":
        p.send_signal(signal.SIGTERM)
    else:                                               # Ctrl-C under a wrapper that also forwards a SIGTERM
        os.killpg(p.pid, signal.SIGINT)
        p.send_signal(signal.SIGTERM)
    out = run.finish(p, 75)
    assert "paused: " in out and run.no_results()
    n = run.count("end")
    assert run.count("start") == n == len(run.records()) < N_FITS       # those in flight were stored
    out = run.finish(run.start(), 0)
    assert "of an earlier pause removed" in out and not (run.cache / "PAUSE").exists()
    assert run.count("start") == N_FITS                                 # nothing was computed twice
    run.assert_same(whole)


def test_second_request_kills_the_fits_in_flight(run, whole):
    p = run.start(FIT_SECONDS="60")
    run.wait_for("start", 3)
    p.send_signal(signal.SIGTERM)
    time.sleep(2.2)
    assert p.poll() is None                             # one request waits for the fits
    p.send_signal(signal.SIGTERM)
    assert "second request" in run.finish(p, 75)
    run.assert_no_process_left()
    assert run.no_results() and run.records() == []     # not recorded as failures
    run.finish(run.start(), 0)
    run.assert_same(whole)


def test_kill_9_loses_only_the_fits_in_flight(run, whole):
    p = run.start(SLOW_AFTER="6")                       # the fits in flight would outlast the test
    run.wait_for("start", 9)
    p.kill()
    p.communicate(timeout=60)
    run.assert_no_process_left()
    n = len(run.records())                              # every file under its final name is complete
    assert n == 6 and run.no_results() and not any(r["failed"] for r in run.records())
    before = run.count("start")
    run.finish(run.start(), 0)
    assert run.count("start") - before == N_FITS - n
    run.assert_same(whole)


def test_incomplete_files_are_computed_again(run, whole):
    shutil.copytree(whole.cache / "fc", run.cache / "fc")
    files = [sorted((run.cache / "fc" / m).glob("*/*.json"))[0] for m in ("rf", "dhr", "snaive")]
    text = files[0].read_text()
    files[0].write_text(text[:len(text) // 2])          # Python method, half of the record
    files[1].write_text("")                             # R method, empty (power failure)
    files[2].rename(files[2].with_suffix(".tmp"))       # killed before the renaming
    out = run.finish(run.start(), 0)
    assert out.count("incomplete forecast file deleted") == 2 and run.count("start") == 3
    run.assert_same(whole)


@pytest.mark.parametrize("method", ["rf", "gam"])       # a worker, an R process
def test_killed_task_is_not_a_failure(method, run, whole):
    out = run.finish(run.start(KILL=f"{method} 1000"), 1)       # every time: given up after two attempts
    assert "given up in this run" in out and "incomplete: " in out and run.no_results()
    assert not (run.cache / "fc" / method).exists() or not list((run.cache / "fc" / method).glob("*/*.json"))
    assert not any(e[1] == "dhr" for e in run.log()) and not any(r["failed"] for r in run.records())
    run.events.unlink()
    out = run.finish(run.start(KILL=f"{method} 1"), 0)          # once: tried again in the same run
    assert "it is tried again" in out
    run.assert_same(whole)


def test_one_run_per_cache(run):
    p = run.start(FIT_SECONDS="60")
    run.wait_for("start", 1)
    (run.cache / "PAUSE").touch()
    assert f"another run (process {p.pid})" in run.finish(run.start(), 1)
    assert (run.cache / "PAUSE").exists()               # the second run left the request alone
    p.send_signal(signal.SIGTERM)                       # the second request, after the file
    run.finish(p, 75)


@pytest.mark.skipif(shutil.which("Rscript") is None or subprocess.run(
    ["Rscript", "-e", "library(jsonlite)"], capture_output=True).returncode != 0, reason="needs R and jsonlite")
def test_methods_r_stops_for_a_pause(tmp_path):
    (tmp_path / "PAUSE").touch()
    task = {"method": "gam", "series": "A", "freq": "daily", "scheme": "weekly", "periods": [7.0], "window": 730,
            "pause": str(tmp_path / "PAUSE"), "pause_status": 75, "y": [1.0, 2.0], "t": [0.0, 1.0],
            "origins": [{"label": "w01", "origin": 2, "H": 14, "out": str(tmp_path / "w01.json")}]}
    (tmp_path / "task.json").write_text(json.dumps(task))
    r = subprocess.run(["Rscript", str(EXPERIMENT / "methods.R"), str(tmp_path / "task.json")], capture_output=True)
    assert r.returncode == 75 and not (tmp_path / "w01.json").exists()
