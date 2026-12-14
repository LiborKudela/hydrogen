"""Stiff test-set problems (`benchmarks/zoo/`) and the run guard (`hydrogen.guard`).

Two tiers:

* quick (default `pytest`, a few seconds): every problem over a short
  horizon at a loose tolerance, in-process, against SciPy Radau references.
  A run that goes wrong stops at the guard's first tripped limit.
* full (`pytest -m zoo`): the test set's full intervals against the
  published references, one child process per problem with a hard kill
  timeout.  For a parallel run (cluster) use
  `python -m benchmarks.solver_zoo --tier full --jobs N` instead.
"""

from __future__ import annotations

import time

import pytest

from benchmarks.zoo.core import EXPECT, judge, run_problem
from benchmarks.zoo.problems import PROBLEMS, build_model
from hydrogen.guard import (GuardTripped, Limits, guarded_run, guarded_setup,
                            hard_timeout)


@pytest.mark.parametrize("name", list(PROBLEMS))
def test_quick_tier(name):
    r = run_problem(name, "quick")
    ok, verdict = judge(r)
    assert ok, f"{name}: {verdict} -- {r}"


@pytest.mark.zoo
@pytest.mark.slow
@pytest.mark.parametrize("name", list(PROBLEMS))
def test_full_tier(name):
    from benchmarks.solver_zoo import _launch
    from benchmarks.zoo.core import KILL_S
    r = _launch(name, "full", "tr_bdf2", KILL_S["full"])
    ok, verdict = judge(r)
    assert ok, f"{name}: {verdict} -- {r}"


def test_expectations_cover_every_problem():
    for tier in ("quick", "full"):
        assert set(EXPECT[tier]) == set(PROBLEMS), tier


# --------------------------------------------------------------------------- #
#  guard
# --------------------------------------------------------------------------- #

def _rober(**limits):
    p = PROBLEMS["rober"]
    m = build_model(p, scales=[1.0, 4e-5, 1.0])
    lim = Limits(**limits)
    guarded_setup(m, lim)
    return m, lim, p


def _run(m, lim, stop):
    return guarded_run(m, lim, stop_time=stop,
                       strategy={"name": "tr_bdf2", "tol_local": 1e-3},
                       dt_start=1e-6, dt_max=stop / 10)


def test_guard_passes_a_healthy_run_and_reports_counters():
    m, lim, _ = _rober()
    res = _run(m, lim, 1.0)
    assert res["stop_reason"] != "error"
    assert res["newton_iters"] >= res["steps"] > 0
    assert res["newton_solves"] > 0 and res["newton_failures"] == 0


@pytest.mark.parametrize("limits, reason", [
    ({"max_steps": 5}, "too many steps"),
    ({"max_newton_iters": 30}, "too many Newton iterations"),
    ({"wall_s": 0.0}, "wall time"),
])
def test_guard_trips_with_the_reason(limits, reason):
    m, lim, _ = _rober(**limits)
    with pytest.raises(GuardTripped) as ei:
        _run(m, lim, 40.0)
    assert ei.value.reason == reason
    assert ei.value.details["step"] >= 1 and ei.value.details["t"] > 0


def test_guard_stops_a_blow_up_quickly():
    """y' = y^2, y(0) = 1 blows up at t = 1: the guard must stop it (step
    size collapse, Newton failures or non-finite values), not run on."""
    from hydrogen.model import DifferentialVariable, Model

    class BlowUp(Model):
        def declare_components(self):
            self.add_component("y", DifferentialVariable(1.0, None))

        def declare_equations(self):
            return [self["der_y"].symbol - self["y"].symbol ** 2]

    m = BlowUp()
    lim = Limits(wall_s=10.0, dt_floor=1e-6, dt_floor_steps=20,
                 max_iter_hits=3, max_newton_failures=10)
    guarded_setup(m, lim)
    t0 = time.perf_counter()
    with pytest.raises(GuardTripped):
        guarded_run(m, lim, stop_time=2.0,
                    strategy={"name": "tr_bdf2", "tol_local": 1e-4},
                    dt_start=1e-3, dt_max=0.1)
    assert time.perf_counter() - t0 < 10.0


def test_hard_timeout_interrupts_python_code():
    t0 = time.perf_counter()
    with pytest.raises(GuardTripped) as ei:
        with hard_timeout(0.2, "busy loop"):
            while True:
                pass
    assert ei.value.reason == "hard timeout"
    assert time.perf_counter() - t0 < 2.0
