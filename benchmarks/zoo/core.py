"""Run one test-set problem under a guard and judge it against expectations.

Tiers
-----
``quick``  -- short horizon (`Problem.t_quick`), loose tolerance, tight time
              limits: seconds per problem, runs in the default `pytest`
              (`tests/test_zoo.py`).  Catches breakage, not accuracy drift.
``full``   -- the test set's full interval and a tighter tolerance against
              the published reference: `pytest -m zoo`, or
              `python -m benchmarks.solver_zoo --tier full --jobs N` (one
              process per problem, killed after a hard timeout).

Every run goes through `hydrogen.guard`: a run that drifts into trouble
(Newton at its iteration cap, the step size collapsing, rejections piling
up, wall time) stops at once with the reason instead of running on.

Expectations (`EXPECT`) hold what each problem is known to do today -- the
fewest correct digits it must reach, or a known failure with its reason.
A known failure that starts passing is reported (update the table); a pass
that starts failing is a regression.
"""

from __future__ import annotations

import contextlib
import io
import time

from benchmarks.zoo.problems import (PROBLEMS, build_model, final_values,
                                     load_reference, scd)
from hydrogen.guard import GuardTripped, Limits, guarded_run, guarded_setup

TIERS = {
    "quick": Limits(wall_s=20.0, setup_wall_s=60.0, max_newton_iters=30000,
                    newton_max_iter=40),
    "full": Limits(wall_s=120.0, setup_wall_s=60.0, max_newton_iters=300000,
                   newton_max_iter=40),
}

#: Hard kill timeout of a child process per tier (setup + time loop + margin).
KILL_S = {"quick": 120.0, "full": 300.0}

#: Measured 2026-12-14 (TR-BDF2, Python 3.14).  min_digits: the fewest
#: significant correct digits accepted (measured value minus a margin).
EXPECT = {
    "quick": {
        "rober": {"min_digits": 2.5}, "hires": {"min_digits": 2.0},
        "pollu": {"min_digits": 2.8}, "orego": {"min_digits": 2.0},
        "vdpol": {"min_digits": 3.0}, "chemakzo": {"min_digits": 3.0},
        "transamp": {"min_digits": 1.2},
    },
    "full": {
        "rober": {"min_digits": 8.0}, "hires": {"min_digits": 2.5},
        "pollu": {"min_digits": 3.2}, "orego": {"min_digits": 1.0},
        "chemakzo": {"min_digits": 3.0},
        "vdpol": {"known_failure": "Newton stalls at the relaxation jump "
                                   "(t ~ 0.81): > 200 iterations in one step "
                                   "at dt ~ 1e-7"},
        "transamp": {"known_failure": "Newton stalls at the transistor "
                                      "switching (t ~ 0.017-0.026) at dt ~ 1e-8"},
    },
}


def run_problem(name, tier="quick", strategy="tr_bdf2", limits=None):
    """Integrate one problem under the tier's guard; never raises for a
    solver problem -- the outcome is in the returned dict:
    ``status`` ("ok" / "tripped" / "error"), ``reason``, ``digits`` (vs the
    reference), solver counters and timings."""
    p = PROBLEMS[name]
    ref = load_reference().get(name, {})
    typical = ref.get("typical")
    scales = None if typical is None else [max(v, 1e-30) for v in typical]
    limits = limits or TIERS[tier]
    t_stop = (p.t_quick or p.t_end) if tier == "quick" else p.t_end
    tol_local = p.tol_local_quick if tier == "quick" else p.tol_local
    reference = ref.get("quick") if tier == "quick" else p.reference
    out = {"problem": name, "tier": tier, "strategy": strategy, "t_stop": t_stop,
           "n": p.n, "status": "ok", "reason": "", "digits": None}
    t0 = time.perf_counter()
    m = build_model(p, scales=scales)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            out.update(guarded_setup(m, limits))
            res = guarded_run(m, limits, stop_time=t_stop,
                              strategy={"name": strategy, "tol_local": tol_local,
                                        "atol": 1e-12},
                              dt_start=p.dt_start, dt_max=t_stop / 10,
                              dt_min=min(1e-9, 1e-4 * p.dt_start))
        out.update({k: res[k] for k in ("steps", "rejections", "newton_iters",
                                        "newton_solves", "newton_failures",
                                        "max_iter_hits", "wall_time")})
        y = final_values(m, p)
        if reference is not None:
            atol = 1e-6 * max(typical) if typical else 1e-12
            out["digits"] = round(scd(y, reference, atol=atol), 3)
    except GuardTripped as exc:
        out.update(status="tripped", reason=str(exc), **{
            k: exc.details.get(k) for k in ("t", "dt", "newton_iters", "rejections")})
    except Exception as exc:                      # a bug, not a solver outcome
        out.update(status="error", reason=f"{type(exc).__name__}: {exc}")
    out["total_s"] = round(time.perf_counter() - t0, 3)
    steps = out.get("steps") or 0
    if steps:
        out["rejection_rate"] = round(out["rejections"] / (steps + out["rejections"]), 3)
        out["iters_per_step"] = round(out["newton_iters"] / steps, 2)
    return out


def judge(result):
    """``(ok, verdict)`` of a `run_problem` result against `EXPECT`.
    Verdicts: "pass", "regression", "known failure", "fixed?" (a known
    failure that now passes -- ok, but update `EXPECT`), "error"."""
    exp = EXPECT.get(result["tier"], {}).get(result["problem"], {})
    if result["status"] == "error":
        return False, "error"
    if "known_failure" in exp:
        if result["status"] == "ok":
            return True, "fixed? (known failure now passes: update EXPECT)"
        return True, "known failure"
    if result["status"] != "ok":
        return False, "regression"
    need = exp.get("min_digits")
    if need is not None and (result["digits"] is None or result["digits"] < need):
        return False, f"regression (digits {result['digits']} < {need})"
    return True, "pass"
