"""Run guards: stop a simulation that is going wrong instead of waiting it out.

A test or benchmark that drifts into a bad state -- Newton running to its
iteration cap step after step, the step size collapsing, rejections piling
up, NaNs -- would otherwise keep going until some outer timeout, and the
report then only says "timed out".  `guarded_run` wraps :meth:`Model.run`
with limits checked after every accepted step and stops at the first one
that trips, raising `GuardTripped` with what tripped, where (t, dt, step)
and the solver counters so far.

Two layers:

* Soft limits, checked in `run`'s `on_step` callback: wall time, steps,
  total and per-step Newton iterations, Newton failures, solves that hit
  `max_iter`, rejections (total and consecutive rejecting steps), a step
  size stuck below `dt_floor`, non-finite values.  Each Newton solve is
  itself capped by `Limits.newton_max_iter` (passed to `run` as `max_iter`),
  so a single bad step cannot spend minutes before the next check.
* A hard backstop, `hard_timeout`: SIGALRM after the wall limit plus a
  margin, for whatever runs outside the step loop (instantiate,
  `initialise`) or a step that never returns.  Main thread on POSIX only;
  elsewhere it is a no-op.  Callers that need a guarantee against hangs in
  native code (a stuck C loop does not see the signal until it returns) run
  the job in a subprocess with a kill timeout (`benchmarks/solver_zoo.py`).

    from hydrogen.guard import Limits, guarded_setup, guarded_run
    lim = Limits(wall_s=20, max_newton_iters=5000)
    guarded_setup(m, lim)                    # instantiate + initialise
    res = guarded_run(m, lim, stop_time=10.0, strategy="tr_bdf2")
"""

from __future__ import annotations

import contextlib
import signal
import threading
import time
from dataclasses import asdict, dataclass

import numpy as np


class GuardTripped(RuntimeError):
    """A guard limit stopped the run.  `reason` names the limit, `details`
    carries the position and counters."""

    def __init__(self, reason, details):
        self.reason = reason
        self.details = details
        where = ", ".join(f"{k}={_fmt(v)}" for k, v in details.items())
        super().__init__(f"guard tripped: {reason} ({where})")


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


@dataclass
class Limits:
    """Stop conditions; `None` switches a check off."""
    wall_s: float | None = 60.0            # the time loop
    setup_wall_s: float | None = 120.0     # instantiate + initialise
    max_steps: int | None = None
    max_newton_iters: int | None = None    # total over the run
    max_iters_per_step: int | None = 200   # Newton iterations of one step (all retries)
    max_newton_failures: int | None = 50   # solves that did not converge
    max_iter_hits: int | None = 10         # solves stopped by newton_max_iter
    max_rejections: int | None = 500
    max_rejecting_steps: int | None = 100  # consecutive accepted steps that needed retries
    dt_floor: float | None = None          # dt below this ...
    dt_floor_steps: int = 50               # ... this many steps in a row
    newton_max_iter: int = 40              # per solve (run's max_iter)
    hard_margin_s: float = 30.0            # SIGALRM backstop beyond wall_s

    def scaled(self, factor):
        """Time limits times `factor` (a slower machine, a debug build)."""
        out = Limits(**asdict(self))
        for k in ("wall_s", "setup_wall_s"):
            v = getattr(out, k)
            if v is not None:
                setattr(out, k, v * factor)
        return out


@contextlib.contextmanager
def hard_timeout(seconds, what="run"):
    """Raise `GuardTripped("hard timeout")` after `seconds` (SIGALRM).
    No-op off the main thread, off POSIX, or with `seconds` None.  Nests
    under an outer SIGALRM timer (e.g. the test watchdog in
    `tests/conftest.py`): the earlier deadline wins and the outer timer is
    re-armed with its remaining time on exit."""
    usable = (seconds is not None and hasattr(signal, "SIGALRM")
              and threading.current_thread() is threading.main_thread())
    if not usable:
        yield
        return
    t0 = time.perf_counter()

    def _alarm(signum, frame):
        raise GuardTripped("hard timeout", {
            "what": what, "limit_s": float(seconds),
            "elapsed_s": time.perf_counter() - t0})

    outer_left = signal.getitimer(signal.ITIMER_REAL)[0]
    if 0.0 < outer_left <= float(seconds):
        yield                     # an outer alarm (test watchdog) fires first
        return
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old)
        if outer_left > 0.0:      # re-arm the outer alarm with what is left
            left = outer_left - (time.perf_counter() - t0)
            signal.setitimer(signal.ITIMER_REAL, max(left, 1e-3))


def guarded_setup(model, limits: Limits, instantiate=None, initialise=None):
    """`instantiate` + `initialise` under the setup time limit; returns their
    wall times."""
    t0 = time.perf_counter()
    with hard_timeout(limits.setup_wall_s, "instantiate + initialise"):
        model.instantiate(**(instantiate or {}))
        t1 = time.perf_counter()
        model.initialise(**(initialise or {}))
    t2 = time.perf_counter()
    return {"instantiate_s": t1 - t0, "initialise_s": t2 - t1}


def _newton_counts(model):
    st = getattr(model, "newton_stats", None) or {}
    return {k: int(st.get(k, 0)) for k in
            ("solves", "iterations", "failures", "max_iter_hits")}


def guarded_run(model, limits: Limits, **run_kwargs):
    """`model.run(**run_kwargs)` under `limits`.  Returns the run summary
    extended with the solver counters of this run; raises `GuardTripped` when
    a limit stops it (and re-raises a solver failure with the counters
    attached as `GuardTripped("solver error")`)."""
    if "on_step" in run_kwargs:
        raise ValueError("guarded_run owns on_step")
    run_kwargs.setdefault("max_iter", limits.newton_max_iter)
    base = _newton_counts(model)
    state = {"tripped": None, "rejections": 0, "rejecting": 0, "tiny": 0,
             "last_iters": base["iterations"], "step": 0, "t": None, "dt": None}
    t0 = time.perf_counter()

    def counters():
        now = _newton_counts(model)
        return {k: now[k] - base[k] for k in now}

    def trip(reason, **extra):
        c = counters()
        state["tripped"] = (reason, {"step": state["step"], "t": state["t"],
                                     "dt": state["dt"], **extra,
                                     "newton_iters": c["iterations"],
                                     "newton_failures": c["failures"],
                                     "max_iter_hits": c["max_iter_hits"],
                                     "rejections": state["rejections"],
                                     "wall_s": time.perf_counter() - t0})
        return False

    def on_step(m, info):
        state["step"] = info["step"]
        state["t"] = float(info["t"])
        dt = info.get("dt")
        state["dt"] = None if dt is None else float(dt)
        rej = int(info.get("rejections") or 0)
        state["rejections"] += rej
        state["rejecting"] = state["rejecting"] + 1 if rej else 0
        c = counters()
        step_iters = c["iterations"] + base["iterations"] - state["last_iters"]
        state["last_iters"] = c["iterations"] + base["iterations"]
        L = limits
        if L.wall_s is not None and time.perf_counter() - t0 > L.wall_s:
            return trip("wall time", limit=L.wall_s)
        if L.max_steps is not None and info["step"] >= L.max_steps:
            return trip("too many steps", limit=L.max_steps)
        if L.max_newton_iters is not None and c["iterations"] > L.max_newton_iters:
            return trip("too many Newton iterations", limit=L.max_newton_iters)
        if L.max_iters_per_step is not None and step_iters > L.max_iters_per_step:
            return trip("too many Newton iterations in one step",
                        limit=L.max_iters_per_step, step_iters=step_iters)
        if L.max_newton_failures is not None and c["failures"] > L.max_newton_failures:
            return trip("too many Newton failures", limit=L.max_newton_failures)
        if L.max_iter_hits is not None and c["max_iter_hits"] > L.max_iter_hits:
            return trip("Newton keeps hitting max_iter", limit=L.max_iter_hits,
                        newton_max_iter=run_kwargs["max_iter"])
        if L.max_rejections is not None and state["rejections"] > L.max_rejections:
            return trip("too many rejected steps", limit=L.max_rejections)
        if (L.max_rejecting_steps is not None
                and state["rejecting"] > L.max_rejecting_steps):
            return trip("every step needs retries", limit=L.max_rejecting_steps)
        if L.dt_floor is not None and dt is not None:
            state["tiny"] = state["tiny"] + 1 if dt < L.dt_floor else 0
            if state["tiny"] >= L.dt_floor_steps:
                return trip("step size stuck below dt_floor", limit=L.dt_floor)
        if not np.all(np.isfinite(m.get_vars_values())):
            return trip("non-finite values")
        return True

    hard = None if limits.wall_s is None else limits.wall_s + limits.hard_margin_s
    try:
        with hard_timeout(hard, "time loop"):
            res = model.run(on_step=on_step, **run_kwargs)
    except GuardTripped:
        raise
    except Exception as exc:                 # solver failure: keep the context
        state["tripped"] = None
        trip(f"solver error: {type(exc).__name__}: {exc}")
        raise GuardTripped(*state["tripped"]) from exc
    if state["tripped"] is not None:
        raise GuardTripped(*state["tripped"])
    if res.get("stop_reason") == "error":
        trip(f"solver error: {res.get('error')}")
        raise GuardTripped(*state["tripped"])
    out = dict(res)
    out.update(counters())
    out["newton_iters"] = out.pop("iterations")
    out["newton_solves"] = out.pop("solves")
    out["newton_failures"] = out.pop("failures")
    return out
