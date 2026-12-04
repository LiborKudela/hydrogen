"""Every pipe dynamic level behind a valve that is CLOSED at t = 0 (the UI's
fill system: pressure source -> valve, opening ramp from t = 1 s -> pipe ->
tank).  Regression for the acoustic level: its inertial end face against the
closed valve left the joint pressure undetermined in the t = 0 solve (now
retried as a tiny implicit step, `Model.initialise(init_dt=...)`), and its
face velocities defaulted to 0.1 m/s through a closed valve."""

from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path

import numpy as np
import pytest

import hydrogen as hd

DATA = json.loads((Path(__file__).parent / "data" / "valve_fill_system.json").read_text())


def _run(level):
    spec = copy.deepcopy(DATA["spec"])
    spec.pop("_note", None)
    spec["components"]["pipe_1"]["params"]["dynamic"] = level
    so = DATA["sim_options"]
    m = hd.from_dict(spec)
    sim = dict(so["simulate"])
    strat = {"name": sim.pop("strategy"), "tol_local": sim.pop("tol_local"),
             "atol": sim.pop("atol")}
    sim["stop_time"] = 3.0
    with contextlib.redirect_stdout(io.StringIO()):
        m.instantiate(aditional_modules=m["pipe_1"].medium.modules, **so["instantiate"])
        m.initialise(**so["initialise"])
        summary = m.run(strategy=strat, raise_on_no_convergence=False, **sim)
    name = next(n for n in m.record["vars_names"] if n.endswith("tank_2.gas.p"))
    return m, summary, m.interp_series(name, np.linspace(0.0, 3.0, 31))


_cache = {}


def _p(level):
    if level not in _cache:
        _cache[level] = _run(level)
    return _cache[level]


@pytest.mark.parametrize("level", ["static", "advective", "compressible", "acoustic"])
def test_runs_through_the_valve_opening(level):
    m, summary, p = _p(level)
    assert summary["stop_reason"] == "stop_time", summary
    assert p[-1] > p[0] + 0.3e5          # the tank fills once the valve opens


def test_acoustic_initialise_uses_the_tiny_step():
    m, _, _ = _p("acoustic")
    assert m._init_note is not None and "implicit step" in m._init_note


@pytest.mark.parametrize("level", ["advective", "acoustic"])
def test_dynamic_levels_agree_with_compressible(level):
    _, _, ref = _p("compressible")
    _, _, p = _p(level)
    np.testing.assert_allclose(p, ref, rtol=0.02)
