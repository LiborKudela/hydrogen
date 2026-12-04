"""Physical variable bounds: `Variable(min=, max=)`.

Newton shortens a step that would carry a bounded variable past its bound
(fraction to the boundary, 0.99).  Converged results do not change; a large
input jump no longer drives e.g. a viscosity negative."""

from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pytest

import hydrogen as hd
from hydrogen.model import Variable


def test_step_fraction_rule():
    from hydrogen.model import Model
    m = Model.__new__(Model)
    m._var_bounds = (np.array([0, 2]), np.array([0.0, 1.0]),
                     np.array([1]), np.array([10.0]))
    x = np.array([1.0, 9.0, 3.0])
    # x0 -> 1 - 2 = -1 would cross 0: alpha = 0.99 * 1 / 2
    assert m._bounded_step_fraction(x, np.array([2.0, 0.0, 0.0])) == pytest.approx(0.495)
    # x1 -> 9 + 4 = 13 crosses the upper bound 10: alpha = 0.99 * 1 / 4
    assert m._bounded_step_fraction(x, np.array([0.0, -4.0, 0.0])) == pytest.approx(0.2475)
    # moving away from the bounds, or a step that stays inside: no restriction
    assert m._bounded_step_fraction(x, np.array([-5.0, 5.0, 1.0])) == 1.0
    # a variable already past its bound does not block the step
    assert m._bounded_step_fraction(np.array([-1.0, 9.0, 3.0]),
                                    np.array([1.0, 0.0, 0.0])) == 1.0
    m._var_bounds = None
    assert m._bounded_step_fraction(x, np.array([100.0, 0.0, 0.0])) == 1.0


def test_variable_keeps_its_bounds():
    v = Variable(1e-3, "Pa*s", min=0.0)
    assert v.min == 0.0 and v.max is None
    from hydrogen.model import DifferentialVariable
    dv = DifferentialVariable(300.0, "K", min=0.0, max=1e4)
    assert (dv.min, dv.max) == (0.0, 1e4)


# --- in a model: the advected temperature front -------------------------------

_LAYER = [{"__type__": "WallLayer", "material": {
    "__type__": "WallMaterial", "name": "steel", "rho": 7990.0, "cp": 500.0,
    "k": 15.0}, "thickness": 0.003, "dynamic": True}]


def _front(height, N=20, stop=20.0, line_search=False, bounds=True):
    """70 kg/s of water through a 100 m, 0.3 m pipe (advective, U2D1); the
    inlet temperature steps by `height` K at t = 1 s."""
    W = "Water"
    spec = {"schema_version": 2,
            "media": {W: {"fluid": "Water", "disable_warnings": True,
                          "backend": "BICUBIC&HEOS"}},
            "components": {
                "step": {"type": "hydrogen.control.Step",
                         "params": {"height": height, "start_time": 1.0,
                                    "offset": 293.15}},
                "src": {"type": "hydrogen.thermofluid.TemperatureInlet", "medium": W,
                        "params": {"m_flow": 70.0, "p_init": 101325.0, "T_init": 293.15}},
                "pipe": {"type": "hydrogen.thermofluid.Pipe", "medium": W,
                         "params": {"D": 0.3, "L": 100.0, "epsilon": 1e-6, "z_in": 0.0, "z_out": 0.0,
                                    "n_segments": N, "layers": _LAYER,
                                    "outer_thermal": "adiabatic",
                                    "dynamic": "advective", "advection_scheme": "U2D1"}},
                "sens": {"type": "hydrogen.thermofluid.TemperatureSensor", "medium": W,
                         "params": {"D": 0.01}},
                "out": {"type": "hydrogen.thermofluid.PressureOutlet", "medium": W,
                        "params": {"p_ambient": 101325.0, "T_ambient": 293.15}}},
            "connections": [{"from": "step.y", "to": "src.T_set"},
                            {"from": "src.outlet", "to": "pipe.inlet"},
                            {"from": "pipe.outlet", "to": "sens.inlet"},
                            {"from": "sens.outlet", "to": "out.inlet"}]}
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # coarse-pipe Peclet note
        m = hd.from_dict(spec)
        m.instantiate(aditional_modules=m["pipe"].medium.modules)
        if not bounds:
            m._var_bounds = None
        m.initialise()
        s = m.run(strategy={"name": "tr_bdf2", "tol_local": 1e-3, "atol": 1.0},
                  stop_time=stop, dt_start=0.1, dt_max=5.0, grow=3.0,
                  line_search=line_search, raise_on_no_convergence=False)
    return m, s


def test_large_inlet_step_converges_without_line_search():
    """A 50 K step: the linearised update used to push mu at the inlet below
    zero (friction law -> NaN, run stuck at t = 1 s)."""
    m, s = _front(50.0)
    assert s["stop_reason"] == "stop_time", s
    assert m._var_bounds is not None
    names = list(m.record["vars_names"])
    st = np.asarray(m.record["state"])
    mu = [i for i, n in enumerate(names) if ".pipe.mu_" in n]
    assert mu and (st[:, mu] > 0).all()


def test_bounds_do_not_change_a_converged_run():
    """Where no step reaches a bound (a 20 K step) the run is identical."""
    m_b, s_b = _front(20.0, stop=10.0)
    m_u, s_u = _front(20.0, stop=10.0, bounds=False)
    assert s_b["steps"] == s_u["steps"]
    np.testing.assert_array_equal(np.asarray(m_b.record["state"]),
                                  np.asarray(m_u.record["state"]))


def test_bounds_follow_a_wire():
    """A bound on either side of a connection reaches the merged unknown."""
    m, _ = _front(20.0, stop=0.5)
    refs = m.active_vars_references
    ilo = m._var_bounds[0]
    bounded = {refs[i].full_name.split(".", 1)[-1] for i in ilo}
    assert any(n.startswith("pipe.") and ".mu_" in n for n in bounded)
    assert all(np.asarray(m._var_bounds[1]) == 0.0)
