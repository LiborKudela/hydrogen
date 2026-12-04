"""Valve(dynamic='acoustic'): an inlet and an outlet cavity (half the body
volume each) with the throttle between them.  Every valve port then sits on a
pressure-storing volume, so an acoustic pipe -- whose end faces carry inertia
-- meets a determined pressure whatever the opening, fully closed included,
without the `initialise` tiny-step fallback."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

import hydrogen as hd
from hydrogen import Model
from hydrogen.components.control.control_components import SmoothRamp
from hydrogen.components.thermofluid.assemblies import Pipe
from hydrogen.components.thermofluid.flow import (ThrottleValve,
                                                  PressureOutlet, PressureSource)

from .test_dynamic_levels_reference import (D_HAM, DUR_CLOSE, L_HAM, N_HAM, P_OUT, P_SRC,
                                            T_CLOSE, T_HAM, _instantiate, _run, _seed_channel,
                                            _wave_speed, _water)

DATA = json.loads((Path(__file__).parent / "data" / "valve_fill_system.json").read_text())
P_SOURCE = DATA["spec"]["components"]["pressuresource_6"]["params"]["p_source"]
P_TANK0 = DATA["spec"]["components"]["tank_2"]["params"]["p_init"]


def _fill_system(pipe_level, valve_level, *, closed=False, stop=3.0):
    """The UI fill system (source -> valve -> 8-segment pipe -> tank).
    ``closed``: the valve stays fully shut for the whole run."""
    spec = copy.deepcopy(DATA["spec"])
    spec.pop("_note", None)
    spec["components"]["pipe_1"]["params"]["dynamic"] = pipe_level
    spec["components"]["valve_5"]["params"]["dynamic"] = valve_level
    if closed:
        spec["components"]["smoothramp_3"]["params"]["height"] = 0.0
    so = DATA["sim_options"]
    m = hd.from_dict(spec)
    sim = dict(so["simulate"])
    strat = {"name": sim.pop("strategy"), "tol_local": sim.pop("tol_local"),
             "atol": sim.pop("atol")}
    sim["stop_time"] = stop
    with contextlib.redirect_stdout(io.StringIO()):
        m.instantiate(aditional_modules=m["pipe_1"].medium.modules, **so["instantiate"])
        # no tiny-step fallback: the cavities alone must make t = 0 well-posed
        m.initialise(**dict(so["initialise"], init_dt=0))
        init_err = m._last_solve_error_norm
        summary = m.run(strategy=strat, raise_on_no_convergence=False, **sim)
    return m, init_err, summary


def _last(m, suffix):
    names = list(m.record["vars_names"])
    i = next(k for k, n in enumerate(names) if n.endswith(suffix))
    return np.asarray(m.record["state"])[:, i]


@pytest.mark.parametrize("flow_law", ["liquid", "gas"])
def test_closed_valve_two_cavities(flow_law):
    """Fully closed for the whole run, acoustic pipe downstream: the t = 0
    solve converges on its own, nothing flows, the inlet cavity takes the
    source pressure and the outlet cavity stays at the pipe / tank pressure."""
    spec_law = DATA["spec"]["components"]["valve_5"]["params"]["flow_law"]
    DATA["spec"]["components"]["valve_5"]["params"]["flow_law"] = flow_law
    try:
        m, init_err, summary = _fill_system("acoustic", "acoustic", closed=True)
    finally:
        DATA["spec"]["components"]["valve_5"]["params"]["flow_law"] = spec_law
    assert np.isfinite(init_err) and init_err < 1e-6
    assert summary["stop_reason"] == "stop_time", summary
    p_tank = _last(m, "tank_2.gas.p")
    assert abs(p_tank[-1] - P_TANK0) < 1.0                 # no flow reached the tank
    throttle = _last(m, "valve_5.valve.M_1")
    assert np.max(np.abs(throttle)) < 1e-12                # nothing passes the throttle
    port = _last(m, "valve_5.valve.m_dot_out")
    assert np.max(np.abs(port)) < 1e-6                     # only cavity / pipe settling
    pc0 = _last(m, "valve_5.valve.pc_0")[-1]
    pc1 = _last(m, "valve_5.valve.pc_1")[-1]
    assert pc0 == pytest.approx(P_SOURCE, rel=1e-3)        # inlet cavity: source side
    assert pc1 == pytest.approx(P_TANK0, rel=1e-3)         # outlet cavity: pipe side


def test_opening_valve_matches_compressible_reference():
    """The saved scenario (valve opens from t = 1 s): acoustic valve + acoustic
    pipe fill the tank like the compressible pipe behind the static valve."""
    m_a, init_err, s_a = _fill_system("acoustic", "acoustic")
    m_c, _, s_c = _fill_system("compressible", "static")
    assert np.isfinite(init_err) and init_err < 1e-6
    assert s_a["stop_reason"] == s_c["stop_reason"] == "stop_time"
    t = np.linspace(0.0, 3.0, 31)
    name = next(n for n in m_a.record["vars_names"] if n.endswith("tank_2.gas.p"))
    pa, pc = m_a.interp_series(name, t), m_c.interp_series(name, t)
    assert pa[-1] > P_TANK0 + 0.3e5
    np.testing.assert_allclose(pa, pc, rtol=0.02)


def _hammer(valve_dynamic):
    med = _water()

    class Hammer(Model):
        def declare_components(self):
            self.add_component("src", PressureSource(
                med, p_source=P_SRC, T_source=T_HAM, A=math.pi * D_HAM ** 2 / 4.0))
            self.add_component("pipe", Pipe(
                med, D=D_HAM, L=L_HAM, epsilon=1e-6, z_in=0.0, z_out=0.0,
                n_segments=N_HAM, layers=[], outer_thermal="adiabatic",
                dynamic="acoustic", T_wall_init=T_HAM, p_init=P_OUT))
            self.add_component("valve", ThrottleValve(
                med, Kv=5.0, D=D_HAM, opening=1.0, dynamic=valve_dynamic,
                L_body=0.1, p_init=P_OUT))
            self.add_component("cmd", SmoothRamp(
                offset=1.0, height=-1.0, duration=DUR_CLOSE, start_time=T_CLOSE,
                corner=0.25))
            self.add_component("out", PressureOutlet(med, p_ambient=P_OUT, T_ambient=T_HAM))

        def declare_equations(self):
            self.connect(self["src"].ports["outlet"], self["pipe"].ports["inlet"])
            self.connect(self["pipe"].ports["outlet"], self["valve"].ports["inlet"])
            self.connect(self["valve"].ports["outlet"], self["out"].ports["inlet"])
            self.connect(self["cmd"].ports["y"], self["valve"].ports["opening"])
            return []

    rho0, a = _wave_speed(med, False)
    sys = Hammer()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _instantiate(sys, med)
        _seed_channel(sys["pipe"]["pipe"], med, P_OUT, T_HAM, w0=0.5)
        sys.initialise(n=1, relaxation=1.0, tol=1e-8, max_iter=300, line_search=True)
        summary = _run(sys, stop=T_CLOSE + 0.15, dt_max=(L_HAM / N_HAM) / a / 4.0)
    assert summary["stop_reason"] == "stop_time", summary
    t = np.asarray(sys.record["time"])
    p = np.asarray(sys.series(f"pipe.pipe.p_{N_HAM}"))
    return t, p


def test_closing_acoustic_valve_gives_the_same_hammer():
    """A valve slammed shut on flowing water: with the two-cavity valve the
    pipe sees the same Joukowsky peak as with the static throttle."""
    t_s, p_s = _hammer("static")
    t_a, p_a = _hammer("acoustic")
    p0 = float(p_s[t_s < T_CLOSE][-1])
    peak_s = float(p_s.max()) - p0
    peak_a = float(p_a.max()) - p0
    assert peak_s > 0.0
    assert peak_a == pytest.approx(peak_s, rel=0.05)


def test_valve_acoustic_structure():
    """Two cells with per-cell pressure / enthalpy states and no face states;
    the gas law is accepted on this level too."""
    med = _water()
    for law in ("liquid", "gas"):
        v = ThrottleValve(med, Kv=1.0, D=0.01, flow_law=law, opening=0.0,
                          dynamic="acoustic", L_body=0.1)
        assert v.N == 2
        assert {"der_pc_0", "der_pc_1", "der_hc_0", "der_hc_1"} <= set(v.components)
        assert not any(k.startswith("der_w_") for k in v.components)
