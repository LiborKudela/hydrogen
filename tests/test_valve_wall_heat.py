"""Heat transfer between the gas and the body wall of valves and fittings.

Their cell has no wall friction, and the turbulent Nusselt number used to take
its friction factor from there: 0, so in turbulent flow the wall was cut off
from the gas and the temperature of a bare adiabatic body was undetermined.
"""
import numpy as np
import pytest

from hydrogen import CoolPropMedium, Model
from hydrogen.components.control.control_components import Constant
from hydrogen.components.thermofluid.assemblies import LocalLoss, Valve
from hydrogen.components.thermofluid.flow import PressureOutlet, PressureSource
from hydrogen.components.thermofluid.local_loss import FixedK

_AIR = CoolPropMedium("Air")
D, L, T_GAS = 0.03, 0.1, 293.15


class _Rig(Model):
    def __init__(self, kind, outer, p_in, opening=1.0):
        self._kind, self._outer, self._p_in = kind, outer, p_in
        self._opening = opening
        super().__init__()

    def declare_components(self):
        self.add_component("src", PressureSource(_AIR, p_source=self._p_in, T_source=T_GAS, A=5e-3))
        if self._kind == "valve":
            body = Valve(_AIR, D=D, Kv=10.0, flow_law="gas", L_body=L,
                         outer_thermal=self._outer, T_outer=400.0)
            self.add_component("cmd", Constant(k=self._opening))
        else:
            body = LocalLoss(_AIR, D=D, loss_model=FixedK(4.0), L_body=L,
                             outer_thermal=self._outer, T_outer=400.0)
        self.add_component("b", body)
        self.add_component("out", PressureOutlet(_AIR, p_ambient=101325.0, T_ambient=T_GAS))

    def declare_equations(self):
        self.connect(self["src"].ports["outlet"], self["b"].ports["inlet"])
        self.connect(self["b"].ports["outlet"], self["out"].ports["inlet"])
        if self._kind == "valve":
            self.connect(self["cmd"].ports["y"], self["b"].ports["opening"])
        return []


def _solve(*args, **kw):
    m = _Rig(*args, **kw)
    m.instantiate(aditional_modules=_AIR.modules, max_remove_trival_passes=5)
    m.initialise(n=1)
    m.solve_dae_step(1.0)
    cell = {"valve": "b.valve.", "fitting": "b.loss."}[args[0]]
    return m, lambda name: float(m.series(cell + name)[-1])


def _mean(val, name):
    return 0.5 * (val(name + "_0") + val(name + "_1"))


@pytest.mark.parametrize("kind", ["valve", "fitting"])
def test_turbulent_wall_heat_follows_gnielinski(kind):
    m, val = _solve(kind, "fixed", 104325.0)
    rho, mu, k, T = (_mean(val, n) for n in ("rho", "mu", "k", "T"))
    Re = _mean(val, "w") * D * rho / mu
    assert Re > 4000.0
    Pr = mu * 1006.0 / k
    f = (0.79 * np.log(Re) - 1.64) ** -2
    nu = f / 8 * (Re - 1000) * Pr / (1 + 12.7 * (f / 8) ** 0.5 * (Pr ** (2 / 3) - 1))
    q = nu * k / D * np.pi * D * L * (400.0 - T)
    assert val("q_inflow_0") == pytest.approx(q, rel=0.01)


@pytest.mark.parametrize("kind", ["valve", "fitting"])
@pytest.mark.parametrize("p_in", [104325.0, 101325.5])
def test_bare_adiabatic_body_takes_the_gas_temperature(kind, p_in):
    m, val = _solve(kind, "adiabatic", p_in)
    assert val("T_wall_0") == pytest.approx(_mean(val, "T"), abs=1e-3)
    assert val("q_inflow_0") == pytest.approx(0.0, abs=1e-6)
    # every unknown is determined by some equation
    J = m._lambdified_jac_values(np.asarray(m.values, float))
    top = np.zeros(m.n_v)
    np.maximum.at(top, np.asarray(m._jac_sparse_cols), np.abs(np.asarray(J).ravel()))
    assert top.min() > 0.0
