"""Parts of air ducts: a fan that moves a given flow, and a junction that merges streams."""

from __future__ import annotations

from typing import Annotated

import sympy as sp

from ...medium import CoolPropMedium
from ...model import Model, Parameter, Variable
from ...paramspec import ParamSpec, merged_param_specs
from ..control.control_components import RealSignal
from .ports import FluidPort_phm

__all__ = ["Fan", "Merger"]


class Fan(Model):
    """Fan or blower that moves a given mass flow, whatever pressure rise that takes.

    ``inlet`` / ``outlet`` (gas); signal out ``P_el``: electric power, the pressure rise times the
    volume flow over ``efficiency``.  All of it warms the gas (motor in the stream).  With
    ``m_control`` the flow comes from the signal ``m_set`` [kg/s]; 0 is a closed line.

    For small pressure rises: the gas counts as incompressible on its way through.  There is no fan
    curve, so do not put two in a row."""

    UI_ICON = "fan.svg"
    UI_RIGHT_PORTS = ("outlet", "P_el")
    UI_PORT_HINTS = {"m_set": "mass flow to move [kg/s]", "P_el": "electric power [W]"}

    def __init__(
        self,
        medium: CoolPropMedium,
        m_flow: Annotated[float, ParamSpec("Mass flow.", unit="kg/s", ui_label=True,
                         relevant_when={"m_control": False})] = 0.1,
        m_control: Annotated[bool, ParamSpec("Take the mass flow from the signal port m_set.",
                            structural=True)] = False,
        efficiency: Annotated[float, ParamSpec("Share of the electric power that moves the "
                             "gas.", unit="1")] = 0.5,
        p_init: Annotated[float, ParamSpec("Pressure to start the calculation from.",
                         unit="Pa")] = 101325.0,
        T_init: Annotated[float, ParamSpec("Temperature to start the calculation from.",
                         unit="K")] = 293.15,
    ):
        if not 0 < efficiency <= 1:
            raise ValueError("Fan: efficiency must be above 0 and at most 1")
        self.medium = medium
        self.m_flow, self.efficiency = m_flow, efficiency
        self.m_control = bool(m_control)
        self.p_init, self.T_init = p_init, T_init
        self._h0 = float(medium.eval_h_pT(p_init, T_init))
        super().__init__()

    def declare_components(self):
        spec = merged_param_specs(type(self))
        if self.m_control:
            self.add_component("m_flow", Variable(self.m_flow, "kg/s"))
            self.add_port("m_set", RealSignal.as_input(self, self["m_flow"], name="m_set"))
        else:
            self.add_component("m_flow", Parameter(self.m_flow, **spec["m_flow"].param_kwargs()))
        self.add_component("efficiency", Parameter(self.efficiency,
                                                   **spec["efficiency"].param_kwargs()))
        for s, port, m in (("in", "inlet", self.m_flow), ("out", "outlet", -self.m_flow)):
            for c, value, unit in (("p", self.p_init, "Pa"), ("h", self._h0, "J/kg"),
                                   ("m_dot", m, "kg/s")):
                self.add_component(f"{c}_{s}", Variable(value, unit))
            self.add_port(port, FluidPort_phm(
                self, channels={c: self[f"{c}_{s}"] for c in ("p", "h", "m_dot")},
                flow_orientation="in", medium=self.medium))
        self.add_component("P_el", Variable(0.0, "W"))
        self.add_port("P_el", RealSignal.as_output(self, self["P_el"], name="P_el"))

    def declare_equations(self):
        v = lambda name: self[name].symbol
        # work per kg; a line that pushes by itself gives nothing back
        work = sp.Max(v("p_out") - v("p_in"), 0) / (
            self.medium.rho_ph(v("p_in"), v("h_in")) * v("efficiency"))
        return [v("m_dot_in") - v("m_flow"), v("m_dot_out") + v("m_flow"),
                v("h_out") - v("h_in") - work, v("P_el") - v("m_flow") * work]


class Merger(Model):
    """Merges several streams into one: the counterpart of `Splitter`.

    No pressure drop and no volume.  The gas leaves through ``outlet`` with the mixed enthalpy of
    the inflows; with no flow at all, the mean of the inlets.  The flow direction is fixed: for flows that reverse use `MixingJunction`."""

    UI_ICON = "merger.svg"

    def __init__(
        self,
        medium: CoolPropMedium,
        K: Annotated[int, ParamSpec("Number of inlets.", unit="1", structural=True)] = 2,
        p_init: Annotated[float, ParamSpec("Pressure to start the calculation from.",
                         unit="Pa")] = 101325.0,
        T_init: Annotated[float, ParamSpec("Temperature to start the calculation from.",
                         unit="K")] = 293.15,
    ):
        self.medium, self.K = medium, int(K)
        if self.K < 1:
            raise ValueError("Merger: K must be at least 1")
        self.p_init, self.T_init = p_init, T_init
        self._h0 = float(medium.eval_h_pT(p_init, T_init))
        super().__init__()

    def declare_components(self):
        for port in (*(f"inlet_{k}" for k in range(self.K)), "outlet"):
            for c, value, unit in (("p", self.p_init, "Pa"), ("h", self._h0, "J/kg"),
                                   ("m_dot", 0.0, "kg/s")):
                self.add_component(f"{c}_{port}", Variable(value, unit))
            self.add_port(port, FluidPort_phm(
                self, channels={c: self[f"{c}_{port}"] for c in ("p", "h", "m_dot")},
                flow_orientation="in", medium=self.medium))

    def declare_equations(self):
        v = lambda name: self[name].symbol
        eqs, total, carried, into = [], v("m_dot_outlet"), 0, 0
        for k in range(self.K):
            m = v(f"m_dot_inlet_{k}")
            flow = (m + sp.sqrt(m ** 2 + 1e-12)) / 2          # max(m, 0), never quite 0
            eqs.append(v(f"p_inlet_{k}") - v("p_outlet"))
            total, into = total + m, into + flow
            carried += flow * v(f"h_inlet_{k}")
        return [*eqs, total, v("h_outlet") - carried / into]
