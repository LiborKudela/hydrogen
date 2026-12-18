"""Fluid-flow components of the `thermofluid` library, built on `hydrogen.model`.

Components: AmbientInlet, AmbientOutlet, TwoPortSegment, AdiabaticPump,
PressureOutlet, Splitter, PressureSource, MassSource, PressureVessel,
MixingJunction, LoopBuffer, StraightPipe, SegmentedChannel, valves
(ThrottleValve, liquid or gas Kv law) and LocalResistance (a
correlation-driven local / minor pressure loss).

The typed connectors (`FluidPort_phm`, `ThermalPort_TQ`, `PermeationPort_pN`)
live in the sibling `ports` module; the leaky `TwoPortSegment` exposes a heat
port and a permeation leak port, so they are shared across this package.
"""

from __future__ import annotations

import re
import warnings
from typing import Annotated, Callable

import numpy as np
import sympy as sp

from ...medium import CoolPropMedium
from ...model import DifferentialVariable, Model, Parameter, ParameterExpression, Variable
from ...numerics import G_const, smooth_max, smooth_min
from ...paramspec import ParamSpec, merged_param_specs
from ...shaped import CellTemplate
from ..control.control_components import RealSignal
from .local_loss import LocalLossModel, LossFlowState
from .ports import FluidPort_phm, PermeationPort_pN, ThermalPort_TQ

import math as _math


def _heat_term(q, q_inflow):
    """The wall heat flow a dynamic-level energy balance uses: the
    ``q_inflow`` unknown (closed by its own row ``q_inflow - q = 0``), so the
    heat-transfer correlation (Churchill + Gnielinski) is evaluated once per
    cell instead of again inside the energy balance; an identically zero
    ``q`` (adiabatic) stays 0.

    The static levels keep ``q`` inline: their energy balance divides it by
    the (regularised) mass flow, and near zero flow the lag of a lifted
    ``q_inflow`` between Newton iterates is amplified by ``1/m_dot`` (the
    static long pipe at the end of its valve ramp stops converging)."""
    if sp.sympify(q).is_zero:
        return q
    return q_inflow


class _SymLib:
    """sympy math namespace for the axial-dispersion closure (symbolic residual)."""
    Abs = staticmethod(sp.Abs)
    sqrt = staticmethod(sp.sqrt)
    log = staticmethod(sp.log)
    Max = staticmethod(sp.Max)
    Min = staticmethod(sp.Min)


class _NumLib:
    """Plain-float math namespace mirroring `_SymLib` for the run-time check."""
    Abs = staticmethod(abs)
    sqrt = staticmethod(_math.sqrt)
    log = staticmethod(_math.log)
    Max = staticmethod(max)
    Min = staticmethod(min)


class _ArrLib:
    """Array math namespace mirroring `_SymLib` (the run-time Peclet check
    over all faces at once)."""
    Abs = staticmethod(np.abs)
    sqrt = staticmethod(np.sqrt)
    log = staticmethod(np.log)
    Max = staticmethod(np.maximum)
    Min = staticmethod(np.minimum)


def _reference_cp(medium, p=101325.0, T=293.15):
    """Reference isobaric heat capacity cp = (dh/dT)_p [J/(kg*K)] at a standard
    state, used as a *constant* in the Nusselt correlation's Prandtl number and
    the axial-diffusion term.  A fixed cp is adequate for these (it keeps the
    residual free of the medium's T_ph 2nd derivatives) and is robust: the
    analytic partial is tried first, with a central finite difference of
    ``h(p, T)`` as a fallback so the value is never missing."""
    try:
        cp = float(medium.eval_dh_pT_dT(p, T))
        if np.isfinite(cp) and cp > 0.0:
            return cp
    except Exception:
        pass
    try:
        dT = 0.5
        cp = (float(medium.eval_h_pT(p, T + dT))
              - float(medium.eval_h_pT(p, T - dT))) / (2.0 * dT)
        if np.isfinite(cp) and cp > 0.0:
            return cp
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Shared parameter metadata reused across several flow components (single
# source of truth consumed by both `declare_components` and the catalog).
# ---------------------------------------------------------------------------
_SPEC_MULTIPHASE = ParamSpec(
    "Thermodynamic-property mode: 'single' (single-phase, faster) or 'HEM' "
    "(homogeneous equilibrium, handles boiling / flashing).",
    choices=("single", "HEM"), structural=True)
_SPEC_HEAT_PORT = ParamSpec(
    "If true, expose a thermal `wall` port for conjugate heat transfer; if "
    "false the segment is adiabatic (q = 0).", structural=True)
_SPEC_LEAKY = ParamSpec(
    "If true, expose a permeation `leak` port whose mass-flow is subtracted "
    "from the continuity balance; if false the wall is sealed.", structural=True)
_SPEC_Z_IN = ParamSpec("Elevation of the inlet face (gravity head).",
                       unit="m", default=0.0, structural=True)
_SPEC_Z_OUT = ParamSpec("Elevation of the outlet face (gravity head).",
                        unit="m", default=0.0, structural=True)
_SPEC_EPSILON = ParamSpec("Absolute wall roughness (friction).", unit="m",
                          default=1e-6)
_SPEC_L = ParamSpec("Flow length.", unit="m", default=1.0, structural=True)
# A single segment turns z_in / z_out / L straight into live Parameters (no
# Python-level use of the values), so for it they are NOT structural: a value
# edit needs no rebuild.  Their sharing pattern (which of them are the same
# Parameter) still keys the equation cache -- see
# `TwoPortSegment._cache_key_params`.  The pipe assemblies keep the structural
# specs above: they derive per-segment values from these floats at build time.
_SPEC_SEG_Z_IN = ParamSpec("Elevation of the inlet face (gravity head).",
                           unit="m", default=0.0)
_SPEC_SEG_Z_OUT = ParamSpec("Elevation of the outlet face (gravity head).",
                            unit="m", default=0.0)
_SPEC_SEG_L = ParamSpec("Flow length.", unit="m", default=1.0)
_SPEC_COUNT = ParamSpec(
    "Number of identical parallel segments this one component represents "
    "(multiplicity >= 1).  A live Parameter (NOT structural): retuning it "
    "scales the extensive flow / heat / leak by the new multiplicity without "
    "re-instantiating the model.", unit="1", default=1.0)


class AmbientInlet(Model):
    """Mass-flow-imposed inlet matched to ambient (p, T) conditions.

    Holds the ambient pressure and temperature as parameters/variables, computes the
    corresponding enthalpy and entropy via the medium's property functions, and emits
    isentropic + energy + continuity equations to determine `(p_out, h_out, m_dot_out)`.

    Port (matches the (p, h, m_dot) convention used everywhere in this package):
        p_out, h_out, m_dot_out   - drives the downstream component

    The component's internal `D` (port diameter) sets the throat area used for the
    kinetic-energy correction in the isentropic energy balance.  Mass flow is set
    by the `m_flow` parameter and propagates through `m_dot_out`.
    """

    UI_ICON = "ambient_inlet.svg"

    def __init__(
        self,
        medium: CoolPropMedium,
        p_ambient: Annotated[float, ParamSpec("Ambient (reservoir) pressure.",
                            unit="Pa")] = 101325,
        T_ambient: Annotated[float, ParamSpec("Ambient (reservoir) "
                            "temperature.", unit="K")] = 293.15,
        m_flow: Annotated[float, ParamSpec("Imposed mass flow rate delivered "
                         "to the outlet.", unit="kg/s")] = 0.1,
        D: Annotated[float, ParamSpec("Port (throat) diameter setting the "
                    "kinetic-energy correction area.", unit="m")] = 0.07,
    ):
        self.medium = medium
        self.p_ambient = p_ambient
        self.T_ambient = T_ambient
        self.m_flow = m_flow
        self.D = D
        super().__init__()

    def declare_components(self):
        # Constructor-arg Parameters pull their unit/description from this
        # class's ParamSpec (authored once in the __init__ annotation);
        # computed Parameters/Variables below keep their explicit unit.
        spec = merged_param_specs(type(self))
        self.add_component('p_ambient', Parameter(self.p_ambient, **spec['p_ambient'].param_kwargs()))
        self.add_component('T_ambient', Variable(self.T_ambient, "K"))
        self.add_component('T_ambient_set', Parameter(self.T_ambient, **spec['T_ambient'].param_kwargs()))
        self.add_component('h_ambient', Parameter(self.medium.h_pT(self['p_ambient'].value, self['T_ambient'].value), "J/kg"))
        self.add_component('s_ambient', Parameter(self.medium.s_ph(self['p_ambient'].value, self['h_ambient'].value), "J/kg/K"))
        self.add_component('m_flow', Parameter(self.m_flow, **spec['m_flow'].param_kwargs()))
        self.add_component('D', Parameter(self.D, **spec['D'].param_kwargs()))
        self.add_component('p_out', Variable(self.p_ambient * 0.99, "Pa"))
        self.add_component('h_out', Variable(self.medium.h_pT(self.p_ambient, self.T_ambient) * 0.99, "J/kg"))
        self.add_component('m_dot_out', Variable(self.m_flow, "kg/s"))
        self.add_component('w_out', Variable(0.2, "m/s"))
        self.add_port('outlet', FluidPort_phm(
            self,
            channels={'p': self['p_out'], 'h': self['h_out'], 'm_dot': self['m_dot_out']},
            flow_orientation='in',
            medium=self.medium,
        ))

    def declare_equations(self):
        A = np.pi * self['D'].symbol ** 2 / 4
        
        # Continuity (mass-flow imposed):
        eq1 = self['m_flow'].symbol + self['m_dot_out'].symbol

        rho_out = self.medium.rho_ph(self['p_out'].symbol, self['h_out'].symbol)
        eq_w = self['m_dot_out'].symbol + rho_out * self['w_out'].symbol * A

        h_in = self['h_ambient'].symbol
        s_in = self['s_ambient'].symbol
        s_out = self.medium.s_ph(self['p_out'].symbol, self['h_out'].symbol)
        eq2 = s_in - s_out
        eq3 = h_in - (self['h_out'].symbol + self['w_out'].symbol ** 2 / 2)
        eq4 = self['T_ambient'].symbol - self['T_ambient_set'].symbol

        return [eq1, eq_w, eq2, eq3, eq4]


class TemperatureInlet(Model):
    """Mass-flow inlet whose enthalpy tracks a commanded *temperature* signal.

    Imposes the mass flow `m_flow` (continuity) and sets the boundary enthalpy
    from a temperature driven through a `RealSignal` INPUT port ``T_set`` -- wire
    it to a `control.CsvTable` (or any signal block) to replay a measured /
    prescribed inlet-temperature history::

        CsvTable(water_inlet) --y--> T_set [TemperatureInlet] --outlet--> pipe

    The enthalpy closure is ``h_out = medium.h_pT(p_out, T_set)`` evaluated at
    the *local* boundary pressure, which the downstream network determines (so
    terminate the line with a `PressureOutlet` to fix the pressure level).  It
    is the live-temperature dual of `AmbientInlet`: that one bakes a fixed
    enthalpy and pins the pressure isentropically; this one imposes mass flow +
    a time-varying enthalpy and lets pressure float.  The kinetic-energy
    correction is dropped (negligible for liquids / low-Mach flows).

    Ports:
        outlet (p, h, m_dot)  - drives the downstream component
        T_set  (signal in)    - commanded inlet temperature [K]
    """

    UI_ICON = "temperature_inlet.svg"

    def __init__(
        self,
        medium: CoolPropMedium,
        m_flow: Annotated[float, ParamSpec("Imposed mass flow rate delivered "
                         "to the outlet.", unit="kg/s")] = 0.1,
        p_init: Annotated[float, ParamSpec("Initial boundary-pressure guess "
                         "(the level is set downstream).", unit="Pa")]
                = 101325.0,
        T_init: Annotated[float, ParamSpec("Initial temperature: seeds the "
                         "enthalpy guess and the `T_set` signal.", unit="K")]
                = 293.15,
    ):
        self.medium = medium
        self.m_flow = m_flow
        self.p_init = p_init
        self.T_init = T_init
        self._h_init = float(medium.eval_h_pT(p_init, T_init))
        super().__init__()

    def declare_components(self):
        spec = merged_param_specs(type(self))
        self.add_component('m_flow', Parameter(self.m_flow, **spec['m_flow'].param_kwargs()))
        # Commanded inlet temperature: an algebraic Variable closed by the
        # `T_set` signal input (require_connection -> an unwired port is flagged).
        self.add_component('T_set', Variable(self.T_init, "K"))
        self.add_component('p_out', Variable(self.p_init, "Pa"))
        self.add_component('h_out', Variable(self._h_init, "J/kg"))
        self.add_component('m_dot_out', Variable(0.0, "kg/s"))
        self.add_port('T_set', RealSignal.as_input(
            self, self['T_set'], name='T_set'))
        self.add_port('outlet', FluidPort_phm(
            self,
            channels={'p': self['p_out'], 'h': self['h_out'], 'm_dot': self['m_dot_out']},
            flow_orientation='in',
            medium=self.medium,
        ))

    def declare_equations(self):
        # Continuity (mass flow imposed); "flow into me" => m_dot_out = -m_flow.
        eq_cont = self['m_flow'].symbol + self['m_dot_out'].symbol
        # Enthalpy from the commanded temperature at the local boundary pressure.
        eq_h = self['h_out'].symbol - self.medium.h_pT(
            self['p_out'].symbol, self['T_set'].symbol)
        return [eq_cont, eq_h]


class AmbientOutlet(Model):
    """Outlet to ambient pressure (and matched isentropic conditions).

    Same equations as `AmbientInlet` minus the `T_ambient` constraint.
    """

    UI_ICON = "ambient_outlet.svg"

    def __init__(
        self,
        medium: CoolPropMedium,
        p_ambient: Annotated[float, ParamSpec("Ambient (reservoir) pressure.",
                            unit="Pa")] = 101325,
        T_ambient: Annotated[float, ParamSpec("Ambient (reservoir) "
                            "temperature.", unit="K")] = 293.15,
        m_flow: Annotated[float, ParamSpec("Imposed mass flow rate drawn from "
                         "the inlet.", unit="kg/s")] = 0.1,
        D: Annotated[float, ParamSpec("Port (throat) diameter setting the "
                    "kinetic-energy correction area.", unit="m")] = 0.07,
    ):
        self.medium = medium
        self.p_ambient = p_ambient
        self.T_ambient = T_ambient
        self.m_flow = m_flow
        self.D = D
        super().__init__()

    def declare_components(self):
        spec = merged_param_specs(type(self))
        self.add_component('p_ambient', Parameter(self.p_ambient, **spec['p_ambient'].param_kwargs()))
        self.add_component('T_ambient', Parameter(self.T_ambient, **spec['T_ambient'].param_kwargs()))
        self.add_component('h_ambient', Parameter(self.medium.h_pT(self['p_ambient'].value, self['T_ambient'].value), "J/kg"))
        self.add_component('s_ambient', Parameter(self.medium.s_ph(self['p_ambient'].value, self['h_ambient'].value), "J/kg/K"))
        self.add_component('m_flow', Parameter(self.m_flow, **spec['m_flow'].param_kwargs()))
        self.add_component('D', Parameter(self.D, **spec['D'].param_kwargs()))
        self.add_component('p_out', Variable(self.p_ambient * 0.99, "Pa"))
        self.add_component('h_out', Variable(self.medium.h_pT(self.p_ambient, self.T_ambient) * 0.99, "J/kg"))
        self.add_component('m_dot_out', Variable(self.m_flow, "kg/s"))
        self.add_component('w_out', Variable(0.2, "m/s"))
        self.add_port('outlet', FluidPort_phm(
            self,
            channels={'p': self['p_out'], 'h': self['h_out'], 'm_dot': self['m_dot_out']},
            flow_orientation='in',
            medium=self.medium,
        ))

    def declare_equations(self):
        A = np.pi * self['D'].symbol ** 2 / 4
        eq1 = self['m_flow'].symbol + self['m_dot_out'].symbol

        rho_out = self.medium.rho_ph(self['p_out'].symbol, self['h_out'].symbol)
        eq_w = self['m_dot_out'].symbol + rho_out * self['w_out'].symbol * A

        h_in = self['h_ambient'].symbol
        s_in = self['s_ambient'].symbol
        s_out = self.medium.s_ph(self['p_out'].symbol, self['h_out'].symbol)
        eq2 = s_in - s_out
        eq3 = h_in - (self['h_out'].symbol + self['w_out'].symbol ** 2 / 2)

        return [eq1, eq_w, eq2, eq3]


class ClosedEnd(Model):
    """Dead-end / capped boundary: zero mass flow, pressure & enthalpy free.

    Terminates a duct with a solid cap.  Imposes only `m_dot = 0` at the
    boundary plane and lets the upstream component's momentum / energy balance
    determine `(p, h)` there.  Use it to seal one end of a pressurised line so
    the only mass leaving is whatever exits through other ports.

    Port (the standard `(p, h, m_dot)` triple):
        p_in, h_in, m_dot_in    - the capped face (m_dot pinned to zero)
    """

    UI_ICON = "closed_end.svg"

    def __init__(
        self,
        medium: CoolPropMedium,
        p_init: Annotated[float, ParamSpec("Initial pressure guess at the "
                         "capped face.", unit="Pa")] = 101325.0,
        T_init: Annotated[float, ParamSpec("Initial temperature guess at the "
                         "capped face.", unit="K")] = 293.15,
    ):
        self.medium = medium
        self.p_init = p_init
        self.T_init = T_init
        self._h_init = float(medium.eval_h_pT(p_init, T_init))
        super().__init__()

    def declare_components(self):
        self.add_component('p_in', Variable(self.p_init, "Pa"))
        self.add_component('h_in', Variable(self._h_init, "J/kg"))
        self.add_component('m_dot_in', Variable(0.0, "kg/s"))
        self.add_port('inlet', FluidPort_phm(
            self,
            channels={'p': self['p_in'], 'h': self['h_in'], 'm_dot': self['m_dot_in']},
            flow_orientation='in',
            medium=self.medium,
        ))

    def declare_equations(self):
        return [self['m_dot_in'].symbol] # m_dot_in = 0


def _dynamic_pressure(rho, w, mu, Dh):
    """Signed dynamic pressure ``rho*|w|*w/2`` that a friction factor taken at
    ``Re = rho*|w|*Dh/mu + 1`` belongs to.

    The + 1 keeps ``f = 64/Re`` finite at rest.  With the same ``Re`` here the
    two cancel and the laminar drop ``32*mu*L*w/Dh**2`` is exact at any ``w``.
    With the plain ``rho*|w|*w/2`` the drop fell off as ``w**2`` below
    ``Re = 1``: no slope at rest, so the flow in a pipe behind a shut valve was
    left to the rounding of the pressures.  (Turbulent: changes by 1/Re.)
    ``mu=None`` (a friction factor that does not depend on Re): the plain one.
    """
    creep = 0 if mu is None else mu / Dh
    return (rho * abs(w) + creep) * w / 2


class TwoPortSegment(Model):
    """One discrete control volume of a duct with continuity, momentum, and energy.

    Port convention (the standard `(p, h, m_dot)` triple used everywhere):
        p_in,  h_in,  m_dot_in     - upstream face
        p_out, h_out, m_dot_out    - downstream face

    Sign convention -- Modelica "flow into me":
        Every face's `m_dot` is positive when fluid ENTERS the component
        through that face.  Forward axial flow (in-face -> out-face) is
        therefore reported as `m_dot_in > 0`, `m_dot_out < 0`, and the
        continuity equation `m_dot_in + m_dot_out == 0` holds (Kirchhoff
        on the control volume).  The unsigned "axial flow rate" used
        internally by momentum / energy terms is recovered as
        `m_dot_axial = m_dot_in = -m_dot_out`.
    Two **internal** algebraic Variables `w_in` / `w_out` carry the face
    velocities so the friction, momentum, kinetic-energy, and heat-transfer
    expressions can reference them as leaf SymPy symbols (lean lambdified
    code).  The link between them is a pair of closures
    `m_dot = rho * w * A` per face.

    `f_factor_func(Re, epsilon, Dh)` returns the friction factor symbolically.

    `q_inflow_func(w, p, h, rho, T, mu, k, fr, T_wall, Dh, area)` returns the
    heat input rate.

    Each of the seven geometry slots (`A_in`, `A_out`, `P_in`, `P_out`, `z_in`,
    `z_out`, `L`) may be passed either as a plain Python scalar OR as an
    existing `Parameter` instance owned by a parent `Model`.

    Face thermodynamic properties (`T`, `rho`, `mu`, `k` at the in/out faces)
    are exposed as explicit algebraic Variables with closure equations
    `rho_in - rho_ph(p_in, h_in) == 0` (etc.).

    There are three orthogonal (not affecting each other) interface toggles:
    Switching these toggles invalidates the cached template equations.
    `multiphase`:
       - `single`: single-phase (rho, mu, k are functions of p and h).
          Deals faster with single-phase flow. Does not handle boiling or flashing well.

      - 'HEM': homogeneous equilibrium model (rho, mu, k are functions of p, h, and quality).
        Handles boiling and flashing well. Leans on the line serach of Newton
        solver to get the fast and reliable marching within dome region.
     
    `heat_port`:
        - `True`: a `wall` `ThermalPort_TQ` is exposed, and the wall-temperature
          is closed by the connected boundary which must be connected otherwize the system
          is underdetermined and singular.
        - `False`: adiabatic (T_wall = T_avg, q = 0).
           The `ThermalPort_TQ` is removed and the segment is adiabatic.
    `leaky`:
        - `True`: a permeation `leak` port is exposed, and the leak mass-flow
          is subtracted from continuity.
        - `False`: the permeation `leak` port is removed and the segment is not leaky.
    """

    UI_ICON = "two_port_segment.svg"

    #: Allowed values for the `multiphase` flag.
    _MULTIPHASE_MODES = ("single", "HEM")

    #: Arguments that may be passed as shared Parameters: only WHICH of them
    #: are the same Parameter can change the equations (e.g. ``z_out - z_in``
    #: cancels when both are one Parameter), so the equation cache keys on that
    #: sharing pattern -- never on their values.
    _cache_key_params = ("z_in", "z_out", "L", "A_in", "A_out", "P_in", "P_out")

    def __init__(
        self,
        medium: CoolPropMedium,
        A_in: Annotated[float, ParamSpec("Inlet-face flow area.", unit="m^2",
                       default=1e-3)],
        A_out: Annotated[float, ParamSpec("Outlet-face flow area.", unit="m^2",
                        default=1e-3)],
        P_in: Annotated[float, ParamSpec("Inlet-face wetted perimeter "
                       "(hydraulic diameter).", unit="m", default=0.1)],
        P_out: Annotated[float, ParamSpec("Outlet-face wetted perimeter "
                        "(hydraulic diameter).", unit="m", default=0.1)],
        z_in: Annotated[float, _SPEC_SEG_Z_IN],
        z_out: Annotated[float, _SPEC_SEG_Z_OUT],
        L: Annotated[float, _SPEC_SEG_L],
        epsilon: Annotated[float, _SPEC_EPSILON],
        f_factor_func: Annotated[Callable, ParamSpec(
            "Callable f(Re, epsilon, Dh) returning the Darcy friction factor "
            "symbolically.")],
        q_inflow_func: Annotated[Callable, ParamSpec(
            "Callable returning the radial heat input rate symbolically.")],
        multiphase: Annotated[str, _SPEC_MULTIPHASE] = "single",
        heat_port: Annotated[bool, _SPEC_HEAT_PORT] = False,
        leaky: Annotated[bool, _SPEC_LEAKY] = False,
        count: Annotated[float, _SPEC_COUNT] = 1.0,
    ):
        self.medium = medium
        if multiphase not in self._MULTIPHASE_MODES:
            raise ValueError(
                f"multiphase must be one of {self._MULTIPHASE_MODES}, got {multiphase!r}")
        self.multiphase = multiphase
        self.heat_port = bool(heat_port)  # adds radial heat transfer term
        self.leaky = bool(leaky)          # adds radial permeation mass-flow term
        # Multiplicity: this one segment stands in for `count` identical parallel
        # segments.  A live `Parameter` (not baked into `A`/`P`) so the parallel
        # multiplicity can be retuned without re-instantiating: its symbol scales
        # the EXTENSIVE terms only -- the `m_dot = rho*A*w` face closures and the
        # convective contact area -- leaving every intensive quantity (velocity,
        # Re, friction, specific enthalpy, hydraulic diameter) unchanged.
        self.count = count
        self.A_in = A_in
        self.A_out = A_out
        self.P_in = P_in
        self.P_out = P_out
        self.z_in = z_in
        self.z_out = z_out
        self.L = L
        self.epsilon = epsilon
        self.f_factor_func = f_factor_func
        self.q_inflow_func = q_inflow_func
        h_std = float(medium.eval_h_pT(101325.0, 293.15))
        self._h_std = h_std
        self._rho_std = float(medium.eval_rho_ph(101325.0, h_std))
        self._mu_std = float(medium.eval_mu_ph(101325.0, h_std))
        self._k_std = float(medium.eval_k_ph(101325.0, h_std))
        # Reference isobaric heat capacity used as a constant in the Nusselt
        # correlation's Prandtl number (see `_reference_cp`).
        self._cp_std = _reference_cp(medium)
        super().__init__()

    def declare_components(self):
        spec = merged_param_specs(type(self))
        self.add_component('p_in', Variable(101325, "Pa"))
        self.add_component('h_in', Variable(self._h_std, "J/kg"))
        self.add_component('m_dot_in', Variable(0.0, "kg/s"))
        self.add_component('w_in', Variable(0.1, "m/s"))
        self.add_component('p_out', Variable(101325, "Pa"))
        self.add_component('h_out', Variable(self._h_std, "J/kg"))
        self.add_component('m_dot_out', Variable(0.0, "kg/s"))
        self.add_component('w_out', Variable(0.1, "m/s"))
        self.add_component('T_in',   Variable(293.15, "K", min=0.0))
        self.add_component('T_out',  Variable(293.15, "K", min=0.0))
        self.add_component('rho_in', Variable(self._rho_std, "kg/m^3", min=0.0))
        self.add_component('rho_out',Variable(self._rho_std, "kg/m^3", min=0.0))
        self.add_component('mu_in',  Variable(self._mu_std, "Pa*s", min=0.0))
        self.add_component('mu_out', Variable(self._mu_std, "Pa*s", min=0.0))
        self.add_component('k_in',   Variable(self._k_std, "W/m/K", min=0.0))
        self.add_component('k_out',  Variable(self._k_std, "W/m/K", min=0.0))
        self.add_component('count', Parameter(self.count, **spec['count'].param_kwargs()))
        self.add_component('A_in', Parameter(self.A_in, **spec['A_in'].param_kwargs()))
        self.add_component('A_out', Parameter(self.A_out, **spec['A_out'].param_kwargs()))
        self.add_component('P_in', Parameter(self.P_in, **spec['P_in'].param_kwargs()))
        self.add_component('P_out', Parameter(self.P_out, **spec['P_out'].param_kwargs()))
        self.add_component('z_in', Parameter(self.z_in, **spec['z_in'].param_kwargs()))
        self.add_component('z_out', Parameter(self.z_out, **spec['z_out'].param_kwargs()))
        self.add_component('L', Parameter(self.L, **spec['L'].param_kwargs()))
        self.add_component('T_wall', Variable(293.15, "K"))
        self.add_component('q_inflow', Variable(0.0, "W"))

        if self.heat_port: # expose port for radial heat transfer
            self.add_port('wall', ThermalPort_TQ(
                self,
                channels={'T': self['T_wall'], 'Q_dot': self['q_inflow']},
                flow_orientation='in',
                require_connection=True,
            ))

        if self.leaky: # expose port for radial leak (e.g. permeation) mass-flow
            self.add_component('m_dot_leak', Variable(0.0, "kg/s"))
            self.add_port('leak', PermeationPort_pN(
                self,
                channels={'p_partial': self['p_in'], 'm_dot_leak': self['m_dot_leak']},
                flow_orientation='in',
                require_connection=True,
            ))
        
        # Always expose both inlet and outlet ports.
        self.add_port('inlet', FluidPort_phm(
            self,
            channels={'p': self['p_in'], 'h': self['h_in'], 'm_dot': self['m_dot_in']},
            flow_orientation='in',
            medium=self.medium,
        ))
        self.add_port('outlet', FluidPort_phm(
            self,
            channels={'p': self['p_out'], 'h': self['h_out'], 'm_dot': self['m_dot_out']},
            flow_orientation='in',
            medium=self.medium,
        ))

    def _property_funcs(self):
        """Return the `(T_ph, rho_ph, mu_ph, k_ph)` property callables for this
        segment's `multiphase` mode.

        * ``"single"`` -> the medium's plain CoolProp `(p, h)` properties.
        * ``"HEM"``    -> the smooth homogeneous-equilibrium variants
          (`*_ph_hem`): same values, but with smoothed, consistent partials so
          the Jacobian stays well-conditioned through the saturation dome.
        """
        m = self.medium
        if self.multiphase == "HEM":
            try:
                return m.T_ph_hem, m.rho_ph_hem, m.mu_ph_hem, m.k_ph_hem
            except AttributeError as exc:
                raise AttributeError(
                    f"multiphase='HEM' requires a medium exposing *_ph_hem "
                    f"property functions (e.g. CoolPropMedium); {type(m).__name__} "
                    f"does not."
                ) from exc
        return m.T_ph, m.rho_ph, m.mu_ph, m.k_ph

    def declare_equations(self):
        
        # convenience local references for writing the equations:
        T_in    = self['T_in'].symbol
        T_out   = self['T_out'].symbol
        rho_in  = self['rho_in'].symbol
        rho_out = self['rho_out'].symbol
        mu_in   = self['mu_in'].symbol
        mu_out  = self['mu_out'].symbol
        k_in    = self['k_in'].symbol
        k_out   = self['k_out'].symbol
        w_in = self['w_in'].symbol
        w_out = self['w_out'].symbol
        m_dot_in = self['m_dot_in'].symbol
        m_dot_out = self['m_dot_out'].symbol

        # useful expressions for the equations:
        p_avg = (self['p_in'].symbol + self['p_out'].symbol) / 2
        h_avg = (self['h_in'].symbol + self['h_out'].symbol) / 2
        T_avg = (T_in + T_out) / 2
        mu_avg = (mu_in + mu_out) / 2
        rho_avg = (rho_in + rho_out) / 2
        k_avg = (k_in + k_out) / 2
        w_avg = (w_in + w_out) / 2
        A_avg = (self['A_in'].symbol + self['A_out'].symbol) / 2
        m_dot_avg = (m_dot_in - m_dot_out) / 2
        P_avg = (self['P_in'].symbol + self['P_out'].symbol) / 2
        Dh_in = 4 * self['A_in'].symbol / self['P_in'].symbol
        Dh_out = 4 * self['A_out'].symbol / self['P_out'].symbol
        Dh_avg = (Dh_in + Dh_out) / 2
        Re_avg = rho_avg * abs(w_avg) * Dh_avg / mu_avg + 1

        # Mass-flow continuity.
        eq_continuity = m_dot_in + m_dot_out
        if self.leaky:
            eq_continuity = eq_continuity + self['m_dot_leak'].symbol

        # `count` parallel segments: the SAME per-segment velocity `w` flows
        # through `count` times the single-segment area, so the EXTENSIVE mass
        # flow scales by `count` while `w` (and hence Re, friction, Dh) stays
        # the per-pipe intensive value.  Scaling the face closures here (rather
        # than baking `count` into `A`) keeps `count` a live, re-tunable
        # Parameter.
        count = self['count'].symbol

        # m_dot <-> w closures as equations 
        # adds variables but these vars are used multiple times so it reduces
        # complexity of many expresions -> simulations speeds up.
        eq_w_in = m_dot_in - count * rho_in * self['A_in'].symbol * w_in
        eq_w_out = m_dot_out + count * rho_out * self['A_out'].symbol * w_out

        # Momentum conservation equation.
        # Hook allows to resuse this class to implement different components
        # (e.g. valves, pumps, etc.).
        f_avg = self.f_factor_func(Re_avg, self.epsilon, Dh_avg)
        eq_momentum = self._momentum_eq(
            p_in=self['p_in'].symbol, p_out=self['p_out'].symbol,
            A_in=self['A_in'].symbol, A_out=self['A_out'].symbol, A_avg=A_avg,
            rho_avg=rho_avg, w_in=w_in, w_out=w_out, w_avg=w_avg,
            m_dot_avg=m_dot_avg, f_avg=f_avg, Dh_avg=Dh_avg, mu_avg=mu_avg,
        )

        # Total wall-contact area over the `count` parallel segments, so the
        # radial heat `q` scales by `count` too -- keeping the SPECIFIC heat
        # `q_specific = q / m_dot` (and the energy balance) intensive.
        area_conv = count * P_avg * self['L'].symbol

        #TODO: comment this section.
        q = self.q_inflow_func(
            w_avg, p_avg, h_avg, rho_avg, T_avg, mu_avg, k_avg, 
            f_avg, self['T_wall'].symbol, Dh_avg, area_conv
        )
        
        # regularization to avoid division by zero
        w_eps = 1e-4
        m_eps = 1e-6
        sign_w = w_avg / sp.sqrt(w_avg ** 2 + w_eps ** 2)
        m_dot_reg = sp.sqrt(m_dot_avg ** 2 + m_eps ** 2)
        q_specific = sign_w * q / m_dot_reg

        # energy conservation equation
        eq_energy = self['h_in'].symbol + w_in ** 2 / 2 + q_specific - (self['h_out'].symbol + w_out ** 2 / 2)
        eq_q_diag = self['q_inflow'].symbol - q

        # face property closures 
        # adds variables but removes complexity at runtime -> simulations speeds up
        p_in_sym = self['p_in'].symbol
        p_out_sym = self['p_out'].symbol
        h_in_sym = self['h_in'].symbol
        h_out_sym = self['h_out'].symbol
        T_ph, rho_ph, mu_ph, k_ph = self._property_funcs()
        eq_T_in    = T_in    - T_ph(p_in_sym, h_in_sym)
        eq_rho_in  = rho_in  - rho_ph(p_in_sym, h_in_sym)
        eq_mu_in   = mu_in   - mu_ph(p_in_sym, h_in_sym)
        eq_k_in    = k_in    - k_ph(p_in_sym, h_in_sym)
        eq_T_out   = T_out   - T_ph(p_out_sym, h_out_sym)
        eq_rho_out = rho_out - rho_ph(p_out_sym, h_out_sym)
        eq_mu_out  = mu_out  - mu_ph(p_out_sym, h_out_sym)
        eq_k_out   = k_out   - k_ph(p_out_sym, h_out_sym)

        # base set of equations (conservatoin + closures)
        eqs = [
            eq_continuity, eq_w_in, eq_w_out, eq_momentum, eq_energy, eq_q_diag,
            eq_T_in,  eq_rho_in,  eq_mu_in,  eq_k_in,
            eq_T_out, eq_rho_out, eq_mu_out, eq_k_out,
        ]

        # without heat port the wall temperature equals the mean fluid temperature
        if not self.heat_port:
            T_avg = (self['T_in'].symbol + self['T_out'].symbol) / 2
            eqs.append(self['T_wall'].symbol - T_avg)
        return eqs

    def _momentum_eq(self, *, p_in, p_out, A_in, A_out, A_avg, rho_avg,
                     w_in, w_out, w_avg, m_dot_avg, f_avg, Dh_avg,
                     mu_avg=None):
        """Default momentum residual: distributed duct balance.

        Force balance on the control volume in the axial direction:

            p_in*A_in - p_out*A_out
                - f_avg*(L/Dh)*(rho/2)*|w|*w * A_avg     (Darcy friction)
                - m_dot_avg*(w_out - w_in)               (momentum flux)
                - g*(z_out - z_in)*A_avg*rho             (buoyancy)
            == 0

        Subclasses (e.g. `ThrottleValve`) override this to substitute a different
        pressure/flow relation while reusing every other segment equation.
        """
        delta_P_friction = f_avg * (self['L'].symbol / Dh_avg) * _dynamic_pressure(
            rho_avg, w_avg, mu_avg, Dh_avg)
        momentum_flux = m_dot_avg * (w_out - w_in)
        buoyancy_force = -G_const * (self['z_out'].symbol - self['z_in'].symbol) * A_avg * rho_avg
        return p_in * A_in - p_out * A_out - delta_P_friction * A_avg - momentum_flux + buoyancy_force

class StraightPipe(Model):
    """1D pipe split into `n_segments` equal-length `TwoPortSegment`s with optional heat transfer and hydrogen permeation.

    Uses the Churchill correlation for the friction factor and a smoothed
    Gnielinski / laminar Nusselt blend for the wall heat-transfer coefficient.

    Two orthogonal segment interfaces are exposed via per-segment ports:

      * `heat_port=True` -> a `wall` `ThermalPort_TQ` per segment, collected by
        `segment_wall_ports` (conjugate heat transfer).
      * `leaky=True`     -> a `leak` `PermeationPort_pN` per segment, collected
        by `segment_leak_ports` (hydrogen permeation through the wall).

    The friction factor is the Churchill correlation evaluated on a Reynolds
    number floored away from zero (see `TwoPortSegment`), so a dead-ended /
    stagnant line (Re -> 0) stays well-conditioned regardless of `leaky`.

    A pipe may be heated, leaky, both, or neither.

    `count=N` simulates `N` identical pipes in parallel as one component: every
    segment scales its extensive flow / heat / leak by the shared `count`
    Parameter (keeping the hydraulic diameter, so velocity / Reynolds number /
    friction / per-pipe pressure drop are unchanged), while the total mass flow,
    wall heat, and permeation scale by `N`.  `count` is a LIVE Parameter -- it
    can be retuned (`set_param`) without re-instantiating -- and may be a plain
    scalar or a parent-owned Parameter shared with the matching walls /
    boundaries (see `Pipe`).
    """

    UI_ICON = "straight_pipe.svg"

    def __init__(
        self,
        medium: CoolPropMedium,
        D: Annotated[float, ParamSpec("Pipe bore (inner) diameter.", unit="m",
                    default=0.01, structural=True)],
        L: Annotated[float, ParamSpec("Total pipe length.", unit="m",
                    default=1.0, structural=True)],
        epsilon: Annotated[float, _SPEC_EPSILON],
        z_in: Annotated[float, _SPEC_Z_IN],
        z_out: Annotated[float, _SPEC_Z_OUT],
        n_segments: Annotated[int, ParamSpec("Number of equal-length finite-"
                             "volume segments (>= 1).", unit="1",
                             structural=True)] = 3,
        heat_port: Annotated[bool, ParamSpec("If true, each segment exposes a "
                            "thermal `wall` port for conjugate heat transfer.",
                            structural=True)] = False,
        adiabatic: Annotated[bool | None, ParamSpec("Deprecated legacy flag; "
                            "use `heat_port` instead. None leaves it unset.")]
                   = None,
        multiphase: Annotated[str, _SPEC_MULTIPHASE] = "single",
        leaky: Annotated[bool, ParamSpec("If true, each segment exposes a "
                        "permeation `leak` port.", structural=True)] = False,
        count: Annotated[float, ParamSpec("Number of identical parallel pipes "
                        "this one component represents (multiplicity >= 1); "
                        "scales the flow area and wetted perimeter by N so the "
                        "hydraulic diameter, velocity, friction and per-pipe "
                        "pressure drop are unchanged while the total mass flow / "
                        "heat / leak scale by N -- N pipes for one pipe's "
                        "equations.  A live Parameter: retunable without a "
                        "rebuild.", unit="1", default=1.0)] = 1.0,
    ):
        self.medium = medium
        if multiphase not in TwoPortSegment._MULTIPHASE_MODES:
            raise ValueError(
                f"multiphase must be one of {TwoPortSegment._MULTIPHASE_MODES}, "
                f"got {multiphase!r}")
        if n_segments < 1:
            raise ValueError(f"n_segments must be >= 1, got {n_segments!r}")
        # `count` may be a plain scalar or a parent-owned `Parameter` (the `Pipe`
        # assembly shares ONE `count` symbol across the pipe, its walls and its
        # boundaries); validate against the underlying numeric value.
        count_num = getattr(count, 'value', count)
        if not (count_num >= 1):
            raise ValueError(
                f"StraightPipe: count must be >= 1, got {count!r}")
        # Forwarded verbatim to every segment so the whole pipe shares one
        # thermodynamic-property mode (see `TwoPortSegment.multiphase`).
        self.multiphase = multiphase
        self.D = D
        self.L = L
        self.epsilon = epsilon
        self.z_in = z_in
        self.z_out = z_out
        self.n_segments = n_segments
        # `heat_port` is the single switch for the segment thermal interface:
        #   * False (default): each segment is a plain adiabatic `TwoPortSegment`
        #     (T_wall = T_avg, q = 0); the pipe has no thermal connectivity.
        #   * True: each segment is a heated `TwoPortSegment` exposing a `wall`
        #     `ThermalPort_TQ`; the convective heat is driven by whatever is
        #     wired to those ports (a `CylindricalWall`, a `FixedTemperature`,
        #     ...).  Reproduce the old "convect to a fixed wall temperature"
        #     behaviour by setting heat_port=True and connecting a
        #     `FixedTemperature` to each segment wall port.
        #
        # `adiabatic` is the deprecated legacy flag.  It only ever toggled the
        # heat source against a fixed 293.15 K `T_wall` Parameter, which has
        # been removed; map it onto `heat_port` and warn.
        if adiabatic is not None:
            if adiabatic and heat_port:
                raise ValueError(
                    "StraightPipe: pass either the deprecated `adiabatic=` or the new "
                    "`heat_port=`, not both."
                )
            if not adiabatic:
                warnings.warn(
                    "StraightPipe(adiabatic=False): the legacy fixed-293.15 K wall "
                    "heating has been removed. Use heat_port=True and connect a thermal "
                    "boundary (e.g. FixedTemperature) or a wall to each segment's `wall` "
                    "port to model heat transfer.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            # adiabatic=True simply means "no heat port" == default.
        self.heat_port = heat_port
        # `leaky=True`: every segment exposes a gas-permeation `leak`
        # `PermeationPort_pN` (collected via `segment_leak_ports`), so a parent
        # wires each to its own leaky `CylindricalWall`.  Orthogonal to
        # `heat_port` -- a pipe may be heated, leaky, both, or neither.
        self.leaky = bool(leaky)
        # Multiplicity: this one pipe stands in for `count` identical parallel
        # pipes.  `count` is a live `Parameter` (own, or shared from the `Pipe`
        # assembly): it is passed down to every `TwoPortSegment`, whose face
        # closures scale the extensive `m_dot` / heat / leak by it while keeping
        # `Dh = 4A/P = D`, velocity, Re, friction and per-pipe pressure drop
        # unchanged.  Because it is a Parameter (not baked into `A`/`P`), the
        # multiplicity can be retuned without re-instantiating the model.
        self.count = count
        # Std-state reference properties for the Nusselt-correlation Prandtl
        # number (a constant cp; see `_reference_cp`).  `get_q_inflow` is a
        # method of this pipe (passed down to each `TwoPortSegment` as their
        # `q_inflow_func`), so the reference values live here.
        h_std = float(self.medium.eval_h_pT(101325.0, 293.15))
        self._mu_std = float(self.medium.eval_mu_ph(101325.0, h_std))
        self._k_std = float(self.medium.eval_k_ph(101325.0, h_std))
        self._cp_std = _reference_cp(self.medium)
        super().__init__()

    def get_churchill_f_factor(self, Re, epsilon, D):
        term1 = (8.0 / Re) ** 12
        A = (-2.457 * sp.log((7.0 / Re) ** 0.9 + 0.27 * epsilon / D)) ** 16
        B = (37530.0 / Re) ** 16
        term2 = 1.0 / (A + B) ** 1.5
        return (term1 + term2) ** (1.0 / 12.0) * 8

    def calculate_nu(self, Re, Pr, fr):
        # Laminar fully-developed Nu = 3.66 below Re~2300; Gnielinski turbulent
        # correlation above Re~3100; linear blend across the transition band.
        nu_turb = (fr / 8) * (Re - 1000) * Pr / (
            1 + 12.7 * (fr / 8) ** 0.5 * (Pr ** (2 / 3) - 1))
        if Re <= 2300:
            return 3.66
        if Re >= 3100:
            return nu_turb
        phi = (Re - 2300.0) / 800.0
        return (1.0 - phi) * 3.66 + phi * nu_turb

    def calculate_nu_smooth(self, Re, Pr, fr):
        # Smooth (differentiable) Nusselt number: laminar fully-developed
        # Nu = 3.66 below Re~2300, blended into the Gnielinski turbulent
        # correlation above Re~3100.
        #
        # NOTE: earlier revisions had the two regimes INVERTED -- the Gnielinski
        # turbulent formula was applied in the laminar branch and the laminar
        # constant 3.66 was returned for turbulent Re.  That under-predicted the
        # turbulent Nusselt number by ~30x (e.g. Nu=3.66 instead of ~106 at
        # Re=1.4e4), leaving heated pipes far too weakly coupled to their walls.
        nu_lam = 3.66
        nu_turb = (fr / 8) * (Re - 1000) * Pr / (
            1 + 12.7 * (fr / 8) ** 0.5 * (Pr ** (2 / 3) - 1))
        phi = sp.Max(0.0, sp.Min(1.0, (Re - 2300.0) / 800.0))
        return (1.0 - phi) * nu_lam + phi * nu_turb

    def get_q_inflow(self, w, p, h, rho, T, mu, k, fr, T_wall, Dh, area):
        # `Dh` (hydraulic diameter; == D for a circular pipe) and `area` (the
        # inner wetted surface of ONE segment, = mean perimeter x segment
        # length) arrive as SymPy expressions built from the SEGMENT's own
        # geometry Parameter symbols.  Using them -- instead of the parent
        # pipe's Python floats `self.D` / `self.L` / `self.n_segments` --
        # keeps this heat term free of baked-in literals, so the cached
        # heated-segment template is instance-invariant across pipes of
        # different diameter or length.  (`area` already accounts for the
        # per-segment length, so there is no `n_segments` over-counting.)
        Re = w * Dh * rho / mu
        # Prandtl number Pr = mu*cp/k (cp at the std reference state; see
        # `_reference_cp`).  Earlier this read `mu*rho/k`, which is
        # dimensionally not the Prandtl number and badly under-predicted Nu
        # for liquids (cp >> rho-scaled value).
        cp = self._cp_std if self._cp_std else self._k_std / self._mu_std
        Pr = mu * cp / k
        nu = self.calculate_nu_smooth(Re, Pr, fr)
        alpha = nu * k / Dh
        return alpha * area * (T_wall - T)

    def get_q_inflow_adiabatic(self, w, p, h, rho, T, mu, k, fr, T_wall, Dh, area):
        return 0.0

    def declare_components(self):
        # Pipe-level constitutive Parameters.  Hoisting these out of the
        # per-segment `TwoPortSegment`s and passing them down as shared
        # `Parameter` references is what makes every segment's equations
        # reference the SAME SymPy symbols for area, perimeter, and segment
        # length -- a precondition for `Model.remove_duplicate_equations`
        # to recognise the per-face `m_dot = rho*A*w` closures of adjacent
        # segments as structurally identical (apart from a single `w` leaf)
        # and collapse them.
        spec = merged_param_specs(type(self))
        self.add_component('D', Parameter(self.D, **spec['D'].param_kwargs()))
        self.add_component('L', Parameter(self.L, **spec['L'].param_kwargs()))
        self.add_component('epsilon', Parameter(self.epsilon, **spec['epsilon'].param_kwargs()))
        self.add_component('z_in', Parameter(self.z_in, **spec['z_in'].param_kwargs()))
        self.add_component('z_out', Parameter(self.z_out, **spec['z_out'].param_kwargs()))
        # Derived shared geometry.  We register them as their own Parameters
        # (rather than building `pi*D**2/4` as a SymPy expression every time
        # a segment references it) because Parameter symbols are flat
        # leaves: the per-segment friction / momentum / energy expression
        # trees stay shallow, and the equation-dedup signature comparison
        # is a single-symbol hash rather than a full subtree walk.
        # SINGLE-pipe flow area and wetted perimeter.  The `count` multiplicity
        # is NOT folded in here (that would bake it into a constant `Parameter`
        # leaf and force a rebuild to change it); instead each segment scales
        # its extensive terms by the shared `count` Parameter below.  Keeping
        # `A`/`P` per-pipe leaves `Dh = 4A/P = D` and every intensive quantity
        # identical to a single pipe.
        A_value = np.pi * self.D ** 2 / 4
        P_value = np.pi * self.D
        L_segment_value = self.L / self.n_segments
        # Multiplicity shared by every segment (own fresh Parameter, or an alias
        # into the parent assembly's `count` when one was passed down).
        self.add_component('count', Parameter(self.count, **spec['count'].param_kwargs()))
        self.add_component('A', Parameter(A_value, "m^2"))
        self.add_component('P', Parameter(P_value, "m"))
        self.add_component('L_segment', Parameter(L_segment_value, "m"))

        # Pipe-level port Variables.
        self.add_component('p_in', Variable(101325, "Pa"))
        self.add_component('h_in', Variable(self.medium.h_pT(101325, 293.15), "J/kg"))
        self.add_component('m_dot_in', Variable(0.0, "kg/s"))
        self.add_component('p_out', Variable(101325, "Pa"))
        self.add_component('h_out', Variable(self.medium.h_pT(101325, 293.15), "J/kg"))
        self.add_component('m_dot_out', Variable(0.0, "kg/s"))
        self.add_port('inlet', FluidPort_phm(
            self,
            channels={'p': self['p_in'], 'h': self['h_in'], 'm_dot': self['m_dot_in']},
            flow_orientation='in',
            medium=self.medium,
        ))
        self.add_port('outlet', FluidPort_phm(
            self,
            channels={'p': self['p_out'], 'h': self['h_out'], 'm_dot': self['m_dot_out']},
            flow_orientation='in',
            medium=self.medium,
        ))

        # `N+1` axial stations shared between adjacent segments: segment `k`'s
        # `z_out` and segment `k+1`'s `z_in` reference the same `Parameter`.
        # Not strictly required for the dedup pass to fire on the face
        # closures (which don't depend on `z`), but it halves the elevation-
        # Parameter inventory of a pipe and keeps a single source of truth
        # for each interface elevation.
        dz = (self.z_out - self.z_in) / self.n_segments
        for j in range(self.n_segments + 1):
            self.add_component(f'z_{j}', Parameter(self.z_in + j * dz, "m"))

        A_param = self['A']
        P_param = self['P']
        L_seg_param = self['L_segment']
        # `heat_port` is a per-segment flag on `TwoPortSegment` (registered in
        # its `_cache_key_flags`, so the per-class equation cache stays correct
        # in models mixing heated and adiabatic pipes).  It selects the
        # wall-temperature closure; the convective heat CORRELATION is injected
        # separately via `q_inflow_func` (zero heat when adiabatic).
        q_f = self.get_q_inflow if self.heat_port else self.get_q_inflow_adiabatic
        # Single Churchill friction factor for every pipe.  Zero-flow
        # robustness is handled once, by the `Re_avg` floor in
        # `TwoPortSegment.declare_equations`, so a dead-ended / stagnant line
        # (leaky or not) keeps a finite friction factor and a non-singular
        # Jacobian as Re -> 0.
        fr_f = self.get_churchill_f_factor
        for i in range(self.n_segments):
            self.add_component(
                f'pipe_segment_{i}',
                TwoPortSegment(
                    self.medium,
                    A_in=A_param, A_out=A_param,
                    P_in=P_param, P_out=P_param,
                    z_in=self[f'z_{i}'], z_out=self[f'z_{i + 1}'],
                    L=L_seg_param,
                    epsilon=self.epsilon,
                    f_factor_func=fr_f,
                    q_inflow_func=q_f,
                    multiphase=self.multiphase,
                    heat_port=self.heat_port,
                    leaky=self.leaky,
                    count=self['count'],
                ),
            )

    def declare_equations(self):
        # Wire the pipe-level (p, h, m_dot)_in/out ports to the matching ports of
        # the first / last segment.  Using `segment_0.{h,m_dot}_in` (rather than
        # `_out`) is important: the inlet ports of the pipe must represent the
        # axial station at the actual pipe entrance, otherwise upstream
        # connections (a `Splitter`, another pipe, a vessel) compare values
        # across mismatched stations and the resulting "mass conservation"
        # through the wiring is off by the small frictional density change
        # across the first segment.
        #
        # All of these are pure variable-equality constraints, so we route them
        # through `add_connection` (union-find at instantiate time) rather than
        # building a sympy `Add` per pair and letting the trivial reducer eat them.
        for port in ('p_in', 'h_in', 'm_dot_in'):
            self.add_connection(self[port], self['pipe_segment_0'][port])
        # Inter-segment wiring.  We deliberately do NOT union `w` between
        # adjacent segments via `add_connection`: each segment owns a pair
        # of closure equations `m_dot = rho * A * w` (one per face), and at
        # an internal interface both equations reduce to the same statement
        # after `(p, h, m_dot)` are unioned -- collapsing the two `w`
        # symbols via `add_connection` would leave the system over-
        # determined by one equation per shared face.
        #
        # Instead, `Model.remove_duplicate_equations` (run during
        # `instantiate()`, controlled by the same-named flag) detects the
        # two face closures as structurally identical apart from their `w`
        # leaf and unifies them -- removing both the redundant `w` symbol
        # AND its closure equation per internal interface (`N - 1`
        # eliminations per pipe).  For this to fire, both segments must
        # reference the SAME SymPy symbols for area / perimeter /
        # segment-length, which is exactly what `declare_components` above
        # wires up via shared `A` / `P` / `L_segment` Parameters.
        # Under "flow into me", the m_dot at seg_i's out-face and seg_{i+1}'s
        # in-face describe the same physical interface but from opposite
        # control volumes (each measures fluid flowing INTO its own
        # component) -- they're equal in magnitude with opposite sign, so
        # we route the m_dot wire through signed UF (`sign=-1`) while p
        # and h stay direct (across variables -- the face's pressure and
        # enthalpy are single-valued regardless of which side looks at it).
        for i in range(self.n_segments - 1):
            self.add_connection(
                self[f'pipe_segment_{i}']['p_out'],
                self[f'pipe_segment_{i + 1}']['p_in'],
            )
            self.add_connection(
                self[f'pipe_segment_{i}']['h_out'],
                self[f'pipe_segment_{i + 1}']['h_in'],
            )
            self.add_connection(
                self[f'pipe_segment_{i}']['m_dot_out'],
                self[f'pipe_segment_{i + 1}']['m_dot_in'],
                sign=-1,
            )
        last = f'pipe_segment_{self.n_segments - 1}'
        for port in ('p_out', 'h_out', 'm_dot_out'):
            self.add_connection(self[port], self[last][port])
        return []

    @property
    def segment_wall_ports(self):
        """List of the per-segment `wall` `ThermalPort_TQ` (only when
        `heat_port=True`).  A parent model connects these to walls/boundaries,
        e.g. `self.connect(pipe.segment_wall_ports[i], wall_i.ports['port_a'])`.
        """
        if not self.heat_port:
            raise AttributeError(
                "StraightPipe was built with heat_port=False; it has no segment "
                "wall ports. Pass heat_port=True to expose them."
            )
        return [self[f'pipe_segment_{i}'].ports['wall'] for i in range(self.n_segments)]

    @property
    def segment_leak_ports(self):
        """List of the per-segment `leak` `PermeationPort_pN` (only when
        `leaky=True`).  A parent model wires each to a permeable wall's inner
        surface, e.g.
        `self.connect(pipe.segment_leak_ports[i], wall_i.ports['leak_a'])`.
        """
        if not self.leaky:
            raise AttributeError(
                "StraightPipe was built with leaky=False; it has no segment "
                "leak ports. Pass leaky=True to expose them."
            )
        return [self[f'pipe_segment_{i}'].ports['leak'] for i in range(self.n_segments)]


class SegmentedChannel(Model):
    """A duct of `N` finite-volume cells sharing `N+1` faces, deduplicated by
    construction.

    This is the staggered-grid replacement for an explicit chain of
    `TwoPortSegment`s wired by `StraightPipe`.  Instead of every segment owning
    its own in- and out-face property/velocity closures (and relying on the
    global duplicate-equation reduction to collapse the `5*(N-1)` redundant
    interface closures), the channel owns **one** set of closures per shared
    face:

        per face j (0..N):   M_j = count*rho_j*A_j*w_j       (axial mass flow)
                             T_j  = T_ph(p_j, h_j)
                             rho_j = rho_ph(p_j, h_j)
                             mu_j  = mu_ph(p_j, h_j)
                             k_j   = k_ph(p_j, h_j)

    and one balance set per cell i (between faces i and i+1):

        continuity:  M_i - M_{i+1} (+ m_dot_leak_i) == 0
        momentum:    distributed duct balance (see `_momentum_eq`)
        energy:      h_i + w_i^2/2 + q_specific - (h_{i+1} + w_{i+1}^2/2) == 0
        q_diag:      q_inflow_i - q == 0
        wall temp:   (adiabatic only) T_wall_i - (T_i + T_{i+1})/2 == 0

    `M_j` is the signed **axial** mass flow (positive downstream); the cell maps
    it onto the "flow into me" convention used by the per-cell balances as
    `m_dot_in = M_i`, `m_dot_out = -M_{i+1}`.  The boundary into-me flows
    `m_dot_in`/`m_dot_out` (the inlet/outlet port channels) satisfy
    `m_dot_in = M_0` and `m_dot_out = -M_N`.

    With `N=1` and `dynamic="static"` the equation set is identical to a single
    `TwoPortSegment`.

    Variable area (``A_faces``):

    By default the bore is uniform (flow area ``A = pi*D^2/4`` on every face).
    Pass ``A_faces`` (a per-face flow-area profile of length ``N+1``, inlet..
    outlet) to make the duct a **variable-area** element -- a nozzle, diffuser,
    conical transition, or a Bernoulli injector.  Each face ``j`` then carries
    its own area ``A_j`` in the mass-flow closure ``M_j = count*rho_j*A_j*w_j``,
    each cell derives its volume / wetted area / hydraulic diameter from its two
    bounding faces, and the STATIC momentum balance gains the axial wall-pressure
    force ``p_avg*(A_out - A_in)`` -- turning ``p_in*A_in - p_out*A_out`` into
    the reversible ``(p_in - p_out)*A_avg`` (Bernoulli) area-change relation, so
    a diffuser recovers pressure and a nozzle accelerates the flow (exact in the
    differential limit -- refine ``N`` for a strong taper).  Perimeters are taken
    circular, so the area profile alone fixes ``Dh``.  A uniform ``A_faces``
    (all equal) reproduces the single-``D`` element exactly.  The transient
    levels see the varying area in the mass / storage / friction terms; adding
    the convective (area-change) pressure-recovery term to the staggered
    transient momentum is a documented follow-up.

    Dynamic levels (``dynamic=``):

    Pick the level by *what you want to simulate* -- each adds one storage
    mechanism (and cost) on top of the previous:

      * ``"static"`` (default) -- steady operating points.  Quasi-steady mass /
        momentum / energy, exactly the `TwoPortSegment` physics (the only level
        that is not cell-centred; it uses the face-collocated per-cell
        template).  All media.
      * ``"advective"`` -- temperature / composition fronts.  Transient
        **energy** only: ``hc_i`` differential, mass and momentum quasi-steady,
        ``pc_i`` algebraic (set by the staggered momentum).  The level for
        (near-)incompressible transients (validated on the ULg water
        benchmark).
      * ``"compressible"`` -- pack/unpack, pressurisation, mass storage (gas,
        liquid AND the HEM two-phase dome), no pressure waves.  Transient
        **mass + energy** via the **low-Mach pressure split** (Paolucci 1982;
        Majda & Sethian 1985; the single-pressure-state structure of
        ThermoPower's ``Flow1D``, Casella 2006): ONE pipe-level thermodynamic
        pressure state ``p_pipe`` (anchored to the mean cell pressure) carries
        the pressure dynamics, while each cell keeps the exact quasi-steady
        spatial profile ``pc_i`` from the momentum chain (friction + gravity),
        so the EoS sees the correct local pressure (saturation-temperature
        glide along a boiling channel included).  The per-cell mass balance
        ``V*(rho_p*dp_pipe/dt + rho_h*dhc_i/dt) = M_i - M_{i+1}`` lets the
        flow field go non-uniform as fluid is stored/released.  Acoustics are
        filtered by construction, which is exactly what keeps this level
        well-conditioned at any Mach number.
      * ``"acoustic"`` -- pressure-wave phenomena: water hammer, surge, fast
        valve events, for all phases.  Per-cell ``pc_i`` differential states
        plus transient momentum ``rho*L*dw_j/dt`` on EVERY face (end faces
        included, so waves reflect correctly off the port boundary
        conditions).  The mass/energy rows carry constant reference scaling
        and the momentum rows are written in pressure units, which keeps the
        per-cell pressure Jacobian well-conditioned even for a subcooled
        liquid (see `_declare_primitive`).  Optional wall physics:
        ``wall_elasticity`` (Korteweg hoop compliance -- the classic
        elastic-line wave-speed correction, required for quantitative water
        hammer), ``cavitation`` (discrete vapor cavities / column separation
        via a smoothed complementarity clamp at ``p_vap``),
        ``unsteady_friction`` (Brunone) and ``viscoelastic_wall``
        (Kelvin-Voigt, polymer pipes).  Resolving the waves needs
        ``dt <~ L/(N*c)``; the implicit integrator remains stable at larger
        ``dt`` (waves are then damped, not amplified).

    All three dynamic levels share one **primitive** ``(p, h)`` cell-centred
    finite-volume formulation (see `_declare_primitive`): cells carry
    ``(pc_i, hc_i)`` with EoS-derived ``Tc_i``/``rhoc_i``/``kc_i``; momentum is
    a **staggered face** balance (face ``j`` relates the adjacent cell
    pressures -- half a cell to the port pressures at the ends -- to the face
    velocity ``w_j``); face enthalpies are *reconstructed* with the
    upwind-biased ``advection_scheme`` stencil (default ``'U2D1'``); axial
    diffusion (Fourier + ``dispersion_func``) telescopes to a compact
    cell-temperature Laplacian.  ``rho_p = drho/dp|_h`` and
    ``rho_h = drho/dh|_p`` come from the medium as symbolic functions with
    consistent second derivatives, so the Newton Jacobian of the storage terms
    is exact in every phase.
    """

    UI_ICON = "segmented_channel.svg"

    _MULTIPHASE_MODES = ("single", "HEM")
    _DYNAMIC_LEVELS = ("static", "advective", "compressible", "acoustic")

    #: acoustic level: the two END faces carry inertia too (True, the
    #: validated default: pressure waves reflect correctly off the ports --
    #: dropping it lost the near-boundary peak of the DLR hammer validation).
    #: False makes them quasi-steady (half a cell of inertia dropped at each
    #: end).  An inertial end face against something that fixes the flow
    #: algebraically (a closed valve, a volumeless splitter) leaves the joint
    #: pressure undetermined at t = 0 only; `Model.initialise` handles that
    #: with a tiny implicit step.
    _inertial_end_faces = True

    #: lumped devices (the acoustic valve): keep the acoustic level's per-cell
    #: pressure states but close every face algebraically (no face inertia)
    _algebraic_faces = False
    #: Instance flags that change the emitted equation structure, so the
    #: per-class template cache keeps heated / leaky / multiphase / sized
    #: variants distinct (see `Model.collect_equations`).
    _cache_key_flags = ("multiphase", "heat_port", "leaky", "dynamic", "N",
                        "advection_scheme", "wall_elasticity",
                        "unsteady_friction", "viscoelastic_wall",
                        "cavitation", "_variable_area")

    def __init__(
        self,
        medium: CoolPropMedium,
        D: Annotated[float, ParamSpec("Pipe bore (inner) diameter.", unit="m",
                    default=0.01, structural=True)],
        L: Annotated[float, ParamSpec("Total flow length.", unit="m",
                    default=1.0, structural=True)],
        epsilon: Annotated[float, _SPEC_EPSILON],
        z_in: Annotated[float, _SPEC_Z_IN],
        z_out: Annotated[float, _SPEC_Z_OUT],
        N: Annotated[int, ParamSpec("Number of finite-volume cells (>= 1); the "
                    "channel has N+1 shared faces.", unit="1",
                    structural=True)] = 1,
        f_factor_func: Annotated[Callable, ParamSpec(
            "Callable f(Re, epsilon, Dh) returning the Darcy friction factor "
            "symbolically.")] = None,
        q_inflow_func: Annotated[Callable, ParamSpec(
            "Callable returning the radial heat input rate symbolically.")] = None,
        dispersion_func: Annotated[Callable, ParamSpec(
            "Callable f(w, Dh, alpha, nu) returning the effective axial "
            "diffusivity [m^2/s] for the advective level, from the local face "
            "velocity `w`, hydraulic diameter `Dh`, molecular thermal "
            "diffusivity `alpha=k/(rho*cp)` and kinematic viscosity `nu=mu/rho`. "
            "Default: `get_general_dispersion`, a regime-blended (laminar "
            "Taylor-Aris / turbulent Taylor) model valid for any medium.")] = None,
        advection_scheme: Annotated[str, ParamSpec(
            "Face-enthalpy reconstruction for the advective level "
            "('U<n_up>D<n_down>'); default 'U2D1'.", structural=True)] = "U2D1",
        multiphase: Annotated[str, _SPEC_MULTIPHASE] = "single",
        heat_port: Annotated[bool, _SPEC_HEAT_PORT] = False,
        leaky: Annotated[bool, _SPEC_LEAKY] = False,
        dynamic: Annotated[str, ParamSpec("Dynamic modelling level: 'static' "
                          "(quasi-steady, default), 'advective', "
                          "'compressible', 'acoustic'.",
                          choices=("static", "advective", "compressible",
                                   "acoustic"),
                          structural=True)] = "static",
        p_init: Annotated[float, ParamSpec(
            "Initial fluid pressure [Pa]. Seeds the cell and face pressures.",
            unit="Pa")] = 101325.0,
        wall_elasticity: Annotated[bool, ParamSpec(
            "Korteweg hoop compliance of the pipe wall (mass-storage levels "
            "only): a pressure rise stretches the wall and enlarges the "
            "cross-section, adding rho*D*c1/(e*E) to the effective "
            "compressibility.  Lowers the pressure-wave speed to the classic "
            "elastic-line value 1/a^2 = rho_p + rho*D*c1/(e*E) -- required "
            "for quantitative water hammer in real pipes.",
            structural=True)] = False,
        wall_E: Annotated[float, ParamSpec(
            "Young's modulus of the structural wall (wall_elasticity).",
            unit="Pa", relevant_when={"wall_elasticity": True})] = 200e9,
        wall_e: Annotated[float, ParamSpec(
            "Structural wall thickness (wall_elasticity).", unit="m",
            relevant_when={"wall_elasticity": True})] = 0.002,
        wall_c1: Annotated[float, ParamSpec(
            "Pipe-anchoring constraint factor c1 in the Korteweg formula: "
            "1 (expansion joints, default), 1-nu/2 (anchored upstream only), "
            "1-nu^2 (anchored throughout).",
            relevant_when={"wall_elasticity": True})] = 1.0,
        unsteady_friction: Annotated[bool, ParamSpec(
            "TESTING: instantaneous-acceleration (Brunone) unsteady wall "
            "friction on the acoustic level; adds "
            "k_uf*rho*L*(dw/dt + a*sign(w)*dw/dx) to the face pressure drop. "
            "Improves the damping of water-hammer oscillation tails.",
            structural=True)] = False,
        k_uf: Annotated[float, ParamSpec(
            "Brunone unsteady-friction coefficient (unsteady_friction).",
            relevant_when={"unsteady_friction": True})] = 0.033,
        viscoelastic_wall: Annotated[bool, ParamSpec(
            "TESTING: Kelvin-Voigt viscoelastic wall creep (mass-storage "
            "levels): one retarded-strain state per cell, "
            "tau_ve*deps/dt = J_ve*(pc - p_init) - eps, feeding 2*rho*deps/dt "
            "into the mass storage.  For polymer (PE/PVC) pipes; see Covas et "
            "al. (2004).", structural=True)] = False,
        J_ve: Annotated[float, ParamSpec(
            "Kelvin-Voigt creep compliance of the wall hoop strain per Pa of "
            "gauge pressure (viscoelastic_wall).", unit="1/Pa",
            relevant_when={"viscoelastic_wall": True})] = 0.0,
        tau_ve: Annotated[float, ParamSpec(
            "Kelvin-Voigt retardation time (viscoelastic_wall).", unit="s",
            relevant_when={"viscoelastic_wall": True})] = 1.0,
        cavitation: Annotated[bool, ParamSpec(
            "Vapor-cavity (column-separation) handling, acoustic level only: "
            "each cell carries a discrete vapor-cavity volume V_cav_i >= 0 "
            "closed by the smoothed complementarity (pc_i - p_vap) >= 0, the "
            "implicit-FV analogue of the classic DVCM/DGCM (Wylie & Streeter; "
            "Bergant & Simpson 1999).  When a rarefaction wave pulls a cell "
            "down to the vapor pressure, the cell pressure clamps there and "
            "the cavity absorbs the flow imbalance; on collapse the "
            "water-hammer shock is re-emitted.  The surrounding liquid stays "
            "single-phase, so the two-phase-dome property cliff never enters "
            "the Jacobian.", structural=True)] = False,
        p_vap: Annotated[float, ParamSpec(
            "Cavity opening pressure [Pa] (cavitation=True): the fluid's "
            "saturation pressure at the operating temperature.  `Pipe` fills "
            "this in automatically from `T_wall_init`; a bare "
            "SegmentedChannel needs it explicitly.", unit="Pa",
            relevant_when={"cavitation": True})] = None,
        cav_eps: Annotated[float, ParamSpec(
            "Dimensionless smoothing of the cavity complementarity switch: "
            "the exact condition (p - p_vap)*V_cav = 0 is regularised to the "
            "smooth hyperbola a*b = cav_eps^2/2 in scaled variables.  Smaller "
            "= sharper clamp, larger = easier Newton convergence through "
            "cavity opening / collapse (1e-3 is already too sharp for plain "
            "Newton on a hard water-hammer cavity).",
            relevant_when={"cavitation": True})] = 1e-2,
        fsi: Annotated[bool, ParamSpec(
            "RESERVED: full fluid-structure interaction (axial pipe motion, "
            "junction coupling).  Not implemented -- raises.",
            structural=True)] = False,
        A_faces: Annotated[list, ParamSpec(
            "Per-face flow area profile [m^2], length N+1 (one value per shared "
            "face, inlet..outlet).  When given, the channel becomes a "
            "variable-area duct and `D` is used only as a reference scale; the "
            "perimeter of each face is taken circular (Dh_j = sqrt(4*A_j/pi)).  "
            "`None` (default) is a uniform bore of diameter `D`.  A tapering "
            "profile turns the STATIC momentum balance into the full "
            "reversible (Bernoulli) area-change relation; the transient levels "
            "see the varying area in the mass / storage / friction terms.")] = None,
        count: Annotated[float, _SPEC_COUNT] = 1.0,
    ):
        self.medium = medium
        if multiphase not in self._MULTIPHASE_MODES:
            raise ValueError(
                f"multiphase must be one of {self._MULTIPHASE_MODES}, "
                f"got {multiphase!r}")
        if dynamic not in self._DYNAMIC_LEVELS:
            raise ValueError(
                f"dynamic must be one of {self._DYNAMIC_LEVELS}, got {dynamic!r}")
        if int(N) != N or N < 1:
            raise ValueError(f"N must be an integer >= 1, got {N!r}")
        self.multiphase = multiphase
        self.heat_port = bool(heat_port)
        self.leaky = bool(leaky)
        self.dynamic = dynamic
        # The three dynamic levels share one primitive `(p, h)` cell-centred
        # finite-volume formulation (see `_declare_primitive`); each level adds
        # one storage mechanism on top of the previous:
        #   * `advective`   -- transient cell energy only (`hc_i` states); mass
        #     and momentum quasi-steady, `pc_i` algebraic.
        #   * `compressible`-- + mass storage carried by ONE pipe-level
        #     thermodynamic-pressure state `p_pipe` (low-Mach pressure split:
        #     the cells see `pc_i = p_pipe + quasi-steady momentum profile`, so
        #     density/storage respond to pressure without any per-cell acoustic
        #     mode -- the singular low-Mach coupling is designed out).
        #   * `acoustic`    -- per-cell `pc_i` differential states + face
        #     velocity `w_j` momentum inertia on EVERY face: the full 1-D
        #     compressible staggered scheme that resolves pressure waves.
        # `static` is the sole non-cell-centred level (face-collocated template).
        self._cell_centered = dynamic in ("advective", "compressible",
                                          "acoustic")
        self._pressure_split = dynamic == "compressible"
        self._mass_storage = dynamic in ("compressible", "acoustic")
        self._momentum_inertia = dynamic == "acoustic"
        #: face velocities carry inertia (acoustic level); lumped devices
        #: that keep per-cell pressure storage but have algebraic faces (the
        #: two-cavity acoustic valve) switch it off via `_algebraic_faces`
        self._face_inertia = self._momentum_inertia and not self._algebraic_faces
        self.p_init = float(p_init)
        if fsi:
            raise NotImplementedError(
                "SegmentedChannel(fsi=True): full fluid-structure interaction "
                "(axial pipe motion, junction coupling) is not implemented. "
                "Korteweg hoop compliance is available via wall_elasticity=True;"
                " for full FSI see Tijsseling (1996), 'Fluid-structure "
                "interaction in liquid-filled pipe systems: a review'.")
        self.fsi = False
        self.wall_elasticity = bool(wall_elasticity)
        self.wall_E = float(wall_E)
        self.wall_e = float(wall_e)
        self.wall_c1 = float(wall_c1)
        if self.wall_elasticity and (self.wall_E <= 0 or self.wall_e <= 0):
            raise ValueError(
                f"SegmentedChannel(wall_elasticity=True): wall_E and wall_e "
                f"must be > 0, got wall_E={wall_E!r}, wall_e={wall_e!r}")
        self.unsteady_friction = bool(unsteady_friction)
        self.k_uf = float(k_uf)
        self.viscoelastic_wall = bool(viscoelastic_wall)
        self.J_ve = float(J_ve)
        self.tau_ve = float(tau_ve)
        if self.viscoelastic_wall and self.tau_ve <= 0:
            raise ValueError("SegmentedChannel(viscoelastic_wall=True): "
                             f"tau_ve must be > 0, got {tau_ve!r}")
        self.cavitation = bool(cavitation)
        self.cav_eps = float(cav_eps)
        self.p_vap = None if p_vap is None else float(p_vap)
        if self.cavitation:
            if dynamic != "acoustic":
                raise ValueError(
                    f"SegmentedChannel(cavitation=True) requires "
                    f"dynamic='acoustic' (the only level with per-cell "
                    f"pressure states that a cavity can clamp), got "
                    f"dynamic={dynamic!r}")
            if self.p_vap is None:
                raise ValueError(
                    "SegmentedChannel(cavitation=True): p_vap is required -- "
                    "pass the saturation pressure at the operating "
                    "temperature, e.g. CoolProp.PropsSI('P', 'T', T_op, 'Q', "
                    "0, fluid).  (The Pipe assembly computes it automatically "
                    "from T_wall_init.)")
            if self.p_vap <= 0:
                raise ValueError(
                    f"SegmentedChannel(cavitation=True): p_vap must be > 0, "
                    f"got {p_vap!r}")
            if self.cav_eps <= 0:
                raise ValueError(
                    f"SegmentedChannel(cavitation=True): cav_eps must be > 0, "
                    f"got {cav_eps!r}")
            if self.p_vap >= float(p_init):
                warnings.warn(
                    f"SegmentedChannel(cavitation=True): p_vap="
                    f"{self.p_vap:.4g} Pa >= p_init={float(p_init):.4g} Pa -- "
                    f"the channel starts cavitated, which the closed-cavity "
                    f"initial state (V_cav=0) contradicts.  Expect "
                    f"initialisation trouble; raise p_init or check p_vap.",
                    stacklevel=2)
        self.N = int(N)
        # `n_segments` alias so the channel is a drop-in for `StraightPipe`
        # consumers that read `.n_segments` and per-cell port lists.
        self.n_segments = self.N
        self.D = D
        # --- variable per-face area (conical / injector / area change) -------
        # `A_faces` (length N+1) turns the uniform-bore duct into a duct whose
        # flow area varies station-to-station.  When it is `None` the channel is
        # exactly the previous uniform element (same single-`A` templates, so
        # `StraightPipe`/`Pipe`/valve behaviour is byte-identical); all
        # variable-area code lives behind `self._variable_area`.  Perimeters are
        # taken circular so a single areas-only input fully determines Dh.
        self._variable_area = A_faces is not None
        if self._variable_area:
            A_faces = [float(a) for a in A_faces]
            if len(A_faces) != self.N + 1:
                raise ValueError(
                    f"SegmentedChannel(A_faces): expected N+1 = {self.N + 1} "
                    f"per-face areas (one per shared face), got {len(A_faces)}")
            if any(a <= 0.0 for a in A_faces):
                raise ValueError(
                    f"SegmentedChannel(A_faces): all face areas must be > 0, "
                    f"got {A_faces!r}")
            self.A_faces = A_faces
            self._D_faces = [_math.sqrt(4.0 * a / _math.pi) for a in A_faces]
            self._P_faces = [_math.pi * d for d in self._D_faces]
        else:
            self.A_faces = None
            self._D_faces = None
            self._P_faces = None
        self.L = L
        self.epsilon = epsilon
        self.z_in = z_in
        self.z_out = z_out
        self.count = count
        # Default the constitutive hooks (mirrors StraightPipe): Churchill
        # friction, and a Gnielinski/laminar Nusselt heat term that is zeroed
        # when there is no heat port.
        self.f_factor_func = f_factor_func or self.get_churchill_f_factor
        self.q_inflow_func = q_inflow_func or (
            self.get_q_inflow if self.heat_port else self.get_q_inflow_adiabatic)
        # Axial diffusion closure, used only by the `advective`/`compressible`
        # levels.  Defaults to `get_general_dispersion`: a regime-blended
        # (laminar Taylor--Aris / turbulent Taylor) effective diffusivity built
        # entirely from local properties, so it is valid for any medium
        # (including the HEM multiphase mixture) across laminar, transitional
        # and turbulent flow.  The physical dispersion it adds is what keeps the
        # central axial-diffusion stencil non-oscillatory at sharp fronts; on a
        # coarse grid (cell-Peclet >> 2) it can still oscillate, so the channel
        # emits a build-time and run-time cell-Peclet warning (see
        # `_warn_cell_peclet` / `runtime_diagnostics`).  Pass
        # `dispersion_func=<channel>.get_conduction_only` to disable it.
        #
        # The `static` (quasi-steady) level has NO axial-diffusion term at all
        # (`_cell_residuals` is a pure face-to-face energy balance), so it never
        # uses a dispersion closure -- leave it `None` there rather than
        # silently binding `get_general_dispersion` to a slot that is dead for
        # static, which would misleadingly suggest static disperses.
        self._dispersion_is_custom = dispersion_func is not None
        if self._cell_centered:
            self.dispersion_func = dispersion_func or self.get_general_dispersion
        else:
            self.dispersion_func = None
        self._peclet_warned = False
        self.advection_scheme = advection_scheme
        self._n_up, self._n_down = self._parse_advection_scheme(advection_scheme)
        h_std = float(medium.eval_h_pT(101325.0, 293.15))
        self._h_std = h_std
        self._rho_std = float(medium.eval_rho_ph(101325.0, h_std))
        self._mu_std = float(medium.eval_mu_ph(101325.0, h_std))
        self._k_std = float(medium.eval_k_ph(101325.0, h_std))
        # Std-state isobaric heat capacity, used as a (constant) reference both
        # for the Nusselt-correlation Prandtl number and for the advective
        # level's axial diffusion (a 2nd-order diffusive correction, so a fixed
        # cp is adequate and keeps the residual free of T_ph derivatives, whose
        # 2nd derivatives the medium does not provide).  See `_reference_cp`.
        self._cp_std = _reference_cp(medium)
        super().__init__()

    # --- constitutive correlations (same as StraightPipe) ------------------
    def seed_state(self, p_in, p_out=None, T=293.15, m_dot=0.0):
        """Set a consistent flowing start state (initial values, before
        ``initialise``): pressure linear from ``p_in`` to ``p_out``, uniform
        temperature ``T``, axial mass flow ``m_dot`` (> 0 downstream) -- every
        face and cell property from the medium, face velocities and mass flows
        matching ``m_dot``.  The library defaults (an ambient-like state at
        rest) are a poor Newton start for a flowing pipe, and on the dynamic
        levels the face velocities / cell states are pinned at ``t = 0``."""
        med = self.medium
        N = self.N
        p_out = p_in if p_out is None else p_out
        h = float(med.eval_h_pT(0.5 * (p_in + p_out), T))
        count = float(self['count'].value)

        def setv(name, value):
            if name in self.components:
                self[name].value = float(value)

        def props(p):
            return (float(med.eval_rho_ph(p, h)), float(med.eval_T_ph(p, h)),
                    float(med.eval_mu_ph(p, h)), float(med.eval_k_ph(p, h)))
        for j in range(N + 1):
            pj = p_in + (p_out - p_in) * j / N
            rho, Tj, mu, k = props(pj)
            A = float(self[f'A_face_{j}'].value) if f'A_face_{j}' in self.components \
                else float(self['A'].value)
            for n, v in (("p", pj), ("h", h), ("T", Tj), ("rho", rho), ("mu", mu),
                         ("k", k), ("M", m_dot), ("w", m_dot / (count * rho * A))):
                setv(f"{n}_{j}", v)
        pcs = []
        for i in range(N):
            pc = p_in + (p_out - p_in) * (i + 0.5) / N
            pcs.append(pc)
            rho, Tc, _mu, k = props(pc)
            for n, v in (("pc", pc), ("hc", h), ("Tc", Tc), ("rhoc", rho), ("kc", k)):
                setv(f"{n}_{i}", v)
        setv("p_pipe", sum(pcs) / len(pcs) if pcs else p_in)
        for port, sgn in (("inlet", 1.0), ("outlet", -1.0)):
            pt = self.ports.get(port)
            if pt is not None and "m_dot" in pt.channels:
                # ports use "flow into me": forward flow leaves through the outlet
                pt.channels["m_dot"].value = (sgn if pt.flow_orientation == "in" else -sgn) * m_dot

    def get_churchill_f_factor(self, Re, epsilon, D):
        term1 = (8.0 / Re) ** 12
        A = (-2.457 * sp.log((7.0 / Re) ** 0.9 + 0.27 * epsilon / D)) ** 16
        B = (37530.0 / Re) ** 16
        term2 = 1.0 / (A + B) ** 1.5
        return (term1 + term2) ** (1.0 / 12.0) * 8

    def calculate_nu_smooth(self, Re, Pr, fr):
        # Smooth (differentiable) Nusselt number: laminar fully-developed
        # Nu = 3.66 below Re~2300, blended into the Gnielinski turbulent
        # correlation above Re~3100.  (Earlier revisions had the laminar /
        # turbulent regimes inverted; see `StraightPipe.calculate_nu_smooth`.)
        nu_lam = 3.66
        nu_turb = (fr / 8) * (Re - 1000) * Pr / (
            1 + 12.7 * (fr / 8) ** 0.5 * (Pr ** (2 / 3) - 1))
        phi = sp.Max(0.0, sp.Min(1.0, (Re - 2300.0) / 800.0))
        return (1.0 - phi) * nu_lam + phi * nu_turb

    def get_q_inflow(self, w, p, h, rho, T, mu, k, fr, T_wall, Dh, area):
        Re = w * Dh * rho / mu
        # Prandtl number Pr = mu*cp/k (cp at the std reference state; see
        # `_reference_cp`).  Earlier this read `mu*rho/k`, which is
        # dimensionally not the Prandtl number and badly under-predicted Nu
        # for liquids (cp >> rho-scaled value).
        cp = self._cp_std if self._cp_std else self._k_std / self._mu_std
        Pr = mu * cp / k
        nu = self.calculate_nu_smooth(Re, Pr, fr)
        alpha = nu * k / Dh
        return alpha * area * (T_wall - T)

    def get_q_inflow_adiabatic(self, w, p, h, rho, T, mu, k, fr, T_wall, Dh, area):
        return 0.0

    # Regime blend for the general axial-dispersion model.  Taylor--Aris (the
    # laminar w^2/alpha shear term) is only valid below transition; the turbulent
    # Taylor scaling D ~ Dh*u* takes over above it.  `phi` ramps 0->1 across
    # [_RE_LAM, _RE_TURB] so the two branches join smoothly (and, crucially, the
    # laminar term is switched off before it blows up at high Re).
    _RE_LAM = 2300.0
    _RE_TURB = 4000.0
    #: Taylor (1954) turbulent axial-dispersion constant, D = 10.1*R*u* =
    #: 5.05*Dh*u* with the friction velocity u* = |w|*sqrt(f/8).
    _C_TAYLOR_TURB = 5.05

    def get_conduction_only(self, w, Dh, alpha, nu=None):
        """Axial diffusivity = molecular thermal diffusivity only (no shear
        dispersion).  Pass this to disable the general model."""
        return alpha

    def get_taylor_aris_dispersion(self, w, Dh, alpha, nu=None):
        """Laminar Taylor--Aris effective axial diffusivity ``[m^2/s]``:
        ``D_eff = alpha + (w*Dh)^2 / (192*alpha)`` (valid for laminar flow only;
        diverges as ``w`` grows -- use `get_general_dispersion` across regimes).
        """
        return alpha + (w * Dh) ** 2 / (192 * alpha)

    def get_general_dispersion(self, w, Dh, alpha, nu):
        """General effective axial diffusivity ``[m^2/s]``, valid across laminar,
        transitional and turbulent flow and for any medium (the closure is built
        purely from the *local* molecular diffusivity ``alpha=k/(rho*cp)`` and
        kinematic viscosity ``nu=mu/rho``, so it works unchanged for the HEM
        multiphase mixture).

        ``D_eff = (1-phi)*[alpha + (w*Dh)^2/(192*alpha)]  (laminar Taylor-Aris)``
        ``      + phi*[alpha + C*Dh*|w|*sqrt(f/8)]        (turbulent Taylor)``

        with ``phi`` a smooth ramp over ``Re in [_RE_LAM, _RE_TURB]``, ``f`` the
        Darcy friction factor (`f_factor_func`) and ``C = _C_TAYLOR_TURB``.  Both
        branches include molecular conduction (``alpha``), so the Fourier term is
        never dropped.
        """
        return self._general_dispersion(w, Dh, alpha, nu, _SymLib)

    def _general_dispersion(self, w, Dh, alpha, nu, lib):
        """Shared laminar/turbulent-blend implementation, evaluated with either
        the sympy namespace (`_SymLib`, symbolic residual) or the numeric
        namespace (`_NumLib`, run-time Peclet check)."""
        Re = lib.Abs(w) * Dh / nu + 1.0            # +1 floor: keep Re, f finite
        f = self._darcy_f(Re, self.epsilon, Dh, lib)
        D_lam = alpha + (w * Dh) ** 2 / (192.0 * alpha)
        u_star = lib.Abs(w) * lib.sqrt(f / 8.0)
        D_turb = alpha + self._C_TAYLOR_TURB * Dh * u_star
        phi = lib.Max(0.0, lib.Min(
            1.0, (Re - self._RE_LAM) / (self._RE_TURB - self._RE_LAM)))
        return (1.0 - phi) * D_lam + phi * D_turb

    @staticmethod
    def _darcy_f(Re, epsilon, D, lib):
        """Churchill Darcy friction factor, evaluated with `lib` (sympy or
        numeric); mirrors `get_churchill_f_factor` so the run-time Peclet check
        matches the symbolic residual."""
        term1 = (8.0 / Re) ** 12
        A = (-2.457 * lib.log((7.0 / Re) ** 0.9 + 0.27 * epsilon / D)) ** 16
        B = (37530.0 / Re) ** 16
        return (term1 + 1.0 / (A + B) ** 1.5) ** (1.0 / 12.0) * 8

    # --- advective-level face reconstruction (cell -> face) ----------------
    @staticmethod
    def _parse_advection_scheme(scheme):
        """Parse ``'U<n_up>D<n_down>'`` into ``(n_up, n_down)`` cell counts."""
        s = str(scheme).upper().strip()
        m = re.fullmatch(r"U(\d+)D(\d+)", s)
        if not m:
            raise ValueError(
                f"advection_scheme must look like 'U2D1' (upwind/downwind cell "
                f"counts), got {scheme!r}")
        n_up, n_down = int(m.group(1)), int(m.group(2))
        if n_up < 1:
            raise ValueError("advection_scheme needs at least one upwind cell "
                             "(n_up >= 1)")
        return n_up, n_down

    @staticmethod
    def _interp_stencil(positions):
        """Coefficients that interpolate the value at ``x = 0`` from samples at
        ``positions`` (in units of ``dx``).  Solves the Vandermonde system so the
        result is exact for polynomials up to degree ``len(positions) - 1``
        (e.g. ``[-1.5, -0.5, 0.5] -> [-1/8, 6/8, 3/8]``, the U2D1 face value)."""
        x = np.asarray(positions, dtype=float)
        n = x.size
        V = np.vander(x, n, increasing=True).T  # V[k, i] = x[i] ** k
        rhs = np.zeros(n)
        rhs[0] = 1.0
        return np.linalg.solve(V, rhs)

    def _face_h_cells(self, j):
        """``(cells, key)`` of the reconstruction at face ``j``: the cells it
        reads (ascending) and its stencil relative to the face -- the kept
        cell offsets of each direction (or the first-order fallback cell).
        Faces with the same key have the same reconstruction up to renaming."""
        N = self.N
        n_up, n_down = self._n_up, self._n_down
        cells = set()
        key = []
        for forward in (True, False):
            if forward:
                offs = [j - 1 - k for k in range(n_up)] + [j + k for k in range(n_down)]
            else:
                offs = [j + k for k in range(n_up)] + [j - 1 - k for k in range(n_down)]
            keep = [o for o in offs if 0 <= o <= N - 1]
            if keep:
                key.append(tuple(o - j for o in keep))
            else:
                keep = [min(max(j - 1, 0), N - 1)]
                key.append(("nearest", keep[0] - j))
            cells.update(keep)
        return sorted(cells), tuple(key)

    def _face_h_recon(self, j, hc, M_j=None):
        """Sign-aware reconstructed enthalpy at interior/outlet face ``j`` from
        the cell-centre enthalpies ``hc`` (a list of cell symbols, ``len == N``;
        only the entries `_face_h_cells` names are read).  ``M_j``: the face
        mass flow symbol (default: this face's ``M_j``).

        Face ``j`` sits between cell ``j-1`` (left) and cell ``j`` (right).  The
        upwind side is chosen by the sign of the face mass flow ``M_j`` via a
        smooth blend so the Jacobian stays continuous.  The stencil uses up to
        ``n_up`` upwind and ``n_down`` downwind cells and automatically drops to
        a lower order near the channel ends where neighbours are missing."""
        N = self.N
        n_up, n_down = self._n_up, self._n_down

        def one_sided(forward):
            # Cell offsets and their positions relative to the face (units dx).
            if forward:  # flow +x: upwind is the left side (cells j-1, j-2, ...)
                offs = [j - 1 - k for k in range(n_up)] + [j + k for k in range(n_down)]
                pos = [-0.5 - k for k in range(n_up)] + [0.5 + k for k in range(n_down)]
            else:        # flow -x: upwind is the right side (cells j, j+1, ...)
                offs = [j + k for k in range(n_up)] + [j - 1 - k for k in range(n_down)]
                pos = [0.5 + k for k in range(n_up)] + [-0.5 - k for k in range(n_down)]
            keep = [(o, p) for o, p in zip(offs, pos) if 0 <= o <= N - 1]
            if not keep:
                # The whole upwind side is past a channel end (e.g. reverse flow
                # at the outlet with no downwind cell): fall back to the nearest
                # in-domain cell (first-order, boundary value).
                nearest = min(max(j - 1, 0), N - 1)
                return hc[nearest]
            offs = [o for o, _ in keep]
            pos = [p for _, p in keep]
            c = self._interp_stencil(pos)
            return sum(float(ck) * hc[o] for ck, o in zip(c, offs))

        h_fwd = one_sided(True)
        h_bwd = one_sided(False)
        if M_j is None:
            M_j = self[f'M_{j}'].symbol
        theta = (1 + M_j / sp.sqrt(M_j ** 2 + 1e-12)) / 2  # ~1 forward, ~0 reverse
        return theta * h_fwd + (1 - theta) * h_bwd

    def _dispersion_numeric(self, w, Dh, alpha, nu):
        """Evaluate the effective axial diffusivity on plain floats (for the
        Peclet checks).  Uses the fast numeric branch for the built-in general
        model and otherwise coerces the (possibly symbolic) custom hook."""
        if self.dispersion_func == self.get_general_dispersion:
            return self._general_dispersion(w, Dh, alpha, nu, _NumLib)
        try:
            return float(self.dispersion_func(w, Dh, alpha, nu))
        except (TypeError, ValueError):
            return float(alpha)

    def _warn_cell_peclet(self, w_ref=1.0):
        """Best-effort *build-time* cell-Peclet check for the central diffusion
        stencil.  The reconstruction is non-oscillatory only while
        ``Pe_cell = |w|*dx/D_eff <= 2``; evaluate it at a reference velocity on
        the std-state properties (the true, velocity-dependent ``Pe`` is checked
        again at run time by `runtime_diagnostics`)."""
        try:
            cp = self._cp_std
            alpha = self._k_std / (self._rho_std * cp)
            nu = self._mu_std / self._rho_std
            Dh = self.D                       # circular bore: Dh = 4A/P = D
            D_eff = self._dispersion_numeric(w_ref, Dh, alpha, nu)
            dx = self.L / self.N
            pe = abs(w_ref) * dx / D_eff
        except Exception:  # property eval or hook may not support floats
            return
        if pe > 2.0:
            warnings.warn(
                f"SegmentedChannel(dynamic={self.dynamic!r}): estimated cell "
                f"Peclet ~ {pe:.1f} > 2 at w_ref={w_ref} m/s (dx={dx:.3g} m). "
                f"Central axial diffusion may oscillate; increase N "
                f"(currently {self.N}).",
                stacklevel=2)

    def _max_cell_peclet_runtime(self, solved):
        """Largest interior-face cell-Peclet ``|w|*dx/D_eff`` at the last
        accepted step (actual velocities / properties), or ``None`` if it
        cannot be evaluated.  ``solved``: `hydrogen.model._SolvedValues`."""
        N = self.N
        try:
            vals = solved.read(self, lambda: (
                [self[f'w_{j}'] for j in range(1, N)]
                + [self[f'rhoc_{j}'] for j in range(N)]
                + [self[f'kc_{j}'] for j in range(N)]
                + [self[f'mu_{j}'] for j in range(1, N)]))
        except KeyError:
            return None
        w, rhoc, kc, mu = np.split(vals, [N - 1, 2 * N - 1, 3 * N - 1])
        rho = 0.5 * (rhoc[:-1] + rhoc[1:])
        k = 0.5 * (kc[:-1] + kc[1:])
        ok = (rho > 0.0) & (k > 0.0)
        if not ok.any():
            return None
        w, rho, k, mu = w[ok], rho[ok], k[ok], mu[ok]
        alpha = k / (rho * self._cp_std)
        nu = np.where(mu > 0.0, mu, self._mu_std) / rho
        with np.errstate(all="ignore"):
            if self.dispersion_func == self.get_general_dispersion:
                D_eff = self._general_dispersion(w, self.D, alpha, nu, _ArrLib)
            else:
                D_eff = np.array([self._dispersion_numeric(*a) for a in zip(
                    w.tolist(), [self.D] * w.size, alpha.tolist(), nu.tolist())])
            pe = np.abs(w) * (self.L / N) / D_eff
        pe = pe[np.isfinite(pe) & (D_eff > 0.0)]
        return float(pe.max()) if pe.size else None

    def runtime_diagnostics(self, solved):
        """Run-time cell-Peclet check against the *actual* solved velocities,
        invoked automatically once per committed step by `Model.iter_run`.

        Emits a single warning if the true ``Pe_cell`` exceeds 2 at the chosen
        segmentation (so the user learns the grid is too coarse for the flow
        they are actually running, which the build-time estimate at a guessed
        reference velocity can miss).  Returns ``True`` once it no longer needs
        to be called (warned or not applicable)."""
        if not self._cell_centered or self._peclet_warned or self.N < 2:
            return True
        pe = self._max_cell_peclet_runtime(solved)
        if pe is not None and pe > 2.0:
            dx = self.L / self.N
            warnings.warn(
                f"SegmentedChannel(dynamic={self.dynamic!r}): run-time cell "
                f"Peclet ~ {pe:.1f} > 2 (dx={dx:.3g} m, N={self.N}). The axial "
                f"advection/diffusion may show unphysical oscillations at sharp "
                f"fronts; increase N (finer grid) to bring Pe_cell <~ 2.",
                stacklevel=2)
            self._peclet_warned = True
            return True
        return False

    def _property_funcs(self):
        m = self.medium
        if self.multiphase == "HEM":
            try:
                return m.T_ph_hem, m.rho_ph_hem, m.mu_ph_hem, m.k_ph_hem
            except AttributeError as exc:
                raise AttributeError(
                    f"multiphase='HEM' requires a medium exposing *_ph_hem "
                    f"property functions (e.g. CoolPropMedium); "
                    f"{type(m).__name__} does not.") from exc
        return m.T_ph, m.rho_ph, m.mu_ph, m.k_ph

    def _momentum_eq(self, cell, *, p_in, p_out, A_in, A_out, A_avg, rho_avg,
                     w_in, w_out, w_avg, m_dot_avg, f_avg, Dh_avg, L, z_in, z_out,
                     mu_avg=None):
        """Default per-cell momentum residual (distributed duct balance).

        Identical to `TwoPortSegment._momentum_eq`, but parameterised on the
        cell's own segment length `L` and station elevations `z_in`/`z_out` so a
        single channel can carry many cells.  Subclasses (valves / pumps)
        override to substitute a different pressure/flow relation.  ``mu_avg`` is
        supplied for overrides whose closure is Reynolds-dependent (a
        velocity-dependent local-loss ``K``) and for the friction at rest
        (`_dynamic_pressure`).

        The ``p_avg*(A_out - A_in)`` term is the axial component of the pressure
        force the (tapered) wall exerts on the control volume.  It is identically
        zero for a uniform cell (``A_in == A_out``), so a constant-area duct is
        unchanged; for a variable-area cell it turns the end-face pressure force
        ``p_in*A_in - p_out*A_out`` into ``(p_in - p_out)*A_avg``, i.e. the
        REVERSIBLE (Bernoulli) area-change balance -- a diffuser recovers
        pressure, a nozzle accelerates the flow -- exact in the differential
        limit (refine ``N`` for a strong taper).
        """
        delta_P_friction = f_avg * (L / Dh_avg) * _dynamic_pressure(
            rho_avg, w_avg, mu_avg, Dh_avg)
        momentum_flux = m_dot_avg * (w_out - w_in)
        buoyancy_force = -G_const * (z_out - z_in) * A_avg * rho_avg
        p_avg = (p_in + p_out) / 2
        wall_pressure_force = p_avg * (A_out - A_in)
        return (p_in * A_in - p_out * A_out + wall_pressure_force
                - delta_P_friction * A_avg - momentum_flux + buoyancy_force)

    def declare_components(self):
        spec = merged_param_specs(type(self))
        N = self.N
        if self._variable_area:
            # `A`/`P` stay as (mean) reference-scale aliases for consumers that
            # read them; the equations use the per-face `A_face_j`/`P_face_j`.
            A_value = float(np.mean(self.A_faces))
            P_value = float(np.mean(self._P_faces))
        else:
            A_value = np.pi * self.D ** 2 / 4
            P_value = np.pi * self.D
        L_segment_value = self.L / N

        self.add_component('count', Parameter(self.count, **spec['count'].param_kwargs()))
        self.add_component('A', Parameter(A_value, "m^2"))
        self.add_component('P', Parameter(P_value, "m"))
        self.add_component('L_segment', Parameter(L_segment_value, "m"))
        if self._variable_area:
            for j in range(N + 1):
                self.add_component(f'A_face_{j}', Parameter(self.A_faces[j], "m^2"))
                self.add_component(f'P_face_{j}', Parameter(self._P_faces[j], "m"))

        # N+1 station elevations shared between adjacent cells.
        dz = (self.z_out - self.z_in) / N
        for j in range(N + 1):
            self.add_component(f'z_{j}', Parameter(self.z_in + j * dz, "m"))

        # Nominal scales for the derivative companions (Modelica-style
        # `nominal`): a `der_x` starts at 0, so the default variable scale
        # max(|init|, 1) = 1 would make the Newton step-norm metric demand
        # absurd absolute accuracy on fast derivatives.  Worse, the mass
        # storage rows determine the pressure derivatives only through the
        # tiny compressive coefficient V*rho_p, so ~1e-11 property-
        # interpolation noise in the residual maps to O(1e-7) Pa/s wiggle on
        # `der_p` -- physically harmless (a ~1e-18 kg/s spurious mass rate)
        # but enough to keep an unscaled step norm above tolerance forever.
        # The scales below are natural magnitudes: pressure/velocity change
        # per acoustic cell-transit time (acoustic level) or per second
        # (pipe-level pressure of the compressible level).
        if self._cell_centered:
            rho_ref_s, _rp_s, c_ref_s = self._ref_state_floats()
            L_cell = self.L / N
            self._der_pc_scale = max(rho_ref_s * c_ref_s ** 2 / L_cell, 1.0)
            self._der_w_scale = max(c_ref_s / L_cell, 1.0)
            self._der_P_scale = max(self.p_init, 1e5)
            self._der_hc_scale = max(abs(self._h_std), 1e5)
            if self.cavitation:
                # Cavity complementarity scales: `a = (pc - p_vap)/S_p_cav`,
                # `b = V_cav/S_V_cav` are both O(1) at the operating point /
                # for a cell-sized cavity, so the Fischer-Burmeister row is
                # dimensionless and well-conditioned in every regime.
                self._S_p_cav = max(abs(self.p_init - self.p_vap),
                                    0.05 * self.p_init, 1e3)
                # `count` may be a live Parameter (Pipe multiplicity); the
                # scales are constant floats, so take its numeric value.
                cnt = float(getattr(self.count, "value", self.count))
                self._S_V_cav = cnt * A_value * L_segment_value
                # Cavity growth-rate scale = pipe area times the Joukowsky
                # velocity swing that matches the pressure scale.
                dw_jouk = self._S_p_cav / (rho_ref_s * c_ref_s)
                self._der_Vcav_scale = cnt * A_value * max(dw_jouk, 0.1)
                # Width of the smooth EoS-pressure floor (`_p_eos_cav`).
                self._cav_w = 0.05 * self._S_p_cav

        # N+1 shared faces, each carrying its own (single) closure set.  On the
        # acoustic level EVERY face velocity is a momentum state (transient
        # d(rho*w)/dt inertia -- including the end faces, so pressure waves
        # reflect correctly off the port boundary conditions; see
        # `_inertial_end_faces`); on the other levels `w_j` is algebraic
        # (quasi-steady momentum).
        for j in range(N + 1):
            self.add_component(f'p_{j}', Variable(self.p_init, "Pa"))
            self.add_component(f'h_{j}', Variable(self._h_std, "J/kg"))
            self.add_component(f'M_{j}', Variable(0.0, "kg/s"))
            if self._face_inertia and (0 < j < N or self._inertial_end_faces):
                # A face velocity with inertia is a state: its start value is
                # an initial CONDITION (pinned at t = 0), so the default is
                # rest -- consistent with a closed valve / zero-flow boundary.
                # (0.1 m/s, the Newton start of the algebraic levels, forced an
                # impossible flow through a closed valve: the joint pressure
                # was driven to zero density.)  Seed a flowing start with
                # `seed_state`.
                dv_w = DifferentialVariable(0.0, "m/s")
                dv_w.der_variable.scale = self._der_w_scale
                self.add_component(f'w_{j}', dv_w)
            else:
                self.add_component(f'w_{j}', Variable(0.1, "m/s"))
            self.add_component(f'T_{j}', Variable(293.15, "K", min=0.0))
            self.add_component(f'rho_{j}', Variable(self._rho_std, "kg/m^3", min=0.0))
            self.add_component(f'mu_{j}', Variable(self._mu_std, "Pa*s", min=0.0))
            self.add_component(f'k_{j}', Variable(self._k_std, "W/m/K", min=0.0))

        # Per-cell wall-temperature / heat-diagnostic (+ leak) variables.
        for i in range(N):
            self.add_component(f'T_wall_{i}', Variable(293.15, "K"))
            self.add_component(f'q_inflow_{i}', Variable(0.0, "W"))
            if self.leaky:
                self.add_component(f'm_dot_leak_{i}', Variable(0.0, "kg/s"))

        # Primitive cell-centred thermodynamic state (advective / compressible /
        # acoustic): each cell carries the primary pair `(pc_i, hc_i)` and the
        # EoS-derived `Tc_i`/`rhoc_i`/`kc_i`, plus one axial-diffusion flux
        # `F_diff_j` per face.  `hc_i` is always a differential state (transient
        # energy).  `pc_i` is:
        #   * algebraic on `advective` (pinned by the quasi-steady momentum);
        #   * algebraic on `compressible` too -- the mass storage there is
        #     carried by ONE pipe-level thermodynamic pressure state `p_pipe`
        #     (low-Mach pressure split; see `_declare_primitive`), while the
        #     cells keep the exact quasi-steady spatial profile;
        #   * a per-cell differential state on `acoustic` (resolves waves).
        if self._cell_centered:
            for i in range(N):
                dv_hc = DifferentialVariable(self._h_std, "J/kg")
                # `der_hc` reaches O(h/residence-time) magnitudes during
                # transients; the default scale of 1 makes the Newton step
                # norm demand 1e-8 J/kg/s ABSOLUTE accuracy on it, which
                # property-interpolation noise can hold hostage at small dt
                # (observed as non-convergent +/- 1e-7 flip-flop on water).
                dv_hc.der_variable.scale = self._der_hc_scale
                self.add_component(f'hc_{i}', dv_hc)
                if self._momentum_inertia:
                    dv_pc = DifferentialVariable(self.p_init, "Pa")
                    dv_pc.der_variable.scale = self._der_pc_scale
                    self.add_component(f'pc_{i}', dv_pc)
                else:
                    self.add_component(f'pc_{i}', Variable(self.p_init, "Pa"))
                self.add_component(f'Tc_{i}', Variable(293.15, "K", min=0.0))
                self.add_component(f'rhoc_{i}', Variable(self._rho_std, "kg/m^3", min=0.0))
                self.add_component(f'kc_{i}', Variable(self._k_std, "W/m/K", min=0.0))
                if self.viscoelastic_wall and self._mass_storage:
                    self.add_component(f'eps_ve_{i}', DifferentialVariable(
                        0.0, "1"))
                if self.cavitation:
                    # Discrete vapor-cavity volume (starts closed).  Explicit
                    # scales: the state starts at 0, so the default
                    # max(|init|, 1) would treat a 1 m^3 cavity as "typical".
                    dv_vc = DifferentialVariable(0.0, "m^3",
                                                 scale=self._S_V_cav)
                    dv_vc.der_variable.scale = self._der_Vcav_scale
                    self.add_component(f'V_cav_{i}', dv_vc)
            for j in range(N + 1):
                self.add_component(f'F_diff_{j}', Variable(0.0, "W"))
            # Compressible level: the single pipe-level thermodynamic-pressure
            # state (anchored to the mean cell pressure; drives all storage).
            if self._pressure_split:
                dv_P = DifferentialVariable(self.p_init, "Pa")
                dv_P.der_variable.scale = self._der_P_scale
                self.add_component('p_pipe', dv_P)
            # Wall-physics knobs (live Parameters so the equation templates
            # stay instance-invariant across different wall properties).
            if self.wall_elasticity:
                spec_w = merged_param_specs(type(self))
                self.add_component('wall_E', Parameter(
                    self.wall_E, **spec_w['wall_E'].param_kwargs()))
                self.add_component('wall_e', Parameter(
                    self.wall_e, **spec_w['wall_e'].param_kwargs()))
                self.add_component('wall_c1', Parameter(
                    self.wall_c1, **spec_w['wall_c1'].param_kwargs()))
            if self.unsteady_friction:
                self.add_component('k_uf', Parameter(
                    self.k_uf,
                    **merged_param_specs(type(self))['k_uf'].param_kwargs()))
            if self.viscoelastic_wall and self._mass_storage:
                spec_v = merged_param_specs(type(self))
                self.add_component('J_ve', Parameter(
                    self.J_ve, **spec_v['J_ve'].param_kwargs()))
                self.add_component('tau_ve', Parameter(
                    self.tau_ve, **spec_v['tau_ve'].param_kwargs()))
            if self.cavitation:
                self.add_component('p_vap', Parameter(
                    self.p_vap,
                    **merged_param_specs(type(self))['p_vap'].param_kwargs()))
            self._add_ref_state_params(N)
            self._warn_cell_peclet()

        # Boundary "into me" mass flows = the inlet/outlet port channels.
        self.add_component('m_dot_in', Variable(0.0, "kg/s"))
        self.add_component('m_dot_out', Variable(0.0, "kg/s"))

        self.add_port('inlet', FluidPort_phm(
            self,
            channels={'p': self['p_0'], 'h': self['h_0'], 'm_dot': self['m_dot_in']},
            flow_orientation='in', medium=self.medium))
        self.add_port('outlet', FluidPort_phm(
            self,
            channels={'p': self[f'p_{N}'], 'h': self[f'h_{N}'], 'm_dot': self['m_dot_out']},
            flow_orientation='in', medium=self.medium))

        if self.heat_port:
            for i in range(N):
                self.add_port(f'wall_{i}', ThermalPort_TQ(
                    self,
                    channels={'T': self[f'T_wall_{i}'], 'Q_dot': self[f'q_inflow_{i}']},
                    flow_orientation='in', require_connection=True))
        if self.leaky:
            for i in range(N):
                self.add_port(f'leak_{i}', PermeationPort_pN(
                    self,
                    channels={'p_partial': self[f'p_{i}'],
                              'm_dot_leak': self[f'm_dot_leak_{i}']},
                    flow_orientation='in', require_connection=True))

    def _p_eos_cav(self, p):
        """EoS-side smooth pressure floor at ``p_vap`` (cavitation only).

        The DVCM complementarity keeps the *solution* at ``pc >= p_vap``, but
        Newton ITERATES (and the last few Pa of the smoothed clamp) can still
        graze below the saturation line, where the single-phase property
        partials of a real-fluid backend are undefined (HEOS returns NaN,
        the tabular backends have invalid cells) -- one bad iterate then
        poisons the Jacobian.  Property calls therefore see

            p_eos = p_vap + (x + sqrt(x^2 + w^2))/2,   x = p - p_vap

        (a smooth max, ``w = _cav_w``): identical to ``p`` a few kPa above
        the clamp, floored at ``p_vap + w/2`` below it, exact symbolic
        derivatives everywhere.  The balance equations keep the true ``p``;
        only the EoS lookups are floored, and when the cavity is open the
        cell sits at ``p ~ p_vap`` anyway, so the floor changes nothing
        physical.  Identity when `cavitation` is off."""
        if not self.cavitation:
            return p
        pv = self['p_vap'].symbol
        x = p - pv
        w = self['cav_w'].symbol
        return pv + (x + sp.sqrt(x ** 2 + w ** 2)) / 2

    def _wall_compliance_term(self, rhoci, Dh):
        """Korteweg hoop-compliance contribution to the effective cell
        compressibility ``d(rho*A)/dp / A = rho_p + rho*D*c1/(e*E)``: the wall
        stretches under pressure, enlarging the cross-section (quasi-static --
        the hoop breathing frequency is far above water-hammer frequencies).
        Returns 0 when `wall_elasticity` is off."""
        if not self.wall_elasticity:
            return 0
        E = self['wall_E'].symbol
        e = self['wall_e'].symbol
        c1 = self['wall_c1'].symbol
        return rhoci * Dh * c1 / (e * E)

    def _add_ref_state_params(self, N):
        """Row-scaling references of the cell-centred levels as (derived)
        parameters instead of floats baked into the equations: every pipe's
        rows then share one equation template whatever its size or initial
        state, and the scalings follow changes of the wall parameters.  Same
        values as `_ref_state_floats` (density, compressibility incl. the
        Korteweg wall term, sound speed at ``(p_init, h_std)``)."""
        m = self.medium

        def sym(n):
            return self[n].symbol

        self.add_component('p_ref', Parameter(float(self.p_init), "Pa"))
        self.add_component('h_ref', Parameter(float(self._h_std), "J/kg"))
        self.add_component('V_cell', Parameter(
            (_math.pi * self.D ** 2 / 4.0) * (self.L / N), "m^3"))

        def rho_p():
            e = m.drho_ph_dp(sym('p_ref'), sym('h_ref'))
            if self.wall_elasticity:
                e = e + sym('rho_ref') * self.D * sym('wall_c1') / (sym('wall_e') * sym('wall_E'))
            return sp.Max(e, 1e-7)

        def c_ref():
            den = sym('rho_p_ref') + m.drho_ph_dh(sym('p_ref'), sym('h_ref')) / sym('rho_ref')
            return sp.Piecewise((sp.sqrt(1 / den), den > 0), (1000.0, True))

        self.add_component('rho_ref', ParameterExpression(
            lambda: m.rho_ph(sym('p_ref'), sym('h_ref')), "kg/m^3"))
        self.add_component('rho_p_ref', ParameterExpression(rho_p, "s^2/m^2"))
        self.add_component('c_ref', ParameterExpression(c_ref, "m/s"))
        self.add_component('S_mass', ParameterExpression(
            lambda: 1 / (sym('V_cell') * sym('rho_p_ref'))))
        self.add_component('S_energy', ParameterExpression(
            lambda: 1 / (sym('V_cell') * sym('rho_ref'))))
        if self.cavitation:
            self.add_component('S_p_cav', Parameter(float(self._S_p_cav), "Pa"))
            self.add_component('S_V_cav', Parameter(float(self._S_V_cav), "m^3"))
            self.add_component('cav_w', Parameter(float(self._cav_w), "Pa"))
            self.add_component('tau_cav', ParameterExpression(
                lambda: sym('L_segment') / sym('c_ref'), "s"))

    def _ref_state_floats(self):
        """Reference floats at ``(p_init, h_std)`` for constant residual row
        scaling: ``(rho_ref, rho_p_ref, c_ref)``.  ``rho_p_ref`` includes the
        Korteweg wall compliance when enabled, and ``c_ref`` is the isentropic
        sound speed ``1/sqrt(rho_p + rho_h/rho)`` corrected for the wall (the
        classic elastic-line wave speed)."""
        p0, h0 = self.p_init, self._h_std
        try:
            rho_ref = float(self.medium.eval_rho_ph(p0, h0))
            rho_p = float(self.medium.eval_drho_ph_dp(p0, h0))
            rho_h = float(self.medium.eval_drho_ph_dh(p0, h0))
        except Exception:
            rho_ref, rho_p, rho_h = self._rho_std, 1e-6, 0.0
        rho_p_eff = rho_p
        if self.wall_elasticity:
            rho_p_eff = rho_p + rho_ref * self.D * self.wall_c1 / (
                self.wall_e * self.wall_E)
        if not (rho_p_eff > 0.0):
            rho_p_eff = 1e-7
        denom = rho_p_eff + rho_h / rho_ref
        c_ref = _math.sqrt(1.0 / denom) if denom > 0 else 1000.0
        return rho_ref, rho_p_eff, c_ref

    def _corr_template(self, func, key, args):
        """Evaluate a per-cell/-face correlation hook (``func``) through a cached
        placeholder template so its (expensive) symbolic body is canonicalised
        by sympy only ONCE per call site, not once per cell/face.

        The primitive (cell-centred) levels call ``f_factor_func`` /
        ``dispersion_func`` / ``q_inflow_func`` inside per-cell and per-face
        loops.  Those hooks are pure symbolic functions of their positional args
        (Churchill friction with ``(...)**12/**16/**1.5``, the Taylor blend with
        ``Max/Min``, the Gnielinski Nusselt) whose *structure* depends only on
        the arg count, not the arg values -- so rebuilding them N times re-fires
        sympy's Pow/assumption/Max-Min canonicalisation machinery N times, which
        is the dominant cost of `collect_equations` for the transient levels
        (the static level already sidesteps this via its cell template).

        The first call on a given ``key`` builds ``func(*dummies)`` once and
        caches ``(dummies, expr)``; every call then returns ``expr`` with the
        real args substituted for the dummies under ``sp.evaluate(False)`` -- a
        structural leaf swap that skips re-canonicalisation, exactly mirroring
        the static `declare_equations` template/`xreplace` path.  The dummies are
        fully covered by the substitution map, so none leak into the residuals.
        """
        cache = self.__dict__.setdefault('_corr_tmpl_cache', {})
        entry = cache.get(key)
        if entry is None or len(entry[0]) != len(args):
            dummies = tuple(sp.Dummy() for _ in args)
            expr = sp.sympify(func(*dummies))
            entry = (dummies, expr)
            cache[key] = entry
        dummies, expr = entry
        with sp.evaluate(False):
            return expr.xreplace(dict(zip(dummies, args)))

    def _primitive_cell_real_syms(self, i):
        """Leaf symbols for primitive cell ``i`` (dynamic levels)."""
        d = {
            'pci': self[f'pc_{i}'].symbol,
            'hci': self[f'hc_{i}'].symbol,
            'Tci': self[f'Tc_{i}'].symbol,
            'rhoci': self[f'rhoc_{i}'].symbol,
            'kci': self[f'kc_{i}'].symbol,
            'der_hci': self[f'der_hc_{i}'].symbol,
            'q_inflow': self[f'q_inflow_{i}'].symbol,
            'T_wall': self[f'T_wall_{i}'].symbol,
            'M_in': self[f'M_{i}'].symbol,
            'M_out': self[f'M_{i + 1}'].symbol,
            'h_in': self[f'h_{i}'].symbol,
            'h_out': self[f'h_{i + 1}'].symbol,
            'w_in': self[f'w_{i}'].symbol,
            'w_out': self[f'w_{i + 1}'].symbol,
            'F_in': self[f'F_diff_{i}'].symbol,
            'F_out': self[f'F_diff_{i + 1}'].symbol,
        }
        d['m_dot_leak'] = (self[f'm_dot_leak_{i}'].symbol if self.leaky else None)
        if self._momentum_inertia:
            d['der_pc'] = self[f'der_pc_{i}'].symbol
            if self.cavitation:
                d['V_cav'] = self[f'V_cav_{i}'].symbol
                d['der_V_cav'] = self[f'der_V_cav_{i}'].symbol
        if self.viscoelastic_wall and self._mass_storage:
            d['eps_ve'] = self[f'eps_ve_{i}'].symbol
            d['der_eps_ve'] = self[f'der_eps_ve_{i}'].symbol
        return d

    def _primitive_cell_placeholder_syms(self):
        """Placeholder leaves for one primitive cell, keyed like `_primitive_cell_real_syms`."""
        keys = (
            'pci', 'hci', 'Tci', 'rhoci', 'kci', 'der_hci', 'q_inflow', 'T_wall',
            'M_in', 'M_out', 'h_in', 'h_out', 'w_in', 'w_out', 'F_in', 'F_out',
        )
        d = {k: sp.Symbol(f'__prim_{k}__', real=True) for k in keys}
        d['m_dot_leak'] = (sp.Symbol('__prim_m_dot_leak__', real=True)
                           if self.leaky else None)
        if self._momentum_inertia:
            d['der_pc'] = sp.Symbol('__prim_der_pc__', real=True)
            if self.cavitation:
                d['V_cav'] = sp.Symbol('__prim_V_cav__', real=True)
                d['der_V_cav'] = sp.Symbol('__prim_der_V_cav__', real=True)
        if self.viscoelastic_wall and self._mass_storage:
            d['eps_ve'] = sp.Symbol('__prim_eps_ve__', real=True)
            d['der_eps_ve'] = sp.Symbol('__prim_der_eps_ve__', real=True)
        return d

    def _primitive_diff_real_syms(self, j):
        """Leaf symbols for interior diffusion face ``j`` (1 <= j < N)."""
        return {
            'Fd': self[f'F_diff_{j}'].symbol,
            'Tc_L': self[f'Tc_{j - 1}'].symbol,
            'Tc_R': self[f'Tc_{j}'].symbol,
            'rhoc_L': self[f'rhoc_{j - 1}'].symbol,
            'rhoc_R': self[f'rhoc_{j}'].symbol,
            'kc_L': self[f'kc_{j - 1}'].symbol,
            'kc_R': self[f'kc_{j}'].symbol,
            'w': self[f'w_{j}'].symbol,
            'mu': self[f'mu_{j}'].symbol,
        }

    def _primitive_diff_placeholder_syms(self):
        keys = ('Fd', 'Tc_L', 'Tc_R', 'rhoc_L', 'rhoc_R', 'kc_L', 'kc_R', 'w', 'mu')
        return {k: sp.Symbol(f'__prim_diff_{k}__', real=True) for k in keys}

    def _primitive_diff_residual(self, *, Fd, Tc_L, Tc_R, rhoc_L, rhoc_R, kc_L, kc_R,
                                 w, mu, count, A, L_seg, Dh, cp):
        """Axial diffusion flux at one interior face."""
        rho_f = (rhoc_L + rhoc_R) / 2
        k_f = (kc_L + kc_R) / 2
        alpha_f = k_f / (rho_f * cp)
        nu_f = mu / rho_f
        D_eff = self._corr_template(
            self.dispersion_func, 'disp', (w, Dh, alpha_f, nu_f))
        kappa_eff = rho_f * cp * D_eff
        return Fd + count * A * kappa_eff * (Tc_R - Tc_L) / L_seg

    def _primitive_mom_interior_real_syms(self, j, z, midpoints=True):
        """Leaf symbols for interior face momentum ``j`` (1 <= j < N);
        ``midpoints=False`` leaves out the cell-centre heights ``zL``/``zR``."""
        d = {
            'w': self[f'w_{j}'].symbol,
            'rho': self[f'rho_{j}'].symbol,
            'mu': self[f'mu_{j}'].symbol,
            'pL': self[f'pc_{j - 1}'].symbol,
            'pR': self[f'pc_{j}'].symbol,
        }
        if midpoints:
            d['zL'] = (z[j - 1] + z[j]) / 2
            d['zR'] = (z[j] + z[j + 1]) / 2
        if self._face_inertia:
            d['der_w'] = self[f'der_w_{j}'].symbol
            if self.unsteady_friction:
                d['w_prev'] = self[f'w_{j - 1}'].symbol
                d['w_next'] = self[f'w_{j + 1}'].symbol
        return d

    def _primitive_mom_interior_placeholder_syms(self):
        keys = ['w', 'rho', 'mu', 'pL', 'pR', 'zL', 'zR']
        d = {k: sp.Symbol(f'__prim_mom_{k}__', real=True) for k in keys}
        if self._face_inertia:
            d['der_w'] = sp.Symbol('__prim_mom_der_w__', real=True)
            if self.unsteady_friction:
                d['w_prev'] = sp.Symbol('__prim_mom_w_prev__', real=True)
                d['w_next'] = sp.Symbol('__prim_mom_w_next__', real=True)
        return d

    def _primitive_mom_residual(self, *, w, rho, mu, pL, pR, zL, zR, L_mom, Dh,
                                der_w=None, w_prev=None, w_next=None, c_ref=None,
                                j=None, N=None):
        """Staggered face momentum balance (pressure units).

        This is the pluggable momentum closure for the primitive (dynamic)
        levels: it returns the residual that closes the face velocity ``w`` of
        face ``j`` of an ``N``-cell channel.  The base implementation is the
        distributed duct balance; lumped single-segment devices (valves, pumps)
        override it to substitute a device pressure/flow law on the boundary
        faces (the face index ``j`` and cell count ``N`` are supplied so an
        override can identify the face and reach ``self[f'M_{j}']``).  ``j`` /
        ``N`` are unused by the base duct balance.  Interior faces reuse a
        single template, so a ``j``-dependent override must be restricted to
        ``N == 1`` devices (whose only faces are the two directly-built end
        faces)."""
        Re = rho * abs(w) * Dh / mu + 1
        f = self._corr_template(self.f_factor_func, 'f', (Re, self.epsilon, Dh))
        dp_fric = f * (L_mom / Dh) * _dynamic_pressure(rho, w, mu, Dh)
        dp_grav = G_const * (zR - zL) * rho
        if self._face_inertia and der_w is not None:
            dp_uf = 0
            if self.unsteady_friction:
                k_uf = self['k_uf'].symbol
                dwdx = (w_next - w_prev) / (2 * L_mom)
                sgn_w = w / sp.sqrt(w ** 2 + 1e-6)
                dp_uf = k_uf * rho * L_mom * (der_w + c_ref * sgn_w * dwdx)
            return rho * L_mom * der_w - (pL - pR - dp_fric - dp_grav - dp_uf)
        return pL - pR - dp_fric - dp_grav

    def _primitive_cell_residuals(self, *, pci, hci, Tci, rhoci, kci, der_hci,
                                  q_inflow, T_wall, M_in, M_out, h_in, h_out,
                                  w_in, w_out, F_in, F_out,
                                  m_dot_leak=None, der_pc=None, V_cav=None,
                                  der_V_cav=None, eps_ve=None, der_eps_ve=None,
                                  V_cell, area_conv, Dh, count, cp,
                                  T_ph, rho_ph, mu_ph, k_ph, drho_dp, drho_dh,
                                  S_mass, S_energy, c_ref, N):
        """Primitive cell-centred residuals as a pure function of leaf symbols."""
        eqs = []
        pei = self._p_eos_cav(pci)
        eqs.append(rhoci - rho_ph(pei, hci))
        eqs.append(Tci - T_ph(pei, hci))
        eqs.append(kci - k_ph(pei, hci))

        m_dot_in = M_in
        m_dot_out = -M_out
        cont = m_dot_in + m_dot_out
        if self.leaky:
            cont = cont + m_dot_leak

        rho_p = drho_dp(pei, hci)
        rho_h = drho_dh(pei, hci)
        rho_p_eff = rho_p + self._wall_compliance_term(rhoci, Dh)

        muci = mu_ph(pei, hci)
        w_avg = (w_in + w_out) / 2
        Re_cell = rhoci * abs(w_avg) * Dh / muci + 1
        f_cell = self._corr_template(
            self.f_factor_func, 'f', (Re_cell, self.epsilon, Dh))
        q = self._corr_template(
            self.q_inflow_func, 'q',
            (w_avg, pci, hci, rhoci, Tci, muci, kci,
             f_cell, T_wall, Dh, area_conv))
        flux = (m_dot_in * (h_in + w_in ** 2 / 2)
                + m_dot_out * (h_out + w_out ** 2 / 2)
                + _heat_term(q, q_inflow) + F_in - F_out)
        if self.leaky:
            flux = flux + m_dot_leak * hci

        ve_storage = 0
        if self.viscoelastic_wall and self._mass_storage:
            J = self['J_ve'].symbol
            tau = self['tau_ve'].symbol
            eqs.append(tau * der_eps_ve + eps_ve - J * (pci - self.p_init))
            ve_storage = 2 * rhoci * der_eps_ve

        if self._momentum_inertia:
            cav_storage = 0
            if self.cavitation:
                cav_storage = rhoci * der_V_cav
            mass_row = (V_cell * (rho_p_eff * der_pc + rho_h * der_hci
                                  + ve_storage) - cav_storage - cont)
            eqs.append(S_mass * mass_row)
            dU_dt = V_cell * ((rho_p * hci - 1) * der_pc
                              + (rho_h * hci + rhoci) * der_hci)
            if self.cavitation:
                dU_dt = dU_dt - rhoci * hci * der_V_cav
            eqs.append(S_energy * (dU_dt - flux))
            if self.cavitation:
                S_p_cav, S_V_cav = self['S_p_cav'].symbol, self['S_V_cav'].symbol
                a_cav = (pci - self['p_vap'].symbol) / S_p_cav
                b_cav = V_cav / S_V_cav
                r_cav = sp.sqrt(a_cav ** 2 + b_cav ** 2 + self.cav_eps ** 2)
                phi = a_cav + b_cav - r_cav
                dphi_dt = ((1 - a_cav / r_cav) * der_pc / S_p_cav
                           + (1 - b_cav / r_cav) * der_V_cav / S_V_cav)
                tau_cav = self['tau_cav'].symbol
                eqs.append(phi + tau_cav * dphi_dt)
        elif self._pressure_split:
            der_P = self['der_p_pipe'].symbol
            eqs.append(V_cell * (rho_p_eff * der_P + rho_h * der_hci
                                 + ve_storage) - cont)
            dU_dt = V_cell * ((rho_p * hci - 1) * der_P
                              + (rho_h * hci + rhoci) * der_hci)
            eqs.append(dU_dt - flux)
        else:
            eqs.append(cont)
            dU_dt = V_cell * (rho_h * hci + rhoci) * der_hci
            eqs.append(dU_dt - flux)
        eqs.append(q_inflow - q)
        if not self.heat_port:
            eqs.append(T_wall - Tci)
        return eqs

    def _declare_primitive(self, eqs, N, count, A_face, P_face, L_seg,
                           T_ph, rho_ph, mu_ph, k_ph):
        """Unified primitive-``(p, h)`` residuals for the three dynamic levels.

        Each cell carries the primary pair ``(pc_i, hc_i)`` (plus EoS closures
        for ``Tc_i``/``rhoc_i``/``kc_i``); interior face pressures are the mean of
        the two adjacent cell pressures; face enthalpies are the upwind
        reconstruction; axial diffusion is the compact cell-temperature Laplacian;
        and momentum is a **staggered face** balance relating each face velocity
        ``w_j`` to the adjacent cell-pressure drop (half a cell to the port
        pressures at the ends).  Using the cell-to-cell pressure gradient
        directly keeps the pressure-velocity coupling free of the odd-even
        (checkerboard) mode.  Each level adds one storage mechanism:

        * ``advective`` -- transient energy only.  Quasi-steady mass
          (``M_i - M_{i+1} = 0`` per cell) and momentum; ``pc_i`` algebraic.

        * ``compressible`` -- + mass storage via the **low-Mach pressure split**
          (Paolucci 1982; Majda & Sethian 1985; the single-pressure-state
          structure of ThermoPower's ``Flow1D``, Casella 2006): ONE pipe-level
          thermodynamic pressure state ``p_pipe`` (anchored to the mean cell
          pressure) carries the pressure *dynamics*, while the cells keep the
          exact quasi-steady spatial *profile* ``pc_i`` from the staggered
          momentum (friction + gravity), so the EoS sees the correct local
          pressure.  The mass balance per cell is
          ``V*(rho_p*dp_pipe/dt + rho_h*dhc_i/dt) = M_i - M_{i+1}`` (+leak),
          which lets the flow field go non-uniform as the fluid stores/releases
          mass -- WITHOUT a per-cell acoustic pressure mode.  This designs out
          the singular low-Mach coupling (a per-cell pressure backed by the
          tiny compressive storage ``V*rho_p``): the only pressure DOF is
          pinned algebraically by the momentum profile, so the level is
          well-conditioned for gas, subcooled liquid AND the HEM dome alike.
          The neglected ``d(delta_p_i)/dt`` storage is O(dp_friction/p) --
          second-order small.  Acoustics are filtered by construction.

        * ``acoustic`` -- per-cell ``pc_i`` differential states AND transient
          momentum ``rho*L*dw_j/dt`` on EVERY face (end faces included, so
          waves reflect correctly off the port boundary conditions): the full
          1-D compressible staggered semi-implicit structure (RELAP5 family;
          Casulli-type), resolving pressure-wave propagation (water hammer).
          The mass/energy rows are scaled by constant reference factors
          ``1/(V*rho_p_ref)`` / ``1/V`` and the momentum row is written in
          pressure units, so the Jacobian stays numerically well-conditioned
          in every regime (the raw conservative rows leave ``dpc/dt`` with a
          ~1e-10 coefficient, which is what previously made the per-cell
          scheme rank-deficient in float64).

        Optional wall physics (all levels with mass storage):
        `wall_elasticity` (Korteweg hoop compliance -- adds
        ``rho*D*c1/(e*E)`` to the effective compressibility, lowering the wave
        speed to the elastic-line value), `viscoelastic_wall` (Kelvin-Voigt
        retarded strain state per cell, for polymer pipes) and, on the
        acoustic momentum, `unsteady_friction` (Brunone instantaneous-
        acceleration model).

        Optional column separation (`cavitation`, acoustic only): per-cell
        discrete vapor-cavity volume ``V_cav_i`` displacing liquid storage
        ``rho*dV_cav/dt`` in the mass balance, closed by the smoothed
        Fischer-Burmeister complementarity ``(pc_i - p_vap) >= 0 _|_
        V_cav_i >= 0`` -- the implicit-FV analogue of the classic DVCM/DGCM
        (Wylie & Streeter; Bergant & Simpson 1999).  The clamp keeps the
        liquid EoS out of the two-phase dome, so the acoustic Jacobian stays
        well-conditioned straight through cavitation and cavity collapse.
        """
        hc = [self[f'hc_{i}'].symbol for i in range(N)]
        pc = [self[f'pc_{i}'].symbol for i in range(N)]
        z = [self[f'z_{j}'].symbol for j in range(N + 1)]
        cp = self._cp_std
        # Per-cell / per-face geometry.  Uniform bore: single shared symbols
        # (so the templates below stay byte-identical to the historical
        # single-`A` element).  Variable area: each cell's volume / wetted
        # area / hydraulic diameter is the mean of its two bounding faces, and
        # the interior diffusion / momentum faces use the shared-face area and
        # Dh directly.
        if self._variable_area:
            cell_A = [(A_face[i] + A_face[i + 1]) / 2 for i in range(N)]
            cell_P = [(P_face[i] + P_face[i + 1]) / 2 for i in range(N)]
            cell_Dh = [4 * cell_A[i] / cell_P[i] for i in range(N)]
            V_cell_i = [count * cell_A[i] * L_seg for i in range(N)]
            area_conv_i = [count * cell_P[i] * L_seg for i in range(N)]
            face_Dh = [4 * A_face[j] / P_face[j] for j in range(N + 1)]
        else:
            A = A_face[0]
            P = P_face[0]
            Dh = 4 * A / P
            V_cell = count * A * L_seg
            area_conv = count * P * L_seg
        # Symbolic density partials for the primitive chain rule (HEM-smoothed
        # variants inside the dome).  Both `rho_p` and `rho_h` expose consistent
        # second derivatives, so the Newton Jacobian of the cell balances is
        # exact.
        if self.multiphase == "HEM":
            drho_dp = self.medium.drho_ph_hem_dp
            drho_dh = self.medium.drho_ph_hem_dh
        else:
            drho_dp = self.medium.drho_ph_dp
            drho_dh = self.medium.drho_ph_dh

        # Constant reference floats for residual row scaling (acoustic) and the
        # Brunone convective term.  Constant scalars multiply whole residual
        # rows, so they change nothing about the solution manifold -- they only
        # equilibrate the Jacobian.
        S_mass = self['S_mass'].symbol          # derived parameters
        S_energy = self['S_energy'].symbol      # (`_add_ref_state_params`)
        c_ref = self['c_ref'].symbol

        def cell_z(i):
            return (z[i] + z[i + 1]) / 2

        # Face enthalpy reconstruction (interior + outlet); `h_0` stays the free
        # inlet port input.  Faces with the same stencil (cell offsets relative
        # to the face; they differ only near the channel ends) share one
        # template, renamed per face.
        recon_tpl = {}
        for j in range(1, N + 1):
            h_j = self[f'h_{j}'].symbol
            M_j = self[f'M_{j}'].symbol
            if N == 1:
                eqs.append(h_j - self._face_h_recon(j, hc))
                continue
            offs, key = self._face_h_cells(j)
            tpl = recon_tpl.get(key)
            if tpl is None:
                ref_cells = {o: sp.Symbol(f'__recon_hc_{o - j}__', real=True)
                             for o in offs}
                ref_h = sp.Symbol('__recon_h__', real=True)
                ref_M = sp.Symbol('__recon_M__', real=True)
                local = [ref_cells.get(i) for i in range(N)]
                expr = ref_h - self._face_h_recon(j, local, M_j=ref_M)
                tpl = recon_tpl[key] = (CellTemplate([expr]), ref_h, ref_M,
                                        [ref_cells[o] for o in offs])
            ctpl, ref_h, ref_M, ref_list = tpl
            mapping = {ref_h: h_j, ref_M: M_j}
            for o, r in zip(offs, ref_list):
                mapping[r] = hc[o]
            eqs.extend(ctpl.rename(mapping))

        # Interior face pressure = mean of the two adjacent cell pressures.
        # (`p_0` / `p_N` are the inlet / outlet port pressures.)
        if N > 1:
            pf = [sp.Symbol(f'__pface_{k}__', real=True) for k in range(3)]
            p_tpl = CellTemplate([pf[0] - (pf[1] + pf[2]) / 2])
            for j in range(1, N):
                eqs.extend(p_tpl.rename({pf[0]: self[f'p_{j}'].symbol,
                                         pf[1]: pc[j - 1], pf[2]: pc[j]}))

        # Axial diffusion fluxes: compact cell-temperature Laplacian (ends
        # insulated).
        for j in range(N + 1):
            if j == 0 or j == N:
                eqs.append(self[f'F_diff_{j}'].symbol)
        if N > 1 and self._variable_area:
            # Interior face j carries its own shared-face area / Dh (no shared
            # template -- variable-area ducts are short).
            for j in range(1, N):
                real = self._primitive_diff_real_syms(j)
                eqs.append(self._primitive_diff_residual(
                    count=count, A=A_face[j], L_seg=L_seg, Dh=face_Dh[j],
                    cp=cp, **real))
        elif N > 1:
            diff_ref = self._primitive_diff_placeholder_syms()
            diff_tpl = CellTemplate([self._primitive_diff_residual(
                count=count, A=A, L_seg=L_seg, Dh=Dh, cp=cp, **diff_ref)])
            for j in range(1, N):
                real = self._primitive_diff_real_syms(j)
                mapping = {ph: real[k] for k, ph in diff_ref.items()}
                eqs.extend(diff_tpl.rename(mapping))
        elif N == 1:
            pass  # only insulated end faces (already zeroed above)

        # Per-cell EoS closures + energy (+ optional mass) balances.
        cell_kw = dict(
            count=count, cp=cp,
            T_ph=T_ph, rho_ph=rho_ph, mu_ph=mu_ph, k_ph=k_ph,
            drho_dp=drho_dp, drho_dh=drho_dh,
            S_mass=S_mass, S_energy=S_energy, c_ref=c_ref, N=N)
        if self._variable_area:
            for i in range(N):
                real = self._primitive_cell_real_syms(i)
                eqs.extend(self._primitive_cell_residuals(
                    **real, V_cell=V_cell_i[i], area_conv=area_conv_i[i],
                    Dh=cell_Dh[i], **cell_kw))
        elif N == 1:
            real = self._primitive_cell_real_syms(0)
            eqs.extend(self._primitive_cell_residuals(
                **real, V_cell=V_cell, area_conv=area_conv, Dh=Dh, **cell_kw))
        else:
            ref = self._primitive_cell_placeholder_syms()
            cell_tpl = CellTemplate(self._primitive_cell_residuals(
                **ref, V_cell=V_cell, area_conv=area_conv, Dh=Dh, **cell_kw))
            for i in range(N):
                real = self._primitive_cell_real_syms(i)
                mapping = {ph: real[k] for k, ph in ref.items()
                           if real.get(k) is not None}
                eqs.extend(cell_tpl.rename(mapping))

        # Compressible level: anchor the pipe-level thermodynamic pressure to
        # the mean cell pressure.  `p_pipe` is thereby pinned ALGEBRAICALLY by
        # the momentum profile (a Dirichlet-like anchor through the ports), so
        # its time derivative is a well-conditioned numerical derivative -- the
        # pressure level is never left floating on the tiny compressive
        # storage.  (Anchoring to the outlet port pressure directly is
        # structurally fragile: with a fixed-pressure outlet the anchor row
        # collapses against the boundary equation during trivial reduction.)
        if self._pressure_split:
            eqs.append(self['p_pipe'].symbol - sum(pc) / N)

        # Staggered face momentum: drive w_j from the adjacent cell-pressure
        # drop (half a cell to the port pressures at the ends).  Quasi-steady
        # duct friction on `advective`/`compressible`; on `acoustic` EVERY face
        # carries the transient inertia `rho*L*dw/dt = -dp/dx - friction +
        # gravity` (the classic water-hammer momentum equation, in PRESSURE
        # units so the pressure coupling keeps O(1) Jacobian rows).
        half_L = L_seg / 2
        # End faces (only two; build directly).
        for j in (0, N):
            if j == 0:
                pL, pR = self['p_0'].symbol, pc[0]
                zL, zR = z[0], cell_z(0)
                L_mom = half_L
            else:
                pL, pR = pc[N - 1], self[f'p_{N}'].symbol
                zL, zR = cell_z(N - 1), z[N]
                L_mom = half_L
            w_j = self[f'w_{j}'].symbol
            rho_f = self[f'rho_{j}'].symbol
            mu_f = self[f'mu_{j}'].symbol
            Dh_j = face_Dh[j] if self._variable_area else Dh
            mom_kw = dict(w=w_j, rho=rho_f, mu=mu_f, pL=pL, pR=pR,
                          zL=zL, zR=zR, L_mom=L_mom, Dh=Dh_j, c_ref=c_ref,
                          j=j, N=N)
            if self._face_inertia and self._inertial_end_faces:
                mom_kw['der_w'] = self[f'der_w_{j}'].symbol
                if self.unsteady_friction:
                    if j == 0:
                        mom_kw['w_prev'] = w_j
                        mom_kw['w_next'] = self['w_1'].symbol
                    else:
                        mom_kw['w_prev'] = self[f'w_{N - 1}'].symbol
                        mom_kw['w_next'] = w_j
            eqs.append(self._primitive_mom_residual(**mom_kw))
        # Interior faces.
        if N > 1 and self._variable_area:
            for j in range(1, N):
                real = self._primitive_mom_interior_real_syms(j, z)
                eqs.append(self._primitive_mom_residual(
                    L_mom=L_seg, Dh=face_Dh[j], c_ref=c_ref, j=j, N=N, **real))
        elif N > 1:
            # One template, rename leaves per face.
            # The cell-centre heights enter as (z_a + z_b)/2, (z_b + z_c)/2 of
            # three face-height placeholders, so each face renames symbols
            # only (no per-face SymPy midpoint).
            mom_ref = self._primitive_mom_interior_placeholder_syms()
            zph = [sp.Symbol(f'__prim_mom_z{k}__', real=True) for k in range(3)]
            mom_kw = {k: v for k, v in mom_ref.items() if k not in ('zL', 'zR')}
            mom_tpl = CellTemplate([self._primitive_mom_residual(
                L_mom=L_seg, Dh=Dh, c_ref=c_ref, zL=(zph[0] + zph[1]) / 2,
                zR=(zph[1] + zph[2]) / 2, **mom_kw)])
            for j in range(1, N):
                real = self._primitive_mom_interior_real_syms(j, z, midpoints=False)
                mapping = {ph: real[k] for k, ph in mom_kw.items()
                           if real.get(k) is not None}
                mapping[zph[0]] = z[j - 1]
                mapping[zph[1]] = z[j]
                mapping[zph[2]] = z[j + 1]
                eqs.extend(mom_tpl.rename(mapping))

        return eqs

    def declare_equations(self):
        N = self.N
        count = self['count'].symbol
        A = self['A'].symbol
        P = self['P'].symbol
        L_seg = self['L_segment'].symbol
        Dh = 4 * A / P
        # Per-face flow area / perimeter.  Uniform bore: every face is the same
        # `A`/`P` symbol (so the templates below are byte-identical to the
        # historical single-`A` element).  Variable area: each face carries its
        # own `A_face_j`/`P_face_j`, so the mass-flow closure, cell volumes,
        # wetted areas and hydraulic diameters all follow the taper.
        if self._variable_area:
            A_face = [self[f'A_face_{j}'].symbol for j in range(N + 1)]
            P_face = [self[f'P_face_{j}'].symbol for j in range(N + 1)]
        else:
            A_face = [A] * (N + 1)
            P_face = [P] * (N + 1)
        T_ph, rho_ph, mu_ph, k_ph = self._property_funcs()
        eqs = []

        # --- per-face closures (ONE set per shared face) --------------------
        # Built once on placeholders and renamed per face (N > 1): building
        # the property calls per face was a large part of `collect_equations`
        # for long pipes.
        face_keys = ('p', 'h', 'M', 'w', 'T', 'rho', 'mu', 'k')

        def face_closures(p, h, M, w, T, rho, mu, k, A_j):
            # Face EoS lookups get the same (cavitation-only) smooth pressure
            # floor as the cells (`_p_eos_cav`; identity otherwise).
            pe = self._p_eos_cav(p)
            return [M - count * rho * A_j * w,
                    T - T_ph(pe, h),
                    rho - rho_ph(pe, h),
                    mu - mu_ph(pe, h),
                    k - k_ph(pe, h)]

        if N > 1:
            face_ref = {f: sp.Symbol(f'__face_{f}__', real=True) for f in face_keys}
            face_ref['A_j'] = sp.Symbol('__face_A__', real=True)
            face_tpl = CellTemplate(face_closures(**face_ref))
            for j in range(N + 1):
                mapping = {face_ref[f]: self[f'{f}_{j}'].symbol for f in face_keys}
                mapping[face_ref['A_j']] = A_face[j]
                eqs.extend(face_tpl.rename(mapping))
        else:
            for j in range(N + 1):
                eqs.extend(face_closures(
                    **{f: self[f'{f}_{j}'].symbol for f in face_keys},
                    A_j=A_face[j]))

        # Boundary into-me flows (inlet/outlet port channels).
        eqs.append(self['m_dot_in'].symbol - self['M_0'].symbol)
        eqs.append(self['m_dot_out'].symbol + self[f'M_{N}'].symbol)

        # --- dynamic levels: one primitive (p, h) cell-centred scheme -------
        # The advective / compressible / acoustic levels all share the primitive
        # formulation (staggered momentum, upwind face-enthalpy reconstruction,
        # axial diffusion) and differ in the storage mechanism: none / one
        # pipe-level pressure state (low-Mach split) / per-cell pressure +
        # all-face momentum inertia.  Per-cell and per-face residuals are
        # structurally identical across cells/faces (only leaf symbols differ),
        # so they are built once on placeholders and renamed per instance --
        # mirroring the static-level template path.
        if self._cell_centered:
            return self._declare_primitive(
                eqs, N, count, A_face, P_face, L_seg, T_ph, rho_ph, mu_ph, k_ph)

        # --- variable-area static path ------------------------------------
        # Each cell carries its own inlet/outlet face areas (a taper), so there
        # is no shared template to amortise -- build the cells directly.  These
        # elements are short (a fitting / nozzle / injector), so this is cheap
        # and keeps the uniform template path below untouched.
        if self._variable_area:
            for i in range(N):
                A_in = A_face[i]
                A_out = A_face[i + 1]
                P_avg = (P_face[i] + P_face[i + 1]) / 2
                Dh_cell = 4 * ((A_in + A_out) / 2) / P_avg
                eqs.extend(self._cell_residuals(
                    i, A_in=A_in, A_out=A_out, P_avg=P_avg, L_seg=L_seg,
                    count=count, Dh=Dh_cell, **self._cell_real_syms(i)))
            return eqs

        # --- per-cell balances (static level only) ------------------------
        # The N cells are structurally identical -- same correlations, only the
        # per-cell leaf symbols differ.  Building each from scratch re-fires
        # sympy's assumption + Max/Min canonicalisation machinery N times, which
        # is the dominant cost of `collect_equations` for long pipes.  Instead
        # build ONE cell on placeholder symbols and rename its leaves per cell.
        #
        # The rename is a pure symbol->symbol swap, done under
        # `sp.evaluate(False)`: the template is already canonical so no
        # re-evaluation is needed.  This is ~20x faster than rebuilding -- and,
        # crucially, a *plain* `xreplace` (evaluate on) is actually SLOWER than
        # rebuilding because it reconstructs every parent node and pays the full
        # canonicalisation cost again.  For N == 1 (valves) there is nothing to
        # amortise, and valve hooks read per-cell symbols directly, so just
        # build the single cell normally.
        if N == 1:
            eqs.extend(self._cell_residuals(
                0, A_in=A, A_out=A, P_avg=P, L_seg=L_seg, count=count, Dh=Dh,
                **self._cell_real_syms(0)))
            return eqs

        ref = self._cell_placeholder_syms()
        template = CellTemplate(self._cell_residuals(
            0, A_in=A, A_out=A, P_avg=P, L_seg=L_seg, count=count, Dh=Dh, **ref))
        for i in range(N):
            real = self._cell_real_syms(i)
            mapping = {ph: real[k] for k, ph in ref.items()
                       if real[k] is not None}
            eqs.extend(template.rename(mapping))
        return eqs

    #: Per-cell residual symbol fields whose ``in``/``out`` ends map to faces
    #: ``stem_{i}`` / ``stem_{i+1}`` (used to remap a cell template onto each
    #: cell's own symbols).
    _CELL_FACE_FIELDS = (
        ('p_in', 'p_out', 'p'), ('h_in', 'h_out', 'h'),
        ('w_in', 'w_out', 'w'), ('rho_in', 'rho_out', 'rho'),
        ('mu_in', 'mu_out', 'mu'), ('k_in', 'k_out', 'k'),
        ('T_in', 'T_out', 'T'), ('M_in', 'M_out', 'M'),
    )

    def _cell_real_syms(self, i):
        """The actual leaf symbols for cell ``i`` keyed by residual field.

        Static level uses this for the face-nodal template; dynamic
        (cell-centred) levels use `_primitive_cell_real_syms` instead.
        """
        d = {}
        for k_in, k_out, stem in self._CELL_FACE_FIELDS:
            d[k_in] = self[f'{stem}_{i}'].symbol
            d[k_out] = self[f'{stem}_{i + 1}'].symbol
        d['z_in'] = self[f'z_{i}'].symbol
        d['z_out'] = self[f'z_{i + 1}'].symbol
        d['T_wall'] = self[f'T_wall_{i}'].symbol
        d['q_inflow'] = self[f'q_inflow_{i}'].symbol
        d['m_dot_leak'] = self[f'm_dot_leak_{i}'].symbol if self.leaky else None
        return d

    def _cell_placeholder_syms(self):
        """Fresh placeholder symbols for one cell, keyed like `_cell_real_syms`.

        ``m_dot_leak`` is ``None`` when the channel is not leaky so it is never
        referenced by `_cell_residuals` and never enters the rename map.
        """
        keys = [k for pair in self._CELL_FACE_FIELDS for k in pair[:2]]
        keys += ['z_in', 'z_out', 'T_wall', 'q_inflow']
        d = {k: sp.Symbol(f'__cell_{k}__', real=True) for k in keys}
        d['m_dot_leak'] = (sp.Symbol('__cell_m_dot_leak__', real=True)
                           if self.leaky else None)
        return d

    def _cell_residuals(self, cell, *, p_in, p_out, h_in, h_out, w_in, w_out,
                        rho_in, rho_out, mu_in, mu_out, k_in, k_out, T_in, T_out,
                        M_in, M_out, z_in, z_out, T_wall, q_inflow, m_dot_leak,
                        A_in, A_out, P_avg, L_seg, count, Dh):
        """Static-level residuals for a single cell as a pure function of its
        symbols.

        Shared by the direct (N == 1) path and the template build; expressed in
        terms of the passed symbols so the same code serves real and
        placeholder symbols.  Per-cell hooks (`f_factor_func`,
        `q_inflow_func`, `_momentum_eq`) must be pure functions of their
        arguments for the template rename to be valid (true for the base
        channel; the valve subclasses are N == 1 and take the direct path).

        ``A_in``/``A_out`` are the inlet/outlet **face** flow areas: they are the
        same symbol for a uniform bore (byte-identical to the historical single
        ``A``) and differ for a variable-area cell, where the momentum balance
        ``p_in*A_in - p_out*A_out - m_dot*(w_out-w_in) - ...`` then carries the
        full reversible (Bernoulli) area-change relation.
        """
        w_eps = 1e-4
        m_eps = 1e-6

        # "flow into me" mapping for this cell.
        m_dot_in = M_in
        m_dot_out = -M_out

        rho_avg = (rho_in + rho_out) / 2
        mu_avg = (mu_in + mu_out) / 2
        k_avg = (k_in + k_out) / 2
        w_avg = (w_in + w_out) / 2
        A_avg = (A_in + A_out) / 2
        m_dot_avg = (m_dot_in - m_dot_out) / 2
        p_avg = (p_in + p_out) / 2
        h_avg = (h_in + h_out) / 2
        T_avg = (T_in + T_out) / 2
        Dh_avg = Dh
        Re_avg = rho_avg * abs(w_avg) * Dh_avg / mu_avg + 1

        eqs = []
        # continuity
        cont = m_dot_in + m_dot_out
        if self.leaky:
            cont = cont + m_dot_leak
        eqs.append(cont)

        # momentum
        f_avg = self.f_factor_func(Re_avg, self.epsilon, Dh_avg)
        eqs.append(self._momentum_eq(
            cell, p_in=p_in, p_out=p_out, A_in=A_in, A_out=A_out, A_avg=A_avg,
            rho_avg=rho_avg, w_in=w_in, w_out=w_out, w_avg=w_avg,
            m_dot_avg=m_dot_avg, f_avg=f_avg, Dh_avg=Dh_avg, L=L_seg,
            z_in=z_in, z_out=z_out, mu_avg=mu_avg))

        # energy (quasi-steady, static level)
        area_conv = count * P_avg * L_seg
        q = self.q_inflow_func(
            w_avg, p_avg, h_avg, rho_avg, T_avg, mu_avg, k_avg,
            f_avg, T_wall, Dh_avg, area_conv)
        sign_w = w_avg / sp.sqrt(w_avg ** 2 + w_eps ** 2)
        m_dot_reg = sp.sqrt(m_dot_avg ** 2 + m_eps ** 2)
        q_specific = sign_w * q / m_dot_reg
        eqs.append(h_in + w_in ** 2 / 2 + q_specific - (h_out + w_out ** 2 / 2))
        eqs.append(q_inflow - q)

        if not self.heat_port:
            eqs.append(T_wall - T_avg)
        return eqs

    @property
    def segment_wall_ports(self):
        if not self.heat_port:
            raise AttributeError(
                "SegmentedChannel was built with heat_port=False; it has no "
                "segment wall ports. Pass heat_port=True to expose them.")
        return [self.ports[f'wall_{i}'] for i in range(self.N)]

    @property
    def segment_leak_ports(self):
        if not self.leaky:
            raise AttributeError(
                "SegmentedChannel was built with leaky=False; it has no segment "
                "leak ports. Pass leaky=True to expose them.")
        return [self.ports[f'leak_{i}'] for i in range(self.N)]


class AdiabaticPump(TwoPortSegment):
    #TODO: make it into real pupm with a real friction
    # model and make the izoentropic case a special case of real pump.
    """Adiabatic pump segment using a custom friction model `f = a_iz / (Re*Dh)`."""

    UI_ICON = "pump.svg"

    def __init__(self, medium: CoolPropMedium, A_in, A_out, P_in, P_out, z_in, z_out):
        super().__init__(medium, A_in, A_out, P_in, P_out, z_in, z_out, 1, 0.0, self.get_f_from_a_iz, self.get_q_inflow)
        self.adiabatic = True

    def get_q_inflow(self, w, p, h, rho, T, mu, k, fr, T_wall, Dh, area):
        return 0.0

    def get_f_from_a_iz(self, Re_avg, epsilon, Dh_avg):
        return self['a_iz'].symbol / (Re_avg * Dh_avg)

    def declare_components(self):
        super().declare_components()
        self.add_component('a_iz', Variable(0.0, "W"))


#: `ThrottleValve.flow_law` sizing formulations.
VALVE_FLOW_LAWS = ("liquid", "gas")
#: Earlier names of the flow laws, still accepted (old saved specs).
VALVE_FLOW_LAW_ALIASES = {"incompressible": "liquid", "compressible": "gas"}


def _smooth_bore_friction(Re):
    """Friction factor of a hydraulically smooth bore (Petukhov), the one the
    Gnielinski correlation was fitted with.

    For the HEAT TRANSFER of cells without wall friction (valves, fittings).
    With a factor of 0 the turbulent Nusselt number is 0 as well: the wall is
    cut off from the fluid, and a wall node without thermal mass has no
    equation left that determines its temperature (singular matrix).  Held at
    its Re = 2300 value below that, where the laminar Nusselt number applies.
    """
    return (0.79 * sp.log(sp.Max(Re, 2300.0)) - 1.64) ** -2


class ThrottleValve(SegmentedChannel):
    """Control valve: a throttle sized by the metric flow coefficient ``Kv``
    and driven by a 0..1 ``opening`` signal.  One class for liquids and gases
    (``flow_law``) at every dynamic level (``dynamic``).

    Flow laws (old names ``"incompressible"`` / ``"compressible"`` are still
    accepted as ``"liquid"`` / ``"gas"``)
    ---------------------------------------------------------------------
    ``flow_law="liquid"`` -- liquid / low-Mach Kv law::

        m_dot = (theta^n * Kv / 36000) * sign(dp) * sqrt(rho * |dp_eff|)

    (Kv in m^3/h of water at 1 bar: Kv=1, rho=1000, dp=1 bar gives 0.2778
    kg/s).  Optional LIQUID CHOKING (ISA 75.01 / IEC 60534-2-1), enabled by
    ``p_vap``: ``dp_eff = min(dp, FL^2 * (p_up - FF*p_vap))`` -- the downstream
    pressure no longer influences the flow once the vena contracta flashes;
    the upstream density is used (combine with ``multiphase="HEM"`` so a
    two-phase outlet stays dome-safe).

    ``flow_law="gas"`` -- gas law with the IEC 60534-2-1 expansion
    factor and choking::

        x = |dp| / p_up,  x_eff = min(x, (gamma/1.4)*xT)
        Y = 1 - x_eff / (3*(gamma/1.4)*xT)
        m_dot = sign(dp) * (theta^n*Kv/36000) * Y * sqrt(rho_up * x_eff*p_up)

    reducing to the liquid law as ``x -> 0``.  ``n = trim_exp`` is the
    inherent trim characteristic for both laws (1 = linear; ~2-3 approximates
    a ball / segment valve whose coefficient collapses near closing).  Every
    clamp and upstream selection uses smooth min/max (``p_eps``) and
    ``sign(dp)*sqrt(|dp|)`` is regularised by ``dp_eps``, so the Jacobian is
    smooth through flow reversal and the onset of choking.

    Dynamic levels
    --------------
    * ``static`` -- a pure throttle: one cell, the law between the two port
      faces through the `_momentum_eq` hook (quasi-steady, no holdup).
    * ``advective`` / ``compressible`` -- one body volume (``L_body`` long)
      with mass / energy storage.  The plain liquid law is split over the two
      faces of the cell (each a copy scaled by ``sqrt(2)``, so the series
      reproduces the lumped drop).  Laws that saturate (gas expansion factor,
      liquid choking) cannot be split, so the law sits on the inlet face and
      the outlet face is an open connection: the body volume is downstream of
      the throttle.
    * ``acoustic`` -- an inlet and an outlet cavity (half the body volume each)
      with the throttle between them; the port faces are open connections.
      Every port then sits on a pressure-storing volume, so an acoustic pipe
      (inertial end faces) meets a determined pressure at any opening, fully
      closed included.

    Built on `SegmentedChannel`, so continuity, the adiabatic energy balance
    (an isenthalpic throttle) and the face-property closures are reused; only
    the momentum relation is swapped.  Friction is inert, heat is off unless
    ``heat_port=True`` (the `assemblies.Valve` wall stack), ``leaky=True``
    exposes the permeation ports, ``L_body`` sets the wetted area / holdup.

    The ``opening`` is an algebraic `Variable` on a `RealSignal` INPUT port
    (``require_connection``): wire a `control.Constant` or a controller.
    """

    #: P&ID-style SVG symbol for the UI canvas.
    UI_ICON = "throttle_valve.svg"
    #: Signal and heat ports on the top edge of the block, as in P&ID symbols.
    UI_ICON_ONLY = True
    #: The flow law, choking (p_vap given or not) and the baked trim exponent
    #: change the emitted equation structure -> distinct template-cache variants.
    _cache_key_flags = SegmentedChannel._cache_key_flags + (
        "flow_law", "choked", "trim_exp")
    #: `choked` is COMPUTED (True iff `p_vap` was given), not a constructor
    #: arg, so its catalog-literal description lives here.
    PARAMS = {"choked": ParamSpec(
        "Computed flag: True when `p_vap` is given, i.e. the ISA "
        "liquid-choking (valve cavitation / flashing) clamp is active.")}

    def __init__(
        self,
        medium: CoolPropMedium,
        Kv: Annotated[float, ParamSpec("Metric flow coefficient (m^3/h of "
                     "water at 1 bar pressure drop).", unit="m^3/h",
                     default=1.0)],
        D: Annotated[float, ParamSpec("Connecting diameter setting the "
                    "m_dot = rho*A*w flow area.", unit="m", default=0.01)],
        flow_law: Annotated[str, ParamSpec("Throttle sizing law: 'liquid' "
                           "(Kv law, optional ISA cavitation choking) or 'gas' "
                           "(IEC expansion factor + sonic choking).  Independent "
                           "of `dynamic`, which sets the body storage.",
                           choices=VALVE_FLOW_LAWS,
                           structural=True)] = "liquid",
        opening: Annotated[float, ParamSpec("Initial opening fraction (0 = "
                          "shut, 1 = full open); driven at runtime by the "
                          "`opening` signal port.")] = 1.0,
        z_in: Annotated[float, ParamSpec("Elevation of the inlet face.",
                       unit="m")] = 0.0,
        z_out: Annotated[float, ParamSpec("Elevation of the outlet face.",
                        unit="m")] = 0.0,
        trim_exp: Annotated[float, ParamSpec(
            "Inherent trim characteristic exponent n in Kv_eff = Kv*theta^n: "
            "1 = linear (default), ~2-3 approximates a ball valve.",
            structural=True)] = 1.0,
        p_vap: Annotated[float, ParamSpec(
            "Liquid vapor pressure at the operating temperature [Pa]; enables "
            "the ISA liquid-choking (valve cavitation / flashing) clamp.  "
            "None (default) = no choking.", unit="Pa",
            relevant_when={"flow_law": "liquid"})] = None,
        FL: Annotated[float, ParamSpec(
            "Liquid pressure-recovery factor (ISA 75.01): ~0.9 full-bore "
            "ball, ~0.85-0.9 globe.", relevant_when={"choked": True})] = 0.9,
        FF: Annotated[float, ParamSpec(
            "Liquid critical-pressure-ratio factor "
            "(0.96 - 0.28*sqrt(p_vap/p_crit)).",
            relevant_when={"choked": True})] = 0.96,
        xT: Annotated[float, ParamSpec("Gas pressure-differential-ratio factor "
                     "(~0.7 for many globe valves); sets the choke point.",
                     unit="1", relevant_when={"flow_law": "gas"})] = 0.7,
        gamma: Annotated[float, ParamSpec("Gas specific-heat ratio cp/cv.",
                        unit="1", relevant_when={"flow_law": "gas"})] = 1.4,
        dp_eps: Annotated[float, ParamSpec("Pressure-drop regulariser keeping "
                         "the sign*sqrt(|dp|) flow law smooth through dp = 0.",
                         unit="Pa")] = 1.0,
        p_eps: Annotated[float, ParamSpec("Smoothing scale [Pa] of the choke "
                        "clamp and the upstream-pressure selection.",
                        unit="Pa")] = 1.0,
        multiphase: Annotated[str, _SPEC_MULTIPHASE] = "single",
        heat_port: Annotated[bool, _SPEC_HEAT_PORT] = False,
        leaky: Annotated[bool, _SPEC_LEAKY] = False,
        dynamic: Annotated[str, ParamSpec("Dynamic modelling level: 'static' "
                          "(pure throttle, default); 'advective'/'compressible' "
                          "(one body volume with mass / energy storage); "
                          "'acoustic' (an inlet and an outlet cavity, half the "
                          "body volume each, with the throttle between them -- "
                          "robust next to acoustic pipes at any opening, fully "
                          "closed included).  Every level takes every flow law.",
                          choices=("static", "advective", "compressible",
                                   "acoustic"),
                          structural=True)] = "static",
        L_body: Annotated[float, ParamSpec("Physical valve-body length that "
                         "sets the wetted area / holdup volume for the "
                         "thermal / permeation / storage closures (inert for a "
                         "bare static valve).", unit="m")] = 1.0,
        p_init: Annotated[float, ParamSpec("Initial body pressure [Pa]; seeds "
                         "the storage states (dynamic levels).",
                         unit="Pa")] = 101325.0,
    ):
        flow_law = VALVE_FLOW_LAW_ALIASES.get(flow_law, flow_law)
        if flow_law not in VALVE_FLOW_LAWS:
            raise ValueError(f"ThrottleValve: flow_law must be one of "
                             f"{VALVE_FLOW_LAWS}, got {flow_law!r}")
        if flow_law == "gas" and p_vap is not None:
            raise ValueError("ThrottleValve: p_vap (liquid choking) applies to "
                             "flow_law='liquid' only; the gas law "
                             "chokes through xT.")
        self.trim_exp = float(trim_exp)
        if self.trim_exp <= 0:
            raise ValueError(
                f"ThrottleValve: trim_exp must be > 0, got {trim_exp!r}")
        # Store the constructor scalars under their own names so the reflective
        # serializer can recover them (it maps each __init__ arg to a like-named
        # attribute).
        self.Kv = Kv
        self.D = D
        self.flow_law = flow_law
        self.opening = opening
        self.dp_eps = dp_eps
        self.p_eps = float(p_eps)
        self.choked = p_vap is not None
        self.FL = float(FL)
        self.FF = float(FF)
        self.xT = xT
        self.gamma = gamma
        self.L_body = float(L_body)
        # The SegmentedChannel base has its own `p_vap` constructor argument
        # (pipe cavitation, default None) and assigns the attribute inside
        # super().__init__ -- BEFORE declare_components() runs.  Keep the
        # valve's value in a private slot that declare_components reads, and
        # restore the public attribute afterwards for the serializer.
        self._p_vap_valve = None if p_vap is None else float(p_vap)
        # Face layout of the dynamic levels (see the class docstring):
        #   acoustic                      two cavities, law on the middle face
        #   advective/compressible, plain the law split over both faces
        #   advective/compressible, other the law on the inlet face only
        self._cavities = dynamic == "acoustic"
        self._inlet_throttle = (dynamic in ("advective", "compressible")
                                and not self._composable)
        # A throttle has no fluid inertia: the acoustic level keeps its
        # per-cell pressure storage but its faces stay algebraic.
        self._algebraic_faces = self._cavities
        super().__init__(medium, D=D, L=self.L_body, epsilon=0.0, z_in=z_in,
                         z_out=z_out, N=2 if self._cavities else 1,
                         f_factor_func=self._no_friction,
                         q_inflow_func=(None if heat_port else self._no_heat),
                         multiphase=multiphase, heat_port=heat_port,
                         leaky=leaky, dynamic=dynamic, p_init=p_init)
        self.p_vap = self._p_vap_valve

    @property
    def _composable(self) -> bool:
        """True if the law can be split over faces in series: only the plain
        liquid sqrt law (linear in the coefficient); the gas expansion factor
        and the liquid choke clamp saturate."""
        return self.flow_law == "liquid" and not self.choked

    @staticmethod
    def _no_friction(Re, epsilon, Dh):
        return 0.0

    def calculate_nu_smooth(self, Re, Pr, fr):
        # `fr` is 0 here (the loss is the cell's own flow law), which would
        # switch the turbulent heat transfer off.
        return super().calculate_nu_smooth(Re, Pr, _smooth_bore_friction(Re))

    @staticmethod
    def _no_heat(w, p, h, rho, T, mu, k, fr, T_wall, Dh, area):
        return 0.0

    def declare_components(self):
        super().declare_components()
        spec = merged_param_specs(type(self))

        def par(name, value):
            self.add_component(name, Parameter(value, **spec[name].param_kwargs()))

        # Opening setpoint driven through the signal port; regulariser for the
        # sign*sqrt(|dp|) flow law.  Leaf symbols, so the valve's equation
        # template stays instance-invariant / cache-safe.
        self.add_component('opening', Variable(self.opening, "-"))
        par('dp_eps', self.dp_eps)
        par('Kv', self.Kv)
        if self.flow_law == "gas":
            par('xT', self.xT)
            par('gamma', self.gamma)
            par('p_eps', self.p_eps)
        elif self.choked:
            par('p_vap', self._p_vap_valve)
            par('FL', self.FL)
            par('FF', self.FF)
            par('p_eps', self.p_eps)
        self.add_port('opening', RealSignal.as_input(
            self, self['opening'], name='opening'))

    # -- momentum ----------------------------------------------------------- #
    def _momentum_eq(self, cell=None, *, p_in, p_out, rho_avg, m_dot_avg, **_):
        dp = p_in - p_out
        return m_dot_avg - self._valve_flow(dp, rho_avg, self['opening'].symbol)

    def _primitive_mom_residual(self, *, w, rho, mu, pL, pR, zL, zR, L_mom, Dh,
                                der_w=None, w_prev=None, w_next=None, c_ref=None,
                                j=None, N=None):
        """Per-face valve momentum closure for the dynamic levels.

        The face flow ``M_j`` (closed by ``M_j = count*rho*A*w_j`` elsewhere)
        is driven directly, so each face is non-singular with zero friction.
        Open-connection faces equate the pressures on either side."""
        theta = self['opening'].symbol
        if self._cavities:
            if j is None:                       # the throttle (interior face 1)
                return self['M_1'].symbol - self._valve_flow(pL - pR, rho, theta)
            return pL - pR                      # port face: open connection
        if self._inlet_throttle:
            if j == 0:
                return self['M_0'].symbol - self._valve_flow(pL - pR, rho, theta)
            return pL - pR                      # outlet face: open connection
        # Plain liquid law on both faces, scaled by sqrt(n_faces) so the
        # n_faces identical faces in series (each seeing ~dp/n_faces)
        # reproduce the lumped drop -- exact for a law linear in Kv.
        n_faces = (N + 1) if N is not None else 1
        m_face = sp.sqrt(sp.Integer(n_faces)) * self._valve_flow(pL - pR, rho, theta)
        return self[f'M_{j}'].symbol - m_face

    def _warn_cell_peclet(self, w_ref=1.0):
        """The cell-Peclet advice is for discretised pipes; a valve's cells
        are its body volumes, not a resolution choice."""
        return None

    def _throttle_state(self):
        """``(p_in, p_out, rho_in, rho_out)`` on either side of the throttle:
        the port faces (static), port face and body cell (inlet throttle) or
        the two cavities (acoustic)."""
        if self._cavities:
            return (self['pc_0'].symbol, self['pc_1'].symbol,
                    self['rhoc_0'].symbol, self['rhoc_1'].symbol)
        if self._inlet_throttle:
            return (self['p_0'].symbol, self['pc_0'].symbol,
                    self['rho_0'].symbol, self['rhoc_0'].symbol)
        return (self['p_0'].symbol, self['p_1'].symbol,
                self['rho_0'].symbol, self['rho_1'].symbol)

    # -- flow laws ---------------------------------------------------------- #
    def _valve_flow(self, dp, rho_avg, theta):
        th = theta if self.trim_exp == 1.0 else theta ** self.trim_exp
        if self.flow_law == "gas":
            return self._gas_flow(dp, th)
        return self._liquid_flow(dp, rho_avg, th)

    def _liquid_flow(self, dp, rho_avg, th):
        C = self['Kv'].symbol / 36000.0
        dp_eps = self['dp_eps'].symbol
        if not self.choked:
            return (C * th * sp.sqrt(rho_avg)
                    * dp / (dp ** 2 + dp_eps ** 2) ** 0.25)

        FL = self['FL'].symbol
        FF = self['FF'].symbol
        pv = self['p_vap'].symbol
        p_eps = self['p_eps'].symbol
        p_in, p_out, rho_in, rho_out = self._throttle_state()
        # All smooth-max/min arguments are PRESSURES (Pa), so `p_eps` is the
        # single blending scale.  Upstream pressure / (liquid) density picked
        # smoothly by flow direction -- the downstream side may be a flashing
        # two-phase mixture whose density must NOT enter the sizing law.
        s = dp / sp.sqrt(dp ** 2 + dp_eps ** 2)             # smooth sign(dp)
        frac = 0.5 * (1 + s)                                # ~1 fwd, ~0 rev
        p_up = smooth_max(p_in, p_out, p_eps)
        rho_up = frac * rho_in + (1 - frac) * rho_out
        # ISA liquid-choking clamp (floored at p_eps so the sqrt stays real
        # even if an iterate drags p_up below FF*p_vap).
        dp_choke = FL ** 2 * smooth_max(p_up - FF * pv, p_eps, p_eps)
        dp_used = smooth_min(smooth_max(dp, -dp_choke, p_eps), dp_choke, p_eps)
        return (C * th * sp.sqrt(rho_up)
                * dp_used / (dp_used ** 2 + dp_eps ** 2) ** 0.25)

    def _gas_flow(self, dp, th):
        Kv = self['Kv'].symbol
        xT = self['xT'].symbol
        gamma = self['gamma'].symbol
        dp_eps = self['dp_eps'].symbol      # Pa: sqrt(|dp|) regulariser
        p_eps = self['p_eps'].symbol        # Pa: smooth max/min scale
        p_in, p_out, rho_in, rho_out = self._throttle_state()
        s = dp / sp.sqrt(dp ** 2 + dp_eps ** 2)            # smooth sign(dp)
        frac = 0.5 * (1 + s)                                # ~1 fwd, ~0 rev
        p_up = smooth_max(p_in, p_out, p_eps)               # upstream pressure
        rho_up = frac * rho_in + (1 - frac) * rho_out       # upstream density
        x_choke = gamma / 1.4 * xT                          # critical x
        dp_choke = x_choke * p_up                           # Pa, > 0
        # Cap the signed drop at +/- the choke value in Pa, then take the
        # always-real regularised sign*sqrt(|.|).
        dp_used = smooth_min(smooth_max(dp, -dp_choke, p_eps), dp_choke, p_eps)
        x_eff = sp.sqrt(dp_used ** 2 + dp_eps ** 2) / p_up  # |dp_used| / p_up
        Y = 1 - x_eff / (3 * x_choke)                       # 2/3 .. 1
        g = dp_used / (dp_used ** 2 + dp_eps ** 2) ** 0.25  # sign*sqrt(|dp_used|)
        return Kv / 36000.0 * th * Y * sp.sqrt(rho_up) * g


class LocalResistance(SegmentedChannel):
    """A local (minor) pressure loss: a single-cell throttle whose drop is set
    by a dimensionless loss coefficient ``K`` (``zeta``) from a *pluggable*
    correlation, referenced to the connecting-bore velocity head::

        Δp   = K * rho * v**2 / 2,          v = m_dot / (rho * A),  A = pi*D**2/4
        m_dot = A * sign(Δp) * sqrt(2 * rho * |Δp| / K)     (regularised)

    Built on `SegmentedChannel` (a single ``N = 1`` cell), like `ThrottleValve`, so it
    reuses continuity, the adiabatic energy balance (an equal-area local loss is
    isenthalpic -- the correct throttling physics) and the face-property
    closures; only the momentum relation is swapped for the loss law, via the
    `_momentum_eq` hook.  Wall friction is inert (the inherited ``L`` /
    ``epsilon`` geometry is nominal); the flow area used by the
    ``m_dot = rho*A*w`` closures comes from the connecting diameter ``D``.

    The coefficient is supplied by a `local_loss.LocalLossModel` value object
    (``FixedK`` / ``SuddenExpansion`` / ``SuddenContraction`` / ``LaminarTransitionK``
    / ...), so a UI offers a dropdown that auto-prompts for the chosen
    correlation's parameters.  Unlike a `ThrottleValve`, there is no ``opening`` signal
    -- a local loss is passive.

    Velocity- / Reynolds-dependent ``K``
    ------------------------------------
    ``K`` may depend on the flow: the loss model's `zeta` receives a
    `local_loss.LossFlowState` (the local ``Re`` / velocity / density / viscosity
    / hydraulic diameter / area, floored so ``1/Re`` is finite through zero
    flow), so an Idelchik laminar / transition ``K = K_turb + K_lam/Re`` closes
    correctly.  A velocity-dependent ``K`` just makes the momentum residual
    implicit in the flow -- the DAE solver handles it.

    Changing cross-section (``D_in`` != ``D_out``) and reference section
    -------------------------------------------------------------------
    Passing distinct inlet / outlet bore diameters (``D_in`` / ``D_out``) makes
    the fitting a **variable-area** element (a contraction / enlargement /
    conical transition): it is built on the variable-area `SegmentedChannel`
    (``A_faces = [A_in, A_out]``), so its momentum balance is the REVERSIBLE
    (Bernoulli) area-change relation PLUS the irreversible loss ``K*rho*v_ref**2/2``
    -- a diffuser recovers pressure, then loses ``K`` velocity heads.  Because
    the two ends now have different velocities, ``reference`` selects which
    section's velocity head ``K`` is quoted against (``'inlet'`` or ``'outlet'``
    -- many handbook coefficients are referenced to one specific end).  For the
    default equal-area element (``D_in == D_out``) the two velocities coincide
    and ``reference`` is immaterial (``K`` is the bore velocity head, exactly as
    before).  Area change is only defined on the ``static`` level (the transient
    staggered momentum does not yet carry the convective area-change term).

    Thermal transfer / permeation (assembly use)
    --------------------------------------------
    A bare local resistance is adiabatic and non-leaky.  ``heat_port=True`` /
    ``leaky=True`` expose the cell's ``wall_0`` / ``leak_0`` ports so a parent
    assembly (`assemblies.LocalLoss`) can wrap the body in a conjugate wall
    stack (thermal mass + gas permeation); ``L_body`` then sets the physical
    body length scaling the wetted area / holdup volume those closures use.

    Single-volume dynamics (``dynamic != "static"``)
    -----------------------------------------------
    As for the non-choked valve, the plain sqrt law is linear in the flow
    coefficient, so it composes across the staggered faces of the ``N = 1``
    dynamic triplet (``p_in --face0-- pc_0 --face1-- p_out``): each face carries
    the law scaled by ``sqrt(n_faces)`` so the two-face series reproduces the
    lumped drop, giving a small mass/energy-storing body volume bounded by the
    loss.  ``acoustic`` is unsupported (an algebraic loss carries no per-face
    inertia to close ``der_w``).
    """

    UI_ICON = "local_resistance.svg"

    #: The chosen correlation contributes its structural identity to the
    #: equation-template cache key; numeric parameter values stay live symbols.
    #: The reference section (`reference`, structural) and ``_variable_area``
    #: (inherited from `SegmentedChannel`) are keyed automatically, so equal-
    #: and variable-area / inlet- and outlet-referenced fittings never collide.
    _cache_key_flags = SegmentedChannel._cache_key_flags + ("_loss_key",)

    def __init__(
        self,
        medium: CoolPropMedium,
        D: Annotated[float, ParamSpec("Connecting bore diameter setting the "
                    "m_dot = rho*A*w flow area / reference velocity head.  For "
                    "an area-changing fitting it is the nominal (reference) "
                    "scale; the actual end areas come from D_in / D_out.",
                    unit="m", default=0.01)],
        loss_model: Annotated[LocalLossModel, ParamSpec(
            "Local-loss correlation supplying the dimensionless coefficient K "
            "(zeta) referenced to the reference-section velocity: FixedK, "
            "SuddenExpansion, SuddenContraction, LaminarTransitionK, ...")] = None,
        D_in: Annotated[float, ParamSpec(
            "Inlet bore diameter [m] for an area-changing fitting; None (the "
            "default) uses D (equal-area).", unit="m")] = None,
        D_out: Annotated[float, ParamSpec(
            "Outlet bore diameter [m] for an area-changing fitting; None (the "
            "default) uses D (equal-area).", unit="m")] = None,
        reference: Annotated[str, ParamSpec(
            "Which end's velocity head the loss coefficient K is referenced to "
            "when D_in != D_out ('inlet' or 'outlet'); immaterial for an "
            "equal-area fitting.", choices=("inlet", "outlet"),
            structural=True)] = "inlet",
        z_in=0.0,
        z_out=0.0,
        dp_eps: Annotated[float, ParamSpec("Pressure-drop regulariser keeping "
                         "the sign*sqrt(|dp|) flow law smooth through dp = 0.",
                         unit="Pa")] = 1.0,
        multiphase: Annotated[str, _SPEC_MULTIPHASE] = "single",
        heat_port: Annotated[bool, _SPEC_HEAT_PORT] = False,
        leaky: Annotated[bool, _SPEC_LEAKY] = False,
        dynamic: Annotated[str, ParamSpec("Dynamic modelling level of the body "
                          "cell: 'static' (quasi-steady loss, the default) or a "
                          "mass/energy-storing level ('advective'/'compressible')"
                          " for a fitting body volume bounded by the loss.  "
                          "'acoustic' is unsupported (an algebraic loss has no "
                          "per-face inertia).",
                          choices=("static", "advective", "compressible"),
                          structural=True)] = "static",
        L_body: Annotated[float, ParamSpec("Physical fitting-body length that "
                         "sets the wetted area / holdup volume for the thermal "
                         "/ permeation / storage closures (inert for a bare "
                         "adiabatic loss).", unit="m")] = 1.0,
        p_init: Annotated[float, ParamSpec("Initial body-cell pressure [Pa]; "
                         "seeds the storage states (dynamic levels).",
                         unit="Pa")] = 101325.0,
    ):
        if loss_model is None:
            from .local_loss import FixedK
            loss_model = FixedK()
        if not isinstance(loss_model, LocalLossModel):
            raise TypeError(
                f"LocalResistance: loss_model must be a LocalLossModel, got "
                f"{type(loss_model).__name__}")
        if reference not in ("inlet", "outlet"):
            raise ValueError(
                f"LocalResistance: reference must be 'inlet' or 'outlet', got "
                f"{reference!r}")
        self.D = D
        self.D_in = float(D_in) if D_in is not None else float(D)
        self.D_out = float(D_out) if D_out is not None else float(D)
        if self.D_in <= 0 or self.D_out <= 0:
            raise ValueError(
                f"LocalResistance: D_in / D_out must be > 0, got "
                f"{self.D_in!r} / {self.D_out!r}")
        self.reference = reference
        self.loss_model = loss_model
        self.dp_eps = dp_eps
        self.L_body = float(L_body)
        # Structural identity of the coefficient expression (which correlation);
        # numeric parameters stay live symbols and never enter the cache key.
        self._loss_key = loss_model.cache_key
        # A changing cross-section (D_in != D_out) makes this a variable-area
        # fitting: reversible (Bernoulli) area change + irreversible loss.  That
        # reversible term lives in the STATIC duct momentum only -- the transient
        # staggered momentum is pressure-form and does not yet carry the
        # convective area-change term -- so restrict area change to 'static'.
        area_change = abs(self.D_in - self.D_out) > 0.0
        A_faces = None
        if area_change:
            if dynamic != "static":
                raise NotImplementedError(
                    f"{type(self).__name__}(D_in != D_out): an area-changing "
                    f"fitting is only defined on dynamic='static' (the reversible "
                    f"Bernoulli area-change term is not in the transient "
                    f"staggered momentum yet); got dynamic={dynamic!r}.")
            A_faces = [np.pi * self.D_in ** 2 / 4, np.pi * self.D_out ** 2 / 4]
        # The plain sqrt law composes per staggered face, so mass-storing
        # 'advective'/'compressible' body levels are fine; the 'acoustic' level
        # would make every face velocity a differential state (rho*L*dw/dt),
        # which the algebraic loss law cannot close (no fitting inertia).
        if dynamic == "acoustic":
            raise NotImplementedError(
                f"{type(self).__name__}(dynamic='acoustic'): a lumped local "
                f"loss has no per-face momentum inertia, so the acoustic level "
                f"is unsupported; use 'compressible' (or 'advective') for "
                f"body single-volume dynamics, or 'static'.")
        super().__init__(medium, D=D, L=self.L_body, epsilon=0.0, z_in=z_in,
                         z_out=z_out, N=1, A_faces=A_faces,
                         f_factor_func=self._no_friction,
                         q_inflow_func=(None if heat_port else self._no_heat),
                         multiphase=multiphase, heat_port=heat_port,
                         leaky=leaky, dynamic=dynamic, p_init=p_init)

    @staticmethod
    def _no_friction(Re, epsilon, Dh):
        return 0.0

    def calculate_nu_smooth(self, Re, Pr, fr):
        # `fr` is 0 here (the loss is the cell's own flow law), which would
        # switch the turbulent heat transfer off.
        return super().calculate_nu_smooth(Re, Pr, _smooth_bore_friction(Re))

    @staticmethod
    def _no_heat(w, p, h, rho, T, mu, k, fr, T_wall, Dh, area):
        return 0.0

    def declare_components(self):
        super().declare_components()
        self.add_component('dp_eps', Parameter(
            self.dp_eps,
            **merged_param_specs(type(self))['dp_eps'].param_kwargs()))
        # The correlation registers its own live Parameters (e.g. `zeta` /
        # `area_ratio`) that `zeta()` reads; they are leaf symbols, so the
        # equation template stays instance-invariant / cache-safe.
        self.loss_model.declare(self)

    def _loss_state(self, w, rho, mu, Dh, A):
        """Assemble the `LossFlowState` a (possibly Reynolds-dependent)
        correlation reads, with ``Re = rho*|w|*Dh/mu + 1`` floored at 1."""
        Re = rho * sp.Abs(w) * Dh / mu + 1
        return LossFlowState(Re=Re, w=w, rho=rho, mu=mu, Dh=Dh, A=A)

    def _loss_flow(self, dp, rho, flow):
        """Axial mass flow [kg/s] for the pressure drop ``dp = p_in - p_out``,
        inverting ``Δp = K * rho * v**2 / 2`` (regularised through dp = 0).

        The flow coefficient ``C = A*sqrt(2/K)`` is factored out of the density
        so the residual is ``C * sqrt(rho) * sign(dp)*sqrt(|dp|)`` -- the same
        expression shape as the non-choked valve law it mirrors on the dynamic
        staggered faces.  ``flow`` carries the local `LossFlowState` so a
        velocity- / Reynolds-dependent ``K`` closes; constant models ignore it.
        This equal-area inversion assumes the whole drop is the loss (inlet
        velocity == outlet velocity); the area-changing branch splits reversible
        and irreversible parts explicitly in `_momentum_eq`."""
        K = self.loss_model.zeta(self, flow)
        A = self['A'].symbol
        dp_eps = self['dp_eps'].symbol
        C = A * sp.sqrt(2 / K)
        return C * sp.sqrt(rho) * dp / (dp ** 2 + dp_eps ** 2) ** 0.25

    def _momentum_eq(self, cell=None, *, p_in, p_out, A_in, A_out, A_avg,
                     rho_avg, w_in, w_out, w_avg, m_dot_avg, f_avg=0.0,
                     Dh_avg=None, L=None, z_in=None, z_out=None, mu_avg=None,
                     **_):
        if not self._variable_area:
            # Equal-area throttle: the whole drop is the (bore-referenced) loss.
            flow = self._loss_state(w_avg, rho_avg, mu_avg, Dh_avg,
                                    self['A'].symbol)
            return m_dot_avg - self._loss_flow(p_in - p_out, rho_avg, flow)
        # Area-changing fitting: reversible (Bernoulli) area change from the
        # base frictionless duct balance, PLUS the irreversible loss quoted
        # against the chosen reference-section velocity head, expressed as a
        # pressure drop over the mean area.
        reversible = SegmentedChannel._momentum_eq(
            self, cell, p_in=p_in, p_out=p_out, A_in=A_in, A_out=A_out,
            A_avg=A_avg, rho_avg=rho_avg, w_in=w_in, w_out=w_out, w_avg=w_avg,
            m_dot_avg=m_dot_avg, f_avg=0.0, Dh_avg=Dh_avg, L=L,
            z_in=z_in, z_out=z_out)
        if self.reference == "inlet":
            v_ref, A_ref = w_in, A_in
        else:
            v_ref, A_ref = w_out, A_out
        Dh_ref = sp.sqrt(4 * A_ref / sp.pi)
        flow = self._loss_state(v_ref, rho_avg, mu_avg, Dh_ref, A_ref)
        K = self.loss_model.zeta(self, flow)
        dp_loss = K * rho_avg * v_ref * sp.Abs(v_ref) / 2
        return reversible - dp_loss * A_avg

    def _primitive_mom_residual(self, *, w, rho, mu, pL, pR, zL, zR, L_mom, Dh,
                                der_w=None, w_prev=None, w_next=None, c_ref=None,
                                j=None, N=None):
        """Per-face loss momentum closure for the dynamic levels.

        The lumped loss law is placed on every staggered face with its flow
        coefficient scaled by ``sqrt(n_faces)`` so the ``n_faces = N + 1``
        identical faces in series (each seeing ~``dp/n_faces``) reproduce the
        single lumped drop -- exact for the sqrt law, which is linear in the
        coefficient.  The face flow ``M_j`` is driven directly, so each face is
        non-singular even with zero wall friction.  (The dynamic levels are
        equal-area: area change is a static-only feature, enforced in
        ``__init__``.)"""
        dp = pL - pR
        n_faces = (N + 1) if N is not None else 1
        flow = self._loss_state(w, rho, mu, Dh, self['A'].symbol)
        m_face = sp.sqrt(sp.Integer(n_faces)) * self._loss_flow(dp, rho, flow)
        return self[f'M_{j}'].symbol - m_face


class PressureOutlet(Model):
    """Fixed-pressure outlet boundary.

    Imposes `p_in = p_ambient` at the boundary plane and lets the upstream component
    determine `(h_in, m_dot_in)`. This is the pressure-imposed dual of `PressureSource`:
    use it to terminate plumbing that exhausts to atmosphere or any other fixed-pressure
    sink, when you want the *system* to determine the mass flow rather than imposing it.

    Port (matches the (p, h, m_dot) convention used everywhere):
        p_in, h_in, m_dot_in    - external connection inputs (driven by upstream)
    """

    UI_ICON = "pressure_outlet.svg"

    def __init__(
        self,
        medium: CoolPropMedium,
        p_ambient: Annotated[float, ParamSpec("Imposed outlet (sink) "
                            "pressure.", unit="Pa")] = 101325.0,
        T_ambient: Annotated[float, ParamSpec("Sink temperature (sets the "
                            "initial enthalpy guess).", unit="K")] = 293.15,
    ):
        self.medium = medium
        self.p_ambient = p_ambient
        self.T_ambient = T_ambient
        self._h_ambient = float(medium.eval_h_pT(p_ambient, T_ambient))
        super().__init__()

    def declare_components(self):
        self.add_component('p_ambient', Parameter(self.p_ambient,
                                                  **merged_param_specs(type(self))['p_ambient'].param_kwargs()))
        self.add_component('p_in', Variable(self.p_ambient, "Pa"))
        self.add_component('h_in', Variable(self._h_ambient, "J/kg"))
        self.add_component('m_dot_in', Variable(0.0, "kg/s"))
        self.add_port('inlet', FluidPort_phm(
            self,
            channels={'p': self['p_in'], 'h': self['h_in'], 'm_dot': self['m_dot_in']},
            flow_orientation='in',
            medium=self.medium,
        ))

    def declare_equations(self):
        return [self['p_in'].symbol - self['p_ambient'].symbol]


class Splitter(Model):
    """K-way ideal flow splitter: one inlet port -> K outlet ports.

    Lumped-junction model with no pressure drop, no enthalpy loss, no kinetic-energy
    mixing penalty:

        p_out_k = p_in                                          for k = 0..K-1
        h_out_k = h_in                                          for k = 0..K-1
        m_dot_in = sum_k m_dot_out_k                            (continuity)

    The pressure / enthalpy equalities are linear and get reduced away as trivial
    substitutions during instantiation, so at runtime the splitter contributes only
    the single mass-balance residual that ties `m_dot_in` to the K branch flow
    rates.  The individual `m_dot_out_k` are free unknowns; their values come from
    whatever each branch is wired into downstream.  For a balanced symmetric tree
    (each branch sees identical downstream conditions) symmetry forces
    `m_dot_out_k = m_dot_in / K`.

    Note: with `(p, h, m_dot)` ports the splitter no longer needs to know
    anything about port areas -- mass-flow conservation is geometry-free.
    """

    UI_ICON = "splitter.svg"

    def __init__(
        self,
        medium: CoolPropMedium,
        K: Annotated[int, ParamSpec("Number of outlet branches.", unit="1",
                    default=2)],
        V: Annotated[float | None, ParamSpec(
            "Junction volume.  None (default): ideal splitter without storage. "
            "A volume gives the junction mass and energy storage (states m, U; "
            "a common pressure p and mixed enthalpy h) -- required when the "
            "connected pipes carry inertia on their end faces (SegmentedChannel "
            "dynamic='acoustic'): inertial branches cannot meet at a node "
            "without volume.  Forward flow (inlet -> outlets) assumed for the "
            "enthalpy carried by each stream.", unit="m^3",
            structural=True)] = None,
        p_init: Annotated[float, ParamSpec("Initial junction pressure (with V).",
                         unit="Pa")] = 101325.0,
        T_init: Annotated[float, ParamSpec("Initial junction temperature (with V).",
                         unit="K")] = 293.15,
    ):
        self.medium = medium
        self.K = K
        self.V = V
        self.p_init = float(p_init)
        self.T_init = float(T_init)
        self._h_init = float(medium.eval_h_pT(self.p_init, self.T_init))
        super().__init__()

    def declare_components(self):
        self.add_component('p_in', Variable(self.p_init, "Pa"))
        self.add_component('h_in', Variable(self._h_init, "J/kg"))
        self.add_component('m_dot_in', Variable(0.0, "kg/s"))
        for k in range(self.K):
            self.add_component(f'p_out_{k}', Variable(self.p_init, "Pa"))
            self.add_component(f'h_out_{k}', Variable(self._h_init, "J/kg"))
            self.add_component(f'm_dot_out_{k}', Variable(0.0, "kg/s"))
        if self.V is not None:
            rho0 = float(self.medium.eval_rho_ph(self.p_init, self._h_init))
            m0 = rho0 * float(self.V)
            self.add_component('V_junction', Parameter(float(self.V), "m^3"))
            self.add_component('m', DifferentialVariable(m0, "kg"))
            self.add_component('U', DifferentialVariable(
                m0 * self._h_init - self.p_init * float(self.V), "J"))
            self.add_component('p', Variable(self.p_init, "Pa"))
            self.add_component('h', Variable(self._h_init, "J/kg"))
        self.add_port('inlet', FluidPort_phm(
            self,
            channels={'p': self['p_in'], 'h': self['h_in'], 'm_dot': self['m_dot_in']},
            flow_orientation='in',
            medium=self.medium,
        ))
        for k in range(self.K):
            self.add_port(f'outlet_{k}', FluidPort_phm(
                self,
                channels={'p': self[f'p_out_{k}'], 'h': self[f'h_out_{k}'],
                          'm_dot': self[f'm_dot_out_{k}']},
                flow_orientation='in',
                medium=self.medium,
            ))

    def declare_equations(self):
        if self.V is not None:
            return self._volume_equations()
        # The K pressure and K enthalpy equalities are pure variable-equality
        # constraints -- short-circuit them via union-find instead of building
        # 2K sympy Add nodes for the trivial reducer to chew through later.
        for k in range(self.K):
            self.add_connection(self[f'p_out_{k}'], self['p_in'])
            self.add_connection(self[f'h_out_{k}'], self['h_in'])

        # Mass balance under "flow into me": every port's m_dot measures
        # fluid entering the splitter, so net inflow sums to zero.  Forward
        # operation produces m_dot_in > 0 and each m_dot_out_k < 0.
        m_sum = self['m_dot_in'].symbol
        for k in range(self.K):
            m_sum = m_sum + self[f'm_dot_out_{k}'].symbol
        return [m_sum]

    def _volume_equations(self):
        """Junction with volume: one pressure p and mixed enthalpy h at every
        port; mass and internal energy stored (``U = m*h - p*V``)."""
        self.add_connection(self['p_in'], self['p'])
        for k in range(self.K):
            self.add_connection(self[f'p_out_{k}'], self['p'])
            self.add_connection(self[f'h_out_{k}'], self['h'])
        p, h = self['p'].symbol, self['h'].symbol
        V = self['V_junction'].symbol
        m_in = self['m_dot_in'].symbol
        m_net = m_in
        H_net = m_in * self['h_in'].symbol
        for k in range(self.K):
            mk = self[f'm_dot_out_{k}'].symbol          # < 0 in forward flow
            m_net = m_net + mk
            H_net = H_net + mk * h
        return [self['der_m'].symbol - m_net,
                self['der_U'].symbol - H_net,
                self['m'].symbol - self.medium.rho_ph(p, h) * V,
                self['U'].symbol - (self['m'].symbol * h - p * V)]


class PressureSource(Model):
    """Stagnation reservoir / fixed-pressure inlet boundary.

    Holds the upstream (p_source, T_source) constant and lets the *downstream* system
    determine the mass flow. Unlike `AmbientInlet`, no mass-flow constraint is imposed
    locally; the boundary plane satisfies only:

        s(p_out, h_out) = s_total                         (isentropic acceleration)
        h_total         = h_out + w*|w|/2,  w = -m_dot_out / (rho * A)   (steady energy balance)

    The dynamic head is signed (``|w|`` smoothed over 1 cm/s), so the balance
    has one root for every port state: inflow below the source pressure and a
    Bernoulli backflow above it.  (With ``w**2/2`` the reversed flow was a
    second root, and at rest -- a closed downstream valve -- the two met with
    a singular Jacobian.)

    The only boundary *parameters* are the reservoir state `(p_source, T_source)`;
    the stagnation enthalpy / entropy are not free inputs but *computed* from them
    by two closure equations:

        h_total = h(p_source, T_source)
        s_total = s(p_source, h_total)

    so a caller slides the operating point by setting `p_source` (and `T_source`)
    alone — the solver keeps `h_total` / `s_total` consistent.  The third closure
    (`p_out`) comes from whatever this source is wired into downstream.
    Use this when you want flow to be driven by a pressure differential — e.g. filling
    a vessel from a pressurised line: as the vessel back-pressure rises the inlet
    velocity naturally decays toward zero.

    `A` is the cross-sectional area of the boundary plane, needed to translate
    the port's mass flow rate `m_dot_out` into the velocity used in the kinetic-
    energy term.  Set it to the area of the downstream port the source is wired
    into; for low-Mach flows the answer is barely sensitive to the exact value
    because the KE correction is typically <1% of the stagnation pressure.

    `p_control`:
        - `False` (default): `p_source` is a `Parameter` the caller sets
          directly (e.g. ``src["p_source"].set_value(...)``).
        - `True`: `p_source` becomes an algebraic `Variable` exposed on a
          `RealSignal` INPUT port named ``p_set``, so a control block drives the
          supply pressure: wire a `control.Ramp` to pressurise over time, a
          `control.Constant` for a fixed value, or a `control.PID` for
          closed-loop control.  The port is ``require_connection=True`` -- an
          unconnected ``p_set`` leaves the supply pressure unclosed (singular
          system), which `instantiate()` flags by name.

    Port (matches the (p, h, m_dot) convention used everywhere):
        p_out, h_out, m_dot_out    - drives the downstream component
        p_set (signal, if `p_control`) - commanded supply pressure [Pa]
    """

    #: Pressure difference, relative to the source, below which the isentropic
    #: relation is written without entropies.
    _DP_REST = 1e-3
    #: Velocity scale [m/s] smoothing |w| in the signed dynamic head.
    _W_EPS = 1e-2

    #: P&ID-style SVG symbol for the UI canvas (file in
    #: ``hydrogen/components/icons/``; surfaced via the catalog as ``"icon"``).
    UI_ICON = "pressure_source.svg"
    #: Signal and heat ports on the top edge of the block, as in P&ID symbols.
    UI_ICON_ONLY = True

    def __init__(
        self,
        medium: CoolPropMedium,
        p_source: Annotated[float, ParamSpec("Reservoir (stagnation) supply "
                           "pressure.", unit="Pa")] = 101325,
        T_source: Annotated[float, ParamSpec("Reservoir (stagnation) "
                           "temperature.", unit="K")] = 293.15,
        A: Annotated[float, ParamSpec("Cross-sectional area of the boundary "
                    "plane (kinetic-energy term); set to the downstream port "
                    "area.", unit="m^2")] = 1e-3,
        p_control: Annotated[bool, ParamSpec("If true, expose `p_source` on a "
                            "`p_set` signal input so a control block drives "
                            "the supply pressure; if false it is a fixed "
                            "parameter.", structural=True)] = False,
    ):
        self.medium = medium
        self.p_source = p_source
        self.T_source = T_source
        self.A = A
        self.p_control = bool(p_control)
        self._h_total = float(medium.eval_h_pT(p_source, T_source))
        self._s_total = float(medium.eval_s_ph(p_source, self._h_total))
        super().__init__()

    def declare_components(self):
        spec = merged_param_specs(type(self))
        if self.p_control:
            # Supply pressure driven by an external signal (e.g. a control.Ramp).
            self.add_component('p_source', Variable(self.p_source, "Pa"))
            self.add_port('p_set', RealSignal.as_input(
                self, self['p_source'], name='p_set'))
        else:
            self.add_component('p_source', Parameter(self.p_source, **spec['p_source'].param_kwargs()))
        self.add_component('T_source', Parameter(self.T_source, **spec['T_source'].param_kwargs()))
        self.add_component('A', Parameter(self.A, **spec['A'].param_kwargs()))
        # Stagnation enthalpy / entropy are *computed* from (p_source, T_source)
        # by the closure equations below; these values are only initial guesses.
        self.add_component('h_total', Variable(self._h_total, "J/kg"))
        self.add_component('s_total', Variable(self._s_total, "J/kg/K"))
        # Initial guesses near the stagnation state - downstream pulls them off-stagnation.
        self.add_component('p_out', Variable(self.p_source, "Pa"))
        self.add_component('h_out', Variable(self._h_total, "J/kg"))
        self.add_component('m_dot_out', Variable(0.0, "kg/s"))
        # Internal velocity Variable; leaf symbol in the isentropic energy
        # balance so `w_out**2 / 2` lambdifies to a flat expression rather
        # than the deep `m_dot / (rho_ph(p, h) * A)` chain.
        self.add_component('w_out', Variable(1.0, "m/s"))
        self.add_port('outlet', FluidPort_phm(
            self,
            channels={'p': self['p_out'], 'h': self['h_out'], 'm_dot': self['m_dot_out']},
            flow_orientation='in',
            medium=self.medium,
        ))

    def declare_equations(self):
        p_src = self['p_source'].symbol
        T_src = self['T_source'].symbol
        h_total = self['h_total'].symbol
        s_total = self['s_total'].symbol
        s_out = self.medium.s_ph(self['p_out'].symbol, self['h_out'].symbol)
        rho_out = self.medium.rho_ph(self['p_out'].symbol, self['h_out'].symbol)
        # m_dot <-> w closure (nonlinear in rho; trivial reducer leaves it
        # alone).  Sign: under "flow into me", `m_dot_out` is positive when
        # fluid enters through the out-face (axial backward) while `w_out`
        # stays axial forward, so the two have opposite physical signs and
        # sum to zero.
        eq_w = self['m_dot_out'].symbol + rho_out * self['w_out'].symbol * self['A'].symbol
        # Isentropic from the reservoir to the port: T ds = dh - v dp = 0.  Near
        # rest as dh = v dp (mean of both ends, exact to third order): there the
        # entropies agree to more digits than they are known to, and in a
        # liquid their last digits are worth 1e-4 Pa of outlet pressure.
        p_out, h_out = self['p_out'].symbol, self['h_out'].symbol
        dp = p_src - p_out
        near = 1 / (1 + (dp / (self._DP_REST * p_src)) ** 2)
        v_mean = (1 / self.medium.rho_ph(p_src, h_total) + 1 / rho_out) / 2
        eq_isentropic = (near * (h_total - h_out - v_mean * dp)
                         + (1 - near) * T_src * (s_total - s_out))
        # Signed dynamic head w*|w|/2 (|w| smoothed by `_W_EPS`): with w**2/2
        # the balance had a mirror root (-w: the same speed back into the
        # reservoir) meeting the forward one at w = 0, where the Jacobian was
        # singular -- a closed downstream valve settles exactly there, and a
        # Newton start just past w = 0 converged onto the reversed flow.  The
        # signed head is monotone in w (one root, slope _W_EPS/2 at rest) and
        # equal to w**2/2 + O(_W_EPS**2) in forward flow; a port pressure
        # above the source now gives a (Bernoulli) backflow instead of no
        # solution.
        w = self['w_out'].symbol
        eq_energy = h_total - (self['h_out'].symbol
                               + w * sp.sqrt(w ** 2 + self._W_EPS ** 2) / 2)
        # Stagnation state is fixed by the reservoir (p_source, T_source), so the
        # caller only sets pressure/temperature; h_total / s_total follow.
        eq_h_total = h_total - self.medium.h_pT(p_src, T_src)
        eq_s_total = s_total - self.medium.s_ph(p_src, h_total)
        return [eq_w, eq_isentropic, eq_energy, eq_h_total, eq_s_total]


class MassSource(Model):
    """Mass-flow-imposed inlet boundary (the flow-imposed dual of `PressureSource`).

    Injects fluid at a prescribed mass flow rate `m_flow` drawn from a reservoir
    at temperature `T_source`, and lets the *downstream* system set the pressure.
    Where `PressureSource` pins `(p_source, T_source)` and lets the mass flow
    float, `MassSource` pins `(m_flow, T_source)` and lets the pressure float:

        m_dot_out = -m_flow                       (continuity, "flow into me")
        h_out     = h(p_out, T_source)            (reservoir enthalpy at local p)

    Only two residuals are imposed locally; the third closure (`p_out`) comes
    from whatever this source is wired into downstream, so terminate the line
    with a fixed-pressure sink (e.g. `PressureOutlet`) to set the pressure level.
    The enthalpy is evaluated at the *local* boundary pressure and the reservoir
    temperature, so the injected stream carries the reservoir's thermal state
    while the network sorts out the pressure.  The kinetic-energy correction is
    dropped (negligible for liquids / low-Mach flows), matching `TemperatureInlet`.

    Use this to drive a system by a commanded throughput -- e.g. a metering pump,
    a dosing feed, or replaying a measured flow history -- rather than by a
    pressure differential.

    `m_control`:
        - `False` (default): `m_flow` is a `Parameter` the caller sets directly
          (e.g. ``src["m_flow"].set_value(...)``).
        - `True`: `m_flow` becomes an algebraic `Variable` exposed on a
          `RealSignal` INPUT port named ``m_set``, so a control block drives the
          delivered mass flow: wire a `control.Ramp` to spin up throughput over
          time, a `control.Constant` for a fixed rate, a `control.CsvTable` to
          replay a measured profile, or a `control.PID` for closed-loop control.
          The port is ``require_connection=True`` -- an unconnected ``m_set``
          leaves the mass flow unclosed (singular system), which `instantiate()`
          flags by name.

    Port (matches the (p, h, m_dot) convention used everywhere):
        p_out, h_out, m_dot_out        - drives the downstream component
        m_set (signal, if `m_control`) - commanded mass flow rate [kg/s]
    """

    #: P&ID-style SVG symbol for the UI canvas (file in
    #: ``hydrogen/components/icons/``; surfaced via the catalog as ``"icon"``).
    UI_ICON = "mass_source.svg"
    #: Signal and heat ports on the top edge of the block, as in P&ID symbols.
    UI_ICON_ONLY = True

    def __init__(
        self,
        medium: CoolPropMedium,
        m_flow: Annotated[float, ParamSpec("Imposed mass flow rate delivered "
                         "to the outlet.", unit="kg/s")] = 0.1,
        T_source: Annotated[float, ParamSpec("Reservoir (supply) temperature "
                           "setting the injected enthalpy.", unit="K")] = 293.15,
        p_init: Annotated[float, ParamSpec("Initial boundary-pressure guess "
                         "(the level is set downstream).", unit="Pa")]
                = 101325.0,
        m_control: Annotated[bool, ParamSpec("If true, expose `m_flow` on an "
                            "`m_set` signal input so a control block drives the "
                            "delivered mass flow; if false it is a fixed "
                            "parameter.", structural=True)] = False,
    ):
        self.medium = medium
        self.m_flow = m_flow
        self.T_source = T_source
        self.p_init = p_init
        self.m_control = bool(m_control)
        self._h_init = float(medium.eval_h_pT(p_init, T_source))
        super().__init__()

    def declare_components(self):
        spec = merged_param_specs(type(self))
        if self.m_control:
            # Delivered mass flow driven by an external signal (e.g. a control.Ramp).
            self.add_component('m_flow', Variable(self.m_flow, "kg/s"))
            self.add_port('m_set', RealSignal.as_input(
                self, self['m_flow'], name='m_set'))
        else:
            self.add_component('m_flow', Parameter(self.m_flow, **spec['m_flow'].param_kwargs()))
        self.add_component('T_source', Parameter(self.T_source, **spec['T_source'].param_kwargs()))
        # Boundary pressure floats -- the downstream network sets its level.
        self.add_component('p_out', Variable(self.p_init, "Pa"))
        self.add_component('h_out', Variable(self._h_init, "J/kg"))
        self.add_component('m_dot_out', Variable(-self.m_flow, "kg/s"))
        self.add_port('outlet', FluidPort_phm(
            self,
            channels={'p': self['p_out'], 'h': self['h_out'], 'm_dot': self['m_dot_out']},
            flow_orientation='in',
            medium=self.medium,
        ))

    def declare_equations(self):
        # Continuity (mass flow imposed); "flow into me" => m_dot_out = -m_flow.
        eq_cont = self['m_flow'].symbol + self['m_dot_out'].symbol
        # Injected enthalpy = reservoir enthalpy at the local boundary pressure.
        eq_h = self['h_out'].symbol - self.medium.h_pT(
            self['p_out'].symbol, self['T_source'].symbol)
        return [eq_cont, eq_h]


class PressureVessel(Model):
    """Lumped-volume rigid-wall pressure vessel that fills through a single port.

    Pressure rises adiabatically as mass and energy accumulate in the control volume.

    Differential states:
        m  - total mass in the vessel                       [kg]
        U  - total internal energy in the vessel            [J]

    Algebraic states (vessel-average):
        p  - pressure                                       [Pa]
        h  - specific enthalpy                              [J/kg]

    Port (matches the (p, h, m_dot) convention used everywhere in this package):
        p_in, h_in, m_dot_in    - external connection inputs

    Equations:
        dm/dt = m_dot_in                                    (continuity)
        dU/dt = m_dot_in * h_in                             (energy, adiabatic)
        m    = rho(p, h) * V                                (density closure)
        U    = m*h - p*V                                    (since u = h - p/rho, m/rho = V)
        p_in = p                                            (no port-throttling)

    `leaky`:
        - `True`: a permeation `leak` `PermeationPort_pN` is exposed and its
          mass-flow enters the mass/energy balance:

              dm/dt = m_dot_in + m_dot_leak
              dU/dt = m_dot_in*h_in + m_dot_leak*h    (leaked mass carries h)

          Under "flow into me" permeation makes `m_dot_leak < 0` (gas leaves the
          volume), so the vessel slowly loses mass to a wall while an upstream
          source makes it up.  The leak port publishes the vessel pressure `p`
          as the partial pressure (pure-gas assumption).
        - `False` (default): the `leak` port is removed; the vessel is sealed.

    Conjugate heat / multi-wall coupling (`heat_ports`, `leak_ports`):
        Set `heat_ports > 0` to expose that many `heat_{k}` `ThermalPort_TQ`s,
        each publishing the bulk gas temperature `T = T(p, h)` and feeding heat
        into the energy balance::

            dU/dt += sum_k Q_dot_wall_k          (Q into the gas through port k)

        The conjugate partner (e.g. a wall surface, optionally through a
        `ThermalConductor` film of conductance `h*A`) sets the relation between
        `Q_dot_wall_k` and the surface temperature.  This is how a walled tank
        couples its gas to a barrel and to its end caps -- one `heat_{k}` per
        wall (the framework's `connect()` is pairwise, so each wall needs its
        own port).

        Set `leak_ports > 0` to expose that many *additional* `leak_{k}`
        permeation ports (independent of the single `leaky` `leak` port); each
        publishes `p` as the partial pressure and feeds the mass / energy
        balance exactly like `leaky`.  Used by the `Tank` assembly to drive one
        permeation chain per wall.

    Notes / simplifications:
      * Rigid wall (V constant), no shaft work, no outflow.  Heat exchange is
        only through the optional `heat_{k}` ports (otherwise adiabatic).
      * Inflow kinetic energy is neglected.  For typical vessel-filling regimes
        the contribution `(m_dot_in / (rho * A))**2 / 2` is several orders of
        magnitude below `h_in`; if you need it, add it to the energy balance
        below (using the `A_in` parameter the component already carries).
      * Reverse flow is not modeled.  If `m_dot_in` becomes negative the energy
        balance will still integrate, but `h_in` would no longer represent the
        true outflow enthalpy (you'd need an upwinding switch on `h_in <-> h`).
    """

    #: P&ID-style SVG symbol for the UI canvas (file in
    #: ``hydrogen/components/icons/``; surfaced via the catalog as ``"icon"``).
    UI_ICON = "pressure_vessel.svg"

    def __init__(
        self,
        medium: CoolPropMedium,
        V: Annotated[float, ParamSpec("Internal control volume of the "
                    "vessel.", unit="m^3", default=0.001)],
        A_in: Annotated[float, ParamSpec("Inlet port area (used if inflow "
                       "kinetic energy is added).", unit="m^2", default=1e-3)],
        p_init: Annotated[float, ParamSpec("Initial vessel pressure.",
                         unit="Pa")] = 101325.0,
        T_init: Annotated[float, ParamSpec("Initial vessel temperature.",
                         unit="K")] = 293.15,
        leaky: Annotated[bool, ParamSpec("If true, expose a permeation `leak` "
                        "port that feeds the mass / energy balance; if false "
                        "the vessel is sealed.", structural=True)] = False,
        heat_ports: Annotated[int, ParamSpec("Number of conjugate `heat_{k}` "
                            "thermal ports (each publishes the bulk gas "
                            "temperature and feeds heat into the energy "
                            "balance); 0 = adiabatic.", unit="1",
                            structural=True)] = 0,
        leak_ports: Annotated[int, ParamSpec("Number of additional `leak_{k}` "
                            "permeation ports (each publishes the vessel "
                            "pressure as partial pressure and feeds the mass / "
                            "energy balance); 0 = none.", unit="1",
                            structural=True)] = 0,
        count: Annotated[float, _SPEC_COUNT] = 1.0,
    ):
        if int(heat_ports) < 0 or int(leak_ports) < 0:
            raise ValueError(
                f"PressureVessel: heat_ports / leak_ports must be >= 0; got "
                f"heat_ports={heat_ports}, leak_ports={leak_ports}")
        self.medium = medium
        self.V = V
        self.A_in = A_in
        self.p_init = p_init
        self.T_init = T_init
        self.leaky = bool(leaky)
        self.heat_ports = int(heat_ports)
        self.leak_ports = int(leak_ports)
        # Multiplicity: this one vessel stands in for `count` identical parallel
        # vessels.  A live `Parameter` (own, or shared from the `Tank` assembly)
        # that scales the stored control volume `V` -- and hence the extensive
        # mass / energy -- by N, leaving the intensive (p, h, T) states
        # unchanged.  Retunable without re-instantiating.
        self.count = count
        # Pre-compute thermodynamically consistent initial conditions so the t=0 Newton
        # solve starts near a converged state.  Seed the extensive states (m, U)
        # at the N-vessel scale so the Newton start is consistent with `V_total`.
        count_num = getattr(count, 'value', count)
        V_total = count_num * V
        self.h_init = float(medium.eval_h_pT(p_init, T_init))
        self.rho_init = float(medium.eval_rho_ph(p_init, self.h_init))
        self.m_init = self.rho_init * V_total
        self.U_init = self.m_init * self.h_init - p_init * V_total  # U = m*u = m*h - p*V
        super().__init__()

    def declare_components(self):
        spec = merged_param_specs(type(self))
        self.add_component('V', Parameter(self.V, **spec['V'].param_kwargs()))
        self.add_component('count', Parameter(self.count, **spec['count'].param_kwargs()))
        self.add_component('A_in', Parameter(self.A_in, **spec['A_in'].param_kwargs()))

        # Differential states (auto-attaches `der_m`, `der_U` companions).
        self.add_component('m', DifferentialVariable(self.m_init, "kg"))
        self.add_component('U', DifferentialVariable(self.U_init, "J"))

        # Vessel-average algebraic states.
        self.add_component('p', Variable(self.p_init, "Pa"))
        self.add_component('h', Variable(self.h_init, "J/kg"))

        # Inlet port (driven by the upstream component via the parent's connection eqs).
        self.add_component('p_in', Variable(self.p_init, "Pa"))
        self.add_component('h_in', Variable(self.h_init, "J/kg"))
        self.add_component('m_dot_in', Variable(0.0, "kg/s"))
        self.add_port('inlet', FluidPort_phm(
            self,
            channels={'p': self['p_in'], 'h': self['h_in'], 'm_dot': self['m_dot_in']},
            flow_orientation='in',
            medium=self.medium,
        ))

        if self.leaky:  # expose a permeation leak port (publishes vessel p)
            self.add_component('m_dot_leak', Variable(0.0, "kg/s"))
            self.add_port('leak', PermeationPort_pN(
                self,
                channels={'p_partial': self['p'], 'm_dot_leak': self['m_dot_leak']},
                flow_orientation='in',
                require_connection=True,
            ))

        # Conjugate heat ports: publish the bulk gas temperature, draw heat from
        # the energy balance.  `T = T(p, h)` is closed in `declare_equations`.
        if self.heat_ports > 0:
            self.add_component('T', Variable(self.T_init, "K"))
            for k in range(self.heat_ports):
                self.add_component(f'Q_dot_wall_{k}', Variable(0.0, "W"))
                self.add_port(f'heat_{k}', ThermalPort_TQ(
                    self,
                    channels={'T': self['T'], 'Q_dot': self[f'Q_dot_wall_{k}']},
                    flow_orientation='in',
                    require_connection=True,
                ))

        # Extra permeation ports (one per leaky wall), each publishing vessel p.
        for k in range(self.leak_ports):
            self.add_component(f'm_dot_leak_{k}', Variable(0.0, "kg/s"))
            self.add_port(f'leak_{k}', PermeationPort_pN(
                self,
                channels={'p_partial': self['p'], 'm_dot_leak': self[f'm_dot_leak_{k}']},
                flow_orientation='in',
                require_connection=True,
            ))

    def declare_equations(self):
        m = self['m'].symbol
        U = self['U'].symbol
        p = self['p'].symbol
        h = self['h'].symbol
        # `count` parallel vessels share the same intensive (p, h) state but
        # store `count` times the volume, so the EXTENSIVE control volume that
        # closes (m, U) <-> (p, h) is `count * V`.
        V = self['count'].symbol * self['V'].symbol
        p_in = self['p_in'].symbol
        h_in = self['h_in'].symbol

        rho = self.medium.rho_ph(p, h)

        # With m_dot at the port, the inflow mass rate is the port value itself
        # -- no density/area product needed.
        m_in_dot = self['m_dot_in'].symbol

        # A leaky vessel also gains/loses mass (and its carried enthalpy)
        # through the permeation port(s); `m_dot_leak < 0` when gas permeates
        # out.  Sum the single `leak` (if `leaky`) and any indexed `leak_{k}`.
        m_leak = self['m_dot_leak'].symbol if self.leaky else 0
        for k in range(self.leak_ports):
            m_leak = m_leak + self[f'm_dot_leak_{k}'].symbol

        # Conjugate wall heat into the gas (0 when adiabatic).
        Q_wall = 0
        for k in range(self.heat_ports):
            Q_wall = Q_wall + self[f'Q_dot_wall_{k}'].symbol

        # Continuity: m grows at the inflow + leak mass rate.
        eq_mass = self['der_m'].symbol - (m_in_dot + m_leak)
        # Energy: open system; inflow and leaked mass carry enthalpy, walls add heat.
        eq_energy = self['der_U'].symbol - (m_in_dot * h_in + m_leak * h + Q_wall)

        # Algebraic closure linking (m, U) to (p, h) via the equation of state.
        eq_density = m - rho * V
        eq_energy_state = U - m * h + p * V

        # Port pressure equality: vessel pressure feeds back as the upstream's back-pressure.
        eq_port_p = p_in - p

        eqs = [eq_mass, eq_energy, eq_density, eq_energy_state, eq_port_p]

        # Bulk-temperature closure (only when a conjugate heat port needs it).
        if self.heat_ports > 0:
            eqs.append(self['T'].symbol - self.medium.T_ph(p, h))
        return eqs


class MixingJunction(Model):
    """`N`-port well-mixed junction with smooth donor-cell upwind on enthalpy flux.

    Operates in two modes, selected via the `dynamic` flag:

        dynamic=True  (default)  -- mass + internal energy are differential
                                    states; the junction has compressible
                                    storage.  Required for closed loops
                                    (breaks rank-deficiency the same way
                                    `LoopBuffer` does) and for fast transients.
        dynamic=False            -- purely algebraic "ideal mixer" with
                                    instant mass and energy balance.  Smaller
                                    symbolic system, no initial conditions,
                                    no `V`.  Requires that the surrounding
                                    network determines `p` (at least one
                                    pressure boundary somewhere) and that the
                                    attached `m_dot`s aren't all independently
                                    over-prescribed (the algebraic mass
                                    balance must have a degree of freedom to
                                    close).  An explicit `h`-anchor
                                    regularization (see `h_anchor_strength`)
                                    keeps the energy balance well-conditioned
                                    at exact zero flow.

    Both modes share the same port API, the same smooth-blend port-enthalpy
    closure, and the same flow-reversal handling -- only the bulk mass /
    energy balance and the EoS closures differ.

    Sign convention (junction-centric, consistent with `m_dot_in` semantics
    elsewhere in the package -- positive m_dot means "flow into me"):

        m_dot_k > 0   ->   flow INTO the junction through port k (inflow)
        m_dot_k < 0   ->   flow OUT OF the junction through port k (outflow)

    Wire each port to the matching `_out` port of the adjacent component
    (`add_connection(pipe.m_dot_out, junction.m_dot_k)`); the directions then
    align automatically.

    Stream-variable port convention (per port, k = 0 .. N-1):

        p_k       - port pressure (always == p, glued via union-find)
        h_k       - port CARRIER enthalpy: the value any connected component
                    actually sees on its side of the wire.
                      * in outflow: h_k == h (well-mixed value flows out)
                      * in inflow : h_k == h_set_k (whatever upstream supplies)
                    blended smoothly across the zero-crossing.
        h_set_k   - port STREAM-IN enthalpy: the value the upstream component
                    *would* push into the junction if flow were inward at this
                    port.  The connected component MUST set `h_set_k` (e.g.
                    via `add_connection(src.h_set_out, junction.h_set_k)` or
                    by writing a residual `h_set_k - h_upstream == 0`); the
                    junction itself does not constrain it.  Modelica calls
                    the analogous concept a "stream variable" + `inStream()`.
        m_dot_k   - port mass flow rate (positive = into the junction).

    Decoupling the "stream-in" enthalpy from the "carrier" enthalpy is what
    makes a single, well-conditioned smooth-blend closure work at every flow
    direction; without it, the inflow-side residual collapses to `0 = 0`
    while the upstream's own `h = h_set` constraint persists, over-determining
    the global system.  See the design notes in `tests/test_mixing_junction.py`.

    Algebraic well-mixed conditions (both modes):
        p  - pressure                                             [Pa]
        h  - specific enthalpy                                    [J/kg]

    Dynamic-mode-only differential states:
        m  - total mass in the junction                           [kg]
        U  - total internal energy in the junction                [J]

    Equations (returned):

        # mass balance
        if dynamic:    dm/dt = sum_k m_dot_k
        if not dynamic: 0    = sum_k m_dot_k                     (algebraic)

        # energy balance, smooth donor-cell upwind on the per-port enthalpy
        # flux:
        flux_total = sum_k [ m_inflow_k * h_set_k - m_outflow_k * h ]

            if dynamic:    dU/dt = flux_total
            if not dynamic: 0    = flux_total
                                 + h_anchor_strength * (h_init - h)
                                                                   (algebraic
                                                                   + regularization)

        where the smooth `max`s are
            |m_dot_k|_smooth = sqrt(m_dot_k**2 + m_dot_eps**2)
            m_inflow_k       = (m_dot_k + |m_dot_k|_smooth) / 2   ~ max(m_dot_k, 0)
            m_outflow_k      = (|m_dot_k|_smooth - m_dot_k) / 2   ~ max(-m_dot_k, 0)

        # EoS closures (dynamic mode only -- they tie storage to (p, h))
        m = rho(p, h) * V
        U = m * h - p * V

        # per-port carrier-enthalpy closure (both modes, smooth blend,
        # always non-degenerate):
        h_k = alpha_k * h_set_k + (1 - alpha_k) * h
        where alpha_k = (1 + m_dot_k / |m_dot_k|_smooth) / 2  ~ step(m_dot_k > 0)

            - alpha_k -> 1 (port in heavy inflow):   h_k == h_set_k
            - alpha_k -> 0 (port in heavy outflow):  h_k == h
            - alpha_k = 0.5 (zero-flow):             h_k = (h_set_k + h) / 2

    Port pressure equalities (both modes, via union-find, eliminated
    structurally):
        p_k == p   for every k.

    Regularization of the quasi-static energy balance
    -------------------------------------------------
    At exact zero net flow the donor-cell coefficients collapse to
    `m_inflow_k = m_outflow_k = m_dot_eps / 2`, so the energy balance reduces
    to `(m_dot_eps / 2) * (sum h_set_k - N * h) = 0`, which still determines
    `h` but with a Jacobian row scaled by `m_dot_eps` -- tiny.  Newton can
    still converge but the step quality suffers.  We add an explicit
    `h`-anchor term that smoothly pulls `h` toward `h_init` only when the
    flux terms are small:

        flux_total + h_anchor_strength * (h_init - h)

    Default `h_anchor_strength = m_dot_eps` keeps the perturbation below
    `m_dot_eps * |h| ~ 1e-6 * 1e5 = 0.1 J/kg` at typical scales (well below
    Newton tol), while bumping the Jacobian floor up to `m_dot_eps` so the
    solver doesn't crawl at startup or after a reversal pass.  Pass
    `h_anchor_strength=0` to disable.  In `dynamic=True` mode this term is
    ignored because the EoS closure `U = m*h - p*V` already pins `h`
    independently of the flux balance.

    Other notes / simplifications:
      * Rigid wall (V constant in dynamic mode), no heat loss, no shaft work,
        no port-throttling.
      * Inflow / outflow kinetic energy is neglected (consistent with
        `PressureVessel` and `LoopBuffer`).
      * `m_dot_eps` controls the width of the smoothed direction-switch
        region.  Default `1e-6` kg/s is several orders below typical flow
        rates yet large enough to keep `d alpha / d m_dot` well-conditioned
        across the zero-crossing.  Tighten it (smaller value) for sharper
        switching at the cost of stiffer Newton iterations near reversal;
        loosen it for smoother but less direction-faithful blending.
    """

    UI_ICON = "mixing_junction.svg"

    #: When True, `declare_components` publishes one `FluidPort_phm` per port
    #: (`port_0` .. `port_{N-1}`) so the junction wires like any other
    #: thermofluid component.  Subclasses that expose their own directional
    #: ports (e.g. `LoopBuffer`) set this False to avoid duplicate connectors.
    _AUTO_FLUID_PORTS = True

    # `dynamic` toggles the bulk balance between differential storage (with
    # `der_m`/`der_U` states + EoS closures) and a purely algebraic mixer, so
    # the equation structure is NOT determined by the class alone.  Keying the
    # equation-template cache on it keeps a model mixing dynamic and
    # quasi-static junctions correct.  (This class also emits `add_connection`
    # side effects, which already routes it to the 'no-cache' path -- but the
    # key is declared defensively so correctness never relies on that.)
    def __init__(
        self,
        medium: CoolPropMedium,
        N: Annotated[int, ParamSpec("Number of ports (>= 2).", unit="1",
                    default=2)],
        V: Annotated[float | None, ParamSpec("Control volume (required for "
                    "dynamic=True storage; None for the algebraic mixer).",
                    unit="m^3", default=1e-3)] = None,
        p_init: Annotated[float, ParamSpec("Initial junction pressure.",
                         unit="Pa")] = 101325.0,
        T_init: Annotated[float, ParamSpec("Initial junction temperature.",
                         unit="K")] = 293.15,
        m_dot_eps: Annotated[float, ParamSpec("Smoothing scale of the donor-"
                            "cell direction switch (smaller = sharper but "
                            "stiffer).", unit="kg/s")] = 1e-6,
        dynamic: Annotated[bool, ParamSpec("If true, mass and internal energy "
                          "are differential storage states; if false a purely "
                          "algebraic ideal mixer.", structural=True)] = True,
        h_anchor_strength: Annotated[float | None, ParamSpec("Enthalpy "
                          "regulariser for the quasi-static energy balance; "
                          "None defaults to m_dot_eps (algebraic) or 0 "
                          "(dynamic).", unit="kg/s")] = None,
    ):
        if N < 2:
            raise ValueError(f"MixingJunction needs at least 2 ports, got N={N}")
        if dynamic and V is None:
            raise ValueError(
                "dynamic=True MixingJunction requires V (control volume) for "
                "the mass and internal-energy storage states.  Pass V=<m^3>, "
                "or set dynamic=False to use the purely-algebraic mixer."
            )
        self.medium = medium
        self.N = N
        self.V = V
        self.p_init = p_init
        self.T_init = T_init
        self.m_dot_eps = m_dot_eps
        self.dynamic = dynamic
        # Default the regularization to `m_dot_eps` for the quasi-static case
        # and to `0` for dynamic (where the EoS closure already conditions `h`).
        if h_anchor_strength is None:
            h_anchor_strength = 0.0 if dynamic else m_dot_eps
        self.h_anchor_strength = h_anchor_strength
        # Pre-compute thermodynamically consistent initial conditions.  Used
        # for variable seeds in both modes and for the storage states + EoS
        # closure in dynamic mode.
        self.h_init = float(medium.eval_h_pT(p_init, T_init))
        if dynamic:
            self.rho_init = float(medium.eval_rho_ph(p_init, self.h_init))
            self.m_init = self.rho_init * V
            self.U_init = self.m_init * self.h_init - p_init * V
        super().__init__()

    def declare_components(self):
        spec = merged_param_specs(type(self))
        # Well-mixed algebraic states (both modes).
        self.add_component('p', Variable(self.p_init, "Pa"))
        self.add_component('h', Variable(self.h_init, "J/kg"))

        # Direction-switch smoothing scale.  Held as a Parameter (not a baked
        # literal) so its appearance in `sqrt(m_dot**2 + m_dot_eps**2)` keeps
        # the equation template free of instance-varying numeric literals.
        self.add_component('m_dot_eps', Parameter(self.m_dot_eps, **spec['m_dot_eps'].param_kwargs()))

        # Storage states + volume parameter, dynamic mode only.
        if self.dynamic:
            self.add_component('V', Parameter(self.V, **spec['V'].param_kwargs()))
            self.add_component('m', DifferentialVariable(self.m_init, "kg"))
            self.add_component('U', DifferentialVariable(self.U_init, "J"))
        else:
            # Quasi-static `h`-anchor regularization constants, promoted to
            # Parameters for the same template-invariance reason (they appear
            # in the algebraic energy balance below).  `h_init` is computed
            # (no constructor arg), so it keeps an explicit unit.
            self.add_component('h_init', Parameter(self.h_init, "J/kg"))
            self.add_component('h_anchor_strength', Parameter(self.h_anchor_strength, **spec['h_anchor_strength'].param_kwargs()))

        # N ports.  Each port has both a CARRIER enthalpy (`h_k`, what the
        # downstream component actually sees through the wire) and a STREAM-IN
        # enthalpy (`h_set_k`, what the upstream would push into the junction
        # if flow were inward).  See the class docstring for why both are
        # needed for clean flow reversal.
        for k in range(self.N):
            self.add_component(f'p_{k}',     Variable(self.p_init, "Pa"))
            self.add_component(f'h_{k}',     Variable(self.h_init, "J/kg"))
            self.add_component(f'h_set_{k}', Variable(self.h_init, "J/kg"))
            self.add_component(f'm_dot_{k}', Variable(0.0, "kg/s"))

        # Publish each port as a standard FluidPort_phm so the junction wires
        # like every other thermofluid component (UI palette + Model.connect),
        # instead of requiring callers to hand-wire the `p_k`/`h_set_k`/`m_dot_k`
        # triple.  The across `h` channel binds to the per-port STREAM-IN
        # `h_set_k`: a connected upstream supplies its enthalpy there, which the
        # smooth donor-cell closure consumes to dictate the carrier `h_k`.  The
        # flow `m_dot_k` uses the junction-centric "into me" orientation shared
        # by every port in the package.
        if self._AUTO_FLUID_PORTS:
            for k in range(self.N):
                self.add_port(f'port_{k}', FluidPort_phm(
                    self,
                    channels={'p': self[f'p_{k}'],
                              'h': self[f'h_set_{k}'],
                              'm_dot': self[f'm_dot_{k}']},
                    flow_orientation='in',
                    medium=self.medium,
                ))

    def declare_equations(self):
        # No port-throttling: every port's pressure equals the well-mixed
        # pressure.  Routed via union-find so these never appear as residuals.
        for k in range(self.N):
            self.add_connection(self[f'p_{k}'], self['p'])

        p = self['p'].symbol
        h = self['h'].symbol
        m_dot_eps = self['m_dot_eps'].symbol

        # Accumulate mass / energy fluxes across ports, and emit one smoothed
        # direction-switch closure per port (these pieces are mode-independent).
        port_eqs = []
        sum_m_dot = 0
        sum_energy_flux = 0
        for k in range(self.N):
            m_dot_k = self[f'm_dot_{k}'].symbol
            h_k = self[f'h_{k}'].symbol
            h_set_k = self[f'h_set_{k}'].symbol
            # Smoothed |m_dot|, max(m_dot, 0), max(-m_dot, 0), step(m_dot > 0).
            abs_m = sp.sqrt(m_dot_k ** 2 + m_dot_eps ** 2)
            m_inflow_k = (m_dot_k + abs_m) / 2
            m_outflow_k = (abs_m - m_dot_k) / 2
            alpha_k = (1 + m_dot_k / abs_m) / 2

            sum_m_dot = sum_m_dot + m_dot_k
            # Donor-cell upwind on the energy flux: inflow brings in fluid
            # with the upstream's `h_set_k`; outflow carries away fluid with
            # the well-mixed `h`.  Smoothly weighted by the m_dot magnitudes
            # so the residual is C^0 across the zero-crossing.
            sum_energy_flux = sum_energy_flux + m_inflow_k * h_set_k - m_outflow_k * h
            # Carrier-h closure: a single, always-non-degenerate blend.
            # `(1 - alpha_k)` and `alpha_k` are smooth, strictly-positive
            # rational expressions of `m_dot_k`, so this residual stays a
            # proper Newton constraint at every flow direction -- including
            # the zero-crossing where it collapses to `h_k = (h + h_set_k)/2`.
            port_eqs.append(h_k - alpha_k * h_set_k - (1 - alpha_k) * h)

        if self.dynamic:
            # Mass + energy STORAGE residuals (Crank-Nicolson auto-couples
            # der_m, der_U to m, U).  EoS closures tie storage to (p, h).
            m = self['m'].symbol
            U = self['U'].symbol
            V = self['V'].symbol
            rho = self.medium.rho_ph(p, h)
            eq_mass = self['der_m'].symbol - sum_m_dot
            eq_energy = self['der_U'].symbol - sum_energy_flux
            eq_density = m - rho * V
            eq_energy_state = U - m * h + p * V
            return [eq_mass, eq_energy, eq_density, eq_energy_state] + port_eqs

        # Quasi-static mode: mass + energy balance as algebraic constraints,
        # no EoS, no V.  The energy balance carries an explicit `h`-anchor
        # regularization that smoothly pulls `h` toward `h_init` only when
        # the flux terms are tiny -- see the class docstring for the rationale
        # and the order-of-magnitude analysis.  Setting `h_anchor_strength=0`
        # disables it (use only if the network is guaranteed to never sit
        # at zero net flow).
        eq_mass = sum_m_dot
        eq_energy = sum_energy_flux + self['h_anchor_strength'].symbol * (self['h_init'].symbol - h)
        return [eq_mass, eq_energy] + port_eqs


class LoopBuffer(MixingJunction):
    """Two-port well-mixed buffer with directional `_in` / `_out` ports.

    Thin subclass over `MixingJunction(dynamic=True, N=2)` that aliases the
    indexed `_k` ports to the directional naming used throughout the rest
    of the package (`m_dot_in` > 0 means "flow into me", `m_dot_out` > 0
    means "flow out of me").  Apart from the names, everything physical
    -- mass + internal-energy storage, EoS closure, smooth donor-cell
    upwind, alpha-blend carrier -- comes from `MixingJunction`.

    Why this exists at all
    ----------------------
    Closed-loop pipe+pump topologies are structurally rank-deficient in
    steady state (continuity is implied because `rho*w` is conserved
    through every segment; adiabatic energy is implied because
    `h + w**2/2` is conserved).  The buffer's `m` and `U` differential
    states attach real residuals to the loop (`dm/dt = m_dot_in - m_dot_out`,
    `dU/dt = m_dot_in*h_in - m_dot_out*h` in forward flow) so that even
    at steady state `(m, U)` are pinned by initial conditions rather than
    collapsing to `0 = 0`.  See `tutorials/loop_pump_pipe.py` for the
    canonical usage.

    Bidirectional flow
    ------------------
    Unlike the legacy `LoopBuffer` (which was forward-only and would
    silently give wrong physics for `m_dot_in < 0`), this version
    inherits `MixingJunction`'s smooth donor-cell upwind, so flow
    reversal is handled cleanly:

      * Forward (`m_dot_in > 0`):  dU/dt contribution at inlet
        `=  m_dot_in * h_in  -  0 * h         = m_dot_in * h_in`
        (upstream's `h_in` flows in).
      * Reverse (`m_dot_in < 0`):  dU/dt contribution at inlet
        `=  0 * h_in  -  |m_dot_in| * h        = m_dot_in * h`
        (buffer's bulk `h` flows out through the inlet).

    The transition is C^0 across the zero-crossing thanks to the
    `sqrt(m_dot**2 + m_dot_eps**2)` smoothing inherited from
    `MixingJunction`, so Newton stays well-conditioned during reversal
    transients.

    Port API
    --------
    Modelica "flow into me" convention -- both ports' `m_dot_*` are positive
    when fluid enters the buffer through that face:

        p_in,  h_in,  m_dot_in       (driven by upstream;
                                      m_dot_in  > 0 = flow INTO buffer at inlet)
        p_out, h_out, m_dot_out      (drives downstream;
                                      m_dot_out > 0 = flow INTO buffer at outlet
                                                      = reverse axial flow)

    Mapping onto the inherited `MixingJunction` ports (the junction already
    uses "into me" semantics on every indexed port, so the two-port aliases
    collapse to direct unions with no sign flips):

        p_in       <-> p_0          (unioned)
        m_dot_in   <-> m_dot_0      (unioned, both "into buffer at port 0")
        h_in       <-> h_set_0      (h_in plays the role of the inlet's
                                     stream-in enthalpy -- this is what
                                     forward flow physically carries into
                                     the buffer)
        p_out      <-> p_1          (unioned)
        h_out      <-> h_1          (carrier; collapses to bulk h via the
                                     pin on h_set_1 below)
        m_dot_out  <-> m_dot_1      (unioned, both "into buffer at port 1")
        h_set_1     pinned to h     (the buffer's port API does NOT expose
                                     a separate downstream stream-in; this
                                     pin collapses the port-1 blend to
                                     `h_1 == h`, preserving the legacy
                                     `h_out == h` semantics in both
                                     directions)

    Reverse-flow physics caveat
    ---------------------------
    Because `h_set_1` is pinned to bulk `h`, reverse flow at the outlet
    is modelled as "buffer absorbing fluid back at its own h" -- the
    outlet contributes nothing to dU/dt in reverse.  For a network where
    the *downstream* component would push physically different `h` back
    into the buffer through the outlet port, use `MixingJunction(N=2)`
    directly and wire its `h_set_1` to the downstream's stream-in
    enthalpy.  All the inlet reversal physics, however, is exact.
    """

    UI_ICON = "loop_buffer.svg"

    # LoopBuffer exposes its own directional `inlet`/`outlet` ports below, so it
    # suppresses the inherited indexed `port_k` connectors to avoid duplicates.
    _AUTO_FLUID_PORTS = False

    def __init__(self, medium: CoolPropMedium, V,
                 p_init=101325.0, T_init=293.15, m_dot_eps=1e-6):
        super().__init__(medium=medium, N=2, V=V,
                         p_init=p_init, T_init=T_init,
                         m_dot_eps=m_dot_eps, dynamic=True)

    def declare_components(self):
        # Inherit the indexed _k ports + storage states + p, h, V.
        super().declare_components()
        # Add the directional alias ports.  Seeded with the same values as
        # the indexed ports so Newton starts on (or near) the manifold.
        self.add_component('p_in',      Variable(self.p_init, "Pa"))
        self.add_component('h_in',      Variable(self.h_init, "J/kg"))
        self.add_component('m_dot_in',  Variable(0.0, "kg/s"))
        self.add_component('p_out',     Variable(self.p_init, "Pa"))
        self.add_component('h_out',     Variable(self.h_init, "J/kg"))
        self.add_component('m_dot_out', Variable(0.0, "kg/s"))
        self.add_port('inlet', FluidPort_phm(
            self,
            channels={'p': self['p_in'], 'h': self['h_in'], 'm_dot': self['m_dot_in']},
            flow_orientation='in',
            medium=self.medium,
        ))
        self.add_port('outlet', FluidPort_phm(
            self,
            channels={'p': self['p_out'], 'h': self['h_out'], 'm_dot': self['m_dot_out']},
            flow_orientation='in',
            medium=self.medium,
        ))

    def declare_equations(self):
        # Pull in the parent's storage residuals + port blends.
        eqs = super().declare_equations()

        # Inlet alias (port 0, no sign flip on m_dot).  Unioning `h_in` with
        # `h_set_0` makes h_in serve as the inlet's stream-in -- matches the
        # original "upstream supplies h_in" semantics, and the parent's
        # smooth-blend port closure now handles the reversal automatically.
        self.add_connection(self['p_in'],     self['p_0'])
        self.add_connection(self['m_dot_in'], self['m_dot_0'])
        self.add_connection(self['h_in'],     self['h_set_0'])

        # Outlet alias (port 1).  `h_out` is unioned with the carrier `h_1`;
        # we then pin h_set_1 to bulk h below, which makes the parent's
        # port-1 blend `h_1 = alpha_1*h_set_1 + (1-alpha_1)*h` collapse to
        # `h_1 == h` for every direction -- so `h_out == h` always, just
        # like the legacy LoopBuffer.
        self.add_connection(self['p_out'],    self['p_1'])
        self.add_connection(self['h_out'],    self['h_1'])

        # Under "flow into me" the buffer's `m_dot_out` and the parent's
        # `m_dot_1` are measuring the same physical quantity (both positive
        # when fluid enters the buffer at port 1), so they're unioned with
        # no sign flip -- UF eliminates one of {m_dot_out, m_dot_1} cleanly
        # at instantiate time.
        self.add_connection(self['m_dot_out'], self['m_dot_1'])
        # Pin downstream stream-in to bulk h (no separate API for it).
        # Trivially linear -- the reducer eliminates h_set_1 = h.
        eqs.append(self['h_set_1'].symbol - self['h'].symbol)

        return eqs



