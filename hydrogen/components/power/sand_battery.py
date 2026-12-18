"""Sand battery: electric charging, gas discharging, 3-D field in the solid."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Annotated

from ...describe import is_describe_only
from ...medium import CoolPropMedium
from ...model import Model, Parameter, Variable
from ...paramspec import ParamSpec, merged_param_specs
from ..control.control_components import RealSignal
from ..thermofluid.flow import MixingJunction, SegmentedChannel, Splitter
from ..thermofluid.ports import FluidPort_phm

__all__ = ["SandBattery", "ProbePoint"]


@dataclass
class ProbePoint:
    """A named point in the solid whose temperature is recorded as ``T_<name>``."""

    name: Annotated[str, ParamSpec("Name of the point; its temperature is "
                   "recorded as T_<name>.", default="core")]
    r: Annotated[float, ParamSpec("Distance from the battery axis.", unit="m")] = 0.0
    angle: Annotated[float, ParamSpec("Angle around the axis; the first pipe is at 0, "
                    "the first heater rod half a spacing further.", unit="deg")] = 0.0
    z: Annotated[float, ParamSpec("Height above the bottom of the sand.",
                unit="m")] = 0.5

    def xyz(self) -> tuple[float, float, float]:
        a = math.radians(self.angle)
        return self.r * math.cos(a), self.r * math.sin(a), self.z

    def to_spec(self) -> dict:
        return {"__type__": "ProbePoint", **asdict(self)}

    @classmethod
    def from_spec(cls, d: dict) -> "ProbePoint":
        return cls(**{k: v for k, v in d.items() if k != "__type__"})


def _ring(n, radius, shift=0.0):
    """``n`` evenly spaced (x, y) on a circle, the first ``shift`` spacings past 0."""
    return [(radius * math.cos(2 * math.pi * (k + shift) / n),
             radius * math.sin(2 * math.pi * (k + shift) / n)) for k in range(n)]


class SandBattery(Model):
    """Sand battery: an insulated sand cylinder with electric heater rods and gas pipes.

    The sand, its insulation and the rods are one 3-D finite-element
    temperature field.  Electric power ``P_heat`` is released in the rods; the
    gas flows upwards through ``n_pipes`` identical vertical pipes, which take
    heat from the solid segment by segment.  All are solved together, also with
    the flow shut off completely (the gas then just stands in the pipes).

    Ports: ``inlet`` / ``outlet`` (gas), ``P_heat`` (signal in, total power of
    all rods).  Signals out: mean temperatures ``T_sand`` and ``T_heater``, gas
    outlet temperature ``T_out``, heat given to the gas ``Q_gas``, heat lost to
    the surroundings ``Q_loss``, and heat stored ``E_stored`` (above 20 degC,
    sand + insulation + rods).  Every entry of ``probes`` adds ``T_<name>``.

    With ``ambient_signal`` the temperature of the surroundings comes from the port ``T_ambient``,
    e.g. of the outdoor air or of the room the battery stands in.

    Pipes sit evenly on one ring and rods on another, both given as a fraction
    of the sand radius, so they follow a change of diameter.  Buoyancy of the
    gas is neglected.

    ``rod_fins`` / ``pipe_fins`` put a metal sleeve with that many straight
    fins around every rod / pipe; they spread the heat into the sand.

    With ``slice_only`` just the smallest part that repeats (and is mirrored)
    around the axis is meshed and solved, e.g. 1/8 for 4 rods and 8 pipes.
    Everything the ports and signals give is still that of the whole battery.

    Needs the FEM environment (``pixi install``) to run.
    """

    UI_ICON = "sand_battery.svg"
    UI_RIGHT_PORTS = ("T_sand", "T_heater", "Q_gas", "Q_loss", "E_stored")
    #: holds an FEM block: such models may run on several MPI ranks
    _contains_external_block = True
    _cache_key_flags = ("_probe_names",)

    def __init__(
        self,
        medium: CoolPropMedium,
        d_sand: Annotated[float, ParamSpec("Diameter of the sand cylinder.", unit="m",
                         structural=True, ui_label=True)] = 1.0,
        h_sand: Annotated[float, ParamSpec("Height of the sand cylinder.", unit="m",
                         structural=True, ui_label=True)] = 1.0,
        t_insulation: Annotated[float, ParamSpec("Insulation thickness (side, top and "
                               "bottom).", unit="m", structural=True)] = 0.2,
        n_pipes: Annotated[int, ParamSpec("Number of gas pipes.", unit="1",
                          structural=True, ui_label=True)] = 6,
        d_pipe: Annotated[float, ParamSpec("Inner diameter of a gas pipe.", unit="m",
                         structural=True)] = 0.05,
        pipe_ring: Annotated[float, ParamSpec("Radius of the ring of pipes, as a "
                            "fraction of the sand radius.", unit="1",
                            structural=True)] = 0.5,
        n_rods: Annotated[int, ParamSpec("Number of electric heater rods.", unit="1",
                         structural=True)] = 6,
        d_rod: Annotated[float, ParamSpec("Diameter of a heater rod.", unit="m",
                        structural=True)] = 0.03,
        rod_length: Annotated[float, ParamSpec("Length of the heater rods, as a fraction "
                             "of the sand height (centred).", unit="1",
                             structural=True)] = 0.8,
        rod_ring: Annotated[float, ParamSpec("Radius of the ring of rods, as a fraction "
                           "of the sand radius.", unit="1", structural=True)] = 0.5,
        rod_angle: Annotated[float | None, ParamSpec("Angle from the first pipe to the "
                            "first rod. Empty: half the spacing of the rods.",
                            unit="deg", structural=True)] = None,
        rod_fins: Annotated[int, ParamSpec("Metal fins around each heater rod, on a sleeve. "
                           "0: bare rods.", unit="1", structural=True)] = 0,
        rod_fin_length: Annotated[float, ParamSpec("Length of a rod's fins, outwards from "
                                 "the sleeve.", unit="m", structural=True)] = 0.02,
        pipe_fins: Annotated[int, ParamSpec("Metal fins around each gas pipe, on a sleeve "
                            "as high as the sand. 0: bare pipes.", unit="1",
                            structural=True)] = 0,
        pipe_fin_length: Annotated[float, ParamSpec("Length of a pipe's fins, outwards from "
                                  "the sleeve.", unit="m", structural=True)] = 0.02,
        pipe_fin_height: Annotated[float, ParamSpec("Height of the pipe fins, as a fraction "
                                  "of the sand height (centred).", unit="1",
                                  structural=True)] = 0.9,
        fin_thickness: Annotated[float, ParamSpec("Thickness of fins and sleeves.", unit="m",
                                structural=True)] = 0.005,
        slice_only: Annotated[bool, ParamSpec("Solve only the part that repeats around the "
                             "axis; all results are still for the whole battery. Faster "
                             "with the same mesh size. Refused if pipes and rods have no "
                             "common symmetry.", structural=True)] = False,
        probes: Annotated[list[ProbePoint] | None, ParamSpec(
            "Points in the solid whose temperatures are recorded as T_<name>.")] = None,
        T_init: Annotated[float, ParamSpec("Initial temperature of the solid.",
                         unit="K")] = 293.15,
        p_init: Annotated[float, ParamSpec("Initial pressure of the gas in the pipes: that of what "
                         "the battery is connected to.", unit="Pa")] = 101325.0,
        T_ambient: Annotated[float, ParamSpec("Temperature of the surroundings.",
                            unit="K")] = 293.15,
        ambient_signal: Annotated[bool, ParamSpec("Take the temperature of the surroundings from "
                                 "the signal port T_ambient.", structural=True)] = False,
        h_ext: Annotated[float, ParamSpec("Heat transfer coefficient on the outer "
                        "surface.", unit="W/(m^2*K)")] = 8.0,
        sand_rho: Annotated[float, ParamSpec("Sand: bulk density.", unit="kg/m^3")] = 1600.0,
        sand_cp: Annotated[float, ParamSpec("Sand: specific heat capacity at 20 degC.",
                          unit="J/(kg*K)")] = 758.0,
        sand_cp_slope: Annotated[float, ParamSpec("Sand: change of the heat capacity per "
                                "kelvin.", unit="J/(kg*K^2)")] = 0.4,
        sand_k: Annotated[float, ParamSpec("Sand: thermal conductivity at 20 degC.",
                         unit="W/(m*K)")] = 0.26,
        sand_k_slope: Annotated[float, ParamSpec("Sand: change of the conductivity per "
                               "kelvin.", unit="W/(m*K^2)")] = 3e-4,
        insulation_rho: Annotated[float, ParamSpec("Insulation: density.",
                                 unit="kg/m^3")] = 120.0,
        insulation_cp: Annotated[float, ParamSpec("Insulation: specific heat capacity.",
                                unit="J/(kg*K)")] = 840.0,
        insulation_k: Annotated[float, ParamSpec("Insulation: thermal conductivity at "
                               "20 degC.", unit="W/(m*K)")] = 0.037,
        insulation_k_slope: Annotated[float, ParamSpec("Insulation: change of the "
                                     "conductivity per kelvin.",
                                     unit="W/(m*K^2)")] = 1e-4,
        rod_rho: Annotated[float, ParamSpec("Heater rods: density.",
                          unit="kg/m^3")] = 7800.0,
        rod_cp: Annotated[float, ParamSpec("Heater rods: specific heat capacity.",
                         unit="J/(kg*K)")] = 500.0,
        rod_k: Annotated[float, ParamSpec("Heater rods: thermal conductivity.",
                        unit="W/(m*K)")] = 20.0,
        fin_rho: Annotated[float, ParamSpec("Fins and sleeves: density.",
                          unit="kg/m^3")] = 7850.0,
        fin_cp: Annotated[float, ParamSpec("Fins and sleeves: specific heat capacity.",
                         unit="J/(kg*K)")] = 450.0,
        fin_k: Annotated[float, ParamSpec("Fins and sleeves: thermal conductivity.",
                        unit="W/(m*K)")] = 16.0,
        epsilon: Annotated[float, ParamSpec("Roughness of the pipe wall.",
                          unit="m")] = 1e-5,
        n_segments: Annotated[int, ParamSpec("Segments along each pipe.", unit="1",
                             structural=True)] = 8,
        mesh_size: Annotated[float, ParamSpec("Largest element edge, away from pipes "
                            "and rods.", unit="m", structural=True)] = 0.12,
        mesh_around: Annotated[int, ParamSpec("Element edges around each pipe and rod; "
                              "more resolves the steep gradients there better.",
                              unit="1", structural=True)] = 8,
        mesh_fins: Annotated[float | None, ParamSpec("Element edge at the fins and sleeves. Empty: "
                            "their thickness.", unit="m", structural=True)] = None,
        mesh_growth: Annotated[float, ParamSpec("How fast elements grow away from pipes, "
                              "rods and fins: edge per metre of distance.", unit="1",
                              structural=True)] = 0.5,
        linear_solver: Annotated[str, ParamSpec(
            "How the linear systems are solved: 'krylov' (iterative, less memory, for "
            "normal meshes) or 'direct' (for small meshes).",
            choices=("krylov", "direct"))] = "krylov",
    ):
        args = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        for name, value in args.items():
            setattr(self, name, value)
        for name in ("n_pipes", "n_rods", "n_segments", "mesh_around", "rod_fins",
                     "pipe_fins"):
            setattr(self, name, int(args[name]))
        self.probes = list(probes or [])
        self._probe_names = tuple(p.name for p in self.probes)
        self._check()
        self._set_slice()
        self._h_init = float(medium.eval_h_pT(self.p_init, 293.15))
        super().__init__()

    # ------------------------------------------------------------------ #
    # geometry
    # ------------------------------------------------------------------ #
    def pipe_positions(self):
        return _ring(self.n_pipes, self.pipe_ring * self.d_sand / 2)

    def rod_positions(self):
        shift = 0.5 if self.rod_angle is None else self.rod_angle * self.n_rods / 360.0
        return _ring(self.n_rods, self.rod_ring * self.d_sand / 2, shift=shift)

    def _set_slice(self):
        """``_slice``: (first angle, opening angle) of the part to solve or None,
        ``_parts``: how many such parts make the battery, ``_pipes``: the pipes
        in it as (position, number of real pipes it stands for)."""
        self._slice, self._parts = None, 1
        self._pipes = [(p, 1.0) for p in self.pipe_positions()]
        self._rods = self.rod_positions()
        if not self.slice_only:
            return
        # a ring of n bodies is mirrored by the lines at its first angle + j*180/n
        fold = math.gcd(self.n_pipes, self.n_rods)
        first = (180.0 / self.n_rods if self.rod_angle is None else self.rod_angle)
        start = next((a for a in (180.0 * j / self.n_pipes for j in range(2 * self.n_pipes))
                      if abs(math.remainder(a - first, 180.0 / self.n_rods)) < 1e-6), None)
        if start is None:
            raise ValueError("SandBattery: slice_only needs pipes and rods that are mirrored "
                             "by a common plane: change rod_angle (empty always works)")
        opening = 180.0 / fold
        self._slice, self._parts = (math.radians(start), math.radians(opening)), 2 * fold

        def share(pos):
            """1 inside the slice, 1/2 on one of its planes, 0 outside."""
            a = (math.degrees(math.atan2(pos[1], pos[0])) - start) % 360.0
            if min(a, 360.0 - a, abs(a - opening)) < 1e-6:
                return 0.5
            return 1.0 if a < opening else 0.0

        if self.pipe_ring == 0 or self.rod_ring == 0:
            raise ValueError("SandBattery: slice_only needs pipes and rods away from the axis")
        self._pipes = [(p, self._parts * share(p)) for p, _ in self._pipes if share(p)]
        self._rods = [r for r in self._rods if share(r)]

    def slice_copies(self) -> list:
        """The matrices that put the solved slice in all its places: it and its
        mirror image, turned around the axis.  Empty if all is solved."""
        if not self._slice:
            return []
        start, opening = self._slice
        out = []
        for j in range(self._parts):
            # slice j touches slice j-1 in a mirror plane, so every other is mirrored
            turn = start + j * opening if j % 2 == 0 else start + (j + 1) * opening
            c, s = math.cos(turn - start), math.sin(turn - start)
            if j % 2 == 0:
                out.append([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            else:
                c, s = math.cos(turn + start), math.sin(turn + start)
                out.append([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, 1.0]])
        return out

    def probe_position(self, probe) -> tuple[float, float, float]:
        """Where ``probe`` is read: with ``slice_only`` at its mirror image in the
        slice, which has the same temperature."""
        x, y, z = probe.xyz()
        if self._slice:
            start, opening = self._slice
            a = (math.atan2(y, x) - start) % (2 * opening)
            a, r = start + min(a, 2 * opening - a), math.hypot(x, y)
            x, y = r * math.cos(a), r * math.sin(a)
        return x, y, z

    #: goes up whenever the mesh script changes, so old cached meshes are not used
    MESH_VERSION = 3

    def mesh_kwargs(self) -> dict:
        """Everything the mesh depends on (arguments of the mesh script).  The
        mesh is cached by these, so 1 and 1.0 must give the same."""
        more = {}                            # (left out: the mesh of earlier versions)
        if self.rod_fins or self.pipe_fins:
            more["fins"] = dict(
                rod=(self.rod_fins, float(self.rod_fin_length)),
                pipe=(self.pipe_fins, float(self.pipe_fin_length),
                      float(self.pipe_fin_height * self.h_sand)),
                thickness=float(self.fin_thickness),
                size=float(self.mesh_fins or self.fin_thickness))
        if self._slice:
            more["part"] = self._slice
        if self.mesh_growth != 0.5:
            more["growth"] = float(self.mesh_growth)
        return dict(d_sand=float(self.d_sand), h_sand=float(self.h_sand),
                    t_ins=float(self.t_insulation),
                    pipes=[p for p, _ in self._pipes], d_pipe=float(self.d_pipe),
                    n_seg=self.n_segments, rods=self._rods,
                    d_rod=float(self.d_rod), l_rod=float(self.rod_length * self.h_sand),
                    mesh_size=float(self.mesh_size), n_around=self.mesh_around,
                    **more)

    def _check(self):
        """Refuse a geometry that cannot be meshed, saying what to change."""
        def need(ok, text):
            if not ok:
                raise ValueError(f"SandBattery: {text}")

        finned = ["rod_fin_length"] * (self.rod_fins > 0) + ["pipe_fin_length"] * (
            self.pipe_fins > 0)
        if finned:
            finned.append("fin_thickness")
            if self.mesh_fins is not None:
                finned.append("mesh_fins")
        for name in ("d_sand", "h_sand", "t_insulation", "d_pipe", "d_rod",
                     "mesh_size", "mesh_growth", *finned):
            need(getattr(self, name) > 0, f"{name} must be > 0")
        for name in ("n_pipes", "n_rods", "n_segments"):
            need(getattr(self, name) >= 1, f"{name} must be at least 1")
        need(self.mesh_around >= 4, "mesh_around must be at least 4")
        need(0 < self.rod_length < 1, "rod_length is a fraction of the sand height "
             "and must be between 0 and 1")
        need(0 < self.pipe_fin_height < 1 or not self.pipe_fins, "pipe_fin_height is a "
             "fraction of the sand height and must be between 0 and 1")
        d_bodies = []
        for kind, d, fins, length in (
                ("pipe", self.d_pipe, self.pipe_fins, self.pipe_fin_length),
                ("heater rod", self.d_rod, self.rod_fins, self.rod_fin_length)):
            need(fins >= 0, f"the number of fins of a {kind} must not be negative")
            sleeve = d + 2 * self.fin_thickness
            need(not fins or fins * self.fin_thickness < 0.8 * math.pi * sleeve,
                 f"the fins of a {kind} do not fit around it: use fewer or thinner ones")
            d_bodies.append(sleeve + 2 * length if fins else d)
        d_pipe, d_rod = d_bodies             # with their fins
        bodies = ([("pipe", p, d_pipe) for p in self.pipe_positions()]
                  + [("heater rod", r, d_rod) for r in self.rod_positions()])
        for kind, pos, d in bodies:
            need(math.hypot(*pos) + 0.6 * d < self.d_sand / 2,
                 f"a {kind} does not fit inside the sand: reduce its ring or its "
                 "diameter, or enlarge d_sand")
        for i, (kind, pos, d) in enumerate(bodies):
            for other, pos2, d2 in bodies[:i]:
                need(math.dist(pos, pos2) > 0.55 * (d + d2),
                     f"a {kind} and a {other} overlap or nearly touch: change the "
                     "rings, the diameters, the fins or the numbers")
        need(len(set(self._probe_names)) == len(self.probes),
             "probe names must be different from each other")
        for p in self.probes:
            need(p.name.isidentifier(), f"probe name {p.name!r} must be a word made of "
                 "letters, digits and _")
            need(p.name not in ("sand", "heater", "out"),
                 f"probe name {p.name!r} is already used by the battery itself")
            x, y, z = p.xyz()
            need(p.r < 0.49 * self.d_sand + self.t_insulation
                 and -self.t_insulation < z < self.h_sand + self.t_insulation,
                 f"probe {p.name!r} lies outside the battery")
            need(all(math.dist((x, y), q) > self.d_pipe / 2 for q in self.pipe_positions()),
                 f"probe {p.name!r} lies inside a pipe; probes measure the solid")

    # ------------------------------------------------------------------ #
    # model
    # ------------------------------------------------------------------ #
    _SIGNALS = (("T_sand", "K", "Mean sand temperature."),
                ("T_heater", "K", "Mean heater rod temperature."),
                ("T_out", "K", "Gas temperature at the outlet."),
                ("Q_gas", "W", "Heat flow from the solid to the gas."),
                ("Q_loss", "W", "Heat flow lost to the surroundings."),
                ("E_stored", "J", "Heat stored in the solid, above 20 degC."))

    #: typical heat flow of one pipe segment [W] (Newton convergence weight)
    _Q_SCALE = 100.0

    def _add_variable(self, name, value, unit, description):
        self.add_component(name, Variable(value, unit))
        self[name].description = description          # shown by the UI

    def declare_components(self):
        T0 = self.T_init
        # on the battery itself (the field reads them there), so a change
        # reaches a running model as "battery.h_ext"
        spec = merged_param_specs(type(self))
        if self.ambient_signal:
            self._add_variable("T_ambient", self.T_ambient, "K",
                               "Temperature of the surroundings.")
            self.add_port("T_ambient", RealSignal.as_input(self, self["T_ambient"],
                                                           name="T_ambient"))
        for name in ("h_ext",) if self.ambient_signal else ("T_ambient", "h_ext"):
            self.add_component(name, Parameter(getattr(self, name),
                                               **spec[name].param_kwargs()))
        self._add_variable("P_heat", 0.0, "W", "Electric power of all heater rods.")
        self.add_port("P_heat", RealSignal.as_input(self, self["P_heat"], name="P_heat"))
        for name, unit, text in self._SIGNALS:
            self._add_variable(name, T0 if unit == "K" else 0.0, unit, text)
            self.add_port(name, RealSignal.as_output(self, self[name], name=name))
        for p in self.probes:
            self._add_variable(f"T_{p.name}", T0, "K",
                               f"Solid temperature at the point {p.name!r}.")

        # One channel per pipe of the solved part: they lie differently to the
        # rods, so each has its own temperatures.  `count` is the number of real
        # pipes that are the mirror images of this one, itself included.
        n = len(self._pipes)
        self.add_component("split", Splitter(self.medium, K=n, p_init=self.p_init))
        for k in range(n):
            # 'compressible': gas standing in a closed pipe stores heat and
            # expands; the quasi-steady levels cannot represent zero flow
            self.add_component(f"pipe_{k}", SegmentedChannel(
                self.medium, D=self.d_pipe, L=self.h_sand, epsilon=self.epsilon, z_in=0.0,
                z_out=0.0, N=self.n_segments, heat_port=True, dynamic="compressible",
                p_init=self.p_init, count=self._pipes[k][1]))
            # Wall heat flows are tens of watts when gas flows.  With the
            # default scale (1 W) Newton has to settle the few milliwatts of
            # standing gas to a microwatt, below the noise of the gas tables.
            for i in range(self.n_segments):
                self[f"pipe_{k}"][f"q_inflow_{i}"].scale = self._Q_SCALE
        self.add_component("merge", MixingJunction(self.medium, N=n + 1, dynamic=False,
                                                    p_init=self.p_init))
        for side in ("inlet", "outlet"):
            s = side[:-3]        # "in" / "out"
            self.add_component(f"p_{s}", Variable(self.p_init, "Pa"))
            self.add_component(f"h_{s}", Variable(self._h_init, "J/kg"))
            self.add_component(f"m_dot_{s}", Variable(0.0, "kg/s"))
            self.add_port(side, FluidPort_phm(
                self, channels={"p": self[f"p_{s}"], "h": self[f"h_{s}"],
                                "m_dot": self[f"m_dot_{s}"]},
                flow_orientation="in", medium=self.medium))

        if not is_describe_only():
            self.add_component("solid", self._field_block())
            for k in range(n):
                for i in range(self.n_segments):
                    self["solid"][f"bore_{k}_Q_{i}"].scale = self._Q_SCALE

    def field_blocks(self) -> dict:
        """The 3-D fields of this component, for choosing one before it is
        built: ``{block: {field: unit}}``."""
        return {"solid": {"T": "K"}}

    def _field_block(self):
        try:
            from ._sand_battery_field import SandBatteryField
        except ImportError as exc:
            raise ImportError(
                "SandBattery needs the FEM environment (dolfinx): run "
                "`pixi install` in the hydrogen repository and start hydrogen with "
                f"`pixi run`. ({exc})") from exc
        return SandBatteryField(self, linear_solver=self.linear_solver,
                                jacobian="adaptive")

    def declare_equations(self):
        n, solid, split, merge = (len(self._pipes), self["solid"], self["split"],
                                  self["merge"])
        # the battery's own ports are the splitter's inlet and the junction's
        # last port, seen from inside: same variables, no sign change
        for c in ("p", "h"):
            self.add_connection(self[f"{c}_in"], split[f"{c}_in"])
        self.add_connection(self["p_out"], merge[f"p_{n}"])
        self.add_connection(self["m_dot_in"], split["m_dot_in"])
        self.add_connection(self["m_dot_out"], merge[f"m_dot_{n}"])
        self.add_connection(self["h_out"], merge[f"h_set_{n}"])
        for k in range(n):
            pipe = self[f"pipe_{k}"]
            self.connect(split.ports[f"outlet_{k}"], pipe.ports["inlet"])
            self.connect(pipe.ports["outlet"], merge.ports[f"port_{k}"])
            for wall, patch in zip(pipe.segment_wall_ports,
                                   solid.bundle_ports(f"bore_{k}")):
                self.connect(wall, patch)
        self.add_connection(self["P_heat"], solid["P_heat"])
        if self.ambient_signal:
            self.add_connection(self["T_ambient"], solid["T_ambient"])
        for name in ("T_sand", "T_heater", "Q_loss", "E_stored",
                     *(f"T_{p.name}" for p in self.probes)):
            self.add_connection(self[name], solid[name])

        into_solid = sum(solid[f"bore_{k}_Q_{i}"].symbol
                         for k in range(n) for i in range(self.n_segments))
        return [
            # the gas leaves with the mixed enthalpy of the pipes
            self["h_out"].symbol - merge["h"].symbol,
            self["T_out"].symbol - self.medium.T_ph(self["p_out"].symbol,
                                                    self["h_out"].symbol),
            self["Q_gas"].symbol + into_solid,
        ]
