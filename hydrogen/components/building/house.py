"""A building: one zone in a box, under sun and weather."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Annotated

import numpy as np
import sympy as sp

from ...medium import CoolPropMedium
from ...model import DifferentialVariable, Input, Model, Parameter, Variable
from ...paramspec import ParamSpec
from ..control.control_components import RealSignal
from ..power._sun import SIGMA
from ..power.weather import WeatherPort
from ..thermofluid.ports import FluidPort_phm, ThermalPort_TQ
from . import _physics as ph

__all__ = ["Building", "BuildingLayer"]


@dataclass
class BuildingLayer:
    """One layer of a wall, roof or floor."""

    name: Annotated[str, ParamSpec("What it is made of.", default="brick")]
    thickness: Annotated[float, ParamSpec("Thickness.", unit="m", default=0.1)]
    k: Annotated[float, ParamSpec("Thermal conductivity.", unit="W/(m*K)", default=0.6)]
    rho: Annotated[float, ParamSpec("Density. 0: the layer stores no heat.", unit="kg/m^3",
                  default=1400.0)]
    cp: Annotated[float, ParamSpec("Specific heat capacity.", unit="J/(kg*K)",
                 default=1000.0)]

    def to_spec(self) -> dict:
        return {"__type__": "BuildingLayer", **asdict(self)}

    @classmethod
    def from_spec(cls, d: dict) -> "BuildingLayer":
        return cls(**{k: v for k, v in d.items() if k != "__type__"})


#: heat stored inside the insulation [J/(m^2 K)], between the light and heavy classes of ISO 52016-1
_MASS = {"light": 50e3, "medium": 110e3, "heavy": 250e3}
_SIDES = ("front", "right", "back", "left")
_GROUND, _AIR, _NOTHING = "ground", "outside air", "heated room"

#: hour by hour, how the gains of a home are spread over the day (mean 1)
_HOME = np.array([.55, .5, .5, .5, .5, .6, .9, 1.2, 1.0, .8, .8, .9,
                  1.1, 1.0, .9, .9, 1.1, 1.5, 1.9, 2.0, 1.8, 1.5, 1.0, .7])
_HOME = _HOME / _HOME.mean()


def _layers_for(U, kind, mass):
    """Plaster, insulation and an inner part as heavy as ``mass`` says, with
    the U-value ``U`` (which includes the air films)."""
    inner = BuildingLayer("masonry", _MASS[mass] / 1.4e6, 0.8, 1400.0, 1000.0)
    outer = BuildingLayer("plaster", 0.01, 0.8, 1600.0, 1000.0)
    R = 1.0 / U - ph.R_SI[kind] - ph.R_SE - sum(l.thickness / l.k for l in (inner, outer))
    if R < 0.01:
        raise ValueError(f"Building: U_{kind} = {U:g} W/(m^2*K) is not possible with "
                         f"{mass!r} mass: lower it, take a lighter one, or give the layers")
    return [outer, BuildingLayer("insulation", 0.035 * R, 0.035, 30.0, 1400.0), inner]


def _clock(text, what):
    try:
        h, m = str(text).strip().split(":")
        h, m = int(h), int(m)
        if not (0 <= h <= 24 and 0 <= m < 60):
            raise ValueError
    except ValueError:
        raise ValueError(f"Building: {what} {text!r} is not a time like 22:00") from None
    return (3600.0 * h + 60.0 * m) % 86400.0


class _Part(Model):
    """Variables and numbers of one surface; its equations are those of the building."""

    _catalog_abstract = True


class Building(Model):
    """A building under real weather: indoor temperature, heating and cooling.

    One room of air in a box of ``length`` x ``width``, with ``storeys`` floors.  The front is a long
    side and faces ``azimuth``.  Walls, roof and floor store and conduct heat through
    their layers, each surface by itself; windows let the sun in; air leaks and is ventilated.

    Port ``weather``: from a weather component.  Signals out: air temperature ``T_room``, the mean of
    air and surfaces ``T_operative`` (as it feels), outdoor air ``T_out`` [K]; heating
    and cooling power ``Q_heat``, ``Q_cool`` needed to keep ``T_heat`` and ``T_cool``; sun let in
    ``Q_sun``, heat lost through the envelope ``Q_loss`` and by air exchange ``Q_air`` [W];
    heat supplied since the start ``E_heat`` and taken away ``E_cool`` [J].

    Heating and cooling are ideal: they give at once what is missing, up to ``P_heat`` and
    ``P_cool``.  Without ``T_heat`` or ``T_cool`` the temperature floats.

    **Air ports** (``n_supply``, ``n_extract``; need a ``medium``, e.g. Air).  Air enters through
    ``supply_0``, ... with the temperature it has and leaves through ``extract_0``, ... with that of the
    room.  What they do not balance goes through the leaks, as many as ``n50`` says, and
    sets the pressure in the room, which is close to that of the weather.  So connect things
    to `OutdoorAir`, not to a source at 101325 Pa.  ``Q_supply`` is the heat the air brings.

    **Heat ports** ``heat_0``, ... (``n_heat``) take heat from radiators and the like, the signal
    ``Q_gain`` (``gain_signal``) any other; ``heat_radiant`` of it is given off as radiation.

    Sunlight is split as by Hay and Davies, the ground loses heat as by ISO 13370.  Air is
    dry and nothing casts a shade."""

    UI_ICON = "building.svg"
    UI_RIGHT_PORTS = ("T_room", "T_operative", "T_out", "Q_heat", "Q_cool", "Q_sun", "Q_loss",
                      "Q_air", "Q_supply", "E_heat", "E_cool",
                      *(f"extract_{k}" for k in range(8)))
    UI_PORT_HINTS = {
        "weather": "from the port 'weather' of a weather component",
        "T_room": "temperature of the air in the building [K]",
        "T_operative": "mean of air and surface temperatures, as it feels [K]",
        "T_out": "temperature of the outdoor air [K]",
        "Q_heat": "heating power needed now [W]",
        "Q_cool": "cooling power needed now, positive [W]",
        "Q_sun": "sunlight that comes in through the windows [W]",
        "Q_loss": "heat that leaves the room through walls, windows, roof and floor [W]",
        "Q_air": "heat lost by leaks and ventilation [W]",
        "Q_supply": "heat the supplied air brings, compared with air of the room [W]",
        "T_set_heat": "heating keeps the air at least this warm [K]",
        "T_set_cool": "cooling keeps the air at most this warm [K]",
        "Q_gain": "more heat given off in the building, e.g. losses of a heat store [W]",
        "E_heat": "heat supplied since the start [J]",
        "E_cool": "heat taken away by cooling since the start, positive [J]"}
    _cache_key_flags = ("_structure",)
    #: the set point goes down and up again within [s]; a jump would cost many small steps
    _RAMPS = (900.0, 900.0)

    def __init__(
        self,
        medium: CoolPropMedium | None = None,
        length: Annotated[float, ParamSpec("Length of front and back.", unit="m",
                         structural=True, ui_label=True)] = 10.0,
        width: Annotated[float, ParamSpec("Length of the two other sides.", unit="m",
                        structural=True, ui_label=True)] = 8.0,
        storeys: Annotated[int, ParamSpec("Number of floors.", unit="1",
                          structural=True)] = 2,
        storey_height: Annotated[float, ParamSpec("Height of one floor.", unit="m",
                                structural=True)] = 2.7,
        azimuth: Annotated[float, ParamSpec(
            "Direction the front faces: 0 south, -90 east, 90 west, 180 north.",
            unit="deg", structural=True, ui_label=True)] = 0.0,
        U_wall: Annotated[float, ParamSpec("U-value of the walls.", unit="W/(m^2*K)",
                         structural=True)] = 0.25,
        U_roof: Annotated[float, ParamSpec("U-value of the roof.", unit="W/(m^2*K)",
                         structural=True)] = 0.18,
        U_floor: Annotated[float, ParamSpec("U-value of the floor, without the ground "
                          "below.", unit="W/(m^2*K)", structural=True)] = 0.3,
        mass: Annotated[str, ParamSpec(
            "How much heat walls, roof and floor store inside their insulation: light (wood), "
            "medium, heavy (solid masonry, concrete).", choices=tuple(_MASS),
            structural=True)] = "medium",
        wall_layers: Annotated[list[BuildingLayer] | None, ParamSpec(
            "Layers of the walls, from outside to inside, instead of U_wall and mass.")] = None,
        roof_layers: Annotated[list[BuildingLayer] | None, ParamSpec(
            "Layers of the roof, from outside to inside, instead of U_roof and mass.")] = None,
        floor_layers: Annotated[list[BuildingLayer] | None, ParamSpec(
            "Layers of the floor, from below to the room, instead of U_floor and mass.")] = None,
        floor_on: Annotated[str, ParamSpec(
            "What is below the floor. 'heated room': no heat passes.",
            choices=(_GROUND, _AIR, _NOTHING), structural=True)] = _GROUND,
        inner_walls: Annotated[float, ParamSpec(
            "Area of inner walls and ceilings, both faces, per area of all floors. They store "
            "heat.", unit="1", structural=True)] = 2.0,
        inner_mass: Annotated[float, ParamSpec(
            "Heat an inner wall or ceiling stores, per area of one face.",
            unit="J/(m^2*K)", structural=True)] = 70e3,
        furniture: Annotated[float, ParamSpec(
            "Heat stored by furniture that is as warm as the air, per area of all floors.",
            unit="J/(m^2*K)")] = 10e3,
        windows_front: Annotated[float, ParamSpec("Windows in the front, as a share of its "
                                "area.", unit="1", structural=True)] = 0.25,
        windows_right: Annotated[float, ParamSpec("Windows on the right, seen from the "
                                "front.", unit="1", structural=True)] = 0.15,
        windows_back: Annotated[float, ParamSpec("Windows in the back.", unit="1",
                               structural=True)] = 0.1,
        windows_left: Annotated[float, ParamSpec("Windows on the left, seen from the "
                               "front.", unit="1", structural=True)] = 0.15,
        U_window: Annotated[float, ParamSpec("U-value of the windows, with the "
                           "air films of ISO 6946 as in European data sheets.", unit="W/(m^2*K)",
                           structural=True)] = 1.1,
        g_window: Annotated[float, ParamSpec(
            "Share of the sun's energy the glass lets in at right angles (g-value, SHGC).",
            unit="1")] = 0.55,
        panes: Annotated[int, ParamSpec("Panes of the glass, for sun that comes at a "
                        "slant.", unit="1")] = 2,
        frame: Annotated[float, ParamSpec("Share of the window area that is frame.",
                        unit="1")] = 0.25,
        wall_absorbs: Annotated[float, ParamSpec("Share of the sunlight the walls absorb; "
                               "the rest is reflected. White 0.3, dark 0.8.", unit="1")] = 0.5,
        roof_absorbs: Annotated[float, ParamSpec("The same for the roof.", unit="1")] = 0.8,
        emissivity: Annotated[float, ParamSpec("Emissivity for heat radiation outside.",
                             unit="1")] = 0.9,
        albedo: Annotated[float | None, ParamSpec(
            "Share of the sunlight the ground around reflects. Grass 0.2, fresh snow 0.8. "
            "Empty: the albedo in the weather wire.", unit="1")] = 0.2,
        floor_absorbs: Annotated[float, ParamSpec("Share of the sun let in that the floor "
                                "absorbs; the rest goes to the other surfaces.",
                                unit="1")] = 0.6,
        sun_to_air: Annotated[float, ParamSpec("Share of the sun let in that warms the air "
                             "at once, through curtains and furniture.", unit="1")] = 0.1,
        infiltration: Annotated[str, ParamSpec(
            "Air through leaks. 'from n50': driven by wind and temperature (Sherman-Grimsrud); "
            "'constant': air_change.", choices=("from n50", "constant"),
            structural=True)] = "from n50",
        n50: Annotated[float, ParamSpec(
            "Air changes per hour at 50 Pa, from a blower door test (also used for what air ports "
            "do not balance). Passive house 0.6, new "
            "house 1.5 to 3, old house 5 to 10.", unit="1/h")] = 2.0,
        shelter: Annotated[str, ParamSpec(
            "Protection from the wind.", choices=tuple(ph.SHELTER),
            relevant_when={"infiltration": "from n50"})] = "suburb",
        air_change: Annotated[float, ParamSpec("Air changes per hour through leaks.",
                             unit="1/h", relevant_when={"infiltration": "constant"})] = 0.3,
        ventilation: Annotated[float, ParamSpec("Air changes per hour by ventilation.",
                              unit="1/h")] = 0.3,
        heat_recovery: Annotated[float, ParamSpec("Share of the heat of the used air that "
                                "ventilation brings back.", unit="1")] = 0.0,
        gains: Annotated[float, ParamSpec("Heat of people, appliances and light, mean of the "
                        "day, per area of all floors.", unit="W/m^2")] = 3.0,
        gains_profile: Annotated[str, ParamSpec("How the gains are spread over the day.",
                                choices=("home", "constant"))] = "home",
        gains_radiant: Annotated[float, ParamSpec("Share of the gains given off as "
                                "radiation.", unit="1")] = 0.5,
        T_heat: Annotated[float | None, ParamSpec("Heating keeps the air at least this "
                         "warm. Empty: no heating.", unit="K", structural=True,
                         ui_label=True)] = 293.15,
        T_heat_night: Annotated[float | None, ParamSpec("The same at night. Empty: as by "
                               "day.", unit="K")] = None,
        T_cool: Annotated[float | None, ParamSpec("Cooling keeps the air at most this "
                         "warm. Empty: no cooling.", unit="K", structural=True)] = None,
        night: Annotated[str, ParamSpec("From when to when T_heat_night holds.")]
        = "22:00-06:00",
        clock: Annotated[str, ParamSpec(
            "Local time of day when the run starts, for night and gains. (The weather's "
            "start is in UTC: at 00:00 UTC it is 01:00 in Brno in winter.)")] = "01:00",
        P_heat: Annotated[float | None, ParamSpec("Most the heating can give. Empty: any "
                         "power.", unit="W", structural=True)] = None,
        P_cool: Annotated[float | None, ParamSpec("Most the cooling can take. Empty: any "
                         "power.", unit="W", structural=True)] = None,
        set_points: Annotated[str, ParamSpec(
            "Where the set points come from. 'signals': ports T_set_heat and T_set_cool; T_heat "
            "and T_cool then say only whether there is heating and cooling.",
            choices=("parameters", "signals"), structural=True)] = "parameters",
        n_supply: Annotated[int, ParamSpec("Ports through which air enters. Need a medium.",
                           unit="1", structural=True)] = 0,
        n_extract: Annotated[int, ParamSpec("Ports through which air of the room leaves. Need "
                            "a medium.", unit="1", structural=True)] = 0,
        n_heat: Annotated[int, ParamSpec("Heat ports, e.g. for radiators.", unit="1",
                         structural=True)] = 0,
        gain_signal: Annotated[bool, ParamSpec("Add the signal input Q_gain: more heat given "
                              "off in the building.", structural=True)] = False,
        heat_radiant: Annotated[float, ParamSpec("Share of the heat from heat ports and "
                               "Q_gain given off as radiation.", unit="1")] = 0.3,
        T_init: Annotated[float, ParamSpec("Temperature of everything at the start.",
                         unit="K")] = 293.15,
        n_nodes: Annotated[int, ParamSpec("Temperatures through each wall.", unit="1",
                          structural=True)] = 5,
    ):
        args = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        for name, value in args.items():
            setattr(self, name, value)
        for name in ("storeys", "n_nodes", "panes", "n_supply", "n_extract", "n_heat"):
            setattr(self, name, int(args[name]))
        self._air = bool(self.n_supply or self.n_extract)
        self._check()
        self._night = None
        if T_heat_night is not None:
            ends = str(night).split("-")
            if len(ends) != 2:
                raise ValueError(f"Building: night {night!r} is not like 22:00-06:00")
            self._night = tuple(_clock(e, "night") for e in ends)
        self._clock = _clock(clock, "clock")
        self._plan()
        super().__init__()

    def _check(self):
        def need(ok, text):
            if not ok:
                raise ValueError(f"Building: {text}")

        for name in ("length", "width", "storeys", "storey_height", "U_wall", "U_roof",
                     "U_floor", "U_window", "n_nodes", "inner_mass"):
            need(getattr(self, name) > 0, f"{name} must be > 0")
        for name in ("furniture", "inner_walls", "n50", "air_change", "ventilation", "gains"):
            need(getattr(self, name) >= 0, f"{name} must not be negative")
        for name in ("g_window", "frame", "wall_absorbs", "roof_absorbs", "emissivity",
                     "albedo", "floor_absorbs", "sun_to_air", "heat_recovery",
                     "gains_radiant", "heat_radiant"):
            need(getattr(self, name) is None and name == "albedo"
                 or 0 <= getattr(self, name) <= 1, f"{name} is a share, 0 to 1")
        for side in _SIDES:
            need(0 <= getattr(self, f"windows_{side}") <= 0.95,
                 f"windows_{side} is a share of the wall, 0 to 0.95")
        for name in ("n_supply", "n_extract", "n_heat"):
            need(0 <= getattr(self, name) <= 8, f"{name} must be 0 to 8")
        need(not self._air or self.medium is not None,
             "the air ports (n_supply, n_extract) need a medium: choose one, e.g. Air")
        need(not self._air or self.n50 > 0,
             "with air ports n50 must be > 0: leaks settle the pressure in the room")
        need(self.set_points == "parameters" or self.T_heat_night is None,
             "T_heat_night has no effect with set_points 'signals': leave it empty")
        need(1 <= self.panes <= 4, "panes must be 1 to 4")
        need(self.U_window < 1 / (ph.R_SI["wall"] + ph.R_SE) - 0.01,
             "U_window must be below 5.8 W/(m^2*K), that of the air films alone")
        for name, choices in (("mass", _MASS), ("floor_on", (_GROUND, _AIR, _NOTHING)),
                              ("infiltration", ("from n50", "constant")),
                              ("shelter", ph.SHELTER),
                              ("set_points", ("parameters", "signals")), ("gains_profile", ("home", "constant"))):
            need(getattr(self, name) in choices,
                 f"{name} must be one of {', '.join(choices)}")
        if self.T_heat is not None and self.T_cool is not None:
            need(self.T_cool > max(self.T_heat, self.T_heat_night or 0.0),
                 "T_cool must be above T_heat")
        need(self.T_heat_night is None or self.T_heat is not None,
             "T_heat_night needs T_heat")
        for name in ("P_heat", "P_cool"):
            need(getattr(self, name) is None or getattr(self, name) > 0, f"{name} must be > 0")
        for name in ("wall_layers", "roof_layers", "floor_layers"):
            for l in getattr(self, name) or ():
                need(l.thickness > 0 and l.k > 0 and l.rho >= 0 and l.cp >= 0,
                     f"{name}: thickness and k of {l.name!r} must be > 0, rho and cp not "
                     "negative")

    # ------------------------------------------------------------------ #
    # shape
    # ------------------------------------------------------------------ #
    @property
    def floor_area(self) -> float:
        """Area of all floors [m^2]."""
        return self.length * self.width * self.storeys

    @property
    def volume(self) -> float:
        return self.floor_area * self.storey_height

    def heat_loss_coefficient(self) -> float:
        """Heat lost per kelvin between inside and outside [W/K], through the envelope and by
        ventilation and usual leaks, with the air films of ISO 6946."""
        H = 0.0
        for name, s in self._surfaces.items():
            if name != "inner" and s["K"][0]:
                films = ph.R_SI.get(s["kind"], 0.13) + (ph.R_SE if "normal" in s else 0.0)
                H += s["area"] / (films + sum(1.0 / K for K in s["K"]))
        leaks = (self.n50 / 20.0 if self.infiltration == "from n50" else self.air_change)
        change = leaks + self.ventilation * (1 - self.heat_recovery)
        return H + 1.2 * ph.CP_AIR * self.volume * change / 3600.0

    def _plan(self):
        """``_surfaces``: {name: dict} of all that has an inner surface."""
        self._surfaces = out = {}
        height = self.storeys * self.storey_height
        walls = self.wall_layers or _layers_for(self.U_wall, "wall", self.mass)
        for k, side in enumerate(_SIDES):
            face = math.radians(self.azimuth - 90.0 * k)
            # (azimuth counts from south to west; x is east, y north)
            normal = (-math.sin(face), -math.cos(face), 0.0)
            area = (self.length if k % 2 == 0 else self.width) * height
            share = getattr(self, f"windows_{side}")
            out[f"wall_{side}"] = dict(kind="wall", area=area * (1 - share), normal=normal,
                                       layers=walls, sky=0.5)
            if share:
                out[f"window_{side}"] = dict(kind="window", area=area * share, normal=normal,
                                             sky=0.5)
        base = self.length * self.width
        out["roof"] = dict(kind="roof", area=base, normal=(0.0, 0.0, 1.0), sky=1.0,
                           layers=self.roof_layers or _layers_for(self.U_roof, "roof", self.mass))
        floor = list(self.floor_layers or _layers_for(self.U_floor, "floor", self.mass))
        end = 0.0                            # conductance to what is below
        if self.floor_on == _AIR:
            end = 1.0 / R_BELOW
        elif self.floor_on == _GROUND:
            R = sum(l.thickness / l.k for l in floor)
            R = ph.ground_resistance(base, 2 * (self.length + self.width), R)
            soil = BuildingLayer("soil", min(0.5, 0.9 * R * 2.0), 2.0, 2000.0, 1000.0)
            end = 1.0 / (R - soil.thickness / soil.k)
            floor.insert(0, soil)
        out["floor"] = dict(kind="floor", area=base, layers=floor, end=end)
        if self.inner_walls:
            half = BuildingLayer("inner wall", self.inner_mass / 1.4e6, 0.6, 1400.0, 1000.0)
            out["inner"] = dict(kind="wall", area=self.inner_walls * self.floor_area,
                                layers=[half], end=0.0)
        for s in out.values():
            if "layers" in s:
                s["C"], s["K"] = ph.nodes_of(s["layers"], self.n_nodes)
            else:
                s["C"] = []
                s["K"] = [1.0 / (1.0 / self.U_window - ph.R_SI["wall"] - ph.R_SE)]
        # a floor over ground or a room starts with the resistance below it, not a surface
        for s in out.values():
            if "end" in s and s["C"]:
                s["K"][0] = 1.0 / (1.0 / s["K"][0] + 1.0 / s["end"]) if s["end"] else 0.0
        need_mass = [n for n in ("floor", "inner") if n in out and not out[n]["C"]]
        if need_mass:
            raise ValueError("Building: at least one layer of the floor must have mass "
                             "(rho and cp above 0)")
        self._structure = tuple((name, len(s["C"])) for name, s in out.items()) + (
            self.T_heat is None, self.T_cool is None, self.P_heat is None,
            self.P_cool is None, self.floor_on, self.set_points, self.n_supply,
            self.n_extract, self.n_heat, bool(self.gain_signal))

    # ------------------------------------------------------------------ #
    # model
    # ------------------------------------------------------------------ #
    def _daily(self, points):
        """An `Input` through ``(time of day [s], value)``, straight between them, every day."""
        tod, values = (np.array(v, float) for v in zip(*sorted(points)))
        tod = np.concatenate([[tod[-1] - 86400.0], tod, [tod[0] + 86400.0]])
        values = np.concatenate([values[-1:], values, values[:1]])
        begin = self._clock

        def func(t):
            return float(np.interp((t + begin) % 86400.0, tod, values))

        def samples(t0, t1):
            days = np.arange(math.floor((t0 + begin) / 86400.0),
                             math.floor((t1 + begin) / 86400.0) + 1)
            times = (days[:, None] * 86400.0 + tod[1:-1] - begin).ravel()
            at = np.tile(values[1:-1], len(days))
            inside = (times > t0) & (times < t1)
            return times[inside], at[inside]
        return func, samples

    def _add(self, name, value, unit, text):
        self.add_component(name, Parameter(float(value), unit, text))

    def declare_components(self):
        T0 = float(self.T_init)
        # -- weather --
        guess = {"T": 283.15, "p": 101325.0, "RH": 0.7, "wind": 3.0, "G_space": 1361.0,
                 "T_sky": 270.0, "T_ground": 283.15, "sun_z": 0.5}
        channels = {}
        for c, unit in WeatherPort.CHANNELS.items():
            name = c if c.startswith(("sun", "G_s", "T_")) else f"{c}_out"
            self.add_component(name, Variable(guess.get(c, 0.0), unit))
            channels[c] = self[name]
        self.add_port("weather", WeatherPort(self, channels, require_connection=True))

        # -- surfaces --
        for name, s in self._surfaces.items():
            part = _Part()
            self.add_component(name, part)
            part.add_component("area", Parameter(s["area"], "m^2"))
            for i, K in enumerate(s["K"]):
                part.add_component(f"K_{i}", Parameter(K, "W/(m^2*K)"))
            for i, C in enumerate(s["C"]):
                part.add_component(f"C_{i + 1}", Parameter(C, "J/(m^2*K)"))
                part.add_component(f"T_{i + 1}", DifferentialVariable(T0, "K"))
            part.add_component("T_inside", Variable(T0, "K"))
            if "normal" in s:
                part.add_component("T_outside", Variable(T0, "K"))
                part.add_component("G", Variable(0.0, "W/m^2"))
                for axis, x in zip("xyz", s["normal"]):
                    # (exact zeros, not 6e-17)
                    part.add_component(f"n_{axis}", Parameter(round(x, 12), "1"))
                part.add_component("sky", Parameter(s["sky"], "1"))
            if s["kind"] == "window":
                part.add_component("G_in", Variable(0.0, "W/m^2"))

        # -- numbers --
        glass = 1.0 - self.frame
        c, diffuse = self._glass()
        R = 1.0 / self._window_K()
        # of the sun that warms the panes, the part that reaches the room
        inward = (R + ph.R_SE) / (R + ph.R_SE + ph.R_SI["wall"])
        self._add("g_direct", DIRECT * self.g_window * glass, "1",
                  "Share of the sun on a window that comes through as light.")
        self._add("g_pane", (1 - DIRECT) * self.g_window * glass / inward, "1",
                  "Share of the sun on a window that warms the inner pane.")
        for i, x in enumerate(c):
            self._add(f"slant_{i + 1}", x, "1", "Glass at a slant, coefficient.")
        self._add("slant_sky", diffuse, "1", "Glass, light of the sky.")
        for name, unit in (("wall_absorbs", "1"), ("roof_absorbs", "1"), ("emissivity", "1"),
                           ("albedo", "1"), ("floor_absorbs", "1"), ("sun_to_air", "1"),
                           ("heat_recovery", "1"), ("gains_radiant", "1"),
                           ("heat_radiant", "1")):
            if getattr(self, name) is not None:
                self._add(name, getattr(self, name), unit, "")
        self._add("V", self.volume, "m^3", "Volume of the air.")
        self._add("C_air", 1.2 * ph.CP_AIR * self.volume + self.furniture * self.floor_area,
                  "J/K", "Heat stored by air and furniture.")
        self._add("ventilation_rate", self.ventilation / 3600.0, "1/s", "Air changes.")
        S, W = (ph.leakage(self.n50, self.volume, self.storeys, self.shelter)
                if self.infiltration == "from n50" else (0.0, 0.0))
        self._add("leak_stack", S, "m^6/(s^2*K)", "Leaks, driven by temperature.")
        self._add("leak_wind", W, "m^4", "Leaks, driven by wind.")
        self._add("leak", 0.0 if self.infiltration == "from n50"
                  else self.air_change / 3600.0, "1/s", "Leaks, constant.")
        # 35 K of frost make the air 0.1 K colder than the set point
        self._add("k_ideal", 35.0 / 0.1 * self.heat_loss_coefficient(), "W/K",
                  "Steepness of the ideal heating and cooling.")

        # -- schedules --
        day = self.gains * self.floor_area
        hours = ([(3600.0 * h + 1800.0, day * x) for h, x in enumerate(_HOME)]
                 if self.gains_profile == "home" else [(0.0, day)])
        f, samples = self._daily(hours)
        self.add_component("Q_gains", Input(f, "W", samples=samples))
        by_signal = self.set_points == "signals"
        for kind in ("heat", "cool"):
            if by_signal and getattr(self, f"T_{kind}") is not None:
                self._add_signal_input(f"T_set_{kind}", getattr(self, f"T_{kind}"), "K")
        if self.T_heat is not None and not by_signal:
            points = [(0.0, self.T_heat)]
            if self._night:
                a, b = self._night
                down, up = self._RAMPS
                points = [(a, self.T_heat), ((a + down) % 86400.0, self.T_heat_night),
                          (b, self.T_heat_night), ((b + up) % 86400.0, self.T_heat)]
            f, samples = self._daily(points)
            self.add_component("T_set_heat", Input(f, "K", samples=samples))
        if self.T_cool is not None and not by_signal:
            self._add("T_set_cool", self.T_cool, "K", "Cooling starts here.")
        for name in ("P_heat", "P_cool"):
            if getattr(self, name) is not None:
                self._add(name, getattr(self, name), "W", "Most it can give.")

        # -- room --
        self.add_component("T_room", DifferentialVariable(T0, "K"))
        for name, unit in (("T_radiant", "K"), ("T_operative", "K")):
            self.add_component(name, Variable(T0, unit))
        for name in ("Q_heat", "Q_cool", "Q_sun", "Q_loss", "Q_air"):
            self.add_component(name, Variable(0.0, "W", scale=100.0))
        for name in ("E_heat", "E_cool"):
            # (a tenth of a kWh: the steps are to follow temperatures, not a sum)
            self.add_component(name, DifferentialVariable(0.0, "J", atol=3.6e5, scale=3.6e6))
        for k in range(self.n_heat):
            self.add_component(f"T_port_{k}", Variable(T0, "K"))
            self.add_component(f"Q_port_{k}", Variable(0.0, "W", scale=100.0))
            self.add_port(f"heat_{k}", ThermalPort_TQ(
                self, channels={"T": self[f"T_port_{k}"], "Q_dot": self[f"Q_port_{k}"]},
                flow_orientation="in"))
        if self.gain_signal:
            self._add_signal_input("Q_gain", 0.0, "W")
        if self._air:
            self._add_air(T0)
        for name in self.UI_RIGHT_PORTS:
            if name in self.components:
                self.add_port(name, RealSignal.as_output(self, self[name], name=name))

    def _add_signal_input(self, name, value, unit):
        self.add_component(name, Variable(float(value), unit))
        self.add_port(name, RealSignal.as_input(self, self[name], name=name))

    def _add_air(self, T0):
        p0 = 101325.0
        h0 = float(self.medium.eval_h_pT(p0, T0))
        self.add_component("p_room", Variable(p0, "Pa"))
        self.add_component("dp_room", Variable(0.0, "Pa"))
        self.add_component("h_room", Variable(h0, "J/kg"))
        self.add_component("h_outdoor", Variable(h0, "J/kg"))
        self.add_component("m_leak", Variable(0.0, "kg/s"))
        self.add_component("Q_supply", Variable(0.0, "W", scale=100.0))
        self._add("leak_air", self.n50 * self.volume / 3600.0 / 50.0 ** LEAK_POWER,
                  "m^3/(s*Pa^0.65)", "Leaks, for air the ports do not balance.")
        for name in self._air_ports():
            for c, value, unit in (("p", p0, "Pa"), ("h", h0, "J/kg"), ("m_dot", 0.0, "kg/s")):
                self.add_component(f"{c}_{name}", Variable(value, unit))
            self.add_port(name, FluidPort_phm(
                self, channels={c: self[f"{c}_{name}"] for c in ("p", "h", "m_dot")},
                flow_orientation="in", medium=self.medium))

    def _air_ports(self):
        return ([f"supply_{k}" for k in range(self.n_supply)]
                + [f"extract_{k}" for k in range(self.n_extract)])

    def _air_equations(self):
        """``(equations, heat lost through leaks to balance the ports)``."""
        v = lambda name: self[name].symbol
        dp, h, m_leak = v("dp_room"), v("h_room"), v("m_leak")
        inflow = lambda m: (m + sp.sqrt(m ** 2 + 1e-12)) / 2          # max(m, 0), smooth
        eqs = [v("p_room") - v("p_out") - dp,
               h - self.medium.h_pT(v("p_room"), v("T_room")),
               v("h_outdoor") - self.medium.h_pT(v("p_out"), v("T_out")),
               # (a power law, straight near 0)
               m_leak - v("leak_air") * v("p_out") / (ph.R_AIR * v("T_out"))
               * dp * (dp ** 2 + 0.01) ** ((LEAK_POWER - 1) / 2),
               sum(v(f"m_dot_{name}") for name in self._air_ports()) - m_leak]
        brought = 0
        for name in self._air_ports():
            eqs.append(v(f"p_{name}") - v("p_room"))
            if name.startswith("extract"):
                eqs.append(v(f"h_{name}") - h)
            else:
                brought += inflow(v(f"m_dot_{name}")) * (v(f"h_{name}") - h)
        eqs.append(v("Q_supply") - brought)
        return eqs, inflow(-m_leak) * (h - v("h_outdoor"))

    def _glass(self):
        """``(c, f_diffuse)`` of `_physics.glass_at_angle`."""
        return ph.glass_at_angle(self.panes)

    def _window_K(self):
        return 1.0 / (1.0 / self.U_window - ph.R_SI["wall"] - ph.R_SE)

    def declare_equations(self):
        v = lambda name: self[name].symbol
        T, T_rad, T_out, T_sky = v("T_room"), v("T_radiant"), v("T_out"), v("T_sky")
        G, G_diffuse, G_sun = v("G_out"), v("G_diffuse_out"), v("G_sun")
        sun = [v(f"sun_{a}") for a in "xyz"]
        eqs = []

        # -- sun: how much of the sky's light comes from around the sun
        around = G_sun / v("G_space")
        albedo = v("albedo_out") if self.albedo is None else v("albedo")
        high = sp.Max(sun[2], MIN_SUN)
        Q_sun = 0
        for name, s in self._surfaces.items():
            if "normal" not in s:
                continue
            p = self[name]
            facing = sp.Max(sum(p[f"n_{a}"].symbol * x for a, x in zip("xyz", sun)), 0)
            sky = p["sky"].symbol
            direct = facing * (G_sun + G_diffuse * around / high)
            spread = G_diffuse * (1 - around) * sky + albedo * G * (1 - sky)
            eqs.append(p["G"].symbol - direct - spread)
            if s["kind"] == "window":
                x = sp.Min(facing, 1)
                slant = 0
                for i in range(6, 0, -1):    # Horner
                    slant = x * (slant + v(f"slant_{i}"))
                eqs.append(p["G_in"].symbol - direct * slant - spread * v("slant_sky"))
                Q_sun += p["area"].symbol * p["G_in"].symbol
        eqs.append(v("Q_sun") - v("g_direct") * Q_sun)

        # -- inner surfaces
        total = sum(self[n]["area"].symbol for n in self._surfaces)
        to_air = radiant = leaving = 0
        rest = total - self["floor"]["area"].symbol
        sun_in = v("Q_sun") * (1 - v("sun_to_air"))
        for name, s in self._surfaces.items():
            p = self[name]
            A, Ti = p["area"].symbol, p["T_inside"].symbol
            # one node stands for all other surfaces: without this factor each
            # would also exchange heat with itself
            h_rad = H_RADIANT * total / (total - A)
            h_air = self._h_inside(s["kind"], T - Ti)
            if name == "floor":
                light = sun_in * v("floor_absorbs") / A
            elif s["kind"] == "window":      # (what falls on windows leaves again)
                light = v("g_pane") * p["G_in"].symbol
            else:
                light = sun_in * (1 - v("floor_absorbs")) / rest
            n = len(s["C"])
            nodes = ([p["T_outside"].symbol] if "normal" in s else []) + [
                p[f"T_{i + 1}"].symbol for i in range(n)] + [Ti]
            q_in = h_air * (T - Ti) + h_rad * (T_rad - Ti)
            eqs.append(q_in + light - p[f"K_{n}"].symbol * (Ti - nodes[-2]))
            to_air += A * h_air * (Ti - T)
            radiant += A * h_rad * (Ti - T_rad)
            if name != "inner":
                leaving += A * q_in
            # -- through it
            below = v("T_ground") if self.floor_on == _GROUND else T_out
            chain = nodes if "normal" in s else [below, *nodes]
            for i in range(n):
                eqs.append(p[f"C_{i + 1}"].symbol * p[f"der_T_{i + 1}"].symbol
                           - p[f"K_{i}"].symbol * (chain[i] - chain[i + 1])
                           - p[f"K_{i + 1}"].symbol * (chain[i + 2] - chain[i + 1]))
            # -- outside
            if "normal" in s:
                To, sky = chain[0], p["sky"].symbol
                # near the horizon the sky is as warm as the air: the part sky^0.5 of
                # what a surface sees of it counts as cold
                cold = sky ** sp.Rational(3, 2)
                absorbed = 0 if s["kind"] == "window" else p["G"].symbol * v(
                    "roof_absorbs" if s["kind"] == "roof" else "wall_absorbs")
                eqs.append(absorbed + (H_CALM + H_WIND * v("wind_out")) * (T_out - To)
                           + v("emissivity") * SIGMA * (cold * T_sky ** 4 + (1 - cold) * T_out ** 4
                                                        - To ** 4)
                           - p["K_0"].symbol * (To - chain[1]))

        # -- room
        gains = v("Q_gains")
        given = sum(v(f"Q_port_{k}") for k in range(self.n_heat)) + (
            v("Q_gain") if self.gain_signal else 0)
        eqs.append(radiant + gains * v("gains_radiant") + given * v("heat_radiant"))
        for k in range(self.n_heat):
            eqs.append(v(f"T_port_{k}") - T - v("heat_radiant") * (T_rad - T))
        more, lost = self._air_equations() if self._air else ([], 0)
        eqs += more
        dT = T - T_out
        flow = (sp.sqrt(v("leak_stack") * sp.sqrt(dT ** 2 + 0.01)
                        + v("leak_wind") * v("wind_out") ** 2 + 1e-12)
                + v("V") * (v("leak") + v("ventilation_rate") * (1 - v("heat_recovery"))))
        eqs.append(v("Q_air") - lost - v("p_out") / (ph.R_AIR * T_out) * ph.CP_AIR * flow * dT)
        eqs.append(v("Q_loss") - leaving)
        eqs.append(v("T_operative") - (T + T_rad) / 2)
        for kind, gap in (("heat", lambda: v("T_set_heat") - T),
                          ("cool", lambda: T - v("T_set_cool"))):
            Q = 0
            if getattr(self, f"T_{kind}") is not None:
                Q = sp.Max(v("k_ideal") * gap(), 0)
                if getattr(self, f"P_{kind}") is not None:
                    Q = sp.Min(Q, v(f"P_{kind}"))
            eqs.append(v(f"Q_{kind}") - Q)
            eqs.append(v(f"der_E_{kind}") - v(f"Q_{kind}"))
        eqs.append(v("C_air") * v("der_T_room") - to_air - gains * (1 - v("gains_radiant"))
                   - given * (1 - v("heat_radiant")) - (v("Q_supply") if self._air else 0)
                   - v("Q_sun") * v("sun_to_air") + v("Q_air") - v("Q_heat") + v("Q_cool"))
        return eqs

    @staticmethod
    def _h_inside(kind, dT):
        """Convection at an inner surface; ``dT``: how much warmer the air is."""
        if kind in ("wall", "window"):
            return ph.H_WALL
        mean, half = (ph.H_UP + ph.H_DOWN) / 2, (ph.H_UP - ph.H_DOWN) / 2
        # at a ceiling heat goes up when the air is warmer, at a floor when it is colder
        return mean + half * sp.tanh(dT / 0.5) * (1 if kind == "roof" else -1)


#: radiation between inner surfaces, 4 sigma T^3 at 20 degC with emissivity 0.9 [W/(m^2 K)]
H_RADIANT = 5.1
#: convection outside, ISO 6946: H_CALM + H_WIND * wind
H_CALM, H_WIND = 4.0, 4.0
#: a floor over outside air: still air below it [m^2 K/W]
R_BELOW = 0.1
#: flow through leaks ~ dp^LEAK_POWER
LEAK_POWER = 0.65
#: of what a window lets in, the part that comes as light; the rest warms the panes first
DIRECT = 0.9
#: the sun's height (sine) below which light from around it is not raised further
MIN_SUN = 0.01745
