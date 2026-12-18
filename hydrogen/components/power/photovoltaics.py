"""Photovoltaic power: calculated from the weather wire (`Photovoltaics`), or downloaded."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Annotated

import sympy as sp

from ...model import DifferentialVariable, Parameter, Variable
from ...paramspec import Latitude, Longitude, ParamSpec
from ..control.control_components import Block
from . import _open_meteo as om
from ._hourly import HourlyData
from .weather import WeatherPort

__all__ = ["Photovoltaics", "PhotovoltaicsOpenMeteo", "PhotovoltaicsPVGIS"]

_TRACKING = {"fixed": 0, "horizontal axis north-south": 1, "two axes": 2, "vertical axis": 3,
             "horizontal axis east-west": 4, "inclined axis north-south": 5}
_AXES = ("fixed", "vertical axis", "horizontal axis", "two axes")
_DATABASES = ("automatic", "PVGIS-SARAH3", "PVGIS-ERA5")
_TILTED = ("fixed", "vertical axis", "inclined axis north-south")


def _check(tilt, azimuth, losses):
    if not 0.0 <= tilt <= 90.0 or not -180.0 <= azimuth <= 180.0:
        raise ValueError("tilt must be within 0..90 and azimuth within -180..180 degrees")
    if not 0.0 <= losses < 100.0:
        raise ValueError("losses must be within 0..100 %")


def _one_of(name, value, choices):
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}")
    return value


class PhotovoltaicsPVGIS(HourlyData):
    """Photovoltaic power at a place, hour by hour, calculated by PVGIS (EU).

    Signals out: ``P``, the power delivered now [W]; the sunlight on the panels
    ``G`` with its parts ``G_beam``, ``G_diffuse`` and ``G_reflected`` [W/m^2];
    ``sun_height`` above the horizon [deg], air temperature ``T`` [K] and wind
    speed ``wind`` [m/s].

    PVGIS (European Commission, Joint Research Centre) calculates the power from
    satellite images of the clouds and from air temperature and wind, with the
    shade of the hills around.  Downloaded once, then kept.  It has the years 2005
    to 2023 now; simulation time 0 is ``start``."""

    UI_ICON = "pv_system.svg"
    UI_RIGHT_PORTS = ("*",)
    UI_NOTE = (
        "Free for any use. Name PVGIS (c) European Union as the source of results. "
        "<a href='https://joint-research-centre.ec.europa.eu/"
        "photovoltaic-geographical-information-system-pvgis_en'>About</a>")
    UI_PORT_HINTS = {
        "P": "power delivered now [W]",
        "G": "sunlight on the panels, total [W/m^2]",
        "G_beam": "sunlight straight from the sun on the panels [W/m^2]",
        "G_diffuse": "light of the sky on the panels [W/m^2]",
        "G_reflected": "light from the ground on the panels [W/m^2]",
        "sun_height": "height of the sun above the horizon [deg]",
        "T": "air temperature 2 m above ground [K]",
        "wind": "wind speed 10 m above ground [m/s]"}

    def __init__(
        self,
        latitude: Latitude = 49.2247,
        longitude: Longitude = 16.5746,
        start: Annotated[str, ParamSpec("Date and time (UTC) of simulation time 0.",
                        structural=True, ui_label=True)] = "2020-06-01 00:00",
        peak_power: Annotated[float, ParamSpec(
            "Rated power of all panels together, at 1000 W/m^2 and 25 degC.", unit="W",
            ui_label=True)] = 5000.0,
        technology: Annotated[str, ParamSpec(
            "Kind of cells. crystSi: crystalline silicon; crystSi2025: the same, modules of "
            "today; CIS: copper indium selenide; CdTe: cadmium telluride.",
            choices=("crystSi", "crystSi2025", "CIS", "CdTe"), structural=True)] = "crystSi",
        mounting: Annotated[str, ParamSpec(
            "'free': air flows behind the panels; 'building': on a roof or facade, they "
            "get warmer and give less.", choices=("free", "building"),
            structural=True)] = "free",
        losses: Annotated[float, ParamSpec("Losses in cables, inverter, dirt etc.",
                         unit="%", structural=True)] = 14.0,
        tracking: Annotated[str, ParamSpec(
            "Whether the panels turn with the sun, and about which axis.",
            choices=tuple(_TRACKING), structural=True)] = "fixed",
        tilt: Annotated[float, ParamSpec(
            "Angle of the panels (or of the inclined axis) to the ground: 0 flat, 90 upright.",
            unit="deg", structural=True, relevant_when={"tracking": list(_TILTED)})] = 35.0,
        azimuth: Annotated[float, ParamSpec(
            "Direction the panels face: 0 south, -90 east, 90 west.", unit="deg",
            structural=True, relevant_when={"tracking": "fixed"})] = 0.0,
        optimise: Annotated[str, ParamSpec(
            "Let PVGIS find the tilt, or tilt and azimuth, that give the most energy, instead "
            "of those above. It does so for each calendar year by itself.",
            choices=("nothing", "tilt", "tilt and azimuth"), structural=True,
            relevant_when={"tracking": list(_TILTED)})] = "nothing",
        shade: Annotated[bool, ParamSpec(
            "Count the shade of hills, from a terrain map or from 'horizon'.",
            structural=True)] = True,
        horizon: Annotated[str, ParamSpec(
            "Your own horizon, e.g. with houses: its height in degrees, separated by commas, in "
            "equal steps clockwise from north. '0,10,20,30' is north, east, south, west. "
            "Empty: from a terrain map.", structural=True,
            relevant_when={"shade": True})] = "",
        database: Annotated[str, ParamSpec(
            "Where the sunlight comes from. automatic: PVGIS chooses by place; PVGIS-SARAH3: "
            "satellite images, for Europe, Africa and Asia; PVGIS-ERA5: weather model, anywhere.",
            choices=_DATABASES, structural=True)] = "automatic",
    ):
        self._place(latitude, longitude, start)
        _check(tilt, azimuth, losses)
        self.peak_power, self.tilt, self.azimuth = peak_power, float(tilt), float(azimuth)
        self.losses, self.shade = float(losses), bool(shade)
        self.technology = _one_of("technology", technology,
                                  ("crystSi", "crystSi2025", "CIS", "CdTe"))
        self.mounting = _one_of("mounting", mounting, ("free", "building"))
        self.tracking = _one_of("tracking", tracking, tuple(_TRACKING))
        self.optimise = _one_of("optimise", optimise, ("nothing", "tilt", "tilt and azimuth"))
        self.database = _one_of("database", database, _DATABASES)
        self.horizon = horizon or ""
        try:
            self._horizon = [float(h) for h in self.horizon.split(",") if h.strip()]
        except ValueError:
            raise ValueError(f"horizon {horizon!r} is not a list like '0,10,20,30'") from None
        super().__init__()

    def _request(self, year):
        # for 1 kW: a change of the peak power needs no download
        q = {"lat": self.latitude, "lon": self.longitude, "startyear": year, "endyear": year,
             "pvcalculation": 1, "peakpower": 1, "loss": self.losses,
             "pvtechchoice": self.technology, "mountingplace": self.mounting,
             "trackingtype": _TRACKING[self.tracking], "angle": self.tilt,
             "aspect": self.azimuth, "usehorizon": int(self.shade), "components": 1,
             "outputformat": "json"}
        if self.optimise != "nothing":
            q["optimalinclination" if self.optimise == "tilt" else "optimalangles"] = 1
        if self.shade and self._horizon:
            q["userhorizon"] = ",".join(f"{h:g}" for h in self._horizon)
        if self.database != "automatic":
            q["raddatabase"] = self.database
        return "PVGIS", "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc", q

    @staticmethod
    def _parse(answer):
        rows = answer["outputs"]["hourly"]
        times = [datetime.strptime(r["time"], "%Y%m%d:%H%M").replace(
            tzinfo=timezone.utc).timestamp() for r in rows]
        out = {name: [r[key] for r in rows] for name, key in (
            ("G_beam", "Gb(i)"), ("G_diffuse", "Gd(i)"), ("G_reflected", "Gr(i)"),
            ("sun_height", "H_sun"), ("wind", "WS10m"))}
        out["G"] = [sum(g) for g in zip(out["G_beam"], out["G_diffuse"], out["G_reflected"])]
        out["T"] = [r["T2m"] + 273.15 for r in rows]
        out["P"] = [r["P"] / 1000.0 for r in rows]               # fraction of the peak
        return times, out

    def declare_components(self):
        self.add_component("peak_power", Parameter(self.peak_power, "W"))
        self._add_data_output("P", "W", scale="peak_power")
        for name, unit in (("G", "W/m^2"), ("G_beam", "W/m^2"), ("G_diffuse", "W/m^2"),
                           ("G_reflected", "W/m^2"), ("sun_height", "deg"), ("T", "K"),
                           ("wind", "m/s")):
            self._add_data_output(name, unit)


class PhotovoltaicsOpenMeteo(om.OpenMeteoData):
    """Photovoltaic power at a place until yesterday, from Open-Meteo's sunlight.

    Signals out: ``P``, the power delivered now [W]; sunlight on the panels ``G``
    [W/m^2], air temperature ``T`` [K], wind speed ``wind`` [m/s] and cell
    temperature ``T_cell`` [K].

    Open-Meteo gives the sunlight on the tilted or turning panels (1940 until
    yesterday, anywhere); the power is calculated here: proportional to the
    sunlight, less what warm cells lose, with ``T_cell = T + G / (cooling +
    cooling_wind * wind)`` (Faiman).  No shade is counted.  Downloaded once,
    then kept.  Simulation time 0 is ``start``.  The service is free for
    non-commercial use only."""

    UI_ICON = "pv_system.svg"
    UI_RIGHT_PORTS = ("*",)
    UI_PORT_HINTS = {
        "P": "power delivered now [W]",
        "G": "sunlight on the panels [W/m^2]",
        "T": "air temperature 2 m above ground [K]",
        "wind": "wind speed 10 m above ground [m/s]",
        "T_cell": "temperature of the cells [K]"}

    def __init__(
        self,
        latitude: Latitude = 49.2247,
        longitude: Longitude = 16.5746,
        start: Annotated[str, ParamSpec("Date and time (UTC) of simulation time 0.",
                        structural=True, ui_label=True)] = "2020-06-01 00:00",
        peak_power: Annotated[float, ParamSpec(
            "Rated power of all panels together, at 1000 W/m^2 and 25 degC.", unit="W",
            ui_label=True)] = 5000.0,
        losses: Annotated[float, ParamSpec(
            "Losses in cables, inverter, dirt, reflection etc.", unit="%")] = 16.0,
        temperature_coefficient: Annotated[float, ParamSpec(
            "Change of the power per degree the cells are warmer than 25 degC; on the data "
            "sheet of the panel.", unit="%/K")] = -0.4,
        cooling: Annotated[float, ParamSpec(
            "Heat the panels give off without wind. About 25 with air behind them, 15 on a "
            "roof.", unit="W/(m^2*K)")] = 25.0,
        cooling_wind: Annotated[float, ParamSpec(
            "Additional heat they give off per m/s of wind.", unit="W*s/(m^3*K)")] = 6.84,
        tracking: Annotated[str, ParamSpec(
            "Whether the panels turn with the sun: vertical axis: with its direction, at a "
            "fixed tilt; horizontal axis: up and down with its height; two axes: both.",
            choices=_AXES, structural=True)] = "fixed",
        tilt: Annotated[float, ParamSpec(
            "Angle of the panels to the ground: 0 flat, 90 upright.", unit="deg",
            structural=True,
            relevant_when={"tracking": ["fixed", "vertical axis"]})] = 35.0,
        azimuth: Annotated[float, ParamSpec(
            "Direction the panels face: 0 south, -90 east, 90 west.", unit="deg",
            structural=True,
            relevant_when={"tracking": ["fixed", "horizontal axis"]})] = 0.0,
        elevation: Annotated[float | None, ParamSpec(
            om.ELEVATION_HINT, unit="m", structural=True)] = None,
        model: Annotated[str, ParamSpec(
            om.MODEL_HINT, choices=om.MODELS, structural=True)] = "best_match",
        cell: Annotated[str, ParamSpec(
            om.CELL_HINT, choices=("land", "sea", "nearest"), structural=True)] = "land",
    ):
        self._place(latitude, longitude, start)
        self._grid(elevation, model, cell)
        _check(tilt, azimuth, losses)
        self.peak_power, self.losses = peak_power, losses
        self.temperature_coefficient = temperature_coefficient
        self.cooling, self.cooling_wind = cooling, cooling_wind
        self.tracking = _one_of("tracking", tracking, _AXES)
        self.tilt, self.azimuth = float(tilt), float(azimuth)
        super().__init__()

    def _request(self, year):
        turns = {"fixed": "", "vertical axis": "a", "horizontal axis": "t",
                 "two axes": "at"}[self.tracking]
        return self._query(
            year, ["global_tilted_irradiance", "temperature_2m", "wind_speed_10m"],
            tilt="nan" if "t" in turns else self.tilt,
            azimuth="nan" if "a" in turns else self.azimuth)

    def declare_components(self):
        for name, unit in (("peak_power", "W"), ("losses", "%"),
                           ("temperature_coefficient", "%/K"), ("cooling", "W/(m^2*K)"),
                           ("cooling_wind", "W*s/(m^3*K)")):
            self.add_component(name, Parameter(getattr(self, name), unit))
        self._add_data_output("G", "W/m^2", key="global_tilted_irradiance")
        self._add_data_output("T", "K", key="temperature_2m")
        self._add_data_output("wind", "m/s", key="wind_speed_10m")
        G, T = self["G"].value, self["T"].value
        cell = T + G / (self.cooling + self.cooling_wind * self["wind"].value)
        self._add_output("T_cell", init=cell, unit="K")
        self._add_output("P", init=self._power(self.peak_power, self.losses,
                                               self.temperature_coefficient, G, cell), unit="W")

    @staticmethod
    def _power(peak, losses, coefficient, G, cell):
        return (peak * (1 - losses / 100) * G / 1000
                * (1 + coefficient / 100 * (cell - 298.15)))

    def declare_equations(self):
        s = {k: self[k].symbol for k in (
            "P", "G", "T", "wind", "T_cell", "peak_power", "losses",
            "temperature_coefficient", "cooling", "cooling_wind")}
        return [*super().declare_equations(),
                (s["T_cell"] - s["T"]) * (s["cooling"] + s["cooling_wind"] * s["wind"]) - s["G"],
                s["P"] - self._power(s["peak_power"], s["losses"],
                                     s["temperature_coefficient"], s["G"], s["T_cell"])]


# -- calculated from the weather, as PVGIS does ------------------------------------ #
_TECHNOLOGIES = ("crystSi", "crystSi2025", "CIS", "CdTe")
#: power at other sunlight and cell temperature (Huld et al. 2011, as PVGIS 5.3): k1..k6
_HULD = {
    "crystSi": (-0.017237, -0.040465, -0.004702, 0.000149, 0.000170, 0.000005),
    "crystSi2025": (-0.0067560, -0.016444, -0.003015, -0.000045, -0.000043, 0.0),
    "CIS": (-0.005554, -0.038724, -0.003723, -0.000905, -0.001256, 0.000001),
    "CdTe": (-0.046689, -0.072844, -0.002262, 0.000276, 0.000159, -0.000006)}
#: heat the panels give off, U0 [W/(m^2 K)] and U1 [W s/(m^3 K)] (Faiman), by mounting
_FAIMAN = {
    ("crystSi", "free"): (26.9, 6.2), ("crystSi", "building"): (20.0, 3.2),
    ("crystSi2025", "free"): (26.9, 6.2), ("crystSi2025", "building"): (20.0, 3.2),
    ("CIS", "free"): (22.64, 3.6), ("CIS", "building"): (20.0, 2.0),
    ("CdTe", "free"): (23.37, 5.44), ("CdTe", "building"): (20.0, 3.2)}
#: reflection off the glass (Martin and Ruiz 2001): angular loss coefficient, c1, c2
_A_R, _C1, _C2 = 0.16, 4.0 / (3.0 * math.pi), -0.069


def _ramp(x, width):
    """0 below -width/2, 1 above width/2, linear between."""
    return sp.Min(sp.Max(x / width + sp.Rational(1, 2), 0), 1)


class Photovoltaics(Block):
    """Photovoltaic panels, their power calculated from the weather wire as PVGIS does.

    Takes the port ``weather`` of a `Weather` component; has no place or date of its own, so
    it sees the same weather as the buildings.  Signals out: the power delivered ``P`` [W],
    the sunlight on the panels ``G_panel`` [W/m^2] and the cell temperature ``T_cell`` [K];
    with ``snow``, also the share of the panels under snow ``snow_cover``.

    The steps of PVGIS 5.3: the sun's angle to the panels (fixed or turning, ``tracking``),
    the sky's light on a tilted surface (Muneer, as in r.sun), the light from the ground
    (``albedo``), reflection off the glass (Martin and Ruiz), cell temperature (Faiman) and
    power at that sunlight and temperature (Huld, by ``technology``), less ``losses``.  The
    shade of the hills is in the wire already.  Not done: PVGIS's correction for the colour
    of the light (about 1 %).

    With ``snow`` the panels are covered by snowfall over 1 mm of water per hour, and the
    snow slides off when the panel is warm enough (Marion et al. 2013); PVGIS does not do
    this, it counts snow in ``losses``."""

    UI_ICON = "pv_system.svg"
    UI_PORT_HINTS = {
        "weather": "from the port 'weather' of a weather component",
        "P": "power delivered now [W]",
        "G_panel": "sunlight on the panels, total [W/m^2]",
        "T_cell": "temperature of the cells [K]",
        "snow_cover": "share of the panels under snow, 0..1"}

    def __init__(
        self,
        peak_power: Annotated[float, ParamSpec(
            "Rated power of all panels together, at 1000 W/m^2 and 25 degC.", unit="W",
            ui_label=True)] = 5000.0,
        technology: Annotated[str, ParamSpec(
            "Kind of cells. crystSi: crystalline silicon; crystSi2025: the same, modules of "
            "today; CIS: copper indium selenide; CdTe: cadmium telluride.",
            choices=_TECHNOLOGIES, structural=True)] = "crystSi",
        mounting: Annotated[str, ParamSpec(
            "'free': air flows behind the panels; 'building': on a roof or facade, they "
            "get warmer and give less.", choices=("free", "building"),
            structural=True)] = "free",
        losses: Annotated[float, ParamSpec(
            "Losses in cables, inverter, dirt etc.", unit="%")] = 14.0,
        tracking: Annotated[str, ParamSpec(
            "Whether the panels turn with the sun, and about which axis.",
            choices=tuple(_TRACKING), structural=True)] = "fixed",
        tilt: Annotated[float, ParamSpec(
            "Angle of the panels (or of the inclined axis) to the ground: 0 flat, 90 upright.",
            unit="deg", structural=True, relevant_when={"tracking": list(_TILTED)})] = 35.0,
        azimuth: Annotated[float, ParamSpec(
            "Direction the panels face: 0 south, -90 east, 90 west.", unit="deg",
            structural=True, relevant_when={"tracking": "fixed"})] = 0.0,
        albedo: Annotated[float | None, ParamSpec(
            "Share of the sunlight the ground in front reflects onto the panels. Empty: the "
            "albedo in the weather wire. PVGIS takes 0.2.", unit="1",
            structural=True)] = 0.2,
        snow: Annotated[bool, ParamSpec(
            "Snow covers the panels and slides off (Marion et al. 2013). Off: as PVGIS.",
            structural=True)] = False,
    ):
        _check(tilt, azimuth, losses)
        if not peak_power >= 0.0:
            raise ValueError("peak_power must not be negative")
        if albedo is not None and not 0.0 <= albedo <= 1.0:
            raise ValueError("albedo must be within 0..1")
        self.peak_power, self.losses = float(peak_power), float(losses)
        self.technology = _one_of("technology", technology, _TECHNOLOGIES)
        self.mounting = _one_of("mounting", mounting, ("free", "building"))
        self.tracking = _one_of("tracking", tracking, tuple(_TRACKING))
        self.tilt, self.azimuth = float(tilt), float(azimuth)
        self.albedo, self.snow = albedo, bool(snow)
        super().__init__()

    def declare_components(self):
        guess = {"T": 283.15, "p": 101325.0, "RH": 0.7, "G_space": 1361.0, "sun_z": 0.5,
                 "T_sky": 270.0, "T_ground": 283.15, "albedo": 0.2}
        channels = {}
        for c, unit in WeatherPort.CHANNELS.items():
            self.add_component(f"w_{c}", Variable(guess.get(c, 0.0), unit))
            channels[c] = self[f"w_{c}"]
        self.add_port("weather", WeatherPort(self, channels, require_connection=True))
        self.add_component("peak_power", Parameter(self.peak_power, "W"))
        self.add_component("losses", Parameter(self.losses, "%"))
        self._add_output("P", init=0.0, unit="W")
        self._add_output("G_panel", init=0.0, unit="W/m^2")
        self._add_output("T_cell", init=283.15, unit="K")
        if self.snow:
            self.add_component("snow_cover", DifferentialVariable(0.0, "1"))
            self.add_port("snow_cover", type(self.ports["P"]).as_output(
                self, self["snow_cover"], name="snow_cover"))

    def _normal(self, s):
        """Unit normal of the panels (east, north, up), from the unit vector to the sun."""
        b, a = math.radians(self.tilt), math.radians(self.azimuth)
        if self.tracking == "fixed":
            return (-math.sin(b) * math.sin(a), -math.sin(b) * math.cos(a), math.cos(b))
        if self.tracking == "two axes":
            return s
        # one axis: the normal at a fixed angle to it, turned towards the sun
        axis, angle = {
            "horizontal axis north-south": ((0, 1, 0), math.pi / 2),
            "horizontal axis east-west": ((1, 0, 0), math.pi / 2),
            "inclined axis north-south": ((0, math.cos(b), math.sin(b)), math.pi / 2),
            "vertical axis": ((0, 0, 1), b)}[self.tracking]
        along = sum(x * y for x, y in zip(s, axis))
        across = [x - along * y for x, y in zip(s, axis)]
        size = sp.sqrt(sp.Max(sum(x ** 2 for x in across), 1e-12))
        return tuple(math.cos(angle) * y + math.sin(angle) * x / size
                     for x, y in zip(across, axis))

    def declare_equations(self):
        w = lambda c: self[f"w_{c}"].symbol
        s = (w("sun_x"), w("sun_y"), w("sun_z"))
        n = self._normal(s)
        up = s[2]
        facing = sum(x * y for x, y in zip(n, s))           # cos of the angle of incidence
        cos_inc = sp.Max(facing, 0)
        cg = sp.Min(sp.Max(n[2], 0), 1)                     # cos of the tilt
        sg = sp.sqrt(sp.Max(1 - cg ** 2, 0))
        gamma = sp.acos(cg)
        # sky (Muneer, as in r.sun of PVGIS): Kb is how much of the light comes straight
        G, D, beam, space = w("G"), w("G_diffuse"), w("G_sun"), w("G_space")
        Kb = sp.Min(sp.Max(beam / sp.Max(space, 1.0), 0), 1)
        F = lambda N: (1 + cg) / 2 + (sg - gamma * cg - sp.pi * (1 - cg) / 2) * N
        lit = F(0.00263 - 0.712 * Kb - 0.6883 * Kb ** 2) * (1 - Kb)
        height = sp.asin(sp.Min(sp.Max(up, -1), 1))
        level = (n[0] * s[0] + n[1] * s[1]) / sp.sqrt(sp.Max(1 - up ** 2, 1e-9))
        sky = D * sp.Piecewise(
            (F(0.25227), up <= 0), (F(0.25227), facing <= 0),
            (lit + Kb * cos_inc / sp.Max(up, 1e-3), height >= 0.1),
            (lit + Kb * sp.Max(level, 0) / (0.1 - 0.008 * height), True))
        albedo = w("albedo") if self.albedo is None else self.albedo
        ground = albedo * G * (1 - cg) / 2
        direct = beam * cos_inc
        # reflection off the glass
        keep = lambda x: 1 - sp.exp(-(_C1 * x + _C2 * x ** 2) / _A_R)
        x_sky = sg + (sp.pi - gamma - sg) / (1 + cg)
        x_ground = sg + (gamma - sg) / sp.Max(1 - cg, 1e-6)
        k_beam = (1 - sp.exp(-cos_inc / _A_R)) / (1 - math.exp(-1 / _A_R))
        effective = direct * k_beam + sky * keep(x_sky) + ground * keep(x_ground)
        G_panel, T_cell, P = (self[k].symbol for k in ("G_panel", "T_cell", "P"))
        U0, U1 = _FAIMAN[self.technology, self.mounting]
        k1, k2, k3, k4, k5, k6 = _HULD[self.technology]
        g = effective / 1000
        L = sp.log(sp.Max(g, 1e-6))
        dT = T_cell - 298.15
        relative = g * (1 + k1 * L + k2 * L ** 2 + k3 * dT + k4 * dT * L + k5 * dT * L ** 2
                        + k6 * dT ** 2)
        share = 1 - self["losses"].symbol / 100
        eqs = [G_panel - (direct + sky + ground),
               (T_cell - w("T")) * (U0 + U1 * w("wind")) - G_panel]
        if self.snow:
            cover = self["snow_cover"].symbol
            falls = _ramp(w("snowfall") - 1.0, 1.0)
            # slides when T - G/m > 0 with m = -80 W/(m^2 K): 0.197 of the panel per hour
            slides = _ramp(w("T") - 273.15 + G_panel / 80.0, 1.0)
            eqs.append(self["der_snow_cover"].symbol
                       - ((1 - cover) * falls / 600.0
                          - 0.197 * sg / 3600.0 * slides * sp.Min(sp.Max(cover / 0.01, 0), 1)))
            share = share * (1 - cover)
        eqs.append(P - self["peak_power"].symbol * share * sp.Max(relative, 0))
        return eqs
