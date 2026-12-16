"""Photovoltaic power at a place, from online services: one component per service."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated

from ...model import Parameter
from ...paramspec import Latitude, Longitude, ParamSpec
from . import _open_meteo as om
from ._hourly import HourlyData

__all__ = ["PhotovoltaicsOpenMeteo", "PhotovoltaicsPVGIS"]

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
