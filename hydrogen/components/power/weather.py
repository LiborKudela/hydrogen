"""Weather at a place, from online services or a file.

`Weather` takes each group of signals from a source of its own choice (see `_sources`); the
older components take everything from one service."""

from __future__ import annotations

import csv
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import numpy as np
import sympy as sp

from ...describe import is_describe_only
from ...model import Input, Model, Parameter, Variable
from ...paramspec import Latitude, Longitude, ParamSpec
from ...ports import Port
from ..control.control_components import RealSignal
from . import _nasa_power as nasa
from . import _open_meteo as om
from . import _sources as src
from . import _sun
from ._hourly import HourlyData, named_signals, to_si

__all__ = ["Weather", "WeatherFile", "WeatherFromSignals", "WeatherNASAPower", "WeatherOpenMeteo",
           "WeatherPort"]


class WeatherPort(Port):
    """All that buildings, photovoltaics etc. need to know of the weather, in one wire.

    An output may feed any number of readers.  ``(sun_x, sun_y, sun_z)`` is the unit vector
    to the sun: east, north, up.  ``G_sun`` is direct sunlight on a surface that faces the sun, 0
    while it is down or behind the hills; ``G_space`` the same above the atmosphere.
    ``snowfall`` and ``rain`` are mm of water per hour."""

    kind = "weather"
    #: channel: unit
    CHANNELS = {"T": "K", "p": "Pa", "RH": "1", "wind": "m/s", "G": "W/m^2",
                "G_diffuse": "W/m^2", "G_sun": "W/m^2", "G_space": "W/m^2",
                "sun_x": "1", "sun_y": "1", "sun_z": "1", "T_sky": "K", "T_ground": "K",
                "albedo": "1", "clouds": "1", "rain": "mm/h", "snowfall": "mm/h",
                "snow_depth": "m"}
    required_channels = tuple(CHANNELS)
    flow_channels = ()

#: port: (unit, description); the same for every service
_SIGNALS = {
    "T": ("K", "air temperature 2 m above ground [K]"),
    "p": ("Pa", "air pressure at ground level [Pa]"),
    "RH": ("1", "relative humidity, 0..1"),
    "wind": ("m/s", "wind speed 10 m above ground [m/s]"),
    "G": ("W/m^2", "sunlight on level ground, total [W/m^2]"),
    "G_diffuse": ("W/m^2", "part of G that comes from the sky, not straight from the sun "
                           "[W/m^2]"),
    "G_beam": ("W/m^2", "direct sunlight on a surface that faces the sun [W/m^2]"),
    "clouds": ("1", "cloud cover, 0..1"),
    "rain": ("mm/h", "rain and melted snow [mm/h]"),
}
#: signals of `Weather` only; the older components give constants in the wire
_EXTRA = {
    "snowfall": ("mm/h", "snow falling, as water [mm/h]"),
    "snow_depth": ("m", "snow on the ground [m]"),
    "albedo": ("1", "share of the sunlight that the ground reflects, 0..1"),
}
#: values in the wire of what a component does not have
_CONSTANT = {"albedo": 0.2, "snowfall": 0.0, "snow_depth": 0.0}


_WIRE_HINT = {"weather": "all of the weather in one wire, for a Building"}


def _hints(table):
    return {**_WIRE_HINT, **{k: f"{v[-1]} [{v[0]}]" for k, v in table.items()},
            **{k: text for k, (_unit, text) in (_SIGNALS | _EXTRA).items()}}


def _sun_inputs(sun_at):
    """``{name: (func, samples)}`` of the sun's direction and ``G_space``, as an `Input` takes
    them, from ``sun_at(t)``."""
    one = lru_cache(maxsize=8)(sun_at)               # (all four are asked for in turn)

    def samples(k):
        def at(t0, t1):
            times = np.arange(1800.0 * (np.floor(t0 / 1800.0) + 1), t1, 1800.0)
            return times, sun_at(times)[k]
        return at

    return {name: (lambda t, k=k: float(one(float(t))[k]), samples(k))
            for k, name in enumerate(("sun_x", "sun_y", "sun_z", "G_space"))}


class _Weather(HourlyData):
    _catalog_abstract = True
    UI_ICON = "ambient_conditions.svg"
    UI_RIGHT_PORTS = ("*",)
    _NAMES: dict = {}                        # port -> name at the service
    _TABLE: dict = {}                        # name at the service -> (unit, ...)
    _LONG_WAVE = None                        # name of the sky's heat radiation [W/m^2]
    _more: tuple | list = ()
    _utc_offset = 0.0                        # of the times used here [s]
    _horizon = None                          # (azimuths, heights) [deg] of the hills around

    def declare_components(self):
        for port, (unit, _text) in (_SIGNALS | _EXTRA).items():
            if port in self._NAMES:
                self._add_data_output(port, unit, key=self._NAMES[port])
        for name in self._more:
            self._add_data_output(name, self._TABLE[name][0])
        self._add_weather_port()

    # -- the weather wire ------------------------------------------------- #
    def _hourly(self, year, say):
        return HourlyData._load(self, year, say)

    def _load(self, year, say=lambda text: None):
        """With what is derived from the data: temperatures of sky and ground."""
        if year not in self._years:
            times, values = self._hourly(year, say)
            get = lambda port: values[self._NAMES[port]]
            if self._LONG_WAVE in values:
                sky = (np.maximum(values[self._LONG_WAVE], 1.0) / _sun.SIGMA) ** 0.25
            else:
                sky = _sun.sky_temperature(get("T"), get("RH"), get("clouds"))
            self._years[year] = times, {
                **values, "_T_sky": sky, "_T_ground": _sun.ground_temperature(
                    times + self._begin.timestamp(), get("T"), self.latitude)}
        return self._years[year]

    def _sun_at(self, t):
        if is_describe_only():
            return 0.0, 0.0, 1.0, _sun.SOLAR_CONSTANT
        return _sun.sun_vector(self._begin.timestamp() - self._utc_offset + t,
                               self.latitude, self.longitude)

    def _shine(self, sun):
        """Share of the direct light that arrives, from the sun vector: 0 while the sun is
        down or behind the hills."""
        east, north, up = sun[:3]
        share = _sun.risen(up)
        if self._horizon is not None:
            share = share * visible(east, north, up, *self._horizon)
        return share

    def _add_weather_port(self):
        channels = {c: self[c] for c in WeatherPort.CHANNELS if c in _SIGNALS}

        beam = self["G_beam_data"]

        def beam_samples(t0, t1):
            times, values = beam.samples(t0, t1)
            return times, values * self._shine(self._sun_at(times))

        inputs = _sun_inputs(self._sun_at)
        sun = [inputs[k][0] for k in ("sun_x", "sun_y", "sun_z")]
        inputs["G_sun"] = (lambda t: beam.func(t) * float(self._shine([f(t) for f in sun])),
                           beam_samples)
        for name, (func, samples) in inputs.items():
            unit = WeatherPort.CHANNELS[name]
            self.add_component(f"{name}_data", Input(func, unit, samples=samples))
            self.add_component(name, Variable(func(0.0), unit))
            self._outputs.append((name, None))
        for name in ("T_sky", "T_ground"):
            self._add_data_output(name, "K", key=f"_{name}")
            del self.ports[name]             # (only in the wire)
        for name, value in _CONSTANT.items():
            if name not in self.components:
                self.add_component(f"{name}_data", Input(lambda t, v=value: v,
                                                         WeatherPort.CHANNELS[name]))
                self.add_component(name, Variable(value, WeatherPort.CHANNELS[name]))
                self._outputs.append((name, None))
        channels |= {c: self[c] for c in WeatherPort.CHANNELS if c not in channels}
        self.add_port("weather", WeatherPort(self, channels, allow_fanout=True))

    def _all_names(self):
        return list(dict.fromkeys([*self._NAMES.values(), *self._more]))


class WeatherOpenMeteo(om.OpenMeteoData, _Weather):
    """Weather at a place, hour by hour, from Open-Meteo (EU Copernicus data).

    Signals out: air temperature ``T`` [K], pressure ``p`` [Pa], relative humidity
    ``RH`` [0..1], wind speed ``wind`` [m/s], sunlight on level ground ``G`` with its
    diffuse part ``G_diffuse``, direct sunlight ``G_beam`` [W/m^2], cloud cover
    ``clouds`` [0..1], ``rain`` [mm/h], and any others named in ``more``.

    ECMWF weather models corrected by measurements (ERA5 of the EU's Copernicus
    programme and finer ones), from 1940 until yesterday, anywhere.  Downloaded
    once, then kept.  Simulation time 0 is ``start``.  The service is free for
    non-commercial use only."""

    UI_PORT_HINTS = _hints(om.SIGNALS)
    _TABLE = om.SIGNALS
    _NAMES = {
        "T": "temperature_2m", "p": "surface_pressure", "RH": "relative_humidity_2m",
        "wind": "wind_speed_10m", "G": "shortwave_radiation",
        "G_diffuse": "diffuse_radiation", "G_beam": "direct_normal_irradiance",
        "clouds": "cloud_cover", "rain": "precipitation"}

    def __init__(
        self,
        latitude: Latitude = 49.2247,
        longitude: Longitude = 16.5746,
        start: Annotated[str, ParamSpec("Date and time (UTC) of simulation time 0.",
                        structural=True, ui_label=True)] = "2020-06-01 00:00",
        elevation: Annotated[float | None, ParamSpec(
            om.ELEVATION_HINT, unit="m", structural=True)] = None,
        model: Annotated[str, ParamSpec(
            om.MODEL_HINT, choices=om.MODELS, structural=True)] = "best_match",
        cell: Annotated[str, ParamSpec(
            om.CELL_HINT, choices=("land", "sea", "nearest"), structural=True)] = "land",
        more: Annotated[str, ParamSpec(
            "Names of further signals, separated by commas; each gets a port of that name. "
            "There are:\n" + "\n".join(
                f"{k}: {v[-1]} [{v[0]}]" for k, v in om.SIGNALS.items()),
            structural=True)] = "",
        tilt: Annotated[float, ParamSpec(
            "For the signal global_tilted_irradiance: angle of the surface to the ground, "
            "0 level, 90 upright.", unit="deg", structural=True)] = 35.0,
        azimuth: Annotated[float, ParamSpec(
            "For the signal global_tilted_irradiance: direction the surface faces, 0 south, "
            "-90 east, 90 west.", unit="deg", structural=True)] = 0.0,
    ):
        self._place(latitude, longitude, start)
        self._grid(elevation, model, cell)
        self.more = more or ""
        self._more = named_signals(more, om.SIGNALS, "Open-Meteo")
        self.tilt, self.azimuth = float(tilt), float(azimuth)
        super().__init__()

    def _request(self, year):
        names = self._all_names()
        tilted = {"tilt": self.tilt, "azimuth": self.azimuth} if (
            "global_tilted_irradiance" in names) else {}
        return self._query(year, names, **tilted)


class WeatherNASAPower(_Weather):
    """Weather at a place, hour by hour, from NASA POWER (free for any use).

    Signals out: air temperature ``T`` [K], pressure ``p`` [Pa], relative humidity
    ``RH`` [0..1], wind speed ``wind`` [m/s], sunlight on level ground ``G`` with its
    diffuse part ``G_diffuse``, direct sunlight ``G_beam`` [W/m^2], cloud cover
    ``clouds`` [0..1], ``rain`` [mm/h], and any others named in ``more``.

    MERRA-2 weather data and sunlight from the CERES satellites, anywhere, from
    2001; sunlight arrives some months late.  Coarser than Open-Meteo: cells of
    about 50 km, for sunlight 100 km.  Downloaded once, then kept.  Simulation
    time 0 is ``start``."""

    UI_NOTE = (
        "Free for any use, also commercial. NASA asks to be named as the source of results "
        "(CC BY 4.0). <a href='https://power.larc.nasa.gov/'>About</a>")
    UI_PORT_HINTS = _hints(nasa.SIGNALS)
    _TABLE = nasa.SIGNALS
    _LONG_WAVE = "ALLSKY_SFC_LW_DWN"         # used if it is one of ``more``
    _NAMES = {
        "T": "T2M", "p": "PS", "RH": "RH2M", "wind": "WS10M", "G": "ALLSKY_SFC_SW_DWN",
        "G_diffuse": "ALLSKY_SFC_SW_DIFF", "G_beam": "ALLSKY_SFC_SW_DNI",
        "clouds": "CLOUD_AMT", "rain": "PRECTOTCORR"}

    def __init__(
        self,
        latitude: Latitude = 49.2247,
        longitude: Longitude = 16.5746,
        start: Annotated[str, ParamSpec("Date and time (UTC) of simulation time 0.",
                        structural=True, ui_label=True)] = "2020-06-01 00:00",
        more: Annotated[str, ParamSpec(
            "Names of further signals, separated by commas, 11 at most; each gets a port of "
            "that name. There are:\n" + ", ".join(nasa.SIGNALS) + "\nTheir meaning is shown "
            "on the port, and in NASA's list: https://power.larc.nasa.gov/parameters/",
            structural=True)] = "",
        site_elevation: Annotated[float | None, ParamSpec(
            "Height of the site above sea level, for the signal PSC: the pressure corrected "
            "to it.", unit="m", structural=True)] = None,
        wind_elevation: Annotated[float | None, ParamSpec(
            "Height above ground, 10 to 300 m, for the signal WSC: the wind speed there.",
            unit="m", structural=True)] = None,
        wind_surface: Annotated[str, ParamSpec(
            "Kind of ground around, for the signal WSC: vegtype_1 evergreen trees ... 6 "
            "savanna, 7 meadow, 8 to 11 shrubs and bare soil, 12 fields, 20 rough ice; open "
            "water; airport.", choices=nasa.WIND_SURFACES, structural=True)] = "",
    ):
        self._place(latitude, longitude, start)
        self.more = more or ""
        self._more = named_signals(more, nasa.SIGNALS, "NASA POWER")
        if len(self._more) > 11:
            raise ValueError("NASA POWER gives 11 further signals at most")
        if "PSC" in self._more and site_elevation is None:
            raise ValueError("the signal PSC needs site_elevation")
        if "WSC" in self._more and (wind_elevation is None or not wind_surface):
            raise ValueError("the signal WSC needs wind_elevation and wind_surface")
        self.site_elevation, self.wind_elevation = site_elevation, wind_elevation
        self.wind_surface = wind_surface
        super().__init__()

    def _request(self, year):
        today = datetime.now(timezone.utc).date()
        end = min(date(year, 12, 31), date.fromordinal(today.toordinal() - 1))
        if end.year < year:
            raise RuntimeError(f"NASA POWER: there is no weather of {year} yet")
        more = {"site-elevation": self.site_elevation} if "PSC" in self._more else {}
        if "WSC" in self._more:
            more |= {"wind-elevation": self.wind_elevation, "wind-surface": self.wind_surface}
        return "NASA POWER", "https://power.larc.nasa.gov/api/temporal/hourly/point", {
            "latitude": self.latitude, "longitude": self.longitude,
            "start": f"{year}0101", "end": f"{end:%Y%m%d}",
            "parameters": ",".join(self._all_names()), "community": "RE", "format": "JSON",
            "time-standard": "UTC", **more}

    @staticmethod
    def _parse(answer):
        hourly = answer["properties"]["parameter"]
        times = np.array([datetime.strptime(t, "%Y%m%d%H").replace(
            tzinfo=timezone.utc).timestamp() for t in next(iter(hourly.values()))])
        columns = {k: np.array(list(v.values()), float) for k, v in hourly.items()}
        for v in columns.values():
            v[v == -999.0] = np.nan          # missing
        times, out = to_si(times, columns, {k: nasa.SIGNALS[k][:3] for k in columns})
        return times + 1800.0, out           # means of the hour that starts then


def visible(east, north, up, azimuths, heights):
    """Share of the sun above the hills, 0..1 (fading in over a degree), from the sun vector
    and the horizon: ``heights`` [deg] at ``azimuths`` [deg, 0 south, -90 east]."""
    azimuth = np.degrees(np.arctan2(-np.asarray(east), -np.asarray(north)))
    height = np.degrees(np.arcsin(np.clip(up, -1.0, 1.0)))
    hills = np.interp(azimuth, azimuths, heights, period=360.0)
    return np.clip(height - hills, 0.0, 1.0)


def parse_horizon(text) -> list[float]:
    """Heights [deg] in equal steps clockwise from north, from ``'0, 10, 20, 30'``."""
    try:
        heights = [float(h) for h in str(text or "").split(",") if h.strip()]
    except ValueError:
        raise ValueError(f"horizon {text!r} is not a list like '0,10,20,30'") from None
    if any(not -10.0 <= h <= 90.0 for h in heights):
        raise ValueError("the heights of the horizon must be within -10..90 degrees")
    return heights


def _typed_horizon(heights):
    """``(azimuths, heights)`` of heights clockwise from north, azimuth as PVGIS: 0 south."""
    step = 360.0 / len(heights)
    return (np.array([(180.0 + k * step) % 360.0 - 180.0 for k in range(len(heights))]),
            np.array(heights, float))


_ALBEDO_CHOICES = ("fixed", "from snow depth")


def _source_param(group, text):
    choices = src.offering(group) + (_ALBEDO_CHOICES if group == "albedo" else ())
    notes = "\n".join(f"{name}: {src.SOURCES[name].note}" for name in choices
                       if name in src.SOURCES)
    return Annotated[str, ParamSpec(f"{text}\n{notes}", choices=choices, structural=True)]


def _uses(source, groups=tuple(src.GROUPS)):
    """``relevant_when`` of an option of ``source``: some group comes from it."""
    return [{g: source} for g in groups if source in src.offering(g)]


class Weather(_Weather):
    """Weather at a place, hour by hour, each group of signals from a source of your choice.

    The groups: sunlight (``G`` on level ground, its diffuse part ``G_diffuse`` and the direct
    light ``G_beam``), temperature ``T``, humidity ``RH``, pressure ``p``, wind speed ``wind``,
    sky (its heat radiation or cloud cover ``clouds``; gives the sky temperature),
    precipitation (``rain``, ``snowfall``, both mm of water per hour, and ``snow_depth``), and
    the ``albedo`` of the ground.  Each signal has a port of its own; the port ``weather``
    has them all, with the sun's position, for buildings and photovoltaics, so that they all
    see the same weather.

    Sources: NASA POWER (free; anywhere, from 2001; coarse sunlight from the CERES satellites,
    some months late), PVGIS (free; sunlight from satellite images, 5 km, 2005 to 2023,
    temperature and wind), Open-Meteo (free for non-commercial use only; ERA5 and finer
    weather models, 1940 until yesterday) and an EPW file.  Downloaded once, then kept.

    The hills around shade the direct light (``shade``), as PVGIS does: from PVGIS's terrain
    map, or as typed in ``horizon``.  Simulation time 0 is ``start``."""

    UI_PORT_HINTS = _hints({})
    UI_NOTE = ("Each source has its own terms, shown with the choice of source. Open-Meteo is "
               "for non-commercial use only; NASA POWER, PVGIS and Copernicus data are free for "
               "any use if named as the source.")
    _NAMES = {name: name for name in (*_SIGNALS, *_EXTRA)}
    _LONG_WAVE = "long_wave"

    def __init__(
        self,
        latitude: Latitude = 49.2247,
        longitude: Longitude = 16.5746,
        start: Annotated[str, ParamSpec("Date and time (UTC) of simulation time 0.",
                        structural=True, ui_label=True)] = "2020-06-01 00:00",
        sunlight: _source_param("sunlight", "Source of the sunlight: G, G_diffuse, G_beam.")
            = "NASA POWER",
        temperature: _source_param("temperature", "Source of the air "
                                   "temperature T.") = "NASA POWER",
        humidity: _source_param("humidity", "Source of the humidity RH.")
            = "NASA POWER",
        pressure: _source_param("pressure", "Source of the air pressure p.")
            = "NASA POWER",
        wind: _source_param("wind", "Source of the wind speed.") = "NASA POWER",
        sky: _source_param("sky", "Source of the sky's heat radiation or, if it "
                           "has none, of the cloud cover: gives the sky temperature.")
            = "NASA POWER",
        precipitation: _source_param("precipitation", "Source of rain, snowfall "
                                     "and snow depth.") = "NASA POWER",
        albedo: _source_param("albedo", "Source of the albedo of the "
                              "ground. 'from snow depth': albedo_ground, rising to albedo_snow "
                              "with the first 10 cm of snow; 'fixed': albedo_ground (as PVGIS).")
            = "fixed",
        albedo_ground: Annotated[float, ParamSpec(
            "Albedo of the ground without snow: grass 0.2, concrete 0.3, dark soil 0.1.",
            unit="1", structural=True,
            relevant_when=[{"albedo": list(_ALBEDO_CHOICES)}])] = 0.2,
        albedo_snow: Annotated[float, ParamSpec(
            "Albedo of the ground under 10 cm or more of snow: old snow 0.5, fresh 0.8.",
            unit="1", structural=True, relevant_when={"albedo": "from snow depth"})] = 0.7,
        shade: Annotated[bool, ParamSpec(
            "The hills around shade the direct sunlight, as in PVGIS.",
            structural=True)] = True,
        horizon: Annotated[str, ParamSpec(
            "Your own horizon, e.g. with houses: its height in degrees, separated by commas, in "
            "equal steps clockwise from north. '0,10,20,30' is north, east, south, west. "
            "Empty: from PVGIS's terrain map (90 m cells).", structural=True,
            relevant_when={"shade": True})] = "",
        pvgis_database: Annotated[str, ParamSpec(
            "PVGIS's sunlight: automatic: chosen by place; PVGIS-SARAH3: satellite images, for "
            "Europe, Africa and Asia; PVGIS-ERA5: weather model, anywhere.",
            choices=src.PVGIS_DATABASES, structural=True,
            relevant_when=_uses("PVGIS"))] = "automatic",
        open_meteo_model: Annotated[str, ParamSpec(
            om.MODEL_HINT, choices=om.MODELS, structural=True,
            relevant_when=_uses("Open-Meteo"))] = "best_match",
        open_meteo_cell: Annotated[str, ParamSpec(
            om.CELL_HINT, choices=("land", "sea", "nearest"), structural=True,
            relevant_when=_uses("Open-Meteo"))] = "land",
        elevation: Annotated[float | None, ParamSpec(
            "For Open-Meteo: " + om.ELEVATION_HINT, unit="m", structural=True,
            relevant_when=_uses("Open-Meteo"))] = None,
        epw_file: Annotated[str, ParamSpec(
            "Path of the EPW file. Its year is used for every year of a run; its place should "
            "be the one above.", structural=True, relevant_when=_uses("EPW file"))] = "",
    ):
        self._place(latitude, longitude, start)
        self._choice = {}
        for group, value in (("sunlight", sunlight), ("temperature", temperature),
                             ("humidity", humidity), ("pressure", pressure), ("wind", wind),
                             ("sky", sky), ("precipitation", precipitation),
                             ("albedo", albedo)):
            choices = src.offering(group) + (_ALBEDO_CHOICES if group == "albedo" else ())
            if value not in choices:
                raise ValueError(f"Weather: {group} must come from one of {', '.join(choices)}")
            setattr(self, group, value)
            if value in src.SOURCES:
                self._choice[group] = value
        for name, value in (("albedo_ground", albedo_ground), ("albedo_snow", albedo_snow)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"Weather: {name} must be within 0..1")
        if pvgis_database not in src.PVGIS_DATABASES:
            raise ValueError(f"pvgis_database must be one of {', '.join(src.PVGIS_DATABASES)}")
        self.albedo_ground, self.albedo_snow = float(albedo_ground), float(albedo_snow)
        self.shade, self.horizon = bool(shade), horizon or ""
        self._heights = parse_horizon(self.horizon)
        self.pvgis_database, self.elevation, self.epw_file = pvgis_database, elevation, epw_file
        if open_meteo_model not in om.MODELS:
            raise ValueError(f"open_meteo_model must be one of {', '.join(om.MODELS)}")
        if open_meteo_cell not in ("land", "sea", "nearest"):
            raise ValueError("open_meteo_cell must be 'land', 'sea' or 'nearest'")
        self.open_meteo_model, self.open_meteo_cell = open_meteo_model, open_meteo_cell
        if "EPW file" in self._choice.values() and not epw_file and not is_describe_only():
            raise ValueError("Weather: no EPW file given")
        if self.shade:
            if self._heights:
                self._horizon = _typed_horizon(self._heights)
            elif not is_describe_only():
                self._horizon = src.terrain_horizon(self.latitude, self.longitude)
        super().__init__()

    def _requests(self, year):
        out = []
        if self.shade and not self._heights:
            out.append(src.horizon_request(self.latitude, self.longitude))
        for group, source in self._choice.items():
            out += [r[:3] for r in src.SOURCES[source].requests(self, group, year)]
        return out

    def prepared_file(self):
        from ...online import cached_file
        asked = self._requests(self._begin.year)
        # (`prepare` gets them in this order: the last one there, all are)
        return cached_file(*asked[-1]) if asked else Path(self.epw_file).expanduser()

    def prepare(self, say=lambda text: None):
        if self.shade and not self._heights:
            self._horizon = src.terrain_horizon(self.latitude, self.longitude, say)
        self._load(self._begin.year, say)

    def _hourly(self, year, say):
        """Every half hour of the year, from all sources."""
        begin = datetime(year, 1, 1, tzinfo=timezone.utc).timestamp()
        end = datetime(year + 1, 1, 1, tzinfo=timezone.utc).timestamp()
        grid = np.arange(begin, end + 1.0, 1800.0)
        values, last = {}, end
        for group, source in self._choice.items():
            times, got = src.SOURCES[source].load(self, group, year, say)
            last = min(last, times[-1] + 1800.0)          # (some come later than others)
            values |= {c: np.interp(grid, times, v) for c, v in got.items()}
        keep = grid <= last
        grid, values = grid[keep], {c: v[keep] for c, v in values.items()}
        if self.albedo == "fixed":
            values["albedo"] = np.full(len(grid), self.albedo_ground)
        elif self.albedo == "from snow depth":
            snow = np.clip(values["snow_depth"] / 0.1, 0.0, 1.0)
            values["albedo"] = self.albedo_ground + (self.albedo_snow - self.albedo_ground) * snow
        if self._horizon is not None:        # direct light behind the hills is not on the ground
            sun = _sun.sun_vector(grid, self.latitude, self.longitude)
            hidden = 1.0 - visible(*sun[:3], *self._horizon)
            values["G"] = values["G"] - values["G_beam"] * np.clip(sun[2], 0, 1) \
                * _sun.risen(sun[2]) * hidden
        return grid - self._begin.timestamp(), values


class WeatherFile(_Weather):
    """Weather from an EPW file, e.g. of a typical year.

    Signals out as of the other weather components: ``T`` [K], ``p`` [Pa], ``RH`` [0..1],
    ``wind`` [m/s], ``G``, ``G_diffuse``, ``G_beam`` [W/m^2], ``clouds`` [0..1], ``rain`` [mm/h].

    EPW is the format of EnergyPlus; files of many places are free to download, e.g. at
    climate.onebuilding.org.  The place is read from the file.  Its year is used for every year of
    a run, so a run may go past New Year."""

    UI_PORT_HINTS = _hints({})
    _prepares = False                        # nothing to download
    _NAMES = {name: name for name in _SIGNALS}
    _LONG_WAVE = "long_wave"

    def __init__(
        self,
        filename: Annotated[str, ParamSpec("Path of the EPW file.", structural=True)] = "",
        start: Annotated[str, ParamSpec(
            "Date and time of simulation time 0, in the standard time of the place (not UTC, no "
            "summer time). The year only matters for the position of the sun.",
            structural=True, ui_label=True)] = "2021-01-01 00:00",
    ):
        self.filename = filename
        place = (0.0, 0.0)
        if not is_describe_only():
            if not filename:
                raise ValueError("WeatherFile: no file given")
            self._epw = read_epw(filename)
            place = self._epw["latitude"], self._epw["longitude"]
            self._utc_offset = 3600.0 * self._epw["time_zone"]
        self._place(*place, start)
        super().__init__()

    def _hourly(self, year, say):
        times, values = _epw_year(self._epw, year)
        return times - self._begin.timestamp(), values


#: signal: (column of an EPW row, value of "missing", factor, offset, mean of the hour before?)
_EPW = {"T": (6, 99.9, 1.0, 273.15, False), "RH": (8, 999.0, 0.01, 0.0, False),
        "p": (9, 999999.0, 1.0, 0.0, False), "long_wave": (12, 9999.0, 1.0, 0.0, True),
        "G": (13, 9999.0, 1.0, 0.0, True), "G_beam": (14, 9999.0, 1.0, 0.0, True),
        "G_diffuse": (15, 9999.0, 1.0, 0.0, True), "wind": (21, 999.0, 1.0, 0.0, False),
        "clouds": (22, 99.0, 0.1, 0.0, False), "rain": (33, 999.0, 1.0, 0.0, True)}
#: what may be missing altogether, and what is used then
_EPW_DEFAULTS = {"p": 101325.0, "clouds": 0.5, "rain": 0.0}


@lru_cache(maxsize=4)
def _read_epw(filename, _changed):
    with open(filename, newline="", encoding="latin-1") as f:
        rows = list(csv.reader(f))
    if not rows or not rows[0] or rows[0][0].strip().upper() != "LOCATION" or len(rows[0]) < 10:
        raise ValueError(f"{filename} is not an EPW file: it does not begin with LOCATION")
    head = rows[0]
    first = next((i for i, row in enumerate(rows) if row[:1] == ["DATA PERIODS"]), 7) + 1
    rows = [row for row in rows[first:] if len(row) > 22]
    if len(rows) not in (8760, 8784):
        raise ValueError(f"{filename} must have every hour of one year, 8760 or 8784 rows; "
                         f"it has {len(rows)}")
    out = {"place": head[1], "latitude": float(head[6]), "longitude": float(head[7]),
           "time_zone": float(head[8]), "elevation": float(head[9]),
           "when": [(int(row[1]), int(row[2]), int(row[3])) for row in rows]}
    for name, (column, missing, scale, offset, _mean) in _EPW.items():
        v = np.array([float(row[column] or missing) if column < len(row) else missing
                      for row in rows])
        there = v < missing
        if there.any():
            out[name] = scale * np.interp(np.arange(len(v)), np.flatnonzero(there),
                                          v[there]) + offset
        elif name in _EPW_DEFAULTS:
            out[name] = np.full(len(v), _EPW_DEFAULTS[name])
        elif name != "long_wave":
            raise ValueError(f"{filename} has no {name}")
    return out


def read_epw(filename) -> dict:
    """The place and the hourly values (SI units) of an EPW file."""
    path = Path(filename).expanduser()
    if not path.is_file():
        raise ValueError(f"there is no weather file {filename}")
    return _read_epw(str(path), path.stat().st_mtime_ns)


def _epw_year(epw, year):
    """``(times, {signal: values})`` of calendar year ``year``, every half hour; times in
    s since 1970 as if the standard time of the place were UTC."""
    row_of = {when: i for i, when in enumerate(epw["when"])}
    day, rows = date(year, 1, 1), []
    while day.year == year:
        # (29 February in a file without one: the day before again)
        there = (day.month, day.day, 1) in row_of
        rows += [row_of[day.month, day.day if there else 28, h] for h in range(1, 25)]
        day += timedelta(days=1)
    begin = datetime(year, 1, 1, tzinfo=timezone.utc).timestamp()
    hours = begin + 3600.0 * np.arange(1, len(rows) + 1)
    # readings at the full hour and means of the hour before, which belong to its
    # middle: both are exact on a grid of half hours
    times = begin + 1800.0 * np.arange(0, 2 * len(rows) + 1)
    return times, {name: np.interp(times, hours - (1800.0 if mean else 0.0), epw[name][rows])
                   for name, (*_, mean) in _EPW.items() if name in epw}


class WeatherFromSignals(Model):
    """Weather put together from signals, e.g. measurements in a `CsvTable`.

    ``signals`` names those that come from a port; the others keep the value given here.  The sun's
    position is calculated from the place and ``start``.  Without a signal ``G_diffuse`` the sunlight
    is split into direct and diffuse light by the correlation of Erbs (1982).  The sky's temperature
    is estimated from air temperature, humidity and clouds.

    Gives the port ``weather`` for a `Building`."""

    UI_ICON = "ambient_conditions.svg"
    UI_RIGHT_PORTS = ("weather",)
    UI_PORT_HINTS = {**_WIRE_HINT,
                     **{k: text for k, (_unit, text) in (_SIGNALS | _EXTRA).items()}}
    _cache_key_flags = ("_from_port",)
    _CHOICES = ("T", "p", "RH", "wind", "G", "G_diffuse", "clouds", "rain", "snowfall",
                "snow_depth", "albedo")

    def __init__(
        self,
        latitude: Latitude = 49.2247,
        longitude: Longitude = 16.5746,
        start: Annotated[str, ParamSpec("Date and time of simulation time 0, in UTC, like "
                        "2020-06-01 00:00. For the sun's position.", ui_label=True,
                        structural=True)] = "2020-06-01 00:00",
        signals: Annotated[str, ParamSpec(
            "What comes from a port: names out of T, p, RH, wind, G, G_diffuse, clouds, rain, "
            "snowfall, snow_depth, albedo.",
            structural=True)] = "T, G",
        T: Annotated[float, ParamSpec("Air temperature.", unit="K")] = 283.15,
        p: Annotated[float, ParamSpec("Air pressure.", unit="Pa")] = 101325.0,
        RH: Annotated[float, ParamSpec("Relative humidity, 0..1.", unit="1")] = 0.7,
        wind: Annotated[float, ParamSpec("Wind speed.", unit="m/s")] = 3.0,
        G: Annotated[float, ParamSpec("Sunlight on level ground.", unit="W/m^2")] = 0.0,
        clouds: Annotated[float, ParamSpec("Cloud cover, 0..1.", unit="1")] = 0.5,
        rain: Annotated[float, ParamSpec("Rain, as water.", unit="mm/h")] = 0.0,
        snowfall: Annotated[float, ParamSpec("Snow falling, as water.", unit="mm/h")] = 0.0,
        snow_depth: Annotated[float, ParamSpec("Snow on the ground.", unit="m")] = 0.0,
        albedo: Annotated[float, ParamSpec("Share of the sunlight the ground reflects: grass "
                         "0.2, snow 0.7.", unit="1")] = 0.2,
        T_ground: Annotated[float, ParamSpec("Temperature of the ground about 2 m deep.",
                           unit="K")] = 283.15,
    ):
        args = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        for name, value in args.items():
            setattr(self, name, value)
        names = [s for s in str(signals).replace(",", " ").split()]
        unknown = [s for s in names if s not in self._CHOICES]
        if unknown:
            raise ValueError(f"WeatherFromSignals: unknown signal {unknown[0]!r}; there are "
                             f"{', '.join(self._CHOICES)}")
        self._from_port = tuple(s for s in self._CHOICES if s in names)
        try:
            begin = datetime.fromisoformat(str(start).strip())
        except ValueError:
            raise ValueError(f"WeatherFromSignals: start {start!r} is not a date like "
                             "2020-06-01 00:00") from None
        if begin.tzinfo is None:
            begin = begin.replace(tzinfo=timezone.utc)
        self._begin = begin.timestamp()
        super().__init__()

    def declare_components(self):
        channels = {}
        for name in self._CHOICES:
            unit = (_SIGNALS | _EXTRA)[name][0]
            if name in self._from_port:
                self.add_component(name, Variable(getattr(self, name, 0.0), unit))
                self.add_port(name, RealSignal.as_input(self, self[name], name=name))
            elif name != "G_diffuse":
                self.add_component(f"{name}_set", Parameter(getattr(self, name), unit))
                self.add_component(name, Variable(getattr(self, name), unit))
            else:
                self.add_component(name, Variable(0.0, unit))
        self.add_component("T_ground_set", Parameter(self.T_ground, "K"))
        sun_at = lambda t: _sun.sun_vector(self._begin + t, self.latitude, self.longitude)
        for name, (func, samples) in _sun_inputs(sun_at).items():
            unit = WeatherPort.CHANNELS[name]
            self.add_component(f"{name}_data", Input(func, unit, samples=samples))
            self.add_component(name, Variable(func(0.0), unit))
        self.add_component("G_sun", Variable(0.0, "W/m^2"))
        self.add_component("T_sky", Variable(self.T - 10.0, "K"))
        self.add_component("T_ground", Variable(self.T_ground, "K"))
        channels = {c: self[c] for c in WeatherPort.CHANNELS}
        self.add_port("weather", WeatherPort(self, channels, allow_fanout=True))

    def declare_equations(self):
        v = lambda name: self[name].symbol
        eqs = [v(name) - v(f"{name}_set") for name in (*self._CHOICES, "T_ground")
               if name != "G_diffuse" and name not in self._from_port]
        eqs += [v(name) - v(f"{name}_data") for name in ("sun_x", "sun_y", "sun_z", "G_space")]
        G, up, space = v("G"), v("sun_z"), v("G_space")
        low = 0.05                           # 3 degrees: below, a division by the height is wild
        if "G_diffuse" not in self._from_port:
            k = sp.Min(sp.Max(G / (space * sp.Max(up, low)), 0.22), 0.8)
            share = 0.9511 - 0.1604 * k + 4.388 * k ** 2 - 16.638 * k ** 3 + 12.336 * k ** 4
            eqs.append(v("G_diffuse") - G * share)
        risen = sp.Min(sp.Max(up / _sun._FADE, 0), 1)
        eqs.append(v("G_sun") - risen * sp.Min(
            sp.Max(G - v("G_diffuse"), 0) / sp.Max(up, low), space))
        # as `_sun.sky_temperature`
        T_c = v("T") - 273.15
        x = sp.log(sp.Min(sp.Max(v("RH"), 0.01), 1)) + 17.62 * T_c / (243.12 + T_c)
        n = 10 * v("clouds")
        emissivity = ((0.787 + 0.764 * sp.log((243.12 * x / (17.62 - x) + 273.15) / 273.0))
                      * (1 + 0.0224 * n - 0.0035 * n ** 2 + 0.00028 * n ** 3))
        eqs.append(v("T_sky") - v("T") * sp.Min(sp.Max(emissivity, 0.3), 1) ** 0.25)
        return eqs
