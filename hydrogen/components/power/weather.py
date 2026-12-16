"""Weather at a place, from online services: one component per service."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Annotated

import numpy as np

from ...paramspec import Latitude, Longitude, ParamSpec
from . import _nasa_power as nasa
from . import _open_meteo as om
from ._hourly import HourlyData, named_signals, to_si

__all__ = ["WeatherNASAPower", "WeatherOpenMeteo"]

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


def _hints(table):
    return {**{k: f"{v[-1]} [{v[0]}]" for k, v in table.items()},
            **{k: text for k, (_unit, text) in _SIGNALS.items()}}


class _Weather(HourlyData):
    _catalog_abstract = True
    UI_ICON = "ambient_conditions.svg"
    UI_RIGHT_PORTS = ("*",)
    _NAMES: dict = {}                        # port -> name at the service
    _TABLE: dict = {}                        # name at the service -> (unit, ...)

    def declare_components(self):
        for port, (unit, _text) in _SIGNALS.items():
            self._add_data_output(port, unit, key=self._NAMES[port])
        for name in self._more:
            self._add_data_output(name, self._TABLE[name][0])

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
