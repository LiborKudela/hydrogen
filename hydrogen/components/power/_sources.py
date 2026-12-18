"""Where the weather comes from: one source per service, chosen per group of signals.

A source gives, for a place and a calendar year (UTC), hourly values of the channels of the
groups it has, in SI units: ``load(weather, group, year, say) -> (times, {channel: values})``,
times in s since 1970.  ``weather`` is the `Weather` component, for the place and the options
of the source.  Sources that download say what they ask for in ``requests``, so that the UI can
fetch it before a run.

More sources: subclass `Source` and pass an instance to `register`.  (A selector in the UI
shows the sources registered when `hydrogen.components.power.weather` is imported.)"""

from __future__ import annotations

from datetime import date, datetime, timezone
from functools import lru_cache

import numpy as np

from . import _nasa_power as nasa
from . import _open_meteo as om
from ._hourly import to_si

#: channel: (unit, meaning)
CHANNELS = {
    "G": ("W/m^2", "sunlight on level ground, total"),
    "G_diffuse": ("W/m^2", "part of G that comes from the sky, not straight from the sun"),
    "G_beam": ("W/m^2", "direct sunlight on a surface that faces the sun"),
    "T": ("K", "air temperature 2 m above ground"),
    "RH": ("1", "relative humidity, 0..1"),
    "p": ("Pa", "air pressure at ground level"),
    "wind": ("m/s", "wind speed 10 m above ground"),
    "long_wave": ("W/m^2", "heat radiation of the sky on level ground"),
    "clouds": ("1", "cloud cover, 0..1"),
    "rain": ("mm/h", "rain and melted snow"),
    "snowfall": ("mm/h", "snow falling, as water"),
    "snow_depth": ("m", "snow on the ground"),
    "albedo": ("1", "share of the sunlight that the ground reflects"),
}

#: group: (channels, what it is called in the UI); a group comes from one source as a whole
GROUPS = {
    "sunlight": ("G", "G_diffuse", "G_beam"),
    "temperature": ("T",),
    "humidity": ("RH",),
    "pressure": ("p",),
    "wind": ("wind",),
    "sky": ("long_wave", "clouds"),          # a source may have only one of the two
    "precipitation": ("rain", "snowfall", "snow_depth"),
    "albedo": ("albedo",),
}

SOURCES: dict[str, "Source"] = {}


def register(source: "Source") -> "Source":
    SOURCES[source.name] = source
    return source


def offering(group) -> tuple:
    """Names of the sources that have ``group``."""
    return tuple(name for name, s in SOURCES.items() if group in s.groups)


class Source:
    """One service.  ``groups``: {group: {channel: its name at the service}}."""

    name = ""
    #: licence and credit, shown in the UI
    note = ""
    groups: dict = {}

    def requests(self, weather, group, year) -> list:
        """``[(service, url, params, parse)]`` that ``load`` downloads; ``parse(answer)`` gives
        ``(times, {name at the service: values})``."""
        return []

    def load(self, weather, group, year, say=lambda text: None):
        parts = [_fetch(parse, service, url, tuple(sorted(params.items())), say)
                 for service, url, params, parse in self.requests(weather, group, year)]
        times, values = parts[0][0], {}
        for t, v in parts:
            values |= {k: np.interp(times, t, x) for k, x in v.items()}
        names = self.groups[group]
        return times, {channel: values[key] for channel, key in names.items() if key in values}


@lru_cache(maxsize=64)
def _fetch(parse, service, url, params, say):
    from ...online import fetch_json
    answer = fetch_json(service, url, dict(params), say)
    try:
        times, values = parse(answer)
    except RuntimeError as exc:
        raise RuntimeError(f"{service}: {exc}") from None
    return np.asarray(times, float), {k: np.asarray(v, float) for k, v in values.items()}


def _until_yesterday(service, year):
    today = datetime.now(timezone.utc).date()
    end = min(date(year, 12, 31), date.fromordinal(today.toordinal() - 1))
    if end.year < year:
        raise RuntimeError(f"{service}: there is no weather of {year} yet")
    return end


# -- NASA POWER ---------------------------------------------------------------------- #
def _nasa_parse(answer):
    from .weather import WeatherNASAPower
    return WeatherNASAPower._parse(answer)


class NASAPower(Source):
    name = "NASA POWER"
    note = ("NASA POWER: free for any use; name NASA Langley Research Center's POWER project "
            "as the source.")
    groups = {
        "sunlight": {"G": "ALLSKY_SFC_SW_DWN", "G_diffuse": "ALLSKY_SFC_SW_DIFF",
                     "G_beam": "ALLSKY_SFC_SW_DNI"},
        "temperature": {"T": "T2M"},
        "humidity": {"RH": "RH2M"},
        "pressure": {"p": "PS"},
        "wind": {"wind": "WS10M"},
        "sky": {"long_wave": "ALLSKY_SFC_LW_DWN", "clouds": "CLOUD_AMT"},
        "precipitation": {"rain": "PRECTOTCORR", "snowfall": "PRECSNO", "snow_depth": "SNODP"},
        "albedo": {"albedo": "ALLSKY_SRF_ALB"},
    }

    def requests(self, weather, group, year):
        end = _until_yesterday("NASA POWER", year)
        return [("NASA POWER", "https://power.larc.nasa.gov/api/temporal/hourly/point", {
            "latitude": weather.latitude, "longitude": weather.longitude,
            "start": f"{year}0101", "end": f"{end:%Y%m%d}",
            "parameters": ",".join(self.groups[group].values()), "community": "RE",
            "format": "JSON", "time-standard": "UTC"}, _nasa_parse)]

    def load(self, weather, group, year, say=lambda text: None):
        times, values = super().load(weather, group, year, say)
        if "albedo" in values:               # (none at night: bridged; keep it sane)
            values["albedo"] = np.clip(values["albedo"], 0.0, 1.0)
        return times, values


# -- Open-Meteo ---------------------------------------------------------------------- #
class OpenMeteo(Source):
    name = "Open-Meteo"
    note = ("Open-Meteo: free for non-commercial use only; commercial use needs its paid "
            "plan. Name Open-Meteo.com and Copernicus/ECMWF as the source (CC BY 4.0).")
    groups = {
        "sunlight": {"G": "shortwave_radiation", "G_diffuse": "diffuse_radiation",
                     "G_beam": "direct_normal_irradiance"},
        "temperature": {"T": "temperature_2m"},
        "humidity": {"RH": "relative_humidity_2m"},
        "pressure": {"p": "surface_pressure"},
        "wind": {"wind": "wind_speed_10m"},
        "sky": {"clouds": "cloud_cover"},
        "precipitation": {"rain": "precipitation", "snowfall": "snowfall",
                          "snow_depth": "snow_depth"},
    }

    def requests(self, weather, group, year):
        end = _until_yesterday("Open-Meteo", year)
        more = {}
        if weather.elevation is not None:
            more["elevation"] = float(weather.elevation)
        if weather.open_meteo_model != "best_match":
            more["models"] = weather.open_meteo_model
        if weather.open_meteo_cell != "land":
            more["cell_selection"] = weather.open_meteo_cell
        return [("Open-Meteo", "https://archive-api.open-meteo.com/v1/archive", {
            "latitude": weather.latitude, "longitude": weather.longitude,
            "start_date": f"{year}-01-01", "end_date": end.isoformat(),
            "hourly": ",".join(self.groups[group].values()), "wind_speed_unit": "ms",
            "timeformat": "unixtime", **more}, om.OpenMeteoData._parse)]

    def load(self, weather, group, year, say=lambda text: None):
        times, values = super().load(weather, group, year, say)
        if "snowfall" in values:             # m/h of fresh snow -> mm/h of water (7 cm: 1 cm)
            values["snowfall"] = values["snowfall"] * 1000.0 / 7.0
        return times, values


# -- PVGIS --------------------------------------------------------------------------- #
PVGIS_DATABASES = ("automatic", "PVGIS-SARAH3", "PVGIS-ERA5")
PVGIS_URL = "https://re.jrc.ec.europa.eu/api/v5_3/"


def _pvgis_parse(answer):
    rows = answer["outputs"]["hourly"]
    times = np.array([datetime.strptime(r["time"], "%Y%m%d:%H%M").replace(
        tzinfo=timezone.utc).timestamp() for r in rows])
    column = lambda key, add=0.0: np.array([float(r[key]) for r in rows]) + add
    return times, {"Gb(i)": column("Gb(i)"), "Gd(i)": column("Gd(i)"),
                   "T2m": column("T2m", 273.15), "WS10m": column("WS10m")}


def _pvgis_beam(answer):
    times, values = _pvgis_parse(answer)
    return times, {"DNI": values["Gb(i)"]}


class PVGIS(Source):
    name = "PVGIS"
    note = ("PVGIS (c) European Union: free for any use; name it as the source. Satellite "
            "sunlight (SARAH-3) for Europe, 2005 to 2023.")
    groups = {
        "sunlight": {"G": "G", "G_diffuse": "Gd(i)", "G_beam": "DNI"},
        "temperature": {"T": "T2m"},
        "wind": {"wind": "WS10m"},
    }

    def _query(self, weather, year, **more):
        q = {"lat": weather.latitude, "lon": weather.longitude, "startyear": year,
             "endyear": year, "usehorizon": 0, "components": 1, "outputformat": "json", **more}
        if weather.pvgis_database != "automatic":
            q["raddatabase"] = weather.pvgis_database
        return q

    def requests(self, weather, group, year):
        # on level ground, and facing the sun (two axes): the direct light itself.  No shade
        # of hills here: the weather adds it to all sources alike.
        level = ("PVGIS", PVGIS_URL + "seriescalc",
                 self._query(weather, year, angle=0, aspect=0), _pvgis_parse)
        if group != "sunlight":
            return [level]
        return [level, ("PVGIS", PVGIS_URL + "seriescalc",
                        self._query(weather, year, trackingtype=2), _pvgis_beam)]

    def load(self, weather, group, year, say=lambda text: None):
        if group == "sunlight":
            parts = [_fetch(parse, s, url, tuple(sorted(q.items())), say)
                     for s, url, q, parse in self.requests(weather, group, year)]
            (times, level), (t2, beam) = parts
            return times, {"G": level["Gb(i)"] + level["Gd(i)"], "G_diffuse": level["Gd(i)"],
                           "G_beam": np.interp(times, t2, beam["DNI"])}
        return super().load(weather, group, year, say)


def horizon_request(latitude, longitude):
    return ("PVGIS", PVGIS_URL + "printhorizon",
            {"lat": latitude, "lon": longitude, "outputformat": "json"})


def _horizon_parse(answer):
    rows = answer["outputs"]["horizon_profile"]
    return (np.array([float(r["A"]) for r in rows]),
            {"height": np.array([float(r["H_hor"]) for r in rows])})


def terrain_horizon(latitude, longitude, say=lambda text: None):
    """``(azimuths, heights)`` [deg] of the hills around, from PVGIS's terrain map (90 m):
    azimuth 0 south, -90 east, as PVGIS."""
    service, url, params = horizon_request(latitude, longitude)
    a, v = _fetch(_horizon_parse, service, url, tuple(sorted(params.items())), say)
    return a, v["height"]


# -- EPW file ------------------------------------------------------------------------ #
class EPWFile(Source):
    name = "EPW file"
    note = "EPW file: the terms are those of whoever made the file."
    groups = {
        "sunlight": {"G": "G", "G_diffuse": "G_diffuse", "G_beam": "G_beam"},
        "temperature": {"T": "T"},
        "humidity": {"RH": "RH"},
        "pressure": {"p": "p"},
        "wind": {"wind": "wind"},
        "sky": {"long_wave": "long_wave", "clouds": "clouds"},
        "precipitation": {"rain": "rain"},
    }

    def load(self, weather, group, year, say=lambda text: None):
        from .weather import _epw_year, read_epw
        if not weather.epw_file:
            raise ValueError("Weather: no EPW file given")
        epw = read_epw(weather.epw_file)
        times, values = _epw_year(epw, year)
        times = times - 3600.0 * epw["time_zone"]       # its standard time -> UTC
        out = {c: values[k] for c, k in self.groups[group].items() if k in values}
        if group == "precipitation":
            out |= {"snowfall": np.zeros_like(times), "snow_depth": np.zeros_like(times)}
        return times, out


for _source in (NASAPower(), PVGIS(), OpenMeteo(), EPWFile()):
    register(_source)
