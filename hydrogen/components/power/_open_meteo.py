"""Hourly data of Open-Meteo's archive: ERA5 (EU, Copernicus) and ECMWF models."""

from __future__ import annotations

from datetime import date, datetime, timezone

import numpy as np

from ._hourly import HourlyData, to_si

_K, _PA, _PART = ("K", 1.0, 273.15), ("Pa", 100.0, 0.0), ("1", 0.01, 0.0)


def _si(unit):
    return unit, 1.0, 0.0


def _layers(name, unit, text):
    return {f"{name}_{a}_to_{b}cm": (*unit, False, f"{text}, {a} to {b} cm deep")
            for a, b in ((0, 7), (7, 28), (28, 100), (100, 255))}


#: name there: (unit here, scale, offset, of the hour before?, description)
SIGNALS = {
    "temperature_2m": (*_K, False, "air temperature 2 m above ground"),
    "relative_humidity_2m": (*_PART, False, "relative humidity 2 m above ground, 0..1"),
    "dew_point_2m": (*_K, False, "dew point 2 m above ground"),
    "wet_bulb_temperature_2m": (*_K, False, "wet bulb temperature 2 m above ground"),
    "apparent_temperature": (*_K, False, "temperature as it feels, with wind, humidity and sun"),
    "pressure_msl": (*_PA, False, "air pressure reduced to sea level"),
    "surface_pressure": (*_PA, False, "air pressure at ground level"),
    "vapour_pressure_deficit": ("Pa", 1000.0, 0.0, False, "vapour pressure deficit"),
    "precipitation": (*_si("mm/h"), True, "rain, showers and melted snow"),
    "rain": (*_si("mm/h"), True, "rain and showers"),
    "snowfall": ("m/h", 0.01, 0.0, True, "height of fresh snow falling per hour"),
    "snow_depth": (*_si("m"), False, "snow on the ground"),
    "cloud_cover": (*_PART, False, "cloud cover, 0..1"),
    "cloud_cover_low": (*_PART, False, "clouds up to 2 km, 0..1"),
    "cloud_cover_mid": (*_PART, False, "clouds from 2 to 6 km, 0..1"),
    "cloud_cover_high": (*_PART, False, "clouds above 6 km, 0..1"),
    "shortwave_radiation": (*_si("W/m^2"), True, "sunlight on level ground, total"),
    "direct_radiation": (*_si("W/m^2"), True, "direct sunlight on level ground"),
    "direct_normal_irradiance": (
        *_si("W/m^2"), True, "direct sunlight on a surface that faces the sun"),
    "diffuse_radiation": (*_si("W/m^2"), True, "light of the sky on level ground"),
    "global_tilted_irradiance": (
        *_si("W/m^2"), True, "sunlight on a surface with the given tilt and azimuth"),
    "terrestrial_radiation": (
        *_si("W/m^2"), True, "sunlight on a level surface above the atmosphere"),
    "sunshine_duration": (*_si("s"), True, "seconds of sunshine per hour"),
    "is_day": (*_si("1"), False, "1 by day, 0 by night"),
    "wind_speed_10m": (*_si("m/s"), False, "wind speed 10 m above ground"),
    "wind_speed_100m": (*_si("m/s"), False, "wind speed 100 m above ground"),
    "wind_direction_10m": (*_si("deg"), False, "direction the wind comes from, 10 m"),
    "wind_direction_100m": (*_si("deg"), False, "direction the wind comes from, 100 m"),
    "wind_gusts_10m": (*_si("m/s"), False, "wind gusts 10 m above ground"),
    "et0_fao_evapotranspiration": (
        *_si("mm/h"), True, "evaporation of a well watered meadow (FAO-56)"),
    "weather_code": (*_si("1"), False, "weather as a WMO code; only valid at full hours"),
    "total_column_integrated_water_vapour": (
        *_si("kg/m^2"), False, "water vapour in the air above"),
    "boundary_layer_height": (*_si("m"), False, "height of the mixed layer of air"),
    **_layers("soil_temperature", _K, "soil temperature"),
    **_layers("soil_moisture", _si("1"), "water in the soil, m^3/m^3"),
}

MODELS = ("best_match", "ecmwf_ifs", "era5_seamless", "era5", "era5_land",
          "era5_ensemble", "cerra")

MODEL_HINT = (
    "Weather model the data comes from.\n"
    "best_match: the best one for the place and time.\n"
    "ecmwf_ifs: 9 km cells, from 2017.\n"
    "era5_seamless: ERA5-Land (11 km) with ERA5 for what it lacks.\n"
    "era5: 25 km cells, the same method from 1940 on: for comparing years.\n"
    "era5_land: 11 km cells, only some of the signals.\n"
    "era5_ensemble: mean of several runs, 55 km cells.\n"
    "cerra: Europe only, 5 km cells, 1985 to 2021.")
ELEVATION_HINT = (
    "Height above sea level that temperature and pressure are corrected to. Empty: from a "
    "terrain map with 90 m cells.")
CELL_HINT = (
    "Which cell of the weather model to take: 'land' (on land, of similar height), 'sea' "
    "or 'nearest'.")

NOTE = (
    "<b>For non-commercial use only.</b> Commercial use of open-meteo.com needs its paid "
    "plan; put your key in the environment variable HYDROGEN_OPEN_METEO_KEY. Name "
    "Open-Meteo.com and Copernicus/ECMWF as the source of results (CC BY 4.0). "
    "<a href='https://open-meteo.com/en/terms'>Terms</a>")


class OpenMeteoData(HourlyData):
    """What the components with data of Open-Meteo share."""

    _catalog_abstract = True
    UI_NOTE = NOTE

    def _grid(self, elevation, model, cell):
        if model not in MODELS:
            raise ValueError(f"model must be one of {', '.join(MODELS)}")
        if cell not in ("land", "sea", "nearest"):
            raise ValueError("cell must be 'land', 'sea' or 'nearest'")
        self.elevation, self.model, self.cell = elevation, model, cell

    def _query(self, year, names, **more):
        today = datetime.now(timezone.utc).date()
        end = min(date(year, 12, 31), date.fromordinal(today.toordinal() - 1))
        if end.year < year:
            raise RuntimeError(f"Open-Meteo: there is no weather of {year} yet")
        if self.elevation is not None:
            more["elevation"] = float(self.elevation)
        if self.model != "best_match":
            more["models"] = self.model
        if self.cell != "land":
            more["cell_selection"] = self.cell
        return "Open-Meteo", "https://archive-api.open-meteo.com/v1/archive", {
            "latitude": self.latitude, "longitude": self.longitude,
            "start_date": f"{year}-01-01", "end_date": end.isoformat(),
            "hourly": ",".join(names), "wind_speed_unit": "ms", "timeformat": "unixtime",
            **more}

    @staticmethod
    def _parse(answer):
        hourly = dict(answer["hourly"])
        times = np.array(hourly.pop("time"), float)
        times, out = to_si(times, {k: np.array(v, float) for k, v in hourly.items()},
                           {k: SIGNALS[k][:3] for k in hourly})
        for name in out:                     # of the hour before: belongs to its middle
            if SIGNALS[name][3]:
                out[name] = np.interp(times, times - 1800.0, out[name])
        return times, out
