"""Where the sun stands, and what can be derived from hourly weather."""

from __future__ import annotations

import numpy as np

SIGMA = 5.670374419e-8
#: sunlight above the atmosphere at the mean distance of the sun [W/m^2]
SOLAR_CONSTANT = 1361.0
#: over this sine of the sun's height the direct light fades in: hourly means would
#: otherwise shine from a sun that has not risen
_FADE = np.sin(np.radians(2.0))
YEAR = 365.2425 * 86400.0


def sun_vector(t, latitude, longitude):
    """Unit vector to the sun, ``(east, north, up)``, at ``t`` [s since 1970, UTC],
    and the sunlight above the atmosphere [W/m^2].  ``t`` may be an array.

    Low-precision formulas of the Astronomical Almanac (0.01 degrees until 2050).
    Refraction, at most half a degree at the horizon, is neglected."""
    n = np.asarray(t, float) / 86400.0 + 2440587.5 - 2451545.0       # days from J2000
    g = np.radians(357.528 + 0.9856003 * n)
    lon = np.radians(280.460 + 0.9856474 * n + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    tilt = np.radians(23.439 - 4e-7 * n)
    right_ascension = np.arctan2(np.cos(tilt) * np.sin(lon), np.cos(lon))
    declination = np.arcsin(np.sin(tilt) * np.sin(lon))
    sidereal = np.radians((18.697374558 + 24.06570982441908 * n) * 15.0 + longitude)
    hour = sidereal - right_ascension
    phi = np.radians(latitude)
    east = -np.cos(declination) * np.sin(hour)
    north = (np.sin(declination) * np.cos(phi)
             - np.cos(declination) * np.cos(hour) * np.sin(phi))
    up = np.sin(declination) * np.sin(phi) + np.cos(declination) * np.cos(hour) * np.cos(phi)
    distance = 1.00014 - 0.01671 * np.cos(g) - 0.00014 * np.cos(2 * g)
    return east, north, up, SOLAR_CONSTANT / distance ** 2


def risen(up):
    """0 while the sun is down, 1 from 2 degrees above the horizon."""
    return np.clip(np.asarray(up) / _FADE, 0.0, 1.0)


def sky_temperature(T, RH, clouds):
    """Temperature of a black sky that radiates like the real one [K], from air
    temperature [K], humidity and cloud cover [0..1]: Clark and Allen's clear sky with Walton's
    clouds, as in EnergyPlus."""
    T_c = np.asarray(T) - 273.15
    x = np.log(np.clip(RH, 0.01, 1.0)) + 17.62 * T_c / (243.12 + T_c)
    dew = 243.12 * x / (17.62 - x) + 273.15
    n = 10.0 * np.clip(clouds, 0.0, 1.0)
    emissivity = ((0.787 + 0.764 * np.log(dew / 273.0))
                  * (1 + 0.0224 * n - 0.0035 * n ** 2 + 0.00028 * n ** 3))
    return np.asarray(T) * np.clip(emissivity, 0.3, 1.0) ** 0.25


def ground_temperature(t, T, latitude):
    """Temperature of the ground at the depth to which the year reaches (about 2.5 m)
    [K] at the times ``t`` [s since 1970] of hourly air temperatures ``T``.

    The yearly wave of the air, fitted, is there 1/e as high and 58 days late.  With less than
    300 days of data the coldest day is taken to be 20 January (south: 22 July), and the height of
    the wave is drawn towards 10 K."""
    t, T = np.asarray(t, float), np.asarray(T, float)
    a = 2 * np.pi * t / YEAR
    if t[-1] - t[0] > 300 * 86400.0:
        (mean, c, s), *_ = np.linalg.lstsq(
            np.column_stack([np.ones_like(a), np.cos(a), np.sin(a)]), T, rcond=None)
    else:
        coldest = 2 * np.pi * (20.0 if latitude >= 0 else 202.5) / 365.2425
        wave = -np.cos(a - coldest)
        weight = np.sqrt(60 * 24.0)          # the assumed height counts like 60 days
        A = np.vstack([np.column_stack([np.ones_like(a), wave]), [0.0, weight]])
        (mean, height), *_ = np.linalg.lstsq(A, np.append(T, weight * 10.0), rcond=None)
        c, s = -height * np.cos(coldest), -height * np.sin(coldest)
    # depth where the wave is 1/e as high and 1 rad late: sqrt(a * year / pi), a = 6.4e-7 m^2/s
    return mean + np.exp(-1.0) * (c * np.cos(a - 1.0) + s * np.sin(a - 1.0))
