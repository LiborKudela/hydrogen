"""Base of the sources that replay hourly data from an online service."""

from __future__ import annotations

import difflib
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import numpy as np

from ...describe import is_describe_only
from ...model import Input
from ..control.control_components import Block


def parse_start(text: str) -> datetime:
    try:
        t = datetime.fromisoformat(str(text).strip())
    except ValueError:
        raise ValueError(f"start {text!r} is not a date like '2020-06-01 04:00'") from None
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


class HourlyData(Block):
    """Signals interpolated linearly between hourly values.

    Data comes by calendar year (UTC), a year as soon as the run needs it.  A
    subclass implements ``_request(year)``, the arguments of
    `hydrogen.online.fetch_json`, and ``_parse(answer)``, giving the times
    [s since 1970] and ``{signal: values}``; it declares its ports with
    ``_add_data_output``.

    ``prepare`` and ``prepared_file`` let the UI download in the background
    while the model is still being edited."""

    _catalog_abstract = True
    #: has a `prepare` that gets data before a run
    _prepares = True

    def _place(self, latitude, longitude, start):
        if not -90.0 <= latitude <= 90.0 or not -180.0 <= longitude <= 180.0:
            raise ValueError("latitude must be within -90..90 and longitude within "
                             "-180..180 degrees")
        self.latitude, self.longitude, self.start = float(latitude), float(longitude), start
        self._begin = parse_start(start)
        self._years: dict = {}               # year -> (times from start, {signal: values})
        self._known = None                   # (from, to, what `_range` gives there)

    def prepared_file(self):
        from ...online import cached_file
        return cached_file(*self._request(self._begin.year))

    def prepare(self, say=lambda text: None):
        """Get the data of the first year, unless it is there."""
        self._load(self._begin.year, say)

    def _load(self, year, say=lambda text: None):
        if year not in self._years:
            request = self._request(year)
            times, values = _answer(type(self), request[0], request[1],
                                    tuple(sorted(request[2].items())), say)
            self._years[year] = times - self._begin.timestamp(), values
        return self._years[year]

    def _range(self, t0, t1):
        """Times and values that cover ``[t0, t1]`` [s from the start]."""
        if self._known and self._known[0] <= t0 and t1 <= self._known[1]:
            return self._known[2]            # (most calls: well inside one year)
        # an hour more: the first value of a year can be some minutes into it
        years = [(self._begin + timedelta(seconds=float(t) + h)).year
                 for t, h in ((t0, -3600.0), (t1, 3600.0))]
        here = [(self._begin + timedelta(seconds=float(t))).year for t in (t0, t1)]
        parts = []
        for year in range(years[0], years[1] + 1):
            try:
                parts.append(self._load(year))
            except RuntimeError:
                if here[0] <= year <= here[1]:
                    raise                    # (the hour beyond may be missing)
        if len(parts) == 1:
            begin, end = ((datetime(years[0] + k, 1, 1, tzinfo=timezone.utc)
                           - self._begin).total_seconds() for k in (0, 1))
            self._known = begin + 3600.0, end - 3601.0, parts
        return parts

    def _series(self, name, t0, t1):
        parts = self._range(t0, t1)
        if len(parts) == 1:
            return parts[0][0], parts[0][1][name]
        return (np.concatenate([p[0] for p in parts]),
                np.concatenate([p[1][name] for p in parts]))

    def value(self, name, t):
        if is_describe_only():
            return 0.0
        t = float(t)
        times, values = self._series(name, t, t)
        if not times[0] - 3600.0 <= t <= times[-1] + 3600.0:
            raise RuntimeError(
                f"{type(self).__name__}: there is no data for "
                f"{self._begin + timedelta(seconds=t):%Y-%m-%d %H:%M} UTC")
        value = float(np.interp(t, times, values))
        return value % 360.0 if _is_direction(name) else value

    def _add_data_output(self, name, unit, scale=None, key=None):
        """Signal port ``name`` with the data called ``key`` (the same name if
        not given), times the parameter called ``scale``."""
        key = key or name

        def samples(t0, t1):
            times, values = self._series(key, t0, t1)
            i, j = np.searchsorted(times, t0, "right"), np.searchsorted(times, t1, "left")
            values = values[i:j]
            return times[i:j], values % 360.0 if _is_direction(key) else values

        self.add_component(f"{name}_data", Input(
            lambda t: self.value(key, t), unit if scale is None else "1", samples=samples))
        factor = 1.0 if scale is None else self[scale].value
        self._add_output(name, init=factor * self.value(key, 0.0), unit=unit)
        self._outputs = [*getattr(self, "_outputs", ()), (name, scale)]

    def declare_equations(self):
        return [self[name].symbol - self[f"{name}_data"].symbol
                * (1 if scale is None else self[scale].symbol)
                for name, scale in self._outputs]


def named_signals(text, table, service) -> list[str]:
    """The names in a comma-separated ``text``, all of them keys of ``table``."""
    names = list(dict.fromkeys(n.strip() for n in (text or "").split(",") if n.strip()))
    for name in names:
        if name not in table:
            near = difflib.get_close_matches(name, table, 3, 0.5)
            raise ValueError(f"{service} has no signal {name!r}"
                             + (f"; did you mean {', '.join(near)}?" if near else ""))
    return names


def _is_direction(name) -> bool:
    return "direction" in name or name.startswith("WD")


def to_si(times, columns, units) -> tuple:
    """``(times, {name: values})`` in the units of ``units`` ({name: (unit, scale,
    offset)}); nan where a value is missing.  Gaps are bridged, but the data
    ends where the first signal does: some come later than others."""
    out, end = {}, len(times)
    for name, v in columns.items():
        there = np.isfinite(v)
        if not there.any():
            raise RuntimeError(f"there is no {name} for this place and year (yet)")
        end = min(end, int(np.flatnonzero(there)[-1]) + 1)
        unit, scale, offset = units[name]
        v = scale * np.interp(times, times[there], v[there]) + offset
        if _is_direction(name):              # 359 -> 1 is 2 degrees, not 358 back
            v = np.unwrap(v, period=360.0)
        out[name] = v
    return times[:end], {k: v[:end] for k, v in out.items()}


@lru_cache(maxsize=32)
def _answer(cls, service, url, params, say):
    from ...online import fetch_json
    answer = fetch_json(service, url, dict(params), say)
    try:
        times, values = cls._parse(answer)
    except RuntimeError as exc:
        raise RuntimeError(f"{service}: {exc}") from None
    return np.asarray(times, float), {k: np.asarray(v, float) for k, v in values.items()}
