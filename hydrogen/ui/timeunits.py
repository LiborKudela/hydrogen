"""Units of time for reading: seconds up to ten minutes, then min, h and days.

Values stay in seconds everywhere; only what a table or a chart shows is
converted.  ``AUTO`` follows the size of the value, a name from ``UNITS`` fixes
the unit."""

from __future__ import annotations

AUTO = "auto"
UNITS = {"s": 1.0, "min": 60.0, "h": 3600.0, "d": 86400.0}
#: largest value [s] still shown in the unit; days beyond these
_UP_TO = (("s", 600.0), ("min", 7200.0), ("h", 3 * 86400.0))


def pick_unit(seconds: float | None, choice: str = AUTO) -> str:
    """The unit to show ``seconds`` in."""
    if choice in UNITS:
        return choice
    size = abs(seconds or 0.0)
    return next((unit for unit, most in _UP_TO if size <= most), "d")


def time_text(seconds: float) -> str:
    """``"35 s"``, ``"12.5 min"``, ``"10.2 h"``."""
    unit = pick_unit(seconds)
    return f"{seconds / UNITS[unit]:.4g} {unit}"
