"""Logic blocks: decisions taken from the solution while the model runs.

Logic signals are ordinary `RealSignal`s with the values 0 (off) and 1 (on);
an input counts as on above 0.5.  A block that decides keeps its output in a
`DiscreteParameter`: constant during a step, switched exactly at the instant
its condition is met (`hydrogen.events`).

Blocks
------
Deciding   : `Comparator`, `OnOffDelay`, `Latch`, `Sampler`
Algebraic  : `Logic`, `Not`, `Switch`
"""

from __future__ import annotations

import math
from typing import Annotated

from ...model import DiscreteParameter, Parameter
from ...paramspec import ParamSpec
from .control_components import _SPEC_SIGNAL_UNIT, Block


OPERATIONS = ("and", "or", "xor")


class _Deciding(Block):
    """Base: the output ``y`` is the mode ``state``."""

    unit = None

    def _add_state(self, value):
        self.add_component('state', DiscreteParameter(value, self.unit))
        self._add_output('y', init=value, unit=self.unit)

    def declare_equations(self):
        return [self['y'].symbol - self['state'].symbol]

    @property
    def _on(self):
        return self['state'].value > 0.5

    def _set(self, on):
        self['state'].set_value(1.0 if on else 0.0)


def _reached(now, due):
    """Is the time ``due`` reached, up to round-off and the width of an event?"""
    return now >= due - 1e-9 * max(1.0, abs(due))


class Comparator(_Deciding):
    """On while ``u`` is above ``ref``, with a gap against flickering.

    Switches on when ``u > ref + gap/2`` and off when ``u < ref - gap/2``.  A
    thermostat is a comparator with the set temperature as ``u`` and the
    measured one as ``ref``.  Give it a gap whenever its output acts back on
    its input.
    """

    UI_ICON = "comparator.svg"

    def __init__(
        self,
        gap: Annotated[float, ParamSpec("Distance between the levels for on "
                      "and off (>= 0).")] = 0.0,
        y_start: Annotated[bool, ParamSpec("On at the start?  Matters only "
                          "while u starts inside the gap.")] = False,
        unit: Annotated[str, _SPEC_SIGNAL_UNIT] = None,
    ):
        if gap < 0.0:
            raise ValueError("Comparator gap must be >= 0")
        self.gap = gap
        self.y_start = bool(y_start)
        self.unit = unit
        super().__init__()

    def declare_components(self):
        self.add_component('gap', Parameter(self.gap, self.unit))
        self._add_input('u', unit=self.unit)
        self._add_input('ref', unit=self.unit)
        self.add_component('state', DiscreteParameter(float(self.y_start)))
        self._add_output('y', init=float(self.y_start))

    def event_guards(self, read):
        d, half = read(self['u']) - read(self['ref']), 0.5 * self['gap'].value
        return (-half - d,) if self._on else (d - half,)

    def event_update(self, read):
        if self.event_guards(read)[0] > 0.0:
            self._set(not self._on)


class OnOffDelay(_Deciding):
    """``y`` follows ``u`` once ``u`` has kept its new value for a while.

    ``on_delay`` before switching on, ``off_delay`` before switching off; a
    change of ``u`` that ends sooner is ignored.
    """

    UI_ICON = "on_off_delay.svg"

    def __init__(
        self,
        on_delay: Annotated[float, ParamSpec("Time u has to stay on before y "
                           "switches on (>= 0).", unit="s")] = 0.0,
        off_delay: Annotated[float, ParamSpec("Time u has to stay off before y "
                            "switches off (>= 0).", unit="s")] = 0.0,
        y_start: Annotated[bool, ParamSpec("On at the start?")] = False,
    ):
        if on_delay < 0.0 or off_delay < 0.0:
            raise ValueError("OnOffDelay delays must be >= 0")
        self.on_delay = on_delay
        self.off_delay = off_delay
        self.y_start = bool(y_start)
        self._since = None               # when u left the value of y
        super().__init__()

    def declare_components(self):
        self.add_component('on_delay', Parameter(self.on_delay, "s"))
        self.add_component('off_delay', Parameter(self.off_delay, "s"))
        self._add_input('u')
        self._add_state(float(self.y_start))

    def _due(self):
        return self._since + self['off_delay' if self._on else 'on_delay'].value

    def event_reset(self):
        super().event_reset()
        self._since = None

    def event_guards(self, read):
        # the value of u that is followed at present
        on = self._on != (self._since is not None)
        u = read(self['u'])
        return (0.5 - u,) if on else (u - 0.5,)

    def event_next(self, t):
        return None if self._since is None else self._due()

    def event_update(self, read):
        if (read(self['u']) > 0.5) == self._on:
            self._since = None
            return
        if self._since is None:
            self._since = read.time
        if _reached(read.time, self._due()):
            self._since = None
            self._set(not self._on)


class Latch(_Deciding):
    """Memory: ``set`` switches ``y`` on, ``reset`` off (``reset`` wins)."""

    UI_ICON = "latch.svg"

    def __init__(self, y_start: Annotated[bool, ParamSpec("On at the start?")] = False):
        self.y_start = bool(y_start)
        super().__init__()

    def declare_components(self):
        self._add_input('set')
        self._add_input('reset')
        self._add_state(float(self.y_start))

    def event_guards(self, read):
        s, r = read(self['set']) - 0.5, read(self['reset']) - 0.5
        return (r,) if self._on else (min(s, -r),)

    def event_update(self, read):
        if self.event_guards(read)[0] > 0.0:
            self._set(not self._on)


class Sampler(_Deciding):
    """Reads ``u`` every ``period`` and holds it in between.

    In front of other logic it makes a controller that looks only now and
    then, like a real digital one.  Each reading that differs from the last
    one interrupts the time steps.
    """

    UI_ICON = "sampler.svg"

    def __init__(
        self,
        period: Annotated[float, ParamSpec("Time between two readings (> 0).",
                         unit="s")] = 1.0,
        start_time: Annotated[float, ParamSpec("Time of the first reading.",
                             unit="s")] = 0.0,
        y_start: Annotated[float, ParamSpec("Output before the first "
                          "reading.")] = 0.0,
        unit: Annotated[str, _SPEC_SIGNAL_UNIT] = None,
    ):
        if period <= 0.0:
            raise ValueError("Sampler period must be > 0")
        self.period = period
        self.start_time = start_time
        self.y_start = y_start
        self.unit = unit
        self._count = 0                  # readings taken or passed
        super().__init__()

    def declare_components(self):
        self._add_input('u', unit=self.unit)
        self._add_state(self.y_start)

    def event_reset(self):
        super().event_reset()
        self._count = 0

    def event_next(self, t):
        return self.start_time + self._count * self.period

    def event_update(self, read):
        if _reached(read.time, self.event_next(read.time)):
            self._count = 1 + math.floor((read.time - self.start_time) / self.period + 1e-6)
            self['state'].set_value(read(self['u']))


class Logic(Block):
    """``and`` / ``or`` / ``xor`` of two logic signals."""

    UI_ICON = "logic.svg"

    def __init__(self, operation: Annotated[str, ParamSpec(
            "How u1 and u2 are combined.", choices=OPERATIONS, structural=True,
            ui_label=True)] = "and"):
        if operation not in OPERATIONS:
            raise ValueError(f"Logic operation must be one of {OPERATIONS}, "
                             f"got {operation!r}")
        self.operation = operation
        super().__init__()

    def declare_components(self):
        self._add_input('u1')
        self._add_input('u2')
        self._add_output('y')

    def declare_equations(self):
        a, b = self['u1'].symbol, self['u2'].symbol
        both = a * b
        return [self['y'].symbol - {"and": both, "or": a + b - both,
                                    "xor": a + b - 2 * both}[self.operation]]


class Not(Block):
    """On when ``u`` is off."""

    UI_ICON = "not.svg"

    def __init__(self):
        super().__init__()

    def declare_components(self):
        self._add_input('u')
        self._add_output('y', init=1.0)

    def declare_equations(self):
        return [self['y'].symbol - (1 - self['u'].symbol)]


class Switch(Block):
    """``y = u1`` while ``control`` is on, else ``u2``."""

    UI_ICON = "switch.svg"

    def __init__(self, unit: Annotated[str, _SPEC_SIGNAL_UNIT] = None):
        self.unit = unit
        super().__init__()

    def declare_components(self):
        self._add_input('u1', unit=self.unit)
        self._add_input('u2', unit=self.unit)
        self._add_input('control')
        self._add_output('y', unit=self.unit)

    def declare_equations(self):
        c = self['control'].symbol
        return [self['y'].symbol - c * self['u1'].symbol - (1 - c) * self['u2'].symbol]
