"""Generic interfaces between a dolfinx block and the rest of the model.

`FEMModel.add_interface` couples a surface of the field model, split into
patches (one per 1-D segment or per counterpart), through ports whose
channels map onto fields:

* **outputs** (the field model computes the port variable, per patch)

  - ``Average(field)``           area-weighted mean of a field (a true
                                 physical average: weighted by facet area);
  - ``Mean(expr)`` / ``Integral(expr)``  mean / integral of any UFL
                                 expression over the patch;
  - ``LocalFlux(field, q)``      a flux law evaluated on the field side:
                                 ``q`` (W/m2, kg/m2/s, ...; positive INTO
                                 the field, like the port flow) enters
                                 ``field``'s equation on every facet as a
                                 Neumann term, and the port flow is its patch
                                 integral ``int q ds``.
                                 ``q`` may use the local field values and
                                 every input channel (``port.<channel>``):
                                 e.g. a Robin condition
                                 ``q = port.h * (port.T - f.T)``.

* **inputs** (the port variable drives the field model, per patch)

  - ``Input()``                  a per-patch value, visible in UFL as
                                 ``port.<channel>`` (a facet coefficient);
  - ``UniformFlux(field)``       a flow (W, kg/s, A, ...) into ``field``,
                                 spread uniformly over the patch;
  - ``Distributed(field, w)``    a flow distributed with weight ``w``.

Expressions are callables bound by argument name like the model hooks:
``lambda f, port, p, x, n, m: ...``.

``port`` selects the port class (e.g. ``ThermalPort_TQ``) or ``"auto"``: the
port then adopts the kind of whatever it is connected to (its channel names
must match).  ``depth`` (2-D planar), ``axisymmetric=True`` (2-D, r = x[0])
or ``cross_section`` (1-D) scale surface measures so port flows and averages
are in physical units.  Convention: planar 2-D and 1-D field equations are
written per unit depth / cross-section; axisymmetric ones include the full
``2*pi*r`` weight (``... * 2*pi*x[0] * dx``).  A model that declares an integration
factor (`FEMModel.declare_integration_factor`) needs none of this: its measures
carry the factor everywhere, here too.
"""

from __future__ import annotations

from ..ports import Port

__all__ = ["Average", "Mean", "Integral", "LocalFlux", "Input", "UniformFlux",
           "Distributed", "InterfacePort"]


class _Channel:
    output = False
    flux = False
    field = None


class Average(_Channel):
    """Patch average of ``field`` (output)."""
    output = True

    def __init__(self, field):
        self.field = field


class Mean(_Channel):
    """Patch mean of a UFL expression (output)."""
    output = True

    def __init__(self, expr):
        self.expr = expr


class Integral(_Channel):
    """Patch integral of a UFL expression (output)."""
    output = True

    def __init__(self, expr):
        self.expr = expr


class LocalFlux(_Channel):
    """Flux law ``q`` evaluated on the field side (output = patch integral)."""
    output = True
    flux = True

    def __init__(self, field, q):
        self.field, self.q = field, q


class Input(_Channel):
    """A per-patch input value, ``port.<channel>`` in expressions."""


class UniformFlux(_Channel):
    """Input flow into ``field``, uniform over the patch."""
    flux = True

    def __init__(self, field):
        self.field = field


class Distributed(_Channel):
    """Input flow into ``field``, distributed with weight ``w`` (expression)."""
    flux = True

    def __init__(self, field, w):
        self.field, self.w = field, w


class InterfacePort(Port):
    """Port of an interface declared with ``port="auto"``: it takes the kind
    (and flow channels) of the port it is connected to."""

    kind = "auto"
    _adopt_kind = True

    def __init__(self, owner, channels, flow_channels=(), **kw):
        self.flow_channels = tuple(flow_channels)
        self.required_channels = tuple(channels)
        super().__init__(owner, channels, **kw)

    def _adopt(self, other):
        missing = set(other.required_channels) - set(self.channels)
        if missing:
            from ..ports import PortChannelMissingError
            raise PortChannelMissingError(
                f"{self._path()}: cannot act as {type(other).__name__} "
                f"(missing channels {sorted(missing)})")
        self.kind = other.kind
        self.flow_channels = tuple(other.flow_channels)
        if getattr(other, "medium", None) is not None:
            self.medium = other.medium
