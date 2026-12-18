"""Outdoor air as a source and sink of air flows."""

from __future__ import annotations

from typing import Annotated

from ...medium import CoolPropMedium
from ...model import Model, Variable
from ...paramspec import ParamSpec
from ..power.weather import WeatherPort
from ..thermofluid.ports import FluidPort_phm

__all__ = ["OutdoorAir"]


class OutdoorAir(Model):
    """Outdoor air: as much as is drawn, at the pressure and temperature of the weather.

    Air is drawn through ``intake_0``, ... and blown out through ``exhaust_0``, ...  Connect
    ``weather`` to a weather component.  Use it, not a source of fixed pressure, for
    all that is open to the outside near a `Building`: the weather moves the air pressure by
    thousands of pascals, a fan by hundreds.

    The flow direction is fixed: air that comes back through an exhaust is not given the outdoor
    temperature."""

    UI_ICON = "outdoor_air.svg"
    UI_RIGHT_PORTS = tuple(f"intake_{k}" for k in range(8))
    UI_PORT_HINTS = {"weather": "from the port 'weather' of a weather component"}

    def __init__(
        self,
        medium: CoolPropMedium,
        n_intake: Annotated[int, ParamSpec("Ports through which outdoor air is drawn.",
                           unit="1", structural=True)] = 1,
        n_exhaust: Annotated[int, ParamSpec("Ports through which air is blown out.", unit="1",
                            structural=True)] = 0,
    ):
        self.medium = medium
        self.n_intake, self.n_exhaust = int(n_intake), int(n_exhaust)
        if not (0 <= self.n_intake <= 8 and 0 <= self.n_exhaust <= 8
                and self.n_intake + self.n_exhaust):
            raise ValueError("OutdoorAir: n_intake and n_exhaust must be 0 to 8, and not both 0")
        self._h0 = float(medium.eval_h_pT(101325.0, 283.15))
        super().__init__()

    def _names(self):
        return ([f"intake_{k}" for k in range(self.n_intake)]
                + [f"exhaust_{k}" for k in range(self.n_exhaust)])

    def declare_components(self):
        guess = {"T": 283.15, "p": 101325.0}
        channels = {}
        for c, unit in WeatherPort.CHANNELS.items():
            self.add_component(f"{c}_outdoor", Variable(guess.get(c, 0.0), unit))
            channels[c] = self[f"{c}_outdoor"]
        self.add_port("weather", WeatherPort(self, channels, require_connection=True))
        for name in self._names():
            for c, value, unit in (("p", 101325.0, "Pa"), ("h", self._h0, "J/kg"),
                                   ("m_dot", 0.0, "kg/s")):
                self.add_component(f"{c}_{name}", Variable(value, unit))
            self.add_port(name, FluidPort_phm(
                self, channels={c: self[f"{c}_{name}"] for c in ("p", "h", "m_dot")},
                flow_orientation="in", medium=self.medium))

    def declare_equations(self):
        p, T = self["p_outdoor"].symbol, self["T_outdoor"].symbol
        eqs = []
        for name in self._names():
            eqs.append(self[f"p_{name}"].symbol - p)
            if name.startswith("intake"):
                eqs.append(self[f"h_{name}"].symbol - self.medium.h_pT(p, T))
        return eqs
