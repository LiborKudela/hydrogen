"""A building with a sand battery in its room: air loop, heat loss and room temperature."""

from __future__ import annotations

import numpy as np
import pytest

import hydrogen as hd
from hydrogen.components.building.house import Building
from hydrogen.components.control.control_components import Ramp
from hydrogen.components.power.sand_battery import SandBattery
from hydrogen.components.power.weather import WeatherFile
from hydrogen.components.thermofluid.ducts import Fan
from hydrogen.model import Model
from hydrogen.serialization.registry import make_medium
from tests.test_building import values, write_epw
from tests.test_building_ports import SMALL as ROOM, stored

BATTERY = dict(d_sand=0.5, h_sand=0.5, t_insulation=0.1, n_pipes=2, d_pipe=0.05, n_rods=2,
               d_rod=0.04, n_segments=3, mesh_size=0.15, mesh_around=6, sand_k=5.0)
OPENS = 2 * 3600.0


@pytest.fixture(scope="module")
def plant(tmp_path_factory):
    """Hot sand; the fan stands for 2 h, then blows the room's air through it for 2 h."""
    folder = tmp_path_factory.mktemp("battery")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HYDROGEN_LOCAL_RESULTS", str(folder))
        file = write_epw(folder / "cold.epw", T=0.0, wind=2.0, p=98000.0)
        air = make_medium({"fluid": "Air", "tabulated": True})

        class S(Model):
            def declare_components(self):
                self.add_component("w", WeatherFile(file, "2021-01-01 00:00"))
                self.add_component("b", Building(air, n_supply=1, n_extract=1, gain_signal=True,
                                                 **ROOM))
                self.add_component("fan", Fan(air, m_control=True))
                self.add_component("open", Ramp(0.01, 60.0, OPENS))
                self.add_component("battery", SandBattery(air, T_init=473.15, p_init=98000.0,
                                                          ambient_signal=True, **BATTERY))

            def declare_equations(self):
                for a, b in (("w.weather", "b.weather"), ("open.y", "fan.m_set"),
                             ("b.extract_0", "fan.inlet"), ("fan.outlet", "battery.inlet"),
                             ("battery.outlet", "b.supply_0"), ("battery.Q_loss", "b.Q_gain"),
                             ("b.T_room", "battery.T_ambient")):
                    (c, p), (d, q) = a.split("."), b.split(".")
                    self.connect(self[c].ports[p], self[d].ports[q])
                return [self["battery"]["P_heat"].symbol]

        m = S()
        m.instantiate(aditional_modules=air.modules, max_remove_trival_passes=5)
        m.initialise()
        m.run(stop_time=2 * OPENS, dt_start=10.0, dt_max=900.0,
              strategy={"name": "kencarp4", "tol_local": 1e-3, "atol": 1.0})
        yield m


def test_the_fan_decides_when_the_sand_heats_the_air(plant):
    shut = np.asarray(plant.record["time"]) < OPENS
    gas = values(plant, "battery.Q_gas")
    assert np.abs(gas[shut][3:]).max() < 5.0 < 200.0 < gas[-1]
    # a loop: none leaks, but for what expands as the pipes warm up
    leak = np.abs(values(plant, "b.m_leak"))
    assert leak.max() < 0.02 * 0.01 and leak[-1] < 1e-6
    assert values(plant, "b.Q_supply")[-1] == pytest.approx(gas[-1], rel=0.05)


def test_what_the_battery_gives_the_room_gets(plant):
    """The energy balance of the room and of both together."""
    v = lambda name: values(plant, name)
    up, into = stored(plant)
    flows = v("b.Q_supply") + v("battery.Q_loss") - v("b.Q_air")
    assert np.abs(up - into - flows)[1:].max() < 5e-3 * np.abs(flows).max()

    t = np.asarray(plant.record["time"])
    total = lambda q: float(np.sum(0.5 * (q[1:] + q[:-1]) * np.diff(t)))
    lost = v("battery.E_stored")[0] - v("battery.E_stored")[-1]
    assert lost == pytest.approx(total(v("b.Q_supply") + v("battery.Q_loss")
                                       - v("fan.P_el")), rel=0.02)
