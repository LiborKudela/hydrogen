"""Air ports, heat ports and signals of the building, the fan and weather from signals."""

from __future__ import annotations

import numpy as np
import pytest

import hydrogen as hd
from hydrogen.components.building.air import OutdoorAir
from hydrogen.components.building.house import Building
from hydrogen.components.control.control_components import PID, Constant, Ramp
from hydrogen.components.power import _sun
from hydrogen.components.power.weather import WeatherFile, WeatherFromSignals
from hydrogen.components.thermofluid.ducts import Fan, Merger
from hydrogen.components.thermofluid.assemblies import ThreeWayValve, Valve
from hydrogen.components.thermofluid.flow import (MassSource, PressureOutlet, PressureSource,
                                                  PressureVessel, Splitter, StraightPipe)
from hydrogen.components.thermofluid.sensors import TemperatureSensor
from hydrogen.components.thermofluid.walls import FixedHeatFlow, ThermalConductor
from hydrogen.model import Model
from hydrogen.serialization.registry import make_medium
from tests.test_building import _sunny, values, write_epw

#: 98 kPa, as in Brno: far from the 101325 Pa of the other components
P_OUT = 98000.0
SMALL = dict(length=8.0, width=6.0, storeys=1, gains=0.0, T_heat=None, inner_walls=0.0)


@pytest.fixture(scope="module")
def air():
    return make_medium({"fluid": "Air", "tabulated": True})


@pytest.fixture(scope="module")
def cold(tmp_path_factory):
    return write_epw(tmp_path_factory.mktemp("epw") / "cold.epw", T=0.0, wind=2.0, p=P_OUT)


def run(file, parts, wires, hours, start="2021-01-01 00:00", tol=1e-3, dt_max=3600.0):
    class S(Model):
        def declare_components(self):
            if file:
                self.add_component("w", WeatherFile(file, start))
            for name, make in parts.items():
                self.add_component(name, make())

        def declare_equations(self):
            for a, b in wires:
                (c, p), (d, q) = a.split("."), b.split(".")
                self.connect(self[c].ports[p], self[d].ports[q])
            return []

    m = S()
    m.instantiate(aditional_modules=modules(m))
    m.initialise()
    m.run(stop_time=3600.0 * hours, dt_start=10.0, dt_max=dt_max,
          strategy={"name": "tr_bdf2", "tol_local": tol})
    return m


def modules(m):
    """The functions of the medium, if a part has one."""
    return next((c.medium.modules for c in m.components.values()
                 if getattr(c, "medium", None) is not None), [])


def last(m, name):
    return values(m, name)[-1]


def stored(m, name="b"):
    """d/dt of the heat in the building, and the heat that enters through the envelope [W]."""
    b = m[name]
    s = lambda x: values(m, f"{name}.{x}")
    up = b["C_air"].value * s("der_T_room")
    for n, part in b._surfaces.items():
        for i, C in enumerate(part["C"]):
            up = up + part["area"] * C * s(f"{n}.der_T_{i + 1}")
    into = 0.0
    for n, part in b._surfaces.items():
        if part["K"][0] == 0:
            continue
        first = s(f"{n}.T_1") if part["C"] else s(f"{n}.T_inside")
        outer = s(f"{n}.T_outside") if "normal" in part else s("T_ground")
        into = into + part["area"] * part["K"][0] * (outer - first)
    return up, into


# ------------------------------------------------------------------ air ports
def test_warm_air_is_supplied_and_the_surplus_leaks_out(cold, air):
    parts = {"b": lambda: Building(air, n_supply=1, n50=3.0, **SMALL),
             "s": lambda: MassSource(air, m_flow=0.05, T_source=313.15)}
    m = run(cold, parts, [("w.weather", "b.weather"), ("s.outlet", "b.supply_0")], 48)
    T, dp = last(m, "b.T_room"), last(m, "b.dp_room")
    assert last(m, "b.m_leak") == pytest.approx(0.05, rel=1e-6) and dp > 0
    # the pressure that the blower door says
    rho = P_OUT / 287.05 / 273.15
    want = 50.0 * (0.05 / rho / (3.0 * 8 * 6 * 2.7 / 3600.0)) ** (1 / 0.65)
    assert dp == pytest.approx(want, rel=0.01)
    assert last(m, "b.p_room") == pytest.approx(P_OUT + dp)
    assert last(m, "b.Q_supply") == pytest.approx(0.05 * 1006.0 * (313.15 - T), rel=0.01)
    up, into = stored(m)
    flows = values(m, "b.Q_supply") - values(m, "b.Q_air")
    assert np.abs(up - into - flows)[1:].max() < 2e-3 * np.abs(flows).max()


def test_air_drawn_out_is_replaced_by_outdoor_air_through_leaks(cold, air):
    parts = {"b": lambda: Building(air, n_extract=1, ventilation=0.0, infiltration="constant",
                                   air_change=0.0, **SMALL),
             "fan": lambda: Fan(air, m_flow=0.04), "o": lambda: OutdoorAir(air, 0, 1)}
    m = run(cold, parts, [("w.weather", "b.weather"), ("w.weather", "o.weather"),
                          ("b.extract_0", "fan.inlet"), ("fan.outlet", "o.exhaust_0")], 12)
    T = last(m, "b.T_room")
    assert last(m, "b.dp_room") < 0 and last(m, "b.Q_supply") == 0.0
    assert last(m, "b.Q_air") == pytest.approx(0.04 * 1006.0 * (T - 273.15), rel=0.01)
    # the fan works against just the pressure in the room
    work = -last(m, "b.dp_room") / (last(m, "b.p_room") / 287.05 / T) / 0.5
    assert last(m, "fan.P_el") == pytest.approx(0.04 * work, rel=0.01)


def test_a_room_loop_changes_nothing_but_the_fans_heat(cold, air):
    """Room to fan to room: no air through the leaks, and the fan's power warms the room."""
    parts = {"b": lambda: Building(air, n_supply=1, n_extract=1, **SMALL),
             "fan": lambda: Fan(air, m_flow=0.1)}
    wires = [("w.weather", "b.weather"), ("b.extract_0", "fan.inlet"),
             ("fan.outlet", "b.supply_0")]
    m = run(cold, parts, wires, 24)
    alone = run(cold, {"b": lambda: Building(**SMALL)}, wires[:1], 24)
    assert np.abs(values(m, "b.m_leak")).max() < 1e-6
    assert last(m, "b.T_room") == pytest.approx(last(alone, "b.T_room"), abs=0.01)
    # no flow at all is fine, too
    parts["fan"] = lambda: Fan(air, m_flow=0.0, m_control=True)
    parts["zero"] = lambda: Constant(0.0)
    still = run(cold, parts, [*wires, ("zero.y", "fan.m_set")], 24)
    assert last(still, "b.T_room") == pytest.approx(last(alone, "b.T_room"), abs=0.01)


def test_fresh_air_costs_what_ventilation_costs(cold, air):
    """The same air change, once by the number `ventilation`, once by ports and a fan."""
    house = SMALL | dict(T_heat=293.15, infiltration="constant", air_change=0.0)
    flow = 0.5 * 8 * 6 * 2.7 / 3600.0 * P_OUT / 287.05 / 273.15
    parts = {"b": lambda: Building(air, n_supply=1, n_extract=1, ventilation=0.0, **house),
             "o": lambda: OutdoorAir(air, 1, 1), "f1": lambda: Fan(air, m_flow=flow),
             "f2": lambda: Fan(air, m_flow=flow)}
    m = run(cold, parts, [("w.weather", "b.weather"), ("w.weather", "o.weather"),
                          ("o.intake_0", "f1.inlet"), ("f1.outlet", "b.supply_0"),
                          ("b.extract_0", "f2.inlet"), ("f2.outlet", "o.exhaust_0")], 48)
    number = run(cold, {"b": lambda: Building(ventilation=0.5, **house)},
                 [("w.weather", "b.weather")], 48)
    assert last(m, "b.Q_heat") == pytest.approx(last(number, "b.Q_heat"), rel=0.01)


def test_streams_merge(cold, air):
    parts = {"b": lambda: Building(air, n_supply=1, n50=3.0, **SMALL), "j": lambda: Merger(air),
             "a": lambda: MassSource(air, m_flow=0.03, T_source=300.0),
             "c": lambda: MassSource(air, m_flow=0.01, T_source=500.0)}
    wires = [("w.weather", "b.weather"), ("a.outlet", "j.inlet_0"), ("c.outlet", "j.inlet_1"),
             ("j.outlet", "b.supply_0")]
    m = run(cold, parts, wires, 1)
    h = lambda T: air.eval_h_pT(P_OUT, T)
    assert last(m, "j.h_outlet") == pytest.approx(0.75 * h(300.0) + 0.25 * h(500.0), rel=1e-4)
    assert last(m, "b.m_leak") == pytest.approx(0.04)
    parts["c"] = lambda: MassSource(air, m_flow=0.0, T_source=500.0)
    assert last(run(cold, parts, wires, 1), "j.h_outlet") == pytest.approx(h(300.0), abs=50.0)


def test_three_way_valve_mixes_to_a_set_temperature(air):
    """Equal pressures at both inlets: the opening is the share of the hot stream.  Then a PID
    moves it until the mixture has the temperature asked for, also when one way has to shut."""
    def mix(wanted, hours, **pid):
        parts = {"hot": lambda: PressureSource(air, P_OUT + 200.0, 500.0, A=0.1),
                 "cold": lambda: PressureSource(air, P_OUT + 200.0, 300.0, A=0.1),
                 "v": lambda: ThreeWayValve(air, Kv=300.0, D=0.1, p_init=P_OUT),
                 "s": lambda: TemperatureSensor(air),
                 "end": lambda: PressureOutlet(air, p_ambient=P_OUT),
                 "T": lambda: Constant(wanted, unit="K"), "pid": lambda: PID(**pid)}
        return run(None, parts,
                   [("hot.outlet", "v.inlet_a"), ("cold.outlet", "v.inlet_b"),
                    ("v.outlet", "s.inlet"), ("s.outlet", "end.inlet"), ("T.y", "pid.reference"),
                    ("s.y", "pid.feedback"), ("pid.y", "v.opening")], hours)

    h = lambda T: air.eval_h_pT(P_OUT, T)
    for opening in (0.0, 0.3, 1.0):
        m = mix(300.0, 0.1, kp=0.0, ki=0.0, y_start=opening)         # stays there
        a, b = last(m, "v.valve_a.m_dot_in"), last(m, "v.valve_b.m_dot_in")
        kv = lambda x, rho: x * 300.0 / 36000.0 * np.sqrt(rho * 200.0)
        rho = [air.eval_rho_ph(P_OUT + 100.0, h(T)) for T in (500.0, 300.0)]
        assert a == pytest.approx(kv(opening, rho[0]), rel=0.02, abs=1e-6)
        assert b == pytest.approx(kv(1.0 - opening, rho[1]), rel=0.02, abs=1e-6)
        assert h(last(m, "s.y")) == pytest.approx(
            (a * h(500.0) + b * h(300.0)) / (a + b), rel=1e-3)

    for wanted, got in ((330.0, 330.0), (290.0, 300.0), (600.0, 500.0)):
        m = mix(wanted, 3, kp=0.002, ki=1e-4, limited=True, Ni=50.0)
        assert last(m, "s.y") == pytest.approx(got, abs=0.6)


# ------------------------------------------------------------------ coupled with 1-D systems
# Shut for 6 h, then open for 6 h: both states, and the change, in one run.
OPENS = 6 * 3600.0


def balance(m, *into):
    """The building's energy balance at every step, relative to the largest flow."""
    up, given = stored(m)
    flows = sum(values(m, f"b.{name}") * sign for name, sign in into)
    return np.abs(up - given - flows)[1:].max() / np.abs(flows).max()


def test_coupled_with_a_pipe_network(cold, air):
    """Outdoor air blown in through two ducts of different lengths, shut and open."""
    duct = lambda L: lambda: StraightPipe(air, D=0.12, L=L, epsilon=1e-5, z_in=0.0, z_out=0.0,
                                          n_segments=4)
    parts = {"b": lambda: Building(air, n_supply=2, n50=3.0, **SMALL), "split": lambda: Splitter(air, K=2),
             "o": lambda: OutdoorAir(air, 1, 0), "open": lambda: Ramp(0.05, 60.0, OPENS),
             "fan": lambda: Fan(air, m_control=True), "short": duct(4.0), "long": duct(16.0)}
    wires = [("w.weather", "b.weather"), ("w.weather", "o.weather"), ("o.intake_0", "fan.inlet"),
             ("open.y", "fan.m_set"), ("fan.outlet", "split.inlet"),
             ("split.outlet_0", "short.inlet"), ("split.outlet_1", "long.inlet"),
             ("short.outlet", "b.supply_0"), ("long.outlet", "b.supply_1")]
    m = run(cold, parts, wires, 12, dt_max=900.0)
    t = np.asarray(m.record["time"])
    flows = [values(m, f"b.m_dot_supply_{k}") for k in (0, 1)]
    shut = t < OPENS
    assert np.abs(flows)[:, shut].max() < 1e-6
    assert np.abs(values(m, "b.dp_room")[shut]).max() < 1e-3
    assert flows[0][-1] + flows[1][-1] == pytest.approx(0.05, rel=1e-4)
    assert 1.5 < flows[0][-1] / flows[1][-1] < 2.5       # dp ~ L m^1.75 and the end losses
    assert balance(m, ("Q_supply", 1), ("Q_air", -1)) < 5e-3


def test_coupled_with_a_tank(cold, air):
    """A vessel of compressed gas stands in the room; filling it warms the gas, then the room."""
    hydrogen = make_medium({"fluid": "Hydrogen", "tabulated": True})
    parts = {"b": lambda: Building(n_heat=1, **SMALL),
             "s": lambda: PressureSource(hydrogen, p_source=10e5, T_source=293.15, A=1e-3),
             "valve": lambda: Valve(hydrogen, D=0.01, Kv=0.002, flow_law="gas", opening=0.0),
             "open": lambda: Ramp(1.0, 60.0, OPENS), "skin": lambda: ThermalConductor(40.0),
             "tank": lambda: PressureVessel(hydrogen, V=1.0, A_in=1e-3, heat_ports=1)}
    wires = [("w.weather", "b.weather"), ("open.y", "valve.opening"), ("s.outlet", "valve.inlet"),
             ("valve.outlet", "tank.inlet"),
             ("tank.heat_0", "skin.heat_a"), ("skin.heat_b", "b.heat_0")]
    m = run(cold, parts, wires, 12, dt_max=900.0)
    t = np.asarray(m.record["time"])
    shut = t < OPENS
    Q = values(m, "b.Q_port_0")
    # shut: the gas only follows the room; open: the heat of compression comes out
    assert values(m, "tank.p")[-1] > 2.5 * values(m, "tank.p")[shut].max()
    assert Q[-1] > 20.0 > 10 * np.abs(Q[shut][-1])
    assert np.allclose(Q, -values(m, "skin.Q_dot_b"), atol=1e-6)
    assert balance(m, ("Q_port_0", 1), ("Q_air", -1)) < 5e-3


# ------------------------------------------------------------------ heat and signals
def test_heat_ports_and_the_gain_signal_give_all_their_heat(cold):
    parts = {"b": lambda: Building(n_heat=2, gain_signal=True, **SMALL),
             "r": lambda: FixedHeatFlow(1000.0), "c": lambda: Constant(500.0),
             "r2": lambda: FixedHeatFlow(300.0)}
    m = run(cold, parts, [("w.weather", "b.weather"), ("r.heat", "b.heat_0"),
                          ("r2.heat", "b.heat_1"), ("c.y", "b.Q_gain")], 48)
    up, into = stored(m)
    assert np.abs(up - into + values(m, "b.Q_air") - 1800.0)[1:].max() < 3.0
    T, operative = last(m, "b.T_room"), last(m, "b.T_operative")
    assert last(m, "b.T_port_0") == pytest.approx(T + 0.3 * 2 * (operative - T), abs=1e-6)


def test_set_points_by_signal(cold):
    house = SMALL | dict(T_heat=293.15, T_cool=299.15)
    parts = {"b": lambda: Building(set_points="signals", **house),
             "warm": lambda: Constant(295.15), "hot": lambda: Constant(300.15)}
    m = run(cold, parts, [("w.weather", "b.weather"), ("warm.y", "b.T_set_heat"),
                          ("hot.y", "b.T_set_cool")], 24)
    assert last(m, "b.T_room") == pytest.approx(295.1, abs=0.1)


@pytest.mark.parametrize("bad, text", [
    (dict(n_supply=1), "need a medium"), (dict(n_heat=9), "n_heat"),
    (dict(set_points="signals", T_heat_night=290.0), "no effect")])
def test_impossible_ports_are_refused(bad, text):
    with pytest.raises(ValueError, match=text):
        Building(**bad)


def test_leaks_are_needed_for_air_ports(air):
    with pytest.raises(ValueError, match="n50"):
        Building(air, n_supply=1, n50=0.0)


def test_a_medium_is_optional_in_a_saved_system(cold, air):
    class S(Model):
        def declare_components(self):
            self.add_component("w", WeatherFile(cold))
            self.add_component("a", Building())
            self.add_component("b", Building(air, n_supply=1))
            self.add_component("s", MassSource(air))

        def declare_equations(self):
            for n in "ab":
                self.connect(self["w"].ports["weather"], self[n].ports["weather"])
            self.connect(self["s"].ports["outlet"], self["b"].ports["supply_0"])
            return []

    again = hd.from_json(hd.to_json(S()))
    assert again["a"].medium is None and "supply_0" in again["b"].ports
    again.instantiate(aditional_modules=modules(again))
    again.initialise()
    entry = hd.component_spec("hydrogen.building.Building")
    assert entry["medium_optional"] and not entry["needs_medium"]
    assert not hd.component_spec("hydrogen.thermofluid.Fan")["medium_optional"]


# ------------------------------------------------------------------ weather from signals
def test_weather_from_signals_is_that_of_a_file(tmp_path):
    """The file's own signals, sent through the component, give the file's weather."""
    file = write_epw(tmp_path / "a.epw", place=(49.2, 16.6, 0.0), T=lambda h: 5 + 5 * _sunny(h),
                     G=lambda h: 500 * _sunny(h), beam=lambda h: 600 * _sunny(h), p=P_OUT,
                     diffuse=lambda h: 120 * _sunny(h), clouds=3)
    names = ("T", "p", "RH", "wind", "G", "G_diffuse", "clouds")
    parts = {"x": lambda: WeatherFromSignals(49.2, 16.6, "2021-04-10 00:00",
                                             signals=", ".join(names)),
             "b": lambda: Building(**SMALL)}
    m = run(file, parts, [*((f"w.{n}", f"x.{n}") for n in names), ("x.weather", "b.weather")],
            30, start="2021-04-10 00:00")
    for c in ("sun_x", "sun_y", "sun_z", "G_space", "T", "p", "wind"):
        assert np.allclose(values(m, f"x.{c}"), values(m, f"w.{c}"), rtol=1e-9, atol=1e-9), c
    sky = _sun.sky_temperature(values(m, "x.T"), values(m, "x.RH"), values(m, "x.clouds"))
    assert np.allclose(values(m, "x.T_sky"), sky)
    up, direct = values(m, "x.sun_z"), values(m, "x.G_sun")
    day = up > 0.3
    assert np.allclose((direct * up + values(m, "x.G_diffuse"))[day], values(m, "x.G")[day])
    assert direct[day].max() > 300 and np.all(direct[up < 0] == 0)


def test_sunlight_without_its_diffuse_part_is_split():
    parts = {"g": lambda: Constant(700.0), "t": lambda: Constant(290.0),
             "x": lambda: WeatherFromSignals(49.2, 16.6, "2021-06-21 10:00", signals="T G"),
             "b": lambda: Building(**SMALL)}
    m = run(None, parts, [("g.y", "x.G"), ("t.y", "x.T"), ("x.weather", "b.weather")], 1)
    k = 700.0 / (values(m, "x.G_space") * values(m, "x.sun_z"))[0]
    share = 0.9511 - 0.1604 * k + 4.388 * k**2 - 16.638 * k**3 + 12.336 * k**4
    assert 0.5 < k < 0.7 and values(m, "x.G_diffuse")[0] == pytest.approx(700.0 * share)
    with pytest.raises(ValueError, match="unknown signal"):
        WeatherFromSignals(signals="T, snow")
