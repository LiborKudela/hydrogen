"""`Weather` with a source per group of signals, and `Photovoltaics` calculated from its wire.
No test here uses the network; the services' answers are made up (see test_power_online)."""

from __future__ import annotations

import io
import json
import math
import urllib.parse

import numpy as np
import pytest
import sympy as sp

from hydrogen import online
from hydrogen.components.control.control_components import FirstOrder
from hydrogen.components.power import _sources as src
from hydrogen.components.power.photovoltaics import Photovoltaics
from hydrogen.components.power.weather import Weather, WeatherFromSignals, WeatherPort
from hydrogen.describe import describe_only
from hydrogen.model import Model
from tests.test_power_online import net as _fake_services  # noqa: F401 - a fixture

PLACE = dict(latitude=49.0, longitude=16.0, start="2020-06-01 00:00")


@pytest.fixture
def net(_fake_services, monkeypatch):
    """As in test_power_online, and PVGIS's horizon: 2 degrees all round."""
    src._fetch.cache_clear()
    services = online.urllib.request.urlopen

    def urlopen(address, timeout=None):
        if "printhorizon" in address:
            _fake_services.append({"horizon": address})
            return io.BytesIO(json.dumps({"outputs": {"horizon_profile": [
                {"A": a, "H_hor": 2.0} for a in np.arange(-180.0, 180.0, 7.5)]}}).encode())
        return services(address, timeout)

    monkeypatch.setattr(online.urllib.request, "urlopen", urlopen)
    yield _fake_services
    src._fetch.cache_clear()


def _services(asked):
    out = []
    for q in asked:
        if "horizon" in q:
            out.append("horizon")
        elif "startyear" in q:
            out.append("PVGIS")
        elif "parameters" in q:
            out.append("NASA")
        else:
            out.append("Open-Meteo")
    return out


def test_looking_at_it_downloads_nothing_and_every_signal_has_a_port(net):
    with describe_only():
        w = Weather(**PLACE)
    assert set(w.ports) == {"G", "G_diffuse", "G_beam", "T", "RH", "p", "wind", "clouds",
                            "rain", "snowfall", "snow_depth", "albedo", "weather"}
    assert set(w.ports["weather"].channels) == set(WeatherPort.CHANNELS)
    assert not net


def test_each_group_comes_from_its_own_source(net):
    w = Weather(**PLACE, sunlight="PVGIS", temperature="Open-Meteo", wind="PVGIS",
                shade=False)
    services = _services(net)
    # PVGIS: level ground, and facing the sun (one answer also serves the wind)
    assert services.count("PVGIS") == 2 and services.count("Open-Meteo") == 1
    assert services.count("NASA") == 4          # humidity, pressure, sky, rain and snow
    assert "horizon" not in services
    times, v = w._load(2020)
    assert v["G"][len(v["G"]) // 2] == pytest.approx(600.0)            # beam + diffuse
    assert v["G_beam"][100] == pytest.approx(500.0)
    assert v["T"][100] == pytest.approx(283.15)                         # Open-Meteo's 10 degC
    assert v["RH"][100] == pytest.approx(0.2)                           # NASA's 20 %
    assert v["albedo"][100] == pytest.approx(0.2)
    assert np.all(np.diff(times) == 1800.0)


def test_snow_in_si_units_and_the_albedo_from_it(net):
    w = Weather(**PLACE, precipitation="Open-Meteo", albedo="from snow depth",
                albedo_ground=0.25, albedo_snow=0.75, shade=False)
    _t, v = w._load(2020)
    # Open-Meteo: 10 cm/h of fresh snow is 1/7 of it as water; 10 m deep
    assert v["snowfall"][100] == pytest.approx(100.0 / 7.0)
    assert v["snow_depth"][100] == pytest.approx(10.0)
    assert v["albedo"][100] == pytest.approx(0.75)


def test_hills_hide_the_sun(net):
    low = Weather(**PLACE, sunlight="PVGIS")                     # 2 degrees: from PVGIS
    assert "horizon" in _services(net)
    walls = Weather(**PLACE, sunlight="PVGIS", horizon="80, 80, 80, 80")
    noon = 12 * 3600.0
    up = walls._sun_at(noon)[2]
    assert low.value("G", noon) == pytest.approx(600.0)
    assert walls.value("G", noon) == pytest.approx(600.0 - 500.0 * up)   # direct light gone
    shine = [w._shine(w._sun_at(noon)) for w in (low, walls)]
    assert shine == [pytest.approx(1.0), 0.0]


@pytest.mark.parametrize("bad", [dict(humidity="PVGIS"), dict(sky="PVGIS"),
                                 dict(albedo="Open-Meteo"), dict(albedo_snow=2.0),
                                 dict(horizon="1, x"), dict(pvgis_database="mine"),
                                 dict(sunlight="EPW file")])
def test_bad_choices_are_refused(net, bad):
    with pytest.raises(ValueError):
        Weather(**PLACE, **bad)


def test_the_options_of_a_source_show_when_a_group_comes_from_it():
    import hydrogen as hd
    spec = {p["name"]: p for p in hd.component_spec("hydrogen.power.Weather")["parameters"]}
    assert spec["humidity"]["choices"] == ["NASA POWER", "Open-Meteo", "EPW file"]
    assert {"sunlight": "PVGIS"} in spec["pvgis_database"]["relevant_when"]
    assert {"humidity": "PVGIS"} not in spec["pvgis_database"]["relevant_when"]


def test_a_list_of_conditions_shows_a_field_if_any_holds():
    pytest.importorskip("PySide6")
    from hydrogen.ui.forms import FieldsForm
    from hydrogen.ui.qt import QtWidgets
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    fields = [{"name": "a", "type": "string", "choices": ["x", "y"], "default": "x"},
              {"name": "b", "type": "string", "choices": ["x", "y"], "default": "x"},
              {"name": "c", "type": "number", "default": 1.0,
               "relevant_when": [{"a": "y"}, {"b": "y"}]}]
    form = FieldsForm(fields)
    row = next(toggles for f, toggles, _, _ in form._rows if f["name"] == "c")
    form.set_values({"a": "x", "b": "x"})
    form._apply_conditions()
    assert not row[0].isVisibleTo(form)
    form.set_values({"b": "y"})
    form._apply_conditions()
    assert row[0].isVisibleTo(form)


# -- Photovoltaics ------------------------------------------------------------------ #
def _with(weather, pv):
    class M(Model):
        def declare_components(self):
            self.add_component("weather", weather)
            self.add_component("pv", pv)
            self.add_component("lag", FirstOrder(T=60.0))      # (a state for the solver)

        def declare_equations(self):
            self.connect(self["weather"].ports["weather"], self["pv"].ports["weather"])
            self.connect(self["pv"].ports["P"], self["lag"].ports["u"])
            return []
    return M()


def _power(pv, **wire):
    """``(G_panel, T_cell, P)`` of an instantiated ``pv`` for the values of the wire."""
    eqs = pv.declare_equations()
    G, T, P = (pv[k].symbol for k in ("G_panel", "T_cell", "P"))
    known = {pv[f"w_{c}"].symbol: v for c, v in wire.items()}
    known |= {pv["peak_power"].symbol: pv.peak_power, pv["losses"].symbol: pv.losses}
    g = float((G - eqs[0]).subs(known))
    t = float(sp.solve(eqs[1].subs(known).subs(G, g), T)[0])
    return g, t, float((P - eqs[-1]).subs(known).subs({G: g, T: t}))


def test_panels_facing_the_sun_at_1000_and_25_degC_give_the_peak_less_losses():
    m = _with(WeatherFromSignals(signals=""), Photovoltaics(peak_power=8000.0, tracking="two axes",
                                                  albedo=0.0, losses=10.0))
    m.instantiate()
    up = math.sin(math.radians(30.0))
    wind = 2.0
    U = 26.9 + 6.2 * wind
    g, t, p = _power(m["pv"], G=1000.0 * up, G_diffuse=0.0, G_sun=1000.0, G_space=1361.0,
                     sun_x=0.0, sun_y=-math.cos(math.radians(30.0)), sun_z=up,
                     T=298.15 - 1000.0 / U, wind=wind, albedo=0.5)
    assert (g, t, p) == (pytest.approx(1000.0), pytest.approx(298.15), pytest.approx(7200.0))


def test_level_panels_get_the_light_of_level_ground_and_no_power_at_night():
    m = _with(WeatherFromSignals(signals=""), Photovoltaics(tilt=0.0))
    m.instantiate()
    sun = dict(sun_x=0.3, sun_y=-0.6, sun_z=math.sqrt(1 - 0.45), G_space=1361.0, T=290.0,
               wind=1.0, albedo=0.2)
    beam = 400.0
    G = 100.0 + beam * sun["sun_z"]
    g, _t, p = _power(m["pv"], G=G, G_diffuse=100.0, G_sun=beam, **sun)
    assert g == pytest.approx(G) and p > 0
    night = dict(sun, sun_z=-0.2)
    assert _power(m["pv"], G=0.0, G_diffuse=0.0, G_sun=0.0, **night)[2] == 0.0


def test_a_day_of_power_from_the_wire(net):
    m = _with(Weather(**PLACE, sunlight="PVGIS", temperature="PVGIS", wind="PVGIS"),
              Photovoltaics(peak_power=1000.0, tracking="vertical axis"))
    m.instantiate()
    m.initialise()
    m.run(stop_time=86400.0, dt=600.0, dt_start=60.0, dt_max=1800.0,
          strategy={"name": "kencarp4", "tol_local": 1e-3, "atol": 1.0})
    t, p = np.array(m.record["time"]), np.array(m.series("pv.P"))
    assert p.min() >= 0.0 and 100.0 < p.max() < 1000.0
    night, noon = (p[np.argmin(abs(t - h * 3600.0))] for h in (0, 11))
    assert noon > 3 * night                  # (the made-up sky shines at night too)


def test_snow_covers_the_panels_and_takes_their_power():
    m = _with(WeatherFromSignals(signals="", start="2020-06-01 10:00", T=268.15,
                                 snowfall=3.0, G=0.0),
              Photovoltaics(snow=True))
    m.instantiate()
    m.initialise()
    m.run(stop_time=3600.0, dt=60.0, dt_start=10.0, dt_max=300.0,
          strategy={"name": "kencarp4", "tol_local": 1e-3, "atol": 1e-3})
    assert m.series("pv.snow_cover")[-1] == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("name", ["Weather", "Photovoltaics"])
def test_every_parameter_has_a_hint(name):
    import hydrogen as hd
    spec = hd.component_spec(f"hydrogen.power.{name}")
    assert all(p.get("description") for p in spec["parameters"])
