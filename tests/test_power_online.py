"""PV and weather from online services: cache, interpolation, use in a model.
No test here uses the network; the services' answers are made up."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.parse
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from hydrogen import online
from hydrogen.components.control.control_components import FirstOrder
from hydrogen.components.power._hourly import _answer
from hydrogen.components.power.photovoltaics import PhotovoltaicsOpenMeteo, PhotovoltaicsPVGIS
from hydrogen.components.power.weather import _SIGNALS, WeatherNASAPower, WeatherOpenMeteo
from hydrogen.describe import describe_only
from hydrogen.model import Model

PLACE = dict(latitude=49.0, longitude=16.0)


def _sun(t):
    """Power of 1 kW peak [W]: a half sine from 6 to 18 h."""
    return max(0.0, 800.0 * np.sin(np.pi * ((t.hour + t.minute / 60) - 6) / 12))


def _hours(first, last, minute=0):
    t = datetime.fromisoformat(first).replace(minute=minute, tzinfo=timezone.utc)
    end = datetime.fromisoformat(last).replace(tzinfo=timezone.utc) + timedelta(days=1)
    while t < end:
        yield t
        t += timedelta(hours=1)


@pytest.fixture
def net(tmp_path, monkeypatch):
    """The addresses asked for; answers like the services do."""
    monkeypatch.setenv("HYDROGEN_LOCAL_RESULTS", str(tmp_path))
    _answer.cache_clear()
    asked = []

    def urlopen(address, timeout=None):
        url = urllib.parse.urlparse(address)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
        asked.append(q)
        if "jrc" in url.netloc:
            year = int(q["startyear"])
            if year > 2023:
                raise urllib.error.HTTPError(address, 400, "Bad", {}, io.BytesIO(
                    b'{"message": "endyear: at most 2023", "status": 400}'))
            d = {"outputs": {"hourly": [
                {"time": f"{t:%Y%m%d:%H%M}", "P": _sun(t), "Gb(i)": 500.0, "Gd(i)": 100.0,
                 "Gr(i)": 10.0, "H_sun": 40.0, "T2m": 20.0, "WS10m": 3.0}
                for t in _hours(f"{year}-01-01", f"{year}-12-31", minute=10)]}}
        elif "nasa" in url.netloc:
            hours = list(_hours(*(f"{q[k][:4]}-{q[k][4:6]}-{q[k][6:]}" for k in ("start", "end"))))
            if hours[0].year < 2001:
                raise urllib.error.HTTPError(address, 422, "Bad", {}, io.BytesIO(
                    b'{"header": "x", "messages": ["starts at 2001"]}'))
            d = {"properties": {"parameter": {
                k: {f"{t:%Y%m%d%H}": 20.0 for t in hours} for k in q["parameters"].split(",")}}}
            sun = d["properties"]["parameter"].get("ALLSKY_SFC_SW_DWN", {})
            for i, t in enumerate(sun):      # comes later than the rest; rises before
                sun[t] = 10.0 * i if i < len(sun) - 48 else -999.0
        else:
            hours = list(_hours(q["start_date"], q["end_date"]))
            d = {"hourly": {"time": [t.timestamp() for t in hours],
                            **{n: [10.0] * len(hours) for n in q["hourly"].split(",")}}}
            if "temperature_2m" in d["hourly"]:
                d["hourly"]["temperature_2m"][5] = None
            if "wind_direction_10m" in d["hourly"]:
                d["hourly"]["wind_direction_10m"][:3] = [350.0, 10.0, 30.0]
        return io.BytesIO(json.dumps(d).encode())

    monkeypatch.setattr(online.urllib.request, "urlopen", urlopen)
    yield asked
    _answer.cache_clear()


def test_an_answer_is_downloaded_once(net):
    said = []
    pv = PhotovoltaicsPVGIS(**PLACE)
    assert len(net) == 1 and pv.prepared_file().exists()
    _answer.cache_clear()                         # another process
    PhotovoltaicsPVGIS(**PLACE, peak_power=9000.0).prepare(said.append)
    assert len(net) == 1 and not said             # scaled here, not asked for again
    PhotovoltaicsPVGIS(**PLACE, tilt=20.0)
    assert len(net) == 2


def test_power_is_scaled_and_interpolated(net):
    pv = PhotovoltaicsPVGIS(**PLACE, start="2020-06-01 12:00", peak_power=5000.0)
    assert pv["P"].value == pytest.approx(4000.0, rel=0.01)
    assert pv.value("P", 10 * 60.0) == pytest.approx(
        _sun(datetime(2020, 6, 1, 12, 10)) / 1000, rel=1e-9)
    assert pv.value("P", 12 * 3600.0) == 0.0


def test_the_next_year_is_fetched_when_the_run_gets_there(net):
    pv = PhotovoltaicsPVGIS(**PLACE, start="2020-12-31 12:00")
    assert [q["startyear"] for q in net] == ["2020"]
    times, values = pv._series("P", 0.0, 86400.0)
    assert [q["startyear"] for q in net] == ["2020", "2021"]
    assert np.all(np.diff(times) == 3600.0) and len(times) == len(values)
    last = PhotovoltaicsPVGIS(**PLACE, start="2023-12-31 12:00")
    last.value("P", 0.0)
    with pytest.raises(RuntimeError, match="at most 2023"):
        last.value("P", 86400.0)


def test_weather_units_and_gaps(net):
    w = WeatherOpenMeteo(**PLACE, start="2020-01-01 05:00")
    got = {k: w[k].value for k in _SIGNALS}
    assert got["T"] == pytest.approx(283.15)      # also where the service had no value
    assert got["p"] == 1000.0 and got["RH"] == pytest.approx(0.1) and got["wind"] == 10.0
    tomorrow = datetime.now(timezone.utc).year + 1
    with pytest.raises(RuntimeError, match="no weather"):
        WeatherOpenMeteo(**PLACE, start=f"{tomorrow}-01-01")


def test_weather_from_the_other_service(net):
    w = WeatherNASAPower(**PLACE, start="2020-01-01 05:00")
    got = {k: w[k].value for k in _SIGNALS}
    assert got["T"] == pytest.approx(293.15) and got["p"] == 20000.0
    assert got["RH"] == pytest.approx(0.2)
    assert got["G"] == pytest.approx(45.0)        # 40 is the mean of 4..5 h, 50 of 5..6 h
    # nothing is made up where a signal has not arrived yet
    with pytest.raises(RuntimeError, match="no data for 2020-12-30"):
        WeatherNASAPower(**PLACE, start="2020-12-30 12:00")
    with pytest.raises(RuntimeError, match="starts at 2001"):
        WeatherNASAPower(**PLACE, start="1999-01-01")
    assert w.prepared_file() != WeatherOpenMeteo(**PLACE, start="2020-01-01").prepared_file()
    with pytest.raises(ValueError, match="model"):
        WeatherOpenMeteo(**PLACE, model="other")


def test_further_signals_get_ports_in_si_units(net):
    w = WeatherOpenMeteo(**PLACE, start="2020-01-01 00:30",
                         more="wind_direction_10m, vapour_pressure_deficit")
    assert set(w.ports) == {*_SIGNALS, "weather", "wind_direction_10m",
                            "vapour_pressure_deficit"}
    assert w["vapour_pressure_deficit"].value == 1e4
    assert w["wind_direction_10m"].value == pytest.approx(0.0, abs=1e-9)  # 350 to 10 by north
    assert w.value("wind_direction_10m", 3600.0) == pytest.approx(20.0)
    with pytest.raises(ValueError, match="did you mean wind_direction_10m"):
        WeatherOpenMeteo(**PLACE, more="wind_directon_10m")
    with pytest.raises(ValueError, match="site_elevation"):
        WeatherNASAPower(**PLACE, more="PSC")
    n = WeatherNASAPower(**PLACE, more="PSC", site_elevation=300.0)
    assert n["PSC"].value == 20000.0 and net[-1]["site-elevation"] == "300.0"


def test_options_reach_the_service(net):
    PhotovoltaicsPVGIS(**PLACE, tracking="two axes", technology="CdTe", horizon="0, 10,20",
                       optimise="tilt", database="PVGIS-ERA5")
    q = net[-1]
    assert (q["trackingtype"], q["pvtechchoice"], q["userhorizon"], q["optimalinclination"],
            q["raddatabase"]) == ("2", "CdTe", "0,10,20", "1", "PVGIS-ERA5")
    PhotovoltaicsOpenMeteo(**PLACE, tracking="vertical axis", elevation=500.0, model="era5",
                           cell="nearest")
    q = net[-1]
    assert (q["azimuth"], q["tilt"], q["elevation"], q["models"], q["cell_selection"]) == (
        "nan", "35.0", "500.0", "era5", "nearest")


def test_power_calculated_from_open_meteo(net):
    pv = PhotovoltaicsOpenMeteo(**PLACE, peak_power=1000.0, losses=10.0)
    cell = 283.15 + 10.0 / (25.0 + 6.84 * 10.0)
    assert pv["T_cell"].value == pytest.approx(cell)
    assert pv["P"].value == pytest.approx(9.0 * (1 - 0.004 * (cell - 298.15)))


def test_key_of_a_paying_customer_is_sent_but_not_kept(net, monkeypatch, tmp_path):
    before = WeatherOpenMeteo(**PLACE).prepared_file()
    monkeypatch.setenv("HYDROGEN_OPEN_METEO_KEY", "my-key")
    assert WeatherOpenMeteo(**PLACE).prepared_file() == before and "apikey" not in net[-1]
    WeatherOpenMeteo(**PLACE, start="2019-01-01")
    assert net[-1]["apikey"] == "my-key"
    assert not any("my-key" in f.read_text() or "my-key" in f.name
                   for f in tmp_path.rglob("*") if f.is_file())


def test_every_parameter_has_a_hint_and_the_terms_are_shown():
    pytest.importorskip("PySide6")
    import types

    import hydrogen as hd
    from hydrogen.ui.properties import PropertiesDialog
    from hydrogen.ui.qt import QtWidgets
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    for name in ("PhotovoltaicsPVGIS", "PhotovoltaicsOpenMeteo", "WeatherOpenMeteo",
                 "WeatherNASAPower"):
        spec = hd.component_spec(f"hydrogen.power.{name}")
        assert all(p.get("description") for p in spec["parameters"]) and spec["note"]
        dialog = PropertiesDialog(types.SimpleNamespace(
            type_name=spec["type"], comp_id="x", medium=None, params=None))
        texts = [label.text() for label in dialog.findChildren(QtWidgets.QLabel)]
        assert spec["note"] in texts
        assert ("non-commercial" in spec["note"]) is ("OpenMeteo" in name)


def test_without_network_the_reason_is_given_and_nothing_is_kept(net, monkeypatch, tmp_path):
    def down(*_a, **_k):
        raise OSError("no route")
    monkeypatch.setattr(online.urllib.request, "urlopen", down)
    with pytest.raises(RuntimeError, match="No data from PVGIS.*no route"):
        PhotovoltaicsPVGIS(**PLACE)
    assert not list(tmp_path.rglob("*.json")) and not list(tmp_path.rglob("*.part"))


def test_looking_at_a_component_downloads_nothing(net):
    with describe_only():
        assert "P" in PhotovoltaicsPVGIS(**PLACE).ports
        assert set(WeatherOpenMeteo(**PLACE).ports) == {*_SIGNALS, "weather"}
    assert not net


@pytest.mark.parametrize("bad", [dict(latitude=91.0), dict(start="June"), dict(tilt=100.0),
                                 dict(losses=100.0), dict(mounting="pole")])
def test_bad_parameters_are_refused(net, bad):
    with pytest.raises(ValueError):
        PhotovoltaicsPVGIS(**{**PLACE, **bad})
    assert not net


def test_energy_of_a_day_in_a_model(net):
    class S(Model):
        def declare_components(self):
            self.add_component("pv", PhotovoltaicsPVGIS(**PLACE, peak_power=1000.0))
            self.add_component("lag", FirstOrder(T=60.0))

        def declare_equations(self):
            self.connect(self["pv"].ports["P"], self["lag"].ports["u"])
            return []

    m = S()
    m.instantiate()
    m.initialise()
    m.run(stop_time=86400.0, dt=10.0, dt_start=10.0, dt_max=1800.0,
          strategy={"name": "kencarp4", "tol_local": 1e-3, "atol": 1.0})
    t, p = np.array(m.record["time"]), np.array(m.series("pv.P"))
    assert np.trapezoid(p, t) == pytest.approx(800.0 * 2 / np.pi * 12 * 3600, rel=0.01)


@pytest.mark.parametrize("part", [
    lambda: PhotovoltaicsOpenMeteo(**PLACE),
    lambda: PhotovoltaicsPVGIS(**PLACE, tracking="two axes"),
    lambda: WeatherOpenMeteo(**PLACE, more="wind_gusts_10m", elevation=100.0),
    lambda: WeatherNASAPower(**PLACE, more="SZA")])
def test_each_source_runs_in_a_model(net, part):
    class S(Model):
        def declare_components(self):
            self.add_component("source", part())
            self.add_component("lag", FirstOrder(T=60.0))

        def declare_equations(self):
            port = next(iter(self["source"].ports.values()))
            self.connect(port, self["lag"].ports["u"])
            return []

    m = S()
    m.instantiate()
    m.initialise()
    m.run(stop_time=7200.0, dt=60.0, dt_start=60.0, dt_max=1800.0,
          strategy={"name": "kencarp4", "tol_local": 1e-3, "atol": 1.0})
    assert m.record["time"][-1] == 7200.0


def test_the_old_type_name_of_the_battery_still_loads():
    from hydrogen.serialization.registry import upgrade_legacy_type
    assert upgrade_legacy_type("hydrogen.storage.SandBattery", {"n_pipes": 4}) == (
        "hydrogen.power.SandBattery", {"n_pipes": 4})
    assert upgrade_legacy_type("hydrogen.power.PVSystem", {})[0] == (
        "hydrogen.power.PhotovoltaicsPVGIS")


def test_prepare_job_downloads(net, monkeypatch, capsys):
    import sys
    from hydrogen.service import prepare_job
    from hydrogen.serialization import SCHEMA_VERSION
    spec = {"hydrogen_version": "0", "schema_version": SCHEMA_VERSION, "media": {},
            "components": {"pv": {"type": "hydrogen.power.PhotovoltaicsPVGIS", "params": PLACE}},
            "connections": []}
    monkeypatch.setenv("HYDROGEN_MESH_PROGRESS", "")
    for expect in (True, False):
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(spec)))
        monkeypatch.setattr(sys, "argv", ["x", "unused"])
        assert prepare_job.main() == 0
        assert ("Downloading from PVGIS" in capsys.readouterr().out) is expect
        _answer.cache_clear()
    assert len(net) == 1
