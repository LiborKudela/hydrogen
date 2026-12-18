"""Sun, weather files and the building.  No network: the weather is made up and
goes through an EPW file, as a user's would."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import hydrogen as hd
from hydrogen.components.building import _physics as ph
from hydrogen.components.building.house import Building, BuildingLayer
from hydrogen.components.power import _sun
from hydrogen.components.power.weather import WeatherFile, read_epw
from hydrogen.describe import describe_only
from hydrogen.model import Model

SIGMA = _sun.SIGMA
BRNO = (49.2, 16.6, 1.0)


def write_epw(path, place=BRNO, leap=False, **signals):
    """An EPW file; ``signals``: numbers or functions of the hour of the year.  Temperatures
    in degC.  Without ``long_wave`` the sky is as warm as the air."""
    get = lambda name, default, h: (lambda v: v(h) if callable(v) else v)(
        signals.get(name, default))
    lat, lon, zone = place
    lines = [f"LOCATION,Test,-,XXX,made up,0,{lat},{lon},{zone},200.0"]
    lines += ["DESIGN CONDITIONS,0", "TYPICAL/EXTREME PERIODS,0", "GROUND TEMPERATURES,0",
              "HOLIDAYS/DAYLIGHT SAVINGS,No,0,0,0", "COMMENTS 1", "COMMENTS 2",
              "DATA PERIODS,1,1,Data,Sunday,1/1,12/31"]
    t = datetime(2020 if leap else 2021, 1, 1)
    for h in range(8784 if leap else 8760):
        T = get("T", 0.0, h)
        row = [0.0] * 35
        row[:6] = t.year, t.month, t.day, t.hour + 1, 0, "x"
        row[6:10] = T, T - 5, get("RH", 70, h), get("p", 101325, h)
        row[12] = get("long_wave", SIGMA * (T + 273.15) ** 4, h)
        row[13], row[14], row[15] = (get(k, 0.0, h) for k in ("G", "beam", "diffuse"))
        row[21], row[22], row[33] = get("wind", 3.0, h), get("clouds", 5, h), 0.0
        lines.append(",".join(map(str, row)))
        t += timedelta(hours=1)
    path.write_text("\n".join(lines))
    return str(path)


def run(file, hours, start="2021-01-01 00:00", tol=1e-3, dt_max=3600.0, houses=None, **kw):
    """The solved model with building ``b``, or with all of ``houses`` on one weather."""
    houses = houses or {"b": kw}

    class S(Model):
        def declare_components(self):
            self.add_component("w", WeatherFile(file, start))
            for name, args in houses.items():
                self.add_component(name, Building(**args))

        def declare_equations(self):
            for name in houses:
                self.connect(self["w"].ports["weather"], self[name].ports["weather"])
            return []

    m = S()
    m.instantiate()
    m.initialise()
    m.run(stop_time=3600.0 * hours, dt_start=60.0, dt_max=dt_max,
          strategy={"name": "tr_bdf2", "tol_local": tol})
    return m


def values(m, name):
    return np.array(m.series(name), float)


#: a sunny day every day, roughly
def _sunny(h):
    return max(0.0, np.sin(np.pi * ((h % 24) - 5.5) / 13.0))


@pytest.fixture(scope="module")
def sunny(tmp_path_factory):
    return write_epw(tmp_path_factory.mktemp("epw") / "sunny.epw", T=lambda h: 5 + 5 * _sunny(h),
                     G=lambda h: 500 * _sunny(h), beam=lambda h: 600 * _sunny(h),
                     diffuse=lambda h: 120 * _sunny(h), long_wave=260.0)


# ------------------------------------------------------------------ sun
def test_sun_stands_where_the_reference_algorithm_puts_it():
    # worked example of NREL's SPA (Reda and Andreas 2004): zenith 50.11, azimuth 194.34
    # from north; that includes 0.016 degrees of refraction
    t = datetime(2003, 10, 17, 19, 30, 30, tzinfo=timezone.utc).timestamp()
    east, north, up, _ = _sun.sun_vector(t, 39.742476, -105.1786)
    assert np.degrees(np.arccos(up)) == pytest.approx(50.11162, abs=0.04)
    assert np.degrees(np.arctan2(east, north)) % 360 == pytest.approx(194.34024, abs=0.04)


def test_sun_is_nearest_in_january_and_a_unit_vector():
    t = datetime(2021, 1, 3, tzinfo=timezone.utc).timestamp() + 86400.0 * np.arange(365)
    *v, space = _sun.sun_vector(t, 49.0, 16.0)
    assert np.allclose(np.sum(np.square(v), axis=0), 1.0)
    assert np.argmax(space) < 5 and space.max() / space.min() == pytest.approx(1.069, abs=0.003)


def test_sky_is_colder_when_clear_and_ground_lags_the_air():
    clear, grey = (_sun.sky_temperature(283.15, 0.7, c) for c in (0.0, 1.0))
    assert 260 < clear < 270 < grey < 283.15
    t = 3600.0 * np.arange(8760)
    T = 283.15 - 10 * np.cos(2 * np.pi * (t / 86400 - 20) / 365.2425)
    ground = _sun.ground_temperature(t, T, 49.0)
    assert ground.mean() == pytest.approx(283.15, abs=0.1)
    assert np.ptp(ground) == pytest.approx(20 / np.e, rel=0.01)
    assert np.argmin(ground) / 24 == pytest.approx(78, abs=2)
    # a few months of data give nearly the same
    few = _sun.ground_temperature(t[:2400], T[:2400], 49.0)
    assert np.abs(few - ground[:2400]).max() < 0.5


# ------------------------------------------------------------------ files
def test_epw_is_read_in_si_units_at_the_right_time(tmp_path):
    file = write_epw(tmp_path / "a.epw", T=lambda h: h % 24, G=lambda h: 100.0 * (h % 24),
                     RH=50, long_wave=300.0)
    w = WeatherFile(file, "2021-03-01 00:00")
    assert (w.latitude, w.longitude) == BRNO[:2]
    # row h holds the reading at its end and the mean of the hour before that
    assert w.value("T", 3600.0 * 5) == pytest.approx(277.15)
    assert w.value("G", 3600.0 * 4.5) == pytest.approx(400.0)
    assert w.value("RH", 0.0) == 0.5
    assert w["T_sky"].value == pytest.approx((300.0 / SIGMA) ** 0.25)
    # noon in the standard time of the place
    sun = [w["sun_z_data"].func(3600.0 * h) for h in np.arange(10, 14, 0.1)]
    assert 10 + 0.1 * np.argmax(sun) == pytest.approx(12.1, abs=0.11)


def test_a_file_serves_any_year(tmp_path):
    file = write_epw(tmp_path / "a.epw", T=lambda h: h / 100.0)
    w = WeatherFile(file, "2023-12-31 12:00")
    assert w.value("T", 86400.0) < 274.0 < 350.0 < w.value("T", 0.0)
    leap = WeatherFile(file, "2024-02-29 12:00")       # 28 February again
    assert leap.value("T", 0.0) == pytest.approx(273.15 + (24 * 58 + 11) / 100.0)


def test_missing_values_are_bridged_and_bad_files_refused(tmp_path):
    file = write_epw(tmp_path / "a.epw", T=lambda h: 99.9 if h == 10 else 1.0 * (h < 20),
                     clouds=99)
    data = read_epw(file)
    assert data["T"][10] == pytest.approx(274.15) and np.all(data["clouds"] == 0.5)
    with pytest.raises(ValueError, match="no weather file"):
        WeatherFile(str(tmp_path / "none.epw"))
    (tmp_path / "b.epw").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="not an EPW"):
        WeatherFile(str(tmp_path / "b.epw"))
    with describe_only():
        assert "weather" in WeatherFile().ports


# ------------------------------------------------------------------ walls, glass, leaks
WALL = [BuildingLayer("plaster", 0.01, 0.8, 1600, 1000),
        BuildingLayer("wool", 0.12, 0.035, 30, 1400),
        BuildingLayer("brick", 0.2, 0.6, 1400, 1000)]


def _daily_wave(layers, n=None):
    """Complex (heat into the inner face, heat out of the outer one) for a wave of 1 K and 24 h
    at the inner face, the outer kept constant: exact, or of ``n`` nodes."""
    w = 2j * np.pi / 86400.0
    if n is None:
        M = np.eye(2, dtype=complex)         # (T, q) outside -> inside
        for l in reversed(layers):
            if not l.rho:
                M = M @ np.array([[1, l.thickness / l.k], [0, 1]])
                continue
            g = np.sqrt(w * l.rho * l.cp / l.k)
            a, z = g * l.thickness, l.k * g
            M = M @ np.array([[np.cosh(a), np.sinh(a) / z], [z * np.sinh(a), np.cosh(a)]])
        return M[1, 1] / M[0, 1], 1.0 / M[0, 1]
    C, K = ph.nodes_of(layers, n)
    A = np.diag([w * c + K[i] + K[i + 1] for i, c in enumerate(C)])
    for i in range(len(C) - 1):
        A[i, i + 1] = A[i + 1, i] = -K[i + 1]
    b = np.zeros(len(C), complex)
    b[-1] = K[-1]
    T = np.linalg.solve(A, b)
    return K[-1] * (1 - T[-1]), K[0] * T[0]


def test_walls_follow_a_daily_wave_like_the_exact_solution():
    # as in a room: the air swings, and a film of air is between it and the wall
    layers = [*WALL, BuildingLayer("film", 0.13, 1.0, 0, 0)]
    exact = np.array(_daily_wave(layers))
    error = {n: np.abs(np.array(_daily_wave(layers, n)) - exact) / np.abs(exact)
             for n in (3, 5, 10, 40)}
    assert error[5][0] < 0.05 and error[10][0] < 0.015 and error[40].max() < 0.01
    assert error[3][0] > error[5][0] > error[10][0] > error[40][0]


def test_nodes_keep_resistance_and_heat_capacity():
    light = [BuildingLayer("air gap", 0.02, 0.1, 0, 0), *WALL]
    C, K = ph.nodes_of(light, 6)
    assert len(C) == 6 and len(K) == 7
    assert sum(1 / k for k in K) == pytest.approx(sum(l.thickness / l.k for l in light))
    assert sum(C) == pytest.approx(sum(l.thickness * l.rho * l.cp for l in light))
    assert ph.nodes_of(light[:1], 5) == ([], [pytest.approx(5.0)])


def test_glass_lets_in_less_at_a_slant():
    def share(panes, deg):
        c, _ = ph.glass_at_angle(panes)
        return float(sum(a * np.cos(np.radians(deg)) ** (i + 1) for i, a in enumerate(c)))

    assert share(2, 0) == pytest.approx(1.0) and share(2, 90) == pytest.approx(0.0, abs=1e-12)
    # one clear pane: SHGC of ASHRAE 140-2017 addendum a, case 670
    for deg, g in ((30, 0.859), (50, 0.831), (60, 0.785), (70, 0.673), (80, 0.424)):
        assert share(1, deg) == pytest.approx(g / 0.864, abs=0.015)
    assert ph.glass_at_angle(1)[1] == pytest.approx(0.787 / 0.864, abs=0.01)
    # two: the formula of Karlsson and Roos for uncoated glass.  (The table of ASHRAE 140 is up
    # to 0.045 lower: it mixes the polarisations between the panes.)
    for deg, want in ((30, 0.992), (50, 0.953), (60, 0.874), (70, 0.700), (80, 0.391)):
        assert share(2, deg) == pytest.approx(want, abs=0.02)


def test_ground_gives_the_loss_of_iso_13370():
    # 10 x 10 m, B = 5, uninsulated: d = 0.3 + 2*0.21 = 0.72
    R = ph.ground_resistance(100.0, 40.0, 0.0)
    U = 4 / (np.pi * 5 + 0.72) * np.log(np.pi * 5 / 0.72 + 1)
    assert 1 / (R + 0.17) == pytest.approx(U)


# ------------------------------------------------------------------ building
def test_steady_loss_is_that_of_the_u_values(tmp_path):
    file = write_epw(tmp_path / "cold.epw", T=-10.0, wind=4.0)
    house = dict(gains=0.0, infiltration="constant", air_change=0.5, ventilation=0.0,
                 inner_walls=0.0, floor_on="outside air", n_nodes=2)
    m = run(file, 24 * 60, dt_max=86400.0, **house)
    T, loss, air, heat = (values(m, f"b.{k}")[-1] for k in ("T_room", "Q_loss", "Q_air",
                                                            "Q_heat"))
    assert heat == pytest.approx(loss + air, rel=1e-3)
    assert 293.0 < T < 293.15
    H = m["b"].heat_loss_coefficient()
    # the air films of the model are not exactly those of the U-values
    assert heat / (T - 263.15) == pytest.approx(H, rel=0.05)
    density = 101325.0 / (287.05 * 263.15)
    assert air == pytest.approx(density * 1006.0 * 432.0 * 0.5 / 3600.0 * (T - 263.15), rel=1e-3)


@pytest.mark.parametrize("more", [{}, dict(T_cool=295.15, floor_on="outside air"),
                                  dict(T_heat=None, floor_on="heated room", frame=0.0)])
def test_no_heat_is_lost_or_made(sunny, more):
    m = run(sunny, 60, **more)
    b = m["b"]
    s = lambda name: values(m, f"b.{name}")
    stored, into = b["C_air"].value * s("der_T_room"), 0.0
    for name, part in b._surfaces.items():
        A, K = part["area"], part["K"][0]
        for i, C in enumerate(part["C"]):
            stored = stored + A * C * s(f"{name}.der_T_{i + 1}")
        if name == "inner" or K == 0:
            continue
        first = s(f"{name}.T_1") if part["C"] else s(f"{name}.T_inside")
        outer = (s(f"{name}.T_outside") if "normal" in part
                 else s("T_ground") if b.floor_on == "ground" else s("T_out"))
        into = into + A * K * (outer - first)
        if part["kind"] == "window":
            into = into + A * b["g_pane"].value * s(f"{name}.G_in")
    windows = sum(p["area"] for p in b._surfaces.values() if p["kind"] == "window")
    others = sum(p["area"] for n, p in b._surfaces.items() if n != "floor")
    out_again = (1 - b.sun_to_air) * (1 - b.floor_absorbs) * windows / others
    gains = np.array([b["Q_gains"].func(t) for t in m.record["time"]])
    into = (into + s("Q_sun") * (1 - out_again) + gains + s("Q_heat") - s("Q_cool") - s("Q_air"))
    size = np.abs(into).max()
    assert size > 1000.0                     # (something happens)
    assert np.abs(stored - into)[1:].max() < 1e-3 * size


def test_sun_on_the_walls(sunny):
    m = run(sunny, 24, start="2021-06-21 00:00", tol=1e-2)
    s = lambda name: values(m, f"b.{name}")
    sun = np.array([s(f"sun_{a}") for a in "xyz"])
    beam, diffuse, total = s("G_sun"), s("G_diffuse_out"), s("G_out")
    ratio = beam / s("G_space")
    for name, normal, sky in (("wall_front", (0, -1, 0), 0.5), ("wall_right", (1, 0, 0), 0.5),
                              ("wall_left", (-1, 0, 0), 0.5), ("roof", (0, 0, 1), 1.0)):
        facing = np.maximum(np.dot(normal, sun), 0.0)
        hay_davies = diffuse * (ratio * facing / np.maximum(sun[2], 0.01745)
                                + (1 - ratio) * sky)
        want = beam * facing + hay_davies + 0.2 * total * (1 - sky)
        assert np.allclose(s(f"{name}.G"), want, atol=0.01)
    # east in the morning, west in the afternoon; nothing before the sun rises
    t = np.array(m.record["time"]) / 3600.0
    assert t[np.argmax(s("wall_right.G"))] < 10 and t[np.argmax(s("wall_left.G"))] > 14
    assert np.all(beam[sun[2] < 0] == 0)


def test_houses_turned_by_a_quarter_are_the_same_house(sunny):
    """Also: one weather feeds several, and a second house does not get the first one's numbers."""
    a = dict(length=8.0, width=8.0, gains=2.0)
    m = run(sunny, 48, houses={
        "a": a,
        "b": a | dict(azimuth=90.0, windows_front=0.15, windows_right=0.25,
                      windows_back=0.15, windows_left=0.1),
        "c": a | dict(U_wall=0.8)})
    assert np.allclose(values(m, "a.T_room"), values(m, "b.T_room"), atol=1e-4)
    assert np.allclose(values(m, "a.wall_front.G"), values(m, "b.wall_right.G"), atol=1e-6)
    assert values(m, "c.E_heat")[-1] > 1.1 * values(m, "a.E_heat")[-1] > 0


def test_heating_is_lowered_at_night_and_limited(tmp_path):
    file = write_epw(tmp_path / "cold.epw", T=-5.0)
    m = run(file, 72, T_heat_night=288.15, night="22:00-06:00", clock="00:00", mass="light",
            inner_walls=0.0, U_wall=0.6, P_heat=9000.0)
    t, T = np.array(m.record["time"]) / 3600.0, values(m, "b.T_room")
    at = lambda h: np.interp(h, t, T)
    assert at(48 + 20) == pytest.approx(293.1, abs=0.1)
    assert at(48 + 4.5) < 291.0
    Q = values(m, "b.Q_heat")
    assert Q.min() >= -1e-6 and Q.max() == pytest.approx(9000.0)
    E = np.trapezoid(Q, 3600.0 * t)
    assert values(m, "b.E_heat")[-1] == pytest.approx(E, rel=0.01)


def test_cooling_and_floating(sunny):
    hot = dict(start="2021-06-21 00:00", windows_front=0.6, gains=10.0, T_init=297.15)
    free = run(sunny, 96, **hot)
    cooled = run(sunny, 96, T_cool=297.15, **hot)
    assert values(free, "b.T_room").max() > 297.8
    assert values(cooled, "b.T_room").max() < 297.25
    assert values(cooled, "b.E_cool")[-1] > 0 == values(free, "b.E_cool")[-1]


def test_leaks_grow_with_wind_and_cold(tmp_path):
    def air_changes(T, wind):
        file = write_epw(tmp_path / f"{T}{wind}.epw", T=T, wind=wind)
        m = run(file, 24, ventilation=0.0, n50=5.0)
        Tr, To = values(m, "b.T_room")[-1], T + 273.15
        return values(m, "b.Q_air")[-1] / (101325.0 / 287.05 / To * 1006.0 * (Tr - To)
                                           * 432.0 / 3600.0)
    calm, windy, frost = air_changes(5, 0.0), air_changes(5, 6.0), air_changes(-15, 0.0)
    assert calm < windy and calm < frost
    assert 0.1 < calm < 0.5                  # the rule of thumb: n50 / 20


def test_it_is_saved_and_opened_again(sunny):
    house = Building(wall_layers=WALL, azimuth=-30.0, T_cool=299.15)

    class S(Model):
        def declare_components(self):
            self.add_component("w", WeatherFile(sunny))
            self.add_component("b", house)

        def declare_equations(self):
            self.connect(self["w"].ports["weather"], self["b"].ports["weather"])
            return []

    text = hd.to_json(S())
    again = hd.from_json(text)
    assert again["b"].wall_layers == WALL and again["b"].azimuth == -30.0
    assert json.loads(hd.to_json(again))["components"] == json.loads(text)["components"]
    again.instantiate()
    again.initialise()
    spec = hd.component_spec("hydrogen.building.Building")
    assert all(p.get("description") for p in spec["parameters"])


@pytest.mark.parametrize("bad, text", [
    (dict(length=0.0), "length"), (dict(windows_back=1.2), "windows_back"),
    (dict(U_window=6.0), "U_window"), (dict(U_wall=3.5), "U_wall"),
    (dict(T_cool=290.0), "T_cool must be above"), (dict(night="10"), "night"),
    (dict(T_heat_night=290.0, night="25:00-06:00"), "not a time"),
    (dict(T_heat=None, T_heat_night=290.0), "needs T_heat"), (dict(mass="lead"), "mass"),
    (dict(floor_layers=[BuildingLayer("foil", 0.01, 1.0, 0, 0)],
          floor_on="outside air"), "mass")])
def test_impossible_houses_are_refused(bad, text):
    with pytest.raises(ValueError, match=text):
        Building(**({"T_heat_night": 290.0} if bad.get("night") == "10" else {}) | bad)
