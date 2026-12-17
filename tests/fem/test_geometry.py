"""Geometry scripts (`hydrogen.fem.geometry`): names, parameters, channels, cache."""

from __future__ import annotations

import math

import pytest

from hydrogen import Model
from hydrogen.components.thermofluid.walls import FixedTemperature
from hydrogen.fem import FEMMesh, FEMModel, Field, Material
from hydrogen.fem.geometry import Geometry, GeometryError, Size, geometry, load_geometry

from .geometry_scripts import sand_tank


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setattr("hydrogen.plotting.local_results_path",
                        lambda sub, name: str(tmp_path / sub / name))


@pytest.mark.parametrize("values", [{}, {"n_pipes": 5, "d": 3.0, "h": 1.5}])
def test_regions_and_surfaces_follow_the_parameters(values):
    v = sand_tank.values(**values)
    d, h, n = v["d"], v["h"], v["n_pipes"]
    got = sand_tank.report(**values)
    heater = math.pi * 0.1 ** 2 * h / 2
    bores = n * math.pi * 0.05 ** 2
    assert got["regions"] == pytest.approx({
        "heater": heater,
        "sand": math.pi * d ** 2 / 4 * h - heater - bores * h,
        "insulation": math.pi * ((d + .4) ** 2 * (h + .4) - d ** 2 * h) / 4 - bores * 0.4})
    s, lid = got["surfaces"], math.pi * (d + .4) ** 2 / 4 - bores
    want = {"ground": lid, "outer": lid + math.pi * (d + .4) * (h + .4),
            "heater_skin": math.pi * 0.2 * h / 2 + 2 * math.pi * 0.01}
    for k in range(n):
        want |= {f"pipe_{k}": math.pi * 0.1 * h, f"pipe_{k}_ends": math.pi * 0.1 * 0.4}
    assert s == pytest.approx(want)


def test_extended_channel_in_one_region_keeps_its_ends_apart():
    @geometry
    def block(g):
        g.box("body", (1, 1, 3))
        g.channel("c", 0.2, (.5, .5, 1), (.5, .5, 2), extend=1)
        g.mesh_size(0.5)
    s = block.report()["surfaces"]
    assert (s["c"], s["c_ends"]) == pytest.approx((math.pi * .2, math.pi * .4))


def test_box_sides_tilted_channel_and_sphere():
    @geometry
    def block(g):
        g.box("body", (2, 1, 1), at=(-1, 0, 0))
        g.channel("c", 0.1, (-1, .5, .5), (1, .5, .5), segments=3)
        g.sphere("void", 0.3, at=(0, .2, .2), hole=True)
        for side in ("left", "right", "front", "back", "bottom", "top"):
            g.surface(side, of="body", side=side)
        g.mesh_size(0.3)
    s = block.report()["surfaces"]
    cap = 1 - math.pi * .05 ** 2
    assert s == pytest.approx({"left": cap, "right": cap, "front": 2, "back": 2, "bottom": 2,
                               "top": 2, "c": math.pi * .2, "void": math.pi * .09})


def test_mesh_has_the_names_and_is_cached(monkeypatch):
    fm = sand_tank.mesh()
    assert set(fm.regions) == {"sand", "insulation", "heater"}
    assert set(fm.surfaces) == set(sand_tank.report()["surfaces"])
    assert fm.surface_facets("heater_skin").size
    monkeypatch.setattr(FEMMesh, "_run_mesher", lambda *a: pytest.fail("meshed again"))
    assert sand_tank.mesh(d=2).describe() == fm.describe()
    with pytest.raises(pytest.fail.Exception):
        sand_tank.mesh(d=2.5)


def test_script_file_is_meshed_again_after_an_edit(tmp_path):
    text = ("from hydrogen.fem.geometry import Size, geometry\n@geometry\n"
            "def bar(g, a: Size('Length', 'm', 1, 9) = 2.0):\n"
            "    g.box('body', (a, 1, 1))\n    g.mesh_size(0.5)\n")
    path = tmp_path / "bar.py"
    path.write_text(text)
    old = load_geometry(path)
    assert set(old.mesh(a=3).surfaces) == {"outer"}
    path.write_text(text + "    g.surface('hot', of='body', side='left')\n")
    new = load_geometry(path)
    assert new.version != old.version
    assert set(new.mesh(a=3).surfaces) == {"outer", "hot"}


def test_check_builds_the_limits():
    assert sand_tank.check() == []

    @geometry
    def bad(g, r: Size("Hole diameter", "m", 0.1, 3) = 0.5):
        g.box("body", (1, 1, 1))
        g.cylinder("hole", r, 1, at=(.5, .5, 0), hole=True)
        g.mesh_size(0.5)
    (problem,) = bad.check()
    assert "'r': 3" in problem and "nothing is left of ['body']" in problem


@pytest.mark.parametrize("call, text", [
    (lambda: sand_tank.values(d=50), "outside 1 .. 10"),
    (lambda: sand_tank.values(n_pipes=2.5), "whole number"),
    (lambda: sand_tank.values(diameter=2), "no parameter"),
    (lambda: Geometry().surface("a", of="b"), "no shape 'b'"),
    (lambda: geometry(lambda g, d=1: None), "needs a description"),
])
def test_mistakes_are_explained(call, text):
    with pytest.raises(GeometryError, match=text):
        call()


def test_two_names_for_one_face():
    @geometry
    def block(g):
        g.box("body", (1, 1, 1))
        g.surface("a", of="body")
        g.surface("b", of="body", side="top")
        g.mesh_size(0.5)
    with pytest.raises(GeometryError, match="both claim"):
        block.report()


class _Tank(FEMModel):
    """Heat in the tank; its sizes are those of the script."""

    def __init__(self, **sizes):
        self.sizes = sand_tank.values(**sizes)
        super().__init__()

    def declare_mesh(self, comm):
        return sand_tank.mesh(comm, **self.sizes)

    def declare_materials(self):
        return {"sand": Material(rho=1600., cp=800., k=0.5),
                "heater": Material(rho=7900., cp=500., k=15.),
                "insulation": Material(rho=100., cp=800., k=0.05)}

    def declare_fields(self):
        return {"T": Field(initial=300.0, unit="K")}

    def declare_components(self):
        for name, c in sand_tank.channels(**self.sizes).items():
            self.add_interface_bundle(name, surface=name, partition=c.partition(), T_init=300.0)

    def declare_residual(self, f, v, m, D, dx, p):
        import ufl
        power = 1000.0 / self.region_volume("heater")
        return ((m.rho * m.cp * D(f.T) * v.T + m.k * ufl.inner(ufl.grad(f.T), ufl.grad(v.T))) * dx()
                - power * v.T * dx("heater"))

    def declare_outputs(self, f, m, dx, ds, p):
        return {"E": m.rho * m.cp * (f.T - 300.0) * dx()}


def test_fem_model_on_a_script():
    """1 kW into a tank whose pipe segments are held at 300 K: what is stored is
    what the heater gave less what the pipes took."""
    class Plant(Model):
        def declare_components(self):
            self.add_component("tank", _Tank(n_pipes=2))
            self.ports_ = [p for k in range(2) for p in self["tank"].bundle_ports(f"pipe_{k}")]
            for i in range(len(self.ports_)):
                self.add_component(f"sink_{i}", FixedTemperature(T_set=300.0))

        def declare_equations(self):
            for i, port in enumerate(self.ports_):
                self.connect(port, self[f"sink_{i}"].ports["heat"])
            return []

    m = Plant()
    m.instantiate(lambda_cache_dir=False)
    m.initialise()

    def taken():
        return sum(m.state_value(f"Plant.tank.pipe_{k}_Q_{i}") for k in range(2) for i in range(4))
    given, old = 0.0, taken()
    for _ in range(30):
        m.solve_dae_step(20000.0)
        m.next_step()
        new = taken()
        given += 20000.0 * (1000.0 + 0.5 * (old + new))
        old = new
    assert len(m.ports_) == 8 and old < -100.0
    assert m.state_value("Plant.tank.E") == pytest.approx(given, rel=1e-3)
