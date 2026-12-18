"""Sand battery component: geometry, physics, and its mesh and fields through
the host (serial and MPI)."""

from __future__ import annotations

import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import hydrogen as hd
from hydrogen.components.power.sand_battery import ProbePoint, SandBattery

AIR = {"fluid": "air", "disable_warnings": True, "backend": "BICUBIC&HEOS"}
SMALL = dict(d_sand=0.5, h_sand=0.5, t_insulation=0.1, n_pipes=2, d_pipe=0.05,
             n_rods=2, d_rod=0.04, n_segments=3, mesh_size=0.15, mesh_around=6,
             sand_k=5.0)        # conducts well: heat reaches the pipes within the run


@pytest.fixture(scope="module", autouse=True)
def _cache(tmp_path_factory):
    old = os.environ.get("HYDROGEN_LOCAL_RESULTS")
    os.environ["HYDROGEN_LOCAL_RESULTS"] = str(tmp_path_factory.mktemp("results"))
    yield
    if old is None:
        del os.environ["HYDROGEN_LOCAL_RESULTS"]
    else:
        os.environ["HYDROGEN_LOCAL_RESULTS"] = old


def _spec(power=500.0, **params):
    """Charge for 1 h, rest for 0.5 h with the valve shut, then blow air."""
    from hydrogen.serialization import SCHEMA_VERSION
    c, t = "hydrogen.control.", "hydrogen.thermofluid."
    probe = {"__type__": "ProbePoint", "name": "core", "r": 0.0, "angle": 0.0, "z": 0.25}
    return {
        "hydrogen_version": hd.__version__, "schema_version": SCHEMA_VERSION,
        "media": {"Air": AIR},
        "components": {
            "src": {"type": t + "PressureSource", "medium": "Air",
                    "params": {"p_source": 101625.0, "T_source": 293.15, "A": 0.005}},
            "valve": {"type": t + "Valve", "medium": "Air",
                      "params": {"D": 0.03, "Kv": 5.0, "flow_law": "gas", "opening": 0.0}},
            "battery": {"type": "hydrogen.power.SandBattery", "medium": "Air",
                        "params": {**SMALL, "probes": [probe], **params}},
            "sink": {"type": t + "PressureOutlet", "medium": "Air", "params": {}},
            "heat": {"type": c + "SmoothRamp", "params": {
                "height": -power, "duration": 300.0, "start_time": 3600.0, "offset": power}},
            "open": {"type": c + "SmoothRamp", "params": {
                "height": 1.0, "duration": 300.0, "start_time": 5400.0}},
        },
        "connections": [
            {"from": "src.outlet", "to": "valve.inlet"},
            {"from": "valve.outlet", "to": "battery.inlet"},
            {"from": "battery.outlet", "to": "sink.inlet"},
            {"from": "heat.y", "to": "battery.P_heat"},
            {"from": "open.y", "to": "valve.opening"}],
    }


RUN = dict(stop_time=9000.0, strategy={"name": "kencarp4", "tol_local": 1e-3, "atol": 1.0})


@pytest.fixture(scope="module")
def plant(_cache):
    m = hd.from_dict(_spec())
    m.instantiate(aditional_modules=m["battery"].medium.modules,
                  max_remove_trival_passes=5)
    m.initialise()
    m.run(dt=10.0, dt_start=10.0, dt_max=900.0, **RUN)
    return m


def test_mesh_matches_the_geometry(plant):
    bat = plant["battery"]
    solid = bat["solid"]
    assert set(solid.fmesh.regions) == {"sand", "insulation", "heater"}
    assert set(solid.fmesh.surfaces) == {"outer", "bore_0", "bore_1", "bore_ends"}
    circle = lambda d: math.pi * d * d / 4   # noqa: E731
    # an inscribed hexagon has 83 % of the circle's area
    rods = 2 * circle(0.04) * 0.8 * 0.5
    assert 0.75 * rods < solid.region_volume("heater") < rods
    sand = (circle(0.5) - 2 * circle(0.05)) * 0.5 - rods
    assert solid.region_volume("sand") == pytest.approx(sand, rel=0.08)
    total = (circle(0.7) - 2 * circle(0.05)) * 0.7
    assert solid.region_volume("insulation") == pytest.approx(total - sand - rods, rel=0.08)
    # the pipes exchange heat along the sand only, not where they pass the insulation
    from dolfinx import fem
    import ufl
    ds = ufl.Measure("ds", domain=solid.mesh, subdomain_data=solid.fmesh.facet_tags)
    x = ufl.SpatialCoordinate(solid.mesh)
    for name, length in (("bore_0", 0.5), ("bore_ends", 2 * 2 * 0.1)):
        tags = solid.fmesh.surface_tags(name)
        area = fem.assemble_scalar(fem.form(1.0 * ds(tags)))
        assert area == pytest.approx(6 * 0.025 * length, rel=0.02)     # hexagonal pipes
    below = fem.assemble_scalar(fem.form(
        ufl.conditional(ufl.lt(x[2], -1e-9), 1.0, 0.0) * ds(solid.fmesh.surface_tags("bore_0"))))
    assert below == pytest.approx(0.0, abs=1e-12)
    assert all(len(solid.bundle_ports(f"bore_{k}")) == 3 for k in range(2))


def test_energy_balance_over_charge_rest_and_discharge(plant):
    t = np.asarray(plant.record["time"])
    s = {n: np.asarray(plant.series(f"battery.{n}"))
         for n in ("P_heat", "Q_gas", "Q_loss", "E_stored", "T_out", "T_heater",
                   "T_sand", "m_dot_in")}
    net = s["P_heat"] - s["Q_gas"] - s["Q_loss"]
    put_in = float(np.sum(0.5 * (net[1:] + net[:-1]) * np.diff(t)))
    # (the trapezoid through the recorded points is the error here)
    assert s["E_stored"][-1] - s["E_stored"][0] == pytest.approx(put_in, rel=0.01)
    assert s["E_stored"].max() > 0.95 * 500.0 * 3600.0
    rest = (t > 3600.0) & (t < 5300.0)
    assert np.abs(s["Q_gas"][rest]).max() < 0.1 and np.abs(s["m_dot_in"][rest]).max() < 1e-6
    assert s["Q_gas"][-1] > 2.0 and s["T_out"][-1] > 294.0
    assert s["T_heater"].max() > s["T_sand"].max() + 5.0


def test_nothing_is_colder_than_the_air(plant):
    T = plant["battery"]["solid"].fields["T"].x.array
    # once the segments reached into the insulation this was far below 0 degC
    assert T.min() > 293.15 - 3.0


def test_symmetric_pipes_take_the_same_heat(plant):
    heat = [sum(np.asarray(plant.series(f"solid.bore_{k}_Q_{i}"))[-1] for i in range(3))
            for k in range(2)]
    assert heat[0] == pytest.approx(heat[1], rel=0.05)


def test_the_mesh_is_made_once_per_geometry(plant):
    from hydrogen.components.power._sand_battery_field import _cached_mesh
    from mpi4py import MPI
    kw = plant["battery"].mesh_kwargs()
    t0 = time.time()
    again = _cached_mesh(MPI.COMM_SELF, kw, plant["battery"].MESH_VERSION)
    assert time.time() - t0 < 2.0
    assert again.mesh.geometry.x.shape == plant["battery"]["solid"].mesh.geometry.x.shape


@pytest.mark.parametrize("change, says", [
    (dict(pipe_ring=1.0), "does not fit"),
    (dict(n_pipes=8, pipe_ring=0.1), "overlap"),
    (dict(rod_length=1.0), "rod_length"),
    (dict(d_sand=0.0), "d_sand"),
    (dict(rod_fins=4, rod_fin_length=0.2), "does not fit"),
    (dict(pipe_fins=60), "fins of a pipe"),
    (dict(slice_only=True, rod_angle=10.0, rod_ring=0.8), "common plane"),
    (dict(probes=[ProbePoint("a", 0.125, 0.0, 0.2)]), "inside a pipe"),
    (dict(probes=[ProbePoint("a", 9.0)]), "outside"),
    (dict(probes=[ProbePoint("sand")]), "already used"),
    (dict(probes=[ProbePoint("a", 0.0, 0.0, 0.2), ProbePoint("a", 0.1, 90.0, 0.2)]),
     "different"),
])
def test_bad_geometry_is_refused_with_a_reason(change, says):
    with pytest.raises(ValueError, match=says):
        SandBattery(hd.CoolPropMedium("air", disable_warnings=True), **{**SMALL, **change})


def _drive(workers):
    """The plant on a host, read like a viewer does: during and after the run."""
    svc = hd.start_host(workers=workers)
    out = {}
    try:
        spec = _spec()
        sysp = svc.load_dict(spec)
        sysp.instantiate(max_remove_trival_passes=5)
        blocks = sysp.fem_blocks()
        out["mesh"] = sysp.fem_mesh("battery.solid")
        assert blocks["battery.solid"]["fields"]["T"] == {
            "unit": "K", "mesh": "", "components": 1}
        for attempt in range(2):              # a second run starts a new history
            sysp.initialise(n=1)
            sysp.run(adaptive={"dt_start": 10.0, "dt_max": 900.0}, stream=True, **RUN)
            done, during = None, 0
            while done is None:
                during += len(sysp.fem_snapshots("battery.solid")["times"]) > 0
                sysp.fem_field("battery.solid", "T")
                done = next((e for e in sysp.poll_events()
                             if e.get("type") in ("done", "error")), None)
            assert done["type"] == "done" and during > 0, done
        snaps = sysp.fem_snapshots("battery.solid")
        series = sysp.get_series(["battery.T_core", "battery.T_heater"])
        n = len(snaps["times"])               # (the record keeps both runs)
        assert snaps["times"][:2] == [0.0, 10.0]
        assert snaps["times"] == pytest.approx(series["time"][-n:]), "one per step"
        out["first"] = sysp.fem_field("battery.solid", "T", 0)
        out["last"] = sysp.fem_field("battery.solid", "T")
        # a copy kept by a viewer: newest first, nothing twice, the same values
        news = sysp.fem_history("battery.solid", "T")
        assert news["times"] == snaps["times"] and news["got"][0] == snaps["times"][-1]
        assert sorted(news["got"]) == snaps["times"]
        row = dict(zip(news["got"], news["values"]))
        for which, i in (("first", 0), ("last", -1)):
            assert np.array_equal(row[snaps["times"][i]], out[which]["values"])
        known = dict(version=news["version"], after=snaps["times"][-1])
        none = sysp.fem_history("battery.solid", "T", **known)
        assert none["got"] == [] and none["values"] is None
        old = sysp.fem_history("battery.solid", "T", times=snaps["times"][1:2], **known)
        assert old["got"] == snaps["times"][1:2]
        out["series"] = {k.split(".")[-1]: v for k, v in series["series"].items()}
        with pytest.raises(Exception, match="no field"):
            sysp.fem_field("battery.solid", "nope")
    finally:
        svc.shutdown()
    return out


def test_valve_opens_onto_hot_sand(_cache):
    """The rates at the opening carry more round-off than the Newton tolerance;
    that must not be taken for non-convergence, which no smaller step cures."""
    spec = _spec(power=0.0, T_init=600.0, d_pipe=0.025, n_pipes=8, n_segments=4,
                 d_rod=0.02, pipe_ring=0.7, rod_ring=0.3)
    spec["components"]["valve"]["params"]["Kv"] = 10.0
    spec["components"]["src"]["params"]["p_source"] = 104325.0
    spec["components"]["open"] = {"type": "hydrogen.control.Ramp", "params": {
        "height": 1.0, "duration": 5.0, "start_time": 100.0}}
    m = hd.from_dict(spec)
    m.instantiate(aditional_modules=m["battery"].medium.modules, max_remove_trival_passes=5)
    m.initialise()
    m.run(dt=10.0, dt_start=10.0, dt_max=900.0, **{**RUN, "stop_time": 106.0})
    assert m.series("battery.T_out")[-1] > 350.0
    assert len(m.record["time"]) < 60


FINS = dict(n_pipes=4, n_rods=2, d_pipe=0.04, d_rod=0.02, pipe_ring=0.6, rod_ring=0.3,
            rod_angle=45.0, rod_fins=4, rod_fin_length=0.02, pipe_fins=6,
            probes=[{"__type__": "ProbePoint", "name": "core", "r": 0.0, "angle": 0.0,
                     "z": 0.25},
                    {"__type__": "ProbePoint", "name": "side", "r": 0.2, "angle": 200.0,
                     "z": 0.2}],
            pipe_fin_length=0.015, mesh_around=6, mesh_fins=0.02)


def _run(**params):
    m = hd.from_dict(_spec(**params))
    m.instantiate(aditional_modules=m["battery"].medium.modules, max_remove_trival_passes=5)
    m.initialise()
    m.run(dt=10.0, dt_start=10.0, dt_max=900.0, **RUN)
    return m


def _balance(m):
    """(heat put in, heat stored) [J]"""
    t = np.asarray(m.record["time"])
    net = np.asarray(m.series("battery.P_heat")) - np.asarray(
        m.series("battery.Q_gas")) - np.asarray(m.series("battery.Q_loss"))
    e = m.series("battery.E_stored")
    return float(np.trapezoid(net, t)), e[-1] - e[0]


@pytest.mark.timeout(300)
def test_fins_spread_the_heat_and_a_slice_gives_the_whole(_cache):
    whole, part = _run(**FINS), _run(**FINS, slice_only=True)
    bare = _run(**{**FINS, "rod_fins": 0, "pipe_fins": 0})
    solid, cut = whole["battery"]["solid"], part["battery"]["solid"]
    circle = lambda d: math.pi * d * d / 4   # noqa: E731
    fins = (4 * ((circle(0.05) - circle(0.04)) * 0.5 + 6 * 0.015 * 0.005 * 0.45)
            + 2 * ((circle(0.03) - circle(0.02)) * 0.4 + 4 * 0.02 * 0.005 * 0.4))
    assert solid.region_volume("fins") == pytest.approx(fins, rel=0.08)   # (hexagonal pipes)
    assert part["battery"]._parts == 4 and "mirror" in cut.fmesh.surfaces
    assert len(cut.view_copies()) == 4 and not solid.view_copies()
    for region in ("sand", "insulation", "heater", "fins"):
        assert cut.region_volume(region) == pytest.approx(
            solid.region_volume(region), rel=0.08)
    # one channel for each pipe of the slice, counting as its mirror images
    assert [part["battery"][f"pipe_{k}"]["count"].value
            for k in range(len(part["battery"]._pipes))] == [4.0]
    assert sum(part.series(f"battery.solid.bore_0_Q_{i}")[-1] for i in range(3)) == \
        pytest.approx(-part.series("battery.Q_gas")[-1], rel=1e-6)
    for m in (whole, part):
        put_in, stored = _balance(m)
        assert stored == pytest.approx(put_in, rel=0.01)

    def last(m, name):
        return m.series(f"battery.{name}")[-1]
    for name, rel in (("E_stored", 0.01), ("Q_gas", 0.05), ("m_dot_in", 0.01),
                      ("Q_loss", 0.12)):      # (coarse: the round outside differs)
        assert last(part, name) == pytest.approx(last(whole, name), rel=rel), name
    for name in ("T_sand", "T_out", "T_core", "T_side"):
        assert last(part, name) == pytest.approx(last(whole, name), abs=1.5), name
    hottest = [max(m.series("battery.T_heater")) for m in (whole, part, bare)]
    assert hottest[1] == pytest.approx(hottest[0], abs=2.0)
    assert hottest[2] > hottest[0] + 5.0


@pytest.mark.parametrize("n_pipes, n_rods, rod_angle, parts, counts", [
    (8, 4, None, 8, [4, 4]), (8, 4, 22.5, 8, [8]), (6, 6, None, 12, [6]),
    (8, 6, None, 4, [2, 2, 4]), (3, 2, 0.0, 2, [1, 2]), (1, 1, None, 2, [1])])
def test_a_pipe_of_the_slice_stands_for_its_mirror_images(n_pipes, n_rods, rod_angle, parts,
                                                          counts):
    b = SandBattery(hd.CoolPropMedium("air", disable_warnings=True), **{
        **SMALL, "n_pipes": n_pipes, "n_rods": n_rods, "rod_angle": rod_angle,
        "pipe_ring": 0.7, "rod_ring": 0.3, "slice_only": True})
    assert b._parts == parts and sorted(c for _, c in b._pipes) == counts
    assert sum(counts) == n_pipes


def _bodies(positions, fins):
    """Centres and fin tips, the first fin pointing away from the axis."""
    out = []
    for x, y in positions:
        a = math.atan2(y, x)
        out += [(x, y)] + [(x + 0.01 * math.cos(a + 2 * math.pi * k / fins),
                            y + 0.01 * math.sin(a + 2 * math.pi * k / fins))
                           for k in range(fins)]
    return np.array(out)


def _same(a, b):
    d = np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1))
    return d.min(axis=0).max() < 1e-9 and d.min(axis=1).max() < 1e-9


@pytest.mark.parametrize("rod_angle", [None, 0.0, 22.5, 17.0])
def test_every_slice_unfolds_into_the_whole_battery(rod_angle):
    """Also 3 pipes with 2 rods, which share one plane only.  What is refused has
    no mirror plane at all."""
    medium, refused = hd.CoolPropMedium("air", disable_warnings=True), 0
    for n_pipes in range(1, 10):
        for n_rods in range(1, 7):
            params = dict(n_pipes=n_pipes, n_rods=n_rods, rod_angle=rod_angle, d_sand=2.0,
                          d_pipe=0.01, d_rod=0.01, pipe_ring=0.8, rod_ring=0.3)
            whole = SandBattery(medium, **params)
            pipes, rods = (_bodies(whole.pipe_positions(), 3),
                           _bodies(whole.rod_positions(), 4))
            planes = 0
            for j in range(n_pipes):
                c, s = (f(2 * math.pi * j / n_pipes) for f in (math.cos, math.sin))
                planes += all(_same(q @ np.array([[c, s], [s, -c]]), q) for q in (pipes, rods))
            try:
                part = SandBattery(medium, slice_only=True, **params)
            except ValueError as exc:
                assert "common plane" in str(exc) and not planes
                refused += 1
                continue
            copies = np.array(part.slice_copies())[:, :2, :2]
            assert len(copies) == part._parts == 2 * planes      # the smallest slice
            for mine, all_ in ((_bodies([p for p, _ in part._pipes], 3), pipes),
                               (_bodies(part._rods, 4), rods)):
                assert _same(np.vstack([mine @ m.T for m in copies]), all_)
            assert sum(count for _, count in part._pipes) == n_pipes
    assert (refused > 0) == (rod_angle in (22.5, 17.0))


def test_probes_are_mirrored_into_the_slice():
    b = SandBattery(hd.CoolPropMedium("air", disable_warnings=True), **{
        **SMALL, "n_pipes": 8, "n_rods": 4, "pipe_ring": 0.7, "rod_ring": 0.3,
        "slice_only": True})                         # 0 to 45 degrees
    for angle, inside in ((10, 10), (80, 10), (95, 5), (-20, 20), (225, 45), (360, 0)):
        x, y, z = b.probe_position(ProbePoint("a", 0.2, angle, 0.3))
        assert math.hypot(x, y) == pytest.approx(0.2) and z == 0.3
        assert math.degrees(math.atan2(y, x)) == pytest.approx(inside, abs=1e-6)


def test_a_bare_whole_battery_keeps_its_cached_mesh():
    b = SandBattery(hd.CoolPropMedium("air", disable_warnings=True), **SMALL)
    assert set(b.mesh_kwargs()) == {"d_sand", "h_sand", "t_ins", "pipes", "d_pipe", "n_seg",
                                    "rods", "d_rod", "l_rod", "mesh_size", "n_around"}


def test_two_batteries_each_have_their_own_fields(_cache):
    from hydrogen.ui.introspect import fem_fields
    spec = _spec()
    parts = spec["components"]
    second = parts["second"] = {**parts["battery"],
                                "params": {**parts["battery"]["params"], "h_sand": 0.4}}
    spec["connections"] = [c for c in spec["connections"] if c["to"] != "sink.inlet"] + [
        {"from": "battery.outlet", "to": "second.inlet"},
        {"from": "second.outlet", "to": "sink.inlet"},
        {"from": "off.y", "to": "second.P_heat"}]
    parts["off"] = {"type": "hydrogen.control.Constant", "params": {"k": 0.0}}
    svc = hd.start_host()
    try:
        sysp = svc.load_dict(spec)
        sysp.instantiate(max_remove_trival_passes=5)
        blocks = sysp.fem_blocks()
        declared = fem_fields("second", second["type"], "Air", second["params"])
        assert set(blocks) == {"battery.solid", "second.solid"} and set(declared) < set(blocks)
        (name, says), = declared["second.solid"]["fields"].items()
        assert blocks["second.solid"]["fields"][name]["unit"] == says["unit"]
        sysp.initialise(n=1)
        sysp.run(adaptive={"dt_start": 10.0, "dt_max": 900.0}, stream=True,
                 **{**RUN, "stop_time": 3600.0})
        done = None
        while done is None:
            time.sleep(0.05)
            done = next((e for e in sysp.poll_events()
                         if e.get("type") in ("done", "error")), None)
        assert done["type"] == "done", done
        assert all(sysp.fem_snapshots(b)["times"][-1] == pytest.approx(3600.0) for b in blocks)
        height, hottest = {}, {}
        for b in blocks:
            height[b] = sysp.fem_mesh(b)["points"][:, 2].max()
            hottest[b] = sysp.fem_field(b, "T")["values"].max()
    finally:
        svc.shutdown()
    assert height["battery.solid"] - height["second.solid"] == pytest.approx(0.1, abs=1e-5)
    assert hottest["battery.solid"] > 320 and hottest["second.solid"] == pytest.approx(293.15, abs=1)


def _check_view(out):
    mesh, last = out["mesh"], out["last"]
    pts, T = mesh["points"], last["values"]
    assert len(T) == len(pts) and mesh["regions"] == ["sand", "insulation", "heater"]
    assert mesh["cells"].max() == len(pts) - 1 and mesh["cells"].min() == 0
    assert sorted(mesh["surfaces"]) == ["bore_0", "bore_1", "bore_ends", "outer"]
    # the facets of pipe 0 lie on its wall, along the sand
    on = pts[np.unique(mesh["facets"][mesh["surface"] == mesh["surfaces"].index("bore_0")])]
    assert np.hypot(on[:, 0] - 0.125, on[:, 1]) == pytest.approx(0.025, abs=1e-5)
    assert on[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert on[:, 2].max() == pytest.approx(0.5, abs=1e-6)
    assert mesh["dofs"] == {"T": {"dofs": len(pts), "element": "Lagrange 1", "region": ""}}
    # its wall is split into equal pieces, in the order of the pipe's segments
    patches = mesh["patches"]
    assert len(patches) == 2 * 3
    centres = pts[mesh["facets"]].mean(axis=1)
    for k, p in enumerate(patches):
        assert p["to"] == f"battery.pipe_{k // 3}.wall_{k % 3}"
        assert (p["bundle"], p["segment"]) == (f"bore_{k // 3}", k % 3)
        z = centres[mesh["patch"] == k][:, 2]
        assert z.min() >= 0.5 / 3 * (k % 3) - 1e-6 and z.max() <= 0.5 / 3 * (k % 3 + 1) + 1e-6
        assert p["area"] == pytest.approx(6 * 0.025 * 0.5 / 3, rel=0.02)
    assert out["first"]["values"] == pytest.approx(293.15)
    # the values belong to their points: hot in the rods, probe value at the core
    rods = np.unique(mesh["cells"][mesh["region"] == 2])
    assert T[rods].mean() == pytest.approx(out["series"]["T_heater"][-1], abs=5.0)
    # positive volumes: the node order is VTK's
    a, b, c, d = (pts[mesh["cells"][:, i]].astype(float) for i in range(4))
    vol = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6
    assert np.abs(vol).sum() == pytest.approx(
        (math.pi / 4 * 0.7 ** 2 - 2 * math.pi / 4 * 0.05 ** 2) * 0.7, rel=0.05)


def test_mesh_and_fields_through_the_host():
    _check_view(_drive(1))


def test_two_ranks_show_the_same_mesh_and_fields():
    if not Path(sys.executable).with_name("mpirun").exists() and not shutil.which("mpirun"):
        pytest.skip("mpirun not available")
    one, two = _drive(1), _drive(2)
    _check_view(two)

    def ordered(out):
        p = np.round(out["mesh"]["points"], 5)
        k = np.lexsort(p.T)
        return p[k], out["last"]["values"][k]

    (p1, T1), (p2, T2) = ordered(one), ordered(two)
    assert p1 == pytest.approx(p2, abs=1e-5)
    assert T1 == pytest.approx(T2, abs=1.0)


def test_a_full_recorder_thins_out_and_still_covers_the_run(plant):
    from hydrogen.fem.view import FieldRecorder
    rec = FieldRecorder(plant["battery"]["solid"])
    n = len(rec.meshes[""]["points"])
    rec.max_bytes = 10 * 4 * n
    solid = plant["battery"]["solid"]
    for t in range(200):
        solid.fields["T"].x.array[:] = float(t)
        rec.record(float(t))
    assert 5 <= len(rec.times) <= 11 and rec.times[0] == 0.0
    assert rec.times[-1] > 150 and np.diff(rec.times).max() < 80
    assert rec._file.seek(0, 2) <= 11 * 4 * n, "places in the file are used again"
    for k, t in enumerate(rec.times):
        got = rec.read("T", k)
        assert got["time"] == t and np.all(got["values"] == t)


def _mesh_job(tmp_path, out, **change):
    """Start ``prepare_job`` for a small battery; its caches are in ``tmp_path``."""
    import json
    import os
    import subprocess
    import sys
    spec = {**_spec(), "connections": []}
    battery = spec["components"]["battery"]
    battery["params"] = {**battery["params"], **change}
    spec["components"] = {"battery": battery}
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "hydrogen.service.prepare_job", str(out)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True,
        env={**os.environ, "HYDROGEN_LOCAL_RESULTS": str(tmp_path)})
    proc.stdin.write(json.dumps(spec))
    proc.stdin.close()
    return proc


def test_mesh_job_reports_and_shares_its_mesh(tmp_path, plant):
    from hydrogen.service.prepare_job import read_mesh_file
    # two at once: one makes the mesh, the other waits and repeats its messages
    jobs = [_mesh_job(tmp_path, tmp_path / f"{i}.npz") for i in (0, 1)]
    said = [j.stdout.read() for j in jobs]
    assert [j.wait() for j in jobs] == [0, 0], said
    assert all("Meshing 1D" in s and "Done" in s for s in said), said
    assert sum("Waiting for another" in s for s in said) <= 1
    (block, mesh), (_, other) = (read_mesh_file(tmp_path / f"{i}.npz") for i in (0, 1))
    assert block == "battery.solid" and np.array_equal(mesh["cells"], other["cells"])
    assert len(mesh["cells"]) == plant["battery"]["solid"].mesh.topology.index_map(3).size_local
    assert len(mesh["patches"]) == 6 and mesh["dofs"]["T"]["dofs"] == len(mesh["points"])
    assert "Meshing" not in _mesh_job(tmp_path, tmp_path / "2.npz").stdout.read()     # kept

    bad = _mesh_job(tmp_path, tmp_path / "3.npz", d_pipe=0.4)
    assert "FAILED: " in bad.stdout.read() and bad.wait() == 1


def test_a_killed_mesh_job_leaves_nothing_behind(tmp_path):
    import os
    import signal
    first = _mesh_job(tmp_path, tmp_path / "a.npz", mesh_around=24)
    for line in first.stdout:
        if "Meshing 1D" in line:
            break
    os.killpg(first.pid, signal.SIGKILL)
    first.wait()
    again = _mesh_job(tmp_path, tmp_path / "a.npz", mesh_around=24)
    said = again.stdout.read()
    assert again.wait() == 0 and "Waiting" not in said and "Meshing 1D" in said


def test_surroundings_by_signal_give_the_same_battery(plant):
    """A room temperature wired in does what the parameter does."""
    spec = _spec(ambient_signal=True)
    spec["components"]["room"] = {"type": "hydrogen.control.Constant", "params": {"k": 293.15}}
    spec["connections"].append({"from": "room.y", "to": "battery.T_ambient"})
    m = hd.from_dict(spec)
    m.instantiate(aditional_modules=m["battery"].medium.modules, max_remove_trival_passes=5)
    m.initialise()
    m.run(dt=10.0, dt_start=10.0, dt_max=900.0, **RUN)
    for name in ("E_stored", "Q_loss", "T_sand"):
        assert m.series(f"battery.{name}")[-1] == pytest.approx(
            plant.series(f"battery.{name}")[-1], rel=1e-3), name


def test_a_warmer_room_cools_the_battery_less():
    def loss(T):
        spec = _spec(power=0.0, ambient_signal=True, T_init=373.15)
        spec["components"]["room"] = {"type": "hydrogen.control.Ramp", "params": {
            "offset": 293.15, "height": T - 293.15, "duration": 60.0}}
        spec["connections"].append({"from": "room.y", "to": "battery.T_ambient"})
        m = hd.from_dict(spec)
        m.instantiate(aditional_modules=m["battery"].medium.modules, max_remove_trival_passes=5)
        m.initialise()
        m.run(dt=10.0, dt_start=10.0, dt_max=900.0, **{**RUN, "stop_time": 3600.0})
        return m.series("battery.Q_loss")[-1]
    cool, warm = loss(293.15), loss(333.15)
    assert 0 < warm < 0.8 * cool
