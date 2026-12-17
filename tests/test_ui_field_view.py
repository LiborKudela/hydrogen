"""The UI's 3-D view, on a small synthetic mesh: no host and no dolfinx."""

from __future__ import annotations

import json
import sys
import threading
import time
import types

import numpy as np
import pytest

pytest.importorskip("PySide6")

from hydrogen.ui.qt import QtCore, QtGui, QtWidgets  # noqa: E402
from hydrogen.ui import field_view as fv  # noqa: E402
from hydrogen.ui.plots import PlotItem, content_from_dict, make_content  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _box(n=5):
    """Tetrahedra filling the unit cube; region 1 is the half x > 0.5."""
    g = np.linspace(0, 1, n)
    pts = np.array([(x, y, z) for z in g for y in g for x in g], np.float32)
    cells = []
    for k in range(n - 1):
        for j in range(n - 1):
            for i in range(n - 1):
                v = [i + a + n * (j + b) + n * n * (k + c)
                     for c in (0, 1) for b in (0, 1) for a in (0, 1)]
                cells += [[v[0], v[a], v[b], v[7]] for a, b in
                          ((1, 3), (3, 2), (2, 6), (6, 4), (4, 5), (5, 1))]
    cells = np.array(cells, np.int32)
    region = (pts[cells].mean(axis=1)[:, 0] > 0.5).astype(np.int32)
    faces = np.sort(np.concatenate([np.delete(cells, i, axis=1) for i in range(4)]), axis=1)
    low = faces[(pts[faces][:, :, 2] == 0).all(axis=1)]
    high = faces[(pts[faces][:, :, 2] == 1).all(axis=1)]
    return {"points": pts, "cells": cells, "region": region,
            # (their points in any order, as meshes have them)
            "facets": np.concatenate([low, high])[:, ::-1],
            "surface": np.repeat([0, 1], [len(low), len(high)]),
            "surfaces": ["bottom", "top"],
            # the bottom is split in two along x
            "patch": np.concatenate([(pts[low].mean(axis=1)[:, 0] > 0.5).astype(int),
                                     np.full(len(high), -1)]),
            "patches": [{"bundle": "wall", "segment": 0, "area": 0.5},
                        {"bundle": "wall", "segment": 1, "area": 0.5, "to": "pipe.wall_1"}],
            "dofs": {"T": {"dofs": len(pts), "element": "Lagrange 1", "region": ""}},
            "cell_type": "tetrahedron", "regions": ["cold", "hot"]}


MESH = _box()


def _state(index=0, values=True, count=3):
    v = (300.0 + 100.0 * MESH["points"][:, 0] + index).astype(np.float32)
    return {"status": "ok", "block": "b", "field": "T", "unit": "K", "mesh": MESH,
            "blocks": {"b": {"fields": {"T": {"unit": "K", "mesh": "", "components": 1}}}},
            "version": 1, "count": count, "index": index, "time": 3600.0 * index,
            "values": v if values else None, "mesh_key": ("b", "")}


def _view(state=None, **settings):
    v = fv.FieldView.from_dict({"cut": "none", **settings})
    v.resize(300, 300)
    v.show_state(state or _state())
    return v


def _image(view, size=(160, 160)):
    pytest.importorskip("pyvista")
    return np.asarray(view.draw(size)).astype(int)


def test_the_field_is_drawn_and_cut_open(app):
    v = _view()
    whole = _image(v)
    covered = lambda im: (np.abs(im - im[0, 0]).sum(axis=2) > 12).mean()  # noqa: E731
    assert covered(whole) > 0.2
    v.set_setting("cut", "x")
    half = _image(v)
    assert 0.05 < covered(half) < covered(whole)
    v.set_setting("cut_at", 0.8)
    assert covered(_image(v)) < covered(half)
    v.set_setting("cut_keep", False)
    assert covered(_image(v)) > 0.01
    v.dispose()


def _drawn(view):
    """Cells on show, and the points they have on each side of x = 0.45."""
    _image(view)
    x = [np.asarray(a.mapper.dataset.points)[:, 0]
         for a in view.scene.plotter.actors.values()]
    return np.concatenate(x)


@pytest.mark.parametrize("by", [None, "regions", "surfaces", "segments"])
def test_a_crinkle_cut_shows_whole_cells(app, by):
    """Cells of the box are 0.25 wide, so the plane x = 0.45 goes through some."""
    key = "crinkle" if by is None else "crinkle_mesh"
    v = _view(cut="x", cut_at=-0.1 / 0.998, mesh_only=by is not None,
              mesh_by=by or "regions", **{key: False})
    flat = _drawn(v)
    assert flat.min() == pytest.approx(0.45, abs=1e-6) and flat.max() == 1
    v._set_crinkle(True)
    assert v.settings[key] and v._c_crinkle.isChecked()
    crinkled = _drawn(v)                     # only points of the mesh
    assert set(np.unique(crinkled)) <= {0.25, 0.5, 0.75, 1.0} and crinkled.min() == 0.25
    v.set_setting("cut_keep", False)         # only the cells the plane meets
    assert set(np.unique(_drawn(v))) == {0.25, 0.5}
    v._set_crinkle(False)
    assert np.allclose(_drawn(v), 0.45)
    v.dispose()


def test_the_mesh_and_the_fields_keep_their_own_kind_of_cut(app):
    v = _view(cut="x")
    assert not v._c_crinkle.isChecked()
    v._c_crinkle.click()
    assert v.settings["crinkle"]
    v._choose("regions", "")
    v._c_crinkle.click()
    assert v.settings["crinkle"] and not v.settings["crinkle_mesh"]
    v.set_setting("cut", "none")
    assert not v._c_crinkle.isEnabled()
    v.dispose()


def test_a_flat_cut_of_the_mesh_names_what_is_pointed_at(app):
    v = _view(cut="y", mesh_only=True, crinkle_mesh=False)
    _image(v)
    assert v.scene.pick(80, 80)[1] in MESH["regions"]
    v._choose("surfaces", "")
    _image(v)
    assert v.scene.pick(80, 80)[1] == fv.UNTAGGED
    v._toggle_part(fv.UNTAGGED, False)
    _image(v)
    assert (v.scene.pick(80, 80) or ("", "top"))[1] != fv.UNTAGGED
    v.dispose()


@pytest.mark.parametrize("mesh_only", [False, True])
def test_perspective_keeps_the_size_and_zooms_without_entering(app, mesh_only):
    v = _view(mesh_only=mesh_only, cut="y")
    flat, cam = _image(v), v.scene.plotter.camera

    def height():
        """Of the line through the middle of the body, in the picture."""
        out = []
        for z in (0.4, 0.6):
            v.scene.plotter.renderer.SetWorldPoint(0.5, 0.5, z, 1)
            v.scene.plotter.renderer.WorldToDisplay()
            out.append(v.scene.plotter.renderer.GetDisplayPoint()[1])
        return out[1] - out[0]

    size = height()
    v._c_perspective.click()
    assert v.settings["perspective"] and np.abs(_image(v) - flat).max() > 30
    assert height() == pytest.approx(size, rel=0.01)
    v.scene.zoom(8)
    _image(v)
    assert height() == pytest.approx(8 * size, rel=0.02)
    assert np.linalg.norm(np.subtract(cam.position, cam.focal_point)) > 3
    v.scene.zoom(1 / 80)                     # far out: no wide angle
    _image(v)
    assert cam.view_angle < 31 and height() == pytest.approx(size / 10, rel=0.02)
    again = _view(**json.loads(json.dumps(v.to_dict())))
    assert np.abs(_image(again) - _image(v)).mean() < 1.0
    v.scene.zoom(10)
    v.set_setting("perspective", False)
    assert np.abs(_image(v) - flat).mean() < 1.0
    v.dispose(), again.dispose()


def test_turning_keeps_the_data_and_the_camera_is_saved(app):
    v = _view()
    before = _image(v)
    v.scene.rotate(40, 10)
    v.scene.zoom(1.3)
    v.redraw(camera_only=True)
    after = _image(v)
    assert np.abs(after - before).max() > 30
    again = _view(**json.loads(json.dumps(v.to_dict())))     # as a project file does
    assert again.settings["camera"] == v.scene.camera()
    assert np.abs(_image(again) - after).mean() < 1.0
    v.dispose(), again.dispose()


def test_pointing_at_the_body_reads_the_value_there(app):
    v = _view(celsius=False)
    _image(v)
    (x, _y, _z), value = v.scene.pick(80, 80)
    assert value == pytest.approx(300.0 + 100.0 * x, abs=0.5)
    assert v.scene.pick(1, 1) is None
    v.set_setting("mesh_only", True)
    _image(v)
    assert v.scene.pick(80, 80)[1] in ("cold", "hot")
    v.dispose()


def test_mesh_coloured_by_surface_tags(app):
    v = _view()
    v._choose("surfaces", "")
    _image(v)
    assert [n for n, _ in v.legend()] == ["bottom", "top", "no tag"]
    surf = v.scene._body(())[2]
    tag = v.scene._labels(surf, {**v.settings, "mesh_by": "surfaces"})[0]
    z = surf.cell_centers().points[:, 2]
    assert (tag[z < 1e-6] == 0).all() and (tag[z > 1 - 1e-6] == 1).all()
    assert (tag[(z > 1e-6) & (z < 1 - 1e-6)] == -1).all()
    v.scene.rotate(0, 60)                      # look from above: at the top
    v.redraw(camera_only=True)
    _image(v)
    assert v.scene.pick(80, 80)[1] == "top"
    v._toggle_part("top", False)            # hidden: what is under it shows
    _image(v)
    assert v.scene.pick(80, 80)[1] in ("bottom", "no tag")
    assert "top" not in [n for n, _ in v.legend()]
    assert _view(**json.loads(json.dumps(v.to_dict()))).settings["mesh_by"] == "surfaces"
    v._choose("regions", "")
    _image(v)
    assert v.scene.pick(80, 80)[1] in ("cold", "hot")
    v.dispose()


def test_mesh_coloured_by_pipe_segment(app):
    v = _view(mesh_only=True, mesh_by="segments")
    _image(v)
    assert [n for n, _ in v.legend()] == ["segment 0", "segment 1", "not coupled"]
    assert "2 segments on 1 surfaces, 5000 to 5000 cm² each" in v._caption()
    v.scene.rotate(0, -400)                    # from below
    v.redraw(camera_only=True)
    _image(v)
    seen = {(v.scene.pick(x, y) or ("", ""))[1]
            for x in range(20, 150, 10) for y in range(20, 150, 10)}
    assert {s for s in seen if "wall" in s} == {"wall, segment 0 (of 2), 5000 cm²",
                    "wall, segment 1 (of 2), 5000 cm², joined to pipe.wall_1"}
    assert v.mesh_parts() == ["wall", "not coupled"]
    v._toggle_part("not coupled", False)
    v._toggle_part("wall", False)
    _image(v)
    assert v.scene.pick(80, 80) is None        # nothing left
    v.dispose()


def test_mesh_information(app):
    info = dict(fv.mesh_info(MESH))
    assert info["Elements"] == "384 tetrahedra" and info["Points"] == "125"
    assert info["  hot"] == "192, 0.5 m³"
    assert info["DOFs of T"] == "125 (Lagrange 1)"
    assert info["Longest edge"].startswith("0.433 to 0.433 m")
    v = _view(mesh_only=True)
    v.set_editing(True)
    assert "384 tetrahedra" in v._c_info.text() and v._c_cmap.isHidden()
    v._choose("b", "T")
    assert v._c_info.isHidden() and not v._c_cmap.isHidden()
    v.dispose()


def test_caption_gives_the_extremes_of_the_visible_regions(app):
    v = _view()
    assert "min 26.85, max 126.9 °C" in v._caption()
    v._toggle_region("hot", False)
    assert "max 76.85" in v._caption()
    v._toggle_celsius()
    assert "max 350 K" in v._caption()
    v.dispose()


def test_time_slider_follows_the_run_until_it_is_moved(app):
    v = _view(_state(2))
    asked = []
    v._loader = types.SimpleNamespace(want=lambda *a: asked.append(a), stop=lambda: None)
    assert v._time.value() == 2 and v._live.isChecked()
    v._time.setValue(1)
    assert asked[-1] == ("", "", 1) and not v._live.isChecked()
    v.show_state(_state(1, count=9))          # the run went on: stays where it was put
    assert v._time.value() == 1 and v._time.maximum() == 8
    v.toggle_play()
    v._play_next()
    assert asked[-1][2] == 2
    v.dispose()


def test_live_button_always_goes_live(app):
    v = _view(_state(2))
    v._time.setValue(1)
    for _ in range(2):                        # a second click does not undo the first
        v._live.click()
        assert v._index == -1 and v._live.isChecked()
    v.toggle_play()
    v._live.click()
    assert v._index == -1 and not v._timer.isActive()
    v._time.setValue(1)
    v.show_state({**_state(1), "version": 2})     # a new run is followed again
    assert v._index == -1 and v._live.isChecked()
    v.layout().activate()
    assert v.opens_editor_at(v._picture.geometry().center())
    assert not v.opens_editor_at(v._live.geometry().center())
    v.dispose()


class _Host:
    """Stands in for `SystemProxy`; new runs and thinning as the host does."""

    def __init__(self):
        self.times, self.version, self.calls = [0.0, 10.0], 1, []
        self.busy = None

    def fem_blocks(self):
        return _state()["blocks"]

    def fem_mesh(self, block, mesh):
        self.calls.append("mesh")
        return MESH

    def fem_history(self, block, field, version=None, after=None, times=()):
        if self.busy is not None:
            self.busy.wait(10)                    # in the middle of a step
        new = version != self.version
        got = [t for t in self.times if new or after is None or t > after or t in times]
        self.calls.append(got)
        values = [np.full(len(MESH["points"]), self.version * 1000 + t, np.float32)
                  for t in got]
        return {"times": list(self.times), "version": self.version, "got": got,
                "values": np.stack(values) if got else None}


def test_a_slice_is_drawn_as_the_whole_body(app):
    pytest.importorskip("pyvista")
    flip = np.diag([-1.0, 1.0, 1.0])
    assert (MESH["points"][:, 0].min(), MESH["points"][:, 0].max()) == (0.0, 1.0)
    state = {**_state(), "mesh": {**MESH, "copies": [np.eye(3).tolist(), flip.tolist()]}}
    v = _view(state)
    assert v.parts() == 2 and not v._c_whole.isHidden()
    v.draw((80, 80))
    assert v.scene._grid.bounds[:2] == (-1.0, 1.0)
    assert np.all(v.scene._grid.compute_cell_sizes().cell_data["Volume"] > 0)
    surf = v.scene._body([])[2]
    x = np.abs(surf.points[:, 0])                  # the same values on both sides
    assert np.allclose(surf.point_data["value"], 300 - 273.15 + 100 * x, atol=1e-3)
    v.set_setting("whole", False)
    v.draw((80, 80))
    assert v.scene._grid.bounds[:2] == (0.0, 1.0)
    v.set_setting("mesh_only", True)
    assert "1/2 of the body is solved" in v._caption()
    v.dispose()


def test_loader_fetches_only_what_is_new(app):
    host, got = _Host(), []
    loader = fv._Loader(types.SimpleNamespace(sysp=host))
    loader.loaded.connect(got.append)
    loader.start()

    def wait(cond):
        end = time.time() + 5
        while not (got and cond(got[-1])) and time.time() < end:
            app.processEvents()
            time.sleep(0.01)
        assert got and cond(got[-1])

    wait(lambda s: s["index"] == 1 and s["values"][0] == 1010)
    loader.want("b", "T", 0)
    wait(lambda s: s["values"][0] == 1000)
    loader.want("b", "T", -1)
    wait(lambda s: s["values"][0] == 1010)
    assert [c for c in host.calls if c] == ["mesh", [0.0, 10.0]]
    host.times = [0.0, 10.0, 20.0]                # only the new one is sent
    wait(lambda s: s["values"][0] == 1020)
    assert [c for c in host.calls if c][-1] == [20.0]
    host.busy = threading.Event()                 # a long step: no answers
    time.sleep(0.6)
    for index in (0, 1, 2, 1):
        start = time.perf_counter()
        loader.want("b", "T", index)
        assert got[-1]["values"][0] == 1000 + 10 * index      # at once
        assert time.perf_counter() - start < 0.1
    host.busy.set()
    loader.want("b", "T", -1)
    host.version, host.times = 2, [0.0]       # a new run
    wait(lambda s: s["version"] == 2 and s["values"][0] == 2000)
    assert host.calls.count("mesh") == 1
    loader.stop()


def test_plot_object_passes_mouse_and_wheel_on(app):
    pytest.importorskip("pyvista")
    from hydrogen.ui.canvas import Canvas
    canvas = Canvas({}, lambda _text: None)
    item = canvas.add_object("field3d")
    item.content.show_state(_state())
    item._render()
    assert item._pixmap is not None and item.content.message() == ""
    d = json.loads(json.dumps(item.to_dict()))
    assert PlotItem.from_dict(d, canvas).content.settings["camera"] is not None

    class Wheel:
        def angleDelta(self):
            return QtCore.QPoint(0, 120)

        pixelDelta = angleDelta

    inside = QtCore.QPointF(60, 60)
    scale = item.content.scene.camera()[3]
    item.setSelected(False)
    assert not item._forward_wheel(inside, Wheel())
    item.setSelected(True)
    assert item._forward_wheel(inside, Wheel())
    assert item.content.scene.camera()[3] < scale
    item._open_editor()                        # the controls show in the window only
    assert item.content._panel.isVisibleTo(item.content)
    item._dialog.close()
    assert not item.content._panel.isVisibleTo(item.content)
    canvas.remove_overlay(item)


def test_menu_offers_fields_regions_and_cuts(app):
    v = _view()
    menu = QtWidgets.QMenu()
    v.populate_menu(menu)
    sub = {a.text(): [b.text() for b in a.menu().actions()] for a in menu.actions() if a.menu()}
    assert sub["Show"] == ["T", "Mesh, by region", "Mesh, by surface", "Mesh, by pipe segment"] and sub["Regions"] == ["cold", "hot"]
    next(a for a in menu.actions() if a.text() == "Cut").menu().actions()[3].trigger()
    assert v.settings["cut"] == "z"
    v.dispose()


def _models(*names):
    return {n: {"fields": {"T": {"unit": "K"}, "p": {"unit": "Pa"}}} for n in names}


def test_model_and_field_can_be_chosen_before_a_run(app):
    v = fv.FieldView()
    v.set_models(_models("a.solid", "b.solid"))
    assert v.LABEL == "a.solid: T"                # nothing chosen: the first
    v.choose_model("b.solid")
    v._choose(*next((b, f) for text, b, f in v._choices() if text == "p"))
    assert v.LABEL == "b.solid: p" and "Run the model" in v.message()
    assert v._c_model.currentText() == "b.solid" and v._c_show.currentText() == "p"
    menu = QtWidgets.QMenu()
    v.populate_menu(menu)
    sub = {a.text(): {b.text(): b.isChecked() for b in a.menu().actions()}
           for a in menu.actions() if a.menu()}
    assert sub["Model"] == {"a.solid": False, "b.solid": True}
    assert sub["Show"] == {"T": False, "p": True, "Mesh, by region": False}
    again = content_from_dict("field3d", v.to_dict())     # kept in the project
    assert again.LABEL == "fields and mesh" or again.LABEL.startswith("b.solid")
    again.set_models(_models("a.solid", "b.solid"))
    assert again.LABEL == "b.solid: p"
    v.dispose()


def test_another_model_is_never_shown_under_the_name_chosen(app):
    v = _view()
    v.set_models(_models("other"))
    assert list(v.models()) == ["other", "b"]
    v.choose_model("other")                       # its data is still to come
    assert v._state.get("mesh") is None and "Loading other" in v.message()
    v.dispose()

    host, got = _Host(), []
    loader = fv._Loader(types.SimpleNamespace(sysp=host))
    loader.want("other", "T", -1)
    loader.loaded.connect(got.append)
    loader._cycle()
    assert got[-1]["status"] == "not in the model" and not host.calls
    v = _view(got[-1])
    assert "'other' is not in the model" in v.message()
    v.dispose()


def test_views_know_the_models_on_the_canvas(app):
    from hydrogen.ui.app import MainWindow
    w = MainWindow()
    canvas = w._canvas
    battery = canvas._by_type["hydrogen.power.SandBattery"]
    one = canvas.add_node(battery, QtCore.QPointF(0, 0))
    old = canvas.add_object("field3d").content
    assert list(old.models()) == [f"{one.comp_id}.solid"]
    two = canvas.add_node(battery, QtCore.QPointF(300, 0))
    assert list(old.models()) == [f"{one.comp_id}.solid", f"{two.comp_id}.solid"]
    new = canvas.add_view_of(two, f"{two.comp_id}.solid").content
    assert new.LABEL == f"{two.comp_id}.solid: T" and old.LABEL == f"{one.comp_id}.solid: T"
    canvas.remove_node(one)
    assert list(old.models()) == [f"{two.comp_id}.solid"]
    canvas.clear_nodes()
    w.close()


def test_without_pyvista_the_view_says_so(app, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyvista", None)
    v = _view()
    v.render(QtGui.QPixmap(300, 300))
    assert "PyVista" in v.message()
    v.dispose()


def test_unknown_settings_of_a_project_file_are_ignored(app):
    v = content_from_dict("field3d", {"cmap": "nope", "later": 1, "cut": "z"})
    assert v.settings["cmap"] == "plasma" and v.settings["cut"] == "z"
    assert "later" not in v.settings
    assert make_content("field3d").title() == "3-D view"


def test_times_are_readable():
    assert [fv.time_text(t) for t in (35, 750, 36720)] == ["35 s", "12.5 min", "10.2 h"]


def test_catalogue_and_ports_of_the_battery_do_not_load_dolfinx():
    import subprocess
    code = ("import sys, hydrogen as hd\n"
            "from hydrogen.ui.introspect import introspect\n"
            "e = {c['type']: c for c in hd.component_catalog()}['hydrogen.power.SandBattery']\n"
            "assert 'T_sand' in e['right_ports']\n"
            "got = introspect(e['type'], 'Air', {})\n"
            "assert got[0] and 'P_heat' in dict(got[1]), got\n"
            "from hydrogen.serialization.registry import is_external_block_type\n"
            "assert is_external_block_type('hydrogen.power.SandBattery')\n"
            "assert not {'dolfinx', 'mpi4py', 'pyvista', 'gmsh'} & set(sys.modules)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def _battery(**params):
    return {"components": {"c": {
        "type": "hydrogen.power.SandBattery", "medium": "Air", "params": params}}}


@pytest.fixture
def mesher(app, tmp_path, monkeypatch):
    """A `Preparer` whose jobs wait for the test to finish them."""
    from hydrogen.ui import preparer as mod
    monkeypatch.setenv("HYDROGEN_LOCAL_RESULTS", str(tmp_path))
    m = mod.Preparer()
    m.started = []

    def start(job, on_line, on_end):
        m.started.append(job)
        job._proc = types.SimpleNamespace(poll=lambda: 0)

    def finish(job, code=0):
        if code == 0:
            mod_file.write_mesh_file(job.file, "c.solid", MESH)
        m._send_end(job, code)

    from hydrogen.service import prepare_job as mod_file
    monkeypatch.setattr(mod.PrepareJob, "_start", start)
    m.finish = finish
    return m


def test_a_mesh_is_made_only_when_what_it_depends_on_changes(mesher):
    def update(**params):
        job = mesher.update("node", _battery(**params))
        if job.status == "running":
            mesher.finish(job)
        assert job.status == "done"
        return len(mesher.started)

    assert update(d_sand=1.0) == 1
    assert update(d_sand=1.0) == 1
    assert update(d_sand=1, sand_k=0.5) == 1   # same number, and nothing to do with the mesh
    assert update(d_sand=1.1) == 2
    assert update(d_sand=1.0) == 2             # back to the first: still there


def test_a_new_geometry_gives_up_the_mesh_being_made(mesher):
    first = mesher.update("node", _battery(d_sand=1.0))
    assert mesher.update("node", _battery(d_sand=1.0)) is first
    second = mesher.update("node", _battery(d_sand=1.1))
    assert first.status == "stopped" and second.status == "running"
    mesher._send_line(first, "Meshing 3D...")  # too late: nobody listens
    assert second.progress == 0.0 and not first.log
    mesher.keep_only([])
    assert second.status == "stopped"


def test_data_of_a_component_is_prepared_like_a_mesh(mesher):
    def spec(**params):
        return {"components": {"pv": {"type": "hydrogen.power.PhotovoltaicsPVGIS", "params": params}}}
    job = mesher.update("pv", spec(latitude=49.0))
    mesher._send_line(job, "Downloading from PVGIS")
    assert job.stage == "Downloading" and job.file.parent.name == "online"
    job.file.write_text("{}")
    mesher._send_end(job, 0)
    assert job.status == "done"
    assert mesher.update("pv", spec(latitude=49.0, peak_power=1.0)) is job
    assert mesher.update("pv", spec(latitude=50.0)).status == "running"


def test_progress_is_read_from_gmsh_messages(mesher):
    job = mesher.update("node", _battery())
    seen = []
    for line in ("Making the geometry", "[ 90%] Fragments", "Meshing 1D...",
                 "[ 50%] Meshing curve 12 (Line)", "Meshing 2D...", "Meshing 3D...",
                 "It. 5000 - 5000 nodes created - worst tet radius 1.4", "Optimizing mesh...",
                 "Saving the mesh", "Reading the mesh"):
        mesher._send_line(job, line)
        seen.append(job.progress)
    assert seen == sorted(seen) and 0.1 < seen[3] < 0.2 and seen[-1] < 1.0
    assert job.stage == "Reading" and len(job.log) == 10


def test_mesh_window_shows_progress_then_the_mesh_and_follows_changes(app, mesher):
    job = mesher.update("node", _battery(d_sand=1.0))
    dlg = fv.MeshPreviewDialog("c", "node", mesher)
    mesher._send_line(job, "Meshing 1D...")
    mesher._send_line(job, "[ 50%] Meshing curve 12 (Line)")
    assert "Meshing curve 12" in dlg._log.toPlainText() and "Meshing edges" in dlg._stage.text()
    assert not dlg._bar.isHidden() and dlg._bar.value() > 10
    mesher.finish(job)
    mesh = dlg.view._state["mesh"]
    assert np.array_equal(mesh["cells"], MESH["cells"])
    assert all(mesh[k] == MESH[k] for k in ("regions", "surfaces", "patches", "dofs"))
    assert dlg._bar.isHidden() and dlg._log.isHidden()

    bad = mesher.update("node", _battery(d_sand=1.1))
    assert not dlg._bar.isHidden() and dlg.view._state["mesh"] is mesh
    mesher._send_line(bad, "FAILED: pipes overlap")
    mesher.finish(bad, code=1)
    assert "pipes overlap" in dlg.view.message() and "pipes overlap" in dlg._stage.text()

    mesher.update("node", _battery(d_sand=1.0)).file.write_bytes(b"damaged")
    dlg.close()
    dlg = fv.MeshPreviewDialog("c", "node", mesher)      # noticed, and made again
    assert len(mesher.started) == 3 and mesher.job("node").status == "running"
    dlg.close()


def test_component_shows_the_progress(app):
    from hydrogen.ui.canvas import Canvas
    import hydrogen as hd
    canvas = Canvas({e["type"]: e for e in hd.component_catalog()}, lambda _t: None)
    node = canvas.add_node(canvas._by_type["hydrogen.power.SandBattery"], QtCore.QPointF(0, 0))

    def picture():
        from hydrogen.ui.qt import QtGui
        img = QtGui.QImage(400, 400, QtGui.QImage.Format_RGB32)
        img.fill(QtCore.Qt.white)
        p = QtGui.QPainter(img)
        p.translate(200, 200)
        node.paint(p, None)
        p.end()
        return bytes(img.constBits())

    plain = picture()
    node.set_progress(("Meshing edges 40 %", 0.4, False))
    some = picture()
    node.set_progress(("Meshing edges 80 %", 0.8, False))
    assert len({plain, some, picture()}) == 3
    node.set_progress(None)
    assert picture() == plain


def test_right_click_menu_of_components(app, monkeypatch):
    from hydrogen.ui import canvas as canvas_module
    from hydrogen.ui.app import MainWindow
    w = MainWindow()
    canvas = w._canvas
    shown, pick = [], [None]

    def choose(menu, _pos):
        shown.append([a.text() for a in menu.actions()])
        return next((a for a in menu.actions() if a.text() == pick[0]), None)

    monkeypatch.setattr(canvas_module, "exec_", choose)

    def right_click(type_name):
        node = canvas.add_node(canvas._by_type[type_name], QtCore.QPointF(0, 0))
        canvas.centerOn(node)
        pos = canvas.mapFromScene(node.sceneBoundingRect().center())
        canvas.contextMenuEvent(QtGui.QContextMenuEvent(
            QtGui.QContextMenuEvent.Mouse, pos, canvas.mapToGlobal(pos)))
        canvas.remove_node(node)

    try:
        right_click("hydrogen.control.Constant")
        assert "Properties…" in shown[-1] and "Show in new 3-D view" not in shown[-1]
        pick[0] = "Show in new 3-D view"
        right_click("hydrogen.power.SandBattery")
        assert {"Properties…", "Show mesh…", pick[0]} <= set(shown[-1])
        assert [o.kind for o in canvas.overlays()] == ["field3d"]
    finally:
        w._preparer.shutdown()
        w._session.shutdown()
