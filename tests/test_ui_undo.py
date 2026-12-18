"""Undo and redo: the differences between states, and the editor's use of them."""

import copy
import json
import os
import random

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from hydrogen.ui.history import History, apply_diff, describe, diff, plain  # noqa: E402

VALVE, PIPE, SOURCE = ("hydrogen.thermofluid.Valve", "hydrogen.thermofluid.Pipe",
                       "hydrogen.thermofluid.PressureSource")


# --- the pure part ---------------------------------------------------------- #
def _state(**canvas):
    return {"canvas": {"nodes": [], "connections": [], "objects": [],
                       "system_derived": [], **canvas},
            "sim_options": {"simulate": {"dt": 1.0}}, "media": {"H2": {"a": 1}}}


def _node(name, **more):
    return {"comp_id": name, "x": 0.0, "y": 0.0, "params": {"a": 1, "b": [1, 2]}, **more}


def _there_and_back(old, new):
    kept = copy.deepcopy((old, new))
    delta = diff(old, new)
    assert plain(delta) == delta
    after, before = apply_diff(delta, old), apply_diff(delta, new, back=True)
    # (the text also has the order of the keys)
    assert json.dumps(after) == json.dumps(new) and json.dumps(before) == json.dumps(old)
    assert kept == (old, new)
    return delta


def test_diff_names_the_node_not_its_place():
    old = _state(nodes=[_node("a"), _node("b"), _node("c")])
    new = _state(nodes=[_node("b", x=5.0), _node("c")])
    delta = _there_and_back(old, new)
    nodes = delta["keys"]["canvas"]["keys"]["nodes"]["keys"]
    assert nodes == {"a": {"old": _node("a"), "at": 0},
                     "b": {"keys": {"x": {"old": 0.0, "new": 5.0}}}}


@pytest.mark.parametrize("old, new", [
    ([], ["a", "b"]), (["a", "b", "c"], ["c", "a", "b"]), (["a", "b", "c"], ["d", "c", "a", "e"]),
    (["a", "b"], []), (["a", "a", "b"], ["b", "a"]),
])
def test_lists_keep_their_order(old, new):
    _there_and_back(*(_state(nodes=[_node(n) for n in names]) for names in (old, new)))


def test_other_values():
    _there_and_back({"a": None, "b": {"c": 1}}, {"b": 3, "a": {"x": []}, "d": None})
    _there_and_back({"a": 1, "b": 2, "c": 3}, {"c": 3, "b": 2})
    nan = float("nan")
    assert diff({"a": nan}, {"a": float("nan")}) is None
    assert diff(_state(), _state()) is None


def test_the_camera_is_not_compared_but_comes_back_with_its_object():
    def view(camera, **more):
        return {"id": "7", "kind": "field3d", "content": {"title": "V", "camera": camera, **more}}

    h = History()
    h.clear(_state(objects=[view(None)]))
    assert not h.record(_state(objects=[view([1, 2])]))
    assert h.record(_state(objects=[view([3, 4], cut="x")]))
    assert h.step()["canvas"]["objects"] == [view([3, 4])]         # the one of now
    assert h.record(_state())
    assert h.step()["canvas"]["objects"] == [view([3, 4])]


def test_history_limits_and_branches():
    h = History(max_entries=3)
    h.clear({"keys": 0, "canvas": {}})
    for i in range(1, 6):
        assert h.record({"keys": i, "canvas": {}})
    assert [h.step()["keys"] for _ in range(3)] == [4, 3, 2] and h.step() is None
    assert h.step(back=False)["keys"] == 3
    h.record({"keys": 9, "canvas": {}})
    assert h.entry(back=False) is None and h.step()["keys"] == 3
    h = History(max_bytes=1000)
    h.clear({"text": "", "canvas": {}})
    for size in (300, 300, 5000):
        h.record({"text": "x" * size + str(size), "canvas": {}})
    assert h.step() is not None and h.step() is None               # the last one fits always


def test_the_text_says_what_was_done():
    def text(old, new):
        return describe(diff(old, new), new)

    a, b = _node("a"), _node("b")
    wire = {"from": "a.outlet", "to": "b.inlet"}
    plot = {"id": "1", "kind": "table", "x": 0.0, "content": {"title": "T"}}
    two = _state(nodes=[a, b])
    assert text(_state(), _state(nodes=[a])) == "add a"
    assert text(_state(nodes=[a, b], connections=[wire]), _state(nodes=[b])) == "delete a"
    assert text(two, _state(nodes=[{**a, "x": 1.0}, b])) == "move a"
    assert text(two, _state(nodes=[{**a, "x": 1.0}, {**b, "y": 1.0}])) == "move 2 items"
    assert text(two, _state(nodes=[{**a, "params": {"a": 2, "b": [1, 2]}}, b])) == "change a of a"
    assert text(two, _state(nodes=[a, b], connections=[wire])) == "connect a.outlet - b.inlet"
    assert text(_state(objects=[plot]), _state()) == "delete 'T'"
    assert text(_state(objects=[plot]), _state(objects=[{**plot, "x": 2.0}])) == "move 'T'"
    assert text(_state(), {**_state(), "media": {}}) == "edit media"


# --- the editor ------------------------------------------------------------- #
pytest.importorskip("PySide6")

from hydrogen.ui import app as app_module, canvas as canvas_module, plots  # noqa: E402
from hydrogen.ui.qt import QtCore, QtGui, QtWidgets  # noqa: E402

QtTest = pytest.importorskip("PySide6.QtTest")


@pytest.fixture(scope="module")
def window():
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = app_module.MainWindow()
    w.prepared = []
    w._canvas.set_edited_hook(w.prepared.append)
    w._live.shutdown()                       # only the GUI side is tested
    w.resize(1400, 900)
    w.show()
    yield w
    w._edit_timer.stop()
    w._preparer.shutdown()
    w._session.shutdown()
    w.hide()


@pytest.fixture
def win(window):
    window._canvas._counter = 0              # so that names are known
    window._new_project()
    window.prepared.clear()
    window._canvas.reset_zoom()
    window._canvas.centerOn(0, 0)
    window._session._run_stale, window._session._run_checkpoint = False, None
    yield window


def _add(win, type_name, x=0.0, y=0.0):
    win._flush_edits()
    node = win._canvas.add_node(win._canvas._by_type[type_name], QtCore.QPointF(x, y))
    win._flush_edits()
    return node


def _wire(win, a, b):
    c = win._canvas
    c.begin_connection(_port(a, "outlet"), QtCore.QPointF())
    c.finish_connection(_port(b, "inlet").scene_center())


def _port(node, name):
    return next(p for p in node.port_items if p.pname == name)


def _find(win, comp_id):
    return next(n for n in win._canvas.nodes() if n.comp_id == comp_id)


def _system(win):
    """source - valve - pipe, a table and a chart."""
    a, b, c = _add(win, SOURCE, -300), _add(win, VALVE, 0), _add(win, PIPE, 350)
    _wire(win, a, b)
    win._flush_edits()
    _wire(win, b, c)
    win._flush_edits()
    for kind, y in (("table", 300), ("timeseries", 300), ("bar", -300), ("pie", -300)):
        obj = win._canvas.add_object(kind, QtCore.QPointF(-200 if kind in ("table", "bar") else 300, y))
        obj.consume([{"full": "valve_2.m_flow", "label": "m", "unit": "kg/s"},
                     {"full": "valve_2.dp", "label": "dp", "unit": "Pa"}])
        win._flush_edits()
    return a, b, c


def _entries(win):
    return len(win._history._entries)


def _check(win, edit, entries=1):
    """Do ``edit``, undo it and redo it: each gives exactly the state it should."""
    win._flush_edits()
    before, n = win._project_state(), win._history._done
    saved = win._canvas.to_project()
    saved = plain(saved)
    edit()
    win._flush_edits()
    after = win._project_state()
    assert win._history._done == n + entries, win._undo_act.text()
    assert after != before
    for _ in range(entries):
        win._undo_act.trigger()
    assert win._project_state() == before
    assert json.dumps(win._canvas.to_project()) == json.dumps(saved)
    for _ in range(entries):
        win._redo_act.trigger()
    assert win._project_state() == after
    for _ in range(entries):
        win._undo_act.trigger()
    assert win._project_state() == before


def _press_key(win, key, modifier=QtCore.Qt.NoModifier):
    QtTest.QTest.keyClick(win._canvas, key, modifier)


def _select(win, *items):
    win._canvas.scene().clearSelection()
    for item in items:
        item.setSelected(True)


def test_layout_edits(win):
    _a, valve, pipe = _system(win)
    _check(win, lambda: valve.setPos(12.5, -40.25) or win._canvas._touched())
    _select(win, valve, pipe)
    _check(win, lambda: _press_key(win, QtCore.Qt.Key_R))
    assert len([n for n in win._canvas.nodes() if n.isSelected()]) == 2
    _check(win, lambda: valve.mirror("x") or win._canvas._touched())
    _check(win, lambda: valve._set_label_offset("title", QtCore.QPointF(3, 4))
           or win._canvas._touched())
    _check(win, lambda: valve.set_ports_locked(True) or win._canvas._touched())


def _move_port(win, node, name):
    port = _port(node, name)
    port.move_to_cursor(node.mapToScene(QtCore.QPointF(40, -200)))
    node.store_port_layout(port)
    win._canvas._touched()


def _places(node):
    return {p.pname: (p.pos().x(), p.pos().y(), p.side) for p in node.port_items}


def test_sizes_and_moved_ports_keep_the_wires(win):
    _a, valve, pipe = _system(win)
    for node in (valve, pipe):
        wires, places = win._canvas.connections(), _places(node)
        _check(win, lambda: _move_port(win, node, "inlet"))
        assert _places(node) == places
        _check(win, lambda: node._resize_to(400, 260) or win._canvas._touched())
        assert _places(node) == places
        # from one size to another, with a moved port; also below the default size
        node._resize_to(380, 300)
        _move_port(win, node, "outlet")
        win._flush_edits()
        places = _places(node)
        _check(win, lambda: node._resize_to(60, 50) or win._canvas._touched())
        assert all(_places(node)[k] == pytest.approx(places[k]) for k in places)
        node._resize_to(60, 50)
        win._canvas._touched()
        _check(win, lambda: _move_port(win, node, "inlet"))
        _check(win, lambda: win._canvas.remove_node(node))      # comes back as small
        node = _find(win, node.comp_id)
        assert node.rect().width() == 60
        assert len(win._canvas.connections()) == len(wires)
        for w in win._canvas.connections():
            assert w in w.src.connections and w in w.dst.connections
            assert w.src in w.src.node.port_items and w.dst in w.dst.node.port_items


def test_adding_wiring_and_removing(win):
    source, valve, _pipe = _system(win)
    c = win._canvas
    _check(win, lambda: c.add_node(c._by_type[VALVE], QtCore.QPointF(0, 200)))
    _check(win, lambda: c.connections()[0].remove())
    # a component goes with its wires, in one step
    _check(win, lambda: c.remove_node(valve))
    assert win._undo_act.text() == "&Undo add 'Pie chart'"
    assert "delete valve_2" in win._redo_act.text()
    _select(win, source, _find(win, "valve_2"))
    _check(win, lambda: _press_key(win, QtCore.Qt.Key_Delete))
    _check(win, c.clear_nodes)
    _check(win, lambda: c.remove_overlay(c.overlays()[1]))


def test_parameters_and_medium_in_a_dialog(win, monkeypatch):
    _a, valve, pipe = _system(win)
    from hydrogen.ui.properties import PropertiesDialog

    def accept(dlg, *_):
        assert isinstance(dlg, PropertiesDialog)
        dlg._params.value = lambda: {**(dlg.node.params or {}), **values}
        dlg._medium.setCurrentText(medium)
        dlg._accept()
        return True

    monkeypatch.setattr(canvas_module, "exec_", accept)
    wires = win._canvas.connections()
    values, medium = {"cv": 0.5}, "Hydrogen"
    _check(win, lambda: win._canvas.open_properties(valve))
    assert "valve_2" in win._redo_act.text()
    assert win.prepared == [valve] * 4       # by hand, and each undo and redo
    medium = "Nitrogen"
    _check(win, lambda: win._canvas.open_properties(pipe))
    assert win._canvas.connections() == wires


def test_parameters_that_change_the_ports_bring_the_wires_back(win):
    node = _add(win, "hydrogen.control.Product")
    c = win._canvas
    inlet = node.port_items[0]
    other = _add(win, "hydrogen.control.Constant", -300)
    c.begin_connection(other.port_items[0], QtCore.QPointF())
    c.finish_connection(inlet.scene_center())
    win._flush_edits()
    assert len(c.connections()) == 1
    # whatever the ports do, they are what the state before needs
    specs = [(p.pname, p.kind) for p in node.port_items]

    def edit():
        node.rebuild_ports(specs[1:])
        node.params = {"changed": 1}
        c._model_changed()

    before = win._project_state()
    edit()
    win._flush_edits()
    assert not c.connections()
    win._undo_act.trigger()
    assert win._project_state() == before and len(c.connections()) == 1


def test_media_and_settings(win, monkeypatch):
    _system(win)

    class Dialog:
        def __init__(self, *args, **kwargs):
            self.given = plain(args[0])

        def media(self):
            return {**self.given, "Nitrogen": {"fluid": "Nitrogen"}}

        def options(self):
            self.given["simulate"]["stop_time"] = 123.0
            return self.given

    monkeypatch.setattr(app_module, "MediaManagerDialog", Dialog)
    monkeypatch.setattr(app_module, "SimSettingsDialog", Dialog)
    monkeypatch.setattr(app_module, "exec_", lambda dlg: True)
    _check(win, win._edit_media)
    assert win._redo_act.text() == "&Redo edit media"
    _check(win, win._edit_sim_settings)
    win._media.clear()                       # (only seeds what is in use)
    win._reset_history()
    monkeypatch.setattr(app_module, "exec_", lambda dlg: False)
    win._edit_media()
    win._maybe_edited()
    win._flush_edits()
    assert _entries(win) == 0


def test_settings_are_locked_during_a_run_for_undo_too(win, monkeypatch):
    win._use_sim_options(plain({**win._sim_options, "instantiate": {"x": 1}}))
    win._maybe_edited()
    win._flush_edits()
    now = win._project_state()
    session = type(win._session)
    for phase in ("running", "paused"):
        monkeypatch.setattr(session, "run_phase", property(lambda _s, p=phase: p))
        monkeypatch.setattr(session, "built", property(lambda _s: True))
        win._undo_act.trigger()
        assert win._project_state() == now and win._undo_act.isEnabled()
    monkeypatch.undo()
    win._undo_act.trigger()
    assert win._project_state() != now


def test_derived_variables_also_in_an_open_window(win):
    _a, valve, _pipe = _system(win)
    c = win._canvas
    payload = {"full": "derived.x", "label": "x", "agg": {"op": "sum"}}
    c.open_variables(valve)
    c.open_system_variables()
    one, system = c._var_windows["valve_2"], c._system_var_window
    _check(win, lambda: one._derived.add_payload(payload))
    _check(win, lambda: system._derived.add_payload(payload))
    one._derived.add_payload(payload)
    win._flush_edits()
    assert len(valve.derived_variables) == 1
    win._undo_act.trigger()
    assert one._derived.payloads() == valve.derived_variables == []
    # the window goes on with the component that an undo brought back
    c.remove_node(valve)
    win._flush_edits()
    win._undo_act.trigger()
    _check(win, lambda: one._derived.add_payload(payload))
    one.close()
    system.close()


def test_plot_objects_and_their_settings(win, monkeypatch):
    _system(win)
    c = win._canvas
    table, chart, bar, pie = c.overlays()

    def accept(dlg, *_):
        for name, value in (("result_trace", {"color": "#ff0000", "label": "new"}),
                            ("result_entry", {"color": "#ff0000", "label": "new"}),
                            ("result_settings", {"title": "Mine", "legend": False})):
            if hasattr(dlg, name):
                old = getattr(dlg, name)()
                monkeypatch.setattr(type(dlg), name, lambda _d, o=old, v=value: {**o, **v})
        return True

    monkeypatch.setattr(plots, "_exec_beside", accept)
    t = table.content
    for edit in (lambda: t._table.item(0, 0).setText("label"),
                 lambda: t._table.item(1, 3).setText("text"),
                 lambda: t._table.item(1, 2).setText("bar"),
                 lambda: t._table.selectRow(0) or t._move_down(),
                 lambda: t._on_section_moved(0, 0, 1),
                 lambda: t.add_default_row("__sim_time__"),
                 lambda: t._table.selectRow(0) or t.remove_selected_row(),
                 lambda: c.update_derived_variable({"full": "valve_2.dp", "label": "other"})):
        _check(win, edit)
    for obj in (chart, bar, pie):
        w = obj.content
        pieces = w._traces if obj is chart else w._entries
        style = w._edit_trace if obj is chart else w._edit_entry
        remove = w._remove_trace if obj is chart else w._remove_entry
        # (from the menu of the object, which tells the canvas when it is done)
        _check(win, lambda: w._edit_settings() or c._touched())
        assert w.title() != "Mine"
        pieces = w._traces if obj is chart else w._entries
        _check(win, lambda: style(pieces[0]) or c._touched())
        pieces = w._traces if obj is chart else w._entries
        _check(win, lambda: remove(pieces[0]) or c._touched())
        assert c.overlays() == [table, chart, bar, pie] and obj.content is w
    if chart.content._chart is not None:
        assert len(chart.content._chart.series()) == 2
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *_a, **_k: ("Name", True))
    _check(win, lambda: chart.rename() or c._touched())
    assert win._redo_act.text() == "&Redo rename 'Name'"
    _check(win, lambda: table.setPos(5, 6) or c._touched())


def test_a_3d_view_keeps_its_camera(win):
    pytest.importorskip("pyvista")
    c = win._canvas
    view = c.add_object("field3d")
    win._flush_edits()
    view.content.settings["camera"] = [1.0, 2.0]
    view.content.camera_moved()
    win._flush_edits()
    assert _entries(win) == 1
    _check(win, lambda: view.content.set_setting("cut", "x"))
    _check(win, lambda: view.content.set_setting("cmap", "viridis"))
    _check(win, lambda: view.content.choose_model("other.block"))
    assert view.content.settings["camera"] == [1.0, 2.0]
    _check(win, lambda: c.remove_overlay(view))
    assert c.overlays()[0] is not view
    assert c.overlays()[0].content.settings["camera"] == [1.0, 2.0]


def _drag(win, start, end, modifier=QtCore.Qt.NoModifier):
    view = win._canvas.viewport()
    p, q = win._canvas.mapFromScene(start), win._canvas.mapFromScene(end)
    test = QtTest.QTest
    test.mousePress(view, QtCore.Qt.LeftButton, modifier, p)
    for i in range(1, 6):
        at = p + (q - p) * i / 5
        event = QtGui.QMouseEvent(
            QtCore.QEvent.MouseMove, QtCore.QPointF(at), QtCore.QPointF(view.mapToGlobal(at)),
            QtCore.Qt.NoButton, QtCore.Qt.LeftButton, modifier)
        QtWidgets.QApplication.sendEvent(view, event)
    test.mouseRelease(view, QtCore.Qt.LeftButton, modifier, q)


def test_one_gesture_is_one_entry(win):
    valve = _add(win, VALVE)
    source = _add(win, SOURCE, -300)
    table = win._canvas.add_object("table", QtCore.QPointF(0, 250))
    win._flush_edits()
    by = QtCore.QPointF(60, 48)
    middle = valve.mapToScene(valve.rect().center())
    _check(win, lambda: _drag(win, middle, middle + by))
    assert win._redo_act.text() == "&Redo move valve_1"
    corner = valve.mapToScene(valve.rect().bottomRight())
    _check(win, lambda: _drag(win, corner, corner + by))
    assert win._redo_act.text() == "&Redo resize valve_1"
    port = _port(valve, "inlet").scene_center()
    _check(win, lambda: _drag(win, port, port + QtCore.QPointF(50, -60), QtCore.Qt.ControlModifier))
    assert win._redo_act.text() == "&Redo move port of valve_1"
    label = valve._title.sceneBoundingRect().center()
    _check(win, lambda: _drag(win, label, label - by, QtCore.Qt.ControlModifier))
    assert win._redo_act.text() == "&Redo move label of valve_1"
    _check(win, lambda: _drag(win, _port(source, "outlet").scene_center(),
                              _port(valve, "inlet").scene_center()))
    assert "connect" in win._redo_act.text()
    header = table.pos() + QtCore.QPointF(100, 8)
    _check(win, lambda: _drag(win, header, header + by))
    grip = table.pos() + QtCore.QPointF(table._w - 4, table._h - 4)
    _check(win, lambda: _drag(win, grip, grip + by))
    assert "resize" in win._redo_act.text()
    # two drags one after the other, faster than the pause, are two
    _check(win, lambda: [_drag(win, middle, middle + by), _drag(win, middle + by, middle)
                         or valve.moveBy(1, 0)], entries=2)


def test_dropping_from_the_palette(win):
    data = QtCore.QMimeData()
    data.setData(canvas_module.MIME_TYPE, VALVE.encode())

    def drop():
        win._canvas.dropEvent(QtGui.QDropEvent(
            QtCore.QPointF(50, 50), QtCore.Qt.CopyAction, data, QtCore.Qt.LeftButton,
            QtCore.Qt.NoModifier))

    _check(win, drop)
    assert win._redo_act.text() == "&Redo add valve_1"


def test_the_timer_records_and_merges(win):
    valve = _add(win, VALVE)
    n = _entries(win)
    for x in range(5):                       # as a slider does
        valve.setPos(x, 0)
        win._canvas._touched()
        QtTest.QTest.qWait(20)
    assert _entries(win) == n and win._undo_act.isEnabled()
    QtTest.QTest.qWait(app_module.EDIT_PAUSE + 150)
    assert _entries(win) == n + 1 and not win._edit_timer.isActive()


def test_a_slider_held_still_is_not_done(win, monkeypatch):
    valve = _add(win, VALVE)
    n = _entries(win)
    monkeypatch.setattr(QtWidgets.QApplication, "mouseButtons",
                        staticmethod(lambda: QtCore.Qt.LeftButton))
    valve.setPos(1, 0)
    win._canvas._touched()
    win._on_edit_pause()
    assert _entries(win) == n and win._edit_timer.isActive()
    monkeypatch.undo()
    valve.setPos(2, 0)
    win._on_edit_pause()
    assert _entries(win) == n + 1


def test_parameters_that_make_no_sense_yet(win):
    """Such a component tells no ports, but comes back with its wires."""
    _a, valve, _pipe = _system(win)
    valve.params = {"nonsense": 1}
    win._canvas._model_changed()
    win._flush_edits()
    _check(win, lambda: win._canvas.remove_node(valve))
    assert len(win._canvas.connections()) == 2


def test_looking_is_no_edit(win):
    _system(win)
    n, c = _entries(win), win._canvas
    c.fit_view()
    c.reset_zoom()
    _select(win, *c.nodes())
    c.horizontalScrollBar().setValue(50)
    c.set_names_visible(False)
    c.set_names_visible(True)
    c.apply_theme()
    QtTest.QTest.mouseClick(c.viewport(), QtCore.Qt.LeftButton, pos=QtCore.QPoint(3, 3))
    _press_key(win, QtCore.Qt.Key_Escape)

    class Source:
        def latest(self, _full):
            return 3.0

        def series(self, _full):
            return [0.0, 1.0], [2.0, 3.0]

    for o in c.overlays():
        o.content.set_live_source(Source())
    c._touched()
    QtTest.QTest.qWait(app_module.EDIT_PAUSE + 150)
    assert _entries(win) == n and not win._edit_pending
    win._refresh_data()
    assert _entries(win) == n                # the same project, made anew
    win._undo_act.trigger()
    assert len(c.overlays()) == 3


def test_untouched_items_stay(win):
    _a, valve, _pipe = _system(win)
    c = win._canvas
    items = {*c.nodes(), *c.connections(), *c.overlays()} - {valve}
    contents = [o.content for o in c.overlays()]
    _select(win, _pipe)
    wires = set(c.connections())
    valve.setPos(77, 7)
    c._touched()
    win._flush_edits()
    win._undo_act.trigger()
    assert {*c.nodes(), *c.connections(), *c.overlays()} == items | {valve}
    c.remove_node(valve)
    win._flush_edits()
    win._undo_act.trigger()
    assert {*c.nodes(), *c.connections(), *c.overlays()} >= items - wires
    assert [o.content for o in c.overlays()] == contents
    assert _pipe.isSelected()
    win._undo_act.trigger()                  # the last plot
    assert c.overlays() == [o for o in c.overlays() if o in items] and len(c.overlays()) == 3


def test_only_model_edits_make_a_run_stale(win):
    _a, valve, _pipe = _system(win)
    s, c = win._session, win._canvas

    def stale_after(edit):
        edit()
        win._flush_edits()
        out = []
        for act in (win._undo_act, win._redo_act):
            s._run_stale, s._run_checkpoint = False, {"structural": None, "params": None}
            act.trigger()
            out.append(s._run_stale)
        assert out[0] == out[1]
        return out[0]

    assert not stale_after(lambda: valve.setPos(1, 2) or c._touched())
    assert not stale_after(lambda: valve.rotate_by(90) or c._touched())
    assert not stale_after(lambda: valve._resize_to(300, 200) or c._touched())
    assert not stale_after(lambda: _move_port(win, valve, "inlet"))
    assert not stale_after(lambda: c.add_object("table"))
    assert not win.prepared

    def params():
        valve.params = {"cv": 0.25}
        c._model_changed()

    assert stale_after(params)
    assert win.prepared == [valve, valve]
    assert stale_after(lambda: c.connections()[0].remove())
    assert stale_after(lambda: c.remove_node(valve))


def test_new_and_open_forget_the_edits(win, tmp_path):
    _system(win)
    file = tmp_path / "p.json"
    win._write_project(str(file))
    saved = json.loads(file.read_text())
    assert all("id" not in o for o in saved["canvas"]["objects"])
    assert win._undo_act.isEnabled()         # a save does not
    win._open_path(str(file))
    QtTest.QTest.qWait(app_module.EDIT_PAUSE + 100)
    assert not win._undo_act.isEnabled() and not win._redo_act.isEnabled()
    assert plain(win._canvas.to_project()) == saved["canvas"]      # also its order
    _add(win, VALVE)
    assert win._undo_act.isEnabled()
    win._new_project()
    QtTest.QTest.qWait(app_module.EDIT_PAUSE + 100)
    assert not win._undo_act.isEnabled() and win._undo_act.text() == "&Undo"


def test_shortcuts_and_text_fields(win):
    valve = _add(win, VALVE)
    keys = [k.toString() for k in win._redo_act.shortcuts()]
    assert "Ctrl+Z" in [k.toString() for k in win._undo_act.shortcuts()]
    assert "Ctrl+Y" in keys and "Ctrl+Shift+Z" in keys
    win._open_picker()                       # (its search is a text field)
    QtTest.QTest.qWait(50)
    field, test = win._picker.search, QtTest.QTest
    field.setFocus()
    test.keyClicks(field, "abc")
    ctrl = QtCore.Qt.ControlModifier
    test.keyClick(field, QtCore.Qt.Key_Z, ctrl)
    assert field.text() == "" and valve in win._canvas.nodes()
    test.keyClick(field, QtCore.Qt.Key_Y, ctrl)
    assert field.text() in ("", "abc") and valve in win._canvas.nodes()
    field.clear()
    win._canvas.setFocus()
    test.keyClick(win._canvas, QtCore.Qt.Key_Z, ctrl)
    assert not win._canvas.nodes() and not win._undo_act.isEnabled()
    field.setFocus()
    test.keyClick(field, QtCore.Qt.Key_Y, ctrl)
    assert not win._canvas.nodes()           # it belongs to the field
    win._canvas.setFocus()
    test.keyClick(win._canvas, QtCore.Qt.Key_Y, ctrl)
    assert len(win._canvas.nodes()) == 1
    win._picker.close()


@pytest.mark.parametrize("seed", range(4))
def test_random_edits_back_and_forth(win, seed):
    rnd, c = random.Random(seed), win._canvas
    types = [VALVE, PIPE, SOURCE, "hydrogen.control.Constant", "hydrogen.control.Product"]
    _system(win)
    win._reset_history()

    def node():
        return rnd.choice(sorted(c.nodes(), key=lambda n: n.comp_id))

    def add():
        c.add_node(c._by_type[rnd.choice(types)],
                   QtCore.QPointF(rnd.uniform(-900, 900), rnd.uniform(-600, 600)))

    def wire():
        a, b = (rnd.choice(node().port_items) for _ in range(2))
        c.begin_connection(a, QtCore.QPointF())
        c._port_at = lambda _pos: b
        try:
            c.finish_connection(QtCore.QPointF())
        finally:
            del c._port_at

    def params():
        n = node()
        n.params = {**(n.params or {}), rnd.choice("ab"): rnd.random()}
        c._model_changed()

    def plot():
        o = c.add_object(rnd.choice(["table", "timeseries", "bar", "pie"]))
        o.consume([{"full": f"v{rnd.randrange(9)}", "label": "v"}])

    def on_plot():
        if c.overlays():
            o = rnd.choice(c.overlays())
            o.consume([{"full": f"v{rnd.randrange(99)}", "label": "v"}])
            o.setPos(rnd.uniform(0, 99), 0)

    def port():
        n = node()
        _move_port(win, n, rnd.choice(n.port_items).pname)

    edits = [add, wire, wire, params, plot, on_plot, port,
             lambda: node().setPos(rnd.uniform(-900, 900), 5),
             lambda: node().rotate_by(90), lambda: node().mirror("y"),
             lambda: node()._resize_to(rnd.uniform(50, 400), rnd.uniform(40, 300)),
             lambda: c.nodes()[3:] and c.remove_node(node()),
             lambda: c.overlays() and c.remove_overlay(rnd.choice(c.overlays())),
             lambda: c.connections() and rnd.choice(c.connections()).remove(),
             lambda: win._media.update({rnd.choice("xyz"): {"fluid": str(rnd.random())}})]
    states = [win._project_state()]
    for _ in range(60):
        rnd.choice(edits)()
        c._touched()
        win._flush_edits()
        if (state := win._project_state()) != states[-1]:
            states.append(state)
    assert _entries(win) == len(states) - 1 > 40
    for state in states[-2::-1]:
        win._undo_act.trigger()
        assert diff(win._project_state(), state) is None
    assert not win._undo_act.isEnabled()
    for state in states[1:]:
        win._redo_act.trigger()
        assert diff(win._project_state(), state) is None
    assert not win._redo_act.isEnabled()


def test_fit_view_brings_the_middle_to_0_in_one_undo_step(win):
    a, b, c = _system(win)
    for node in (a, b, c):
        node.moveBy(5000.0, -7000.0)             # far off the first size of the canvas
    win._canvas._touched()
    win._flush_edits()
    canvas = win._canvas
    QtWidgets.QApplication.processEvents()      # (the scene grows on its signal `changed`)
    assert canvas.sceneRect().contains(canvas.scene().itemsBoundingRect())
    _check(win, lambda: canvas.fit_view(recentre=True))
    canvas.fit_view(recentre=True)
    win._flush_edits()
    centres = [n.sceneBoundingRect().center() for n in canvas.nodes()]
    middle = sum(p.x() for p in centres) / 3, sum(p.y() for p in centres) / 3
    assert all(abs(v) <= canvas.GRID / 2 for v in middle)
    n = _entries(win)
    canvas.fit_view(recentre=True)               # in the middle already: no edit
    win._flush_edits()
    assert _entries(win) == n
    view = canvas.mapToScene(canvas.viewport().rect()).boundingRect()
    for node in canvas.nodes():
        assert view.contains(node.sceneBoundingRect())


def test_ports_that_go_take_only_their_own_wires(win):
    """Switching off one input of a block keeps the wires of its other ports."""
    c = win._canvas
    weather = _add(win, "hydrogen.power.WeatherFromSignals", 0)
    t, g = _add(win, "hydrogen.control.Constant", -400, -100), \
        _add(win, "hydrogen.control.Constant", -400, 100)
    pv = _add(win, "hydrogen.power.Photovoltaics", 400)
    for (a, pa), (b, pb) in (((t, "y"), (weather, "T")), ((g, "y"), (weather, "G")),
                             ((weather, "weather"), (pv, "weather"))):
        c.begin_connection(_port(a, pa), QtCore.QPointF())
        c.finish_connection(_port(b, pb).scene_center())
        win._flush_edits()
    assert len(c.connections()) == 3

    def only_T():
        weather.params = {**(weather.params or {}), "signals": "T"}
        assert weather.sync_ports()
        c._model_changed()

    _check(win, only_T)
    only_T()
    win._flush_edits()
    wires = {c._wire_dict(w)["to"] for w in c.connections()}
    assert wires == {f"{weather.comp_id}.T", f"{pv.comp_id}.weather"}
    assert all(w.scene() is c.scene() for w in c.connections())
    assert sum(isinstance(i, type(c.connections()[0])) for i in c.scene().items()) == 2


def test_dragging_a_node_repaints_the_whole_view_until_release(win):
    node = _add(win, VALVE)
    canvas, vp = win._canvas, win._canvas.viewport()
    minimal = canvas.viewportUpdateMode()
    at = canvas.mapFromScene(node.mapToScene(node.rect().center()))
    QtTest.QTest.mousePress(vp, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, at)
    assert canvas.viewportUpdateMode() == QtWidgets.QGraphicsView.FullViewportUpdate
    QtTest.QTest.mouseMove(vp, at + QtCore.QPoint(30, 20))
    QtTest.QTest.mouseRelease(vp, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier,
                              at + QtCore.QPoint(30, 20))
    assert canvas.viewportUpdateMode() == minimal
