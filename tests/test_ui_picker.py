"""The component picker behind *Place*: tiles by domain and group, search, placing."""

from __future__ import annotations

import re

import pytest

pytest.importorskip("PySide6")

import hydrogen as hd  # noqa: E402
from hydrogen.ui import app as app_module  # noqa: E402
from hydrogen.ui.picker import PLOTS, ComponentPicker, matches  # noqa: E402
from hydrogen.ui.qt import QtCore, QtGui, QtWidgets  # noqa: E402
from PySide6 import QtTest  # noqa: E402


@pytest.fixture(scope="module")
def window():
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = app_module.MainWindow()
    w._live.shutdown()
    w.resize(1400, 900)
    w.show()
    yield w
    w._picker.close()
    w._edit_timer.stop()
    w._preparer.shutdown()
    w._session.shutdown()
    w.hide()


@pytest.fixture
def win(window):
    window._new_project()
    yield window
    window._picker.close()


def test_the_left_tree_is_gone_and_place_opens_the_picker(win):
    assert not hasattr(win, "_tree") and win._editor.findChildren(QtWidgets.QTreeWidget) == []
    win._place_btn.click()
    QtTest.QTest.qWait(20)
    assert win._picker.isVisible()
    assert len(win._picker.tiles()) == len(hd.component_catalog()) + len(PLOTS)


def test_sections_are_domains_with_groups():
    catalog = hd.component_catalog()
    picker = ComponentPicker(catalog)
    heads = [s.layout().itemAt(0).widget().text() for s, _g in picker._sections]
    assert heads == ["Building", "Power", "Thermofluid", "Control", "Plots"]
    control = dict((s.layout().itemAt(0).widget().text(), g) for s, g in picker._sections)
    assert "Logic" in [label.text() for label, _grid in control["Control"]]


def test_search_keeps_matching_tiles_and_hides_empty_sections():
    picker = ComponentPicker(hd.component_catalog())
    picker.resize(800, 600)
    picker.show()
    picker.search.setText("weatherfrom")
    names = [t.entry["name"] for t in picker.visible_tiles()]
    assert names == ["WeatherFromSignals"]
    shown = [s.layout().itemAt(0).widget().text() for s, _g in picker._sections
             if not s.isHidden()]
    assert shown == ["Power"]
    picker.search.setText("no such thing")
    assert not picker.visible_tiles() and picker._none.isVisibleTo(picker)
    picker.close()


def test_words_match_name_group_and_summary():
    entry = {"name": "PID", "type": "hydrogen.control.PID", "domain": "control",
             "category": "control_components", "summary": "Parallel PID controller"}
    assert matches(entry, "control pid") and matches(entry, "parallel")
    assert not matches(entry, "valve")


def _drop(canvas, md, at=QtCore.QPointF(40, 30)):
    event = QtGui.QDropEvent(at, QtCore.Qt.CopyAction, md, QtCore.Qt.LeftButton,
                             QtCore.Qt.NoModifier)
    canvas.dropEvent(event)
    return event.isAccepted()


def _tile(picker, name):
    return next(t for t in picker.tiles() if t.entry["name"] == name)


def test_tiles_place_only_by_dragging(win):
    win._open_picker()
    picker = win._picker
    tile = _tile(picker, "PID")
    tile.click()                             # a click places nothing
    picker.search.setText("pid")
    QtTest.QTest.keyClick(picker.search, QtCore.Qt.Key_Return)
    assert not win._canvas.nodes()
    assert _drop(win._canvas, tile.mime_data())
    assert [n.type_name for n in win._canvas.nodes()] == [tile.entry["type"]]
    win._flush_edits()
    win._undo_act.trigger()                  # one step of the history
    assert not win._canvas.nodes()


def test_plots_are_tiles_found_as_plots_kind_and_dropped_as_objects(win):
    win._open_picker()
    picker = win._picker
    picker.search.setText("plots.timeseries")
    shown = picker.visible_tiles()
    assert [t.entry["type"] for t in shown] == ["plots.timeseries"]
    picker.search.setText("plots.")
    assert [t.entry["plot"] for t in picker.visible_tiles()] == [p["plot"] for p in PLOTS]
    before = len(win._canvas._objects)
    assert _drop(win._canvas, shown[0].mime_data())
    objects = win._canvas._objects
    assert len(objects) == before + 1 and objects[-1].content.KIND == "timeseries"
    win._canvas.remove_overlay(objects[-1])


def test_the_plots_menu_is_gone(win):
    menus = [a.text().replace("&", "") for a in win.menuBar().actions()]
    assert "Plots" not in menus and "File" in menus


def test_the_info_button_is_grey_without_docs(tmp_path, monkeypatch):
    import hydrogen.ui.picker as picker_module
    monkeypatch.setattr(picker_module, "DOCS_DIR", tmp_path)
    (tmp_path / "hydrogen.control.PID.md").write_text("# PID\n\nA controller.")
    (tmp_path / "plots.pie.md").write_text("# Pie")
    picker = ComponentPicker(hd.component_catalog())
    enabled = {t.entry["type"] for t in picker.tiles() if t.info.isEnabled()}
    assert enabled == {_tile(picker, "PID").entry["type"], "plots.pie"}
    tile = _tile(picker, "PID")
    tile.info.click()
    docs = [w for w in picker.findChildren(QtWidgets.QTextBrowser) if w.isVisible()]
    assert len(docs) == 1 and "A controller." in docs[0].toPlainText()
    docs[0].close()
    picker.close()


def test_the_written_docs_open_with_their_pictures_and_formulas():
    from hydrogen.ui.docs_view import _MATH, DocsWindow
    from hydrogen.ui.picker import docs_path
    picker = ComponentPicker(hd.component_catalog())
    for type_name in ("hydrogen.power.Photovoltaics", "hydrogen.control.PID",
                      "plots.timeseries"):
        path = docs_path(type_name)
        assert path is not None
        assert next(t for t in picker.tiles() if t.entry["type"] == type_name).info.isEnabled()
        view = DocsWindow(type_name, path)
        text = path.read_text()
        assert len(view.formulas) == len(_MATH.findall(text))      # every one drawn
        for link in re.findall(r"!\[[^\]]*\]\((images/[^)]+)\)", text):
            assert (path.parent / link).is_file(), link
        html = view.toHtml()
        assert html.count("<img") == len(view.formulas) + text.count("](images/")
        view.close()
    picker.close()


def test_a_formula_mathtext_cannot_read_stays_as_text(tmp_path):
    from hydrogen.ui.docs_view import DocsWindow
    page = tmp_path / "x.md"
    page.write_text("# X\n\n$$\n\\begin{aligned} a \\end{aligned}\n$$\n\n$$\na = b\n$$\n")
    view = DocsWindow("X", page)
    assert len(view.formulas) == 1 and "begin{aligned}" in view.toPlainText()
    view.close()
