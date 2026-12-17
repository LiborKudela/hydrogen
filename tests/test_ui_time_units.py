"""Times in tables and charts change unit with their size, unless told not to."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from hydrogen.ui.plots import (DEFAULT_ROWS, REMAINING_KEY, STEPSIZE_KEY, TIME_KEY,  # noqa: E402
                               ChartSettingsDialog, TimeseriesChart, VariableTable)
from hydrogen.ui.qt import QtWidgets  # noqa: E402
from hydrogen.ui.timeunits import pick_unit  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class _Source:
    def __init__(self, **values):
        self.values = values
        self.t = np.linspace(0.0, 172800.0, 50)

    def latest(self, full):
        return self.values.get(full)

    def series(self, _full):
        return self.t, self.t * 0 + 1


def _cells(table, row):
    return table._table.item(row, 1).text(), table._table.item(row, 2).text()


def test_unit_for_a_size():
    assert [pick_unit(t) for t in (None, 0, 600, 601, 7200, 7201, 172800, 3e5)] == [
        "s", "s", "s", "min", "min", "h", "h", "d"]
    assert pick_unit(1e6, "s") == "s"


def test_table_converts_times_and_keeps_to_a_chosen_unit(app):
    w = VariableTable()
    w.add_default_row(TIME_KEY)
    w.add_default_row(STEPSIZE_KEY)
    w.consume_payload([{"full": "a.p", "label": "p", "unit": "Pa"}])
    source = _Source(**{TIME_KEY: 172800.0, STEPSIZE_KEY: 900.0, "a.p": 1e4})
    w.set_live_source(source)
    assert [_cells(w, i) for i in range(3)] == [
        ("48", "h"), ("15", "min"), ("1e+04", "Pa")]
    w._table.item(0, 2).setText("d")           # typed into the unit cell
    assert _cells(w, 0) == ("2", "d")
    source.values[TIME_KEY] = 8640.0
    w.refresh_live()
    assert _cells(w, 0) == ("0.1", "d")

    again = VariableTable.from_dict(w.to_dict())
    assert [r["unit"] for r in again._rows] == ["s", "s", "Pa"]     # stays in seconds
    again.set_live_source(source)
    assert _cells(again, 0) == ("0.1", "d")
    assert again._row_payload(0)["unit"] == "s"
    again._table.item(0, 2).setText("")        # automatic again
    assert _cells(again, 0) == ("144", "min") or _cells(again, 0) == ("2.4", "h")
    again._set_time_unit(again._rows[0], "s")
    assert _cells(again, 0) == ("8640", "s")


def test_chart_axis_follows_the_length_of_the_run(app):
    w = TimeseriesChart()
    if w._chart is None:
        pytest.skip("no QtCharts")
    w.consume_payload([{"full": "x", "label": "x"}])
    w.set_live_source(_Source())
    assert (w._axis_x.max(), w._axis_x.titleText()) == (48.0, "time [h]")
    assert w._series["x"].at(49).x() == 48.0
    dialog = ChartSettingsDialog(w._settings)
    assert dialog.result_settings()["time_unit"] == "auto"
    dialog._time_unit.setCurrentIndex(dialog._time_unit.findData("s"))
    w._settings = dialog.result_settings()
    w._apply_settings()
    w.refresh_live()
    assert (w._axis_x.max(), w._axis_x.titleText()) == (172800.0, "time [s]")
    # a label without [s] says something else: not converted unless asked to
    w._settings.update(time_unit="auto", x_title="seconds since start")
    w._apply_settings()
    w.refresh_live()
    assert w._axis_x.max() == 172800.0
    assert TimeseriesChart.from_dict(w.to_dict())._settings["time_unit"] == "auto"


def test_default_rows_are_in_a_submenu(app):
    w = VariableTable()
    w.add_default_row(REMAINING_KEY)
    menu = QtWidgets.QMenu()
    w.populate_menu(menu)
    subs = {a.text(): a.menu() for a in menu.actions() if a.menu()}
    acts = {a.text(): a for a in subs["Add default row"].actions()}
    assert list(acts) == [row[1] for row in DEFAULT_ROWS]
    assert not acts["Estimated time to finish"].isEnabled()      # there already
    acts["Relative simulation time"].trigger()
    assert [r["label"] for r in w._rows] == ["time to finish", "relative time"]
    assert not w.variable_names()                                # nothing to record
    w.set_live_source(_Source(**{REMAINING_KEY: 900.0}))
    assert _cells(w, 0) == ("15", "min")


def test_time_to_finish_and_relative_time(monkeypatch):
    from hydrogen.ui import session as mod
    clock = [100.0]
    monkeypatch.setattr(mod.time, "monotonic", lambda: clock[0])
    s = mod.SimulationSession()
    assert s.run_time_left is None and s.run_relative_time is None
    s._reset_run_wall()
    s._run_wall_t0, s._run_stop_time, s._run_phase = clock[0], 1000.0, "running"
    assert s.run_time_left is None                               # no step yet

    def step(wall, n, t):
        clock[0] += wall
        s._capture_run_stats({"step": n, "t": t})

    step(20.0, 1, 1.0)                                           # compiles
    for n in range(2, 42):                                       # 10 s of time a second
        step(1.0, n, 10.0 * (n - 1))
    # 600 s of time to go, 399 s of it took 40 s
    assert s.run_time_left == pytest.approx(600.0 * 40.0 / 399.0)
    assert s.run_relative_time == pytest.approx(400.0 / 60.0)
    left = s.run_time_left
    clock[0] += 5.0                                              # within a long step
    assert s.run_time_left > left
    s._run_phase = "paused"
    left = s.run_time_left
    clock[0] += 500.0
    assert s.run_time_left == left
    s._run_total = 81                                            # so many steps instead
    assert s.run_time_left == pytest.approx(40.0 * 45.0 / 40.0)
    s._run_total = 0
    s._capture_run_stats({"t": 1000.0})
    assert s.run_time_left == 0.0
    s._run_stop_time = 2000.0                                    # extended
    assert s.run_time_left > 0.0
    s._reset_run_wall()                                          # another run
    s._run_t, s._run_wall_t0 = 0.0, clock[0]
    assert s.run_time_left is None and s.run_relative_time is None
