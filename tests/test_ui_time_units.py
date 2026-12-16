"""Times in tables and charts change unit with their size, unless told not to."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from hydrogen.ui.plots import (STEPSIZE_KEY, TIME_KEY, ChartSettingsDialog,  # noqa: E402
                               TimeseriesChart, VariableTable)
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
    w.add_time_row()
    w.add_step_size_row()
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
