"""The run status recorded with every step (`hydrogen.model.RUN_COLUMNS`)."""
import os
import time

import numpy as np
import pytest

import hydrogen
from hydrogen import DifferentialVariable, Model
from hydrogen.model import RUN_COLUMNS

KEN = {"name": "kencarp4", "tol_local": 1e-5}


class Decay(Model):
    def declare_components(self):
        self.add_component("x", DifferentialVariable(1.0))

    def declare_equations(self):
        return [self["der_x"].symbol + self["x"].symbol]


def ready():
    m = Decay()
    m.instantiate()
    m.initialise()
    return m


def col(m, name):
    return np.asarray(m.series(name))


def test_every_row_has_its_run_status():
    m = ready()
    out = m.run(stop_time=10.0, dt_start=0.1, strategy=KEN)
    t = col(m, "__sim_time__")
    np.testing.assert_array_equal(t, m.record_time())
    np.testing.assert_array_equal(col(m, "__sim_step__"), np.arange(out["steps"] + 1))
    dt = col(m, "__sim_dt__")
    assert np.isnan(dt[0])
    np.testing.assert_allclose(dt[1:], np.diff(t), rtol=1e-12)
    wall = col(m, "__run_wall__")
    assert wall[0] == 0.0 and np.all(np.diff(wall) > 0.0) and wall[-1] <= out["wall_time"]
    np.testing.assert_allclose(col(m, "__sim_progress__")[1:], 10.0 * t[1:])
    left = col(m, "__run_remaining__")
    assert np.all(left[2:-1] > 0.0) and left[-1] == 0.0
    np.testing.assert_allclose(col(m, "__run_relative__")[1:], t[1:] / wall[1:])
    # read like any variable, also together with one
    assert m.state_value("__sim_step__") == out["steps"]
    got = m.get_state(["x", "__sim_time__"])
    assert got["__sim_time__"] == 10.0 and got["x"] == col(m, "x")[-1]
    assert set(RUN_COLUMNS).isdisjoint(m.get_state())     # not a model variable


def test_continued_and_repeated_runs():
    m = ready()
    m.run(steps=4, strategy="fixed", dt=0.5)
    assert col(m, "__sim_progress__")[-1] == 100.0
    wall = m.state_value("__run_wall__")
    time.sleep(0.2)                                       # (no run: not counted)
    m.run(steps=4, strategy="fixed", dt=0.5)
    assert m.state_value("__sim_step__") == 8.0
    assert wall < m.state_value("__run_wall__") < wall + 0.2
    m.initialise()
    assert m.state_value("__sim_step__") == 0.0 and m.state_value("__run_wall__") == 0.0


def test_save_points_belong_to_their_step():
    m = ready()
    m.run(stop_time=10.0, dt_start=0.1, strategy=KEN, saveat=0.05)
    t, step, dt = (col(m, c) for c in ("__sim_time__", "__sim_step__", "__sim_dt__"))
    assert len(t) > step[-1] + 1                          # rows between the steps
    for k in np.unique(step)[1:]:
        own = step == k
        assert np.unique(dt[own]).size == 1
        assert dt[own][0] == pytest.approx(t[own][-1] - t[step == k - 1][-1])


def test_streamed_from_the_host_without_the_pauses():
    from .test_service_stream import _SPEC, _drain_to_end

    service = hydrogen.start_host(workers=1)
    try:
        system = service.load_json(_SPEC)
        system.instantiate(max_remove_trival_passes=2)
        system.initialise(n=1)
        stream = system.vars_stream()
        dt, wall, done, step = (stream.series(k) for k in (
            "__sim_dt__", "__run_wall__", "__sim_progress__", "__sim_step__"))
        system.run(dt=0.02, steps=60, stream=True, delay=0.01)
        time.sleep(0.2)
        system.pause()
        time.sleep(1.0)
        system.resume()
        _drain_to_end(system, stream, min_rows=61)
        np.testing.assert_allclose(dt.array[1:], 0.02)
        assert step.array.tolist() == list(range(61))
        assert done.array[-1] == 100.0
        assert 0.5 < wall.array[-1] < 1.4              # 0.6 s of steps, 1 s of pause
    finally:
        service.shutdown()


def test_plotted_in_a_chart():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from hydrogen.ui import plots
    from hydrogen.ui.qt import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert {k for k, *_ in plots.DEFAULT_ROWS} == set(RUN_COLUMNS)
    table, chart = plots.VariableTable(), plots.TimeseriesChart()
    table.add_default_row(plots.STEPSIZE_KEY)
    payload = table._row_payload(0)                    # what a drag carries

    class Source:
        def latest(self, full):
            return None

        def series(self, full):
            return np.arange(4.0), np.array([np.nan, 1.0, 2.0, 3.0])

    chart.set_live_source(Source())
    chart.consume_payload([payload])
    assert chart.variable_names() == [plots.STEPSIZE_KEY]
    (line,) = chart._series.values()
    assert [p.y() for p in line.points()] == [1.0, 2.0, 3.0]   # no point without value
    menu = QtWidgets.QMenu()
    chart.populate_menu(menu)
    status = next(a.menu() for a in menu.actions() if a.text() == "Add run status")
    next(a for a in status.actions() if a.text() == "Wall time").trigger()
    assert chart.variable_names()[-1] == plots.WALLTIME_KEY
    del app
