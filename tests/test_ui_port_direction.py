"""Ports that give a value (dot) and ports that take one (cross) on the canvas."""

from __future__ import annotations

import pytest

from hydrogen.ui.introspect import introspect


@pytest.mark.parametrize("type_name, medium, expected", [
    ("hydrogen.control.PID", None, {"reference": "in", "feedback": "in", "y": "out"}),
    ("hydrogen.power.Photovoltaics", None, {"weather": "in", "P": "out", "T_cell": "out"}),
    ("hydrogen.power.WeatherFromSignals", None, {"T": "in", "G": "in", "weather": "out"}),
    ("hydrogen.thermofluid.TemperatureSensor", "Air", {"inlet": None, "outlet": None, "y": "out"}),
])
def test_directions_of_ports(type_name, medium, expected):
    ok, _ports, _dyn, _diffs, directions = introspect(type_name, medium, {})
    assert ok
    assert {k: directions[k] for k in expected} == expected


def test_the_mark_is_in_the_tooltip_and_follows_a_parameter():
    pytest.importorskip("PySide6")
    from hydrogen.ui.qt import QtWidgets
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    import hydrogen.ui.app as app_module
    w = app_module.MainWindow()
    w._live.shutdown()
    try:
        c = w._canvas
        from hydrogen.ui.qt import QtCore
        node = c.add_node(c._by_type["hydrogen.power.WeatherFromSignals"], QtCore.QPointF())
        ports = {p.pname: p for p in node.port_items}
        assert "input (×)" in ports["T"].toolTip()
        assert "output (•)" in ports["weather"].toolTip()
        node.params = {**(node.params or {}), "signals": "T, G, RH"}
        node.sync_ports()
        assert {p.pname: p.direction for p in node.port_items}["RH"] == "in"
    finally:
        w._edit_timer.stop()
        w._preparer.shutdown()
        w._session.shutdown()
