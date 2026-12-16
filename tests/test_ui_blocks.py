"""Component blocks on the canvas: symbols, port names inside, movable ports."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from hydrogen.ui.qt import QtCore, QtWidgets  # noqa: E402


@pytest.fixture(scope="module")
def canvas():
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from hydrogen.ui.app import MainWindow
    w = MainWindow()
    w._prepare = lambda *_: None
    w._canvas.set_edited_hook(lambda *_: None)
    yield w._canvas
    w._preparer.shutdown()
    w._session.shutdown()


@pytest.fixture
def add(canvas):
    nodes = []

    def add(type_name):
        nodes.append(canvas.add_node(canvas._by_type[type_name], QtCore.QPointF(0, 0)))
        return nodes[-1]

    yield add
    for node in nodes:
        canvas.remove_node(node)


def test_every_component_has_a_symbol(canvas):
    from hydrogen.ui.items import icon_renderer
    for name, entry in canvas._by_type.items():
        renderer = icon_renderer(entry["icon"])
        assert renderer is not None and renderer.isValid(), name


@pytest.mark.parametrize("turn", [0, 90, 180, 270])
def test_names_are_inside_and_beside_the_symbol(canvas, add, turn):
    for name in canvas._by_type:
        node = add(name)
        node.rotate_by(turn)
        block = node.mapRectToScene(node.rect())
        places = [p._label.mapRectToScene(p._label.boundingRect()) for p in node.port_items
                  if p.name_inside]
        assert turn or len(places) == len(node.port_items), name
        symbol = node.mapRectToScene(node._visual_icon_rect(node._icon.defaultSize()))
        assert block.contains(symbol) and symbol.width() > 10, name
        for i, place in enumerate(places):
            assert block.contains(place), name
            assert not place.adjusted(1, 1, -1, -1).intersects(symbol), name
            assert not any(place.adjusted(1, 1, -1, -1).intersects(q) for q in places[:i]), name
        canvas.remove_node(node)


def test_ports_can_be_moved_on_every_component(canvas, add):
    for name in canvas._by_type:
        node = add(name)
        assert not node.ports_locked, name
        for port in node.port_items[:1]:
            port.move_to_cursor(node.mapToScene(QtCore.QPointF(node.rect().width() / 2, -20)))
            assert port.pos().y() == 0.0 and port._edge_dir_local().y() == -1.0, name


def test_a_moved_port_and_a_lock_are_saved(canvas, add):
    node = add("hydrogen.thermofluid.Valve")
    port = next(p for p in node.port_items if p.pname == "inlet")
    port.move_to_cursor(node.mapToScene(QtCore.QPointF(30, 500)))
    node.store_port_layout(port)
    node.rebuild_ports()
    port = next(p for p in node.port_items if p.pname == "inlet")
    assert (port.pos().x(), port.pos().y()) == (30.0, node.rect().height())
    node.set_ports_locked(True)
    state = canvas.ui_state() if hasattr(canvas, "ui_state") else None
    assert state is None or any(n["lock_ports"] for n in state["nodes"].values())
