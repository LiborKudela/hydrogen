"""Component blocks on the canvas: symbols, port names inside, movable ports."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from hydrogen.ui.qt import QtCore, QtGui, QtWidgets  # noqa: E402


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


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
@pytest.mark.parametrize("x, y", [(False, False), (True, False), (False, True), (True, True)])
def test_text_in_symbols_stays_readable(add, rot, x, y):
    """Turning or mirroring a block moves its outline and ports, not the picture."""
    node = add("hydrogen.control.PID")
    sides = {p.pname: p.out_dir().x() for p in node.port_items}
    node._mirror_x, node._mirror_y = x, y
    node.rotate_by(rot)

    class Spy:
        defaultSize = node._icon.defaultSize

        def render(self, painter, body):
            self.seen, self.body = painter.worldTransform(), body

    real, node._icon = node._icon, Spy()
    image = QtGui.QImage(9, 9, QtGui.QImage.Format_ARGB32)
    painter = QtGui.QPainter(image)
    painter.setTransform(node.sceneTransform())
    node._draw_icon(painter)
    painter.end()
    seen, node._icon = node._icon, real
    t = seen.seen
    assert [round(v, 9) for v in (t.m11(), t.m12(), t.m21(), t.m22())] == [1, 0, 0, 1]
    slot = node.mapRectToScene(node._visual_icon_rect(real.defaultSize()))
    for a, b in zip(t.mapRect(seen.body).getRect(), slot.getRect()):
        assert a == pytest.approx(b, abs=1e-6)
    if rot == 0:
        assert all(p.out_dir().x() == pytest.approx(sides[p.pname] * (-1 if x else 1))
                   for p in node.port_items)


def test_letters_stay_readable_in_symbols_that_turn():
    """The arrow of a pressure source follows its block, the letter p does not."""
    from hydrogen.ui.items import icon_renderer

    def draw(turn, mirrored):
        image = QtGui.QImage(160, 120, QtGui.QImage.Format_RGB32)
        image.fill(QtCore.Qt.white)
        painter = QtGui.QPainter(image)
        if mirrored:
            painter.translate(160, 0)
            painter.scale(-1, 1)
        icon_renderer("pressure_source.svg", turn).render(painter, QtCore.QRectF(0, 0, 160, 120))
        painter.end()
        return image

    def ink(image, left):
        return [image.pixelColor(left + i, 34 + j).red() < 150
                for j in range(52) for i in range(32)]

    plain = ink(draw((0, False, False), False), 40)
    turned = ink(draw((0, True, False), True), 88)
    backwards = ink(draw((0, False, False), True), 88)
    differ = lambda a, b: sum(p != q for p, q in zip(a, b))
    assert differ(plain, turned) < 0.2 * differ(plain, backwards)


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


def test_pressing_ok_in_the_properties_changes_nothing():
    """Optional lists (the layers of a building's walls) stay not given: an example entry
    there would replace the walls that the U-values describe."""
    from types import SimpleNamespace

    import hydrogen as hd
    from hydrogen.ui.properties import PropertiesDialog
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    name = "hydrogen.building.Building"
    fresh = hd.component_spec(name)["template"]["params"]
    assert fresh["wall_layers"] is None
    node = SimpleNamespace(type_name=name, comp_id="b", medium=None, params=None)
    dialog = PropertiesDialog(node, ["Air"])
    dialog._accept()
    assert node.medium is None and node.params == fresh
    layer = {"__type__": "BuildingLayer", "name": "wood", "thickness": 0.2, "k": 0.13,
             "rho": 500.0, "cp": 1600.0}
    node.params = {"wall_layers": [layer]}
    PropertiesDialog(node, ["Air"])._accept()
    assert node.params["wall_layers"] == [layer] and node.params["roof_layers"] is None
    del app
