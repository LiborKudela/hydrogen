"""The map for choosing a place, against a small map server of our own."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Annotated
from urllib.parse import parse_qs, urlparse

import pytest

pytest.importorskip("PySide6")

from hydrogen.paramspec import Latitude, Longitude, ParamSpec  # noqa: E402
from hydrogen.ui import map_picker  # noqa: E402
from hydrogen.ui.forms import FieldsForm  # noqa: E402
from hydrogen.ui.qt import QtCore, QtGui, QtWidgets  # noqa: E402


@pytest.fixture
def server(monkeypatch, tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    asked, status = [], {"code": 200}
    picture = QtGui.QPixmap(256, 256)
    picture.fill(QtGui.QColor("#00ff00"))
    data = QtCore.QBuffer()
    data.open(QtCore.QIODevice.WriteOnly)
    picture.save(data, "PNG")
    png = bytes(data.data())

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            asked.append((self.path, self.headers["User-Agent"]))
            body = png
            if url.path == "/search":
                word = parse_qs(url.query)["q"][0]
                body = json.dumps([] if word == "nowhere" else [
                    {"display_name": f"{word} {i}", "lat": f"{49 + i}", "lon": "16.5",
                     "boundingbox": ["49.1", "49.3", "16.4", "16.7"]} for i in range(2)]).encode()
            self.send_response(status["code"])
            self.send_header("Cache-Control", "max-age=1000")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_port}"
    monkeypatch.setenv("HYDROGEN_MAP_TILES", base + "/{z}/{x}/{y}.png")
    monkeypatch.setenv("HYDROGEN_MAP_SEARCH", base + "/search")
    monkeypatch.setenv("HYDROGEN_LOCAL_RESULTS", str(tmp_path))
    monkeypatch.setattr(map_picker, "_manager", None)

    def until(condition):
        end = time.monotonic() + 15.0
        while not condition():
            assert time.monotonic() < end, "nothing happened"
            app.processEvents()
            time.sleep(0.005)

    yield asked, status, until
    httpd.shutdown()
    httpd.server_close()


def _click(view, pos, to=None):
    L, N = QtCore.Qt.LeftButton, QtCore.Qt.NoModifier
    E = QtCore.QEvent
    view.mousePressEvent(QtGui.QMouseEvent(E.MouseButtonPress, pos, pos, L, L, N))
    if to is not None:
        view.mouseMoveEvent(QtGui.QMouseEvent(E.MouseMove, to, to, L, L, N))
    view.mouseReleaseEvent(QtGui.QMouseEvent(E.MouseButtonRelease, to or pos, to or pos, L, L, N))


@pytest.mark.parametrize("place", [(0.0, 0.0), (49.2, 16.6), (-33.9, 151.2), (84.0, -179.9)])
def test_coordinates_there_and_back(place):
    assert map_picker.from_square(*map_picker.to_square(*place)) == pytest.approx(place)


def test_the_tile_of_a_known_place():
    x, y = map_picker.to_square(49.2, 16.6)          # Brno
    assert (int(x * 64), int(y * 64)) == (34, 21)


def test_click_sets_the_pin_and_a_drag_does_not(server):
    dialog = map_picker.MapDialog(None, 49.2, 16.6)
    view = dialog.map
    view.resize(600, 400)
    start = QtCore.QPointF(150.0, 120.0)
    expected = view.place_at(start)
    _click(view, start)
    assert dialog.place() == pytest.approx(expected, abs=1e-5)
    assert (view.position_of(*dialog.place()) - start).manhattanLength() < 0.1
    _click(view, start, QtCore.QPointF(250.0, 90.0))
    assert dialog.place() == pytest.approx(expected, abs=1e-5)
    assert (view.position_of(*expected) - QtCore.QPointF(250.0, 90.0)).manhattanLength() < 0.1
    dialog.reject()


def test_zoom_keeps_the_place_under_the_mouse(server):
    view = map_picker.MapView(49.2, 16.6, 8)
    view.resize(600, 400)
    pos = QtCore.QPointF(100.0, 330.0)
    place = view.place_at(pos)
    for steps in (3, -5, 100, -100):
        view.zoom_by(steps, pos)
        assert view.place_at(pos) == pytest.approx(place, abs=1e-6)
    assert view.zoom == 1


def test_pictures_are_kept_and_the_program_says_its_name(server):
    asked, status, until = server
    view = map_picker.MapView(49.2, 16.6, 6)
    view.resize(600, 400)
    view.show()
    until(lambda: view._pictures and not view._loading)
    n = len(asked)
    assert n <= 12 and all(agent.startswith("Hydrogen-simulator") for _, agent in asked)
    assert any(path.startswith("/6/34/21") for path, _ in asked)
    assert view.grab().toImage().pixelColor(200, 100).green() == 255
    again = map_picker.MapView(49.2, 16.6, 6)
    again.resize(600, 400)
    again.show()
    until(lambda: len(again._pictures) == len(view._pictures))
    assert len(asked) == n                           # from the disk


def test_no_map_without_a_server_but_coordinates_can_be_typed(server):
    _, status, until = server
    status["code"] = 503
    dialog = map_picker.MapDialog(None, 49.2, 16.6)
    dialog.show()
    until(lambda: dialog.map._broken)
    assert dialog.map._problem
    dialog.map.grab()
    dialog._fields[0].setValue(50.5)
    assert dialog.place() == dialog.map.pin == (50.5, 16.6)
    dialog.reject()


def test_search(server):
    asked, _, until = server
    dialog = map_picker.MapDialog(None)
    dialog.search.setText("Brno & okolí")
    dialog.search.returnPressed.emit()
    until(lambda: dialog.results.count() == 2)
    assert dialog.results.item(0).text() == "Brno & okolí 0"
    assert dialog.place() == dialog.map.pin == (49.0, 16.5) and dialog.map.zoom > 8
    dialog._chosen(dialog.results.item(1))
    assert dialog.place() == (50.0, 16.5)
    searches = len([1 for path, _ in asked if path.startswith("/search")])
    dialog.find_place()                              # the same again: not asked
    dialog.search.setText("nowhere")
    dialog.find_place()
    until(lambda: dialog._note.text() == "Nothing found.")
    assert len([1 for path, _ in asked if path.startswith("/search")]) == searches + 1
    assert dialog.place() == (49.0, 16.5)
    dialog.reject()


def test_enter_in_the_search_does_not_close_the_window(server):
    dialog = map_picker.MapDialog(None, 49.2, 16.6)
    dialog.show()
    for kind in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease):
        QtWidgets.QApplication.sendEvent(dialog.search, QtGui.QKeyEvent(
            kind, QtCore.Qt.Key_Return, QtCore.Qt.NoModifier))
    assert dialog.isVisible()
    dialog.reject()


def _form(cls):
    from hydrogen.serialization.registry import _constructor_info
    return FieldsForm(_constructor_info(cls)[0])


def test_any_component_with_a_place_gets_the_map(monkeypatch):
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    class Cable:
        def __init__(self, latitude: Latitude = 1.0, longitude: Longitude = 2.0,
                     lat_end: Annotated[float, ParamSpec(location="latitude")] = 3.0,
                     lon_end: Annotated[float, ParamSpec(location="longitude")] = 4.0):
            pass

    asked = []
    monkeypatch.setattr(map_picker, "pick_place",
                        lambda parent, *place: asked.append(place) or (50.0, 60.0))
    form = _form(Cable)
    changes = []
    form.changed.connect(lambda: changes.append(1))
    assert len(form._map_buttons) == 2
    form._map_buttons[1].click()
    assert asked == [(3.0, 4.0)] and changes
    assert form.value() == {"latitude": 1.0, "longitude": 2.0, "lat_end": 50.0, "lon_end": 60.0}
    monkeypatch.setattr(map_picker, "pick_place", lambda *a: None)     # cancelled
    form._map_buttons[0].click()
    assert form.value()["latitude"] == 1.0
    form.set_editable(False)
    assert not form._map_buttons[0].isEnabled()


@pytest.mark.parametrize("name", ["PhotovoltaicsPVGIS", "PhotovoltaicsOpenMeteo",
                                  "WeatherOpenMeteo", "WeatherNASAPower"])
def test_the_power_components_have_it(name):
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    import hydrogen as hd
    form = FieldsForm(hd.component_spec(f"hydrogen.power.{name}")["parameters"])
    assert len(form._map_buttons) == 1
