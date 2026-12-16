"""Pick a place on a map.

`pick_place(parent, latitude, longitude)` opens the window and returns
``(latitude, longitude)`` in degrees, or None if it was cancelled.

A component needs no code for it: `FieldsForm` offers the map for every pair of
parameters marked as a place, e.g. with the ready-made annotations ::

    from hydrogen.paramspec import Latitude, Longitude

    def __init__(self, latitude: Latitude = 49.2, longitude: Longitude = 16.6): ...

Map and search come from OpenStreetMap.  Their terms ask a program to say its
name, show the credit, keep what it downloaded, search only when the user asks
and be able to change to another server, hence these environment variables:

* ``HYDROGEN_MAP_TILES``: address of the pictures, with ``{z}``, ``{x}``, ``{y}``
* ``HYDROGEN_MAP_CREDIT``: who made that map, shown in the corner
* ``HYDROGEN_MAP_SEARCH``: address of a Nominatim server
"""

from __future__ import annotations

import json
import math
import os
import time

from .qt import QtCore, QtGui, QtNetwork, QtWidgets, Signal, exec_

__all__ = ["MapDialog", "MapView", "available", "pick_place"]

_TILES = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
_SEARCH = "https://nominatim.openstreetmap.org/search"
_CREDIT = '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>'
_FIX = '<a href="https://www.openstreetmap.org/fixthemap">Report a map issue</a>'

_SIZE = 256                                  # of a tile, in pixels
_MAX_ZOOM = 19
_MAX_LATITUDE = 85.0511                      # the map is a square up to here
_KEPT = 400                                  # pictures in memory
_DECIMALS = 5                                # about a metre


def available() -> bool:
    return QtNetwork is not None


def _agent() -> str:
    from importlib.metadata import PackageNotFoundError, version
    try:
        return f"Hydrogen-simulator/{version('hydrogen')}"
    except PackageNotFoundError:
        return "Hydrogen-simulator"


_manager = None


def _network():
    """One for the whole program, with what was downloaded kept on disk."""
    global _manager
    if _manager is None:
        from ..plotting import local_results_path
        _manager = QtNetwork.QNetworkAccessManager(QtCore.QCoreApplication.instance())
        _manager.setTransferTimeout(20000)
        cache = QtNetwork.QNetworkDiskCache(_manager)
        cache.setCacheDirectory(os.path.dirname(local_results_path("online/map", "x")))
        cache.setMaximumCacheSize(100 * 1024 * 1024)
        _manager.setCache(cache)
    return _manager


def _request(address, only_cache=False):
    R = QtNetwork.QNetworkRequest
    request = R(QtCore.QUrl(address))
    request.setHeader(R.UserAgentHeader, _agent())
    if only_cache:
        request.setAttribute(R.CacheLoadControlAttribute, R.AlwaysCache)
    return request


def _failed(reply) -> bool:
    return reply.error() != QtNetwork.QNetworkReply.NoError


# Web Mercator: the world is the square 0..1 x 0..1, y down from the north.
def to_square(latitude: float, longitude: float) -> tuple[float, float]:
    latitude = max(-_MAX_LATITUDE, min(_MAX_LATITUDE, latitude))
    return ((longitude + 180.0) / 360.0,
            0.5 - math.asinh(math.tan(math.radians(latitude))) / (2.0 * math.pi))


def from_square(x: float, y: float) -> tuple[float, float]:
    """Latitude and longitude, the latter within -180..180."""
    return (math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y)))),
            (x % 1.0) * 360.0 - 180.0)


class MapView(QtWidgets.QWidget):
    """The map with a pin.  Drag moves it, the wheel zooms, a click sets the pin."""

    picked = Signal(float, float)

    def __init__(self, latitude=0.0, longitude=0.0, zoom=9):
        super().__init__()
        self.setMinimumSize(320, 240)
        self.setCursor(QtCore.Qt.CrossCursor)
        self._address = os.environ.get("HYDROGEN_MAP_TILES") or _TILES
        self._pictures: dict = {}            # (zoom, column, row) -> pixmap
        self._loading: dict = {}
        self._broken: dict = {}              # -> when it failed
        self._problem = ""
        self._wheel = 0
        self._press = self._last = None
        self._zoom = zoom
        self.pin = (latitude, longitude)
        self._centre = to_square(latitude, longitude)

        credit = os.environ.get("HYDROGEN_MAP_CREDIT") or (
            f"{_CREDIT} · {_FIX}" if self._address == _TILES else "")
        self._credit = QtWidgets.QLabel(credit, self)
        self._credit.setOpenExternalLinks(True)
        self._credit.setCursor(QtCore.Qt.ArrowCursor)
        self._credit.setStyleSheet(
            "background: rgba(255,255,255,215); color: #222; padding: 2px 5px;")
        self._credit.setVisible(bool(credit))
        self._buttons = []
        for text, step, tip in (("+", 1, "Zoom in"), ("−", -1, "Zoom out")):
            b = QtWidgets.QToolButton(self)
            b.setText(text)
            b.setToolTip(tip)
            b.setCursor(QtCore.Qt.ArrowCursor)
            b.setFixedSize(30, 30)
            b.clicked.connect(lambda *_, s=step: self.zoom_by(s))
            self._buttons.append(b)

    # -- what is shown ---------------------------------------------------- #
    @property
    def zoom(self) -> int:
        return self._zoom

    def _scale(self) -> float:
        return _SIZE * 2.0 ** self._zoom

    def _corner(self) -> tuple[float, float]:
        s = self._scale()
        return (self._centre[0] * s - self.width() / 2, self._centre[1] * s - self.height() / 2)

    def place_at(self, pos) -> tuple[float, float]:
        (x0, y0), s = self._corner(), self._scale()
        return from_square((x0 + pos.x()) / s, min(1.0, max(0.0, (y0 + pos.y()) / s)))

    def position_of(self, latitude, longitude) -> "QtCore.QPointF":
        """On the copy of the world that is nearest to the middle."""
        x, y = to_square(latitude, longitude)
        x += round(self._centre[0] - x)
        (x0, y0), s = self._corner(), self._scale()
        return QtCore.QPointF(x * s - x0, y * s - y0)

    def show_place(self, latitude, longitude, zoom=None):
        if zoom is not None:
            self._zoom = max(1, min(_MAX_ZOOM, int(zoom)))
        self._move_to(*to_square(latitude, longitude))

    def set_pin(self, latitude, longitude):
        self.pin = (latitude, longitude)
        self.update()

    def _move_to(self, x, y):
        self._centre = (x % 1.0, max(0.0, min(1.0, y)))
        self.update()

    def zoom_by(self, steps, pos=None):
        """Zoom; the place under ``pos`` stays where it is."""
        new = max(1, min(_MAX_ZOOM, self._zoom + steps))
        if new == self._zoom:
            return
        dx, dy = ((pos.x() - self.width() / 2, pos.y() - self.height() / 2)
                  if pos is not None else (0.0, 0.0))
        old = self._scale()
        self._zoom = new
        shift = 1.0 / old - 1.0 / self._scale()
        self._move_to(self._centre[0] + dx * shift, self._centre[1] + dy * shift)

    # -- pictures --------------------------------------------------------- #
    def _load(self, tile):
        if tile in self._loading or time.monotonic() - self._broken.get(tile, -1e9) < 15.0:
            return
        z, x, y = tile
        address = (self._address.replace("{z}", str(z)).replace("{x}", str(x))
                   .replace("{y}", str(y)))
        self._get(tile, address, False)

    def _get(self, tile, address, only_cache):
        reply = _network().get(_request(address, only_cache))
        self._loading[tile] = reply
        reply.finished.connect(lambda: self._loaded(tile, address, reply, only_cache))

    def _loaded(self, tile, address, reply, only_cache):
        reply.deleteLater()
        if self._loading.get(tile) is not reply:
            return                           # no longer wanted
        del self._loading[tile]
        picture = QtGui.QPixmap()
        if _failed(reply) or not picture.loadFromData(reply.readAll()):
            if not only_cache:               # no network: an old picture will do
                self._problem = reply.errorString() if _failed(reply) else "no picture in the answer"
                self._get(tile, address, True)
                return
            self._broken[tile] = time.monotonic()
        else:
            self._pictures[tile] = picture
            if not only_cache:
                self._problem = ""
            while len(self._pictures) > _KEPT:
                del self._pictures[next(iter(self._pictures))]
        self.update()

    def stop(self):
        """Forget downloads that are under way."""
        loading, self._loading = self._loading, {}
        for reply in loading.values():
            reply.abort()

    # -- drawing ---------------------------------------------------------- #
    def paintEvent(self, _event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QtGui.QColor("#dde3e6"))
        (x0, y0), n = self._corner(), 2 ** self._zoom
        wanted, missing = set(), False
        for row in range(max(0, math.floor(y0 / _SIZE)),
                         min(n - 1, math.floor((y0 + self.height()) / _SIZE)) + 1):
            for column in range(math.floor(x0 / _SIZE),
                                math.floor((x0 + self.width()) / _SIZE) + 1):
                tile = (self._zoom, column % n, row)
                wanted.add(tile)
                target = QtCore.QRectF(round(column * _SIZE - x0), round(row * _SIZE - y0),
                                       _SIZE, _SIZE)
                picture = self._pictures.get(tile)
                if picture is not None:
                    p.drawPixmap(target, picture, QtCore.QRectF(picture.rect()))
                    continue
                missing |= tile in self._broken
                self._draw_coarser(p, target, tile)
                self._load(tile)
        for tile in [t for t in self._loading if t not in wanted]:
            self._loading.pop(tile).abort()
        self._draw_pin(p)
        if missing and self._problem:
            p.setPen(QtGui.QColor("#7a1f1f"))
            p.drawText(self.rect().adjusted(50, 12, -50, -12),
                       int(QtCore.Qt.AlignTop | QtCore.Qt.AlignHCenter | QtCore.Qt.TextWordWrap),
                       f"No map: {self._problem}\nYou can type the coordinates below.")

    def _draw_coarser(self, p, target, tile):
        """A piece of a picture from a lower zoom, until the right one is there."""
        z, x, y = tile
        for up in range(1, min(z, 6) + 1):
            picture = self._pictures.get((z - up, x >> up, y >> up))
            if picture is not None:
                w = picture.width() / 2 ** up
                p.drawPixmap(target, picture, QtCore.QRectF(
                    (x % 2 ** up) * w, (y % 2 ** up) * w, w, w))
                return

    def _draw_pin(self, p):
        tip = self.position_of(*self.pin)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        shape = QtGui.QPainterPath(tip)
        shape.cubicTo(tip + QtCore.QPointF(-4, -12), tip + QtCore.QPointF(-12, -17),
                      tip + QtCore.QPointF(-12, -26))
        shape.arcTo(QtCore.QRectF(tip.x() - 12, tip.y() - 38, 24, 24), 180, -180)
        shape.cubicTo(tip + QtCore.QPointF(12, -17), tip + QtCore.QPointF(4, -12), tip)
        p.setPen(QtGui.QPen(QtGui.QColor("#ffffff"), 1.5))
        p.setBrush(QtGui.QColor("#c62828"))
        p.drawPath(shape)
        p.setBrush(QtGui.QColor("#ffffff"))
        p.drawEllipse(tip + QtCore.QPointF(0, -26), 4, 4)

    def resizeEvent(self, _event):
        self._credit.adjustSize()
        self._credit.move(self.width() - self._credit.width(),
                          self.height() - self._credit.height())
        for i, b in enumerate(self._buttons):
            b.move(10, 10 + 32 * i)

    # -- mouse ------------------------------------------------------------ #
    @staticmethod
    def _pos(event):
        return event.position() if hasattr(event, "position") else event.localPos()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self._press = self._last = self._pos(event)

    def mouseMoveEvent(self, event):
        if self._last is None:
            return
        pos = self._pos(event)
        if self._press is not None:          # still a click?
            if (pos - self._press).manhattanLength() < QtWidgets.QApplication.startDragDistance():
                return
            self._press = None
            self.setCursor(QtCore.Qt.ClosedHandCursor)
        d, self._last = pos - self._last, pos
        s = self._scale()
        self._move_to(self._centre[0] - d.x() / s, self._centre[1] - d.y() / s)

    def mouseReleaseEvent(self, event):
        if event.button() != QtCore.Qt.LeftButton:
            return
        if self._press is not None:
            latitude, longitude = (round(v, _DECIMALS) for v in self.place_at(self._press))
            self.set_pin(latitude, longitude)
            self.picked.emit(latitude, longitude)
        self._press = self._last = None
        self.setCursor(QtCore.Qt.CrossCursor)

    def wheelEvent(self, event):
        self._wheel += event.angleDelta().y()
        steps = int(self._wheel / 120)       # (a touchpad sends many small ones)
        if steps:
            self._wheel -= 120 * steps
            pos = event.position() if hasattr(event, "position") else event.posF()
            self.zoom_by(steps, pos)
        event.accept()


class MapDialog(QtWidgets.QDialog):
    def __init__(self, parent=None, latitude=None, longitude=None):
        super().__init__(parent)
        self.setWindowTitle("Choose a place")
        known = latitude is not None and longitude is not None
        latitude = max(-90.0, min(90.0, latitude)) if known else 0.0
        longitude = (longitude + 180.0) % 360.0 - 180.0 if known else 0.0
        self.map = MapView(latitude, longitude, 10 if known else 2)
        self.map.picked.connect(self._picked)
        self._reply = None
        self._asked = 0.0
        self._answers: dict = {}

        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Find a town or an address, then press Enter")
        self.search.setClearButtonEnabled(True)
        self.search.returnPressed.connect(self.find_place)
        self._find = QtWidgets.QPushButton("Find")
        self._find.clicked.connect(self.find_place)
        self.results = QtWidgets.QListWidget()
        self.results.setMaximumHeight(110)
        self.results.hide()
        self.results.itemClicked.connect(self._chosen)
        self.results.itemActivated.connect(self._chosen)
        self._note = QtWidgets.QLabel()
        self._note.hide()

        self._fields = []
        row = QtWidgets.QHBoxLayout()
        for name, limit, value in (("Latitude", 90.0, latitude), ("Longitude", 180.0, longitude)):
            box = QtWidgets.QDoubleSpinBox()
            box.setRange(-limit, limit)
            box.setDecimals(_DECIMALS)
            box.setSingleStep(0.01)
            box.setSuffix(" °")
            box.setValue(value)
            box.valueChanged.connect(self._typed)
            row.addWidget(QtWidgets.QLabel(name))
            row.addWidget(box)
            self._fields.append(box)
        row.addStretch(1)
        self._buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        row.addWidget(self._buttons)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.search, 1)
        top.addWidget(self._find)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self._note)
        layout.addWidget(self.results)
        layout.addWidget(self.map, 1)
        layout.addLayout(row)
        self.resize(820, 640)
        self.search.setFocus()

    def keyPressEvent(self, event):
        """Enter belongs to the search and the numbers: it does not close the window."""
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            button = self.focusWidget()
            if isinstance(button, QtWidgets.QPushButton):
                button.click()
            return
        super().keyPressEvent(event)

    def place(self) -> tuple[float, float]:
        return tuple(round(box.value(), _DECIMALS) for box in self._fields)

    def _picked(self, *place):
        for box, value in zip(self._fields, place):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)

    def _typed(self, *_):
        self.map.set_pin(*self.place())
        self.map.show_place(*self.place())

    # -- search ----------------------------------------------------------- #
    def find_place(self):
        text = " ".join(self.search.text().split())
        if not text or self._reply is not None:
            return
        if text in self._answers:
            self._show(self._answers[text])
            return
        self._tell("Searching…")
        self._find.setEnabled(False)
        wait = max(0.0, 1.0 - (time.monotonic() - self._asked))   # one a second at most
        self._reply = "waiting"
        QtCore.QTimer.singleShot(int(wait * 1000), self, lambda: self._ask(text))

    def _ask(self, text):
        if self._reply != "waiting":         # closed meanwhile
            return
        self._asked = time.monotonic()
        address = QtCore.QUrl(os.environ.get("HYDROGEN_MAP_SEARCH") or _SEARCH)
        query = QtCore.QUrlQuery()
        for key, value in (("q", text), ("format", "jsonv2"), ("limit", "8")):
            query.addQueryItem(key, bytes(QtCore.QUrl.toPercentEncoding(value)).decode())
        address.setQuery(query)
        request = _request(address)
        language = QtCore.QLocale().name().replace("_", "-")
        request.setRawHeader(b"Accept-Language", f"{language}, en;q=0.5".encode())
        self._reply = reply = _network().get(request)
        reply.finished.connect(lambda: self._answered(text, reply))

    def _answered(self, text, reply):
        reply.deleteLater()
        if self._reply is not reply:
            return
        self._reply = None
        self._find.setEnabled(True)
        if _failed(reply):
            self._tell(f"The search failed: {reply.errorString()}")
            return
        try:
            places = [(str(p["display_name"]), float(p["lat"]), float(p["lon"]),
                       _zoom_for(p.get("boundingbox")))
                      for p in json.loads(bytes(reply.readAll()))]
        except (ValueError, KeyError, TypeError):
            self._tell("The search gave an answer that could not be read.")
            return
        self._answers[text] = places
        self._show(places)

    def _show(self, places):
        self.results.clear()
        for place in places:
            item = QtWidgets.QListWidgetItem(place[0])
            item.setData(QtCore.Qt.UserRole, place[1:])
            self.results.addItem(item)
        self.results.setVisible(len(places) > 1)
        self._tell("" if places else "Nothing found.")
        if places:
            self.results.setCurrentRow(0)
            self._chosen(self.results.item(0))

    def _chosen(self, item):
        latitude, longitude, zoom = item.data(QtCore.Qt.UserRole)
        self._picked(latitude, longitude)
        self.map.set_pin(*self.place())
        self.map.show_place(latitude, longitude, zoom)

    def _tell(self, text):
        self._note.setText(text)
        self._note.setVisible(bool(text))

    def done(self, result):
        reply, self._reply = self._reply, None
        if reply not in (None, "waiting"):
            reply.abort()
        self.map.stop()
        super().done(result)


def _zoom_for(box) -> int:
    """The zoom at which the area (south, north, west, east) fills the window."""
    try:
        south, north, west, east = map(float, box)
    except (TypeError, ValueError):
        return 13
    (x1, y1), (x2, y2) = to_square(north, west), to_square(south, east)
    size = max(x2 - x1, y2 - y1, 1e-6)
    return max(2, min(16, int(math.log2(500.0 / _SIZE / size))))


def pick_place(parent=None, latitude=None, longitude=None):
    """Let the user choose; ``(latitude, longitude)`` or None."""
    dialog = MapDialog(parent, latitude, longitude)
    try:
        return dialog.place() if exec_(dialog) == QtWidgets.QDialog.Accepted else None
    finally:
        dialog.deleteLater()
