"""The picker behind *Place*: components and plots as tiles in sections, a search on top.

Tiles are placed by dragging them onto the canvas.  A component tile carries its
``type`` on :data:`MIME_TYPE`, a plot tile its kind on :data:`PLOT_MIME`.  Each tile
has an info button in its top-right corner for the documentation, greyed out while
there is none (see :func:`docs_path`).  Plots are found by ``plots.<kind>`` too,
e.g. ``plots.timeseries``.
"""

from __future__ import annotations

import re
from pathlib import Path

from hydrogen.components.icons import icon_path

from .qt import QtCore, QtGui, QtWidgets, Signal
from .style import domain_leaf_color

__all__ = ["MIME_TYPE", "PLOT_MIME", "PLOTS", "ComponentPicker", "docs_path"]

#: Custom drag payload: the component's canonical ``type`` string, UTF-8 encoded.
MIME_TYPE = "application/x-hydrogen-component"
#: Drag payload of a plot tile: the plot's kind (``"timeseries"``, ...), UTF-8.
PLOT_MIME = "application/x-hydrogen-plot"

#: domains in this order, the rest after them by name; plots last
_DOMAINS = ("building", "power", "thermofluid", "control")

#: the plots and tables a canvas can hold, as picker entries
PLOTS = [
    {"type": f"plots.{kind}", "name": name, "domain": "plots", "category": "",
     "summary": summary, "plot": kind}
    for kind, name, summary in (
        ("timeseries", "Timeseries", "A live chart of variables over time."),
        ("table", "Table", "A live table of variable values."),
        ("bar", "Bar chart", "A bar chart of each variable's latest value."),
        ("pie", "Pie chart", "A pie chart of each variable's latest value."),
        ("field3d", "3-D view", "A 3-D view of a component's mesh and fields."),
    )
]

#: where the documentation of a component or plot goes: ``<type>.md``
DOCS_DIR = Path(__file__).resolve().parents[1] / "components" / "docs"


def docs_path(type_name: str) -> Path | None:
    """The documentation of ``type_name`` (``hydrogen.control.PID``,
    ``plots.timeseries``), or ``None`` while it has none."""
    path = DOCS_DIR / f"{type_name}.md"
    return path if path.is_file() else None


def _plot_icon(kind: str, size: int = 40) -> QtGui.QIcon:
    """A small drawn symbol for a plot kind."""
    pix = QtGui.QPixmap(size * 2, size * 2)
    pix.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.scale(size * 2 / 40, size * 2 / 40)
    frame, blue, red = QtGui.QColor("#455a64"), QtGui.QColor("#1e88e5"), QtGui.QColor("#e53935")
    p.setPen(QtGui.QPen(frame, 1.6))
    p.setBrush(QtGui.QColor("#eceff1"))
    p.drawRoundedRect(QtCore.QRectF(3, 5, 34, 30), 3, 3)
    if kind == "timeseries":
        for color, pts in ((blue, [(7, 28), (13, 20), (19, 24), (25, 13), (33, 16)]),
                           (red, [(7, 22), (13, 25), (19, 17), (25, 21), (33, 10)])):
            pen = QtGui.QPen(color, 2)
            pen.setCapStyle(QtCore.Qt.RoundCap)
            pen.setJoinStyle(QtCore.Qt.RoundJoin)
            p.setPen(pen)
            p.drawPolyline([QtCore.QPointF(x, y) for x, y in pts])
    elif kind == "table":
        p.setPen(QtGui.QPen(frame, 1.2))
        for y in (13, 20, 27):
            p.drawLine(QtCore.QPointF(3, y), QtCore.QPointF(37, y))
        p.drawLine(QtCore.QPointF(16, 5), QtCore.QPointF(16, 35))
    elif kind == "bar":
        p.setPen(QtCore.Qt.NoPen)
        for i, (h, color) in enumerate(((12, blue), (20, red), (8, blue), (16, red))):
            p.setBrush(color)
            p.drawRect(QtCore.QRectF(8 + 7 * i, 31 - h, 5, h))
    elif kind == "pie":
        rect = QtCore.QRectF(9, 9, 22, 22)
        p.setPen(QtGui.QPen(QtGui.QColor("white"), 1))
        for start, span, color in ((90, 140, blue), (230, 80, red), (310, 140, QtGui.QColor("#fbc02d"))):
            p.setBrush(color)
            p.drawPie(rect, start * 16, span * 16)
    else:                                       # 3-D view: a little cube
        p.setPen(QtGui.QPen(frame, 1.4))
        front = QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in
                                 ((11, 16), (24, 16), (24, 30), (11, 30))])
        top = QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in
                               ((11, 16), (17, 10), (30, 10), (24, 16))])
        side = QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in
                                ((24, 16), (30, 10), (30, 24), (24, 30))])
        for poly, color in ((front, red), (top, QtGui.QColor("#fbc02d")), (side, blue)):
            p.setBrush(color)
            p.drawPolygon(poly)
    p.end()
    return QtGui.QIcon(pix)


def _title(text: str) -> str:
    """``control_components`` -> ``Control components``."""
    text = text.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def matches(entry: dict, needle: str) -> bool:
    """Every word of ``needle`` is in the name, type, domain, group or summary."""
    hay = " ".join(str(entry.get(k) or "") for k in
                   ("name", "type", "domain", "category", "summary")).lower()
    return all(word in hay for word in needle.lower().split())


class Tile(QtWidgets.QToolButton):
    """One component or plot: its symbol over its name, placed by dragging it
    onto the canvas; an info button in the top-right corner opens its docs."""

    W, H, ICON = 116, 100, 40
    STYLE = ("QToolButton { border: 1px solid palette(mid); border-radius: 8px;"
             " background: palette(base); padding: 4px; }"
             " QToolButton:hover { border: 2px solid palette(highlight); }"
             " QToolButton:pressed { background: palette(midlight); }")
    INFO_STYLE = ("QToolButton { border: 1px solid palette(mid); border-radius: 8px;"
                  " background: palette(window); font-weight: bold; font-style: italic;"
                  " font-family: serif; padding: 0; }"
                  " QToolButton:hover { border-color: palette(highlight); }"
                  " QToolButton:disabled { color: palette(mid); border-color: palette(midlight); }")

    docsRequested = Signal(dict)

    def __init__(self, entry: dict, parent=None):
        super().__init__(parent)
        self.entry = entry
        self.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
        self.setFixedSize(self.W, self.H)
        self.setIconSize(QtCore.QSize(self.ICON, self.ICON))
        self.setStyleSheet(self.STYLE)
        self.setCursor(QtCore.Qt.OpenHandCursor)
        if entry.get("plot"):
            self.setIcon(_plot_icon(entry["plot"], self.ICON))
        else:
            path = icon_path(entry.get("icon"))
            if path:
                self.setIcon(QtGui.QIcon(path))
        self.setText(self._elided(entry["name"]))
        tip = f"<b>{entry['name']}</b><br>{entry.get('summary') or ''}"
        if entry.get("needs_medium"):
            tip += "<br><i>needs a medium</i>"
        self.setToolTip(tip + f"<br><span style='color:gray'>{entry['type']}</span>"
                        "<br><i>drag it onto the canvas</i>")
        self._press = None

        self.docs = docs_path(entry["type"])
        self.info = QtWidgets.QToolButton(self)
        self.info.setText("i")
        self.info.setFixedSize(16, 16)
        self.info.setStyleSheet(self.INFO_STYLE)
        self.info.move(self.W - 16 - 4, 4)
        self.info.setCursor(QtCore.Qt.PointingHandCursor)
        self.info.setEnabled(self.docs is not None)
        self.info.setToolTip("Documentation" if self.docs is not None
                             else "No documentation yet")
        self.info.clicked.connect(lambda: self.docsRequested.emit(self.entry))

    def mime_data(self) -> QtCore.QMimeData:
        """What a drag of this tile carries to the canvas."""
        md = QtCore.QMimeData()
        if self.entry.get("plot"):
            md.setData(PLOT_MIME, QtCore.QByteArray(self.entry["plot"].encode("utf-8")))
        else:
            md.setData(MIME_TYPE, QtCore.QByteArray(self.entry["type"].encode("utf-8")))
            md.setText(self.entry["type"])
        return md

    def _elided(self, name: str) -> str:
        """The name on one line, or on two split between its words
        (``PhotovoltaicsOpenMeteo`` -> ``Photovoltaics`` / ``OpenMeteo``)."""
        metrics = QtGui.QFontMetrics(self.font())
        room = self.W - 12
        if metrics.horizontalAdvance(name) <= room:
            return name
        words = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z0-9]+|[^A-Za-z0-9]+", name) or [name]
        best = None
        for k in range(1, len(words)):
            a, b = "".join(words[:k]), "".join(words[k:])
            width = max(metrics.horizontalAdvance(a), metrics.horizontalAdvance(b))
            if best is None or width < best[0]:
                best = (width, a, b)
        if best is None:
            return metrics.elidedText(name, QtCore.Qt.ElideRight, room)
        _w, a, b = best
        return "\n".join(metrics.elidedText(x, QtCore.Qt.ElideRight, room) for x in (a, b))

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self._press = event.position().toPoint() if hasattr(event, "position") \
                else event.pos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        here = event.position().toPoint() if hasattr(event, "position") else event.pos()
        if (self._press is not None and event.buttons() & QtCore.Qt.LeftButton
                and (here - self._press).manhattanLength()
                >= QtWidgets.QApplication.startDragDistance()):
            self._press = None
            self.setDown(False)
            drag = QtGui.QDrag(self)
            drag.setMimeData(self.mime_data())
            drag.setPixmap(self.icon().pixmap(self.ICON, self.ICON))
            picker = self.window()
            if drag.exec(QtCore.Qt.CopyAction) == QtCore.Qt.CopyAction \
                    and isinstance(picker, ComponentPicker):
                picker.close()               # placed by dropping
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._press = None
        super().mouseReleaseEvent(event)


class _Grid(QtWidgets.QWidget):
    """Tiles in rows as many as fit the width."""

    def __init__(self, tiles: list[Tile], parent=None):
        super().__init__(parent)
        self.tiles = tiles
        self._layout = QtWidgets.QGridLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(4)
        self._columns = 0
        for tile in tiles:
            tile.setParent(self)

    def visible_tiles(self) -> list[Tile]:
        return [t for t in self.tiles if not t.isHidden()]

    def arrange(self, width: int):
        columns = max(1, (width + 4) // (Tile.W + 4))
        shown = self.visible_tiles()
        while self._layout.count():
            self._layout.takeAt(0)
        for i, tile in enumerate(shown):
            self._layout.addWidget(tile, i // columns, i % columns, QtCore.Qt.AlignLeft)
        self._layout.setColumnStretch(columns, 1)
        self._columns = columns
        rows = (len(shown) + columns - 1) // columns
        self.setFixedHeight(rows * (Tile.H + 4))


class ComponentPicker(QtWidgets.QDialog):
    """Search and tiles of the components (``catalog``) and the plots
    (:data:`PLOTS`); a tile is placed by dragging it onto the canvas."""

    refreshRequested = Signal()

    def __init__(self, catalog: list[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Place")
        self.setWindowFlag(QtCore.Qt.Tool, True)       # stays above the main window
        self.resize(820, 640)
        layout = QtWidgets.QVBoxLayout(self)
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText(
            "Search components and plots…  (plots.timeseries finds a plot by its kind)")
        self.search.setClearButtonEnabled(True)
        font = self.search.font()
        font.setPointSize(font.pointSize() + 2)
        self.search.setFont(font)
        self.search.textChanged.connect(self._filter)
        layout.addWidget(self.search)

        self._scroll = QtWidgets.QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._body = QtWidgets.QWidget()
        self._body_layout = QtWidgets.QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(4, 4, 4, 4)
        self._scroll.setWidget(self._body)
        layout.addWidget(self._scroll, 1)

        bottom = QtWidgets.QHBoxLayout()
        self.count_label = QtWidgets.QLabel()
        self._none = QtWidgets.QLabel("Nothing matches.")
        self._none.setVisible(False)
        refresh = QtWidgets.QPushButton("Refresh data")
        refresh.setToolTip("Reload the component catalogue and rebuild placed "
                           "canvas components from the latest metadata.")
        refresh.clicked.connect(self.refreshRequested.emit)
        bottom.addWidget(self.count_label, 1)
        bottom.addWidget(self._none)
        bottom.addWidget(refresh)
        layout.addLayout(bottom)

        self._sections: list[tuple[QtWidgets.QWidget, list[tuple[QtWidgets.QLabel, _Grid]]]] = []
        self.set_catalog(catalog)

    # -- contents --------------------------------------------------------- #
    def set_catalog(self, catalog: list[dict]):
        while self._body_layout.count():
            item = self._body_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._sections = []
        by_domain: dict[str, dict[str, list[dict]]] = {}
        for entry in [*catalog, *PLOTS]:
            category = entry.get("category")
            by_domain.setdefault(entry["domain"], {}).setdefault(
                "components" if category is None else category, []).append(entry)
        order = [d for d in _DOMAINS if d in by_domain] + sorted(
            d for d in by_domain if d not in (*_DOMAINS, "plots")) + ["plots"]
        for domain in order:
            section = QtWidgets.QWidget()
            sl = QtWidgets.QVBoxLayout(section)
            sl.setContentsMargins(0, 2, 0, 8)
            sl.setSpacing(4)
            head = QtWidgets.QLabel(_title(domain))
            font = head.font()
            font.setPointSize(font.pointSize() + 4)
            font.setBold(True)
            head.setFont(font)
            head.setProperty("domain", domain)
            sl.addWidget(head)
            groups = []
            for category in sorted(by_domain[domain]):
                label = QtWidgets.QLabel(_title(category))     # none for plots
                font = label.font()
                font.setBold(True)
                label.setFont(font)
                tiles = []
                entries = by_domain[domain][category]
                if domain != "plots":                         # plots in their own order
                    entries = sorted(entries, key=lambda e: e["name"])
                for entry in entries:
                    tile = Tile(entry)
                    tile.docsRequested.connect(self._show_docs)
                    tiles.append(tile)
                grid = _Grid(tiles)
                sl.addWidget(label)
                sl.addWidget(grid)
                groups.append((label, grid))
            self._body_layout.addWidget(section)
            self._sections.append((section, groups))
        self._body_layout.addStretch(1)
        domains = len(by_domain) - 1
        self.count_label.setText(
            f"{len(catalog)} components in {domains} domains, {len(PLOTS)} plots"
            " — drag a tile onto the canvas")
        self.restyle()
        self._filter(self.search.text())

    def tiles(self) -> list[Tile]:
        return [t for _s, groups in self._sections for _l, g in groups for t in g.tiles]

    def visible_tiles(self) -> list[Tile]:
        return [t for section, groups in self._sections if not section.isHidden()
                for _label, grid in groups if not grid.isHidden()
                for t in grid.visible_tiles()]

    def restyle(self):
        """Colour the domain headings for the active theme."""
        for section, _groups in self._sections:
            head = section.layout().itemAt(0).widget()
            color = domain_leaf_color(head.property("domain")).name()
            head.setStyleSheet(f"color: {color};")

    # -- search ----------------------------------------------------------- #
    def _filter(self, text: str):
        needle = text.strip()
        any_shown = False
        for section, groups in self._sections:
            section_shown = False
            for label, grid in groups:
                for tile in grid.tiles:
                    tile.setHidden(bool(needle) and not matches(tile.entry, needle))
                shown = bool(grid.visible_tiles())
                label.setHidden(not shown or not label.text())
                grid.setHidden(not shown)
                section_shown |= shown
            section.setHidden(not section_shown)
            any_shown |= section_shown
        self._none.setVisible(not any_shown)
        self._arrange()
        self._scroll.verticalScrollBar().setValue(0)      # the matches from the top

    def _arrange(self):
        width = self._scroll.viewport().width() - 8
        for _section, groups in self._sections:
            for _label, grid in groups:
                grid.arrange(width)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._arrange()

    def showEvent(self, event):
        super().showEvent(event)
        self.search.setFocus()
        self.search.selectAll()
        QtCore.QTimer.singleShot(0, self._arrange)

    # -- documentation ---------------------------------------------------- #
    def _show_docs(self, entry: dict):
        path = docs_path(entry["type"])
        if path is None:
            return
        from .docs_view import DocsWindow
        view = DocsWindow(entry["name"], path, self)
        view.show()
