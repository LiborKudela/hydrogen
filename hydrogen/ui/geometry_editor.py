"""The geometry editor: a build script, the body it makes in 3-D, and an AI chat.

The script is either a list of named shapes (`hydrogen.fem.geometry`) or a GMSH
script in Python; a selector switches between the two, and each keeps its own
text.  *Build* runs the script in a process of its own
(`hydrogen.service.geometry_job`), shows the mesh with its named regions and
surfaces, and a field for every parameter the script exposes.

The chat is not connected to an AI yet.  To connect one, set
`GeometryEditor.assistant` to a function ``(request, reply)``: ``request`` is the
dict of `GeometryEditor.request`, and ``reply(text, script=None)``, callable from
any thread, shows the answer and, with a script, puts it in the editor (which can
be undone) and builds it."""

from __future__ import annotations

import html
import json
import re
import sys
import tempfile
from pathlib import Path

from ..service.geometry_job import LINE, PARAMETERS
from . import theme
from .field_view import FieldView, read_mesh_file
from .preparer import PrepareJob
from .qt import QtCore, QtGui, QtWidgets, Signal, exec_, install_wheel_guard

__all__ = ["GeometryEditor", "LANGUAGES", "language_of", "main"]

#: script type -> name in the selector
LANGUAGES = {"shapes": "Shapes (simple)", "gmsh": "GMSH (Python)"}

_STARTERS = {"shapes": '''\
from hydrogen.fem.geometry import Size, geometry


@geometry
def sand_tank(g,
              d: Size("Sand diameter", "m", 1, 10) = 2.0,
              h: Size("Sand height", "m", 0.5, 10) = 1.5,
              n_pipes: Size("Number of pipes", "1", 1, 12) = 4):
    """Insulated sand cylinder with a heater and vertical gas pipes."""
    wall = 0.2          # fixed: not a parameter

    # solids: each is a region; where they overlap, the later one wins
    g.cylinder("insulation", d=d + 2 * wall, h=h + 2 * wall, at=(0, 0, -wall))
    g.cylinder("sand", d=d, h=h)
    g.cylinder("heater", d=0.2, h=0.5 * h, at=(0, 0, 0.25 * h))

    # holes for 1-D pipes: each wall is a surface, cut into segments
    for k, (x, y) in enumerate(g.ring(n_pipes, radius=0.3 * d)):
        g.channel(f"pipe_{k}", d=0.1, start=(x, y, 0), end=(x, y, h),
                  segments=5, extend=wall)

    # names for other faces; the rest is "outer"
    g.surface("ground", of="insulation", side="bottom")

    g.mesh_size(0.3)
    g.refine("pipe_*", 0.05)
''', "gmsh": '''\
import gmsh


def build(model, d=1.0, h=1.0, size=0.15):
    """A cylinder.  The arguments are the parameters."""
    occ = model.occ
    body = occ.addCylinder(0, 0, 0, 0, 0, h, d / 2)
    occ.synchronize()

    # the names the FEM model uses
    model.addPhysicalGroup(3, [body], name="body")
    faces = [tag for _, tag in model.getBoundary([(3, body)], oriented=False)]
    model.addPhysicalGroup(2, faces, name="outer")

    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    model.mesh.generate(3)
'''}

_KEYWORDS = ("and as assert break class continue def del elif else except False finally for "
             "from if import in is lambda None not or pass raise return True try while with "
             "yield").split()


def language_of(text: str) -> str:
    """Which type of script ``text`` is."""
    return "shapes" if re.search(r"^\s*@(\w+\.)*geometry\b", text, re.M) else "gmsh"


class _Highlighter(QtGui.QSyntaxHighlighter):
    """Python, coarsely: keywords, numbers, strings, comments."""

    _RULES = [(re.compile(p), c) for p, c in (
        (r"\b(?:" + "|".join(_KEYWORDS) + r")\b", "keyword"),
        (r"\b\d[\w.]*", "number"), (r"^\s*@[\w.]+", "keyword"),
        (r"(?:\"\"\".*?(?:\"\"\"|$)|[rf]?\"(?:\\.|[^\"\\])*\"|[rf]?'(?:\\.|[^'\\])*')"
         r"|#.*$", "text"))]

    def highlightBlock(self, text):  # noqa: N802 (Qt naming)
        dark = theme.is_dark()
        colors = {"keyword": "#c792ea" if dark else "#8b2fa8",
                  "number": "#f0a66a" if dark else "#a8500c",
                  "string": "#8fce8f" if dark else "#2b7a3a",
                  "comment": "#8a93a3" if dark else "#6d7686"}
        for pattern, kind in self._RULES:    # (strings and comments paint over the rest)
            for m in pattern.finditer(text):
                if kind == "text":
                    color = colors["comment" if m[0].startswith("#") else "string"]
                else:
                    color = colors[kind]
                self.setFormat(m.start(), len(m[0]), QtGui.QColor(color))


class _Gutter(QtWidgets.QWidget):
    def __init__(self, code):
        super().__init__(code)
        self._code = code

    def paintEvent(self, event):  # noqa: N802
        self._code.paint_gutter(event, self)


class CodeEdit(QtWidgets.QPlainTextEdit):
    """Script text with line numbers; one line can be marked as wrong."""

    def __init__(self):
        super().__init__()
        self.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.setTabStopDistance(4 * self.fontMetrics().horizontalAdvance(" "))
        self._gutter = _Gutter(self)
        self._highlighter = _Highlighter(self.document())
        self.blockCountChanged.connect(self._fit_gutter)
        self.updateRequest.connect(lambda *_: self._gutter.update())
        self._fit_gutter()

    def _gutter_width(self):
        return 14 + self.fontMetrics().horizontalAdvance("9") * max(
            2, len(str(self.blockCount())))

    def _fit_gutter(self, *_):
        self.setViewportMargins(self._gutter_width(), 0, 0, 0)
        r = self.contentsRect()
        self._gutter.setGeometry(r.left(), r.top(), self._gutter_width(), r.height())

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self._fit_gutter()

    def paint_gutter(self, event, widget):
        painter = QtGui.QPainter(widget)
        painter.setFont(self.font())
        painter.setPen(QtGui.QColor(theme.current().muted))
        block = self.firstVisibleBlock()
        while block.isValid():
            r = self.blockBoundingGeometry(block).translated(self.contentOffset())
            if r.top() > event.rect().bottom():
                break
            painter.drawText(0, int(r.top()), widget.width() - 8, int(r.height()),
                             int(QtCore.Qt.AlignRight), str(block.blockNumber() + 1))
            block = block.next()
        painter.end()

    def keyPressEvent(self, event):  # noqa: N802
        if event.key() == QtCore.Qt.Key_Tab:
            self.insertPlainText("    ")
        elif event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter) and \
                event.modifiers() in (QtCore.Qt.NoModifier, QtCore.Qt.KeypadModifier):
            line = self.textCursor().block().text()[:self.textCursor().positionInBlock()]
            indent = line[:len(line) - len(line.lstrip())]
            self.insertPlainText("\n" + indent + ("    " if line.rstrip().endswith(":") else ""))
        else:
            super().keyPressEvent(event)

    def mark_line(self, number: int | None):
        """Mark line ``number`` (from 1) and show it; None: no mark."""
        marks = []
        block = self.document().findBlockByNumber(number - 1) if number else None
        if block is not None and block.isValid():
            mark = QtWidgets.QTextEdit.ExtraSelection()
            mark.cursor = QtGui.QTextCursor(block)
            mark.format.setBackground(QtGui.QColor(220, 60, 60, 60))
            mark.format.setProperty(QtGui.QTextFormat.FullWidthSelection, True)
            marks.append(mark)
            self.setTextCursor(mark.cursor)
            self.ensureCursorVisible()
        self.setExtraSelections(marks)

    def replace_all(self, text: str):
        """New text as one edit, which undo takes back."""
        cursor = QtGui.QTextCursor(self.document())
        cursor.select(QtGui.QTextCursor.Document)
        cursor.insertText(text)


class _Input(QtWidgets.QPlainTextEdit):
    """Enter sends, Shift+Enter starts a new line."""

    sent = Signal()

    def keyPressEvent(self, event):  # noqa: N802
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter) and not (
                event.modifiers() & QtCore.Qt.ShiftModifier):
            self.sent.emit()
        else:
            super().keyPressEvent(event)


class ChatPanel(QtWidgets.QWidget):
    """The conversation: what was said, and a box to say more."""

    sent = Signal(str)

    def __init__(self):
        super().__init__()
        self.history: list[dict] = []
        self._log = QtWidgets.QTextBrowser()
        self._input = _Input()
        self._input.setPlaceholderText(
            "What should be built, and which sizes should be parameters?")
        self._input.setFixedHeight(64)
        self._input.sent.connect(self.send)
        self._send = QtWidgets.QPushButton("Send")
        self._send.clicked.connect(self.send)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self._input, 1)
        row.addWidget(self._send)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._log, 1)
        lay.addLayout(row)

    def send(self):
        text = self._input.toPlainText().strip()
        if text:
            self._input.clear()
            self.add("user", text)
            self.sent.emit(text)

    def add(self, who: str, text: str):
        """``who``: "user", "assistant", or "note" (not part of the conversation)."""
        if who != "note":
            self.history.append({"role": who, "text": text})
        body = html.escape(text).replace("\n", "<br>")
        name = {"user": "You", "assistant": "AI"}.get(who)
        self._log.append(f"<p><b>{name}</b><br>{body}</p>" if name else
                         f'<p style="color:{theme.current().muted}">{body}</p>')


class _Job(PrepareJob):
    MODULE = "hydrogen.service.geometry_job"


class GeometryEditor(QtWidgets.QMainWindow):
    """The window (see module docstring)."""

    #: a build ended: whether it made a mesh
    built = Signal(bool)
    _line = Signal(object, str)
    _end = Signal(object, int)
    _replied = Signal(str, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
        self.resize(1500, 920)
        self.assistant = None
        self.parameters: list[dict] = []
        self.problem = ""
        self._values: dict = {}              # what the user set, over the defaults
        self._fields: dict = {}
        self._job = None
        self._tried = None                   # the script last built
        self._folder = tempfile.TemporaryDirectory(prefix="hydrogen_geometry_")
        self._count = 0
        self._language = "shapes"
        self._others = dict(_STARTERS)       # the text of the type not shown
        self._paths: dict = {}

        self.language = QtWidgets.QComboBox()
        for key, label in LANGUAGES.items():
            self.language.addItem(label, key)
        self.language.setToolTip("Type of the script.  Each type keeps its own text.")
        self.language.currentIndexChanged.connect(self._on_language)
        self._build_btn = QtWidgets.QPushButton("Build")
        self._build_btn.setToolTip("Run the script and show the body (Ctrl+Enter)")
        self._build_btn.clicked.connect(self.build)
        self._stop_btn = QtWidgets.QPushButton("Stop")
        self._stop_btn.clicked.connect(self.stop)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Script type"))
        top.addWidget(self.language)
        top.addStretch(1)
        top.addWidget(self._build_btn)
        top.addWidget(self._stop_btn)
        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            QtGui.QShortcut(QtGui.QKeySequence(keys), self, activated=self.build)

        self.code = CodeEdit()
        self.code.setPlainText(_STARTERS["shapes"])
        self.code.document().setModified(False)
        self.code.document().modificationChanged.connect(self._sync_title)
        self.code.textChanged.connect(self._on_text)
        self.chat = ChatPanel()
        self.chat.add("note", "Describe the body, which sizes should be parameters, and "
                              "which surfaces need a name.  No AI is connected yet.")
        self.chat.sent.connect(self._on_message)
        script = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(script)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(top)
        lay.addWidget(self.code, 1)
        left = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        left.addWidget(script)
        left.addWidget(self.chat)
        left.setSizes([620, 260])

        self.view = FieldView()
        self.view.settings.update(mesh_only=True, title="Geometry")
        self.view.set_editing(True)
        self._form = QtWidgets.QFormLayout()
        box = QtWidgets.QWidget()
        box.setLayout(self._form)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(box)
        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        right.addWidget(self.view)
        right.addWidget(scroll)
        right.setSizes([740, 140])
        both = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        both.addWidget(left)
        both.addWidget(right)
        both.setSizes([680, 820])

        self._status = QtWidgets.QLabel("")
        self._status.setWordWrap(True)
        self._bar = QtWidgets.QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setFixedHeight(8)
        self._bar.setTextVisible(False)
        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        lay.addWidget(both, 1)
        lay.addWidget(self._bar)
        lay.addWidget(self._status)
        self.setCentralWidget(central)

        menu = self.menuBar().addMenu("&File")
        for text, keys, do in (("&Open script…", QtGui.QKeySequence.Open, self._ask_open),
                               ("&Save script", QtGui.QKeySequence.Save, self.save),
                               ("Save script &as…", QtGui.QKeySequence.SaveAs, self.save_as)):
            act = menu.addAction(text)
            act.setShortcut(QtGui.QKeySequence(keys))
            act.triggered.connect(lambda _=False, do=do: do())

        self._wait = QtCore.QTimer(self)     # a parameter is being changed
        self._wait.setSingleShot(True)
        self._wait.setInterval(500)
        self._wait.timeout.connect(self.build)
        self._line.connect(self._on_line)
        self._end.connect(self._on_end)
        self._replied.connect(self._on_reply)
        self._sync_title()
        self._sync_build()

    # -- the script --------------------------------------------------------- #
    def script(self) -> str:
        return self.code.toPlainText()

    def set_script(self, text: str, language: str | None = None):
        """Put ``text`` in the editor, as an edit that can be undone."""
        self.set_language(language or self._language)
        self.code.replace_all(text)

    def set_language(self, key: str):
        self.language.setCurrentIndex(self.language.findData(key))

    def _on_language(self, _index):
        key = self.language.currentData()
        if key == self._language:
            return
        self.stop()
        self._others[self._language] = (self.script(), self.code.document().isModified())
        text = self._others[key]
        text, modified = text if isinstance(text, tuple) else (text, False)
        self._language = key
        self._values, self._tried, self.problem = {}, None, ""
        self._show_parameters([])
        self.code.setPlainText(text)
        self.code.document().setModified(modified)
        self.view.show_state({"status": "Press Build to see the body."})
        self._sync_title()
        self._sync_build()

    def _on_text(self):
        if self.code.extraSelections():
            self.code.mark_line(None)
        self._sync_build()

    # -- files ---------------------------------------------------------------- #
    def _sync_title(self, *_):
        path = self._paths.get(self._language)
        star = "*" if self.code.document().isModified() else ""
        self.setWindowTitle(f"Geometry editor — {path.name if path else 'untitled'}{star}")

    def _ask_open(self):
        name, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open a geometry script", "", "Python scripts (*.py)")
        if name:
            self.open(name)

    def open(self, name):
        """Show a script file.  It runs only when the user presses Build."""
        try:
            text = Path(name).read_text()
        except (OSError, UnicodeDecodeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot open the script", str(exc))
            return
        key = language_of(text)
        kept = self._others.get(key) if key != self._language else (
            self.script(), self.code.document().isModified())
        if isinstance(kept, tuple) and kept[1] and not self._may_lose("Opening a file"):
            return
        self.set_language(key)
        self.stop()
        self.code.setPlainText(text)
        self.code.document().setModified(False)
        self._paths[key], self._values, self._tried = Path(name), {}, None
        self._show_parameters([])
        self.view.show_state({"status": "Press Build to run the script and see the body."})
        self._sync_title()
        self._sync_build()

    def save(self) -> bool:
        path = self._paths.get(self._language)
        if path is None:
            return self.save_as()
        try:
            path.write_text(self.script())
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot save the script", str(exc))
            return False
        self.code.document().setModified(False)
        self._sync_title()
        return True

    def save_as(self) -> bool:
        name, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save the geometry script", "geometry.py", "Python scripts (*.py)")
        if not name:
            return False
        self._paths[self._language] = Path(name)
        return self.save()

    def _may_lose(self, what):
        ask = QtWidgets.QMessageBox
        return ask.question(self, "Unsaved script", f"{what} discards a script that is not "
                            "saved. Continue?", ask.Yes | ask.No, ask.No) == ask.Yes

    # -- building --------------------------------------------------------------- #
    def build(self):
        """Run the script with the values of the parameter fields."""
        self._wait.stop()
        self.stop()
        self.code.mark_line(None)
        self._count += 1
        self.problem, self._tried = "", self.script()
        self._job = _Job(Path(self._folder.name) / f"{self._count}.npz", {
            "language": self._language, "script": self._tried, "values": dict(self._values)})
        self._job.line = None
        self._job._start(self._send_line, self._send_end)
        self._sync_build()

    def stop(self):
        job, self._job = self._job, None
        if job is not None:
            job.stop()
        self._sync_build()

    # (called on the job's thread)
    def _send_line(self, job, text):
        try:
            self._line.emit(job, text)
        except RuntimeError:                 # the window is gone
            job.stop()

    def _send_end(self, job, code):
        try:
            self._end.emit(job, code)
        except RuntimeError:
            pass

    def _on_line(self, job, text):
        if job is not self._job:
            return
        if text.startswith(PARAMETERS):
            self._show_parameters(json.loads(text[len(PARAMETERS):]))
        elif text.startswith(LINE):
            job.line = int(text[len(LINE):])
        else:
            job._take(text)
        self._sync_build()

    def _on_end(self, job, code):
        if job is not self._job:
            return
        self._job = None
        got = read_mesh_file(job.file) if code == 0 else None
        job.file.unlink(missing_ok=True)
        if got is None:
            where = f"Line {job.line}: " if job.line else ""
            self.problem = where + (job.error or "\n".join(job.log[-3:]) or f"exit code {code}")
            if self.script() == self._tried:
                self.code.mark_line(job.line)
            # an old body would look like the new one
            self.view.show_state({"status": "The script could not be built."})
        else:
            self.view.show_state({"status": "ok", "block": got[0], "field": "", "mesh": got[1]})
        self._sync_build()
        self.built.emit(got is not None)

    def _sync_build(self):
        job = self._job
        self._bar.setVisible(job is not None)
        self._stop_btn.setEnabled(job is not None)
        if job is not None:
            self._bar.setValue(round(100 * job.progress))
            text = f"Building: {job.stage}"
        elif self.problem:
            text = self.problem
        elif self._tried is None:
            text = "Not built yet."
        elif self._tried != self.script():
            text = "The script has changed. Press Build to update the 3-D view."
        else:
            mesh = self.view._state.get("mesh")
            text = (f"{len(mesh['cells']):,} elements. Regions: {', '.join(mesh['regions'])}. "
                    f"Surfaces: {', '.join(mesh['surfaces'])}." if mesh else "Stopped.")
        self._status.setText(text)

    # -- parameters --------------------------------------------------------------- #
    def _show_parameters(self, about):
        if about == self.parameters:
            return                           # (a field may be in use)
        self.parameters = about
        self._values = {k: v for k, v in self._values.items() if any(p["name"] == k for p in about)}
        while self._form.rowCount():
            self._form.removeRow(0)
        self._fields = {}
        for p in about:
            whole = isinstance(p["value"], int)
            field = QtWidgets.QSpinBox() if whole else QtWidgets.QDoubleSpinBox()
            big = 10 ** 9
            if not whole:
                field.setDecimals(4)
                field.setSingleStep(max(abs(p["value"]) / 20, 1e-4))
            low, high = (d if p[k] is None else p[k] for k, d in (("min", -big), ("max", big)))
            field.setRange(int(low) if whole else low, int(high) if whole else high)
            if p["unit"] not in ("", "1", None):
                field.setSuffix(f" {p['unit']}")
            field.setValue(self._values.get(p["name"], p["value"]))
            field.setKeyboardTracking(False)
            field.setToolTip(p["name"])
            field.valueChanged.connect(lambda v, name=p["name"]: self._on_value(name, v))
            self._form.addRow(p["description"] or p["name"], field)
            self._fields[p["name"]] = field

    def _on_value(self, name, value):
        self._values[name] = value
        if self.script() == self._tried:     # (a script being edited waits for Build)
            self._wait.start()

    # -- AI ------------------------------------------------------------------------- #
    def request(self, message: str) -> dict:
        """All an AI needs to answer ``message``."""
        mesh = self.view._state.get("mesh") or {}
        return {"message": message, "history": self.chat.history[:-1],
                "language": self._language, "script": self.script(),
                "parameters": [{**p, "value": self._values.get(p["name"], p["value"])}
                               for p in self.parameters],
                "problem": self.problem, "regions": list(mesh.get("regions", [])),
                "surfaces": list(mesh.get("surfaces", []))}

    def _on_message(self, text):
        if self.assistant is None:
            self.chat.add("note", "No AI is connected yet, so nobody reads this.")
            return

        def reply(answer, script=None):
            self._replied.emit(answer, script)
        try:
            self.assistant(self.request(text), reply)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.chat.add("note", f"The AI could not be asked: {exc}")

    def _on_reply(self, text, script):
        self.chat.add("assistant", text)
        if script is not None:
            self.set_script(script)
            self.build()

    def closeEvent(self, event):  # noqa: N802
        other = [t for k, t in self._others.items() if k != self._language]
        if (self.code.document().isModified() or any(
                isinstance(t, tuple) and t[1] for t in other)) and not self._may_lose("Closing"):
            event.ignore()
            return
        self._wait.stop()
        self.stop()
        self.view.dispose()
        self._folder.cleanup()
        super().closeEvent(event)


def main(argv: list[str] | None = None):
    """``python -m hydrogen.ui.geometry_editor [script.py]``"""
    argv = list(sys.argv if argv is None else argv)
    app = QtWidgets.QApplication(argv[:1])
    install_wheel_guard(app)
    theme.apply_theme(app)
    win = GeometryEditor()
    if len(argv) > 1:
        win.open(argv[1])
    else:
        win.build()
    win.show()
    sys.exit(exec_(app))


if __name__ == "__main__":
    main()
