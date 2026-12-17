"""The geometry editor: both script types, parameters, errors and the chat."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("gmsh")
pytest.importorskip("dolfinx")

from hydrogen.ui import geometry_editor as ge  # noqa: E402
from hydrogen.ui.qt import QtCore, QtWidgets  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def editor(app):
    win = ge.GeometryEditor()
    win.show()
    yield win
    win.code.document().setModified(False)
    win._others = dict(ge._STARTERS)
    win.close()


def _wait(signal, act, ms=60000):
    """What ``signal`` gives after ``act``."""
    got, loop = [], QtCore.QEventLoop()

    def take(*args):
        got.extend(args)
        loop.quit()
    signal.connect(take)
    QtCore.QTimer.singleShot(ms, loop.quit)
    act()
    if not got:
        loop.exec()
    signal.disconnect(take)
    assert got, "nothing happened"
    return got[0]


def _build(editor):
    return _wait(editor.built, editor.build)


def test_shapes_script_gives_mesh_names_and_parameters(editor):
    assert _build(editor), editor.problem
    mesh = editor.view._state["mesh"]
    assert set(mesh["regions"]) == {"sand", "insulation", "heater"}
    assert {"outer", "ground", "pipe_0", "pipe_3_ends"} <= set(mesh["surfaces"])
    assert len(mesh["patches"]) == 4 * 5 and all(p["area"] > 0 for p in mesh["patches"])
    assert list(editor._fields) == ["d", "h", "n_pipes"]
    # a changed value builds by itself, and stays
    _wait(editor.built, lambda: editor._fields["n_pipes"].setValue(2))
    assert "pipe_2" not in editor.view._state["mesh"]["surfaces"]
    assert editor._fields["n_pipes"].value() == 2


def test_each_type_keeps_its_text(editor):
    editor.code.insertPlainText("# mine\n")
    shapes = editor.script()
    editor.set_language("gmsh")
    assert "def build(model" in editor.script()
    assert _build(editor), editor.problem
    assert editor.view._state["mesh"]["surfaces"] == ["outer"]
    assert list(editor._fields) == ["d", "h", "size"]
    editor.set_language("shapes")
    assert editor.script() == shapes
    assert editor.code.document().isModified()


@pytest.mark.parametrize("language, old, new, line, text", [
    ("shapes", 'of="insulation"', 'of="isolation"', 25, "no shape 'isolation'"),
    ("shapes", "wall = 0.2 ", "wall = = 0.2 ", 10, "SyntaxError"),
    ("gmsh", "def build(", "def make(", None, "must define build"),
    ("gmsh", 'name="body"', 'nam="body"', 11, "nam"),
    ("gmsh", "model.mesh.generate(3)", "pass", None, "no mesh"),
])
def test_mistakes_name_the_line(editor, language, old, new, line, text):
    editor.set_language(language)
    script = editor.script()
    assert old in script
    if line:
        line = script[:script.index(old)].count("\n") + 1
    editor.set_script(script.replace(old, new))
    assert not _build(editor)
    assert text in editor.problem
    assert (f"Line {line}: " in editor.problem) == bool(line)
    assert bool(editor.code.extraSelections()) == bool(line)
    assert editor.view._state.get("mesh") is None


def test_open_does_not_run_the_script(editor, tmp_path):
    path = tmp_path / "body.py"
    path.write_text(f"open({str(tmp_path / 'ran')!r}, 'w')\n" + ge._STARTERS["gmsh"])
    editor.open(path)
    assert editor.language.currentData() == "gmsh" and editor._job is None
    assert not (tmp_path / "ran").exists()
    editor.code.insertPlainText("# mine\n")
    assert editor.save() and path.read_text().startswith("# mine\n")


def test_chat_without_and_with_an_assistant(editor):
    editor.chat._input.setPlainText("A box")
    editor.chat.send()
    assert "No AI is connected" in editor.chat._log.toPlainText()
    asked = []

    def assistant(request, reply):
        asked.append(request)
        reply("Here it is.", "from hydrogen.fem.geometry import Size, geometry\n\n\n@geometry\n"
              "def block(g, a: Size('Length', 'm', 1, 5) = 2.0):\n"
              "    g.box('block', (a, 1, 1))\n    g.mesh_size(0.5)\n")
    editor.assistant = assistant
    before = editor.script()
    editor.chat._input.setPlainText("With a length I can change")
    assert _wait(editor.built, editor.chat.send), editor.problem
    (request,) = asked
    assert request["message"] == "With a length I can change"
    assert request["script"] == before and request["language"] == "shapes"
    assert request["history"] == [{"role": "user", "text": "A box"}]
    assert editor.view._state["mesh"]["regions"] == ["block"]
    assert list(editor._fields) == ["a"]
    editor.code.undo()
    assert editor.script() == before
