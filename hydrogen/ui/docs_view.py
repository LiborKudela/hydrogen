"""The window that shows the documentation of a component or plot.

The docs are Markdown files (see :func:`hydrogen.ui.picker.docs_path`); pictures are
linked relative to the file (``images/...``, SVG or PNG).  Formulas are written in TeX
between ``$$`` lines, and drawn here with matplotlib's mathtext, so the files read
well as text and on GitHub too.  Mathtext knows most of TeX's math but not
environments such as ``aligned``: one formula a block.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

from .qt import QtCore, QtGui, QtWidgets

__all__ = ["DocsWindow", "render_math"]

#: ``$$ ... $$`` on lines of their own (one formula)
_MATH = re.compile(r"^\$\$\s*\n?(.+?)\n?\s*\$\$\s*$", re.S | re.M)


def render_math(tex: str, color: str = "#202020", size: float = 13.0,
                ratio: float = 2.0) -> QtGui.QImage | None:
    """``tex`` drawn as an image (``None`` if mathtext cannot read it)."""
    try:
        import matplotlib
        matplotlib.use("Agg", force=False)
        from matplotlib import mathtext
        from matplotlib.font_manager import FontProperties
        buf = io.BytesIO()
        tex = " ".join(tex.split())            # (one line: mathtext reads no breaks)
        tex = re.sub(r"\\frac(?![a-z])", r"\\dfrac", tex)   # display-size fractions
        mathtext.math_to_image(f"${tex}$", buf, prop=FontProperties(size=size),
                               dpi=72 * ratio * 1.25, format="png", color=color)
    except Exception:                         # noqa: BLE001 (any parse error)
        return None
    image = QtGui.QImage.fromData(buf.getvalue(), "PNG")
    if image.isNull():
        return None
    image.setDevicePixelRatio(ratio)
    return image


class DocsWindow(QtWidgets.QTextBrowser):
    """The documentation of one component or plot, in a window of its own."""

    def __init__(self, title: str, path: Path, parent=None):
        super().__init__(parent)
        self.setWindowFlag(QtCore.Qt.Window, True)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.setWindowTitle(f"{title} — documentation")
        self.setOpenExternalLinks(True)
        self.document().setDocumentMargin(18)
        font = self.font()
        font.setPointSizeF(font.pointSizeF() + 1)
        self.setFont(font)
        self.path = Path(path)
        self.formulas: list[str] = []         # the TeX of each formula, in order
        self._images: dict[str, QtGui.QImage] = {}
        self.load()
        self.resize(760, 820)

    def load(self):
        text = self.path.read_text(encoding="utf-8")
        doc = self.document()
        doc.setBaseUrl(QtCore.QUrl.fromLocalFile(str(self.path.parent) + "/"))
        self.setSearchPaths([str(self.path.parent)])
        color = self.palette().color(QtGui.QPalette.Text).name()
        self.formulas, self._images = [], {}

        def formula(match):
            tex = match.group(1)
            image = render_math(tex, color=color, size=self.font().pointSizeF() + 2)
            if image is None:                 # show the TeX as it is
                return f"\n```\n{tex.strip()}\n```\n"
            n = len(self.formulas)
            self.formulas.append(tex)
            name = f"__formula_{n}.png"       # served by loadResource (setMarkdown
            self._images[name] = image        # clears resources added before it)
            return f"\n![formula {n + 1}]({name})\n"

        self.setMarkdown(_MATH.sub(formula, text))
        self._centre_formulas()

    def _centre_formulas(self):
        """Formulas in the middle, with a little room above and below."""
        cursor = QtGui.QTextCursor(self.document())
        block = self.document().begin()
        while block.isValid():
            it = block.begin()
            if not it.atEnd() and block.text().strip() == "\ufffc":
                fmt = it.fragment().charFormat()
                if fmt.isImageFormat() and fmt.toImageFormat().name().endswith(
                        tuple(self._images)):
                    cursor.setPosition(block.position())
                    bf = block.blockFormat()
                    bf.setAlignment(QtCore.Qt.AlignHCenter)
                    bf.setTopMargin(6)
                    bf.setBottomMargin(10)
                    cursor.setBlockFormat(bf)
            block = block.next()

    def loadResource(self, kind, url):  # noqa: N802 (Qt override)
        image = self._images.get(url.fileName())
        if image is not None:
            return image
        return super().loadResource(kind, url)
