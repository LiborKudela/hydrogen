"""Per-node parameter editor (reuses the dynamic spec form from
:mod:`hydrogen.ui.forms`)."""

from __future__ import annotations

import json

import hydrogen as hd

from .forms import FieldsForm
from .qt import QtCore, QtWidgets
from .session import structural_param_names

__all__ = ["PropertiesDialog"]


class PropertiesDialog(QtWidgets.QDialog):
    """Edit one node's medium + parameters.

    The form is built from ``hd.component_spec(type)`` (same metadata the
    standalone spec window renders).  On *OK* the values are written back onto
    the node.  The assembled component JSON is tucked behind a toggle button
    instead of being shown inline.
    """

    def __init__(self, node, media_keys=None, parent=None):
        super().__init__(parent)
        self.node = node
        self._spec = hd.component_spec(node.type_name)
        self.setWindowTitle(f"Properties — {node.comp_id}")

        outer = QtWidgets.QVBoxLayout(self)
        header = QtWidgets.QLabel(
            f"<b>{self._spec['name']}</b> &mdash; {self._spec['summary']}")
        header.setWordWrap(True)
        outer.addWidget(header)

        if self._spec.get("note"):
            note = QtWidgets.QLabel(self._spec["note"])
            note.setWordWrap(True)
            note.setOpenExternalLinks(True)
            outer.addWidget(note)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        body = QtWidgets.QWidget()
        body_layout = QtWidgets.QVBoxLayout(body)

        self._medium = None
        optional = self._spec.get("medium_optional")
        if self._spec["needs_medium"] or optional:
            mrow = QtWidgets.QWidget()
            mform = QtWidgets.QFormLayout(mrow)
            self._medium = QtWidgets.QComboBox()
            self._medium.setEditable(True)            # allow typing a brand-new key
            keys = list(media_keys or [])
            self._medium.addItems([""] * bool(optional) + keys)
            current = node.medium or ("" if optional else keys[0] if keys else "Hydrogen")
            self._medium.setCurrentText(current)
            self._medium.setToolTip(
                "Medium key (the shared fluid this component uses). Manage "
                "fluids, backends and caches in the Media dialog; type a new "
                "key here to create one with default settings.")
            self._medium.currentTextChanged.connect(self._refresh_preview)
            mform.addRow("medium" if optional else "medium *", self._medium)
            body_layout.addWidget(mrow)

        self._params = FieldsForm(self._spec["parameters"])
        if node.params:
            self._params.set_values(node.params)
        self._params.mark_structural(structural_param_names(node.type_name))
        self._params.changed.connect(self._refresh_preview)
        body_layout.addWidget(self._params)
        body_layout.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        legend = QtWidgets.QLabel(
            "<span style='color:#1b7a31'>&#9632; pure</span> "
            "(updated live on the running model) &nbsp;&nbsp; "
            "<span style='color:#b00020'>&#9632; structural</span> "
            "(changing it re-instantiates the model)")
        legend.setWordWrap(True)
        outer.addWidget(legend)

        # JSON preview: hidden behind a toggle (not shown inline).
        self._toggle = QtWidgets.QPushButton("Show JSON")
        self._toggle.setCheckable(True)
        self._toggle.toggled.connect(self._on_toggle)
        outer.addWidget(self._toggle, alignment=QtCore.Qt.AlignLeft)

        self._preview = QtWidgets.QPlainTextEdit()
        self._preview.setReadOnly(True)
        self._preview.setVisible(False)
        outer.addWidget(self._preview, 1)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)
        self.resize(560, 720)

    def component_template(self) -> dict:
        """The node's entry for a system spec's ``components`` map."""
        template = dict(self._spec["template"])
        template["params"] = self._params.value()
        if self._medium is not None:
            name = self._medium.currentText().strip() or None
            if name or self._spec["needs_medium"]:
                template["medium"] = name
        return template

    def _on_toggle(self, checked: bool):
        self._toggle.setText("Hide JSON" if checked else "Show JSON")
        self._preview.setVisible(checked)
        self._refresh_preview()

    def _refresh_preview(self, *_):
        if self._preview.isVisible():
            self._preview.setPlainText(json.dumps(self.component_template(), indent=2))

    def _accept(self):
        self.node.params = self._params.value()
        if self._medium is not None:
            self.node.medium = self._medium.currentText().strip() or None
        self.accept()
