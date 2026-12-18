"""The editor shell: a two-pane main window (catalogue tree | canvas) with a
File menu for project persistence and a Simulate action.

This module is the glue -- it wires the catalogue, canvas, dialogs and project
format together; the functionality lives in the sibling modules.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import hydrogen as hd
from hydrogen.serialization import SCHEMA_VERSION
from hydrogen.serialization.registry import has_preparation, is_external_block_type

from .canvas import Canvas
from .catalog import ComponentTree
from .diagnostics import DiagnosticWindow
from .history import History, diff, plain
from .home import HomeScreen
from .introspect import fem_fields
from .items import NodeItem
from .live import LiveController
from .preparer import Preparer
from .media import MediaManagerDialog, default_media_spec
from .project import is_project, make_project
from .qt import QtCore, QtGui, QtSvg, QtWidgets, exec_, install_wheel_guard
from .recent import add_recent_file, recent_files, remove_recent_file
from .session import SimulationSession
from . import theme
from .theme import apply_theme
from .simulate import (
    LIVE_SIM_FIELDS,
    SimSettingsDialog,
    SimulateDialog,
    _SessionWorker,
    default_sim_options,
    initialise_kwargs,
    instantiate_kwargs,
    run_config_patch,
    run_kwargs,
)

__all__ = ["MainWindow", "main"]

# Floppy-disk ("save") glyphs, rendered ourselves so the toolbar shows a real
# diskette regardless of the desktop icon theme. Save As = the same diskette
# with a small pencil, to read as "save to a different file".
_FLOPPY_SVG = """
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'>
  <path d='M5 3h11l3 3v13a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z'
        fill='#37474f'/>
  <rect x='7.5' y='3.4' width='7' height='5' rx='0.4' fill='#eceff1'/>
  <rect x='11.6' y='4.1' width='1.9' height='3.4' rx='0.3' fill='#90a4ae'/>
  <rect x='6.4' y='12.4' width='11.2' height='6.6' rx='0.6' fill='#eceff1'/>
  <line x1='8.2' y1='14.5' x2='15.8' y2='14.5' stroke='#90a4ae' stroke-width='1'/>
  <line x1='8.2' y1='16.6' x2='15.8' y2='16.6' stroke='#b0bec5' stroke-width='1'/>
</svg>
"""

_FLOPPY_AS_SVG = """
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'>
  <path d='M4 3h9l3 3v8.5l-7.2 7.2A2 2 0 0 1 8 22H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z'
        fill='#37474f'/>
  <rect x='6' y='3.4' width='6' height='4.6' rx='0.4' fill='#eceff1'/>
  <rect x='9.5' y='4.0' width='1.8' height='3.2' rx='0.3' fill='#90a4ae'/>
  <rect x='5' y='11.6' width='9' height='5.4' rx='0.6' fill='#eceff1'/>
  <line x1='6.6' y1='13.3' x2='12.4' y2='13.3' stroke='#90a4ae' stroke-width='0.9'/>
  <g transform='rotate(45 17.8 17.8)'>
    <rect x='13.2' y='16.5' width='8' height='2.7' rx='0.3' fill='#fbc02d'/>
    <rect x='13.2' y='16.5' width='1.5' height='2.7' fill='#cfd8dc'/>
    <path d='M21.2 16.5 L22.8 17.85 L21.2 19.2 Z' fill='#4e342e'/>
  </g>
</svg>
"""


#: QSettings keys of the simulation-host preferences.
_HOST_WORKERS_KEY = "host_workers"
_HOST_THREADS_KEY = "host_threads"
#: An edit is recorded for undo once nothing happened for this long [ms]; what
#: a slider or typing does on the way is one entry.
EDIT_PAUSE = 300
#: Most MPI ranks offered for a local host.
MAX_HOST_RANKS = 30


def load_host_settings() -> tuple[int, int]:
    """``(workers, threads)`` saved by the Settings dialog (``workers``: MPI
    ranks for FEM models; ``threads``: compiled-kernel threads per rank,
    0 = auto)."""
    st = QtCore.QSettings(theme._ORG, theme._APP)
    try:
        workers = int(st.value(_HOST_WORKERS_KEY, 1))
    except (TypeError, ValueError):
        workers = 1
    try:
        threads = int(st.value(_HOST_THREADS_KEY, 0))
    except (TypeError, ValueError):
        threads = 0
    return max(1, min(workers, MAX_HOST_RANKS)), max(0, threads)


def save_host_settings(workers: int, threads: int = 0) -> None:
    st = QtCore.QSettings(theme._ORG, theme._APP)
    st.setValue(_HOST_WORKERS_KEY, int(workers))
    st.setValue(_HOST_THREADS_KEY, int(threads))


def _mpi_available() -> bool:
    import shutil
    if shutil.which("mpirun") is None:
        return False
    try:
        import mpi4py  # noqa: F401
    except ImportError:
        return False
    return True


class SettingsDialog(QtWidgets.QDialog):
    """Editor preferences: the appearance (theme) selector, applied live so
    the effect is visible before committing, and the simulation host type
    (serial process or MPI host with N ranks), applied on OK."""

    _MODES = [
        ("Light", "light"),
        ("Dark", "dark"),
        ("Match system", "system"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(360)
        self._start_mode = theme.mode()

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 14)
        layout.setSpacing(12)

        group = QtWidgets.QGroupBox("Appearance")
        form = QtWidgets.QFormLayout(group)
        self._theme_combo = QtWidgets.QComboBox()
        for label, key in self._MODES:
            self._theme_combo.addItem(label, key)
        self._theme_combo.setCurrentIndex(
            max(0, self._theme_combo.findData(self._start_mode)))
        self._theme_combo.currentIndexChanged.connect(self._preview)
        form.addRow("Theme", self._theme_combo)
        layout.addWidget(group)

        # -- simulation host ------------------------------------------------
        workers, threads = load_host_settings()
        self._start_host = (workers, threads)
        hgroup = QtWidgets.QGroupBox("Simulation host")
        hform = QtWidgets.QFormLayout(hgroup)
        self._host_combo = QtWidgets.QComboBox()
        self._host_combo.addItem("Serial (one process)", "serial")
        self._host_combo.addItem("MPI for FEM models (mpirun)", "mpi")
        mpi_ok = _mpi_available()
        if not mpi_ok:
            self._host_combo.model().item(1).setEnabled(False)
            self._host_combo.setToolTip("mpirun / mpi4py not found in this environment")
        self._host_combo.setCurrentIndex(1 if workers > 1 and mpi_ok else 0)
        self._host_combo.setToolTip(
            "MPI ranks split the FEM blocks of a model (and its 1-D rows, "
            "through the monolithic coupler).  A model without FEM blocks "
            "always runs in one process; it is sped up by threads.")
        hform.addRow("Host", self._host_combo)
        self._ranks_spin = QtWidgets.QSpinBox()
        self._ranks_spin.setRange(2, MAX_HOST_RANKS)
        self._ranks_spin.setValue(max(2, workers))
        hform.addRow("MPI ranks (FEM models)", self._ranks_spin)
        from .. import parallel
        self._cores = parallel.physical_cores()
        self._threads_spin = QtWidgets.QSpinBox()
        self._threads_spin.setRange(0, max(1, os.cpu_count() or 1))
        self._threads_spin.setSpecialValueText("Auto")
        self._threads_spin.setValue(threads)
        self._threads_spin.setToolTip(
            "Threads per rank for the compiled (numba) equation kernels of "
            "large models (templates with 256+ instances); results are "
            "identical for any count.  Also the number of processes that "
            "compile new kernels on a first numba build.  Auto = physical "
            "cores / MPI ranks.  Keep ranks x threads at or below the "
            "physical cores.")
        hform.addRow("Threads per rank", self._threads_spin)
        self._threads_note = QtWidgets.QLabel()
        self._threads_note.setWordWrap(True)
        self._threads_note.setStyleSheet(f"color: {theme.current().muted}; font-size: 11px;")
        hform.addRow("", self._threads_note)
        self._threads_spin.valueChanged.connect(self._sync_threads_note)
        self._ranks_spin.valueChanged.connect(self._sync_threads_note)
        self._host_combo.currentIndexChanged.connect(self._sync_host_widgets)
        self._sync_host_widgets()
        layout.addWidget(hgroup)
        host_hint = QtWidgets.QLabel(
            "Changing the host stops the running host (and any run on it); "
            "the new host starts with the next simulation.")
        host_hint.setWordWrap(True)
        host_hint.setStyleSheet(f"color: {theme.current().muted}; font-size: 11px;")
        layout.addWidget(host_hint)

        hint = QtWidgets.QLabel(
            "Dark mode restyles the whole editor, including the canvas and "
            "plot objects.")
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {theme.current().muted}; font-size: 11px;")
        layout.addWidget(hint)

        layout.addStretch(1)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def selected_mode(self) -> str:
        return self._theme_combo.currentData()

    def selected_host(self) -> tuple[int, int]:
        """``(workers, threads)``: 1 worker = serial host (MPI ranks apply to
        FEM models only); ``threads`` per rank, 0 = auto."""
        workers = (self._ranks_spin.value()
                   if self._host_combo.currentData() == "mpi" else 1)
        return workers, self._threads_spin.value()

    def _sync_host_widgets(self):
        mpi = self._host_combo.currentData() == "mpi"
        self._ranks_spin.setEnabled(mpi)
        self._sync_threads_note()

    def _sync_threads_note(self):
        ranks = (self._ranks_spin.value()
                 if self._host_combo.currentData() == "mpi" else 1)
        t = self._threads_spin.value()
        n = t if t > 0 else max(1, self._cores // ranks)
        text = (f"{ranks} rank(s) x {n} thread(s) on {self._cores} physical cores"
                + (" (auto)" if t == 0 else ""))
        if ranks > 1:
            n1 = t if t > 0 else self._cores
            text += f"; a model without FEM blocks: 1 process x {n1} thread(s)"
        if ranks * n > self._cores:
            text += (" -- more threads than cores: the ranks will time-slice "
                     "and wait for each other; lower it.")
        self._threads_note.setText(text)

    def _preview(self):
        """Apply the highlighted theme immediately for a live preview."""
        chosen = self.selected_mode()
        if chosen != theme.mode():
            theme.set_mode(chosen)

    def reject(self):
        """Restore the theme active when the dialog opened if the user cancels."""
        if theme.mode() != self._start_mode:
            theme.set_mode(self._start_mode)
        super().reject()


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        catalog = hd.component_catalog()
        self._by_type = {e["type"]: e for e in catalog}
        self._path: str | None = None             # current project file
        self._sim_options = default_sim_options()  # persisted run settings
        self._media = {"Hydrogen": default_media_spec("Hydrogen")}  # shared fluids
        _workers, _threads = load_host_settings()
        if _workers > 1 and not _mpi_available():
            _workers = 1
        self._session = SimulationSession(_workers, _threads)  # long-lived host + model
        self._history = History()
        self._edit_pending = False          # something may have changed the project
        self._restoring = False             # an undo or redo is being carried out
        self._edit_timer = QtCore.QTimer(self)
        self._edit_timer.setSingleShot(True)
        self._edit_timer.setInterval(EDIT_PAUSE)
        self._edit_timer.timeout.connect(self._on_edit_pause)
        self.setWindowTitle("hydrogen — component palette")
        self._build_menu()
        self._build_toolbar()
        self._build_window_controls()

        # Left: filter + tree.
        self._tree = ComponentTree(catalog)
        self._tree.itemDoubleClicked.connect(self._on_double_click)

        self._filter = QtWidgets.QLineEdit()
        self._filter.setPlaceholderText("filter components…")
        self._filter.textChanged.connect(self._apply_filter)

        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(6, 6, 6, 6)
        self._catalog_label = QtWidgets.QLabel()
        self._update_catalog_label(catalog)
        refresh = QtWidgets.QPushButton("Refresh data")
        refresh.setToolTip("Reload the component catalogue and rebuild placed "
                           "canvas components from the latest metadata.")
        refresh.clicked.connect(self._refresh_data)

        catalog_bar = QtWidgets.QHBoxLayout()
        catalog_bar.addWidget(self._catalog_label, 1)
        catalog_bar.addWidget(refresh)
        ll.addLayout(catalog_bar)
        ll.addWidget(self._filter)
        ll.addWidget(self._tree, 1)

        # Right: canvas + toolbar (Media / Settings / Simulate / Clear).
        self._canvas = Canvas(self._by_type, self._set_status)
        self._canvas.set_media_provider(lambda: list(self._media))
        self._canvas.set_mesh_preview(self._show_mesh)
        self._canvas.set_edited_hook(self._prepare)
        self._preparer = Preparer(self)
        self._preparer.changed.connect(self._on_prepared)
        # Live pump: refresh canvas plot/table objects off the simulation stream.
        self._live = LiveController(self._session)
        self._canvas.set_objects_changed_hook(self._sync_live_objects)
        self._canvas.set_model_changed_hook(self._on_canvas_model_changed)
        self._canvas.set_gesture_hooks(self._flush_edits, self._maybe_edited)
        # Persistent run log: every build/run log line is recorded here (even
        # for runs launched from the toolbar with no window open), so the
        # Simulate window shows the full output + summary whenever it is opened.
        self._run_log: list[tuple[str, str]] = []
        self._log_view = None               # the open Simulate window's panel
        self._live.set_log_sink(self._record_log)
        self._live.start()
        media_btn = QtWidgets.QPushButton("Media")
        media_btn.setToolTip("Manage the shared CoolProp fluids (backend, cache) "
                             "the components reference.")
        media_btn.clicked.connect(self._edit_media)
        sim_settings = QtWidgets.QPushButton("Settings")
        sim_settings.setToolTip("Edit the instantiate / initialise / simulate "
                                "options used by every run.")
        sim_settings.clicked.connect(self._edit_sim_settings)
        self._sim_settings_btn = sim_settings
        simulate = QtWidgets.QPushButton("Simulate")
        simulate.setToolTip("Open the run window. The model is kept alive after "
                            "building and only re-instantiated when its "
                            "structure changes.")
        simulate.clicked.connect(self._simulate)

        # Live run controls next to Simulate. One button doubles as Run / Pause
        # / Resume: it starts a run straight from the toolbar (build + initialise
        # + streaming run, no window needed), then pauses/resumes the live run.
        # A streaming run keeps advancing on the host even with every window
        # closed, so these stay meaningful. Driven by the pump's phaseChanged.
        self._starting = False              # a toolbar-launched run is building
        self._launches = 0                  # the session's count before it
        self._config_workers = set()        # sending settings to the host
        self._run_worker = None             # keep the launch worker alive
        self._diag_window = None            # solver diagnostics viewer (singleton)
        self._geometry_editors: list = []   # (at most one)
        self._diag_worker = None            # keep the diagnose fetch worker alive
        self._runctl_btn = QtWidgets.QPushButton("Run")
        self._runctl_btn.setToolTip(
            "Run the model (build if needed, then simulate) — no window needed. "
            "While running this pauses/resumes the live run.")
        self._runctl_btn.clicked.connect(self._on_runctl)
        self._stop_btn = QtWidgets.QPushButton("Stop")
        self._stop_btn.setToolTip("Stop the build, the initialisation or the run. "
                                  "After a run or an initialisation the built model "
                                  "stays alive for another run; a build starts over.")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._stop_run)
        self._live.phaseChanged.connect(self._on_run_phase)
        self._live.warningsChanged.connect(self._refresh_component_warnings)

        clear = QtWidgets.QPushButton("Clear canvas")
        clear.clicked.connect(self._canvas.clear_nodes)

        fit = QtWidgets.QPushButton("Fit view")
        fit.setToolTip("Move all components so their middle is the middle of the canvas, "
                       "then zoom and pan so they all fit the view.")
        fit.clicked.connect(lambda: self._canvas.fit_view(recentre=True))

        markers = QtWidgets.QToolButton()
        markers.setText("Markers ▾")
        markers.setToolTip("Choose which on-canvas markers are shown.")
        markers.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        markers_menu = QtWidgets.QMenu(markers)
        for label, tip, slot in (
            ("Names", "Instance-name labels",
             self._canvas.set_names_visible),
            ("Types", "Component-type labels",
             self._canvas.set_types_visible),
            ("Labels", "ui_label parameter labels",
             self._canvas.set_params_visible),
            ("Port names", "Per-port name labels",
             self._canvas.set_port_names_visible),
        ):
            act = markers_menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(True)
            act.setToolTip(tip)
            act.toggled.connect(slot)
        markers_menu.setToolTipsVisible(True)
        markers.setMenu(markers_menu)
        self._markers_btn = markers

        variables = QtWidgets.QPushButton("Variables")
        variables.setToolTip(
            "Browse every variable in the whole system and drag them (or build "
            "derived aggregates/formulas) onto plots and tables.")
        variables.clicked.connect(self._canvas.open_system_variables)
        self._variables_btn = variables

        diagnose = QtWidgets.QPushButton("Diagnose")
        diagnose.setToolTip(
            "Solver post-mortem: when a run fails or stalls, show why the "
            "residuals are not converging (singular/non-finite Jacobian) and "
            "which component it traces back to.")
        diagnose.clicked.connect(self.open_diagnostics)
        self._diagnose_btn = diagnose

        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(6, 6, 6, 6)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("<b>Canvas</b>"))
        bar.addWidget(fit)
        bar.addWidget(self._markers_btn)
        bar.addWidget(self._variables_btn)
        bar.addWidget(self._diagnose_btn)
        bar.addStretch(1)
        bar.addWidget(media_btn)
        bar.addWidget(sim_settings)
        bar.addWidget(simulate)
        bar.addWidget(self._runctl_btn)
        bar.addWidget(self._stop_btn)
        bar.addWidget(clear)
        rl.addLayout(bar)
        rl.addWidget(self._canvas, 1)

        splitter = QtWidgets.QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([280, 720])
        self._editor = splitter

        self._home = HomeScreen(self._by_type)
        self._home.newRequested.connect(self._new_project)
        self._home.openRequested.connect(self._open_project)
        self._home.openRecentRequested.connect(self._open_path)

        # Central area: bottom tabs to switch between the start screen, the
        # model canvas and (later) simulation-result viewers. Home + Model are
        # permanent; result tabs are added dynamically and are closable.
        self._tabs = QtWidgets.QTabWidget()
        self._tabs.setTabPosition(QtWidgets.QTabWidget.South)
        self._tabs.setDocumentMode(True)
        self._tabs.setMovable(False)
        self._tabs.setTabsClosable(True)
        self._tabs.tabCloseRequested.connect(self._close_tab)
        self._tabs.addTab(self._home, "Home")
        self._tabs.addTab(self._editor, "Model")
        tab_bar = self._tabs.tabBar()
        for i in (0, 1):                      # strip close buttons off the permanent tabs
            for side in (QtWidgets.QTabBar.RightSide, QtWidgets.QTabBar.LeftSide):
                tab_bar.setTabButton(i, side, None)
        self.setCentralWidget(self._tabs)

        theme.manager().changed.connect(self._on_theme_changed)

        self.statusBar().showMessage("Ready")
        self._reset_history()
        self._show_home()

    # --- File menu / project persistence ----------------------------------- #
    def _build_menu(self):
        file_menu = self.menuBar().addMenu("&File")

        new_act = file_menu.addAction("&New")
        new_act.setShortcut(QtGui.QKeySequence.New)
        new_act.triggered.connect(self._new_project)

        open_act = file_menu.addAction("&Open…")
        open_act.setShortcut(QtGui.QKeySequence.Open)
        open_act.triggered.connect(self._open_project)

        self._recent_menu = file_menu.addMenu("Open &Recent")
        self._recent_menu.aboutToShow.connect(self._rebuild_recent_menu)

        home_act = file_menu.addAction("&Home")
        home_act.triggered.connect(self._show_home)

        file_menu.addSeparator()
        save_act = file_menu.addAction("&Save")
        save_act.setIcon(self._svg_icon(_FLOPPY_SVG, QtWidgets.QStyle.SP_DialogSaveButton))
        save_act.setShortcut(QtGui.QKeySequence.Save)
        save_act.triggered.connect(self._save_project)
        self._save_act = save_act

        save_as_act = file_menu.addAction("Save &As…")
        save_as_act.setIcon(self._svg_icon(_FLOPPY_AS_SVG, QtWidgets.QStyle.SP_DriveFDIcon))
        save_as_act.setShortcut(QtGui.QKeySequence.SaveAs)
        save_as_act.triggered.connect(self._save_project_as)
        self._save_as_act = save_as_act

        file_menu.addSeparator()
        settings_act = file_menu.addAction("Se&ttings…")
        settings_act.setShortcut(QtGui.QKeySequence("Ctrl+,"))
        settings_act.triggered.connect(self._open_settings)

        file_menu.addSeparator()
        quit_act = file_menu.addAction("&Quit")
        quit_act.setShortcut(QtGui.QKeySequence.Quit)
        quit_act.triggered.connect(self.close)

        edit_menu = self.menuBar().addMenu("&Edit")
        edit_menu.aboutToShow.connect(self._flush_edits)
        self._undo_act = edit_menu.addAction("&Undo")
        self._undo_act.setShortcuts(QtGui.QKeySequence.Undo)
        self._undo_act.triggered.connect(lambda: self._step_history(back=True))
        self._redo_act = edit_menu.addAction("&Redo")
        keys = QtGui.QKeySequence.keyBindings(QtGui.QKeySequence.Redo)
        ctrl_y = QtGui.QKeySequence("Ctrl+Y")
        self._redo_act.setShortcuts(keys + [ctrl_y] * (ctrl_y not in keys))
        self._redo_act.triggered.connect(lambda: self._step_history(back=False))

        plots_menu = self.menuBar().addMenu("&Plots")
        add_table = plots_menu.addAction("Add &Table")
        add_table.setToolTip("Add a live variable table to the canvas.")
        add_table.triggered.connect(lambda: self._add_object("table"))
        add_ts = plots_menu.addAction("Add T&imeseries")
        add_ts.setToolTip("Add a live timeseries chart to the canvas.")
        add_ts.triggered.connect(lambda: self._add_object("timeseries"))
        add_bar = plots_menu.addAction("Add &Bar chart")
        add_bar.setToolTip("Add a bar chart of each variable's latest value.")
        add_bar.triggered.connect(lambda: self._add_object("bar"))
        add_pie = plots_menu.addAction("Add &Pie chart")
        add_pie.setToolTip("Add a pie chart of each variable's latest value.")
        add_pie.triggered.connect(lambda: self._add_object("pie"))
        add_3d = plots_menu.addAction("Add &3-D view")
        add_3d.setToolTip("Add a 3-D view of a component's mesh and fields.")
        add_3d.triggered.connect(lambda: self._add_object("field3d"))

        tools_menu = self.menuBar().addMenu("&Tools")
        geometry_act = tools_menu.addAction("&Geometry editor…")
        geometry_act.setToolTip("Write a script that makes the body of an FEM model.")
        geometry_act.triggered.connect(self._show_geometry_editor)

    # --- undo / redo -------------------------------------------------------- #
    def _project_state(self) -> dict:
        """What a save would write, with names for the plot objects."""
        return plain(make_project(self._canvas.snapshot(), self._sim_options,
                                  self._media))

    def _reset_history(self):
        """Start anew from the project as it is now."""
        self._edit_timer.stop()
        self._edit_pending = False
        self._history.clear(self._project_state())
        self._sync_history_actions()

    def _maybe_edited(self):
        """Something happened that can be an edit; look when it is over."""
        if not self._restoring:
            self._edit_pending = True
            self._edit_timer.start()
            self._undo_act.setEnabled(True)  # (an undo looks first, too)

    def _on_edit_pause(self):
        if QtWidgets.QApplication.mouseButtons() != QtCore.Qt.NoButton:
            self._edit_timer.start()         # a slider held still, not let go
        else:
            self._flush_edits()

    def _flush_edits(self):
        """Record now what was edited, if anything was."""
        if self._edit_pending and not self._restoring:
            self._edit_timer.stop()
            self._edit_pending = False
            self._history.record(self._project_state())
            self._sync_history_actions()

    def _sync_history_actions(self):
        for act, back, word in ((self._undo_act, True, "&Undo"),
                                (self._redo_act, False, "&Redo")):
            entry = self._history.entry(back)
            act.setEnabled(entry is not None)
            # (an & in a name would become a shortcut)
            act.setText(f"{word} {entry['text'].replace('&', '&&')}" if entry else word)

    def _step_history(self, back: bool):
        """Undo or redo one edit, with the effects it has when made by hand."""
        if (self._canvas.scene().mouseGrabberItem() is not None
                and QtWidgets.QApplication.mouseButtons() != QtCore.Qt.NoButton):
            return                           # in the middle of a drag
        self._flush_edits()
        entry = self._history.entry(back)
        if entry is None:
            self._sync_history_actions()
            return
        changed = entry["diff"]["keys"]
        if "sim_options" in changed and (
                why := self._sim_options_locked(changed["sim_options"])):
            self._set_status(why)
            return
        self._show_editor()
        state = self._history.step(back)
        self._restoring = True
        try:
            if "media" in changed:
                self._media = plain(state["media"])
            self._canvas.apply_project(state["canvas"])
            if "media" in changed:
                self._on_canvas_model_changed()
            if "sim_options" in changed:
                self._use_sim_options(plain(state["sim_options"]))
        finally:
            self._restoring = False
            # what could not be brought back (a wire to a port that parameters
            # no longer give) is not an edit to record
            self._history.present = self._project_state()
            self._sync_history_actions()
        partly = diff(state, self._history.present) is not None
        self._set_status(f"{'Undone' if back else 'Redone'}{' in part' if partly else ''}: "
                         f"{entry['text']}")

    def _sim_options_locked(self, delta: dict) -> str | None:
        """Why the settings dialog would not allow this change now, if so."""
        phase = self._session.run_phase
        if phase == "running":
            return "Pause the simulation before changing settings."
        if phase == "paused" and self._session.built:
            groups = dict(delta.get("keys", {}))
            live = groups.pop("simulate", {}).get("keys", {})
            if groups or set(live) - set(LIVE_SIM_FIELDS):
                return "Stop the simulation before changing these settings."
        return None

    def _svg_icon(self, svg: str, fallback) -> QtGui.QIcon:
        """Build a crisp `QIcon` from an inline SVG string, falling back to a
        Qt standard pixmap if the SVG module isn't available."""
        if QtSvg is None:
            return self.style().standardIcon(fallback)
        renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(svg.strip().encode("utf-8")))
        pm = QtGui.QPixmap(64, 64)
        pm.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(pm)
        renderer.render(painter)
        painter.end()
        return QtGui.QIcon(pm)

    def _build_toolbar(self):
        """The top tool bar. Currently holds the project Save / Save As
        actions (shared with the File menu); more actions land here later."""
        tb = QtWidgets.QToolBar("Main", self)
        tb.setObjectName("main_toolbar")
        tb.setMovable(False)
        tb.setFloatable(False)
        tb.setIconSize(QtCore.QSize(20, 20))
        tb.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.addToolBar(QtCore.Qt.TopToolBarArea, tb)
        tb.addAction(self._save_act)
        tb.addAction(self._save_as_act)
        self._toolbar = tb

    def _build_window_controls(self):
        controls = QtWidgets.QWidget(self)
        layout = QtWidgets.QHBoxLayout(controls)
        layout.setContentsMargins(0, 0, 6, 0)
        layout.setSpacing(2)

        self._minimize_btn = QtWidgets.QToolButton(controls)
        self._minimize_btn.setObjectName("winCtlBtn")
        self._minimize_btn.setText("_")
        self._minimize_btn.setToolTip("Minimize")
        self._minimize_btn.clicked.connect(self.showMinimized)

        self._fullscreen_btn = QtWidgets.QToolButton(controls)
        self._fullscreen_btn.setObjectName("winCtlBtn")
        self._fullscreen_btn.setToolTip("Restore")
        self._fullscreen_btn.clicked.connect(self._toggle_fullscreen)

        self._close_btn = QtWidgets.QToolButton(controls)
        self._close_btn.setObjectName("winCloseBtn")
        self._close_btn.setText("x")
        self._close_btn.setToolTip("Close")
        self._close_btn.clicked.connect(self.close)

        for btn in (self._minimize_btn, self._fullscreen_btn, self._close_btn):
            btn.setFixedSize(30, 24)
            btn.setAutoRaise(True)

        layout.addWidget(self._minimize_btn)
        layout.addWidget(self._fullscreen_btn)
        layout.addWidget(self._close_btn)
        self.menuBar().setCornerWidget(controls, QtCore.Qt.TopRightCorner)
        self._sync_window_controls()

    def _toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()
        self._sync_window_controls()

    def _sync_window_controls(self):
        if not hasattr(self, "_fullscreen_btn"):
            return
        if self.isFullScreen():
            self._fullscreen_btn.setText("[]")
            self._fullscreen_btn.setToolTip("Restore")
        else:
            self._fullscreen_btn.setText("[ ]")
            self._fullscreen_btn.setToolTip("Full screen")

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.WindowStateChange:
            self._sync_window_controls()

    def _open_settings(self):
        dlg = SettingsDialog(self)
        if exec_(dlg):
            # The dialog previews (and persists) the chosen theme live; accepting
            # simply keeps it.
            msg = f"Appearance set to {theme.mode()}."
            workers, threads = dlg.selected_host()
            sess = self._session
            if (workers, threads) != (sess.host_workers, sess.threads):
                if (workers != sess.host_workers and sess.run_active
                        and QtWidgets.QMessageBox.question(
                            self, "Change simulation host",
                            "A simulation is running on the current host. "
                            "Changing the host stops it.  Continue?")
                        != QtWidgets.QMessageBox.Yes):
                    self._set_status(msg + " Simulation host unchanged.")
                    return
                save_host_settings(workers, threads)
                sess.set_host_config(workers, threads)
                host = "serial" if workers == 1 else f"MPI for FEM models, {workers} ranks"
                host += ", threads " + ("auto" if threads == 0 else str(threads))
                msg += f" Simulation host: {host} (starts with the next simulation)."
            self._set_status(msg)

    def _on_theme_changed(self):
        """Re-theme every custom-painted / stylesheet-driven surface after a
        light/dark swap (the standard widgets already followed the app palette
        + stylesheet applied by :func:`theme.set_mode`)."""
        self._home.restyle()
        self._tree.restyle()
        self._canvas.apply_theme()

    def _show_home(self):
        self._home.refresh()
        self._tabs.setCurrentWidget(self._home)
        self.setWindowTitle("hydrogen — start")
        self._set_status("Ready")

    def _show_editor(self):
        self._tabs.setCurrentWidget(self._editor)

    def add_result_tab(self, widget: QtWidgets.QWidget, title: str) -> int:
        """Add a (closable) simulation-result viewer tab and switch to it.
        Returns the new tab index."""
        index = self._tabs.addTab(widget, title)
        self._tabs.setCurrentIndex(index)
        return index

    def _close_tab(self, index: int):
        widget = self._tabs.widget(index)
        if widget in (self._home, self._editor):
            return                            # Home + Model are permanent
        self._tabs.removeTab(index)
        widget.deleteLater()

    def _new_project(self):
        self._canvas.clear_nodes()
        self._session.reset()
        self._sim_options = default_sim_options()
        self._media = {"Hydrogen": default_media_spec("Hydrogen")}
        self._path = None
        self._show_editor()
        self._reset_history()
        self._update_title()
        self._set_status("New project")

    def _open_project(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open project", "", "Hydrogen UI project (*.json);;All files (*)")
        if path:
            self._open_path(path)

    def _open_path(self, path: str):
        """Load a project from ``path`` (shared by the dialog + recent list)."""
        try:
            data = json.loads(Path(path).read_text())
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Open failed", str(exc))
            remove_recent_file(path)
            self._home.refresh()
            return
        if not is_project(data):
            QtWidgets.QMessageBox.warning(
                self, "Open", "This file isn't a hydrogen UI project.")
            return
        self._canvas.load_project(data.get("canvas", {}))
        self._session.reset()
        self._sim_options = data.get("sim_options") or default_sim_options()
        # v2 persists the media table; v1 files don't, so synthesise one from the
        # loaded components' medium names (fast defaults) for backward compat.
        self._media = data.get("media") or self._media_from_nodes()
        self._path = path
        self._reset_history()
        add_recent_file(path)
        self._show_editor()
        self._update_title()
        # Frame the loaded contents. Deferred so the editor view is shown and
        # laid out first (fitInView needs the final viewport size).
        QtCore.QTimer.singleShot(0, self._canvas.fit_view)

    def _rebuild_recent_menu(self):
        self._recent_menu.clear()
        files = recent_files()
        if not files:
            empty = self._recent_menu.addAction("(no recent projects)")
            empty.setEnabled(False)
            return
        for path in files:
            act = self._recent_menu.addAction(path)
            act.triggered.connect(lambda _=False, p=path: self._open_path(p))
        self._recent_menu.addSeparator()
        clear_act = self._recent_menu.addAction("Clear recent")
        clear_act.triggered.connect(self._clear_recent)

    def _clear_recent(self):
        from .recent import clear_recent_files
        clear_recent_files()
        self._home.refresh()

    def _save_project(self):
        if self._path is None:
            return self._save_project_as()
        return self._write_project(self._path)

    def _save_project_as(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save project", self._path or "system.json",
            "Hydrogen UI project (*.json);;All files (*)")
        if not path:
            return
        if not path.endswith(".json"):
            path += ".json"
        self._path = path
        self._write_project(path)

    def _write_project(self, path: str):
        project = make_project(self._canvas.to_project(), self._sim_options,
                               self._media)
        try:
            Path(path).write_text(json.dumps(project, indent=2))
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Save failed", str(exc))
            return
        add_recent_file(path)
        self._update_title()
        self._set_status(f"Saved project to {path}")

    def _update_title(self):
        name = Path(self._path).name if self._path else "untitled"
        self.setWindowTitle(f"hydrogen — component palette — {name}")
        if hasattr(self, "_tabs"):
            self._tabs.setTabText(self._tabs.indexOf(self._editor), name)

    def _set_status(self, text: str):
        self.statusBar().showMessage(text)

    # --- plot / table objects + live pump ---------------------------------- #
    def _add_object(self, kind: str):
        self._show_editor()
        self._canvas.add_object(kind)

    def _show_geometry_editor(self):
        from .geometry_editor import GeometryEditor
        if not self._geometry_editors:
            win = GeometryEditor()
            win.destroyed.connect(self._geometry_editors.clear)
            self._geometry_editors.append(win)
            QtCore.QTimer.singleShot(0, win.build)     # (the script it starts with)
        win = self._geometry_editors[0]
        win.show()
        win.raise_()
        win.activateWindow()

    def _show_mesh(self, node: NodeItem):
        """Mesh one component as it is set now, without running the model."""
        from .field_view import MeshPreviewDialog
        self._prepare(node)
        MeshPreviewDialog(node.comp_id, node, self._preparer, self).show()

    def _prepare(self, node: NodeItem):
        """Start on what a component needs before a run (a mesh, data from the
        internet), unless it is there; work for older parameters is given up."""
        if has_preparation(node.type_name):
            try:
                self._preparer.update(
                    node, {**self._build_system([node]), "connections": []})
            except Exception as exc:  # noqa: BLE001 - parameters that make no sense yet
                self._set_status(f"'{node.comp_id}': {exc}")

    def _on_prepared(self, node: NodeItem):
        job = self._preparer.job(node)
        what = "mesh" if is_external_block_type(node.type_name) else "data"
        node.set_progress(None if job.status == "done" else (
            f"{job.stage} {100 * job.progress:.0f} %" if job.status == "running"
            else f"No {what}", job.progress, job.status == "failed"))
        if job.status == "failed":
            self._set_status(f"No {what} for '{node.comp_id}': {job.error}")

    def _sync_live_objects(self):
        """Re-register the canvas objects with the live pump (called whenever the
        set of objects or their watched variables changes)."""
        self._live.set_contents([o.content for o in self._canvas.overlays()])
        self._offer_models()

    def _offer_models(self):
        """Tell the 3-D views which FEM models are on the canvas."""
        views = [o.content for o in self._canvas.overlays()
                 if hasattr(o.content, "set_models")]
        if views:
            models = {}
            for n in self._canvas.nodes():
                models.update(fem_fields(n.comp_id, n.type_name, n.medium, n.params))
            for view in views:
                view.set_models(models)

    def _update_catalog_label(self, catalog: list[dict]):
        domains = {entry["domain"] for entry in catalog}
        self._catalog_label.setText(
            f"<b>Catalogue</b> &mdash; {len(catalog)} components, "
            f"{len(domains)} domains")

    def _refresh_data(self):
        catalog = hd.component_catalog()
        self._by_type = {e["type"]: e for e in catalog}
        self._tree.set_catalog(catalog)
        self._flush_edits()
        self._canvas.refresh_catalog(self._by_type)
        if diff(self._history.present, self._project_state()) is not None:
            self._reset_history()            # the edits were to other components
        self._home.set_catalog(self._by_type)
        self._session.reset()
        self._apply_filter(self._filter.text())
        self._update_catalog_label(catalog)
        self._set_status(
            f"Refreshed catalogue and {self._canvas.node_count()} canvas component(s)")

    def _on_double_click(self, item, _column):
        entry = item.data(0, ComponentTree.ENTRY_ROLE)
        if entry:
            self._canvas.add_node_at_center(entry)

    def _apply_filter(self, text: str):
        needle = text.strip().lower()
        for i in range(self._tree.topLevelItemCount()):
            domain_item = self._tree.topLevelItem(i)
            domain_visible = self._filter_item(domain_item, needle)
            domain_item.setHidden(needle != "" and not domain_visible)

    def _filter_item(self, item, needle: str) -> bool:
        entry = item.data(0, ComponentTree.ENTRY_ROLE)
        if entry:
            hay = " ".join(
                str(entry.get(key, ""))
                for key in ("name", "type", "domain", "category")
            ).lower()
            match = needle in hay
            item.setHidden(not match)
            return match

        visible_children = 0
        for i in range(item.childCount()):
            child = item.child(i)
            if self._filter_item(child, needle):
                visible_children += 1
        item.setHidden(needle != "" and visible_children == 0)
        return visible_children > 0

    def _build_system(self, nodes: list[NodeItem]) -> dict:
        components: dict[str, dict] = {}
        media: dict[str, dict] = {}
        for node in nodes:
            spec = hd.component_spec(node.type_name)
            template = dict(spec["template"])
            if node.params is not None:
                template["params"] = node.params
            if spec["needs_medium"] or (spec.get("medium_optional") and node.medium):
                key = node.medium or "Hydrogen"
                template["medium"] = key
                # Pull the shared definition from the project media table; a key
                # the table doesn't know yet (e.g. typed straight into a node)
                # gets the fast defaults.
                media.setdefault(
                    key, dict(self._media.get(key) or default_media_spec(key)))
            components[node.comp_id] = template
        connections = [
            {"from": f"{c.src.node.comp_id}.{c.src.pname}",
             "to": f"{c.dst.node.comp_id}.{c.dst.pname}"}
            for c in self._canvas.connections()
        ]
        return {
            "hydrogen_version": hd.__version__,
            "schema_version": SCHEMA_VERSION,
            "media": media,
            "components": components,
            "connections": connections,
        }

    # --- media table ------------------------------------------------------- #
    def _referenced_media_keys(self) -> set[str]:
        """Medium keys currently referenced by canvas components."""
        keys: set[str] = set()
        for node in self._canvas.nodes():
            spec = hd.component_spec(node.type_name)
            if spec["needs_medium"]:
                keys.add(node.medium or "Hydrogen")
            elif spec.get("medium_optional") and node.medium:
                keys.add(node.medium)
        return keys

    def _media_from_nodes(self) -> dict:
        """Synthesise a media table from the components' medium names (used to
        migrate v1 projects that predate the persisted table)."""
        keys = self._referenced_media_keys()
        if not keys:
            return {"Hydrogen": default_media_spec("Hydrogen")}
        return {k: default_media_spec(k) for k in sorted(keys)}

    def _edit_media(self):
        # Seed entries for any referenced-but-undefined key so the manager shows
        # everything actually in use.
        # (in a copy: looking at them is no edit)
        used = self._referenced_media_keys()
        media = dict(self._media)
        for key in sorted(used):
            media.setdefault(key, default_media_spec(key))
        if not media:
            media = {"Hydrogen": default_media_spec("Hydrogen")}
        dlg = MediaManagerDialog(media, used_keys=used, parent=self)
        if exec_(dlg):
            self._media = dlg.media()
            self._on_canvas_model_changed()
            self._maybe_edited()
            self._set_status("Media updated.")

    def _on_canvas_model_changed(self):
        """Canvas topology/params changed — resume is no longer valid."""
        self._preparer.keep_only(self._canvas.nodes())
        self._offer_models()
        if self._session._run_checkpoint is not None or self._session._run_stale:
            self._session.mark_model_stale()
            self._update_runctl()
            if self._session.run_phase in ("paused", "finished", "stopped"):
                self._set_status(
                    "Model changed — use Run to re-initialise (cannot resume).")

    def _edit_sim_settings(self):
        phase = self._session.run_phase
        if phase == "running":
            self._set_status("Pause the simulation before changing settings.")
            return
        nodes = self._canvas.nodes()
        system = self._build_system(nodes) if nodes else None
        # Only a *paused* run locks the instantiation / initialisation / spec
        # tabs: it is mid-flight and resumable, so the compiled model can't be
        # rebuilt without invalidating it.  A finished or stopped run is idle --
        # all settings are editable again, and changing an instantiation option
        # simply re-instantiates on the next Run (the continuation checkpoint no
        # longer matches).
        live = phase == "paused" and self._session.built
        dlg = SimSettingsDialog(
            self._sim_options, system=system, parent=self,
            live_sim_only=live)
        if exec_(dlg):
            self._use_sim_options(dlg.options())
            self._maybe_edited()
            self._set_status("Simulation settings updated.")

    def _use_sim_options(self, options: dict):
        self._sim_options = options
        # Push the live simulate knobs (chiefly stop_time) to the host for any
        # built run that is paused OR idle-but-continuable (finished/stopped).
        # For a finished run this is what re-enables continuation: the host
        # recomputes continuable = (t < stop_time), so extending stop_time
        # makes the Resume button reappear.
        if (self._session.built
                and self._session.run_phase in ("paused", "finished", "stopped")):
            patch = run_config_patch(self._sim_options)
            worker = _SessionWorker(        # (the host may take its time)
                lambda log: self._session.push_run_config(patch, log=log))
            worker.logged.connect(self._record_log)
            # (it may be possible to go on afterwards)
            worker.done.connect(lambda _result: self._update_runctl())
            worker.finished.connect(lambda: self._config_workers.discard(worker))
            worker.finished.connect(worker.deleteLater)
            self._config_workers.add(worker)
            worker.start()
        self._update_runctl()

    def _simulate(self):
        if not self._canvas.nodes():
            self._set_status("Place at least one component before simulating.")
            return
        dlg = SimulateDialog(
            self._session,
            build_system=lambda: self._build_system(self._canvas.nodes()),
            get_options=lambda: self._sim_options,
            parent=self,
            log_sink=self._record_log,
            on_run_started=self._on_live_run_started,
        )
        # Show everything recorded so far (e.g. a run started from the toolbar),
        # then mirror new lines into this panel while it is open.
        dlg.prime_log(self._run_log)
        self._log_view = dlg._logs
        try:
            exec_(dlg)
        finally:
            self._log_view = None

    def _record_log(self, message: str, level: str = "status"):
        """Append a build/run log line to the persistent store and, if the
        Simulate window is open, mirror it into that panel.  Always called on
        the GUI thread (worker/live signals are queued)."""
        self._run_log.append((message, level))
        if len(self._run_log) > 5000:        # cap memory on long sessions
            del self._run_log[:len(self._run_log) - 5000]
        if self._log_view is not None:
            self._log_view.add(message, level)

    # --- live run controls ------------------------------------------------- #
    def _update_runctl(self):
        """Sync the Run/Pause/Resume + Stop buttons to the current run phase."""
        phase = self._session.run_phase
        nodes = self._canvas.nodes()
        inst_kw = instantiate_kwargs(self._sim_options)
        system = self._build_system(nodes) if nodes else {}
        can_resume = (bool(nodes)
                      and self._session.can_steering_resume(system, inst_kw))
        # Once the run is actually live, drop any 'starting' state so the button
        # flips straight to Pause (the launch worker's done signal may lag).
        # (an earlier run may still be ending: only a new launch counts)
        if (phase in ("running", "paused")
                and self._session.run_serial != self._launches):
            self._starting = False
        # Settings: editable when idle, paused, or finished/stopped (continuable
        # or not — extending stop_time may enable resume).
        if phase == "running":
            self._sim_settings_btn.setEnabled(False)
            self._sim_settings_btn.setToolTip(
                "Pause the simulation to edit live run settings.")
        else:
            self._sim_settings_btn.setEnabled(True)
            self._sim_settings_btn.setToolTip(
                "Edit instantiate / initialise / simulate options.")
        if self._starting:
            self._runctl_btn.setText("… Starting")
            self._runctl_btn.setEnabled(False)
            self._stop_btn.setEnabled(True)
        elif phase == "running":
            self._runctl_btn.setText("Pause")
            self._runctl_btn.setEnabled(True)
            self._stop_btn.setEnabled(True)
        elif can_resume and phase == "paused":
            self._runctl_btn.setText("Resume")
            self._runctl_btn.setEnabled(True)
            self._stop_btn.setEnabled(True)
        elif can_resume:
            self._runctl_btn.setText("Resume")
            self._runctl_btn.setEnabled(True)
            self._stop_btn.setEnabled(False)
        else:                                # idle / stale / finished / stopped
            self._runctl_btn.setText("Run")
            self._runctl_btn.setEnabled(True)
            self._stop_btn.setEnabled(phase in ("running", "paused"))

    def _on_run_phase(self, phase: str):
        """React to a streaming run's phase change (driven by the live pump)."""
        self._update_runctl()
        if phase == "error":
            err = self._session.last_error or {}
            if err.get("diagnostic_summary"):
                self._set_status("Simulation error — press 'Diagnose' for the "
                                 "solver post-mortem.")
            else:
                self._set_status("Simulation error.")
            # If the diagnostics window is open, refresh it with the failure.
            if self._diag_window is not None:
                self._fetch_diagnostic(fresh=False)
        elif phase:
            self._set_status(f"Simulation {phase}.")

    def _refresh_component_warnings(self):
        """Push the session's per-component modelling warnings onto the canvas
        nodes (driven by the live pump's ``warningsChanged`` signal), so an
        offending component shows a warning badge and lists its messages."""
        self._canvas.set_component_warnings(self._session.component_warnings())

    def _on_runctl(self):
        """Run when idle/stale, pause when running, resume when checkpoint matches."""
        phase = self._session.run_phase
        nodes = self._canvas.nodes()
        inst_kw = instantiate_kwargs(self._sim_options)
        system = self._build_system(nodes) if nodes else {}
        can_resume = (bool(nodes)
                      and self._session.can_steering_resume(system, inst_kw))
        if phase == "running":
            self._session.pause_run()
        elif can_resume and phase == "paused":
            self._session.resume_run()
        elif can_resume:
            self._continue_run_from_toolbar()
        else:
            self._start_run_from_toolbar()

    def _stop_run(self):
        """Stop a build, an initialisation or a run; never waits for the host."""
        done = self._session.stop()
        if done == "stopping":
            self._set_status("Stopping… (press Stop again to end the simulation "
                             "process at once; the model is then built anew)")
        elif done == "ended":
            self._record_log("simulation process ended — the next run builds the "
                             "model anew.", "status")
            self._set_status("Stopped. The next run builds the model anew.")
            self._update_runctl()

    def _start_run_from_toolbar(self):
        """Build (if needed) and launch a streaming run straight from the
        toolbar -- no Simulate window. The heavy build/initialise runs on a
        worker thread so the UI stays responsive."""
        if self._starting:
            return
        if self._session.run_phase == "running":
            return
        nodes = self._canvas.nodes()
        if not nodes:
            self._set_status("Place at least one component before simulating.")
            return
        options = self._sim_options
        run_kw = run_kwargs(options)
        inst_kw = instantiate_kwargs(options)
        try:
            system = self._build_system(nodes)
        except Exception as exc:
            self._set_status(f"Build failed: {type(exc).__name__}: {exc}")
            return
        if (self._session.run_phase == "paused"
                and self._session.can_steering_resume(system, inst_kw)):
            return
        if run_kw.get("stop_time") is None:
            self._set_status("Set a stop_time in Settings first — the run is "
                             "driven by it.")
            return
        if (run_kw.get("strategy", {}).get("name") == "fixed"
                and run_kw.get("dt") is None):
            self._set_status("strategy='fixed' needs a dt (set it in Settings).")
            return
        init_kw = initialise_kwargs(options)

        def task(log):
            if self._session.run_phase in ("running", "paused"):
                self._session.stop_and_drain(log)
            self._session.ensure_built(system, inst_kw, log)
            self._session.set_run_checkpoint(system, inst_kw)
            return self._session.start_run(init_kw, run_kw, log)

        for node in nodes:                   # the run needs it too: show how it goes
            self._prepare(node)
        self._starting = True
        self._launches = self._session.run_serial
        self._session.begin()                # Stop works from here on
        self._update_runctl()
        self._set_status("Building / starting simulation…")
        self._record_log("\n— run launched from the toolbar —", "status")
        worker = _SessionWorker(task)
        worker.logged.connect(self._on_toolbar_log)
        worker.done.connect(self._on_toolbar_run_started)
        worker.failed.connect(self._on_toolbar_run_failed)
        worker.finished.connect(worker.deleteLater)
        self._run_worker = worker
        worker.start()

    def _on_toolbar_log(self, message: str, level: str = "status"):
        self._record_log(message, level)
        self._set_status(message.strip() or level)

    def _on_live_run_started(self):
        self._sync_live_objects()
        self._live.notify_model_ready()

    def _on_toolbar_run_started(self, _ack):
        self._session.end()
        self._starting = False
        self._run_worker = None
        self._on_live_run_started()
        if self._session.run_active:            # a short run may be over
            self._set_status("Simulation running — use Pause/Stop to steer it.")
        self._update_runctl()

    def _on_toolbar_run_failed(self, kind: str, message: str):
        self._session.end()
        self._starting = False
        self._run_worker = None
        if kind == "Cancelled":
            self._record_log("stopped before the run began.", "status")
            self._set_status("Stopped." if self._session.built else
                             "Stopped. The next run builds the model anew.")
        else:
            self._set_status(f"Run failed: {kind}: {message}")
        self._update_runctl()

    # --- solver diagnostics ----------------------------------------------- #

    def open_diagnostics(self):
        """Open (or focus) the solver-diagnostics window and fetch a report.

        The report is fetched off the GUI thread (a blocking host call); the
        window renders whatever comes back -- the post-mortem captured at the
        last failure, or a fresh evaluation of the current state."""
        win = self._diag_window
        if win is None:
            win = DiagnosticWindow(parent=self)
            win.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
            win.refreshRequested.connect(lambda: self._fetch_diagnostic(fresh=True))
            win.destroyed.connect(lambda *_: setattr(self, "_diag_window", None))
            self._diag_window = win
        win.show()
        win.raise_()
        win.activateWindow()
        if not self._session.built:
            win.set_report(None)
            return
        self._fetch_diagnostic(fresh=False)

    def _fetch_diagnostic(self, fresh: bool = False):
        """Run `session.diagnose()` on a worker so the GUI stays responsive."""
        if self._diag_window is None or not self._session.built:
            return
        if self._diag_worker is not None:
            return                              # a fetch is already in flight
        self._diag_window.set_pending()

        def task(log):
            return self._session.diagnose(fresh=fresh)

        worker = _SessionWorker(task)
        worker.done.connect(self._on_diagnostic_ready)
        worker.failed.connect(self._on_diagnostic_failed)
        worker.finished.connect(worker.deleteLater)
        self._diag_worker = worker
        worker.start()

    def _on_diagnostic_ready(self, report):
        self._diag_worker = None
        if self._diag_window is not None:
            self._diag_window.set_report(report)

    def _on_diagnostic_failed(self, kind: str, message: str):
        self._diag_worker = None
        if self._diag_window is not None:
            self._diag_window.set_report(None)
        self._set_status(f"Diagnosis failed: {kind}: {message}")

    def _continue_run_from_toolbar(self):
        """Continue a finished/stopped run without re-initialising."""
        if self._session.run_active or self._starting:
            return
        if not self._session.can_continue:
            return
        self._starting = True
        self._launches = self._session.run_serial
        self._session.begin()
        self._update_runctl()
        self._set_status("Continuing simulation…")
        self._record_log("\n— run continued from toolbar —", "status")

        def task(log):
            self._session.continue_run()
            return "continued"

        # continue_run is fire-and-forget on the host; poll handles phase.
        def done(_):
            self._session.end()
            self._starting = False
            if self._session.run_active:            # a short run may be over
                self._set_status("Simulation running — use Pause/Stop to steer it.")
            self._update_runctl()

        worker = _SessionWorker(task)
        worker.logged.connect(self._on_toolbar_log)
        worker.done.connect(done)
        worker.failed.connect(self._on_toolbar_run_failed)
        worker.finished.connect(worker.deleteLater)
        self._run_worker = worker
        worker.start()

    def closeEvent(self, event):
        if any(not win.close() for win in list(self._geometry_editors)):
            event.ignore()                   # it has an unsaved script
            return
        self._edit_timer.stop()
        self.hide()                          # ending a busy host takes a moment
        self._preparer.shutdown()
        self._live.shutdown()
        self._session.shutdown()
        # Release the plot/table objects' off-screen render widgets and any open
        # Variables windows -- these are top-level widgets that would otherwise
        # keep the Qt event loop alive after this window closes.
        for overlay in self._canvas.overlays():
            overlay.dispose()
        for win in list(getattr(self._canvas, "_var_windows", {}).values()):
            win.close()
        if self._diag_window is not None:
            self._diag_window.close()
        super().closeEvent(event)
        # This is the application's main window: closing it ends the session.
        # Quit explicitly rather than relying on quitOnLastWindowClosed, which
        # off-screen helper widgets (plot render surfaces) can otherwise defeat.
        QtWidgets.QApplication.instance().quit()


def main(argv: list[str] | None = None):
    argv = list(sys.argv if argv is None else argv)
    app = QtWidgets.QApplication(argv)
    install_wheel_guard(app)
    apply_theme(app)
    app.setOrganizationName("hydrogen")
    app.setApplicationName("hydrogen-ui")
    win = MainWindow()
    win.resize(1040, 720)            # sensible size if restored from fullscreen
    win.showFullScreen()
    sys.exit(exec_(app))


if __name__ == "__main__":
    main()
