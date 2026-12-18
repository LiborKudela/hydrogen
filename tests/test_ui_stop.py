"""Stop works from the moment Run is pressed, and nothing the GUI thread calls
waits for the host, however long that is busy."""
import os
import threading
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from hydrogen.ui import app as app_module, session as session_module  # noqa: E402
from hydrogen.ui.qt import QtCore, QtWidgets  # noqa: E402
from hydrogen.ui.simulate import SimulateDialog  # noqa: E402
from hydrogen.ui.session import Cancelled, SimulationSession  # noqa: E402

SPEC = {
    "hydrogen_version": "0.1.0", "schema_version": 1,
    "components": {
        "src": {"type": "hydrogen.control.Constant", "params": {"k": 2.0}},
        "lag": {"type": "hydrogen.control.FirstOrder", "params": {"T": 1.0}}},
    "connections": [{"from": "src.y", "to": "lag.u"}]}
ENDLESS = {"tol": -1.0, "max_iter": 10 ** 9}
#: the GUI thread may be away this long at most [s]
BLINK = 0.5


def quiet(*_a):
    pass


class Pulse(QtCore.QTimer):
    """Measures the longest time the event loop stood still."""

    def __init__(self):
        super().__init__()
        self.last, self.worst = time.monotonic(), 0.0
        self.timeout.connect(self.beat)
        self.start(5)

    def beat(self):
        now = time.monotonic()
        self.worst, self.last = max(self.worst, now - self.last), now


def spin(until, timeout=60.0):
    t0 = time.monotonic()
    while not until():
        assert time.monotonic() - t0 < timeout, "timed out"
        QtWidgets.QApplication.processEvents()
        time.sleep(0.002)


@pytest.fixture
def window(monkeypatch):
    monkeypatch.setenv("HYDROGEN_NEWTON_FLOOR", "0")
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = app_module.MainWindow()
    monkeypatch.setattr(w, "_build_system", lambda nodes: SPEC)
    monkeypatch.setattr(w._canvas, "nodes", lambda: [object()])
    monkeypatch.setattr(w, "_prepare", lambda node: None)
    w._sim_options["initialise"].update(ENDLESS)
    w._sim_options["simulate"].update(strategy="tr_bdf2", stop_time=2.0)
    yield w
    w._live.shutdown()
    w._session.shutdown()
    w._edit_timer.stop()
    w._preparer.shutdown()


def test_stop_button_during_initialise_and_then_run(window):
    w, s = window, window._session
    w._stop_btn.setEnabled(False)
    w._on_runctl()
    assert w._stop_btn.isEnabled()
    spin(lambda: s.activity == "initialising")
    pulse = Pulse()
    t0 = time.monotonic()
    spin(lambda: time.monotonic() - t0 > 1.0)
    assert s.activity == "initialising"      # it is stuck
    w._stop_btn.click()
    spin(lambda: not w._starting, timeout=5.0)
    assert pulse.worst < BLINK
    assert s.built and s.activity is None and not s.can_continue
    assert w._runctl_btn.text() == "Run" and w._runctl_btn.isEnabled()
    service = s._service
    w._sim_options["initialise"].update(tol=1e-6, max_iter=100)
    w._on_runctl()
    spin(lambda: s.run_phase == "finished")
    assert s._service is service             # neither the host nor the model was lost


def test_stop_button_during_build(window):
    w, s = window, window._session
    for when in ("_host_start", "_inflight"):        # the host starts / compiles
        w._on_runctl()
        spin(lambda: getattr(s, when) is not None)  # noqa: B023
        pulse = Pulse()
        w._stop_btn.click()
        spin(lambda: not w._starting, timeout=10.0)
        assert pulse.worst < BLINK and not s.built and s._service is None


def test_new_project_settings_and_close_do_not_wait(window):
    w, s = window, window._session
    log = []
    for action in (s.reset, lambda: s.set_host_config(2), s.abort):
        s._host_workers = 1
        s.ensure_built(SPEC, {}, quiet)
        call = threading.Thread(target=lambda: log.append(
            pytest.raises(Cancelled, s.start_run, ENDLESS, {"stop_time": 1.0}, quiet)))
        call.start()
        spin(lambda: s.activity == "initialising")
        time.sleep(0.3)
        t0 = time.monotonic()
        action()
        s.poll_logs(quiet)
        assert time.monotonic() - t0 < BLINK
        call.join(10.0)
        assert not call.is_alive() and not s.built
    assert len(log) == 3


def test_a_host_that_does_not_react_is_ended(window, monkeypatch):
    s = window._session
    monkeypatch.setattr(session_module, "STOP_GRACE_S", 0.5)
    s.ensure_built(SPEC, {}, quiet)
    monkeypatch.setattr(s, "_dispatch_run_cmd", quiet)       # the stop gets lost
    failed = []
    call = threading.Thread(target=lambda: failed.append(
        pytest.raises(Cancelled, s.initialise, ENDLESS, quiet)))
    call.start()
    spin(lambda: s.activity == "initialising")
    proc = s._service._proc
    assert s.stop() == "stopping"
    call.join(10.0)
    assert failed and not s.built
    proc.wait(10.0)


def test_second_stop_ends_the_host_of_a_run(window, monkeypatch):
    s = window._session
    s.ensure_built(SPEC, {}, quiet)
    s.start_run({}, {"stop_time": 1.0, "strategy": "tr_bdf2", "dt": 0.1,
                     "adaptive": ENDLESS}, quiet)
    monkeypatch.setattr(s, "_dispatch_run_cmd", quiet)
    assert s.stop() == "stopping" and s.stop() == "ended"
    assert s.run_phase is None and s.stop() is None


def test_cancel_in_the_simulate_window(window):
    s = window._session
    dlg = SimulateDialog(s, lambda: SPEC, lambda: window._sim_options)
    dlg._on_run()
    spin(lambda: s.activity == "initialising")
    time.sleep(0.2)
    dlg._on_build_clicked()
    spin(lambda: not dlg._is_busy() and dlg._worker is None, timeout=5.0)
    assert s.built and s.activity is None
    dlg._on_close_clicked()


def test_closing_the_window_ends_a_busy_host(window, monkeypatch):
    s = window._session
    s.ensure_built(SPEC, {}, quiet)
    call = threading.Thread(target=lambda: pytest.raises(
        Cancelled, s.initialise, ENDLESS, quiet))
    call.start()
    spin(lambda: s.activity == "initialising")
    proc = s._service._proc
    t0 = time.monotonic()
    s.shutdown()
    assert proc.poll() is not None and time.monotonic() - t0 < 8.0
    call.join(5.0)


def test_stop_without_anything_under_way():
    assert SimulationSession().stop() is None
