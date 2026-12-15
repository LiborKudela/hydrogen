"""The UI's run buttons must leave "running" however a run ends."""
import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from hydrogen.ui.live import LiveController  # noqa: E402
from hydrogen.ui.session import SimulationSession  # noqa: E402


class _Proxy:
    """A host model whose events the test queues by hand."""

    def __init__(self):
        self.events, self.fail = [], False

    def initialise(self, **kw):
        pass

    def run(self, **kw):
        if self.fail:
            raise RuntimeError("refused")
        return {}

    def poll_events(self):
        out, self.events = self.events, []
        return out


def _log(message, level="status"):
    pass


@pytest.fixture
def session():
    s = SimulationSession()
    s._sysp = _Proxy()
    return s


def test_a_run_shorter_than_the_poll_interval_is_announced(session):
    # Not started: polled by hand.  No QApplication: it sets the system
    # locale, and MPI (other tests) cannot start under a decimal comma.
    live = LiveController(session)
    seen = []
    live.phaseChanged.connect(seen.append)
    for _ in range(3):
        seen.clear()
        session.start_run({}, {"stop_time": 1.0}, _log)
        session._sysp.events.append({"type": "done", "phase": "finished"})
        live._drain_run_events()
        assert seen == ["finished"]
        live._drain_run_events()
        assert seen == ["finished"]             # announced once


def test_a_refused_run_does_not_stay_running(session):
    session._sysp.fail = True
    with pytest.raises(RuntimeError, match="refused"):
        session.start_run({}, {"stop_time": 1.0}, _log)
    assert not session.run_active


def test_a_dead_host_ends_the_run(session):
    session.start_run({}, {"stop_time": 1.0}, _log)
    assert session.run_active
    session._sysp.events.append({"type": "closed"})
    session.poll_logs(_log)
    assert session.run_phase == "error"
    assert "host" in session.last_error["message"]


def test_host_sends_done_when_the_loop_itself_fails():
    from hydrogen.service.host import _Engine
    sent = []

    def loop(*a, **k):
        raise ValueError("stream broke")

    rt = SimpleNamespace(phase="running", paused_s=0.0)
    rt.status = lambda: {"phase": rt.phase}
    engine = SimpleNamespace(
        _run_loop=loop, _bus=SimpleNamespace(emit=sent.append),
        _emit_error=lambda rt, exc: sent.append({"type": "error", "message": str(exc)}))
    _Engine._stream_run(engine, (rt,))
    assert [e["type"] for e in sent] == ["error", "done"]
    assert sent[-1]["phase"] == "error"
