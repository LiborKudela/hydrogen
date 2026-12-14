"""Make `hydrogen` importable when the package isn't installed.

If you `pip install -e .` first, this is a no-op. Otherwise we just prepend the project
root to `sys.path` so `import hydrogen` resolves directly from the source tree.
"""

from __future__ import annotations

import faulthandler
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Qt widgets in tests never need a screen; without this a test that creates a
# QApplication aborts the whole process where there is no display (ssh, CI).
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def local_results_path():
    """Drop test artifacts under `<project_root>/local_results/tests/`.

    Usage:
        def test_something(local_results_path):
            out = local_results_path("my_plot.html")
            plot_results(record, out)

    The directory is git-ignored, so artifacts never pollute the repo.
    Override the root with the `HYDROGEN_LOCAL_RESULTS` env var.
    """
    from hydrogen import local_results_path as _resolve

    def _make(filename: str) -> str:
        return _resolve("tests", filename)

    return _make


# --------------------------------------------------------------------------- #
#  Per-test watchdog: a stuck test fails on its own, the suite carries on
# --------------------------------------------------------------------------- #
#
# Soft limit: SIGALRM after the test's limit raises `TestTimeout` in the test
# (setup, call and teardown together), which pytest reports as that test's
# failure with a traceback -- the rest of the suite still runs.
# Hard limit: `faulthandler` dumps every thread's stack and ends the process
# `_HARD_MARGIN_S` later, for a hang in native code (numba, SuperLU, MPI)
# that the signal cannot interrupt.
#
# Limits: `@pytest.mark.timeout(seconds)` on a test; else the script-running
# tiers (tutorials / benchmarks / zoo, which time out their own subprocesses)
# get `_SCRIPT_TIMEOUT_S`; else `_DEFAULT_TIMEOUT_S`.  The environment
# variable HYDROGEN_TEST_TIMEOUT overrides the default (0 switches the
# watchdog off, e.g. under a debugger).

_DEFAULT_TIMEOUT_S = 120.0
_SCRIPT_TIMEOUT_S = 1500.0          # above the 1200 s subprocess timeouts
_HARD_MARGIN_S = 30.0
_SCRIPT_MARKERS = ("tutorials", "benchmarks", "zoo")


class TestTimeout(BaseException):
    """A test ran past its watchdog limit.  A `BaseException`, so a test's
    own `except Exception` cannot swallow it."""

    __test__ = False                 # not a test class


def _test_limit(item):
    mark = item.get_closest_marker("timeout")
    if mark is not None and mark.args:
        return float(mark.args[0])
    env = os.environ.get("HYDROGEN_TEST_TIMEOUT")
    if env is not None:
        return float(env)
    if any(item.get_closest_marker(m) for m in _SCRIPT_MARKERS):
        return _SCRIPT_TIMEOUT_S
    return _DEFAULT_TIMEOUT_S


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    limit = _test_limit(item)
    if limit <= 0:
        yield
        return
    soft = (hasattr(signal, "SIGALRM")
            and threading.current_thread() is threading.main_thread())
    t0 = time.perf_counter()

    def _alarm(signum, frame):
        raise TestTimeout(f"{item.nodeid} ran past its {limit:.0f} s watchdog "
                          f"limit ({time.perf_counter() - t0:.0f} s); raise it "
                          f"with @pytest.mark.timeout(seconds) if this is expected")

    faulthandler.dump_traceback_later(limit + _HARD_MARGIN_S, exit=True)
    old = None
    if soft:
        old = signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, limit)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()
        if soft:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old)


# --------------------------------------------------------------------------- #
#  Live report: one coloured line per test (pytest --live)
# --------------------------------------------------------------------------- #
#
#     pytest --live            one coloured line per test
#     pytest --live --stream   ... plus each tutorial / benchmark script's
#                              own output as it runs (tests/_script_runner.py)
#
#     [ 12%]   75/623  tests/test_model.py::test_x          PASS        0.42 s
#
# Statuses: PASS (green), FAIL (red: failed last run too), REGRESSION (bold
# magenta: passed last run, fails now), FIXED (cyan: failed last run, passes
# now), ERROR (red: setup / teardown), SKIP / XFAIL (yellow).  The last result
# of every test is kept in `local_results/tests/last_status.json`, so
# REGRESSION / FIXED compare with the previous run that included the test.

_LIVE = False                      # set from --live in pytest_configure
_LIVE_STATE = {"total": 0, "done": 0, "reports": {}, "now": {}, "shown": {},
               "before": None, "width": 60}
_LIVE_STYLE = {
    "PASS": {"green": True}, "FIXED": {"cyan": True, "bold": True},
    "FAIL": {"red": True}, "REGRESSION": {"purple": True, "bold": True},
    "ERROR": {"red": True, "bold": True}, "SKIP": {"yellow": True},
    "XFAIL": {"yellow": True}, "XPASS": {"yellow": True, "bold": True},
    "CRASH": {"red": True, "bold": True},
}


def _status_file():
    from hydrogen import local_results_path as _resolve
    return Path(_resolve("tests", "last_status.json"))


def _previous_status():
    if _LIVE_STATE["before"] is None:
        try:
            _LIVE_STATE["before"] = json.loads(_status_file().read_text())
        except (OSError, ValueError):
            _LIVE_STATE["before"] = {}
    return _LIVE_STATE["before"]


def _set_total(nodeids):
    _LIVE_STATE["total"] = len(nodeids)
    _LIVE_STATE["width"] = min(110, max([60] + [len(n) for n in nodeids]))


def _is_worker(config):
    return hasattr(config, "workerinput")          # a pytest-xdist worker


def pytest_collection_finish(session):
    if _LIVE and not _is_worker(session.config) and session.items:
        _set_total([i.nodeid for i in session.items])


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_node_collection_finished(node, ids):
    """Under pytest-xdist the controller collects nothing itself: take the
    total from the first worker's collection."""
    if _LIVE and not _LIVE_STATE["total"]:
        _set_total(ids)


@pytest.hookimpl(wrapper=True)
def pytest_report_teststatus(report, config):
    res = yield
    if _LIVE and res:                    # keep the category, drop dots / words
        return res[0], "", ""
    return res


def pytest_runtest_logreport(report):
    if _LIVE and not _LIVE_WORKER:
        _LIVE_STATE["reports"].setdefault(report.nodeid, []).append(report)
        if report.when not in ("setup", "call", "teardown") and report.failed:
            # a pytest-xdist worker died in this test: no logfinish follows.
            # xdist retries it on a fresh worker; show and count it once.
            if _LIVE_STATE["now"].get(report.nodeid) == "CRASH":
                _LIVE_STATE["reports"].pop(report.nodeid, None)
            else:
                _live_line(report.nodeid, "CRASH")


def _live_status(reports):
    for r in reports:
        if r.when != "call" and r.failed:
            return "ERROR"
    for r in reports:
        if hasattr(r, "wasxfail"):
            return "XFAIL" if r.skipped else "XPASS"
        if r.skipped:
            return "SKIP"
        if r.when == "call" and r.failed:
            return "FAIL"
    return "PASS"


def pytest_runtest_logfinish(nodeid, location):
    if not _LIVE or _LIVE_WORKER:
        return
    if nodeid not in _LIVE_STATE["reports"] and _LIVE_STATE["now"].get(nodeid) == "CRASH":
        return                           # already shown when the worker died
    _live_line(nodeid, None)


def _live_line(nodeid, forced):
    reports = _LIVE_STATE["reports"].pop(nodeid, [])
    status = forced or _live_status(reports)
    _LIVE_STATE["now"][nodeid] = status
    before = _previous_status().get(nodeid)
    shown = status
    if status in ("FAIL", "ERROR", "CRASH") and before == "PASS":
        shown = "REGRESSION"
    elif status == "PASS" and before in ("FAIL", "ERROR", "CRASH"):
        shown = "FIXED"
    _LIVE_STATE["shown"][shown] = _LIVE_STATE["shown"].get(shown, 0) + 1
    _LIVE_STATE["done"] += 1
    total = max(_LIVE_STATE["total"], _LIVE_STATE["done"])
    pct = 100 * _LIVE_STATE["done"] // total
    dur = sum(r.duration for r in reports)
    tr = _LIVE_CONFIG[0].pluginmanager.get_plugin("terminalreporter") if _LIVE_CONFIG else None
    line = (f"[{pct:3d}%]  {_LIVE_STATE['done']:>{len(str(total))}}/{total}  "
            f"{nodeid:<{_LIVE_STATE['width']}}  {shown:<11}{dur:8.2f} s")
    if tr is None:
        print(line, flush=True)
    else:
        tr.ensure_newline()
        tr.write_line(line, **_LIVE_STYLE.get(shown, {}))
        sys.stdout.flush()                # live through pipes (| tee)


_LIVE_CONFIG = []
_LIVE_WORKER = False


def pytest_addoption(parser):
    g = parser.getgroup("hydrogen", "hydrogen test output")
    g.addoption("--live", action="store_true",
                help="one coloured line per test: [ %%] n/total name STATUS time")
    g.addoption("--stream", action="store_true",
                help="stream each tutorial / benchmark script's own output "
                     "while it runs (default: shown only when it fails)")


def pytest_configure(config):
    global _LIVE, _LIVE_WORKER
    _LIVE = bool(config.getoption("live", False))
    _LIVE_CONFIG[:] = [config]
    _LIVE_WORKER = _is_worker(config)


def pytest_sessionfinish(session, exitstatus):
    if not _LIVE or _LIVE_WORKER or not _LIVE_STATE["now"]:
        return
    tr = session.config.pluginmanager.get_plugin("terminalreporter")
    if tr is not None:
        tr.ensure_newline()
        order = ("PASS", "FIXED", "REGRESSION", "FAIL", "ERROR", "CRASH", "SKIP",
                 "XFAIL", "XPASS")
        for k in order:
            n = _LIVE_STATE["shown"].get(k)
            if n:
                tr.write(f"{k} {n}   ", **_LIVE_STYLE.get(k, {}))
        tr.write_line("")
    merged = dict(_previous_status())
    for nodeid, status in _LIVE_STATE["now"].items():
        if status in ("PASS", "FAIL", "ERROR", "CRASH"):   # skips keep the last real result
            merged[nodeid] = status
    try:
        path = _status_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(merged, indent=0, sort_keys=True))
    except OSError:
        pass
