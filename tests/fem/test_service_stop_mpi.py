"""The ranks of an MPI host leave a collective solve together when it is
stopped, and all of them end with the host."""
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import pytest

import hydrogen as hd

from .test_fem_spec import SpecSlabPlant

ENDLESS = {"tol": -1.0, "max_iter": 10 ** 9}


@pytest.fixture
def host():
    if not Path(sys.executable).with_name("mpirun").exists() and not shutil.which("mpirun"):
        pytest.skip("mpirun not available")
    service = hd.start_host(workers=2, env=dict(
        os.environ, OMP_NUM_THREADS="1", HYDROGEN_NEWTON_FLOOR="0"))
    try:
        yield service
    finally:
        service.terminate()


def _wait_phase(system, phase, timeout=30.0):
    t0 = time.monotonic()
    while (now := system.status()["phase"]) != phase:
        assert time.monotonic() - t0 < timeout, now
        time.sleep(0.05)


def test_ranks_leave_a_collective_solve_together(host):
    system = host.load_dict(hd.to_dict(SpecSlabPlant()))
    system.instantiate()
    failed = []

    def initialise():
        try:
            system.initialise(**ENDLESS)
        except hd.service.HostError as exc:
            failed.append(exc.kind)
    call = threading.Thread(target=initialise, daemon=True)
    call.start()
    time.sleep(3.0)
    assert call.is_alive()
    system.stop()
    call.join(30.0)
    assert failed == ["Interrupted"]
    system.initialise()                      # every rank still answers
    kw = {"strategy": "tr_bdf2", "dt": 1.0}
    system.run(stop_time=20.0, stream=False, adaptive={"dt_max": 10.0}, **kw)
    before = system.status()["t"], system.get_state()
    system.run(stop_time=1000.0, adaptive={"dt_max": 10.0, **ENDLESS}, **kw)
    time.sleep(2.0)
    system.stop()
    _wait_phase(system, "stopped")
    assert (system.status()["t"], system.get_state()) == before
    assert system.run(stop_time=40.0, stream=False, **kw)["phase"] == "finished"


def _ranks(service):
    """Host processes other than the launcher, by its port file's folder."""
    name = next(a for a in service._proc.args if "hydrogen-host-" in a)
    out = []
    for pid in (p for p in os.listdir("/proc") if p.isdigit()):
        try:
            args = Path("/proc", pid, "cmdline").read_bytes().decode().split("\0")
        except OSError:
            continue
        if name in args and "mpirun" not in args[0] and int(pid) != service._proc.pid:
            out.append(int(pid))
    return out


@pytest.mark.skipif(not os.path.isdir("/proc"), reason="needs /proc")
@pytest.mark.parametrize("busy", [False, True])
def test_terminate_ends_every_rank(host, busy):
    if busy:
        system = host.load_dict(hd.to_dict(SpecSlabPlant()))
        threading.Thread(target=lambda: _quiet(system.instantiate), daemon=True).start()
        time.sleep(0.5)
    assert len(_ranks(host)) >= 2
    host.terminate()
    t0 = time.monotonic()
    while _ranks(host):
        assert time.monotonic() - t0 < 10.0
        time.sleep(0.1)


def _quiet(call):
    try:
        call()
    except Exception:  # noqa: BLE001 - the host is gone
        pass
