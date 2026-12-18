"""``stop`` ends what the host does at the next solver iteration, whatever the
phase, and the model can be used afterwards; a host without a client ends."""
import os
import threading
import time

import numpy as np
import pytest

import hydrogen as hd
from hydrogen import interrupt
from hydrogen.service.client import HostConnectionError, HostError

SPEC = {
    "hydrogen_version": "0.1.0", "schema_version": 1,
    "components": {
        "src": {"type": "hydrogen.control.Constant", "params": {"k": 2.0}},
        "lag": {"type": "hydrogen.control.FirstOrder", "params": {"T": 1.0}}},
    "connections": [{"from": "src.y", "to": "lag.u"}]}
#: a solve that never ends: no step is ever small enough (and the round-off
#: level, which would be accepted, is switched off)
ENDLESS = {"tol": -1.0, "max_iter": 10 ** 9}
ENV = dict(os.environ, HYDROGEN_NEWTON_FLOOR="0")


@pytest.fixture
def system():
    service = hd.start_host(env=ENV)
    try:
        system = service.load_dict(SPEC)
        system.instantiate(numba=False)
        yield system
    finally:
        service.terminate()


def _in_background(fn, **kw):
    out = {}

    def go():
        try:
            out["result"] = fn(**kw)
        except Exception as exc:  # noqa: BLE001
            out["error"] = exc
    out["thread"] = threading.Thread(target=go, daemon=True)
    out["thread"].start()
    time.sleep(0.5)
    return out


def _stop(system, limit=2.0):
    t0 = time.monotonic()
    system.stop()
    assert time.monotonic() - t0 < limit


def _wait_phase(system, *phases, timeout=20.0):
    t0 = time.monotonic()
    while (phase := system.status()["phase"]) not in phases:
        assert time.monotonic() - t0 < timeout, phase
        time.sleep(0.02)


def test_stop_during_initialise(system):
    call = _in_background(system.initialise, **ENDLESS)
    assert call["thread"].is_alive()
    _stop(system)
    call["thread"].join(5.0)
    assert isinstance(call["error"], HostError) and call["error"].kind == "Interrupted"
    status = system.status()
    assert status["phase"] == "instantiated" and not status["continuable"]
    system.initialise()                      # the model is still good
    assert system.run(stop_time=1.0, strategy="tr_bdf2", dt_start=0.1,
                      stream=False)["phase"] == "finished"


def test_stop_within_a_step_takes_it_back(system):
    system.initialise()
    kw = {"strategy": "tr_bdf2", "dt": 0.1}
    system.run(stop_time=0.5, stream=False, adaptive={"dt_max": 0.1}, **kw)
    before = system.status()["t"], system.get_state()
    system.run(stop_time=1.0, adaptive={"dt_max": 0.1, **ENDLESS}, **kw)
    time.sleep(0.5)
    _stop(system)
    _wait_phase(system, "stopped")
    status = system.status()
    assert status["t"] == before[0] and status["continuable"]
    assert system.get_state() == before[1]


@pytest.mark.parametrize("strategy", ["tr_bdf2", "kencarp4", "richardson",
                                      "predictor_corrector", "fixed"])
def test_every_strategy_goes_on_after_an_interrupted_step(strategy):
    def model():
        m = hd.from_dict(SPEC)
        m.instantiate(numba=False)
        m.initialise()
        return m

    def run(m, until):
        kw = {} if strategy == "fixed" else {"dt_max": 0.1, "dt_start": 0.1}
        gen = m.iter_run(stop_time=until, strategy=strategy, dt=0.1, **kw)
        while m.get_t_value() < until - 1e-9:
            next(gen)
    plain, stopped = model(), model()
    run(plain, 0.5)
    run(stopped, 0.5)
    for after in range(4):                   # at the 1st, 2nd ... iteration
        t, x = stopped.get_t_value(), np.array(stopped.get_vars_values())
        checks = iter(range(after + 1))
        asked = lambda: next(checks, None) is None  # noqa: E731, B023
        with interrupt.allowed(asked), pytest.raises(interrupt.Interrupted):
            run(stopped, 5.0)
        if after == 0:
            assert stopped.get_t_value() == t
            np.testing.assert_array_equal(stopped.get_vars_values(), x)
        assert stopped.get_t_value() == stopped.record["time"][-1]
    run(plain, 2.0)
    run(stopped, 2.0)
    assert stopped.series("lag.y")[-1] == pytest.approx(plain.series("lag.y")[-1], rel=1e-4)


def test_stop_wakes_a_slow_and_a_paused_run(system):
    system.initialise()
    system.run(dt=0.1, steps=100, delay=30.0)
    time.sleep(0.3)
    _stop(system)
    _wait_phase(system, "stopped", timeout=3.0)
    system.run(dt=0.1, steps=100, delay=0.05)
    system.pause()
    _wait_phase(system, "paused")
    _stop(system)
    _wait_phase(system, "stopped", timeout=3.0)


def test_close_frees_a_busy_model():
    with hd.start_host(env=ENV) as service:
        system = service.load_dict(SPEC)
        system.instantiate(numba=False)
        call = _in_background(system.initialise, **ENDLESS)
        system.close(timeout=5.0)
        call["thread"].join(5.0)
        assert call["error"].kind == "Interrupted"
        assert service.list_systems() == []


def test_shutdown_and_a_lost_client_end_a_busy_host():
    for leave in ("shutdown", "lost"):
        service = hd.start_host(env=ENV)
        system = service.load_dict(SPEC)
        system.instantiate(numba=False)
        _in_background(system.initialise, **ENDLESS)
        t0 = time.monotonic()
        if leave == "shutdown":
            service.shutdown()
        else:
            service._conn.close()
            service._proc.wait(timeout=15.0)
        assert service._proc.poll() is not None and time.monotonic() - t0 < 15.0


def test_a_start_can_be_given_up():
    cancel = threading.Event()
    threading.Timer(0.1, cancel.set).start()
    t0 = time.monotonic()
    with pytest.raises(HostConnectionError, match="cancelled"):
        hd.start_host(cancel=cancel)
    assert time.monotonic() - t0 < 5.0
