"""Run wall time and status cadence.

* The UI session counts wall time only while the run advances: not while it
  is paused, and not after it ended (time spent in the settings, say).
* The host emits run status on a real-time cadence (``status_interval``) and
  reports a ``done`` elapsed without the paused time."""

from __future__ import annotations

import time
from pathlib import Path

import hydrogen
from hydrogen.ui.session import SimulationSession

_SPEC = (
    Path(__file__).resolve().parent.parent
    / "tutorials" / "host_client" / "signal_dynamics.json"
).read_text()


def test_session_wall_time_counts_only_running():
    s = SimulationSession()
    assert s.run_wall_time is None
    s._reset_run_wall()
    s._run_wall_t0 = time.monotonic()
    s._run_phase = "running"
    time.sleep(0.2)
    s._run_phase = "paused"
    w_paused = s.run_wall_time
    assert 0.15 < w_paused < 0.5
    time.sleep(0.2)                           # paused: not counted
    assert s.run_wall_time == w_paused
    s._run_phase = "running"
    time.sleep(0.1)
    # the host's final elapsed (pauses excluded) is the exact total
    s._capture_run_stats({"elapsed": 0.31})
    s._run_phase = "finished"
    assert s.run_wall_time == 0.31
    # after the run: a settings push (status event, no elapsed) adds nothing
    time.sleep(0.15)
    s._capture_run_stats({"step": 10, "t": 1.0})
    s._run_phase = "finished"
    assert s.run_wall_time == 0.31
    # continue: carries on from the total, the continuation's elapsed adds
    s._run_wall_base = s.run_wall_time
    s._run_phase = "running"
    time.sleep(0.05)
    s._capture_run_stats({"elapsed": 0.05})
    s._run_phase = "finished"
    assert abs(s.run_wall_time - 0.36) < 1e-12


def test_host_status_every_second_of_wall_clock_and_elapsed_without_pause():
    service = hydrogen.start_host(workers=1)
    try:
        system = service.load_json(_SPEC)
        system.instantiate(max_remove_trival_passes=2)
        system.poll_events()
        system.initialise(n=1)
        # ~0.01 s per step for 150 steps (~1.5 s of running), status every 0.5 s
        system.run(dt=0.02, steps=150, stream=True, delay=0.01, status_interval=0.5)
        events: list[dict] = []
        t_start = time.monotonic()
        time.sleep(0.5)
        system.pause()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            evs = system.poll_events()
            events.extend(evs)
            if any(e.get("type") == "status" and e.get("phase") == "paused" for e in evs):
                break
            time.sleep(0.02)
        time.sleep(1.0)                       # paused: must not count
        system.resume()
        done = None
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and done is None:
            for e in system.poll_events():
                events.append(e)
                if e.get("type") == "done":
                    done = e
            time.sleep(0.02)
        total = time.monotonic() - t_start
        assert done is not None and done.get("step") == 150
        progress = [e for e in events
                    if e.get("type") == "status" and e.get("phase") == "running"]
        # time-based: a handful of status events, not one per step
        assert 1 <= len(progress) <= 8, len(progress)
        assert done["elapsed"] < total - 0.8
    finally:
        service.shutdown()
