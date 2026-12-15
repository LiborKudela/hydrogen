"""Threaded equation kernels (`hydrogen.parallel`): run time, instantiate
time and memory with one thread and with the automatic thread count.

Runs the water temperature front (``tests/data/water_front_system.json``,
``--segments`` pipe cells; tabulated water, numba) in a fresh process per
setting -- after one warm-up process, so both settings find the compiled
kernels on disk -- and checks that

* both settings take the same steps and reach the same state to Newton's
  accuracy;
* the automatic thread count runs faster than one thread (when the machine
  has more than one physical core);
* threads do not slow instantiate or raise peak memory (within a small
  margin): the threaded evaluation reuses the serial kernels, so nothing
  extra is compiled or kept.

    python benchmarks/scaling_threads.py [--segments 4000] [--stop 150]
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_PROJECT = _ROOT / "tests" / "data" / "water_front_system.json"

#: instantiate with threads may take this much longer (ratio, plus seconds)
INST_MARGIN = (1.10, 2.0)
#: peak memory with threads may be this much higher (ratio, plus MB)
RSS_MARGIN = (1.05, 30.0)


def _child(segments, stop, threads, state):
    """One run in this process; prints ``JSON{...}``."""
    from hydrogen import parallel
    parallel.set_threads(threads)
    from hydrogen.serialization import from_dict
    from hydrogen.service.host import _gather_modules
    data = json.loads(_PROJECT.read_text())
    spec = copy.deepcopy(data["spec"])
    spec["components"]["pipe"]["params"]["n_segments"] = segments
    so = data["sim_options"]
    sim = dict(so["simulate"])
    strategy = {"name": sim.pop("strategy"), "tol_local": sim.pop("tol_local"),
                "atol": sim.pop("atol")}
    if stop is not None:
        sim["stop_time"] = stop
    m = from_dict(spec)
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        m.instantiate(aditional_modules=_gather_modules(m), **so["instantiate"])
    t_inst = time.perf_counter() - t0
    out = {"threads": parallel.threads(), "n_v": int(m.n_v), "instantiate": t_inst}
    if state is not None:
        with contextlib.redirect_stdout(io.StringIO()):
            m.initialise(**so["initialise"])
            t0 = time.perf_counter()
            s = m.run(strategy=strategy, raise_on_no_convergence=False, **sim)
            out["run"] = time.perf_counter() - t0
        out["steps"] = int(s["steps"])
        np.save(state, np.asarray(m.values, dtype=float))
    out["peak_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print("JSON" + json.dumps(out), flush=True)


def _run(segments, stop, threads, state=None):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child",
           "--segments", str(segments), "--threads", str(threads)]
    if stop is not None:
        cmd += ["--stop", str(stop)]
    if state is not None:
        cmd += ["--state", str(state)]
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=3600)
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("JSON")), None)
    if p.returncode != 0 or line is None:
        raise RuntimeError(f"threads={threads} failed (exit {p.returncode}):\n"
                           + (p.stdout + p.stderr)[-3000:])
    return json.loads(line[4:])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", type=int, default=4000)
    ap.add_argument("--stop", type=float, default=None)
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--threads", default="1")
    ap.add_argument("--state", default=None)
    a = ap.parse_args(argv)
    if a.child:
        _child(a.segments, a.stop, a.threads, a.state)
        return
    from benchmarks._report import Report
    from hydrogen.parallel import physical_cores, resolve
    cores = physical_cores()
    auto = resolve("auto")
    with Report("scaling_threads", "Threaded equation kernels: time and memory",
                purpose="Run time, instantiate time and peak memory of the water "
                        "temperature front with one thread and with the automatic "
                        "thread count (physical cores), in one process each.",
                config={"segments": a.segments, "stop": a.stop, "cores": cores,
                        "auto_threads": auto}) as rep:
        _run(a.segments, a.stop, 1)              # warm-up: compiled kernels on disk
        rows = []
        with tempfile.TemporaryDirectory() as tmp:
            states = {}
            for t in ("1", "auto"):
                st = Path(tmp) / f"state_{t}.npy"
                d = _run(a.segments, a.stop, t, st)
                states[t] = np.load(st)
                rows.append({"setting": f"{t} ({d['threads']} threads)", **d})
                print(f"threads {t}: instantiate {d['instantiate']:.2f} s, "
                      f"run {d['run']:.2f} s, peak {d['peak_mb']:.0f} MB", flush=True)
        one, par = rows
        rep.table("One process per setting", rows, columns=[
            ("setting", "Threads", None), ("n_v", "Unknowns", None),
            ("steps", "Steps", None), ("instantiate", "Instantiate [s]", "{:.2f}"),
            ("run", "Run [s]", "{:.2f}"), ("peak_mb", "Peak RSS [MB]", "{:.0f}")])
        rep.metric(f"run-time speed-up, {par['threads']} threads over 1",
                   one["run"] / par["run"], "x", "{:.2f}")
        rep.metric("instantiate time ratio, threads over 1",
                   par["instantiate"] / one["instantiate"], "x", "{:.2f}")
        rep.metric("peak memory ratio, threads over 1",
                   par["peak_mb"] / one["peak_mb"], "x", "{:.3f}")
        # not bit for bit: large systems use another elimination order with
        # more than one thread (`hydrogen.partitioned_lu`)
        x, y = states["1"], states["auto"]
        diff = float(np.max(np.abs(x - y) / np.maximum(np.abs(x), 1.0)))
        ok = rep.check("same steps, and the same state to Newton's accuracy",
                       one["steps"] == par["steps"] and diff < 1e-6,
                       f"steps {one['steps']} / {par['steps']}, largest difference {diff:.1e}")
        if par["threads"] > 1:
            ok &= rep.check("threads run faster than one thread", par["run"] < one["run"],
                            f"{one['run']:.2f} s -> {par['run']:.2f} s")
        else:
            rep.text("One physical core: the speed-up check is skipped.")
        ok &= rep.check("instantiate not slowed by threads",
                        par["instantiate"] <= INST_MARGIN[0] * one["instantiate"]
                        + INST_MARGIN[1],
                        f"{one['instantiate']:.2f} s -> {par['instantiate']:.2f} s")
        ok &= rep.check("peak memory not raised by threads",
                        par["peak_mb"] <= RSS_MARGIN[0] * one["peak_mb"] + RSS_MARGIN[1],
                        f"{one['peak_mb']:.0f} MB -> {par['peak_mb']:.0f} MB")
        assert ok, "threaded kernel check failed (see the report)"


if __name__ == "__main__":
    main()
