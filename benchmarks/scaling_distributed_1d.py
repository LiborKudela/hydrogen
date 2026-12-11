"""MPI scaling of the distributed 1-D time step (`Model.distribute`).

Runs `bench_distributed_1d.py` on the water temperature front
(``tests/data/water_front_system.json``, scaled to ``--segments`` cells)
serially and on each rank count of ``--ranks`` with each linear solver of
``--solvers`` (Schur substructuring, rank-0 LU), one thread per rank, and
checks that

* every run takes the same steps and reaches the same state as the serial
  run, and
* for each solver, the fastest multi-rank run is faster than the serial one.

The second check guards the split against falling behind serial
improvements: a faster serial path (fused kernels, the LU refactorisation)
once made every rank count slower than one process, unnoticed, because the
distributed solver kept its own factorisation.

    python benchmarks/scaling_distributed_1d.py [--segments 4000] [--ranks 2 4]
        [--solvers schur root]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_PROJECT = _ROOT / "tests" / "data" / "water_front_system.json"
_BENCH = _ROOT / "benchmarks" / "bench_distributed_1d.py"


def _mpirun():
    local = Path(sys.executable).with_name("mpirun")
    return str(local) if local.exists() else shutil.which("mpirun")


def _run(ranks, segments, stop, solver, state):
    cmd = [sys.executable, str(_BENCH), str(_PROJECT), "--segments", str(segments),
           "--solver", solver, "--save-state", str(state)]
    if stop is not None:
        cmd += ["--stop", str(stop)]
    if ranks > 1:
        cmd = [_mpirun(), "-n", str(ranks)] + cmd
    env = dict(os.environ, OMP_NUM_THREADS="1", HYDROGEN_THREADS="1", PYTHONUNBUFFERED="1")
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=3600)
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("JSON")), None)
    if p.returncode != 0 or line is None:
        raise RuntimeError(f"{ranks} ranks failed (exit {p.returncode}):\n"
                           + (p.stdout + p.stderr)[-3000:])
    return json.loads(line[4:])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", type=int, default=4000)
    ap.add_argument("--stop", type=float, default=None)
    ap.add_argument("--ranks", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--solvers", nargs="+", default=["schur", "root"])
    a = ap.parse_args(argv)
    from benchmarks._report import Report
    from hydrogen.parallel import physical_cores
    cores = physical_cores()
    ranks = [r for r in a.ranks if 1 < r <= cores]
    with Report("scaling_distributed_1d", "Distributed 1-D step: MPI scaling",
                purpose="Run time of the water temperature front on one process "
                        "and split over MPI ranks (one thread per rank), and "
                        "whether splitting pays off.",
                config={"segments": a.segments, "stop": a.stop, "ranks": ranks,
                        "solvers": a.solvers, "cores": cores}) as rep:
        if _mpirun() is None or not ranks:
            rep.skip("mpirun not available" if _mpirun() is None
                     else f"{cores} physical cores: no rank count of {a.ranks} fits")
            return
        rows = []
        with tempfile.TemporaryDirectory() as tmp:
            states = {}
            runs = [(1, "serial")] + [(r, sv) for sv in a.solvers for r in ranks]
            for r, sv in runs:
                st = Path(tmp) / f"state_{sv}_{r}.npy"
                d = _run(r, a.segments, a.stop, "schur" if sv == "serial" else sv, st)
                states[(r, sv)] = np.load(st)
                rows.append({"case": f"{sv} {r}", "solver": sv, "ranks": r, "n_v": d["n_v"],
                             "steps": d["steps"], "iters": d.get("iterations"),
                             "run": d["t_run"], "eval": d.get("t_eval"),
                             "factor": d.get("t_factor") or None, "solve": d.get("t_solve"),
                             "comm": (d.get("t_gather", 0) + d.get("t_halo", 0)
                                      + d.get("t_reduce", 0) + d.get("t_sync", 0)) if r > 1 else None})
                print(f"{sv}, {r} rank(s): run {d['t_run']:.2f} s, {d['steps']} steps", flush=True)
        rep.table("Run time per solver and rank count (rank 0's share of the work)", rows, columns=[
            ("case", "Solver / ranks", None), ("n_v", "Unknowns", None), ("steps", "Steps", None),
            ("iters", "Newton iterations", None), ("run", "Run [s]", "{:.2f}"),
            ("eval", "Evaluation [s]", "{:.2f}"), ("factor", "Factorisation [s]", "{:.2f}"),
            ("solve", "Solve [s]", "{:.2f}"), ("comm", "Communication [s]", "{:.2f}")])
        serial = rows[0]["run"]
        ref = states[(1, "serial")]
        scale = float(np.abs(ref).max()) or 1.0
        dev = max(float(np.abs(x - ref).max()) / scale for x in states.values())
        same_steps = all(row["steps"] == rows[0]["steps"] for row in rows)
        ok = rep.check("every run takes the serial steps and reaches its state",
                       same_steps and dev <= 1e-9,
                       f"steps {sorted({row['steps'] for row in rows})}, "
                       f"max |x - x_serial| / max |x| = {dev:.1e}")
        for sv in a.solvers:
            best = min((row for row in rows if row["solver"] == sv), key=lambda row: row["run"])
            rep.metric(f"speed-up of the best {sv} split ({best['ranks']} ranks) over serial",
                       serial / best["run"], "x", "{:.2f}")
            ok &= rep.check(f"the best {sv} split is faster than serial", best["run"] < serial,
                            f"serial {serial:.2f} s, {best['ranks']} ranks {best['run']:.2f} s")
        assert ok, "distributed 1-D scaling check failed (see the report)"


if __name__ == "__main__":
    main()
