"""Benchmark passes: user-perspective timings kept apart from profiling.

Every configuration of a benchmark runs in its own fresh process, in one of
three *passes*:

* ``timing``  -- nothing instrumented: no tracemalloc, no PETSc event log, no
  profiler.  Warm caches (the steady state a user sees after the first run).
  Repeated (``--repeats``, default 3); the table shows the median, the
  history keeps median and min.
* ``cold``    -- like ``timing`` but with empty cache directories for that
  one run (lambda / medium-table cache, FEniCS form-compiler cache, cached
  meshes): the first-run experience.  Once per configuration.
* ``profile`` -- the same configuration once more with the instruments on:
  tracemalloc (Python heap), PETSc event log, peak RSS, and optionally
  ``cProfile`` (``--cprofile``).  Its numbers are reported in separate
  columns and never mixed into the timings.

A benchmark script uses it in two halves:

* the **child** (one configuration, one pass) wraps its work in
  ``with child() as b:`` and records phases with ``b.phase("instantiate")``
  and values with ``b.put(name, value)``; profile-only instruments switch on
  automatically, so the timed code is identical in every pass;
* the **parent** calls `run_passes(...)` once per configuration with the
  command line of its child, and gets back one aggregated row per pass, also
  appended to a ``.jsonl`` history with the machine / commit / cache state.

Environment knobs read by children: ``HYDROGEN_BENCH_PASS`` (set by the
parent), ``HYDROGEN_BENCH_MESH_DIR`` (mesh cache root, redirected in cold
runs) -- plus the usual ``HYDROGEN_LAMBDA_CACHE`` and ``XDG_CACHE_HOME``.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PASSES = ("timing", "cold", "profile")
_TAG = "BENCHJSON "


# ---------------------------------------------------------------------------
# child side
# ---------------------------------------------------------------------------
def current_pass() -> str:
    p = os.environ.get("HYDROGEN_BENCH_PASS", "timing")
    return p if p in PASSES else "timing"


def mesh_dir(default: Path) -> Path:
    """Mesh cache root (redirected to an empty directory in cold runs)."""
    return Path(os.environ.get("HYDROGEN_BENCH_MESH_DIR", default))


class _Child:
    def __init__(self, mpi_comm=None):
        self.pass_ = current_pass()
        self.comm = mpi_comm
        self.values: dict = {}
        self.phases: dict = {}
        self._tm = None
        self._cprof = None

    # -- recording --------------------------------------------------------
    @contextlib.contextmanager
    def phase(self, name):
        """Wall time of a block (barrier first under MPI, so it is the job's)."""
        if self.comm is not None:
            self.comm.Barrier()
        t0 = time.perf_counter()
        yield
        if self.comm is not None:
            self.comm.Barrier()
        self.phases[name] = self.phases.get(name, 0.0) + time.perf_counter() - t0

    def put(self, name, value):
        self.values[name] = value

    @property
    def profiling(self) -> bool:
        return self.pass_ == "profile"

    # -- instruments (profile pass only) ------------------------------------
    def _start(self):
        if not self.profiling:
            return
        import tracemalloc
        tracemalloc.start()
        self._tm = tracemalloc
        try:
            from petsc4py import PETSc
            PETSc.Log.begin()
        except Exception:  # noqa: BLE001 -- PETSc is optional
            pass
        if os.environ.get("HYDROGEN_BENCH_CPROFILE"):
            import cProfile
            self._cprof = cProfile.Profile()
            self._cprof.enable()

    def _stop(self):
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        if self.comm is not None:
            from mpi4py import MPI
            self.values["peak_rss_mb"] = self.comm.allreduce(rss, op=MPI.MAX)
            self.values["peak_rss_total_mb"] = self.comm.allreduce(rss, op=MPI.SUM)
            from hydrogen.memstat import memory_mb
            pss = memory_mb()["pss"]
            self.values["pss_mb"] = self.comm.allreduce(pss, op=MPI.MAX)
            self.values["pss_total_mb"] = self.comm.allreduce(pss, op=MPI.SUM)
        else:
            self.values["peak_rss_mb"] = rss
            from hydrogen.memstat import memory_mb
            self.values["pss_mb"] = memory_mb()["pss"]
        if self._tm is not None:
            _cur, peak = self._tm.get_traced_memory()
            self._tm.stop()
            self.values["py_heap_peak_mb"] = peak / 2**20
        if self._cprof is not None:
            self._cprof.disable()
            out = Path(os.environ["HYDROGEN_BENCH_CPROFILE"])
            out.parent.mkdir(parents=True, exist_ok=True)
            self._cprof.dump_stats(str(out))
            self.values["cprofile"] = str(out)

    def emit(self):
        if self.comm is not None and self.comm.rank != 0:
            return
        row = dict(self.values)
        row.update({f"t_{k}": v for k, v in self.phases.items()})
        row["pass"] = self.pass_
        print(_TAG + json.dumps(row, default=float), flush=True)


@contextlib.contextmanager
def child(mpi_comm=None):
    """Child-side context: instruments on only in the profile pass; prints the
    result line for the parent on exit."""
    c = _Child(mpi_comm)
    c._start()
    try:
        yield c
    finally:
        c._stop()
    c.emit()


# ---------------------------------------------------------------------------
# parent side
# ---------------------------------------------------------------------------
def _sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10,
                              cwd=ROOT).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def machine_info() -> dict:
    """Commit, CPU, power setting and threads -- so history rows compare like
    with like.  No host names or user data."""
    cpu = ""
    try:
        for ln in open("/proc/cpuinfo"):
            if ln.startswith("model name"):
                cpu = ln.split(":", 1)[1].strip()
                break
    except OSError:
        cpu = platform.processor()
    gov = ""
    try:
        gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        pass
    return {
        "commit": _sh(["git", "rev-parse", "--short", "HEAD"]),
        "dirty": bool(_sh(["git", "status", "--porcelain", "--untracked-files=no"])),
        "cpu": cpu, "n_cpu": os.cpu_count(), "governor": gov,
        "power_profile": _sh(["powerprofilesctl", "get"]),
        "omp_threads": os.environ.get("OMP_NUM_THREADS", ""),
        "python": platform.python_version(),
    }


def _run_child(cmd, pass_, env_extra, timeout):
    env = dict(os.environ, HYDROGEN_BENCH_PASS=pass_, **env_extra)
    env.setdefault("OMP_NUM_THREADS", "1")
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                         timeout=timeout)
    rows = [ln[len(_TAG):] for ln in res.stdout.splitlines() if ln.startswith(_TAG)]
    if res.returncode != 0 or not rows:
        tail = (res.stdout + res.stderr)[-2000:]
        raise RuntimeError(f"benchmark child failed ({pass_}): {' '.join(cmd)}\n{tail}")
    return json.loads(rows[-1])


def _aggregate(rows):
    """Median of every numeric field over repeats (min kept as ``<k>_min``)."""
    out = dict(rows[0])
    for k, v in rows[0].items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and k.startswith("t_"):
            vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
            out[k] = statistics.median(vals)
            out[k + "_min"] = min(vals)
    out["repeats"] = len(rows)
    return out


def run_passes(cmd, *, config: dict, passes=("timing", "profile"), repeats=3,
               history: Path | None = None, timeout=3600, cprofile_dir=None):
    """Run one configuration's child ``cmd`` (a list) in every pass.

    Returns ``{pass: row}``; rows also go to ``history`` (jsonl) with the
    configuration, the machine info and the cache state."""
    info = machine_info()
    results = {}
    for p in passes:
        if p == "timing":
            rows = [_run_child(cmd, p, {}, timeout) for _ in range(max(1, repeats))]
            row = _aggregate(rows)
        elif p == "cold":
            with tempfile.TemporaryDirectory(prefix="hbench_cold_") as d:
                env = {"HYDROGEN_LAMBDA_CACHE": str(Path(d) / "lambda"),
                       "XDG_CACHE_HOME": str(Path(d) / "xdg"),
                       "HYDROGEN_BENCH_MESH_DIR": str(Path(d) / "meshes")}
                row = _run_child(cmd, p, env, timeout)
        else:
            env = {}
            if cprofile_dir is not None:
                tag = "_".join(f"{k}{v}" for k, v in config.items())
                env["HYDROGEN_BENCH_CPROFILE"] = str(Path(cprofile_dir) / f"{tag}.prof")
            row = _run_child(cmd, p, env, timeout)
        row = {**config, **row, "cache": "cold" if p == "cold" else "warm",
               "time": time.strftime("%Y-%m-%d %H:%M:%S"), **info}
        results[p] = row
        if history is not None:
            history.parent.mkdir(parents=True, exist_ok=True)
            with history.open("a") as f:
                f.write(json.dumps(row, default=float) + "\n")
    return results


def add_pass_args(ap):
    """Common CLI flags for benchmark parents."""
    ap.add_argument("--repeats", type=int, default=3,
                    help="timing-pass repetitions per configuration (median reported)")
    ap.add_argument("--no-profile", action="store_true",
                    help="skip the instrumented profile pass")
    ap.add_argument("--cold", action="store_true",
                    help="add a cold-cache pass (first-run experience)")
    ap.add_argument("--cprofile", action="store_true",
                    help="also run cProfile in the profile pass (stats under local_results)")
    return ap


def passes_from(args):
    ps = ["timing"]
    if getattr(args, "cold", False):
        ps.append("cold")
    if not getattr(args, "no_profile", False):
        ps.append("profile")
    return tuple(ps)


def python_cmd(script, *args, ranks=1):
    """Child command line for ``script`` (run with the current interpreter,
    under mpirun when ``ranks > 1``)."""
    cmd = [sys.executable, str(script), *map(str, args)]
    if ranks > 1:
        import shutil
        mpirun = shutil.which("mpirun") or str(Path(sys.executable).with_name("mpirun"))
        cmd = [mpirun, "-n", str(ranks)] + cmd
    return cmd
