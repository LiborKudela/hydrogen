"""Run a saved editor project (``*.json`` from the UI) serially or with its
Newton step split over MPI ranks (`Model.distribute`), using the project's own
instantiate / initialise / simulate settings.

    [mpirun -n P] python -m benchmarks.bench_distributed_1d [PROJECT.json]
        [--segments N] [--stop T] [--solver schur|root] [--profile FILE]

``PROJECT.json`` is an editor project (``canvas``) or a saved system with
``spec`` + ``sim_options``; without it the committed
``tests/data/valve_fill_system.json`` runs (the benchmark smoke test).
``--segments N`` sets ``n_segments`` of every pipe to ``N`` and scales its
length with it (same cell size), so one project gives any problem size.
Rank 0 prints one ``JSON{...}`` line: sizes, timings, and the distributed
step's statistics (evaluation, solve, communication, set-up).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import hydrogen as hd  # noqa: E402
from hydrogen.serialization import SCHEMA_VERSION  # noqa: E402
from hydrogen.service.host import _gather_modules  # noqa: E402

_PIPES = ("hydrogen.thermofluid.Pipe",)
_DEFAULT_PROJECT = _ROOT / "tests" / "data" / "valve_fill_system.json"


def _scale_pipe(params: dict, segments: int | None) -> dict:
    """``n_segments`` -> ``segments``, length scaled with it (same cell)."""
    if not segments:
        return params
    params = dict(params)
    n_old = int(params.get("n_segments", 1))
    if "L" in params:
        params["L"] = float(params["L"]) * segments / n_old
    params["n_segments"] = int(segments)
    return params


def project_spec(project: dict, segments: int | None = None) -> dict:
    """System spec of an editor project (as `MainWindow._build_system`), or
    the ``spec`` of a saved system."""
    if "spec" in project:
        spec = copy.deepcopy(project["spec"])
        for comp in spec["components"].values():
            if comp.get("type") in _PIPES:
                comp["params"] = _scale_pipe(comp.get("params") or {}, segments)
        return spec
    components, media = {}, {}
    table = project.get("media") or {}
    for node in project["canvas"]["nodes"]:
        spec = hd.component_spec(node["type"])
        template = dict(spec["template"])
        params = dict(node.get("params") or template.get("params") or {})
        if node["type"] in _PIPES:
            params = _scale_pipe(params, segments)
        template["params"] = params
        if spec["needs_medium"]:
            key = node.get("medium") or "Hydrogen"
            template["medium"] = key
            media[key] = dict(table.get(key) or {"fluid": key})
        components[node["comp_id"]] = template
    return {"hydrogen_version": hd.__version__,
            "schema_version": SCHEMA_VERSION,
            "media": media, "components": components,
            "connections": list(project["canvas"]["connections"])}


def _mem_report(comm, out, tag):
    """Memory of rank 0, the largest of the other ranks, and the node totals
    after ``tag``: ``rss`` counts shared pages in every rank, ``pss`` splits
    them (``pss_*_total`` is the real use of all ranks together)."""
    import gc
    from hydrogen.memstat import memory_mb
    gc.collect()
    mem = comm.allgather(memory_mb())
    out[f"rss_{tag}_rank0"] = mem[0]["rss"]
    out[f"peak_{tag}_rank0"] = mem[0]["peak"]
    out[f"pss_{tag}_rank0"] = mem[0]["pss"]
    if len(mem) > 1:
        out[f"rss_{tag}_others"] = max(m["rss"] for m in mem[1:])
        out[f"peak_{tag}_others"] = max(m["peak"] for m in mem[1:])
        out[f"pss_{tag}_others"] = max(m["pss"] for m in mem[1:])
    out[f"pss_{tag}_total"] = sum(m["pss"] for m in mem)


def _table_mb(model):
    """Size of the extendable property tables after the run (the arrays a
    numba template reads: grid axes and bicubic coefficients)."""
    tot = 0
    for med in model._extendable_media():
        for prop in getattr(med, "_numba_props", None) or ("rho", "T", "mu", "k", "s"):
            try:
                tab = med.numba_table(prop)
            except Exception:                    # noqa: BLE001 - report only
                tab = None
            if tab is not None:
                tot += sum(int(getattr(x, "nbytes", 0)) for x in tab)
    return tot / 2**20


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("project", nargs="?", default=str(_DEFAULT_PROJECT))
    ap.add_argument("--segments", type=int, default=None)
    ap.add_argument("--stop", type=float, default=None)
    ap.add_argument("--solver", default="schur")
    ap.add_argument("--save-state", default=None,
                    help="rank 0 writes the final value vector (.npy) here")
    ap.add_argument("--profile", default=None,
                    help="cProfile of the run on rank 0, written to this file")
    a = ap.parse_args(argv)
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    with open(a.project) as fh:
        project = json.load(fh)
    opts = project.get("sim_options") or {}
    inst = dict(opts.get("instantiate") or {})
    init = dict(opts.get("initialise") or {})
    sim = dict(opts.get("simulate") or {})
    if a.stop is not None:
        sim["stop_time"] = a.stop
    strategy = sim.pop("strategy", "tr_bdf2")
    sname = strategy if isinstance(strategy, str) else strategy.get("name")
    strat = {"name": sname}
    for k in ("tol_local", "atol"):
        if k in sim:
            strat[k] = sim.pop(k)
    run_kw = {k: sim[k] for k in ("stop_time", "dt_start", "dt_min", "dt_max", "grow",
                                  "shrink", "max_retries", "relaxation", "tol",
                                  "max_iter", "line_search") if k in sim}
    out = {"project": a.project, "P": comm.size, "segments": a.segments}
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # rank 0 instantiates; the other ranks get a tree-less runtime
        # (`HYDROGEN_LEAN_RANKS=0`: a full model built on every rank)
        from hydrogen.runtime import instantiate_distributed
        m = instantiate_distributed(project_spec(project, a.segments), comm, **inst)
        out["t_instantiate"] = comm.allreduce(time.perf_counter() - t0, op=MPI.MAX)
        _mem_report(comm, out, "instantiate")
        # split before initialise (the MPI host's order): the other ranks
        # hold only their own rows' part of the plan
        t1 = time.perf_counter()
        d = m.distribute(comm, solver=a.solver) if comm.size > 1 else None
        out["t_distribute"] = time.perf_counter() - t1
        _mem_report(comm, out, "distribute")
        t1 = time.perf_counter()
        m.initialise(**init)
        out["t_initialise"] = time.perf_counter() - t1
        _mem_report(comm, out, "initialise")
        prof = None
        if a.profile and comm.rank == 0:
            import cProfile
            prof = cProfile.Profile()
            prof.enable()
        t2 = time.perf_counter()
        s = m.run(strategy=strat, raise_on_no_convergence=False, **run_kw)
        out["t_run"] = time.perf_counter() - t2
        if prof is not None:
            prof.disable()
            prof.dump_stats(a.profile)
    _mem_report(comm, out, "run")
    out["media_tables_mb"] = _table_mb(m)
    out.update(n_v=int(m.n_v), steps=s["steps"], stop=s["stop_reason"],
               t_end=float(m.get_t_value()))
    if d is not None:
        out.update({k: v for k, v in d.stats.items() if isinstance(v, (int, float))})
    if comm.rank == 0 and a.save_state:
        np.save(a.save_state, np.asarray(m.values, dtype=float))
    if comm.rank == 0:
        print("JSON" + json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                   for k, v in out.items()}), flush=True)


if __name__ == "__main__":
    main()
