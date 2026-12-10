"""Driver for tests/test_distributed_1d.py: the small temperature-front pipe
(70 kg/s of water, inlet step of 20 K at t = 1 s) run serially or split over
the MPI ranks with `Model.distribute`.  Prints one ``JSON{...}`` line (rank 0)
with the outlet temperature trajectory per configuration."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import warnings

import numpy as np

import hydrogen as hd

from tests.test_jacobian_reuse import _LAYER

N = 30


def _model(comm=None):
    """With ``comm`` rank 0 instantiates and the other ranks take its
    result (`Model.instantiate(comm=)`)."""
    m = hd.from_dict(spec())
    m.instantiate(aditional_modules=m["pipe"].medium.modules, comm=comm)
    return m


def spec():
    W = "Water"
    spec = {"schema_version": 2,
            "media": {W: {"fluid": "Water", "disable_warnings": True,
                          "backend": "BICUBIC&HEOS"}},
            "components": {
                "step": {"type": "hydrogen.control.Step",
                         "params": {"height": 20.0, "start_time": 1.0, "offset": 293.15}},
                "src": {"type": "hydrogen.thermofluid.TemperatureInlet", "medium": W,
                        "params": {"m_flow": 70.0, "p_init": 101325.0, "T_init": 293.15}},
                "pipe": {"type": "hydrogen.thermofluid.Pipe", "medium": W,
                         "params": {"D": 0.3, "L": 30.0, "epsilon": 1e-6,
                                    "z_in": 0.0, "z_out": 0.0, "n_segments": N,
                                    "layers": _LAYER, "outer_thermal": "adiabatic",
                                    "dynamic": "advective", "advection_scheme": "U2D1"}},
                "out": {"type": "hydrogen.thermofluid.PressureOutlet", "medium": W,
                        "params": {"p_ambient": 101325.0, "T_ambient": 293.15}}},
            "connections": [{"from": "step.y", "to": "src.T_set"},
                            {"from": "src.outlet", "to": "pipe.inlet"},
                            {"from": "pipe.outlet", "to": "out.inlet"}]}
    return spec


def _tree_count():
    """Component-tree models and SymPy symbols alive in this process."""
    import gc
    import sympy as sp
    from hydrogen.runtime import ModelRuntime
    gc.collect()
    objs = gc.get_objects()
    return (sum(1 for o in objs if isinstance(o, hd.Model)
                and not isinstance(o, ModelRuntime)),
            sum(1 for o in objs if isinstance(o, sp.Symbol)))


def run(jacobian, solver, comm, early=False, lean=False, param_at=None):
    """``early``: distribute before `initialise` (the MPI host's order), so
    the steady initialisation already runs split, from the uniform-pressure
    guess.  ``lean``: `instantiate_distributed` (tree-less other ranks;
    with ``early`` they hold only their own rows' part of the plan).
    ``param_at``: lower the inlet flow to 50 kg/s after that many steps
    (a live parameter change, by slot on the tree-less ranks)."""
    from hydrogen.runtime import ModelRuntime, instantiate_distributed, param_slots
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if lean:
            m = instantiate_distributed(spec(), comm, own_rows=early)
        else:
            m = _model(comm)
        d = None
        if early and comm is not None:
            d = m.distribute(comm, solver=solver)
        m.initialise()
        if not early and comm is not None:
            d = m.distribute(comm, solver=solver)
        kw = dict(strategy={"name": "tr_bdf2", "tol_local": 1e-3, "atol": 1.0},
                  stop_time=10.0, dt_start=0.1, dt_max=5.0, grow=3.0,
                  raise_on_no_convergence=False, jacobian=jacobian)
        if param_at is None:
            s = m.run(**kw)
        else:
            kw.pop("raise_on_no_convergence")
            n = 0
            for _ in m.iter_run(**kw):          # the caller owns the stop check
                n += 1
                if m.get_t_value() >= kw["stop_time"] - 1e-12:
                    break
                if n == param_at:
                    change = {"src.m_flow": 50.0}
                    if isinstance(m, ModelRuntime):
                        m.set_param_slots(comm.bcast(None, root=0))
                    else:
                        if comm is not None:
                            comm.bcast(param_slots(m, change), root=0)
                        m["src"]["m_flow"].set_value(50.0)
            s = {"steps": n, "stop_reason": "stop_time"}
    rows = comm.allgather(int(d.stats["rows_local"])) if d is not None else None
    if comm is not None and lean:
        kinds = comm.gather((type(m).__name__, *_tree_count(),
                             getattr(m, "_jac_sparse_rows", None) is None), root=0)
    if isinstance(m, ModelRuntime):
        return None
    names = list(m.record["vars_names"])
    i = next(k for k, n in enumerate(names) if n.endswith(f"pipe.T_{N}"))
    T = np.asarray(m.record["state"])[:, i]
    out = {"steps": s["steps"], "stop": s["stop_reason"], "T": T.tolist(),
           "rows": None, "stats": None}
    if d is not None:
        out["stats"] = {k: v for k, v in d.stats.items() if isinstance(v, (int, float))}
        out["stats"].setdefault("fallbacks", 0)
        out["rows"] = rows
    if comm is not None and lean:
        out["kinds"] = kinds
    return out


def run_tree(solver, comm):
    """Pipe tree (`tutorials/pipe_tree.py`, depth 5, compressible pipes,
    tabulated air with numba templates) over 5 s (adaptive TR-BDF2): flow
    unknowns referenced from a whole subtree make dense interface columns.
    Returns a Newton step from the initial state and the leaf flows."""
    from hydrogen.serialization.registry import make_tabulated
    from tutorials.pipe_tree import (TreeSystem, _bernoulli_warm_start,
                                     leaf_outlet_flows, seed_flows)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        medium = make_tabulated({"fluid": "Air", "disable_warnings": True}, True)
        m = TreeSystem(medium, dynamic="compressible", N=5, K=2, M=4)
        m.instantiate(aditional_modules=m.medium.modules,
                      max_remove_trival_passes=4, numba=True, comm=comm)
        seed_flows(m, _bernoulli_warm_start(m))
        m.initialise(line_search=True, max_iter=400, steady=True)
        d = m.distribute(comm, solver=solver) if comm is not None else None
        # one fresh Newton step of a small time step from the initial state
        # (well conditioned there), then restore and run
        snap = m._snapshot_state()
        m.jacobian_policy = "newton"
        m.set_dt(1e-3)
        m.set_t(m.get_t_value() + 1e-3)
        m.update_delta()
        # each rank holds its own entries of the step: gather them
        step = (d.gather(m.delta_values) if d is not None
                else np.asarray(m.delta_values, dtype=float).copy())
        m._restore_state(snap)
        m.jacobian_policy = "adaptive"
        s = m.run(strategy={"name": "tr_bdf2", "tol_local": 1e-3, "atol": 1.0},
                  stop_time=5.0, dt_start=0.05, raise_on_no_convergence=False,
                  jacobian="adaptive")
    out = {"step": step.tolist(), "leaf": sorted(leaf_outlet_flows(m)),
           "steps": s["steps"], "stop": s["stop_reason"], "stats": None}
    if d is not None:
        out["stats"] = {k: v for k, v in d.stats.items() if isinstance(v, (int, float))}
    return out


def main():
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    configs = sys.argv[1:] or ["newton:schur", "adaptive:schur"]
    res = {}
    for c in configs:
        jac, solver = c.split(":")
        par = comm if comm.size > 1 else None
        if jac == "tree":
            res[c] = run_tree(solver, par)
        elif jac == "early":
            res[c] = run("adaptive", solver, par, early=True)
        elif jac == "lean":
            res[c] = run("adaptive", solver, par, lean=True)
        elif jac == "leanearly":
            res[c] = run("adaptive", solver, par, early=True, lean=True)
        elif jac == "leanparam":
            res[c] = run("adaptive", solver, par, early=True, lean=True, param_at=6)
        else:
            res[c] = run(jac, solver, par)
    if comm.rank == 0:
        print("JSON" + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
