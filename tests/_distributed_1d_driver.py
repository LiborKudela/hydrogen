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


def _model():
    m = hd.from_dict(spec())
    m.instantiate(aditional_modules=m["pipe"].medium.modules)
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


def run(jacobian, solver, comm, early=False):
    """``early``: distribute before `initialise` (the MPI host's order), so
    the steady initialisation already runs split, from the uniform-pressure
    guess."""
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = _model()
        d = None
        if early and comm is not None:
            d = m.distribute(comm, solver=solver)
        m.initialise()
        if not early and comm is not None:
            d = m.distribute(comm, solver=solver)
        s = m.run(strategy={"name": "tr_bdf2", "tol_local": 1e-3, "atol": 1.0},
                  stop_time=10.0, dt_start=0.1, dt_max=5.0, grow=3.0,
                  raise_on_no_convergence=False, jacobian=jacobian)
    names = list(m.record["vars_names"])
    i = next(k for k, n in enumerate(names) if n.endswith(f"pipe.T_{N}"))
    T = np.asarray(m.record["state"])[:, i]
    out = {"steps": s["steps"], "stop": s["stop_reason"], "T": T.tolist(),
           "rows": None, "stats": None}
    if d is not None:
        out["stats"] = {k: v for k, v in d.stats.items() if isinstance(v, (int, float))}
        out["stats"].setdefault("fallbacks", 0)
        out["rows"] = comm.allgather(int(d.stats["rows_local"]))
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
                      max_remove_trival_passes=4, numba=True)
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
        else:
            res[c] = run(jac, solver, par)
    if comm.rank == 0:
        print("JSON" + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
