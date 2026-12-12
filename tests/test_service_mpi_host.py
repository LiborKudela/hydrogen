"""MPI host with a model without FEM blocks: rank 0 solves it alone (the
followers drop it at instantiate and only follow the run controls), so a
2-rank host reproduces the serial host, live parameter changes included.
The UI session starts a serial host for such a model whatever its MPI
setting."""

from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "tests" / "data" / "water_front_system.json").read_text())
N = 20


def _spec():
    spec = copy.deepcopy(DATA["spec"])
    spec["components"]["pipe"]["params"]["n_segments"] = N
    return spec


def _host_run(workers):
    import hydrogen as hd
    svc = hd.start_host(workers=workers, env=dict(os.environ, OMP_NUM_THREADS="1"))
    try:
        sysp = svc.load_dict(_spec())
        sysp.instantiate(numba=False)
        sysp.set_param("src.m_flow", 50.0)      # reaches every rank's spec copy
        sysp.initialise(n=1)
        sysp.run(stop_time=10.0, strategy={"name": "tr_bdf2", "tol_local": 1e-3,
                                           "atol": 1.0},
                 dt_start=0.1, dt_max=5.0, grow=3.0, stream=True)
        done, t0 = None, time.time()
        while done is None and time.time() - t0 < 300:
            for e in sysp.poll_events():
                if e.get("type") in ("done", "error"):
                    done = e
            time.sleep(0.05)
        assert done is not None and done["type"] == "done", done
        ser = sysp.get_series([f"pipe.T_{N}"])["series"]
        return done["step"], np.asarray(list(ser.values())[0], dtype=float)
    finally:
        svc.shutdown()


def test_mpi_host_solves_a_1d_model_on_rank_0():
    pytest.importorskip("mpi4py")
    if not Path(sys.executable).with_name("mpirun").exists() and not shutil.which("mpirun"):
        pytest.skip("mpirun not available")
    steps1, T1 = _host_run(1)
    steps2, T2 = _host_run(2)
    assert steps1 == steps2
    np.testing.assert_array_equal(T2, T1)


def test_session_uses_mpi_ranks_for_fem_models_only():
    from hydrogen.ui.session import SimulationSession
    sess = SimulationSession(host_workers=4)
    assert sess._workers_for(_spec()) == 1
    fem = {"components": {"slab": {"type": "FEM", "fem": {}}}}
    assert sess._workers_for(fem) == 4
    assert sess._workers_for({"sheets": {"s": fem}}) == 4
    assert SimulationSession(host_workers=1)._workers_for(fem) == 1
