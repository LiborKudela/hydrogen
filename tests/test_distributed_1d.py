"""Distributed Newton step of a pure 1-D model (`Model.distribute`): the
partition, and MPI runs that must reproduce the serial run."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hydrogen.distributed import partition_rows

ROOT = Path(__file__).resolve().parents[1]


def _chain(n_blocks, bw=3):
    """Banded pattern (a long pipe) plus a few separate small blocks."""
    rows, cols = [], []
    n = n_blocks
    for i in range(n):
        for j in range(max(0, i - bw), min(n, i + bw + 1)):
            rows.append(i)
            cols.append(j)
    return np.array(rows), np.array(cols), n


def test_partition_covers_balances_and_keeps_diagonal():
    rows, cols, n = _chain(1000)
    # a few independent 1x1 blocks at the end
    rows = np.concatenate([rows, np.arange(1000, 1010)])
    cols = np.concatenate([cols, np.arange(1000, 1010)])
    n = 1010
    w = np.ones(n)
    w[:200] = 10.0                                   # expensive rows
    for size in (1, 2, 3, 8):
        parts = [partition_rows(rows, cols, n, size, r, weights=w) for r in range(size)]
        eqpos, varpos, _lo, _hi, counts = parts[0]
        assert sorted(eqpos.tolist()) == list(range(n))
        assert sorted(varpos.tolist()) == list(range(n))
        assert counts.sum() == n
        # every equation's position holds a structurally nonzero diagonal
        pat = set(zip(eqpos[rows].tolist(), varpos[cols].tolist()))
        assert all((p, p) in pat for p in range(n))
        # identical on every rank; ranges tile [0, n)
        for r, (e2, v2, lo, hi, c2) in enumerate(parts):
            assert np.array_equal(e2, eqpos) and np.array_equal(v2, varpos)
            assert lo == counts[:r].sum() and hi == lo + counts[r]
        # weight balanced (METIS: within a few % of the average)
        starts = np.concatenate([[0], np.cumsum(counts)])
        load = [w[(eqpos >= starts[q]) & (eqpos < starts[q + 1])].sum() for q in range(size)]
        assert max(load) - min(load) <= 0.08 * w.sum() / size + 2 * w.max()
        # few cut entries: the Schur interface (the unknowns referenced from
        # another rank's rows) of a band of half-width 3 is a few positions
        # per cut, not a stripe across the band
        owner = np.searchsorted(np.cumsum(counts), eqpos, side="right")
        pos_owner = np.empty(n, dtype=np.int64)
        pos_owner[eqpos] = owner
        pr, pc = eqpos[rows], varpos[cols]
        cross = pos_owner[pr] != pos_owner[pc]
        iface = np.unique(pc[cross])
        assert iface.size <= 6 * (size - 1), (size, iface.size)


def _run(n, *configs):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    cmd = [sys.executable, "-m", "tests._distributed_1d_driver", *configs]
    if n > 1:
        # the launcher of this Python's MPI (a system mpirun may be another MPI)
        local = Path(sys.executable).with_name("mpirun")
        mpirun = str(local) if local.exists() else shutil.which("mpirun")
        if mpirun is None:
            pytest.skip("mpirun not available")
        cmd = [mpirun, "-n", str(n)] + cmd
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                         timeout=900)
    lines = [ln for ln in res.stdout.splitlines() if ln.startswith("JSON")]
    assert res.returncode == 0 and lines, res.stdout[-3000:] + res.stderr[-3000:]
    return json.loads(lines[-1][4:])


def test_mpi_matches_serial():
    pytest.importorskip("mpi4py")
    configs = ["newton:schur", "adaptive:schur", "newton:root", "adaptive:root"]
    ser = _run(1, "newton:root", "adaptive:root")
    par = _run(2, *configs)
    for c in configs:
        jac = c.split(":")[0]
        ref, got = ser[f"{jac}:root"], par[c]
        assert got["stop"] == ref["stop"] == "stop_time", c
        assert got["steps"] == ref["steps"], c
        np.testing.assert_allclose(got["T"], ref["T"], rtol=0, atol=1e-6, err_msg=c)
        st = got["stats"]
        assert sum(got["rows"]) > 0 and min(got["rows"]) > 0
        if jac == "adaptive":
            assert st["reuses"] > st["factorisations"] > 0, st
        else:
            assert st["reuses"] == 0, st


def test_mpi_schur_tree_matches_serial():
    """Compressible gas pipe tree (tabulated air) on 3 ranks: the Schur split,
    with flow unknowns referenced from a whole subtree, must give the serial
    Newton step (to rounding) and the serial run; table growth is
    collective."""
    pytest.importorskip("mpi4py")
    pytest.importorskip("numba")
    ser = _run(1, "tree:schur")["tree:schur"]
    par = _run(3, "tree:schur")["tree:schur"]
    ref, got = np.asarray(ser["step"]), np.asarray(par["step"])
    assert np.abs(got - ref).max() <= 1e-9 * np.abs(ref).max()
    assert par["stop"] == ser["stop"] == "stop_time"
    assert par["steps"] == ser["steps"]
    np.testing.assert_allclose(par["leaf"], ser["leaf"], rtol=1e-8, atol=1e-12)
    assert par["stats"]["interface"] < 200


def test_mpi_distribute_before_initialise():
    """The MPI host's order: distribute at instantiate, then `initialise`
    runs split from the uniform-pressure guess, where interior blocks of the
    Schur split are singular (a piece whose pressure level is set only
    through the interface).  The null-mode unknowns move onto the interface,
    Schur keeps working (no rank-0 fallback) and the run matches serial."""
    pytest.importorskip("mpi4py")
    ser = _run(1, "early:schur")["early:schur"]
    par = _run(4, "early:schur")["early:schur"]
    assert par["stop"] == ser["stop"] == "stop_time"
    assert par["steps"] == ser["steps"]
    np.testing.assert_allclose(par["T"], ser["T"], rtol=0, atol=1e-6)
    assert par["stats"]["interface_moves"] > 0
    assert par["stats"]["fallbacks"] == 0


def test_mpi_lean_ranks_match_serial():
    """`instantiate_distributed`: rank 0 instantiates, the other ranks run a
    `ModelRuntime` with no component tree and no model symbols -- split
    before `initialise`, also without the whole-system index arrays (each
    holds its own rows' part only).  The run -- distributed after or before
    `initialise`, with the `Step` input and a live parameter change by slot
    -- matches serial."""
    pytest.importorskip("mpi4py")
    configs = ["lean:schur", "leanearly:schur", "leanparam:schur"]
    ser = _run(1, "adaptive:schur", "leanparam:schur")
    par = _run(3, *configs)
    for c in configs:
        ref = ser["leanparam:schur" if c == "leanparam:schur" else "adaptive:schur"]
        got = par[c]
        assert got["stop"] == ref["stop"] == "stop_time", c
        assert got["steps"] == ref["steps"], c
        np.testing.assert_allclose(got["T"], ref["T"], rtol=0, atol=1e-9, err_msg=c)
        lead, *others = got["kinds"]
        assert lead[0] != "ModelRuntime" and lead[1] > 100, lead
        assert not lead[3]                     # rank 0 keeps the whole plan
        for kind, n_models, n_symbols, own_rows in others:
            assert kind == "ModelRuntime"
            assert own_rows == (c != "lean:schur"), c
            # one tree node: the shipped copy of the Step behind the input
            assert n_models <= 1, n_models
            assert n_symbols < lead[2] // 10, (n_symbols, lead[2])
    # the parameter change took effect
    assert ser["leanparam:schur"]["T"][-1] != ser["adaptive:schur"]["T"][-1]


def test_singular_piece_moves_null_mode_to_interface():
    """Unit check of the guard on a block that is singular on its own (a
    chain whose level is fixed only by its first row) and one that is
    merely near singular: both are detected, and moving the chosen position
    leaves a regular block."""
    import scipy.sparse as sps
    import scipy.sparse.linalg as spla

    from hydrogen.distributed import Distributed1DNewton as D
    from hydrogen.numerics import lu_solver, lu_solver_t
    n = 40
    # difference chain: rows x_i - x_{i+1}; the level row is missing
    A = sps.diags([np.ones(n), -np.ones(n - 1)], [0, 1]).tolil()
    A[n - 1, n - 1] = 0.0
    A[n - 1, n - 2] = 1.0
    A[n - 1, n - 3] = -1.0
    A = A.tocsc()
    for eps in (0.0, 1e-14):
        B = (A + eps * sps.eye(n)).tocsc()
        try:
            lu = spla.splu(B)
            sigma, u, v = D._smallest_singular(lu_solver(lu), lu_solver_t(lu), n)
        except RuntimeError:
            sigma = 0.0
            u, v = D._shifted_null_vectors(B)
        assert not sigma > D._SCHUR_SINGULAR_TOL, (eps, sigma)
        k = int(np.argmax(np.abs(u * v)))
        keep = np.setdiff1d(np.arange(n), [k])
        sv = np.linalg.svd(B[keep][:, keep].toarray(), compute_uv=False)
        assert sv[-1] > 1e-6 * sv[0], (eps, k, sv[-1])
    # a well-conditioned block is not flagged
    lu = spla.splu(sps.diags([2 * np.ones(n), -np.ones(n - 1)], [0, 1]).tocsc())
    assert D._smallest_singular(lu_solver(lu), lu_solver_t(lu), n)[0] > 0.5


def _host_run(workers, dist):
    import time

    import hydrogen as hd
    from tests._distributed_1d_driver import N, spec
    svc = hd.start_host(workers=workers, env=dict(os.environ, OMP_NUM_THREADS="1"))
    try:
        sysp = svc.load_dict(spec())
        sysp.instantiate(**({"distribute_1d": dist} if dist else {}))
        # a parameter change reaches the followers (tree-less ones by slot)
        sysp.set_param("src.m_flow", 50.0)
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


def test_mpi_host_runs_distributed_model_in_lock_step():
    """`start_host(workers=2)` + ``distribute_1d``: the followers (tree-less
    `ModelRuntime`s) step the same run (a distributed Newton step is
    collective) and the streamed run
    reproduces the serial host."""
    pytest.importorskip("mpi4py")
    if not Path(sys.executable).with_name("mpirun").exists() and not shutil.which("mpirun"):
        pytest.skip("mpirun not available")
    steps1, T1 = _host_run(1, None)
    steps2, T2 = _host_run(2, "schur")
    assert steps1 == steps2
    np.testing.assert_allclose(T2, T1, rtol=0, atol=1e-9)
