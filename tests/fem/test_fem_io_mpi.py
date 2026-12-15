"""Field store, checkpoint/restart (incl. N-to-M) and MPI == serial."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hydrogen.fem import FieldStore, load_checkpoint, read_snapshot, save_checkpoint

from .models import HeaterRig

ROOT = Path(__file__).resolve().parents[2]


def _run(n, *args):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    cmd = [sys.executable, "-m", "tests.fem._mpi_driver", *args]
    if n > 1:
        mpirun = shutil.which("mpirun")
        if mpirun is None:
            pytest.skip("mpirun not available")
        cmd = [mpirun, "-n", str(n)] + cmd
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                         timeout=900)
    lines = [ln for ln in res.stdout.splitlines() if ln.startswith("JSON")]
    assert res.returncode == 0 and lines, res.stdout[-3000:] + res.stderr[-3000:]
    return json.loads(lines[-1][4:])


def test_field_store_and_checkpoint_roundtrip(tmp_path):
    m = HeaterRig()
    m.instantiate(lambda_cache_dir=False)
    m.initialise()
    m["heater"].attach_field_store(FieldStore(tmp_path / "fields", every_steps=2))
    for _ in range(4):
        m.solve_dae_step(5.0)
        m.next_step()
    save_checkpoint(m, tmp_path / "ck")
    for _ in range(4):
        m.solve_dae_step(5.0)
        m.next_step()
    ref_E = m.state_value("HeaterRig.heater.E")

    index = json.loads((tmp_path / "fields" / "index.json").read_text())
    times = [s["t"] for s in index["snapshots"]]
    assert times == [0.0, 10.0, 20.0, 30.0, 40.0]   # every 2nd commit (incl. t = 0)
    assert [s["record_step"] for s in index["snapshots"]] == [0, 2, 4, 6, 8]
    u, _ = read_snapshot(tmp_path / "fields", "T", t=40.0)
    T_now = m["heater"].fields["T"].x.array
    assert np.max(u.x.array) == pytest.approx(np.max(T_now), rel=1e-12)

    m2 = HeaterRig()
    m2.instantiate(lambda_cache_dir=False)
    t = load_checkpoint(m2, tmp_path / "ck")
    assert t == pytest.approx(20.0)
    for _ in range(4):
        m2.solve_dae_step(5.0)
        m2.next_step()
    assert m2.state_value("HeaterRig.heater.E") == pytest.approx(ref_E, rel=1e-12)
    assert len(m2.record["time"]) == len(m.record["time"])


@pytest.mark.slow
@pytest.mark.parametrize("strategy", ["tr_bdf2", "kencarp4"])
def test_mpi_matches_serial(strategy):
    s1 = _run(1, "slab", "direct", strategy)
    s3 = _run(3, "slab", "direct", strategy)
    assert s3["steps"] == s1["steps"]
    assert s3["Q"] == pytest.approx(s1["Q"], rel=1e-9)
    assert s3["probe"] == pytest.approx(s1["probe"], rel=1e-9)


@pytest.mark.slow
def test_checkpoint_n_to_m(tmp_path):
    ref = _run(1, "ref")
    _run(2, "save", str(tmp_path / "ck"))
    restarted = _run(3, "load", str(tmp_path / "ck"))
    assert restarted["t"] == pytest.approx(ref["t"])
    assert restarted["E"] == pytest.approx(ref["E"], rel=1e-10)
    assert restarted["I"] == pytest.approx(ref["I"], rel=1e-10)


@pytest.mark.slow
def test_mpi_krylov_matches_serial_direct():
    s1 = _run(1, "slab", "direct")
    s3 = _run(3, "slab", "krylov")
    assert s3["steps"] == s1["steps"]
    assert s3["Q"] == pytest.approx(s1["Q"], rel=1e-7)
    assert s3["probe"] == pytest.approx(s1["probe"], rel=1e-9)


@pytest.mark.slow
@pytest.mark.parametrize("solver", ["direct", "krylov"])
def test_mpi_quasi_steady_pipe_matches_serial_nested(solver):
    ref = _run(1, "pipe", "nested")
    par = _run(4, "pipe", solver)
    assert par["steps"] == ref["steps"]
    assert par["Q_loss"] == pytest.approx(ref["Q_loss"], rel=1e-6)
    assert par["T"] == pytest.approx(ref["T"], rel=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("solver", ["direct", "krylov"])
def test_mpi_distributed_1d_matches_serial(solver):
    """Several pipes, 1-D rows split across ranks (one pipe per rank on 4
    ranks; pipes cut into contiguous pieces on 3) == serial, same answer."""
    ref = _run(1, "bores", solver, "0")
    assert not ref["dist"]
    for n in (3, 4):
        par = _run(n, "bores", solver, "1")
        assert par["dist"]
        rows = par["rows_local"]
        assert sum(rows) == len(ref["y"]) and max(rows) - min(rows) <= 1
        assert par["fallback"] == 0, (n, par.get("fallback_reasons"))
        assert par["T_core"] == pytest.approx(ref["T_core"], rel=1e-10)
        assert np.allclose(par["y"], ref["y"], rtol=1e-9, atol=1e-12)


@pytest.mark.slow
def test_mpi_distributed_single_pipe_matches_serial_nested():
    """One connected 1-D component (a single pipe) split across 4 ranks."""
    ref = _run(1, "pipe", "nested")
    par = _run(4, "pipe", "krylov", "dist")
    assert par["steps"] == ref["steps"]
    assert par["Q_loss"] == pytest.approx(ref["Q_loss"], rel=1e-6)
    assert par["T"] == pytest.approx(ref["T"], rel=1e-8)
