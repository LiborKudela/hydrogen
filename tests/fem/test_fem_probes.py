"""Capability probes for general dolfinx models: DG0 finite volume, two FEM
blocks in one plant, a vector field and a Taylor-Hood saddle-point system."""

from __future__ import annotations

import pytest

from .models import AREA, K, L, T_COLD, T_HOT
from .probe_models import (A_BAR, E_MOD, L_BAR, BarRig, ChannelRig, FVPlant, TwoBlocks,
                           fv_steady_Q, poiseuille_dp)
from .test_fem_io_mpi import _run


def _steady(m, n=30, dt=5e6):
    m.set_scheme_coeffs(1.0, 0.0, 1.0, 0.0)          # implicit Euler
    for _ in range(n):
        m.solve_dae_step(dt)
        m.next_step()


@pytest.mark.parametrize("n", [20, 40])
def test_dg0_finite_volume_slab_exact(n):
    m = FVPlant(n=n)
    m.instantiate(lambda_cache_dir=False)
    m.initialise()
    _steady(m)
    assert m.state_value("FVPlant.slab.cold_side_Q_0") == pytest.approx(fv_steady_Q(n), rel=1e-10)


def test_dg0_finite_volume_slab_mpi_loaded_mesh(tmp_path):
    """Interior-facet terms on 2 ranks, mesh saved and re-read with
    shared-facet ghosts."""
    out = _run(2, "fvslab", "40", str(tmp_path / "mesh"))
    assert out["Q"] == pytest.approx(fv_steady_Q(40), rel=1e-10)


@pytest.mark.parametrize("solver", ["direct", "krylov"])
def test_two_fem_blocks_in_series(solver):
    """Two meshes that do not match at the contact (10 vs 7 cells along x),
    coupled through their bundles in one monolithic solve: steady series
    conduction."""
    m = TwoBlocks(linear_solver=solver)
    m.instantiate(lambda_cache_dir=False)
    m.initialise()
    _steady(m)
    Q = -K * AREA * (T_HOT - T_COLD) / L          # into block b at the contact
    assert m.state_value("TwoBlocks.b.contact_Q_0") == pytest.approx(-Q, rel=1e-9)
    assert m.state_value("TwoBlocks.a.contact_Q_0") == pytest.approx(Q, rel=1e-9)
    assert m.state_value("TwoBlocks.a.contact_T_0") == pytest.approx(
        0.5 * (T_HOT + T_COLD), rel=1e-9)


def test_two_fem_blocks_mpi():
    ref = _run(1, "twoblocks", "krylov")
    par = _run(3, "twoblocks", "krylov")
    assert par["Q"] == pytest.approx(ref["Q"], rel=1e-9)


def test_vector_field_elastic_bar():
    m = BarRig()
    m.instantiate(lambda_cache_dir=False)
    m.initialise()
    F = 1.0e6
    assert m.state_value("BarRig.bar.u_tip") == pytest.approx(F * L_BAR / (E_MOD * A_BAR),
                                                              rel=1e-9)
    assert m.state_value("BarRig.bar.u_mid") == pytest.approx(0.5 * F * L_BAR / (E_MOD * A_BAR),
                                                              rel=1e-9)


def test_taylor_hood_stokes_poiseuille():
    """Velocity-pressure saddle point solved in one coupled step (no pressure
    correction): exact for P2-P1 on the parabolic profile."""
    m = ChannelRig()
    m.instantiate(lambda_cache_dir=False)
    m.initialise()
    dp = m.state_value("ChannelRig.ch.p_in") - m.state_value("ChannelRig.ch.p_out")
    assert dp == pytest.approx(poiseuille_dp(), rel=1e-8)
    assert m.state_value("ChannelRig.ch.u_c") == pytest.approx(0.01, rel=1e-8)
