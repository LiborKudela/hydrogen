"""Monolithic coupling: fields inside hydrogen's Newton system.

* quasi-steady 1-D side (no DifferentialVariables at all) + transient FEM,
* fully static coupled solves (algebraic field + static pipe), incl. a
  quasi-static parameter sweep,
* the Krylov (GMRES + fieldsplit AMG/LU) linear solver,
all cross-checked against the nested coupling.
"""

from __future__ import annotations

import numpy as np
import pytest

from hydrogen import CoolPropMedium

from . import test_fem_multiphysics as mp


def _air():
    if mp.AIR is None:
        mp.AIR = CoolPropMedium("air", disable_warnings=True, backend="BICUBIC&HEOS",
                                scalar_cache_maxsize=1000)
    return mp.AIR


def _pipe(**wall_kw):
    air = _air()
    m = mp.HotGasPipe(**wall_kw)
    m.instantiate(aditional_modules=air.modules, max_remove_trival_passes=5,
                  lambda_cache_dir=False)
    return m


def _vals(m, suffixes):
    names = m.record["vars_names"]
    st = np.asarray(m.record["state"])[-1]
    return np.array([st[next(i for i, n in enumerate(names) if n.endswith(sfx))]
                     for sfx in suffixes])


_WATCH = ([f".wall.bore_T_{i}" for i in range(mp.N_SEG)]
          + [f".wall.bore_Q_{i}" for i in range(mp.N_SEG)] + [".wall.Q_loss"])


@pytest.mark.parametrize("solver", ["direct", "krylov"])
def test_quasi_steady_pipe_with_transient_wall(solver):
    """Static pipe (no DifferentialVariables) heating a transient steel wall:
    adaptive TR-BDF2 is driven by the field error alone."""
    runs = {}
    for coupling, kw in (("nested", {}), ("monolithic", {"linear_solver": solver})):
        m = _pipe(coupling=coupling, **kw)
        assert len(m._get_diff_state_indices()) == 0  # the 1-D side has no states
        m.initialise()
        m.run(stop_time=600.0, strategy="tr_bdf2", dt=5.0, dt_max=120.0)
        runs[coupling] = (m, _vals(m, _WATCH))
    (mn, vn), (mm, vm) = runs["nested"], runs["monolithic"]
    assert len(mm.record["time"]) == len(mn.record["time"])
    assert np.allclose(vm, vn, rtol=1e-6, atol=1e-6)
    T = vm[:mp.N_SEG]
    assert np.all(T > mp.T_AMB + 1.0) and T[0] > T[-1]      # heated, cooling along flow
    assert mm["wall"]._root._ext_newton.stats["iterations"] > 0


@pytest.mark.parametrize("solver", ["direct", "krylov"])
def test_fully_static_coupled_solve_and_sweep(solver):
    """Algebraic (steady) field + static pipe: `initialise()` IS the steady
    coupled solution; matches the transient model relaxed to steady state,
    and quasi-static re-solves after a parameter change stay balanced."""
    st = _pipe(dynamic=False, linear_solver=solver)
    st.initialise()
    ref = _pipe(dynamic=True)
    ref.initialise(steady=True, steady_dt=1e12)
    v_st, v_ref = _vals(st, _WATCH), _vals(ref, _WATCH)
    assert np.allclose(v_st, v_ref, rtol=1e-6, atol=1e-6)
    q_solid = v_st[mp.N_SEG:2 * mp.N_SEG].sum()
    assert v_st[-1] == pytest.approx(q_solid, rel=1e-8)       # loss == input (steady)

    # quasi-static sweep: double the mass flow, re-solve (dt is irrelevant)
    st["inlet"]["m_flow"].set_value(2 * mp.M_FLOW)
    st.solve_dae_step(1.0, raise_on_no_convergence=True)
    st.next_step()
    v2 = _vals(st, _WATCH)
    q2 = v2[mp.N_SEG:2 * mp.N_SEG].sum()
    assert v2[-1] == pytest.approx(q2, rel=1e-8)
    assert q2 > q_solid * 1.05                                # more flow -> more heat
