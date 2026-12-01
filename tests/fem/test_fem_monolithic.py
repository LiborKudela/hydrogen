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


# --------------------------------------------------------------------------- #
# Krylov: ILU -> MUMPS fallback for the 1-D Schur block, and recovery
# --------------------------------------------------------------------------- #
def _steps(m, n, dt=20.0):
    for _ in range(n):
        m.solve_dae_step(dt, raise_on_no_convergence=True)
        m.next_step()


def _force_ilu_failures(coupler, at_steps):
    """Make the first linear solve of each step in ``at_steps`` fail while
    ILU is active (a transient failure: KSP reports a non-PC reason)."""
    real = coupler._solve
    pending = set(at_steps)
    log = []

    def solve(ksp, M, rhs, sol, refresh):
        step = coupler._step_now()
        if step in pending and not coupler._sys_fallback:
            pending.discard(step)
            log.append(step)
            return False
        return real(ksp, M, rhs, sol, refresh)

    coupler._solve = solve
    return log


def test_krylov_ilu_fallback_recovers_after_backoff():
    from hydrogen.fem import monolithic as mono
    ref = _pipe(linear_solver="krylov")
    ref.initialise()
    _steps(ref, 40)
    assert ref._ext_newton.stats.get("sys_fallback", 0) == 0

    m = _pipe(linear_solver="krylov")
    m.initialise()
    c = m._ext_newton
    # fail in step 2 -> MUMPS for steps 2..11, ILU again from step 12; fail
    # right after recovering (step 13) -> back-off doubles to 20 -> ILU from 33
    log = _force_ilu_failures(c, [2, 13])
    switches = []
    for _ in range(40):
        _steps(m, 1)
        switches.append((c._step_now(), c._sys_fallback))
    assert log == [2, 13]
    assert c.stats["sys_fallback"] == 2
    assert c.stats["sys_recoveries"] == 2
    assert not c._fb_structural
    assert c._fb_backoff == 2 * mono._FB_BACKOFF0
    # (state recorded after each step, i.e. with the counter already advanced)
    on_mumps = [s for s, fb in switches if fb]
    assert on_mumps == list(range(3, 13)) + list(range(14, 34))
    assert not c._sys_fallback
    # the answer does not depend on which preconditioner was active
    assert np.allclose(_vals(m, _WATCH), _vals(ref, _WATCH), rtol=1e-7, atol=1e-7)


def test_krylov_structural_zero_pivot_stays_on_mumps():
    """A zero pivot before ILU ever completed a step is structural: no retry."""
    from petsc4py import PETSc
    m = _pipe(linear_solver="krylov")
    m.initialise()
    c = m._ext_newton
    c._note_ilu_failure(PETSc.KSP.ConvergedReason.DIVERGED_PCSETUP_FAILED)
    c._reset_solver()
    _steps(m, 25)
    assert c._fb_structural and c._sys_fallback
    assert c.stats.get("sys_recoveries", 0) == 0


def test_row_subset_evaluator_matches_full_evaluation():
    """`Model.make_row_evaluator` (used to split the 1-D rows across ranks)
    computes exactly the full evaluator's entries for its rows, nothing else."""
    m = _pipe(linear_solver="krylov")
    m.initialise()
    vals = m.values
    r_full = np.asarray(m.eval_residuals(m.get_vars_values())).reshape(-1)
    j_full = np.asarray(m._lambdified_jac_values(*vals)).reshape(-1)
    n = r_full.size
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(n, size=n // 3, replace=False))
    r_sub, j_sub = m.make_row_evaluator(rows)(vals)
    mask = np.zeros(n, dtype=bool)
    mask[rows] = True
    assert np.array_equal(r_sub[mask], r_full[mask])
    assert not np.any(r_sub[~mask])
    jmask = mask[np.asarray(m._jac_sparse_rows)]
    assert np.array_equal(j_sub[jmask], j_full[jmask])
    assert not np.any(j_sub[~jmask])
