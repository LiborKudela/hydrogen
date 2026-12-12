"""Sparse LU refactorisation with reused pivots (`hydrogen.sparse_lu`)."""
import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("numba")
from hydrogen import numerics                       # noqa: E402
from hydrogen.sparse_lu import RefactorLU            # noqa: E402


def _matrix(seed, n=400, density=0.01, diag=1.0):
    rng = np.random.default_rng(seed)
    A = sp.random(n, n, density=density, random_state=seed, format="csc")
    A = sp.csc_matrix(A + sp.eye(n, format="csc") * diag)
    A.sort_indices()
    A.data[:] = rng.standard_normal(A.nnz)          # same pattern, new values
    return A


def test_factor_and_refactor_solve_accurately():
    A = _matrix(0)
    F = RefactorLU(A)
    assert F.ok
    b = np.arange(A.shape[0], dtype=float)
    x = F.solve(b)
    assert np.linalg.norm(A @ x - b) <= 1e-10 * np.linalg.norm(b)
    # same pattern, slightly different values: refactor with the old pivots
    A2 = A.copy()
    A2.data *= 1.0 + 1e-2 * np.sin(np.arange(A2.nnz))
    assert F.same_pattern(A2) and F.refactor(A2.data)
    x2 = F.solve(b)
    assert np.linalg.norm(A2 @ x2 - b) <= 1e-10 * np.linalg.norm(b)
    # with equilibration scales: x = dc * A_s^-1 (dr * b)
    dr, dc = np.linspace(1, 2, A.shape[0]), np.linspace(2, 1, A.shape[0])
    np.testing.assert_array_equal(F.solve(b, dr, dc), dc * F.solve(dr * b))


def test_refactor_rejects_a_vanishing_pivot():
    A = sp.csc_matrix(np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]]))
    F = RefactorLU(A)
    # same pattern, values [[0, 1, 0], [1, 0, 0], [0, 0, 1]]: under A's
    # pivots (the diagonal) the first pivot is zero
    rows = A.indices
    cols = np.repeat(np.arange(3), np.diff(A.indptr))
    vals = np.where(rows == cols, 0.0, 0.0)
    vals[(rows == 1) & (cols == 0)] = 1.0
    vals[(rows == 0) & (cols == 1)] = 1.0
    vals[(rows == 2) & (cols == 2)] = 1.0
    assert not F.refactor(vals)


def test_equilibrated_splu_reuses_pivots_and_falls_back():
    A = _matrix(1)
    b = np.ones(A.shape[0])
    before = dict(numerics._LU_STATS)
    s1 = numerics.equilibrated_splu(A)
    assert s1.factor is not None
    A2 = A.copy()
    A2.data *= 1.0 + 1e-3 * np.cos(np.arange(A2.nnz))
    s2 = numerics.equilibrated_splu(A2, reuse=s1)
    assert s2.factor is s1.factor                   # refactored in place
    np.testing.assert_allclose(A2 @ s2(b), b, atol=1e-9)
    # a matrix the old pivots cannot take: SuperLU factors afresh
    A3 = A.copy()
    A3.data = np.random.default_rng(7).standard_normal(A3.nnz)
    s3 = numerics.equilibrated_splu(A3, reuse=s2)
    np.testing.assert_allclose(A3 @ s3(b), b, atol=1e-8)
    assert numerics._LU_STATS["refactored"] >= before["refactored"] + 1
    assert numerics._LU_STATS["superlu"] >= before["superlu"] + 1


def test_refactorisation_gathers_values_and_keeps_the_scaling(monkeypatch):
    """A refactorisation reads ``values[perm]`` straight from the caller's
    array and reuses the equilibration of the last fresh factorisation (no
    scaling pass); ``A.data`` is only written for new pivots."""
    A = _matrix(3)
    b = np.ones(A.shape[0])
    rng = np.random.default_rng(3)
    perm = rng.permutation(A.nnz)                   # A.data = values[perm]
    values = np.empty(A.nnz)
    values[perm] = A.data
    s1 = numerics.equilibrated_splu(A, gather=(values, perm))
    np.testing.assert_allclose(A @ s1(b), b, atol=1e-9)
    dr = s1.factor.dr
    calls = []
    real = numerics._equilibrate_data
    monkeypatch.setattr(numerics, "_equilibrate_data",
                        lambda M: calls.append(1) or real(M))
    values2 = values * (1.0 + 1e-3 * np.cos(np.arange(A.nnz)))
    s2 = numerics.equilibrated_splu(A, reuse=s1, gather=(values2, perm))
    assert s2.factor is s1.factor and not s2.fresh and not calls
    assert s2.factor.dr is dr                       # scaling kept
    A2 = sp.csc_matrix((values2[perm], A.indices, A.indptr), shape=A.shape)
    np.testing.assert_allclose(A2 @ s2(b), b, atol=1e-9)
    # the kept-scaling refactorisation equals a plain refactorisation of
    # the scaled matrix up to rounding of the combined weights
    F = s2.factor
    Lx = F.Lx.copy()
    A2s = (sp.diags(F.dr) @ A2 @ sp.diags(F.dc)).tocsc()
    A2s.sort_indices()
    assert F.refactor(A2s.data)
    np.testing.assert_allclose(F.Lx, Lx, rtol=1e-12, atol=1e-14)


def test_switch_off_keeps_superlu(monkeypatch):
    monkeypatch.setenv("HYDROGEN_REFACTOR_LU", "0")
    A = _matrix(2)
    s = numerics.equilibrated_splu(A)
    assert s.factor is None
    b = np.ones(A.shape[0])
    np.testing.assert_allclose(A @ s(b), b, atol=1e-9)


def test_threaded_equilibration_is_bit_identical(monkeypatch):
    from hydrogen import parallel
    A = _matrix(3, n=3000, density=0.003)
    A.data[::97] = 0.0                             # empty-ish rows / columns
    ref = numerics._equilibrate_kernels()[0](A.shape[0], A.indptr, A.indices, A.data)
    monkeypatch.setattr(numerics, "EQUILIBRATE_PAR_MIN_NNZ", 1)
    old = parallel.threads()
    parallel.set_threads(3)
    try:
        for got in (numerics._equilibrate_data(A), numerics._equilibrate_data(A)):
            for a, b in zip(got, ref):
                np.testing.assert_array_equal(a, b)
    finally:
        parallel.set_threads(old)
    monkeypatch.setattr(numerics, "_equilibrate_kernels", lambda: None)
    for a, b in zip(numerics._equilibrate_data(A), ref):     # numpy fallback
        np.testing.assert_array_equal(a, b)
