"""LU in parts (`hydrogen.partitioned_lu`) and its hand-over in
`hydrogen.numerics.equilibrated_splu`."""
import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("numba")
from hydrogen import numerics, parallel, sparse_lu                  # noqa: E402
from hydrogen.partitioned_lu import PartitionedLU, n_parts, try_partition  # noqa: E402
from hydrogen.sparse_lu import RefactorLU                            # noqa: E402

N = 52_000


@pytest.fixture(autouse=True)
def _restore_threads():
    before = parallel.threads()
    yield
    parallel.set_threads(before)


def _network(n=N, seed=0, branches=8):
    """Chains of small blocks that hang on one trunk, values at random."""
    rng = np.random.default_rng(seed)
    i = np.arange(n)
    rows, cols = [i], [i]
    for k in (1, 2, 5):
        rows += [i[k:], i[:-k]]
        cols += [i[:-k], i[k:]]
    keep = [np.ones(r.size, bool) for r in rows]
    for b in range(1, branches):                     # cut the chain, rewire the start
        at = b * n // branches
        for q in range(1, len(rows)):
            keep[q] &= ~((np.minimum(rows[q], cols[q]) < at) & (np.maximum(rows[q], cols[q]) >= at))
        rows.append(np.array([at, 10 * b])); cols.append(np.array([10 * b, at]))
        keep.append(np.ones(2, bool))
    r = np.concatenate([a[k] for a, k in zip(rows, keep)])
    c = np.concatenate([a[k] for a, k in zip(cols, keep)])
    A = sp.csc_matrix((rng.uniform(-1.0, 1.0, r.size), (r, c)), shape=(n, n))
    A = sp.csc_matrix(A + sp.diags(np.full(n, 3.0)))
    A.sort_indices()
    return A


def _change(A, size=1e-2):
    B = A.copy()
    B.data = A.data * (1.0 + size * np.sin(np.arange(A.nnz)))
    return B


def test_solves_accurately_and_the_same_on_any_thread_count():
    A = _network()
    lu = try_partition(RefactorLU(A), A)
    assert lu is not None and len(lu.parts) == n_parts(N) == 4
    assert 0 < lu.n_cut < 200
    b = np.cos(np.arange(N))
    dr, dc = np.linspace(1, 2, N), np.linspace(2, 1, N)
    A2, seen = _change(A), []
    for t in (1, 2, 3, 6):
        parallel.set_threads(t)
        assert lu.refactor_scaled(A2.data)
        x = lu.solve(b, np.ones(N), np.ones(N))
        assert np.abs(A2 @ x - b).max() < 1e-12
        seen.append(x)
    for x in seen[1:]:
        np.testing.assert_array_equal(x, seen[0])
    # with a kept scaling: the factors are those of diag(dr) A diag(dc)
    lu.set_scaling(dr, dc)
    assert lu.refactor_scaled(A2.data)
    assert np.abs(A2 @ lu.solve(b, dr, dc) - b).max() < 1e-12


def test_gathered_values_give_the_same_factors():
    A = _network(n=20_000)
    lu = try_partition(RefactorLU(A), A)
    b = np.ones(20_000)
    one = np.ones(20_000)
    x = lu.solve(b, one, one)
    perm = np.random.default_rng(1).permutation(A.nnz)
    values = np.empty(A.nnz)
    values[perm] = A.data
    assert lu.refactor_scaled(values, perm)
    np.testing.assert_array_equal(lu.solve(b, one, one), x)


def test_growth_along_a_chain_is_caught():
    """Every pivot passes its own test, yet the factors are useless."""
    n = 20_000
    A = sp.csc_matrix(sp.diags([np.full(n, 0.02), np.full(n - 1, 0.1), np.full(n - 1, 1e-9)],
                               [0, -1, 1]))
    A.sort_indices()
    i = np.arange(n)
    lu = PartitionedLU(A, (i, i), 100 * A.nnz)
    # usable factors, or an honest "no"
    if lu.ok:
        b = A @ np.ones(n)
        x = lu.solve(b, np.ones(n), np.ones(n))
        assert np.abs(A @ x - b).max() <= 1e-7 * (1.0 + np.abs(x).max())
    good = _network(n=n)
    lu = try_partition(RefactorLU(good), good)
    bad = good.copy()
    bad.data[:] = 0.0
    assert not lu.refactor_scaled(bad.data)


def test_a_matrix_that_does_not_split_is_left_alone():
    n = 13_000
    A = sp.random(n, n, density=4.0 / n, random_state=3, format="csc")
    A = sp.csc_matrix(A + sp.diags(np.full(n, 5.0)))
    A.sort_indices()
    i = np.arange(n)
    # far too little room: gives up instead of filling the memory
    lu = PartitionedLU(A, (i, i), A.nnz)
    assert not lu.ok


def test_hand_over_happens_at_a_fixed_solve_count(monkeypatch):
    monkeypatch.setattr(sparse_lu, "MIN_SOLVES", 5)
    monkeypatch.setattr(sparse_lu, "SETUP_SOLVES", 4)
    A, b = _network(), np.ones(N)

    def run(threads):
        parallel.set_threads(threads)
        before = dict(numerics._LU_STATS)
        solve, kinds, xs = numerics.equilibrated_splu(A), [], []
        for k in range(6):
            Ak = _change(A, 1e-3 * (k + 1))
            solve = numerics.equilibrated_splu(Ak, reuse=solve)
            kinds.append(type(solve.factor).__name__)
            for _ in range(3):
                xs.append(solve(b))
            assert np.abs(Ak @ xs[-1] - b).max() < 1e-10
        return kinds, xs, numerics._LU_STATS["partitioned"] - before["partitioned"]
    kinds, xs, count = run(4)
    assert count == 1
    assert kinds == ["RefactorLU"] * 3 + ["PartitionedLU"] * 3
    again = run(2)
    assert again[0] == kinds
    for a, c in zip(xs, again[1]):
        np.testing.assert_array_equal(a, c)
    # one thread: nothing to gain
    assert run(1)[2] == 0


def test_lost_pivots_fall_back_to_superlu(monkeypatch):
    monkeypatch.setattr(sparse_lu, "MIN_SOLVES", 1)
    monkeypatch.setattr(sparse_lu, "SETUP_SOLVES", 1)
    parallel.set_threads(2)
    A, b = _network(), np.ones(N)
    solve = numerics.equilibrated_splu(A)
    for _ in range(3):
        solve(b), solve(b)
        solve = numerics.equilibrated_splu(_change(A), reuse=solve)
    assert isinstance(solve.factor, PartitionedLU)
    B = A.copy()
    B.data = np.random.default_rng(9).uniform(-1.0, 1.0, A.nnz)
    d = B.indices == np.repeat(np.arange(N), np.diff(B.indptr))
    B.data[d] = np.where(np.arange(N) % 2, 0.0, 3.0)     # half of the diagonal gone
    solve = numerics.equilibrated_splu(B, reuse=solve)
    x = solve(b)
    assert np.abs(B @ x - b).max() < 1e-6 * (1.0 + np.abs(x).max())


def test_a_missed_matrix_does_not_lose_the_partition(monkeypatch):
    """`initialise` factors a few matrices without time-step terms; the
    partitioned LU must be back for the run that follows."""
    monkeypatch.setattr(sparse_lu, "MIN_SOLVES", 1)
    monkeypatch.setattr(sparse_lu, "SETUP_SOLVES", 1)
    parallel.set_threads(2)
    A, b = _network(), np.ones(N)
    solve = numerics.equilibrated_splu(A)
    for _ in range(3):
        solve(b), solve(b)
        solve = numerics.equilibrated_splu(_change(A), reuse=solve)
    lu = solve.factor
    assert isinstance(lu, PartitionedLU)
    real = PartitionedLU.refactor_scaled
    monkeypatch.setattr(PartitionedLU, "refactor_scaled", lambda *a, **k: False)
    for _ in range(numerics.MAX_MISSES - 2):
        solve = numerics.equilibrated_splu(_change(A), reuse=solve)
        assert isinstance(solve.factor, RefactorLU)
        assert np.abs(_change(A) @ solve(b) - b).max() < 1e-10
    monkeypatch.setattr(PartitionedLU, "refactor_scaled", real)
    solve = numerics.equilibrated_splu(A, reuse=solve)
    assert solve.factor is lu and lu.misses == 0
    assert np.abs(A @ solve(b) - b).max() < 1e-10
    # one that never fits again is dropped in the end
    monkeypatch.setattr(PartitionedLU, "refactor_scaled", lambda *a, **k: False)
    for _ in range(numerics.MAX_MISSES + 1):
        solve = numerics.equilibrated_splu(_change(A), reuse=solve)
    assert solve.factor.parked is None


def test_a_failed_set_up_keeps_the_old_lu(monkeypatch):
    from hydrogen import partitioned_lu

    def fail(*_args):
        raise RuntimeError("no luck")
    monkeypatch.setattr(partitioned_lu, "try_partition", fail)
    monkeypatch.setattr(sparse_lu, "MIN_SOLVES", 1)
    monkeypatch.setattr(sparse_lu, "SETUP_SOLVES", 1)
    parallel.set_threads(2)
    A, b = _network(n=20_000), np.ones(20_000)
    solve = numerics.equilibrated_splu(A)
    for _ in range(4):
        solve(b), solve(b)
        solve = numerics.equilibrated_splu(_change(A), reuse=solve)
        assert isinstance(solve.factor, RefactorLU)
    assert solve.factor.partition_at == float("inf")     # not tried again


def test_block_sums_do_not_depend_on_threads(monkeypatch):
    monkeypatch.setattr(parallel, "BLOCKS_PAR_MIN", 1)
    v = np.random.default_rng(2).standard_normal(100_001)
    got = []
    for t in (1, 2, 5):
        parallel.set_threads(t)
        got.append(sum(parallel.map_blocks(lambda a, b: float(np.sum(v[a:b] ** 2)), v.size)))
    assert got[0] == got[1] == got[2]
    with pytest.raises(ZeroDivisionError):
        parallel.map_parts(lambda k: 1 // (k - 3), 5)
