"""Sparse LU refactorisation with reused pivots (KLU-style), numba.

A Newton Jacobian keeps its sparsity pattern for the whole run, and its
values change slowly.  SuperLU spends most of each factorisation on work
that depends only on the pattern and the pivot order: the column ordering,
the symbolic factorisation and its supernode bookkeeping (on the 72k water
front: 50 ms per factorisation for an L+U with only 1.8x the entries of A).
`RefactorLU` takes the row and column permutations of one SuperLU
factorisation, works out the fill pattern of L and U for them once
(`_symbolic`), and then refactors new values with a plain left-looking
elimination (`_numeric`; 3.3 ms there).  A pivot smaller than `PIVOT_TOL`
times the largest entry of its column (or zero, or not finite) rejects the
refactorisation; the caller then factors afresh with SuperLU, which picks
new pivots.

Imported on demand (numba is optional); see `hydrogen.numerics.equilibrated_splu`.
"""
import numpy as np
import numba as nb
import scipy.sparse.linalg as _spla

#: Smallest accepted |pivot| / (largest |entry| of its column of L) when
#: refactoring with the old pivots; below it SuperLU pivots afresh.  Loose on
#: purpose: the factors only steer Newton (whose residual is exact), and a
#: kept-pivot factorisation that misleads it is dropped when the solve fails
#: (`Model.custom_solve`).  On the water front the rejected pivots sat at
#: 1e-5..1e-4 of their column, and each rejection cost a ~0.3 s SuperLU
#: factorisation at 160k unknowns for no change in the Newton iterations.
PIVOT_TOL = 1e-6

#: `hydrogen.partitioned_lu` takes over from this size: after `MIN_SOLVES`
#: solves with one set of pivots its set-up starts on a spare thread, and the
#: first refactorisation `SETUP_SOLVES` later uses it (waiting if need be).
#: Both are counts, not times: a run gives the same numbers every time.
MIN_UNKNOWNS = 12500
MIN_SOLVES = 30
SETUP_SOLVES = 120


@nb.njit(cache=True)
def _symbolic(n, Bp, Bi):
    """Patterns of L (strictly below the diagonal) and U (incl. diagonal) of
    B = Pr A Pc factored without further pivoting (reach in the graph of L)."""
    Lp = np.zeros(n + 1, np.int64); Up = np.zeros(n + 1, np.int64)
    cap = max(4 * Bp[n], 16)
    Li = np.empty(cap, np.int64); Ui = np.empty(cap, np.int64)
    mark = np.full(n, -1, np.int64)
    stack = np.empty(n, np.int64); pos = np.empty(n, np.int64)
    reach = np.empty(n, np.int64)
    nl = 0; nu = 0
    for j in range(n):
        nr = 0
        for p in range(Bp[j], Bp[j + 1]):
            i0 = Bi[p]
            if mark[i0] == j:
                continue
            # DFS from i0 through L columns k < j
            top = 0; stack[0] = i0; mark[i0] = j
            pos[0] = Lp[i0] if i0 < j else 0
            while top >= 0:
                k = stack[top]
                if k < j:
                    end = Lp[k + 1]
                    q = pos[top]
                    pushed = False
                    while q < end:
                        i = Li[q]; q += 1
                        if mark[i] != j:
                            pos[top] = q
                            mark[i] = j
                            top += 1; stack[top] = i
                            pos[top] = Lp[i] if i < j else 0
                            pushed = True
                            break
                    if pushed:
                        continue
                reach[nr] = k; nr += 1
                top -= 1
        r = np.sort(reach[:nr])
        if mark[j] != j:
            # structurally zero pivot: keep the slot (numeric check rejects)
            r2 = np.empty(nr + 1, np.int64); r2[:nr] = r; r2[nr] = j
            r = np.sort(r2); nr += 1
        for t in range(nr):
            i = r[t]
            if i <= j:
                if nu >= Ui.size:
                    Ui = np.concatenate((Ui, np.empty(Ui.size, np.int64)))
                Ui[nu] = i; nu += 1
            else:
                if nl >= Li.size:
                    Li = np.concatenate((Li, np.empty(Li.size, np.int64)))
                Li[nl] = i; nl += 1
        Lp[j + 1] = nl; Up[j + 1] = nu
    return Lp, Li[:nl].copy(), Up, Ui[:nu].copy()


@nb.njit(cache=True, nogil=True)
def _numeric(n, Bp, Bi, data, src, w, Lp, Li, Lx, Up, Ui, Ux, tau):
    """Left-looking LU of B (entry ``p`` of B is ``data[src[p]] * w[p]``:
    the values in their own order, gathered and scaled) with the given
    patterns; U's diagonal is the last entry of each U column.  Returns False
    when a pivot is below ``tau`` times the largest entry of its column (or
    not finite)."""
    x = np.zeros(n)
    for j in range(n):
        for p in range(Bp[j], Bp[j + 1]):
            x[Bi[p]] = data[src[p]] * w[p]
        for q in range(Up[j], Up[j + 1] - 1):
            k = Ui[q]
            xk = x[k]
            Ux[q] = xk
            x[k] = 0.0
            if xk != 0.0:
                for t in range(Lp[k], Lp[k + 1]):
                    x[Li[t]] -= Lx[t] * xk
        d = x[j]
        x[j] = 0.0
        Ux[Up[j + 1] - 1] = d
        cmax = abs(d)
        for t in range(Lp[j], Lp[j + 1]):
            a = abs(x[Li[t]])
            if a > cmax:
                cmax = a
        if not (abs(d) > 0.0 and abs(d) >= tau * cmax and np.isfinite(d)):
            return False
        inv = 1.0 / d
        for t in range(Lp[j], Lp[j + 1]):
            i = Li[t]
            Lx[t] = x[i] * inv
            x[i] = 0.0
    return True


@nb.njit(cache=True, nogil=True)
def _solve(n, Lp, Li, Lx, Up, Ui, Ux, rowpos, colorder, b, dr, dc):
    """``x = dc * A_s^-1 (dr * b)`` for the factored ``A_s`` (the equilibrated
    matrix ``diag(dr) A diag(dc)``, so ``x = A^-1 b``)."""
    y = np.empty(n)
    for i in range(n):
        y[rowpos[i]] = dr[i] * b[i]
    for j in range(n):
        yj = y[j]
        if yj != 0.0:
            for t in range(Lp[j], Lp[j + 1]):
                y[Li[t]] -= Lx[t] * yj
    for j in range(n - 1, -1, -1):
        e = Up[j + 1] - 1
        yj = y[j] / Ux[e]
        y[j] = yj
        if yj != 0.0:
            for q in range(Up[j], e):
                y[Ui[q]] -= Ux[q] * yj
    x = np.empty(n)
    for j in range(n):
        c = colorder[j]
        x[c] = dc[c] * y[j]
    return x


@nb.njit(cache=True, nogil=True)
def equilibrate_kernel(n, indptr, indices, data):
    """`hydrogen.numerics.equilibrate` on CSC arrays: ``(data_s, dr, dc)``
    (the same operations in the same order as the numpy version)."""
    rmax = np.zeros(n)
    for j in range(n):
        for p in range(indptr[j], indptr[j + 1]):
            a = abs(data[p])
            if a > rmax[indices[p]]:
                rmax[indices[p]] = a
    dr = np.empty(n)
    for i in range(n):
        dr[i] = 1.0 / (rmax[i] if rmax[i] != 0.0 else 1.0)
    out = np.empty(data.size)
    dc = np.empty(n)
    _scale_columns(n, indptr, indices, data, dr, out, dc)
    return out, dr, dc


@nb.njit(cache=True, nogil=True)
def row_scale_range(i0, i1, rowptr, csc_pos, data, dr):
    """Rows ``i0`` to ``i1 - 1`` of `equilibrate_kernel`'s ``dr``, by rows
    through the CSR view of the pattern (``rowptr`` and, per CSR entry, its
    CSC position ``csc_pos``).  A maximum ignores the order of its terms, so
    this matches the column-ordered serial pass bit for bit."""
    for i in range(i0, i1):
        m = 0.0
        for q in range(rowptr[i], rowptr[i + 1]):
            a = abs(data[csc_pos[q]])
            if a > m:
                m = a
        dr[i] = 1.0 / (m if m != 0.0 else 1.0)


@nb.njit(cache=True, nogil=True)
def column_scale_range(j0, j1, indptr, indices, data, dr, out, dc):
    """Columns ``j0`` to ``j1 - 1`` of `equilibrate_kernel`'s ``out``, ``dc``."""
    for j in range(j0, j1):
        _scale_column(j, indptr, indices, data, dr, out, dc)


@nb.njit(cache=True, nogil=True, inline="always")
def _scale_column(j, indptr, indices, data, dr, out, dc):
    cmax = 0.0
    for p in range(indptr[j], indptr[j + 1]):
        v = data[p] * dr[indices[p]]
        out[p] = v
        if abs(v) > cmax:
            cmax = abs(v)
    dc[j] = 1.0 / (cmax if cmax != 0.0 else 1.0)
    for p in range(indptr[j], indptr[j + 1]):
        out[p] = out[p] * dc[j]


@nb.njit(cache=True, nogil=True)
def _scale_columns(n, indptr, indices, data, dr, out, dc):
    for j in range(n):
        _scale_column(j, indptr, indices, data, dr, out, dc)


@nb.njit(cache=True)
def _permute_map(n, Ap, Ai, rowpos, colpos):
    """CSC pattern of B[rowpos[i], colpos[k]] = A[i, k] and, per B entry, the
    index of the A entry it holds."""
    cnt = np.zeros(n + 1, np.int64)
    for k in range(n):
        cnt[colpos[k] + 1] = Ap[k + 1] - Ap[k]
    Bp = np.cumsum(cnt)
    Bi = np.empty(Ap[n], np.int64); src = np.empty(Ap[n], np.int64)
    for k in range(n):
        o = Bp[colpos[k]]
        m = Ap[k + 1] - Ap[k]
        rows = np.empty(m, np.int64)
        for t in range(m):
            rows[t] = rowpos[Ai[Ap[k] + t]]
        order = np.argsort(rows)
        for t in range(m):
            Bi[o + t] = rows[order[t]]
            src[o + t] = Ap[k] + order[t]
    return Bp, Bi, src


class RefactorLU:
    """LU of a CSC matrix with SuperLU's pivots, refactorable in place.

    ``RefactorLU(A)`` factors ``A`` with SuperLU and keeps its permutations
    and the fill pattern; ``refactor(data)`` redoes the numbers for a matrix
    with the SAME pattern (``A.indptr``/``A.indices``) and returns False when
    a pivot is rejected (the factors are then unusable); ``solve(b)``, or
    ``solve(b, dr, dc)`` for a factored equilibrated matrix
    ``diag(dr) A diag(dc)`` (then ``x = A^-1 b``).

    ``set_scaling(dr, dc)`` keeps an equilibration for later
    ``refactor_scaled(values, perm)`` calls: they factor ``diag(dr) A
    diag(dc)`` for ``A.data = values[perm]`` straight from ``values`` (no
    copy into ``A``, no new scaling pass)."""

    def __init__(self, A, tau=PIVOT_TOL):
        n = A.shape[0]
        self.solves = 0             # since these pivots were chosen
        self.partition_at = MIN_SOLVES if n >= MIN_UNKNOWNS else float("inf")
        self.partition = None       # its set-up, once started
        self.parked = None          # a partitioned LU that missed a matrix
        self.next_try = self.misses = 0
        lu = _spla.splu(A)
        self.n, self.tau = n, float(tau)
        self.indptr, self.indices = A.indptr, A.indices
        # SuperLU: B = Pr A Pc, B[perm_r[i], perm_c[k]] = A[i, k]
        self.rowpos = lu.perm_r.astype(np.int64)
        colpos = lu.perm_c.astype(np.int64)
        self.colorder = np.empty(n, np.int64)        # B col j holds A col colorder[j]
        self.colorder[colpos] = np.arange(n)
        self.Bp, self.Bi, self.src = _permute_map(
            n, A.indptr.astype(np.int64), A.indices.astype(np.int64), self.rowpos, colpos)
        self.Lp, self.Li, self.Up, self.Ui = _symbolic(n, self.Bp, self.Bi)
        self.Lx = np.empty(self.Li.size)
        self.Ux = np.empty(self.Ui.size)
        self._unit = np.ones(self.src.size)
        self.dr = self.dc = self.w = None
        self._gather = (None, self.src)       # (perm, perm[src]) of the last refactor_scaled
        self.ok = self.refactor(A.data)

    def same_pattern(self, A):
        return (A.shape[0] == self.n
                and (A.indptr is self.indptr or np.array_equal(A.indptr, self.indptr))
                and (A.indices is self.indices or np.array_equal(A.indices, self.indices)))

    def refactor(self, data):
        return self._refactor(data, self.src, self._unit)

    def set_scaling(self, dr, dc):
        """Keep ``(dr, dc)`` for `refactor_scaled` (entry weights in B's order)."""
        a_col = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(self.indptr))
        self.dr, self.dc = dr, dc
        self.w = dr[self.indices[self.src]] * dc[a_col[self.src]]

    def refactor_scaled(self, values, perm=None):
        """Refactor ``diag(dr) A diag(dc)`` (the kept scaling) for ``A.data
        = values[perm]`` (``values`` itself when ``perm`` is None)."""
        if perm is None:
            src = self.src
        elif self._gather[0] is perm:
            src = self._gather[1]
        else:
            src = np.ascontiguousarray(np.asarray(perm, dtype=np.int64)[self.src])
            self._gather = (perm, src)
        return self._refactor(values, src, self.w)

    def _refactor(self, data, src, w):
        self.ok = bool(_numeric(self.n, self.Bp, self.Bi,
                                np.ascontiguousarray(data, dtype=float), src, w,
                                self.Lp, self.Li, self.Lx, self.Up, self.Ui, self.Ux,
                                self.tau))
        return self.ok

    def solve(self, b, dr=None, dc=None):
        if dr is None:
            dr = dc = np.ones(self.n)
        return _solve(self.n, self.Lp, self.Li, self.Lx, self.Up, self.Ui, self.Ux,
                      self.rowpos, self.colorder,
                      np.ascontiguousarray(b, dtype=float).reshape(-1), dr, dc)
