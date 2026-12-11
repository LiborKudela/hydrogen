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
#: refactoring with the old pivots; below it SuperLU pivots afresh.
PIVOT_TOL = 1e-3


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
def _numeric(n, Bp, Bi, Bx, Lp, Li, Lx, Up, Ui, Ux, tau):
    """Left-looking LU of B with the given patterns; U's diagonal is the last
    entry of each U column.  Returns False when a pivot is below ``tau``
    times the largest entry of its column (or not finite)."""
    x = np.zeros(n)
    for j in range(n):
        for p in range(Bp[j], Bp[j + 1]):
            x[Bi[p]] = Bx[p]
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
def _solve(n, Lp, Li, Lx, Up, Ui, Ux, rowpos, colorder, b):
    y = np.empty(n)
    for i in range(n):
        y[rowpos[i]] = b[i]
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
        x[colorder[j]] = y[j]
    return x


@nb.njit(cache=True, nogil=True)
def _solve_many(n, Lp, Li, Lx, Up, Ui, Ux, rowpos, colorder, B):
    """`_solve` for the k columns of ``B`` (n x k) at once: one pass over
    the factors, the columns innermost (memory-bound solves share it)."""
    k = B.shape[1]
    Y = np.empty((n, k))
    for i in range(n):
        Y[rowpos[i], :] = B[i, :]
    for j in range(n):
        for t in range(Lp[j], Lp[j + 1]):
            r = Li[t]
            a = Lx[t]
            for c in range(k):
                Y[r, c] -= a * Y[j, c]
    for j in range(n - 1, -1, -1):
        e = Up[j + 1] - 1
        inv = 1.0 / Ux[e]
        for c in range(k):
            Y[j, c] *= inv
        for q in range(Up[j], e):
            r = Ui[q]
            a = Ux[q]
            for c in range(k):
                Y[r, c] -= a * Y[j, c]
    X = np.empty((n, k))
    for j in range(n):
        X[colorder[j], :] = Y[j, :]
    return X


@nb.njit(cache=True, nogil=True)
def _solve_t_many(n, Lp, Li, Lx, Up, Ui, Ux, rowpos, colorder, B):
    """`_solve_t` for the k columns of ``B`` (n x k) at once."""
    k = B.shape[1]
    V = np.empty((n, k))
    for j in range(n):                    # U^T V = C (forward)
        e = Up[j + 1] - 1
        src = colorder[j]
        for c in range(k):
            V[j, c] = B[src, c]
        for q in range(Up[j], e):
            r = Ui[q]
            a = Ux[q]
            for c in range(k):
                V[j, c] -= a * V[r, c]
        inv = 1.0 / Ux[e]
        for c in range(k):
            V[j, c] *= inv
    for j in range(n - 1, -1, -1):        # L^T W = V (backward, unit diagonal)
        for t in range(Lp[j], Lp[j + 1]):
            r = Li[t]
            a = Lx[t]
            for c in range(k):
                V[j, c] -= a * V[r, c]
    X = np.empty((n, k))
    for i in range(n):
        X[i, :] = V[rowpos[i], :]
    return X


@nb.njit(cache=True)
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
    for j in range(n):
        cmax = 0.0
        for p in range(indptr[j], indptr[j + 1]):
            v = data[p] * dr[indices[p]]
            out[p] = v
            if abs(v) > cmax:
                cmax = abs(v)
        dc[j] = 1.0 / (cmax if cmax != 0.0 else 1.0)
        for p in range(indptr[j], indptr[j + 1]):
            out[p] = out[p] * dc[j]
    return out, dr, dc


@nb.njit(cache=True, nogil=True)
def _solve_t(n, Lp, Li, Lx, Up, Ui, Ux, rowpos, colorder, b):
    """Solve ``A^T x = b``: ``B^T w = c`` with ``B^T = U^T L^T``, where
    ``c[j] = b[colorder[j]]`` and ``x[i] = w[rowpos[i]]``."""
    v = np.empty(n)
    for j in range(n):                    # U^T v = c (forward)
        e = Up[j + 1] - 1
        s = b[colorder[j]]
        for q in range(Up[j], e):
            s -= Ux[q] * v[Ui[q]]
        v[j] = s / Ux[e]
    for j in range(n - 1, -1, -1):        # L^T w = v (backward, unit diagonal)
        s = v[j]
        for t in range(Lp[j], Lp[j + 1]):
            s -= Lx[t] * v[Li[t]]
        v[j] = s
    x = np.empty(n)
    for i in range(n):
        x[i] = v[rowpos[i]]
    return x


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
    a pivot is rejected (the factors are then unusable); ``solve(b)``."""

    def __init__(self, A, tau=PIVOT_TOL):
        n = A.shape[0]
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
        self.ok = self.refactor(A.data)

    def same_pattern(self, A):
        return (A.shape[0] == self.n
                and (A.indptr is self.indptr or np.array_equal(A.indptr, self.indptr))
                and (A.indices is self.indices or np.array_equal(A.indices, self.indices)))

    def refactor(self, data):
        Bx = np.ascontiguousarray(data, dtype=float)[self.src]
        self.ok = bool(_numeric(self.n, self.Bp, self.Bi, Bx, self.Lp, self.Li, self.Lx,
                                self.Up, self.Ui, self.Ux, self.tau))
        return self.ok

    def solve(self, b):
        return _solve(self.n, self.Lp, self.Li, self.Lx, self.Up, self.Ui, self.Ux,
                      self.rowpos, self.colorder,
                      np.ascontiguousarray(b, dtype=float).reshape(-1))

    def solve_many(self, B):
        """Solve for the columns of ``B`` (n x k)."""
        return _solve_many(self.n, self.Lp, self.Li, self.Lx, self.Up, self.Ui, self.Ux,
                           self.rowpos, self.colorder,
                           np.ascontiguousarray(B, dtype=float).reshape(self.n, -1))

    def solve_many_t(self, B):
        """Solve ``A^T X = B`` for the columns of ``B`` (n x k)."""
        return _solve_t_many(self.n, self.Lp, self.Li, self.Lx, self.Up, self.Ui, self.Ux,
                             self.rowpos, self.colorder,
                             np.ascontiguousarray(B, dtype=float).reshape(self.n, -1))

    def solve_t(self, b):
        """Solve ``A^T x = b`` with the same factors."""
        return _solve_t(self.n, self.Lp, self.Li, self.Lx, self.Up, self.Ui, self.Ux,
                        self.rowpos, self.colorder,
                        np.ascontiguousarray(b, dtype=float).reshape(-1))
