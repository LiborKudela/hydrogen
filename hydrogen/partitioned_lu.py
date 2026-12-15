"""Sparse LU in independent parts, refactored and solved on several threads.

Large networks fall apart into pieces that meet in few unknowns (a pipe cut
at one cell, a branch at its junction).  `PartitionedLU` finds such cuts once
per sparsity pattern, then

1. eliminates the inside of every part on its own thread, cheapest safe
   pivot first (Markowitz), which also leaves less fill than the column
   ordering of SuperLU: a property or a face value with one consumer costs
   next to nothing, as if it had been substituted by hand;
2. solves the small dense system of the cut unknowns (with pivoting).

The number of parts depends on the size only, never on the threads, so
results are the same for every thread count.  The interface is the one of
`hydrogen.sparse_lu.RefactorLU`; `try_partition` says when it is used.
"""
import heapq

import numpy as np
import numba as nb
import scipy.sparse as _sp
import scipy.sparse.linalg as _spla
from scipy.linalg import lapack as _lapack

from . import parallel as _parallel
from .sparse_lu import MIN_UNKNOWNS

#: Smallest |pivot| / (largest |entry| of its column) when choosing pivots,
#: tried in turn.  Looser pivots save little fill, and along a chain of
#: thousands of cells their growth multiplies up (1e-2 on the 10,000-cell
#: front: every pivot accepted, solution off by 1e83).
ORDER_TOLS = (0.1, 0.5)
#: Largest backward error of the test solve after every factorisation.
CHECK_TOL = 1e-6
#: Smallest pivot accepted when refactoring (relative to its column).  Loose:
#: the test solve is the judge.
PIVOT_TOL = 1e-10
#: Largest dense system of cut unknowns.
MAX_CUT = 500


def n_parts(n):
    """Parts for ``n`` unknowns: 4 from 50k on, one per 60k above 240k."""
    return int(max(min(4, n // MIN_UNKNOWNS), min(16, n // 60000), 1))


@nb.njit(cache=True, nogil=True)
def _markowitz(n, Ap, Ai, Ax, tau, max_nnz):
    """Pivot sequence (rows, columns) of the ``n`` columns of a matrix whose
    rows ``>= n`` may not be pivots.  A column without an acceptable pivot is
    left out; with more than ``max_nnz`` stored entries it gives up (returns
    a first row of -1)."""
    nnz = Ap[n]
    big = np.int64(1) << 60
    ci = np.empty(3 * nnz + 16 * n + 16, np.int32)
    cx = np.empty(ci.size)
    cs = np.zeros(n, np.int64); cl = np.zeros(n, np.int64); cc = np.zeros(n, np.int64)
    rs = np.zeros(n, np.int64); rl = np.zeros(n, np.int64); rc = np.zeros(n, np.int64)
    nrow = n
    for p in range(nnz):
        if Ai[p] < n:
            rl[Ai[p]] += 1
        nrow = max(nrow, Ai[p] + 1)
    rt = 0
    for i in range(n):
        rs[i] = rt; rc[i] = rl[i] + 6; rt += rc[i]; rl[i] = 0
    rj = np.empty(2 * rt + 16, np.int32)
    ct = 0
    for j in range(n):
        cs[j] = ct
        for p in range(Ap[j], Ap[j + 1]):      # zeros count: they may fill in later
            i = Ai[p]
            ci[ct + cl[j]] = i; cx[ct + cl[j]] = Ax[p]; cl[j] += 1
            if i < n:
                rj[rs[i] + rl[i]] = j; rl[i] += 1
        cc[j] = cl[j] + 6; ct += cc[j]
    mark = np.full(nrow, -1, np.int64)
    done = np.zeros(n, np.bool_)
    pr = np.empty(n, np.int64); pc = np.empty(n, np.int64); k = 0
    h = [(np.int64(0), np.int64(j)) for j in range(n)]
    while len(h):
        c0, j = heapq.heappop(h)
        if done[j]:
            continue
        s0 = cs[j]; e0 = s0 + cl[j]
        mx = 0.0
        for p in range(s0, e0):
            mx = max(mx, abs(cx[p]))
        b = big; i = -1; pv = 0.0
        for p in range(s0, e0):
            ii = ci[p]; a = abs(cx[p])
            if ii < n and a > 0.0 and a >= tau * mx and (
                    rl[ii] < b or (rl[ii] == b and a > abs(pv))):
                b = rl[ii]; i = ii; pv = cx[p]
        cost = (cl[j] - 1) * (b - 1) if i >= 0 else big
        if cost > c0:
            heapq.heappush(h, (cost, j))
            continue
        if i < 0:
            continue
        done[j] = True
        pr[k] = i; pc[k] = j; k += 1
        for p in range(s0, e0):                # column j leaves the row lists
            a = ci[p]
            if a < n:
                for q in range(rs[a], rs[a] + rl[a]):
                    if rj[q] == j:
                        rl[a] -= 1; rj[q] = rj[rs[a] + rl[a]]
                        break
        for q in range(rs[i], rs[i] + rl[i]):
            c = rj[q]
            s = cs[c]; at = -1
            for p in range(s, s + cl[c]):
                mark[ci[p]] = p
                if ci[p] == i:
                    at = p
            u = cx[at] / pv
            for p in range(s0, e0):
                a = ci[p]
                if a == i:
                    continue
                if mark[a] >= 0:
                    cx[mark[a]] -= cx[p] * u
                    continue
                if cl[c] == cc[c]:             # full: move the column to the end
                    size = 2 * cc[c]
                    if ct + size > max_nnz:
                        pr[0] = -1
                        return pr[:1], pc[:1]
                    if ct + size > ci.size:
                        ci = np.concatenate((ci, np.empty(ci.size + size, np.int32)))
                        cx = np.concatenate((cx, np.empty(cx.size + size)))
                    for t in range(cl[c]):
                        ci[ct + t] = ci[s + t]; cx[ct + t] = cx[s + t]
                        mark[ci[ct + t]] = ct + t
                    at += ct - s
                    s = ct; cs[c] = ct; cc[c] = size; ct += size
                t = s + cl[c]
                ci[t] = a; cx[t] = -cx[p] * u; mark[a] = t; cl[c] += 1
                if a < n:
                    if rl[a] == rc[a]:
                        size = 2 * rc[a]
                        if rt + size > rj.size:
                            rj = np.concatenate((rj, np.empty(rj.size + size, np.int32)))
                        for t in range(rl[a]):
                            rj[rt + t] = rj[rs[a] + t]
                        rs[a] = rt; rc[a] = size; rt += size
                    rj[rs[a] + rl[a]] = c; rl[a] += 1
            for p in range(s, s + cl[c]):
                mark[ci[p]] = -1
            last = s + cl[c] - 1               # the pivot row leaves the column
            ci[at] = ci[last]; cx[at] = cx[last]; cl[c] -= 1
            heapq.heappush(h, (np.int64(0), np.int64(c)))
        rl[i] = 0
    return pr[:k], pc[:k]


@nb.njit(cache=True, nogil=True)
def _components(n, Gp, Gi, sep):
    """Component of every vertex outside ``sep``, and the component sizes."""
    lab = np.full(n, -1, np.int64); size = np.zeros(n, np.int64)
    st = np.empty(n, np.int64); nc = 0
    for s in range(n):
        if sep[s] or lab[s] >= 0:
            continue
        top = 0; st[0] = s; lab[s] = nc
        while top >= 0:
            v = st[top]; top -= 1; size[nc] += 1
            for p in range(Gp[v], Gp[v + 1]):
                w = Gi[p]
                if not sep[w] and lab[w] < 0:
                    lab[w] = nc; top += 1; st[top] = w
        nc += 1
    return lab, size[:nc].copy()


@nb.njit(cache=True, nogil=True)
def _cut(n, Gp, Gi, sep, lab, c, size):
    """Split component ``c`` (vertices numbered in an elimination order with
    little symmetric fill): the outside neighbours of one elimination
    subtree join ``sep``.  Takes the smallest such boundary among subtrees
    of a third to two thirds of the component (else the one nearest to
    half); returns its size, 0 when there is nothing to split."""
    parent = np.full(n, -1, np.int64); anc = np.full(n, -1, np.int64)
    first = np.full(n, -1, np.int64); nxt = np.full(n, -1, np.int64)
    wt = np.zeros(n, np.int64)
    for v in range(n):
        if lab[v] != c:
            continue
        for p in range(Gp[v], Gp[v + 1]):
            w = Gi[p]
            if w < v and lab[w] == c:
                while anc[w] != -1 and anc[w] != v:
                    up = anc[w]; anc[w] = v; w = up
                if anc[w] == -1:
                    anc[w] = v; parent[w] = v
    near = -1; off = np.int64(1) << 60
    for v in range(n):
        if lab[v] != c:
            continue
        wt[v] += 1
        if parent[v] >= 0:
            wt[parent[v]] += wt[v]
            nxt[v] = first[parent[v]]; first[parent[v]] = v
            if abs(2 * wt[v] - size) < off:
                off = abs(2 * wt[v] - size); near = v
    if near < 0:
        return 0
    cand = [near]
    for v in range(n):
        if (lab[v] == c and parent[v] >= 0 and 3 * wt[v] >= size
                and 3 * wt[v] <= 2 * size and len(cand) < 25):
            cand.append(v)
    mark = np.zeros(n, np.int64); st = np.empty(n, np.int64)
    best = np.empty(0, np.int64)
    for it in range(len(cand)):
        inside = 2 * it + 1                    # marks: inside, boundary
        m = 1; st[0] = cand[it]; q = 0
        while q < m:
            x = st[q]; q += 1; mark[x] = inside
            y = first[x]
            while y >= 0:
                st[m] = y; m += 1; y = nxt[y]
        found = [np.int64(0) for _ in range(0)]
        for q in range(m):
            for p in range(Gp[st[q]], Gp[st[q] + 1]):
                w = Gi[p]
                if lab[w] == c and mark[w] < inside:
                    mark[w] = inside + 1; found.append(np.int64(w))
        if it == 0 or len(found) < best.size:
            best = np.array(found)
    for w in best:
        sep[w] = True
    return best.size


@nb.njit(cache=True, nogil=True)
def _pattern(m, nc, Bp, Bi):
    """Fill patterns of one part: L (rows below the diagonal, cut rows
    ``>= m`` included) of its ``m`` columns, U (above the diagonal, rows
    ``< m``) of its ``m`` columns and of the ``nc - m`` cut columns."""
    Lp = np.zeros(m + 1, np.int64); Up = np.zeros(nc + 1, np.int64)
    Li = np.empty(max(3 * Bp[nc], 16), np.int32); Ui = np.empty(Li.size, np.int32)
    mark = np.full(nc, -1, np.int64)
    st = np.empty(nc, np.int64); pos = np.empty(nc, np.int64); reach = np.empty(nc, np.int64)
    nl = 0; nu = 0
    for j in range(nc):
        lim = min(j, m)                        # columns of L to the left
        nr = 0
        for p in range(Bp[j], Bp[j + 1]):
            i0 = Bi[p]
            if mark[i0] == j:
                continue
            top = 0; st[0] = i0; mark[i0] = j
            pos[0] = Lp[i0] if i0 < lim else 0
            while top >= 0:
                k = st[top]; pushed = False
                if k < lim:
                    q = pos[top]
                    while q < Lp[k + 1]:
                        i = Li[q]; q += 1
                        if mark[i] != j:
                            pos[top] = q; mark[i] = j
                            top += 1; st[top] = i
                            pos[top] = Lp[i] if i < lim else 0
                            pushed = True
                            break
                if not pushed:
                    reach[nr] = k; nr += 1; top -= 1
        while nu + nr > Ui.size:
            Ui = np.concatenate((Ui, np.empty(Ui.size, np.int32)))
        while nl + nr > Li.size:
            Li = np.concatenate((Li, np.empty(Li.size, np.int32)))
        for i in np.sort(reach[:nr]):
            if i < lim:
                Ui[nu] = i; nu += 1
            elif i > j and j < m:
                Li[nl] = i; nl += 1
        Up[j + 1] = nu
        if j < m:
            Lp[j + 1] = nl
    return Lp, Li[:nl].copy(), Up, Ui[:nu].copy()


@nb.njit(cache=True, nogil=True)
def _factor(m, nc, Bp, Bi, src, w, data, Lp, Li, Lx, Up, Ui, Ux, D, C, tau):
    """Numbers of one part (entry ``p`` is ``data[src[p]] * w[p]``): L, U,
    the inverted pivots ``D``, and ``C[s]``, its change of cut column ``s``.
    False when a pivot is below ``tau`` times its column."""
    x = np.zeros(nc)
    for j in range(nc):
        for p in range(Bp[j], Bp[j + 1]):
            x[Bi[p]] = data[src[p]] * w[p]
        for q in range(Up[j], Up[j + 1]):
            k = Ui[q]
            xk = x[k]; Ux[q] = xk; x[k] = 0.0
            if xk != 0.0:
                for t in range(Lp[k], Lp[k + 1]):
                    x[Li[t]] -= Lx[t] * xk
        if j >= m:
            for i in range(m, nc):
                C[j - m, i - m] = x[i]; x[i] = 0.0
            continue
        d = x[j]; x[j] = 0.0
        top = abs(d)
        for t in range(Lp[j], Lp[j + 1]):
            a = abs(x[Li[t]])
            if a > top:
                top = a
        if not (abs(d) > 0.0 and abs(d) >= tau * top and np.isfinite(d)):
            return False
        inv = 1.0 / d
        D[j] = inv
        for t in range(Lp[j], Lp[j + 1]):
            Lx[t] = x[Li[t]] * inv; x[Li[t]] = 0.0
    return True


@nb.njit(cache=True, nogil=True)
def _forward(m, Lp, Li, Lx, rows, dr, b, x):
    """``x[:m]``: L^-1 of the part's right-hand side; ``x[m:]``: its change
    of the cut rows."""
    for k in range(m):
        x[k] = dr[rows[k]] * b[rows[k]]
    x[m:] = 0.0
    for j in range(m):
        xj = x[j]
        if xj != 0.0:
            for t in range(Lp[j], Lp[j + 1]):
                x[Li[t]] -= Lx[t] * xj


@nb.njit(cache=True, nogil=True)
def _backward(m, nc, Up, Ui, Ux, D, cols, dc, xc, x, out):
    """Back substitution of one part with the cut unknowns ``xc`` known."""
    for j in range(nc - 1, -1, -1):
        if j >= m:
            xj = xc[j - m]
        else:
            xj = x[j] * D[j]
            out[cols[j]] = dc[cols[j]] * xj
        if xj != 0.0:
            for q in range(Up[j], Up[j + 1]):
                x[Ui[q]] -= Ux[q] * xj


@nb.njit(cache=True, nogil=True)
def _times(j0, j1, n, Ap, Ai, src, w, data, x):
    """``A[:, j0:j1] x[j0:j1]`` for entries ``data[src[p]] * w[p]``."""
    y = np.zeros(n)
    for j in range(j0, j1):
        xj = x[j]
        for p in range(Ap[j], Ap[j + 1]):
            y[Ai[p]] += data[src[p]] * w[p] * xj
    return y


def _take_columns(Ap, cols):
    """Positions in ``A.data`` of the entries of ``cols``, and their pointer."""
    size = Ap[cols + 1] - Ap[cols]
    ptr = np.concatenate(([0], np.cumsum(size)))
    return np.repeat(Ap[cols] - ptr[:-1], size) + np.arange(ptr[-1]), ptr


class PartitionedLU:
    """LU of the CSC matrix ``A`` in parts (see the module text).

    ``pairs``: ``(rows, columns)`` of a stable pivot sequence of ``A``, for
    example SuperLU's.  ``ok`` is False when the matrix does not split, the
    factors would hold more than ``max_fill`` entries, or a pivot failed.
    The set-up runs on the calling thread alone (`hydrogen.numerics` gives it
    a spare one); refactorisations and solves use the thread budget."""

    def __init__(self, A, pairs, max_fill, order_tol=ORDER_TOLS[0], tau=PIVOT_TOL):
        n = self.n = A.shape[0]
        self.indptr, self.indices, self.tau = A.indptr, A.indices, float(tau)
        self.dr = self.dc = np.ones(n)
        self.w = None
        self._gather = None
        self.ok = False
        self.solves = self.misses = self.next_try = 0
        self.parked = self.partition = None
        self._map = lambda fn, k: [fn(i) for i in range(k)]
        Ap = A.indptr.astype(np.int64); Ai = A.indices
        owner_r, owner_c, k = self._split(Ap, Ai, pairs, n_parts(n))
        if owner_r is None:
            return
        orders = self._map(
            lambda p: self._order(Ap, Ai, A.data, owner_r, owner_c, p, 4 * max_fill,
                                  order_tol), k)
        if any(o is None for o in orders):
            return
        cut_r = np.ones(n, bool); cut_c = np.ones(n, bool)
        for rows, cols in orders:
            cut_r[rows] = False; cut_c[cols] = False
        self.cut_rows = np.flatnonzero(cut_r); self.cut_cols = np.flatnonzero(cut_c)
        nk = self.n_cut = self.cut_rows.size
        if nk > MAX_CUT:
            return
        self.parts = self._map(lambda p: self._build(Ap, Ai, *orders[p]), k)
        # entries of the cut block itself (Fortran order)
        src, ptr = _take_columns(Ap, self.cut_cols)
        at = np.full(n, -1, np.int64); at[self.cut_rows] = np.arange(nk)
        i = at[Ai[src]]; col = np.repeat(np.arange(nk), np.diff(ptr))
        self.cut_at, self.cut_src = (i + nk * col)[i >= 0], src[i >= 0]
        self.fill = sum(p["Li"].size + p["Ui"].size + p["m"] for p in self.parts) + nk * nk
        if self.fill > max_fill:
            return
        self.set_scaling(self.dr, self.dc)
        self.ok = self.refactor_scaled(A.data)
        self._map = _parallel.map_parts

    @staticmethod
    def _split(Ap, Ai, pairs, k):
        """Part of every row and column (``k``: cut), and the part count."""
        n = Ap.size - 1
        if k < 2:
            return np.zeros(n, np.int64), np.zeros(n, np.int64), 1
        vr = np.empty(n, np.int64); vc = np.empty(n, np.int64)
        vr[pairs[0]] = np.arange(n); vc[pairs[1]] = np.arange(n)
        a = vr[Ai]; b = np.repeat(vc, np.diff(Ap))
        G = _sp.csc_matrix((np.ones(2 * a.size), (np.concatenate((a, b)), np.concatenate((b, a)))),
                           shape=(n, n))
        G.data[:] = 1e-3
        q = _spla.splu((G + _sp.diags(np.full(n, 1e3))).tocsc(), permc_spec="MMD_AT_PLUS_A",
                       diag_pivot_thresh=0.0, options={"SymmetricMode": True}).perm_c
        vr = q[vr]; vc = q[vc]
        o = np.argsort(q)
        G = G[o][:, o].tocsc()
        Gp = G.indptr.astype(np.int64); Gi = G.indices.astype(np.int32)
        sep = np.diff(Gp) > max(1000, 20 * n ** 0.5)     # hubs never help a cut
        for _ in range(8 * k):
            lab, size = _components(n, Gp, Gi, sep)
            c = int(np.argmax(size))
            if size[c] <= 0.6 * n / k or sep.sum() > MAX_CUT:
                break
            if not _cut(n, Gp, Gi, sep, lab, c, size[c]):
                break
        if sep.sum() > MAX_CUT:
            return None, None, 0
        lab, size = _components(n, Gp, Gi, sep)
        load = np.zeros(k, np.int64); own = np.empty(size.size, np.int64)
        for c in np.argsort(-size, kind="stable"):       # largest piece first
            p = int(np.argmin(load)); own[c] = p; load[p] += size[c]
        if load.max() > 0.6 * n:
            return None, None, 0
        part = np.where(sep, k, own[np.maximum(lab, 0)])
        return part[vr], part[vc], k

    @staticmethod
    def _order(Ap, Ai, Ax, owner_r, owner_c, p, max_nnz, tol):
        """Pivot rows and columns of part ``p`` (None: too much fill)."""
        rows = np.flatnonzero(owner_r == p); cols = np.flatnonzero(owner_c == p)
        src, ptr = _take_columns(Ap, cols)
        # cut rows keep distinct numbers behind the part's own
        others = np.unique(Ai[src][owner_r[Ai[src]] != p])
        at = np.empty(Ap.size - 1, np.int32)
        at[rows] = np.arange(rows.size); at[others] = rows.size + np.arange(others.size)
        pr, pc = _markowitz(rows.size, ptr, at[Ai[src]], Ax[src], tol, max_nnz)
        if pr.size and pr[0] < 0:
            return None
        return rows[pr], cols[pc]

    def _build(self, Ap, Ai, rows, cols):
        m, nk = rows.size, self.n_cut
        src, ptr = _take_columns(Ap, np.concatenate((cols, self.cut_cols)))
        at = np.full(self.n, -1, np.int64)
        at[rows] = np.arange(m)
        at[self.cut_rows] = m + np.arange(nk)
        i = at[Ai[src]]
        # a cut column gives the part only the entries in the part's rows
        keep = np.ones(i.size, bool)
        keep[ptr[m]:] = (i[ptr[m]:] >= 0) & (i[ptr[m]:] < m)
        Bp = np.concatenate(([0], np.cumsum(keep)))[ptr]
        Bi = i[keep].astype(np.int32)
        Lp, Li, Up, Ui = _pattern(m, m + nk, Bp, Bi)
        return dict(m=m, rows=rows, cols=cols, Bp=Bp, Bi=Bi, src=src[keep],
                    Lp=Lp, Li=Li, Lx=np.empty(Li.size), Up=Up, Ui=Ui, Ux=np.empty(Ui.size),
                    D=np.empty(m), C=np.zeros((nk, nk)), x=np.empty(m + nk))

    def same_pattern(self, A):
        return (A.shape[0] == self.n
                and (A.indptr is self.indptr or np.array_equal(A.indptr, self.indptr))
                and (A.indices is self.indices or np.array_equal(A.indices, self.indices)))

    def set_scaling(self, dr, dc):
        """Keep ``(dr, dc)`` for `refactor_scaled`."""
        self.dr, self.dc = dr, dc
        w = self.w = dr[self.indices] * np.repeat(dc, np.diff(self.indptr))
        for p in self.parts:
            p["w"] = w[p["src"]]
        self.cut_w = w[self.cut_src]

    def refactor_scaled(self, values, perm=None):
        """Refactor ``diag(dr) A diag(dc)`` for ``A.data = values[perm]``."""
        if self._gather is None or self._gather[0] is not perm:
            take = (lambda s: s) if perm is None else (
                lambda s: np.ascontiguousarray(np.asarray(perm, dtype=np.int64)[s]))
            self._gather = (perm, [take(p["src"]) for p in self.parts], take(self.cut_src),
                            take(np.arange(self.indices.size)))
        _, srcs, cut_src, every = self._gather
        values = np.ascontiguousarray(values, dtype=float)
        nk = self.n_cut

        def one(k):
            p = self.parts[k]
            return _factor(p["m"], p["m"] + nk, p["Bp"], p["Bi"], srcs[k], p["w"], values,
                           p["Lp"], p["Li"], p["Lx"], p["Up"], p["Ui"], p["Ux"], p["D"],
                           p["C"], self.tau)
        self.ok = all(self._map(one, len(self.parts)))
        if self.ok and nk:
            S = np.zeros(nk * nk)
            S[self.cut_at] = values[cut_src] * self.cut_w
            S = S.reshape(nk, nk)                        # row s: cut column s
            for p in self.parts:
                S += p["C"]
            lu, piv, info = _lapack.dgetrf(S.T, overwrite_a=1)
            self._cut_lu = (lu, piv)
            self.ok = info == 0 and bool(np.isfinite(lu).all())
        if self.ok:
            # fixed pivots can each pass and still lose all accuracy together
            one_v = np.ones(self.n)
            b = self._product(values, every, one_v)
            x = self.solve(b, one_v, one_v)
            if not np.abs(x - 1.0).max() <= CHECK_TOL:
                # inaccurate factors, or an ill-conditioned matrix (fine):
                # the residual tells (scaled entries are at most about 1)
                r = b - self._product(values, every, x)
                self.ok = bool(np.abs(r).max() <= CHECK_TOL * (1.0 + np.abs(x).max()))
        return self.ok

    def _product(self, values, src, x):
        """``A x`` for the scaled matrix."""
        k, n = len(self.parts), self.n
        return sum(self._map(
            lambda i: _times(i * n // k, (i + 1) * n // k, n, self.indptr, self.indices,
                             src, self.w, values, x), k))

    def solve(self, b, dr, dc):
        b = np.ascontiguousarray(b, dtype=float).reshape(-1)
        nk, parts = self.n_cut, self.parts
        out = np.empty(self.n)

        def forward(k):
            p = parts[k]
            _forward(p["m"], p["Lp"], p["Li"], p["Lx"], p["rows"], dr, b, p["x"])
        self._map(forward, len(parts))
        xc = dr[self.cut_rows] * b[self.cut_rows]
        if nk:
            for p in parts:
                xc += p["x"][p["m"]:]
            xc = _lapack.dgetrs(*self._cut_lu, xc)[0]
            out[self.cut_cols] = dc[self.cut_cols] * xc

        def backward(k):
            p = parts[k]
            _backward(p["m"], p["m"] + nk, p["Up"], p["Ui"], p["Ux"], p["D"], p["cols"], dc,
                      xc, p["x"], out)
        self._map(backward, len(parts))
        return out


def try_partition(plain, A):
    """A `PartitionedLU` of ``A`` with the pivots of the `RefactorLU`
    ``plain`` as its start, or None when it would not be cheaper."""
    rows = np.empty(plain.n, np.int64)
    rows[plain.rowpos] = np.arange(plain.n)
    for tol in ORDER_TOLS:
        lu = PartitionedLU(A, (rows, plain.colorder), plain.Li.size + plain.Ui.size, tol)
        if lu.ok:
            return lu
    return None
