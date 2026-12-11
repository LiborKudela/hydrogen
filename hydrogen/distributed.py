"""Distributed Newton step for 1-D models (no FEM block) under MPI.

`Model.distribute(comm)` installs `Distributed1DNewton` as the model's
external Newton step (``root._ext_newton``, the same seam the monolithic FEM
coupler uses).  Every rank keeps the full (replicated) state vector and runs
the same step controller in lock step; what is split:

* **evaluation** -- each rank evaluates only the equation rows it owns
  (`Model.make_row_evaluator`: the same compiled templates on every rank, with
  this rank's instance columns);
* **the linear solve** -- ``solver="schur"`` (default): Schur-complement
  substructuring; each rank factors the interior of its piece, the few
  unknowns on the cuts form a small interface system solved on rank 0.
  ``"root"`` (rank 0 factors the gathered Jacobian) is the simple reference.

The Newton step is gathered to every rank (one ``Allgatherv`` of n floats per
iteration), so the replicated state stays bit-identical across ranks and every
rank takes the same branch in the step controller.  Failures (a property
evaluation outside its domain on one rank, a failed solve) are agreed
collectively and surface as `ExternalSolveError`, which Newton treats as
non-convergence at this ``dt``.

Rows are dealt to ranks like this: rows and unknowns are paired by a maximum
matching (equation ``e`` and its unknown share a *position*), connected
components go whole to the least-loaded rank, and a component too large for
one rank is split by METIS (minimal edge cut, balanced by the measured
evaluation cost of every row) -- the cut entries are what the Schur interface
and the communication consist of.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sps


def partition_rows(rows, cols, n, size, rank, weights=None, shares=None):
    """``(eqpos, varpos, lo, hi, counts)``: position of every equation and
    unknown in the distributed numbering (equation ``e`` and its matched
    unknown share a position) and this rank's position range ``[lo, hi)``.
    ``weights`` (per equation) balance evaluation cost instead of row count;
    ``shares`` (per rank, summing to 1; default equal) is the fraction of
    the total weight each rank should get (rank 0 less when it also solves)."""
    from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    pat = sps.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))
    match = np.asarray(maximum_bipartite_matching(pat, perm_type="column"), np.int64)
    free = np.setdiff1d(np.arange(n), match[match >= 0])
    match[match < 0] = free                     # eq -> paired unknown
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    share = (np.full(size, 1.0 / size) if shares is None
             else np.asarray(shares, dtype=float) / np.sum(shares))
    local_order = match                         # order of rows within a rank
    if size == 1:
        owner = np.zeros(n, dtype=np.int64)
    else:
        var_eq = np.empty(n, dtype=np.int64)
        var_eq[match] = np.arange(n)            # unknown -> paired eq
        g = sps.csr_matrix((np.ones(rows.size), (rows, var_eq[cols])), shape=(n, n))
        ncomp, lab = connected_components(g, directed=False)
        sizes = np.bincount(lab, weights=w, minlength=ncomp)
        load = np.zeros(size)
        comp_rank = np.empty(ncomp, dtype=np.int64)
        with np.errstate(divide="ignore", invalid="ignore"):
            for c in np.argsort(-sizes, kind="stable"):
                q = int(np.argmin(np.where(share > 0, (load + sizes[c]) / share, np.inf)))
                comp_rank[c] = q
                load[q] += sizes[c]
        owner = comp_rank[lab]
        target = share * w.sum()
        if np.any(load > 1.1 * target + 1e-12 * w.sum()):
            # a component too large for one rank (a long pipe, a big tree):
            # graph partitioning of the whole system with METIS (minimal
            # edge cut = small Schur interface / little communication),
            # balanced by evaluation cost and the per-rank shares
            sym = (g + g.T).tocsr()
            part = _metis_parts(sym, w, size, share)
            if part is not None:
                owner = part
            else:                   # no METIS: contiguous cut of a BFS order
                from scipy.sparse.csgraph import reverse_cuthill_mckee
                rcm = np.asarray(reverse_cuthill_mckee(sym, symmetric_mode=True),
                                 np.int64)
                rank_in = np.empty(n, dtype=np.int64)
                rank_in[rcm] = np.arange(n)
                local_order = rank_in
                order = np.lexsort((rank_in, lab))
                cw = np.cumsum(w[order]) - 0.5 * w[order]
                owner = np.empty(n, dtype=np.int64)
                bounds = np.cumsum(share)[:-1] * w.sum()
                owner[order] = np.searchsorted(bounds, cw, side="right")
    eqpos = np.empty(n, dtype=np.int64)
    counts = np.bincount(owner, minlength=size)
    starts = np.concatenate([[0], np.cumsum(counts)])
    for q in range(size):
        eqs = np.flatnonzero(owner == q)
        eqs = eqs[np.argsort(local_order[eqs], kind="stable")]
        eqpos[eqs] = starts[q] + np.arange(eqs.size)
    varpos = np.empty(n, dtype=np.int64)
    varpos[match] = eqpos
    return eqpos, varpos, int(starts[rank]), int(starts[rank + 1]), counts


def _metis_lib():
    """The METIS shared library next to this Python (conda / pixi env), or
    None."""
    import ctypes
    import ctypes.util
    import sys
    from pathlib import Path
    cands = [Path(sys.prefix) / "lib" / "libmetis.so",
             Path(sys.prefix) / "lib" / "libmetis.dylib",
             Path(sys.prefix) / "Library" / "bin" / "metis.dll"]
    found = ctypes.util.find_library("metis")
    for c in cands + ([Path(found)] if found else []):
        try:
            return ctypes.CDLL(str(c))
        except OSError:
            continue
    return None


def _metis_parts(sym, w, nparts, share):
    """METIS k-way partition of the symmetric graph ``sym`` (vertex weights
    ``w``, target fractions ``share``); None when METIS is unavailable or
    fails.  Deterministic (default options, fixed seed)."""
    import ctypes
    lib = _metis_lib()
    if lib is None or nparts < 2:
        return None
    n = sym.shape[0]
    A = sym.tocsr().copy()
    A.setdiag(0)
    A.eliminate_zeros()
    xadj = np.ascontiguousarray(A.indptr, dtype=np.int32)
    adjncy = np.ascontiguousarray(A.indices, dtype=np.int32)
    wpos = np.where(w > 0, w, 0.0)
    vwgt = np.ascontiguousarray(
        1 + np.rint(9999.0 * wpos / max(wpos.max(), 1e-300)), dtype=np.int32)
    tp = np.ascontiguousarray(share, dtype=np.float32)
    tp = tp / tp.sum()
    if (tp <= 0).any():            # METIS needs > 0 targets
        tp = np.maximum(tp, 1e-4)
        tp = (tp / tp.sum()).astype(np.float32)
    part = np.zeros(n, dtype=np.int32)
    nvtxs = ctypes.c_int32(n)
    ncon = ctypes.c_int32(1)
    np_ = ctypes.c_int32(nparts)
    objval = ctypes.c_int32(0)
    options = np.zeros(40, dtype=np.int32)
    lib.METIS_SetDefaultOptions(options.ctypes.data_as(ctypes.c_void_p))
    options[8] = 1                 # METIS_OPTION_SEED: reproducible
    ubvec = np.array([1.03], dtype=np.float32)
    P = ctypes.c_void_p
    try:
        ret = lib.METIS_PartGraphKway(
            ctypes.byref(nvtxs), ctypes.byref(ncon), xadj.ctypes.data_as(P),
            adjncy.ctypes.data_as(P), vwgt.ctypes.data_as(P), None, None,
            ctypes.byref(np_), tp.ctypes.data_as(P), ubvec.ctypes.data_as(P),
            options.ctypes.data_as(P), ctypes.byref(objval), part.ctypes.data_as(P))
    except Exception:              # noqa: BLE001
        return None
    if ret != 1:                   # METIS_OK
        return None
    return part.astype(np.int64)


class Distributed1DNewton:
    """External Newton step of a 1-D model split over ``comm`` (see module
    docstring).  ``root._ext_newton`` protocol: `update_delta`, `step_norm`,
    `apply_step` (+ `drop_kept` for the adaptive Jacobian policy).

    ``solver``:

    * ``"schur"`` (default) -- Schur-complement substructuring (see
      `_setup_schur`): each rank factors the interior of its piece, rank 0
      solves the small interface system.  Exact; scales with the ranks.

    * ``"root"`` -- the own rows' residual / Jacobian entries are gathered to
      rank 0, which factors with the serial sparse LU (the same equilibrated
      SuperLU + numba substitution as the serial path) and broadcasts the
      step.  Only the evaluation is parallel; the right choice for 1-D
      networks, whose LU costs about O(n) and is a small part of a step.
    """

    supports_reuse = True        # adaptive Jacobian reuse (kept factorisation)

    def __init__(self, root, comm, solver="schur"):
        if solver not in ("schur", "root"):
            raise ValueError("solver must be 'schur' or 'root'")
        self.root, self.comm, self.solver = root, comm, solver
        n = root.n_v
        self.n = n
        t0 = time.perf_counter()
        # Rank 0 holds the whole plan: it times the rows, partitions, and
        # builds every rank's evaluation plan.  Each rank receives only its
        # own part (its rows' plan, value slots and Jacobian entries), so the
        # other ranks need no global index array (`ModelRuntime` without one).
        part = self._make_parts() if comm.rank == 0 else None
        part = comm.scatter(part, root=0)
        shares = part.pop("shares")
        self._shares = shares
        self.stats_solve_estimate = part.pop("solve_estimate")
        self._eqpos, self._varpos = part.pop("eqpos"), part.pop("varpos")
        self._counts = part.pop("counts")
        starts = np.concatenate([[0], np.cumsum(self._counts)])
        self._lo, self._hi = int(starts[comm.rank]), int(starts[comm.rank + 1])
        own = (self._eqpos >= self._lo) & (self._eqpos < self._hi)
        self._own_eqs = np.flatnonzero(own)
        self._jrows, self._jcols = part.pop("jrows"), part.pop("jcols")
        self._own_nnz_count = int(self._jrows.size)
        nl = self._hi - self._lo
        self._nl = nl
        slots = part.pop("slots")
        self._row_eval = root.make_row_evaluator(None, plan=part)
        self._res_eval = root.make_row_evaluator(None, residual_only=True, plan=part)
        # table-growth probe of the own rows, split as the serial one
        # (`Model._probe_split`): fused templates report their boxes, the
        # others run through their numpy templates
        self._probe_eval, self._probe_fused = root._probe_split(part)
        del part
        # owned variables (the unknowns of this rank's positions); `_pos_var`
        # maps a position to its variable
        self._pos_var = np.empty(n, dtype=np.int64)
        self._pos_var[self._varpos] = np.arange(n)
        self._own_vars = self._pos_var[self._lo:self._hi]       # position order
        self._own_mask = np.zeros(n, dtype=bool)
        self._own_mask[self._own_vars] = True
        self.own_vars = self._own_vars        # `Model.custom_solve` updates these
        self.own_bounds = None                  # `_var_bounds` of the own variables
        b = getattr(root, "_var_bounds", None)
        if b is not None:
            ilo, lo_b, ihi, hi_b = b
            mlo, mhi = self._own_mask[ilo], self._own_mask[ihi]
            self.own_bounds = (ilo[mlo], lo_b[mlo], ihi[mhi], hi_b[mhi])
        self._full_buf = np.empty(n)
        self._setup_halo(slots)
        root.delta_values[:] = 0.0          # only own entries are written
        # extendable property tables: each rank probes its own rows, so the
        # growth must be collective (`TabulatedMedium.grow_to` reduces the
        # requested box over `comm`)
        self._media_comm = []
        for med in root._extendable_media():
            if getattr(med, "comm", None) is None:
                self._media_comm.append(med)
                med.comm = comm
        self._kept_h = None
        self.stats = {"iterations": 0, "t_eval": 0.0, "t_solve": 0.0, "t_factor": 0.0,
                      "t_gather": 0.0,
                      "t_halo": 0.0, "t_reduce": 0.0, "t_sync": 0.0,
                      "t_setup": 0.0, "rows_local": nl, "halo": int(self._recv_idx.size),
                      "factorisations": 0, "reuses": 0,
                      "solve_estimate": self.stats_solve_estimate,
                      "rank0_share": (float(shares[0]) if shares is not None
                                      else 1.0 / comm.size)}
        self._root_active = False       # kept factorisation is the rank-0 LU
        self._schur_singular = False
        # positions moved onto Γ because their interior piece was (near)
        # singular; Γ only grows, so a split that worked keeps working
        self._extra_g = np.zeros(0, dtype=np.int64)
        if solver == "root":
            self._setup_root()
        else:
            self._setup_schur()
        self.stats["t_setup"] = time.perf_counter() - t0

    def _make_parts(self):
        """Rank 0: row weights, partition and every rank's part (see
        `__init__`); one dict per rank for ``comm.scatter``."""
        root, comm, n = self.root, self.comm, self.n
        if getattr(root, "_jac_sparse_rows", None) is None:
            raise RuntimeError("rank 0 needs the full model to distribute")
        rows = np.asarray(root._jac_sparse_rows, dtype=np.int64)
        cols = np.asarray(root._jac_sparse_cols, dtype=np.int64)
        w = _row_weights(root)
        shares, S = None, 0.0
        if self.solver == "root" and comm.size > 1:
            shares, S = self._root_shares(rows, cols, w)
        eqpos, varpos, _lo, _hi, counts = partition_rows(
            rows, cols, n, comm.size, 0, weights=w, shares=shares)
        owner = np.searchsorted(np.cumsum(counts), eqpos, side="right")
        parts = root.row_plans(owner, comm.size)
        for p in parts:
            p.update(eqpos=eqpos, varpos=varpos, counts=counts, shares=shares,
                     solve_estimate=S)
        return parts

    # -- set-up ---------------------------------------------------------------
    def _csc_pattern(self, rows, cols):
        """``(perm, indices, indptr)``: CSC of the Jacobian, ``data =
        jac_values[perm]``."""
        n = self.n
        perm = getattr(self.root, "_jac_csc_perm", None)
        if perm is not None:
            return perm, self.root._jac_csc_indices, self.root._jac_csc_indptr
        A = sps.csc_matrix((np.arange(rows.size, dtype=float) + 1.0, (rows, cols)),
                           shape=(n, n))
        A.sort_indices()
        return np.rint(A.data).astype(np.int64) - 1, A.indices.copy(), A.indptr.copy()

    def _root_shares(self, rows, cols, w):
        """Fraction of the evaluation weight per rank when rank 0 also
        factors / solves: rank 0's linear-solve time per Newton iteration
        ``S`` is measured (one factorisation and one solve of the Jacobian at
        the current state; adaptive policy: a factorisation every ~20
        iterations) and every rank gets ``(W + S) / P`` of work, rank 0's
        evaluation share being what is left after ``S`` (possibly none).
        Rank 0 only; returns ``(shares, S)``."""
        comm, root = self.comm, self.root
        S = 0.0
        from .numerics import equilibrated_splu
        try:
            ev = root.make_row_evaluator(np.arange(self.n))
            with np.errstate(all="ignore"):
                r, jv = ev(np.asarray(root.values, dtype=float))
            perm, indices, indptr = self._csc_pattern(rows, cols)
            A = sps.csc_matrix((jv[perm], indices, indptr), shape=(self.n, self.n))
            t = time.perf_counter()
            solve = equilibrated_splu(A)
            t_fact = time.perf_counter() - t
            solve(r)
            t = time.perf_counter()
            solve(r)
            t_solve = time.perf_counter() - t
            adaptive = root.jacobian_policy == "adaptive"
            S = t_solve + (0.05 * t_fact if adaptive else t_fact)
            if not np.isfinite(S):
                S = 0.0
        except Exception:                        # noqa: BLE001 - estimate only
            S = 0.0
        P = comm.size
        W = float(np.sum(w))
        L = (W + S) / P
        w0 = max(0.0, L - S)
        shares = np.full(P, (W - w0) / (P - 1))
        shares[0] = w0
        return shares / shares.sum(), S

    def _setup_root(self):
        """Gather layout of the rank-0 solve; the global Jacobian pattern is
        needed (and held) on rank 0 only."""
        n = self.n
        self._delta = np.empty(n)
        self._root_ready = True
        if self.comm.rank == 0:
            root = self.root
            rows = np.asarray(root._jac_sparse_rows, dtype=np.int64)
            cols = np.asarray(root._jac_sparse_cols, dtype=np.int64)
            owner = np.searchsorted(np.cumsum(self._counts), self._eqpos, side="right")
            # gather order: rank by rank, each rank's own rows / entries ascending
            self._eq_gather = np.argsort(owner, kind="stable")
            nnz_owner = owner[rows]
            self._nnz_gather = np.argsort(nnz_owner, kind="stable")
            self._nnz_counts = np.bincount(nnz_owner, minlength=self.comm.size)
            self._csc = self._csc_pattern(rows, cols)
            self._r_full = np.empty(n)
            self._jv_full = np.empty(rows.size)
        self._root_lu = None

    def _setup_halo(self, slots):
        """Halo of this rank: the variables its rows read (current or
        previous value) that another rank owns, plus the partner of every
        own differential state / derivative pair (the step controller's
        error estimate pairs them).  Each owner sends exactly what each rank
        needs (`_halo_exchange`); lists are built once here."""
        from mpi4py import MPI
        root, comm, n = self.root, self.comm, self.n
        idx = np.asarray(slots, dtype=np.int64)      # value slots of the own rows
        idx = idx[idx < 2 * n]
        need = [np.where(idx >= n, idx - n, idx)]
        pairs = root._get_diff_var_index_pairs()
        if pairs:
            ps = np.array([a for a, _b in pairs], dtype=np.int64)
            pd = np.array([b for _a, b in pairs], dtype=np.int64)
            need += [pd[self._own_mask[ps]], ps[self._own_mask[pd]]]
        need = np.unique(np.concatenate(need))
        need = need[~self._own_mask[need]]
        bounds = np.cumsum(self._counts)
        owner = np.searchsorted(bounds, self._varpos[need], side="right")
        order = np.argsort(owner, kind="stable")
        self._recv_idx = need[order]                          # by owner, then index
        self._recv_counts = np.bincount(owner, minlength=comm.size).astype(np.int64)
        all_need = comm.allgather(need)
        send = [a[self._own_mask[a]] for a in all_need]       # what each rank needs from me
        self._send_idx = (np.concatenate(send) if send else np.zeros(0, np.int64))
        self._send_counts = np.array([x.size for x in send], dtype=np.int64)
        self._send_displ = np.concatenate([[0], np.cumsum(self._send_counts)[:-1]])
        self._recv_displ = np.concatenate([[0], np.cumsum(self._recv_counts)[:-1]])
        self._recv_buf = np.empty(self._recv_idx.size)
        self._MPI = MPI

    def _halo_exchange(self, x):
        """Bring the halo entries of the variable vector ``x`` up to date
        from their owners (neighbour ranks only)."""
        t0 = time.perf_counter()
        D = self._MPI.DOUBLE
        sb = x[self._send_idx]
        self.comm.Alltoallv([sb, (self._send_counts, self._send_displ), D],
                            [self._recv_buf, (self._recv_counts, self._recv_displ), D])
        x[self._recv_idx] = self._recv_buf
        self.stats["t_halo"] += time.perf_counter() - t0

    def gather(self, x):
        """Full variable vector from the own entries of ``x`` (collective)."""
        self.comm.Allgatherv(np.ascontiguousarray(x[self._own_vars]),
                             [self._full_buf, self._counts.tolist()])
        out = np.empty(self.n)
        out[self._pos_var] = self._full_buf
        return out

    def sync_state(self):
        """Every rank gets the whole current variable vector (once per
        accepted step, `Model.next_step`)."""
        t0 = time.perf_counter()
        v = self.root.values
        v[:self.n] = self.gather(v[:self.n])
        self.stats["t_sync"] += time.perf_counter() - t0

    def own_mask(self, idx=None):
        """Which of the variables ``idx`` (all when None) this rank owns."""
        return self._own_mask if idx is None else self._own_mask[np.asarray(idx)]

    def _reduce(self, x, op):
        t0 = time.perf_counter()
        out = self.comm.allreduce(float(x), op=op)
        self.stats["t_reduce"] += time.perf_counter() - t0
        return out

    def global_norm(self, local_norm):
        """2-norm of a vector whose own entries give ``local_norm`` (the
        delta is zero off the own entries)."""
        if not np.isfinite(local_norm):
            local_norm = np.inf
        return float(np.sqrt(self._reduce(local_norm * local_norm, self._MPI.SUM)))

    def global_min(self, x):
        return self._reduce(x, self._MPI.MIN)

    def global_max(self, x):
        return self._reduce(x if np.isfinite(x) else np.inf, self._MPI.MAX)

    def residual_norm(self):
        """Line-search merit ``||F||`` from the own rows; ``inf`` when any
        rank's state is invalid."""
        try:
            with np.errstate(all="ignore"):
                r = self._res_eval(self.root.values)
            loc = float(np.dot(r, r))
        except Exception:                             # noqa: BLE001 - invalid state
            loc = np.inf
        if not np.isfinite(loc):
            loc = np.inf
        tot = self._reduce(loc, self._MPI.SUM)
        return float(np.sqrt(tot)) if np.isfinite(tot) else np.inf

    def _agree(self, ok):
        from mpi4py import MPI
        return bool(self.comm.allreduce(bool(ok), op=MPI.LAND))

    # -- ext-newton protocol --------------------------------------------------
    def drop_kept(self):
        self._kept_h = None

    def update_delta(self, root):
        from .model import ExternalSolveError
        # Kept Jacobian (adaptive policy): the residual of the own rows only
        # and the kept factorisation.  The decision depends on replicated
        # state only, so every rank takes the same branch.
        kept = self._kept_h is not None and root._kept_jacobian_usable(self._kept_h)
        t0 = time.perf_counter()
        ok = True
        jv = None
        try:
            with np.errstate(all="ignore"):
                if kept:
                    r = self._res_eval(root.values)
                    ok = bool(np.isfinite(r).all())
                else:
                    r, jv = self._row_eval(root.values)
                    ok = bool(np.isfinite(r).all() and np.isfinite(jv).all())
        except Exception:                             # noqa: BLE001 - agreed below
            ok = False
            r = np.full(self._own_eqs.size, np.nan)
            jv = None if kept else np.full(self._own_nnz_count, np.nan)
        self.stats["t_eval"] += time.perf_counter() - t0
        if kept:
            root._jac_fresh = False
            self.stats["reuses"] += 1
        else:
            root._jac_fresh = True
            root._jac_refresh = False
            self.stats["factorisations"] += 1
            self._kept_h = None
        if self.solver == "root" or (kept and self._root_active):
            done = self._step_root(r, jv, ok)
        else:
            done = self._step_schur(r, jv, ok)
            if not kept:
                self._root_active = False
            if not done and not kept and self._schur_singular:
                # Last resort: the interface moves (`_schur_fresh`) did not
                # give regular pieces within `_SCHUR_MAX_MOVES` rounds, or S
                # itself is singular.  Solve this Jacobian whole on rank 0
                # (slow; it fails too if the Jacobian is singular); the next
                # fresh Jacobian tries Schur again.
                if not getattr(self, "_root_ready", False):
                    self._setup_root()
                if not self.stats.get("fallbacks") and self.comm.rank == 0:
                    import warnings
                    warnings.warn("distributed 1-D Newton: Schur split failed "
                                  "after interface moves; solving on rank 0",
                                  RuntimeWarning, stacklevel=2)
                self.stats["fallbacks"] = self.stats.get("fallbacks", 0) + 1
                done = self._step_root(r, jv, ok)
                self._root_active = done
        if not done:
            self._kept_h = None
            raise ExternalSolveError("distributed 1-D Newton step failed "
                                     "(evaluation or linear solve)")
        if not kept and root.jacobian_policy == "adaptive":
            self._kept_h = root._jac_step_h()
        self.stats["iterations"] += 1

    # -- back end: rank 0 solves ------------------------------------------------
    def _step_root(self, r, jv, ok):
        from mpi4py import MPI
        comm = self.comm
        t0 = time.perf_counter()
        is_root = comm.rank == 0
        if not ok:                       # poison: rank 0 sees non-finite values
            r = np.full(r.size, np.nan)
        rbuf = [self._r_full, self._counts.tolist()] if is_root else None
        comm.Gatherv(np.ascontiguousarray(r), rbuf, root=0)
        if jv is not None:
            jbuf = [self._jv_full, self._nnz_counts.tolist()] if is_root else None
            comm.Gatherv(np.ascontiguousarray(jv), jbuf, root=0)
        t1 = time.perf_counter()
        self.stats["t_gather"] += t1 - t0
        delta = self._delta
        if is_root:
            r_full = np.empty(self.n)
            r_full[self._eq_gather] = self._r_full
            try:
                if not np.isfinite(r_full).all():
                    raise FloatingPointError
                if jv is not None:
                    jv_full = np.empty(self._jv_full.size)
                    jv_full[self._nnz_gather] = self._jv_full
                    if not np.isfinite(jv_full).all():
                        raise FloatingPointError
                    from .numerics import equilibrated_splu
                    perm, indices, indptr = self._csc
                    A = sps.csc_matrix((jv_full[perm], indices, indptr),
                                       shape=(self.n, self.n), copy=False)
                    prev, self._root_lu = self._root_lu, None
                    self._root_lu = equilibrated_splu(A, reuse=prev)
                delta[:] = self._root_lu(r_full)
            except (FloatingPointError, RuntimeError, ValueError, TypeError):
                delta[:] = np.nan
        t2 = time.perf_counter()
        self.stats["t_solve"] += t2 - t1
        comm.Bcast(delta, root=0)
        self.stats["t_gather"] += time.perf_counter() - t2
        if not np.isfinite(delta).all():
            return False
        own = self._own_vars
        self.root.delta_values[own] = delta[own]
        return True

    # -- back end: Schur complement substructuring -------------------------------
    def _setup_schur(self):
        """Bordered block-diagonal split of the position-numbered Jacobian.

        A position (row + matched unknown) is on the *interface* Γ when an
        entry of another rank's row references its unknown; every other
        position is *interior* to its rank.  Ordered [I_1 .. I_P, Γ] the
        matrix is

            [A_11            A_1Γ]
            [      ...       ... ]
            [           A_PP A_PΓ]
            [A_Γ1  ...  A_ΓP A_ΓΓ]

        and every block rank q needs (A_qq, A_qΓ, A_Γq and its rows of A_ΓΓ)
        lies in rows it owns: a row references another rank's unknowns only
        on Γ.  Only the column end of a cross entry joins Γ, so a unknown
        referenced from many places (a flow summed over a whole subtree) is
        one interface unknown, not one per referencing row.  Each rank
        factors A_qq (equilibrated SuperLU, pivoting) and forms its rows of
        the Schur complement S = A_ΓΓ - Σ A_Γq A_qq⁻¹ A_qΓ; rank 0 assembles
        and factors S and broadcasts x_Γ; each rank then back-substitutes its
        interior.  The solve is refined against the own rows (`_step_schur`),
        so the result matches a direct solve.  A singular or nearly singular
        A_qq (a piece fixed only through the interface) moves its null-mode
        unknown onto Γ (`_schur_fresh`), whatever produced the split.  With the
        adaptive Jacobian policy the local factors and S are kept."""
        comm = self.comm
        n = self.n
        bounds = np.cumsum(self._counts)
        lo, hi = self._lo, self._hi
        # own entries (ascending global entry order), in positions
        r_ = self._eqpos[self._jrows]
        c_ = self._varpos[self._jcols]
        # Γ: every position whose unknown a row of another rank references;
        # each rank finds the cross entries of its own rows, the union is Γ
        own_c = (c_ >= lo) & (c_ < hi)
        is_g = np.zeros(n, dtype=bool)
        for part in comm.allgather(np.unique(c_[~own_c])):
            is_g[part] = True
        is_g[self._extra_g] = True                  # moved null-mode positions
        gpos = np.flatnonzero(is_g)                 # Γ positions, ascending
        ng = gpos.size
        gid = np.full(n, -1, dtype=np.int64)
        gid[gpos] = np.arange(ng)
        mine = np.arange(lo, hi)
        I = mine[~is_g[mine]]                       # own interior positions
        G = mine[is_g[mine]]                        # own Γ positions
        iloc = np.full(n, -1, dtype=np.int64)
        iloc[I] = np.arange(I.size)
        gloc = np.full(n, -1, dtype=np.int64)
        gloc[G] = np.arange(G.size)
        rI, cI = ~is_g[r_], ~is_g[c_]
        sc = {"ng": ng, "I": I, "G": G, "gid_G": gid[G],
              "II": (np.flatnonzero(rI & cI), iloc[r_[rI & cI]], iloc[c_[rI & cI]]),
              "IG": (np.flatnonzero(rI & ~cI), iloc[r_[rI & ~cI]], gid[c_[rI & ~cI]]),
              "GI": (np.flatnonzero(~rI & cI), gloc[r_[~rI & cI]], iloc[c_[~rI & cI]]),
              "GG": (np.flatnonzero(~rI & ~cI), gloc[r_[~rI & ~cI]], gid[c_[~rI & ~cI]])}
        # a row references other ranks' unknowns only on Γ (a cross entry
        # puts its column on Γ); interior columns are own
        assert (sc["IG"][2] >= 0).all() and (iloc[c_[cI]] >= 0).all()
        sc["ig_cols"] = np.unique(sc["IG"][2])      # Γ columns the interior touches
        sc["I_loc"], sc["G_loc"] = I - lo, G - lo   # local positions, per solve
        # row of every own entry (local row index in position order) for the
        # row equilibration, and the column scale of every own entry
        sc["row_of"] = r_ - lo
        # columns of the own rows: own positions first, then the interface
        # unknowns of other ranks (a row reads another rank's unknown only on Γ)
        sc["col_ext"] = np.where(own_c, c_ - lo, self._nl + gid[c_])
        assert (gid[c_[~own_c]] >= 0).all()
        scales = np.asarray(getattr(self.root, "var_scales", np.ones(n)), dtype=float)
        pos_scale = np.empty(n)
        pos_scale[self._varpos] = scales
        sc["cscale"] = pos_scale[c_]
        sc["own_scale"] = pos_scale[lo:hi].copy()
        sc["rhs_pos"] = self._eqpos[self._own_eqs] - lo
        # Γ rows per rank: gather counts for S (rows x ng) and for the rhs
        gcounts = np.asarray(comm.allgather(int(G.size)), dtype=np.int64)
        sc["g_counts"] = gcounts
        sc["xg"] = np.empty(ng)
        if comm.rank == 0:
            sc["S_buf"] = np.empty(int(gcounts.sum()) * ng)
            sc["c_buf"] = np.empty(int(gcounts.sum()))
        self._sc = sc
        self._lu_solve = None
        self.stats["interface"] = int(ng)
        self.stats["interior_local"] = int(I.size)

    #: refinement sweeps of the Schur solve stop once the residual of the
    #: scaled system is below this fraction of the right-hand side
    _SCHUR_REFINE_RTOL = 1e-11
    _SCHUR_MAX_REFINE = 3
    #: an equilibrated interior block whose smallest singular value is below
    #: this is treated as singular: its S rows would be noise
    _SCHUR_SINGULAR_TOL = 1e-11
    #: rounds of interface moves per fresh factorisation (each round moves
    #: at most one position per rank)
    _SCHUR_MAX_MOVES = 32
    #: refactorisations with the old pivots between two conditioning checks
    _SCHUR_CHECK_EVERY = 8

    def _schur_factor(self, data):
        """Local part of a fresh Schur factorisation from the scaled own
        Jacobian entries ``data``: equilibrated SuperLU of A_qq, the rows of
        S, and the own rows (all columns) for the refinement residual.
        Returns ``("move", position)`` when the interior block is singular
        or nearly so (smallest singular value of the equilibrated block below
        `_SCHUR_SINGULAR_TOL`): the position where its left and right null
        vectors are both large, whose removal leaves a regular block.  Raises
        on a non-finite block."""
        from .numerics import equilibrate, equilibrated_splu
        sc = self._sc
        I, G, ng = sc["I"], sc["G"], sc["ng"]
        ni, nglocal = I.size, G.size
        A_IG = self._block(sc, "IG", (ni, ng), data)
        A_GI = self._block(sc, "GI", (nglocal, ni), data)
        A_GG = self._block(sc, "GG", (nglocal, ng), data)
        sc["A_loc"] = self._block(sc, "loc", (self._nl, self._nl + ng), data)
        solve_I = None
        used = sc["ig_cols"]
        Z = None
        S_rows = A_GG.toarray()
        if ni:
            A_II = self._block(sc, "II", (ni, ni), data, csc=True)
            # the one sparse factorisation (`equilibrated_splu`): two-sided
            # equilibration, pivots of the last fresh factorisation reused
            # while the pattern holds (no interface move since)
            try:
                solve_I = equilibrated_splu(A_II, reuse=sc.get("solve_I"))
            except RuntimeError:                     # exactly singular
                solve_I = None
            sc["solve_I"] = None                     # its factors may be overwritten
            # conditioning of the block: after every factorisation that
            # picked new pivots, and every `_SCHUR_CHECK_EVERY` refactorisations
            # with old ones (which pass a pivot-size test themselves)
            n_since = sc.get("refactors_unchecked", 0)
            if solve_I is None:
                sigma = 0.0
            elif getattr(solve_I, "fresh", True) or n_since >= self._SCHUR_CHECK_EVERY:
                sigma, u, v = self._smallest_singular(solve_I.scaled, solve_I.scaled_t, ni)
                sc["refactors_unchecked"] = 0
            else:
                sigma = sc.get("sigma_min", np.inf)
                sc["refactors_unchecked"] = n_since + 1
            sc["sigma_min"] = sigma
            if not sigma > self._SCHUR_SINGULAR_TOL:
                if solve_I is None:
                    u, v = self._shifted_null_vectors(equilibrate(A_II)[0])
                return ("move", int(I[int(np.argmax(np.abs(u * v)))]))
            # S rows: A_GG - A_GI A_II^-1 A_IG, through whichever side has
            # fewer columns.  Z = A_II^-1 A_IG[:, used] also serves every
            # later Schur solve (no second interior solve); W = A_II^-T A_GI^T
            # only the factorisation.
            if nglocal and used.size:
                if used.size <= nglocal:
                    Z = solve_I.solve_many(A_IG[:, used].toarray())
                    S_rows[:, used] -= A_GI @ Z
                else:
                    W = solve_I.solve_many_t(A_GI.T.toarray())
                    S_rows[:, used] -= (A_IG[:, used].T @ W).T
        if not (np.isfinite(S_rows).all() and (Z is None or np.isfinite(Z).all())):
            raise FloatingPointError("non-finite Schur block")
        sc.update(solve_I=solve_I, A_IG=A_IG, A_GI=A_GI, S_rows=S_rows, Z=Z)
        return None

    @staticmethod
    def _block(sc, key, shape, data, csc=False):
        """Block ``key`` of the local Jacobian (CSR, or CSC) from the scaled
        own entries ``data``.  Its pattern is worked out once per split
        (`_setup_schur`); later calls only permute the values."""
        pat = sc.setdefault("pat", {}).get(key)
        if key == "loc":
            sel, ri, ci = slice(None), sc["row_of"], sc["col_ext"]
        else:
            sel, ri, ci = sc[key]
        if pat is None:
            m = (sps.csc_matrix if csc else sps.csr_matrix)(
                (np.arange(len(ri), dtype=float) + 1.0, (ri, ci)), shape=shape)
            m.sort_indices()
            if m.nnz != len(ri):                     # repeated entries: summed
                pat = False
            else:
                pat = (np.rint(m.data).astype(np.int64) - 1, m.indices.copy(), m.indptr.copy())
            sc["pat"][key] = pat
        vals = data[sel]
        if pat is False:
            return (sps.csc_matrix if csc else sps.csr_matrix)((vals, (ri, ci)), shape=shape)
        perm, idx, ptr = pat
        return (sps.csc_matrix if csc else sps.csr_matrix)((vals[perm], idx, ptr),
                                                          shape=shape, copy=False)

    @staticmethod
    def _smallest_singular(solve, solve_t, n, iters=4):
        """Estimate of the smallest singular value of a factored block and
        its left / right singular vectors: power iteration on A⁻ᵀA⁻¹ with
        the kept LU (``solve`` / ``solve_t``: A⁻¹ and A⁻ᵀ, 2 solves per
        sweep)."""
        rng = np.random.default_rng(12345)
        u = rng.standard_normal(n)
        u /= np.linalg.norm(u)
        nx = 0.0
        x = u
        with np.errstate(all="ignore"):
            for _ in range(iters):
                x = solve(u)
                nx = np.linalg.norm(x)
                if not np.isfinite(nx) or nx == 0.0:
                    return 0.0, u, u
                x = x / nx
                y = solve_t(x)
                ny = np.linalg.norm(y)
                if not np.isfinite(ny) or ny == 0.0:
                    return 0.0, u, x
                u = y / ny
        # u -> left singular vector, x = A⁻¹u/|A⁻¹u| -> right, |A⁻¹u| -> 1/σ
        return 1.0 / nx, u, x

    @staticmethod
    def _shifted_null_vectors(A_s):
        """Left / right near-null vectors of an exactly singular block
        (SuperLU refused it): inverse iteration on a slightly shifted
        factorisation."""
        import scipy.sparse.linalg as spla

        from .numerics import lu_solver, lu_solver_t
        n = A_s.shape[0]
        for shift in (1e-13, 1e-10, 1e-7):
            try:
                lu = spla.splu((A_s + shift * sps.eye(n, format="csc")).tocsc())
                break
            except RuntimeError:
                continue
        else:
            e = np.zeros(n)
            e[int(np.argmin(np.abs(A_s.diagonal())))] = 1.0
            return e, e
        _sigma, u, v = Distributed1DNewton._smallest_singular(
            lu_solver(lu), lu_solver_t(lu), n)
        return u, v

    def _schur_fresh(self, data):
        """Collective fresh factorisation: local blocks on every rank, S
        gathered and factored on rank 0.  A rank whose interior block is
        (nearly) singular names one position to move onto Γ; all moves are
        applied together and every rank factors again."""
        import scipy.linalg as sla
        comm = self.comm
        for _ in range(self._SCHUR_MAX_MOVES + 1):
            try:
                res = self._schur_factor(data)
            except (RuntimeError, ValueError, FloatingPointError):
                res = "error"
            move = res[1] if isinstance(res, tuple) else -1
            moves = np.asarray(comm.allgather(move), dtype=np.int64)
            if not self._agree(res != "error"):
                return False
            moves = moves[moves >= 0]
            if moves.size == 0:
                break
            # a (near) singular interior piece: move the unknown its null
            # mode lives on (and its row) onto Γ and factor again
            self._extra_g = np.union1d(self._extra_g, moves)
            self.stats["interface_moves"] = int(self._extra_g.size)
            self._setup_schur()
        else:
            return False
        sigma = self._sc.get("sigma_min", np.inf)
        self.stats["sigma_min"] = float(min(self.stats.get("sigma_min", np.inf), sigma))
        sc = self._sc
        ng = sc["ng"]
        counts = (sc["g_counts"] * ng).tolist()
        comm.Gatherv(np.ascontiguousarray(sc["S_rows"]).reshape(-1),
                     [sc["S_buf"], counts] if comm.rank == 0 else None, root=0)
        fail = False
        if comm.rank == 0:
            S = sc["S_buf"].reshape(-1, ng)
            try:
                if not np.isfinite(S).all():
                    raise FloatingPointError
                if ng:
                    # two-sided equilibration of S (its rows come from very
                    # differently scaled pieces)
                    sr = np.abs(S).max(axis=1)
                    sr[sr == 0.0] = 1.0
                    S = S / sr[:, None]
                    scl = np.abs(S).max(axis=0)
                    scl[scl == 0.0] = 1.0
                    S = S / scl[None, :]
                    sc["S_lu"] = (sla.lu_factor(S, check_finite=False), 1.0 / sr, 1.0 / scl)
                    if not np.isfinite(sc["S_lu"][0][0]).all():
                        raise FloatingPointError
                else:
                    sc["S_lu"] = None
            except (FloatingPointError, ValueError, np.linalg.LinAlgError):
                fail = True
        return self._agree(not fail)

    def _schur_solve(self, b):
        """One Schur solve of the scaled system for the local rhs ``b``
        (position order): ``(x_own, x_interface)``, the own positions and
        every interface unknown (which every rank receives)."""
        import scipy.linalg as sla
        comm, sc = self.comm, self._sc
        I, G, ng = sc["I_loc"], sc["G_loc"], sc["ng"]
        t0 = time.perf_counter()
        bI, bG = b[I], b[G]
        y = sc["solve_I"](bI) if I.size else np.zeros(0)
        c = bG - sc["A_GI"] @ y if G.size else np.zeros(0)
        t1 = time.perf_counter()
        self.stats["t_solve"] += t1 - t0
        comm.Gatherv(np.ascontiguousarray(c),
                     [sc["c_buf"], sc["g_counts"].tolist()] if comm.rank == 0 else None,
                     root=0)
        xg = np.empty(ng)
        if comm.rank == 0:
            if ng:
                lu, dr, dc = sc["S_lu"]
                xg[:] = dc * sla.lu_solve(lu, dr * sc["c_buf"], check_finite=False)
            if not np.isfinite(xg).all():
                xg[:] = np.nan
        comm.Bcast(xg, root=0)
        t2 = time.perf_counter()
        self.stats["t_gather"] += t2 - t1
        xl = np.empty(self._nl)
        if I.size:
            # x_I = A_II^-1 (b_I - A_IG x_G) = y - Z x_G[used], with
            # Z = A_II^-1 A_IG[:, used] kept from the factorisation: one
            # interior solve per Schur solve instead of two
            Z = sc["Z"]
            if Z is not None:
                xl[I] = y - Z @ xg[sc["ig_cols"]]
            elif ng:
                xl[I] = sc["solve_I"](bI - sc["A_IG"] @ xg)
            else:
                xl[I] = y
        xl[G] = xg[sc["gid_G"]]
        self.stats["t_solve"] += time.perf_counter() - t2
        return xl, xg

    def _step_schur(self, r, jv, ok):
        from mpi4py import MPI
        comm, sc = self.comm, self._sc
        nl = self._nl
        t0 = time.perf_counter()
        fresh = jv is not None
        if fresh and ok:
            data = jv * sc["cscale"]
            rmax = np.zeros(nl)
            np.maximum.at(rmax, sc["row_of"], np.abs(data))
            rmax[rmax == 0.0] = 1.0
            data = data / rmax[sc["row_of"]]
        t1 = time.perf_counter()
        self.stats["t_solve"] += t1 - t0
        if fresh:
            self._lu_solve = None
            self._schur_singular = False
            if not self._agree(ok):
                return False
            tf = time.perf_counter()
            fresh_ok = self._schur_fresh(data)
            self.stats["t_factor"] = self.stats.get("t_factor", 0.0) + time.perf_counter() - tf
            if not fresh_ok:
                self._schur_singular = True     # evaluation fine, a block singular
                return False
            self._sc["rmax"] = rmax
            self._lu_solve = True
        sc = self._sc
        b = np.empty(nl)
        b[sc["rhs_pos"]] = r
        b /= sc["rmax"]
        # Schur solve + iterative refinement against the own rows: the
        # interior blocks can be far worse conditioned than the whole system,
        # a sweep or two recovers the direct solver's accuracy.  The own
        # rows read only own positions and interface unknowns, so the
        # residual needs no communication.
        xl, xg = self._schur_solve(b)
        bloc = float(np.abs(b).max()) if nl else 0.0
        for k in range(self._SCHUR_MAX_REFINE + 1):
            x_ext = np.concatenate([xl, xg])
            res = b - sc["A_loc"] @ x_ext
            rloc = float(np.abs(res).max()) if nl else 0.0
            if not np.isfinite(x_ext).all() or not np.isfinite(rloc):
                rloc = np.inf
            t0 = time.perf_counter()
            red = np.array([rloc, bloc])
            comm.Allreduce(MPI.IN_PLACE, red, op=MPI.MAX)
            rn, bnorm = float(red[0]), float(red[1])
            self.stats["t_reduce"] += time.perf_counter() - t0
            if not np.isfinite(rn):
                return False
            if not rn > self._SCHUR_REFINE_RTOL * bnorm or k == self._SCHUR_MAX_REFINE:
                break
            self.stats["refinements"] = self.stats.get("refinements", 0) + 1
            dl, dg = self._schur_solve(res)
            xl, xg = xl + dl, xg + dg
        self.root.delta_values[self._own_vars] = xl * sc["own_scale"]
        return True

    def probe(self, root):
        """Table-growth probe of this rank's rows (`Model._probe_split`)."""
        with np.errstate(all="ignore"):
            if self._probe_eval is not None:
                self._probe_eval(root.values)
            if self._probe_fused:
                root._fused_probe(np.asarray(root.values, dtype=float), plan=self._probe_fused)

    def apply_step(self, lam):
        """After the Newton update of the own variables: refresh the halo."""
        self._halo_exchange(self.root.values[:self.n])

    def destroy(self):
        for med in self._media_comm:
            med.comm = None
        self._media_comm = []
        self._lu_solve = None
        self._sc = None


def _row_weights(root, comm=None):
    """Measured evaluation cost of every equation row: each template is timed
    on all its instances (best of 3) and the time shared equally by its rows.
    Property-heavy rows (a CoolProp call per element) cost 100x a linear
    balance row, so row counts alone balance badly.  Timed on rank 0 and
    broadcast, so every rank computes the same partition."""
    n = root.n_v
    w = np.full(n, 1e-9)
    if comm is None or comm.rank == 0:
        values = np.asarray(root.values, dtype=float)
        for eqr in root._vec_template_eq_rows:
            if not eqr.size:
                continue
            ev = root.make_row_evaluator(eqr)
            best = np.inf
            with np.errstate(all="ignore"):
                for _ in range(3):
                    t0 = time.perf_counter()
                    try:
                        ev(values)
                    except Exception:            # noqa: BLE001 - timing only
                        pass
                    best = min(best, time.perf_counter() - t0)
            w[eqr] = max(best, 1e-9) / eqr.size
    if comm is not None:
        w = comm.bcast(w, root=0)
    return w
