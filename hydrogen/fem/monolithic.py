"""Monolithic Newton coupling of FEM blocks with the hydrogen 1-D system.

Every Newton iteration of hydrogen's ``custom_solve`` solves ONE linear system
for the 1-D unknowns ``y`` and the field unknowns ``x_k`` of every FEM block::

    [ A_1          C_1 ] [dx_1]   [R_1]      A_k  dR_k/dx_k   (dolfinx, with BCs)
    [      A_2     C_2 ] [dx_2] = [R_2]      C_k  dR_k/dy = sum_j G_kj du_j/dy
    [ B_1  B_2     J   ] [dy  ]   [ r ]      B_k  dr/dx_k = sum_o dr/dOut_o L_ko
                                             J    hydrogen's Jacobian (Out at x)

``G_kj = dR_k/du_j`` are the (usually constant, patch-local) derivatives of the
field residual w.r.t. the interface inputs and ``L_ko = dOut_o/dx`` the output
rows (patch averages, probes, functionals).  The FEM residual is NOT converged
on its own any more: fields and 1-D variables converge together, so there are
no inner FEM Newton loops and no sensitivity solves -- the cost per iteration
is independent of the number of couplings.

Linear solvers (``FEMModel(linear_solver=...)``):

``"direct"``  LU (MUMPS) of the assembled block matrix.  With the
              ``jacobian="step"/"frozen"`` policies the factorisation is kept
              (it is refreshed only when a block refreshes its field Jacobian)
              and later Newton iterations run GMRES preconditioned by it.
``"krylov"``  GMRES + PCFIELDSPLIT: one split per FEM block (AMG by default)
              and one for the 1-D block (LU).  Tune via ``ksp_options``
              (PETSc option names under the ``hfem_mono_`` prefix).
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sps
from mpi4py import MPI
from petsc4py import PETSc

from ..model import ExternalSolveError

_PREFIX = "hfem_mono_"


def _direct_options():
    opts = {
        "ksp_type": "gmres",
        "ksp_rtol": 1e-12,
        "ksp_atol": 1e-14,
        "ksp_max_it": 50,
        "ksp_gmres_restart": 50,
        "pc_type": "lu",
    }
    if PETSc.Sys.hasExternalPackage("mumps"):
        opts["pc_factor_mat_solver_type"] = "mumps"
        opts["mat_mumps_icntl_24"] = 1          # null-pivot detection (see below)
        opts["mat_mumps_icntl_14"] = 100         # workspace headroom (INFO(1) = -9)
    return opts


def _krylov_options(sys_solver="ilu", distributed=False):
    """FGMRES + Schur-complement fieldsplit.

    Splits: ``fem`` (all FEM blocks, block-diagonal ``A``) and ``sys``
    (hydrogen's unknowns).  The 1-D block is preconditioned with
    ``S_p = J - B diag(A)^-1 C`` (``selfp``), which stays nonsingular when an
    interface flux acts as a Lagrange multiplier (its own 1-D row then has no
    direct dependence on it, so ``J`` alone is singular).

    Measured on the scaling benchmark (benchmarks/fem_scaling.py, 33k-82k
    DOFs): ``lower`` factorisation (one field-block solve per application
    instead of two for ``full``) with PETSc GAMG on the field block is 5-8x
    faster than ``full`` + default BoomerAMG and scales linearly with the
    mesh.  BoomerAMG stays available, e.g.
    ``ksp_options={"fieldsplit_fem_pc_type": "hypre",
    "fieldsplit_fem_pc_hypre_boomeramg_strong_threshold": 0.6,
    "fieldsplit_fem_pc_hypre_boomeramg_coarsen_type": "HMIS"}``."""
    opts = {
        "ksp_type": "fgmres",
        "ksp_rtol": 1e-10,
        "ksp_atol": 1e-14,
        "ksp_max_it": 300,
        "ksp_gmres_restart": 100,
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "schur",
        "pc_fieldsplit_schur_fact_type": "lower",
        "pc_fieldsplit_schur_precondition": "selfp",
        "fieldsplit_fem_ksp_type": "preonly",
        "fieldsplit_fem_pc_type": "gamg",
        "fieldsplit_sys_ksp_type": "preonly",
    }
    # ILU(1) by default (equations reordered by a maximum matching so every
    # diagonal is structurally nonzero, see `_partition`): 1-D networks are
    # mostly upwind chains, so S_p is close to triangular and ILU(1) is nearly
    # as good a preconditioner as LU (11.5 vs 9.4 Krylov iterations on the
    # small benchmark; ILU(0) needs ~40) at a fraction of the cost (SuperLU
    # spent 130 ms per factorisation of the 4.7k-unknown block at 512
    # couplings).  On failure the block switches to MUMPS LU (null-pivot
    # detection, workspace headroom: INFO(1) = -9 otherwise).
    #
    # 1-D block on rank 0 only: factor it redundantly (sequential, identical on
    # every rank).  Distributed 1-D rows: additive Schwarz (overlap 1) with
    # one ILU per rank (rows are split by connected component, so the blocks
    # are nearly independent; the overlap covers pipes cut across ranks) and
    # parallel MUMPS as the fallback.
    if distributed:
        if sys_solver == "ilu":
            # additive Schwarz with overlap: a pipe cut across ranks (giant
            # component) keeps its coupling at the cuts -- block Jacobi
            # dropped it (~100 Krylov iterations instead of ~20).  Overlap 4,
            # measured on the cluster (4096 couplings, 4 pipes of 1024
            # segments): 8 ranks 98 -> 50 iterations (0.64 -> 0.35 s/step),
            # 30 ranks 91 -> 75 (0.36 -> 0.34 s); overlap 1 left the cuts
            # visible, 8 or 16 gained nothing more.
            opts["fieldsplit_sys_pc_type"] = "asm"
            opts["fieldsplit_sys_pc_asm_overlap"] = 4
            opts["fieldsplit_sys_sub_pc_type"] = "ilu"
            opts["fieldsplit_sys_sub_pc_factor_levels"] = 1
            opts["ksp_max_it"] = _ILU_MAX_IT
        else:
            opts["fieldsplit_sys_pc_type"] = "lu"
            if PETSc.Sys.hasExternalPackage("mumps"):
                opts["fieldsplit_sys_pc_factor_mat_solver_type"] = "mumps"
                opts["fieldsplit_sys_mat_mumps_icntl_24"] = 1
                opts["fieldsplit_sys_mat_mumps_icntl_14"] = 200
        return opts
    opts["fieldsplit_sys_pc_type"] = "redundant"
    opts["fieldsplit_sys_redundant_pc_type"] = "lu"
    if sys_solver == "ilu":
        opts["fieldsplit_sys_redundant_pc_type"] = "ilu"
        opts["fieldsplit_sys_redundant_pc_factor_levels"] = 1
        opts["ksp_max_it"] = _ILU_MAX_IT
    elif sys_solver == "superlu" and PETSc.Sys.hasExternalPackage("superlu"):
        opts["fieldsplit_sys_redundant_pc_factor_mat_solver_type"] = "superlu"
    elif PETSc.Sys.hasExternalPackage("mumps"):
        opts["fieldsplit_sys_redundant_pc_factor_mat_solver_type"] = "mumps"
        opts["fieldsplit_sys_redundant_mat_mumps_icntl_24"] = 1
        opts["fieldsplit_sys_redundant_mat_mumps_icntl_14"] = 200
    return opts


_DIST_MIN_NV = 1000    # distribute_1d="auto": split the 1-D rows from this size
_FB_BACKOFF0 = 10      # steps on MUMPS before ILU is retried
_FB_BACKOFF_MAX = 1280
_ILU_MAX_IT = 100      # Krylov cap while ILU is active (a failed try stays cheap)


class MonolithicCoupler:
    """Owns the coupled linear solve; installed as ``root._ext_newton``."""

    def __init__(self, root, blocks):
        self.root = root
        self.blocks = list(blocks)
        self.comm = self.blocks[0].comm
        if any(b.comm.size != self.comm.size for b in self.blocks):
            raise ValueError("monolithic coupling needs all FEM blocks on one communicator")
        kinds = {b._linear_solver for b in self.blocks}
        if len(kinds) != 1:
            raise ValueError("all monolithic FEM blocks must use the same linear_solver")
        self.kind = kinds.pop()
        self.n_v = root.n_v
        self._ksp = None
        self._sys = None          # persistent PETSc objects of the linear system
        # krylov: the 1-D Schur block is preconditioned with ILU(1); on failure
        # it switches to MUMPS LU.  A transient failure (ILU too weak at a hard
        # point) retries ILU after `_fb_backoff` steps, doubling on repeated
        # failure; a zero pivot before ILU ever completed a step is structural
        # (e.g. a 1-D row whose only dependence goes through the field) and
        # stays on MUMPS for the run.
        self._sys_fallback = False
        self._fb_structural = False
        self._fb_backoff = _FB_BACKOFF0
        self._fb_retry_at = None
        self._fb_recovered_at = None
        self._ilu_ok_steps = 0       # steps completed with ILU active
        self._seen_step = None
        self._have_pc = False
        self._step_norm = 0.0
        self._jac_rows = np.asarray(root._jac_sparse_rows)
        self._jac_cols = np.asarray(root._jac_sparse_cols)
        modes = {b._distribute_1d for b in self.blocks}
        mode = "auto" if len(modes) != 1 else modes.pop()
        self._dist = bool(self.comm.size > 1 and self.n_v > 0 and (
            mode is True or (mode == "auto" and self.n_v >= _DIST_MIN_NV)))
        self.stats = {"iterations": 0, "factorisations": 0, "ksp_its": 0,
                      "t_build": 0.0, "t_solve": 0.0, "t_1d": 0.0}
        self._partition()

    # ------------------------------------------------------------------ #
    def _make_ksp(self):
        ksp = PETSc.KSP().create(self.comm)
        ksp.setOptionsPrefix(_PREFIX)
        opts = (_direct_options() if self.kind == "direct"
                else _krylov_options("mumps" if self._sys_fallback else "ilu",
                                     distributed=self._dist))
        for b in self.blocks:
            opts.update(b._ksp_user)
        o = PETSc.Options()
        # the options database is global: drop keys a previous configuration
        # set (e.g. the MUMPS solver type when switching back to ILU)
        for k in getattr(self, "_opt_keys", set()) - set(opts):
            o.delValue(_PREFIX + k)
        self._opt_keys = set(opts)
        for k, v in opts.items():
            o[_PREFIX + k] = v
        ksp.setFromOptions()
        self._ksp = ksp
        rtol, atol, _dtol, _maxit = ksp.getTolerances()
        self._tol_user = (rtol, atol)

    def _destroy_system(self):
        sysm = getattr(self, "_sys", None)
        if sysm is None:
            return
        for key in ("J", "nest", "M", "rhs", "sol"):
            sysm[key].destroy()
        for key in ("C", "Bt", "B"):
            for m in sysm[key]:
                m.destroy()
        self._sys = None

    def _build_system(self, parts, j_csr, c_csr, b_csr):
        comm, n_v, nsl = self.comm, self.n_v, self._n_sys_local
        nb = len(self.blocks)
        Jsys = PETSc.Mat().createAIJ(size=((nsl, n_v), (nsl, n_v)), csr=j_csr, comm=comm)
        Jsys.assemble()
        mats = [[None] * (nb + 1) for _ in range(nb + 1)]
        mats[nb][nb] = Jsys
        Cs, Bts, Bs = [], [], []
        for k, p in enumerate(parts):
            n_loc, N = p["n_loc"], p["N"]
            C = PETSc.Mat().createAIJ(size=((n_loc, N), (nsl, n_v)), csr=c_csr[k], comm=comm)
            C.assemble()
            Bt = PETSc.Mat().createAIJ(size=((n_loc, N), (nsl, n_v)), csr=b_csr[k], comm=comm)
            Bt.assemble()
            B = Bt.transpose(PETSc.Mat())
            Cs.append(C)
            Bts.append(Bt)
            Bs.append(B)
            mats[k][k] = p["A"]
            mats[k][nb] = C
            mats[nb][k] = B
        nest = PETSc.Mat().createNest(mats, comm=comm)
        isrows, _ = nest.getNestISs()
        M = nest.convert("aij", PETSc.Mat())
        self.stats["rebuilt_pattern"] = self.stats.get("rebuilt_pattern", 0) + 1
        rhs, sol = M.createVecLeft(), M.createVecRight()
        r0 = rhs.getOwnershipRange()[0]
        # local positions of every block's owned rows in the merged vector
        pos = [np.asarray(is_.getIndices(), dtype=np.int64) - r0 for is_ in isrows]
        # merged global indices: owned FEM rows per block; ALL 1-D positions
        # (every rank needs them as column indices; rank q owns [lo_q, hi_q))
        fem_g = [np.asarray(is_.getIndices(), dtype=PETSc.IntType) for is_ in isrows[:nb]]
        sys_g = np.concatenate(comm.allgather(
            np.asarray(isrows[nb].getIndices(), dtype=PETSc.IntType))).astype(PETSc.IntType)
        M.setOption(PETSc.Mat.Option.NEW_NONZERO_LOCATION_ERR, True)
        return {"fem_g": fem_g, "sys_g": sys_g, "J": Jsys, "C": Cs, "Bt": Bts, "B": Bs, "nest": nest, "M": M,
                "isrows": isrows, "rhs": rhs, "sol": sol, "pos": pos,
                "A": [p["A"] for p in parts]}

    def _partition(self):
        """Global numbering and row ownership of the 1-D block.

        Positions ``0..n_v-1`` of the 1-D block are shared by its rows
        (equations) and columns (unknowns): equation ``e`` sits at
        ``eqpos[e]``, unknown ``v`` at ``varpos[v]``.  Every equation is paired
        with an unknown by a maximum bipartite matching and both get the same
        position, so the diagonal is structurally nonzero -- hydrogen's
        equation order is unrelated to its unknown order (most diagonal
        entries of ``J`` would be zero), which an unpivoted ILU cannot factor.
        Reordering rows/columns leaves the Newton step unchanged.  Rows
        without a match (multiplier-type rows whose only dependence goes
        through the field) take the remaining slots.

        Distributed: the pairs are grouped into connected components of the
        1-D Jacobian graph (pipes coupled only through the field fall apart)
        and dealt to ranks largest-first onto the least-loaded rank; a
        component too large for that is cut into contiguous pieces.  Rank
        ``q`` owns positions ``[lo_q, hi_q)`` and evaluates only those rows:
        FEM outputs are precomputed collectively before the evaluation
        (`FEMModel._mono_precompute`), so no row needs a collective."""
        from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching
        n, size, rank = self.n_v, self.comm.size, self.comm.rank
        rows, cols = self._jac_rows, self._jac_cols
        self._row_eval = None
        if n == 0:
            self._eqpos = self._varpos = np.zeros(0, np.int64)
            self._lo = self._hi = 0
            self._n_sys_local = 0
            self._own_nnz = np.zeros(0, dtype=bool)
            self._own_eqs = np.zeros(0, np.int64)
            return
        pat = sps.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))
        match = np.asarray(maximum_bipartite_matching(pat, perm_type="column"), np.int64)
        free = np.setdiff1d(np.arange(n), match[match >= 0])
        match[match < 0] = free                     # eq -> paired unknown
        if not self._dist:
            owner = np.zeros(n, dtype=np.int64)
        else:
            var_eq = np.empty(n, dtype=np.int64)
            var_eq[match] = np.arange(n)            # unknown -> paired eq
            g = sps.csr_matrix((np.ones(rows.size), (rows, var_eq[cols])), shape=(n, n))
            ncomp, lab = connected_components(g, directed=False)
            sizes = np.bincount(lab, minlength=ncomp)
            load = np.zeros(size, dtype=np.int64)
            comp_rank = np.empty(ncomp, dtype=np.int64)
            for c in np.argsort(-sizes, kind="stable"):
                q = int(np.argmin(load))
                comp_rank[c] = q
                load[q] += sizes[c]
            owner = comp_rank[lab]
            if load.max() > 1.25 * n / size:
                # a giant component: contiguous pieces in component order
                order = np.lexsort((match, lab))
                owner = np.empty(n, dtype=np.int64)
                owner[order] = (np.arange(n) * size) // n
        eqpos = np.empty(n, dtype=np.int64)
        counts = np.bincount(owner, minlength=size)
        starts = np.concatenate([[0], np.cumsum(counts)])
        for q in range(size):
            eqs = np.flatnonzero(owner == q)
            eqs = eqs[np.argsort(match[eqs], kind="stable")]   # keep unknown order
            eqpos[eqs] = starts[q] + np.arange(eqs.size)
        varpos = np.empty(n, dtype=np.int64)
        varpos[match] = eqpos
        self._eqpos, self._varpos = eqpos, varpos
        self._lo, self._hi = int(starts[rank]), int(starts[rank + 1])
        self._n_sys_local = self._hi - self._lo
        own = (eqpos >= self._lo) & (eqpos < self._hi)
        self._own_eqs = np.flatnonzero(own)
        self._own_nnz = own[rows]
        self._sys_counts = counts
        self.stats["sys_rows_local"] = self._n_sys_local
        if self._dist:
            # FEM outputs are precomputed collectively (`_mono_precompute`), so
            # the rows calling them need no longer run on every rank
            ev = self._own_eqs
            self._row_eval = self.root.make_row_evaluator(ev)
            self.stats["rows_evaluated"] = int(ev.size)

    def _insert_coupling(self, sysm, j_csr, c_csr, b_csr):
        """Write J, C_k and B_k = Bt_k^T into the assembled matrix in place.

        Valid when the sparsity is unchanged and the FEM blocks ``A_k`` were
        not reassembled: the nest -> AIJ conversion (which also copies every
        ``A_k`` entry, and gets slower with more ranks) is skipped.  Returns
        False -- collectively -- if an entry falls outside the pattern."""
        M, sys_g, fem_g = sysm["M"], sysm["sys_g"], sysm["fem_g"]
        ins = PETSc.InsertMode.INSERT_VALUES
        ok = True
        try:
            if self._n_sys_local:
                ip, ix, v = j_csr
                M.setValuesIJV(ip, sys_g[ix], v, ins, rowmap=sys_g[self._lo:self._hi])
            for k in range(len(self.blocks)):
                ip, ix, v = c_csr[k]
                if fem_g[k].size:
                    M.setValuesIJV(ip, sys_g[ix], v, ins, rowmap=fem_g[k])
                ip, ix, v = b_csr[k]
                Bl = sps.csr_matrix((v, ix, ip), shape=(ip.size - 1, self.n_v)).T.tocsr()
                if Bl.nnz:
                    M.setValuesIJV(Bl.indptr.astype(PETSc.IntType),
                                   fem_g[k][Bl.indices], Bl.data, ins, rowmap=sys_g)
        except PETSc.Error:
            ok = False
        ok = bool(self.comm.allreduce(ok, op=MPI.LAND))
        if ok:
            M.assemble()
        return ok

    def _permute_cols(self, m, newpos):
        """Columns of ``m`` (equations for ``Bt``, unknowns for ``C``) in the
        1-D block's position numbering.  Index remap, so explicit zeros -- and
        with them the sparsity pattern -- survive."""
        m = m.tocsr(copy=True)
        if self.n_v:
            m.indices = newpos[m.indices].astype(m.indices.dtype)
            m.has_sorted_indices = False
        return m

    # ------------------------------------------------------------------ #
    def update_delta(self, root):
        if self.kind == "krylov":
            self._track_steps()
        _t0 = time.perf_counter()
        root.set_vars_values(root.get_vars_values())      # refresh `values`
        vals = root.values
        _o0 = sum(b.stats["t_outputs"] for b in self.blocks)
        for b in self.blocks:
            args, _mode = b._mono_prepare()
            b._mono_precompute(args)
        if self._row_eval is not None:
            # distributed: this rank's rows (+ the rows calling FEM outputs)
            r, jac_vals = self._row_eval(vals)
        else:
            jac_vals = np.asarray(root._lambdified_jac_values(np.asarray(vals, dtype=float))).reshape(-1)
            r = np.asarray(root.eval_residuals(root.get_vars_values())).reshape(-1)
        # hydrogen's evaluation calls the FEM outputs: book those separately
        _o1 = sum(b.stats["t_outputs"] for b in self.blocks)
        self.stats["t_1d"] += time.perf_counter() - _t0 - (_o1 - _o0)

        _t0 = time.perf_counter()
        parts = [b._mono_linearise(vals) for b in self.blocks]
        _tp = {"lin": time.perf_counter()}
        refresh = (not self._have_pc) or any(p["refreshed"] for p in parts)
        comm, n_v = self.comm, self.n_v
        nb = len(self.blocks)
        nsl, lo = self._n_sys_local, self._lo
        if nsl:
            # this rank's rows of J in the position numbering, plus an explicit
            # (possibly zero) diagonal: a row with no entries at all -- e.g.
            # "T_patch = 300 K" whose only dependence is on the field -- would
            # leave the Schur preconditioner S_p = J - B diag(A)^-1 C without
            # the sparsity it needs
            own = self._own_nnz
            diag = np.arange(nsl)
            Jcsr = sps.csr_matrix(
                (np.concatenate([jac_vals[own], np.zeros(nsl)]),
                 (np.concatenate([self._eqpos[self._jac_rows[own]] - lo, diag]),
                  np.concatenate([self._varpos[self._jac_cols[own]], diag + lo]))),
                shape=(nsl, n_v))
            j_csr = _petsc_csr(Jcsr)
        else:
            j_csr = (np.zeros(1, PETSc.IntType), np.zeros(0, PETSc.IntType),
                     np.zeros(0, PETSc.ScalarType))
        c_csr = [_petsc_csr(self._permute_cols(p["C"], self._varpos)) for p in parts]
        b_csr = [_petsc_csr(self._permute_cols(p["Bt"], self._eqpos)) for p in parts]
        _tp["csr"] = time.perf_counter()
        sysm = self._sys
        same = (sysm is not None
                and _same_pattern(sysm["j"], j_csr)
                and all(_same_pattern(a, b) for a, b in zip(sysm["c"], c_csr))
                and all(_same_pattern(a, b) for a, b in zip(sysm["b"], b_csr))
                and all(p["A"] is A for p, A in zip(parts, sysm["A"])))
        same = bool(comm.allreduce(bool(same), op=MPI.LAND))   # collective decision
        _tp["same"] = time.perf_counter()
        a_fresh = any(p["refreshed"] for p in parts)
        if same and not a_fresh and self._insert_coupling(sysm, j_csr, c_csr, b_csr):
            # FEM Jacobians unchanged: only the coupling / 1-D entries were
            # written straight into the assembled matrix (no nest conversion)
            self.stats["fast_updates"] = self.stats.get("fast_updates", 0) + 1
        elif same:
            # same sparsity: update values in place -> MUMPS refactors
            # numerically only, and the converted matrix is reused
            sysm["J"].setValuesCSR(*j_csr)
            sysm["J"].assemble()
            for k in range(nb):
                sysm["C"][k].setValuesCSR(*c_csr[k])
                sysm["C"][k].assemble()
                sysm["Bt"][k].setValuesCSR(*b_csr[k])
                sysm["Bt"][k].assemble()
                sysm["Bt"][k].transpose(sysm["B"][k])
            _tp["set"] = time.perf_counter()
            sysm["nest"].convert("aij", sysm["M"])
            self.stats["reused_pattern"] = self.stats.get("reused_pattern", 0) + 1
        else:
            self._destroy_system()
            sysm = self._build_system(parts, j_csr, c_csr, b_csr)
            self._sys = sysm
            self._have_pc = False
            refresh = True
        self._sys["j"], self._sys["c"], self._sys["b"] = j_csr, c_csr, b_csr
        M, isrows, rhs, sol = sysm["M"], sysm["isrows"], sysm["rhs"], sysm["sol"]
        pos = sysm["pos"]
        rarr = rhs.getArray()
        for k, p in enumerate(parts):
            rarr[pos[k]] = p["R"].getArray(readonly=True)
        if nsl:
            r_loc = np.empty(nsl)
            r_loc[self._eqpos[self._own_eqs] - lo] = r[self._own_eqs]
            rarr[pos[nb]] = r_loc
        del rarr
        _tp["end"] = time.perf_counter()
        prev = _t0
        for key in ("lin", "csr", "same", "set", "end"):
            if key in _tp:
                self.stats["tb_" + key] = self.stats.get("tb_" + key, 0.0) + _tp[key] - prev
                prev = _tp[key]
        self.stats["t_build"] += time.perf_counter() - _t0

        _t0 = time.perf_counter()
        if self._ksp is None:
            self._make_ksp()
            if self.kind == "krylov":
                # the block layout never changes: set the splits once
                fem_idx = np.concatenate([isrows[k].getIndices() for k in range(nb)])
                is_fem = PETSc.IS().createGeneral(np.sort(fem_idx).astype(PETSc.IntType),
                                                  comm=comm)
                self._ksp.getPC().setFieldSplitIS(("fem", is_fem), ("sys", isrows[nb]))
                self._ksp.setFromOptions()
        ksp = self._ksp
        if refresh or not np.isfinite(getattr(self, "_round_floor", np.inf)):
            # attainable accuracy ~ eps ||M|| ||x||: GMRES cannot go below it
            xmax = max([float(np.max(np.abs(root.get_vars_values()))) if n_v else 0.0]
                       + [b._mono_x0.norm(PETSc.NormType.INFINITY) for b in self.blocks])
            # round-off level of the assembled residual / of a linear solve
            self._round_floor = (1e3 * np.finfo(float).eps
                                 * M.norm(PETSc.NormType.INFINITY) * max(xmax, 1.0))
        rtol, atol = self._tol_user
        ksp.setTolerances(rtol=rtol, atol=atol)
        self._rn = rhs.norm()
        ok = self._solve(ksp, M, rhs, sol, refresh)
        if not ok and not refresh and self._ksp is not None:
            ok = self._solve(ksp, M, rhs, sol, True)      # stale PC: refactor once
        self.stats["t_solve"] += time.perf_counter() - _t0
        if (not ok and self.kind == "krylov" and not self._sys_fallback
                and not any(b._mono_mode == "init" for b in self.blocks)):
            # the ILU 1-D Schur preconditioner failed: switch that block to
            # MUMPS LU and redo this iteration (see `_note_ilu_failure`)
            # (`_solve` destroys the KSP after a PETSc error: count that as a
            # failed preconditioner set-up)
            reason = (int(ksp.getConvergedReason()) if self._ksp is not None
                      else int(PETSc.KSP.ConvergedReason.DIVERGED_PCSETUP_FAILED))
            self._note_ilu_failure(reason)
            for b in self.blocks:
                b._mono_x0.copy(b._mono_prob.x)       # fields back to this iterate
            self._reset_solver()
            return self.update_delta(root)
        if not ok and any(b._mono_mode == "init" for b in self.blocks):
            # dt = 0 consistency solve: a constraint on pinned (dynamic) field
            # values -- e.g. a flux whose only equation fixes the temperature of
            # a pinned wall -- makes the coupled matrix singular.  Solve the 1-D
            # part with the fields frozen (when it is solvable) and the field
            # rates given that, like the nested coupling does.
            self._have_pc = False
            if self._row_eval is not None:
                # the decoupled solve needs the whole 1-D system: evaluate it
                # on every rank (collective-safe: all ranks do the same)
                jac_vals = np.asarray(root._lambdified_jac_values(np.asarray(vals, dtype=float))).reshape(-1)
                r = np.asarray(root.eval_residuals(root.get_vars_values())).reshape(-1)
            self._decoupled_init(root, jac_vals, r, parts)
            self.stats["init_decoupled"] = self.stats.get("init_decoupled", 0) + 1
            return
        if not ok:
            self._have_pc = False
            for b in self.blocks:
                b._jac_force = True
            why = (ksp.getConvergedReason() if self._ksp is not None
                   else "PETSc error, solver reset")
            raise ExternalSolveError(
                f"monolithic FEM linear solve failed (KSP reason {why})")

        # unpack
        steps = []
        sarr = sol.getArray(readonly=True)
        for k, (b, p) in enumerate(zip(self.blocks, parts)):
            dx = p["R"].duplicate()
            dx.getArray()[:] = sarr[pos[k]]
            steps.append(dx)
        dpos = sarr[pos[nb]].copy()
        del sarr
        if comm.size > 1 and n_v:
            full = np.empty(int(self._sys_counts.sum()))
            comm.Allgatherv(np.ascontiguousarray(dpos, dtype=np.float64),
                            [full, self._sys_counts.astype(np.int64).tolist()])
            dpos = full
        root.delta_values[:] = dpos[self._varpos] if n_v else dpos
        norm = 0.0
        for b, dx in zip(self.blocks, steps):
            norm = max(norm, b._mono_set_step(dx))
        self._step_norm = norm
        self.stats["iterations"] += 1
        self._watch_contraction(norm)

    def _watch_contraction(self, norm):
        """``jacobian="adaptive"``: refresh the field Jacobian / preconditioner
        when the coupled Newton iteration contracts slowly (ratio of successive
        step norms > 0.2) or needs many iterations."""
        skey = tuple((b._step_counter, b._mono_mode) + tuple(b._last_tblock or ())
                     for b in self.blocks)
        if skey != getattr(self, "_watch_key", None):
            self._watch_key, self._watch_prev, self._watch_n = skey, None, 0
        self._watch_n += 1
        prev = self._watch_prev
        slow = (prev is not None and prev > 0.0 and norm > 0.2 * prev) or self._watch_n >= 4
        if slow and norm > 0.0:
            for b in self.blocks:
                if b._jac_policy == "adaptive":
                    b._jac_force = True
        self._watch_prev = norm

    def _decoupled_init(self, root, jac_vals, r, parts):
        from scipy.sparse.linalg import splu
        n_v = self.n_v
        dy = np.zeros(n_v)
        if self.comm.rank == 0 and n_v:
            J = sps.csc_matrix((jac_vals, (self._jac_rows, self._jac_cols)), shape=(n_v, n_v))
            try:
                dy = splu(J).solve(r)
                if not np.all(np.isfinite(dy)):
                    dy = np.zeros(n_v)
            except RuntimeError:
                dy = np.zeros(n_v)
        dy = self.comm.bcast(dy, root=0)
        root.delta_values[:] = dy
        norm = 0.0
        for b, p in zip(self.blocks, parts):
            rhs = p["R"].copy()
            if p["C"].nnz and np.any(dy):
                cl = p["C"] @ dy
                arr = rhs.getArray()
                arr -= cl
            ksp = b._mono_prob.solver.getKSP()
            ksp.setOperators(p["A"], p["A"])
            ksp.getPC().setReusePreconditioner(False)
            dx = rhs.duplicate()
            ksp.solve(rhs, dx)
            rhs.destroy()
            if ksp.getConvergedReason() <= 0:
                raise ExternalSolveError("FEM block solve failed in the dt = 0 "
                                         "consistency solve")
            norm = max(norm, b._mono_set_step(dx))
        self._step_norm = norm
        self.stats["iterations"] += 1

    def _solve(self, ksp, M, rhs, sol, refresh):
        pc = ksp.getPC()
        if refresh:
            pc.setReusePreconditioner(False)
        else:
            pc.setReusePreconditioner(True)
        ksp.setOperators(M, M)
        sol.set(0.0)
        try:
            ksp.solve(rhs, sol)
        except PETSc.Error:
            # a failed factorisation inside the solve (e.g. the singular dt = 0
            # system under MPI) can leave PETSc objects locked: start afresh
            self._reset_solver()
            return False
        reason = ksp.getConvergedReason()
        self.stats["ksp_its"] += ksp.getIterationNumber()
        if reason in (PETSc.KSP.ConvergedReason.DIVERGED_MAX_IT,
                      PETSc.KSP.ConvergedReason.DIVERGED_BREAKDOWN):
            # stalled at round-off: accept when the TRUE residual is at the floor
            res = rhs.duplicate()
            M.mult(sol, res)
            res.aypx(-1.0, rhs)
            rr = res.norm()
            res.destroy()
            # (Newton still converges with a 1e-6 relative linear residual;
            # below round-off there is nothing left to gain)
            if rr <= max(self._round_floor, 1e-6 * self._rn):
                self.stats["ksp_floor_accepts"] = self.stats.get("ksp_floor_accepts", 0) + 1
                reason = 1
        if refresh:
            self.stats["factorisations"] += 1
            self._have_pc = reason > 0
        return reason > 0

    def _step_now(self):
        return self.blocks[0]._step_counter

    def _note_ilu_failure(self, reason):
        st = self.stats
        step = self._step_now()
        st["sys_fallback"] = st.get("sys_fallback", 0) + 1
        st["sys_fallback_reasons"] = st.get("sys_fallback_reasons", []) + [reason]
        pc_failed = reason == PETSc.KSP.ConvergedReason.DIVERGED_PCSETUP_FAILED
        if pc_failed and self._ilu_ok_steps == 0:
            self._fb_structural = True       # never factorable: stay on MUMPS
            self._fb_retry_at = None
        else:
            if (self._fb_recovered_at is not None
                    and step - self._fb_recovered_at < self._fb_backoff):
                # failed again soon after recovering: wait longer next time
                self._fb_backoff = min(2 * self._fb_backoff, _FB_BACKOFF_MAX)
            else:
                self._fb_backoff = _FB_BACKOFF0
            self._fb_retry_at = step + self._fb_backoff
        self._sys_fallback = True

    def _track_steps(self):
        """Called at every Newton iteration: count completed ILU steps and
        switch back from MUMPS once the back-off has elapsed (only at the
        start of a step, never inside a Newton solve)."""
        step = self._step_now()
        if step == self._seen_step:
            return
        if self._seen_step is not None and not self._sys_fallback:
            self._ilu_ok_steps += step - self._seen_step
        self._seen_step = step
        if (self._sys_fallback and self._fb_retry_at is not None
                and step >= self._fb_retry_at):
            self._sys_fallback = False
            self._fb_retry_at = None
            self._fb_recovered_at = step
            self.stats["sys_recoveries"] = self.stats.get("sys_recoveries", 0) + 1
            self._reset_solver()

    def _reset_solver(self):
        if self._ksp is not None:
            self._ksp.destroy()
            self._ksp = None
        self._destroy_system()
        self._have_pc = False

    def step_norm(self):
        return self._step_norm

    def apply_step(self, lam):
        for b in self.blocks:
            b._mono_apply(lam)

    def destroy(self):
        self._destroy_system()
        if self._ksp is not None:
            self._ksp.destroy()
            self._ksp = None


def _same_pattern(a, b):
    return (a[0].shape == b[0].shape and a[1].shape == b[1].shape
            and np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))


def _petsc_csr(m):
    m = m.tocsr()
    m.sum_duplicates()
    m.sort_indices()
    return (m.indptr.astype(PETSc.IntType), m.indices.astype(PETSc.IntType),
            np.asarray(m.data, dtype=PETSc.ScalarType))
