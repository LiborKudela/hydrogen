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
    return opts


def _krylov_options():
    """GMRES + Schur-complement fieldsplit.

    Splits: ``fem`` (all FEM blocks, block-diagonal ``A``; AMG) and ``sys``
    (hydrogen's unknowns).  The 1-D block is preconditioned with
    ``S_p = J - B diag(A)^-1 C`` (``selfp``), which stays nonsingular when an
    interface flux acts as a Lagrange multiplier (its own 1-D row then has no
    direct dependence on it, so ``J`` alone is singular)."""
    amg = "hypre" if PETSc.Sys.hasExternalPackage("hypre") else "gamg"
    opts = {
        "ksp_type": "fgmres",
        "ksp_rtol": 1e-10,
        "ksp_atol": 1e-14,
        "ksp_max_it": 300,
        "ksp_gmres_restart": 100,
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "schur",
        "pc_fieldsplit_schur_fact_type": "full",
        "pc_fieldsplit_schur_precondition": "selfp",
        "fieldsplit_fem_ksp_type": "preonly",
        "fieldsplit_fem_pc_type": amg,
        # the 1-D block is small and owned by rank 0: factor its Schur
        # preconditioner redundantly (sequential LU on every rank)
        "fieldsplit_sys_ksp_type": "preonly",
        "fieldsplit_sys_pc_type": "redundant",
        "fieldsplit_sys_redundant_pc_type": "lu",
    }
    if amg == "hypre":
        opts["fieldsplit_fem_pc_hypre_type"] = "boomeramg"
    if PETSc.Sys.hasExternalPackage("mumps"):
        opts["fieldsplit_sys_redundant_pc_factor_mat_solver_type"] = "mumps"
        opts["fieldsplit_sys_redundant_mat_mumps_icntl_24"] = 1
    return opts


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
        self._n_sys_local = self.n_v if self.comm.rank == 0 else 0
        self._ksp = None
        self._sys = None          # persistent PETSc objects of the linear system
        self._have_pc = False
        self._step_norm = 0.0
        self._jac_rows = np.asarray(root._jac_sparse_rows)
        self._jac_cols = np.asarray(root._jac_sparse_cols)
        self.stats = {"iterations": 0, "factorisations": 0, "ksp_its": 0,
                      "t_build": 0.0, "t_solve": 0.0, "t_1d": 0.0}

    # ------------------------------------------------------------------ #
    def _make_ksp(self):
        ksp = PETSc.KSP().create(self.comm)
        ksp.setOptionsPrefix(_PREFIX)
        opts = _direct_options() if self.kind == "direct" else _krylov_options()
        for b in self.blocks:
            opts.update(b._ksp_user)
        o = PETSc.Options()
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
        return {"J": Jsys, "C": Cs, "Bt": Bts, "B": Bs, "nest": nest, "M": M,
                "isrows": isrows, "rhs": rhs, "sol": sol, "pos": pos,
                "A": [p["A"] for p in parts]}

    # ------------------------------------------------------------------ #
    def update_delta(self, root):
        _t0 = time.perf_counter()
        root.set_vars_values(root.get_vars_values())      # refresh `values`
        vals = root.values
        for b in self.blocks:
            b._mono_prepare()
        jac_vals = np.asarray(root._lambdified_jac_values(*vals)).reshape(-1)
        r = np.asarray(root.eval_residuals(root.get_vars_values())).reshape(-1)
        self.stats["t_1d"] += time.perf_counter() - _t0

        _t0 = time.perf_counter()
        parts = [b._mono_linearise(vals) for b in self.blocks]
        refresh = (not self._have_pc) or any(p["refreshed"] for p in parts)
        comm, n_v = self.comm, self.n_v
        nb = len(self.blocks)
        if comm.rank == 0:
            Jcsr = sps.csr_matrix((jac_vals, (self._jac_rows, self._jac_cols)),
                                  shape=(n_v, n_v))
            j_csr = _petsc_csr(Jcsr)
        else:
            j_csr = (np.zeros(1, PETSc.IntType), np.zeros(0, PETSc.IntType),
                     np.zeros(0, PETSc.ScalarType))
        c_csr = [_petsc_csr(p["C"]) for p in parts]
        b_csr = [_petsc_csr(p["Bt"]) for p in parts]
        sysm = self._sys
        same = (sysm is not None
                and _same_pattern(sysm["j"], j_csr)
                and all(_same_pattern(a, b) for a, b in zip(sysm["c"], c_csr))
                and all(_same_pattern(a, b) for a, b in zip(sysm["b"], b_csr))
                and all(p["A"] is A for p, A in zip(parts, sysm["A"])))
        same = bool(comm.allreduce(bool(same), op=MPI.LAND))   # collective decision
        if same:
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
        if comm.rank == 0:
            rarr[pos[nb]] = r
        del rarr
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
        if not ok and any(b._mono_mode == "init" for b in self.blocks):
            # dt = 0 consistency solve: a constraint on pinned (dynamic) field
            # values -- e.g. a flux whose only equation fixes the temperature of
            # a pinned wall -- makes the coupled matrix singular.  Solve the 1-D
            # part with the fields frozen (when it is solvable) and the field
            # rates given that, like the nested coupling does.
            self._have_pc = False
            self._decoupled_init(root, jac_vals, r, parts)
            self.stats["init_decoupled"] = self.stats.get("init_decoupled", 0) + 1
            return
        if not ok:
            self._have_pc = False
            raise ExternalSolveError(
                f"monolithic FEM linear solve failed (KSP reason "
                f"{ksp.getConvergedReason()})")

        # unpack
        steps = []
        sarr = sol.getArray(readonly=True)
        for k, (b, p) in enumerate(zip(self.blocks, parts)):
            dx = p["R"].duplicate()
            dx.getArray()[:] = sarr[pos[k]]
            steps.append(dx)
        dy = sarr[pos[nb]].copy() if comm.rank == 0 else None
        del sarr
        dy = comm.bcast(dy, root=0)
        root.delta_values[:] = dy
        norm = 0.0
        for b, dx in zip(self.blocks, steps):
            norm = max(norm, b._mono_set_step(dx))
        self._step_norm = norm
        self.stats["iterations"] += 1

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
