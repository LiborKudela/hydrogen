"""Models for the capability probes (`test_fem_probes.py` and the MPI driver):
DG0 finite volume, two coupled FEM blocks, vector elasticity, Taylor-Hood
Stokes."""

from __future__ import annotations

import numpy as np
import ufl
from dolfinx import fem

from hydrogen import Model
from hydrogen.components.thermofluid.walls import FixedTemperature
from hydrogen.fem import FEMMesh, FEMModel, Field, Material, PointProbe

from .models import AREA, CP, K, L, RHO, T0, T_COLD, T_HOT

# ---------------------------------------------------------------------- #
# 1. cell-centred finite volume: DG0 + two-point fluxes over dS
# ---------------------------------------------------------------------- #


class FVSlab(FEMModel):
    """Same physics as `models.Slab`, discretised as cell-centred FV on hexes:
    hot face weak (two-point) Dirichlet, cold face a thermal bundle."""

    def __init__(self, n=40, mesh_dir=None, **kw):
        self.n, self.mesh_dir = n, mesh_dir
        super().__init__(**kw)

    def declare_mesh(self, comm):
        if self.mesh_dir is not None:
            return FEMMesh.load(self.mesh_dir, comm)
        fm = FEMMesh.box(comm, (0, 0, 0), (L, 0.1, 0.1), (self.n, 1, 1), cell="hexahedron")
        fm.tag_surface("hot", lambda x: np.isclose(x[0], 0.0))
        fm.tag_surface("cold", lambda x: np.isclose(x[0], L))
        return fm

    def declare_fields(self):
        return {"T": Field(("DG", 0), initial=T0)}

    def declare_components(self):
        self.add_parameter("T_hot", T_HOT, "K")
        self.add_interface_bundle("cold_side", surface="cold", T_init=T0)

    def declare_residual(self, f, v, D, dx, dS, ds, x, n, p, model):
        T, w = f.T, v.T
        xc = fem.Function(fem.functionspace(model.mesh, ("DG", 0, (3,))))
        xc.interpolate(lambda X: X)              # DG0 interpolation = cell midpoint
        d_cc = ufl.sqrt(ufl.dot(ufl.jump(xc), ufl.jump(xc)))
        d_cf = ufl.dot(x - xc, n)
        return (RHO * CP * D(T) * w * dx()
                + K * ufl.jump(T) * ufl.jump(w) / d_cc * dS
                + K * (T - p.T_hot) / d_cf * w * ds("hot"))


class FVPlant(Model):
    def __init__(self, n=40, mesh_dir=None, **kw):
        self.n, self.mesh_dir, self.kw = n, mesh_dir, kw
        super().__init__()

    def declare_components(self):
        self.add_component("slab", FVSlab(n=self.n, mesh_dir=self.mesh_dir, **self.kw))
        self.add_component("sink", FixedTemperature(T_set=T_COLD))

    def declare_equations(self):
        self.connect(self["slab"].ports["cold_side_0"], self["sink"].ports["heat"])
        return []


def fv_steady_Q(n):
    """Steady heat flow into the slab at the cold bundle: two-point FV is exact
    for the linear profile, and the bundle reads the first cell's value
    (half a cell from the face)."""
    return -K * AREA * (T_HOT - T_COLD) / (L - 0.5 * L / n)


# ---------------------------------------------------------------------- #
# 2. two FEM blocks coupled through their interface bundles
# ---------------------------------------------------------------------- #


class HalfSlab(FEMModel):
    """Slab ``[0, L/2]``: Dirichlet on the outer face, a bundle on the inner."""

    def __init__(self, n, T_outer, side, **kw):
        self.n, self.T_outer, self.side = n, T_outer, side
        super().__init__(**kw)

    def declare_mesh(self, comm):
        fm = FEMMesh.box(comm, (0, 0, 0), (L / 2, 0.1, 0.1), (self.n, 2, 2))
        outer, inner = (0.0, L / 2) if self.side == "left" else (L / 2, 0.0)
        fm.tag_surface("outer", lambda x: np.isclose(x[0], outer))
        fm.tag_surface("inner", lambda x: np.isclose(x[0], inner))
        return fm

    def declare_materials(self):
        return {"all": Material(k=K, rho=RHO, cp=CP)}

    def declare_fields(self):
        return {"T": Field(initial=T0)}

    def declare_components(self):
        self.add_interface_bundle("contact", surface="inner", T_init=T0)

    def declare_residual(self, f, v, m, D, dx):
        T = f.T
        return (m.rho * m.cp * D(T) * v.T + m.k * ufl.inner(ufl.grad(T), ufl.grad(v.T))) * dx()

    def declare_dirichlet(self):
        return [("T", "outer", self.T_outer)]


class TwoBlocks(Model):
    """Two non-matching meshes (``n_a`` / ``n_b`` cells along x) in series."""

    def __init__(self, n_a=10, n_b=7, **kw):
        self.n_a, self.n_b, self.kw = n_a, n_b, kw
        super().__init__()

    def declare_components(self):
        self.add_component("a", HalfSlab(self.n_a, T_HOT, "left", **self.kw))
        self.add_component("b", HalfSlab(self.n_b, T_COLD, "right", **self.kw))

    def declare_equations(self):
        self.connect(self["a"].ports["contact_0"], self["b"].ports["contact_0"])
        return []


# ---------------------------------------------------------------------- #
# 3. vector field: linear elastic bar under an input traction
# ---------------------------------------------------------------------- #
E_MOD, L_BAR, A_BAR = 2.0e11, 1.0, 0.01


class Bar(FEMModel):
    """Quasi-static bar, clamped at x=0, axial load ``F`` [N] at x=L (nu=0:
    exactly uniaxial, u_x = F x / (E A))."""

    def declare_mesh(self, comm):
        fm = FEMMesh.box(comm, (0, 0, 0), (L_BAR, 0.1, 0.1), (12, 2, 2))
        fm.tag_surface("clamp", lambda x: np.isclose(x[0], 0.0))
        fm.tag_surface("tip", lambda x: np.isclose(x[0], L_BAR))
        return fm

    def declare_fields(self):
        return {"u": Field(("Lagrange", 1, (3,)), dynamic=False, initial=0.0)}

    def declare_components(self):
        self.add_input("F", 0.0, "N")

    def declare_residual(self, f, v, ds, p):
        u, w = f.u, v.u
        eps = ufl.sym(ufl.grad(u))
        sigma = E_MOD * eps                       # nu = 0, lambda = 0, mu = E/2
        t = ufl.as_vector((p.F / A_BAR, 0.0, 0.0))
        return ufl.inner(sigma, ufl.grad(w)) * ufl.dx - ufl.inner(t, w) * ds("tip")

    def declare_dirichlet(self):
        return [("u", "clamp", (0.0, 0.0, 0.0))]

    def declare_outputs(self, f, ds):
        return {"u_tip": f.u[0] / A_BAR * ds("tip"),
                "u_mid": PointProbe(f.u, (0.5, 0.05, 0.05), component=0)}


class BarRig(Model):
    def declare_components(self):
        from hydrogen.components.control.control_components import Constant
        self.add_component("load", Constant(k=1.0e6))
        self.add_component("bar", Bar())

    def declare_equations(self):
        self.connect(self["load"].ports["y"], self["bar"].ports["F"])
        return []


# ---------------------------------------------------------------------- #
# 4. Taylor-Hood Stokes: plane Poiseuille channel, coupled solve (no
#    pressure correction)
# ---------------------------------------------------------------------- #
MU, H_CH, L_CH, U_MAX = 1.0e-3, 0.1, 0.5, 0.01


class Channel(FEMModel):
    def declare_mesh(self, comm):
        fm = FEMMesh.box(comm, (0, 0), (L_CH, H_CH), (20, 8), cell="triangle")
        fm.tag_surface("inlet", lambda x: np.isclose(x[0], 0.0))
        fm.tag_surface("outlet", lambda x: np.isclose(x[0], L_CH))
        fm.tag_surface("walls", lambda x: np.isclose(x[1], 0.0) | np.isclose(x[1], H_CH))
        return fm

    def declare_fields(self):
        return {"u": Field(("Lagrange", 2, (2,)), dynamic=False, initial=0.0),
                "p": Field(("Lagrange", 1), dynamic=False, initial=0.0)}

    def declare_residual(self, f, v, dx):
        u, p, w, q = f.u, f.p, v.u, v.p
        return (MU * ufl.inner(ufl.grad(u), ufl.grad(w)) - p * ufl.div(w)
                - q * ufl.div(u)) * dx()

    def declare_dirichlet(self):
        def inflow(x):
            return np.stack([4 * U_MAX * x[1] * (H_CH - x[1]) / H_CH**2,
                             np.zeros(x.shape[1])])
        return [("u", "inlet", inflow), ("u", "walls", (0.0, 0.0))]

    def declare_outputs(self, f, ds):
        return {"p_in": f.p / H_CH * ds("inlet"), "p_out": f.p / H_CH * ds("outlet"),
                "u_c": PointProbe(f.u, (0.3, H_CH / 2), component=0)}


class ChannelRig(Model):
    def declare_components(self):
        self.add_component("ch", Channel())

    def declare_equations(self):
        return []


def poiseuille_dp():
    """Pressure drop of plane Poiseuille flow with centre-line speed U_MAX."""
    return 8 * MU * U_MAX * L_CH / H_CH**2
