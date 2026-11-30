"""Small FEM models shared by the FEM tests (and the MPI subprocess script)."""

from __future__ import annotations

import math

import numpy as np
import ufl

from hydrogen import Model
from hydrogen.components.control.control_components import Constant
from hydrogen.components.thermofluid.walls import FixedTemperature
from hydrogen.fem import FEMMesh, FEMModel, Field, Material, PointProbe

# ---------------------------------------------------------------------- #
# 1. slab: Dirichlet hot face, cold face coupled to a hydrogen reservoir
# ---------------------------------------------------------------------- #
L, AREA = 1.0, 0.01
K, RHO, CP = 15.0, 7900.0, 500.0
T0, T_HOT, T_COLD = 300.0, 400.0, 300.0
ALPHA = K / (RHO * CP)


class Slab(FEMModel):
    def __init__(self, n=(20, 1, 1), **kw):
        self.n = n
        super().__init__(**kw)

    def declare_mesh(self, comm):
        fm = FEMMesh.box(comm, (0, 0, 0), (L, 0.1, 0.1), self.n)
        fm.tag_surface("hot", lambda x: np.isclose(x[0], 0.0))
        fm.tag_surface("cold", lambda x: np.isclose(x[0], L))
        return fm

    def declare_materials(self):
        return {"all": Material(k=K, rho=RHO, cp=CP)}

    def declare_fields(self):
        return {"T": Field(initial=T0)}

    def declare_components(self):
        self.add_parameter("T_hot", T_HOT, "K")
        self.add_interface_bundle("cold_side", surface="cold", T_init=T0)

    def declare_residual(self, f, v, m, D, dx):
        T = f.T
        return (m.rho * m.cp * D(T) * v.T
                + m.k * ufl.inner(ufl.grad(T), ufl.grad(v.T))) * dx()

    def declare_dirichlet(self, p):
        return [("T", "hot", p.T_hot)]

    def declare_outputs(self, f, ds):
        return {"T_probe": PointProbe(f.T, (0.37, 0.05, 0.05)),
                "T_cold_avg": (f.T / AREA) * ds("cold")}


class SlabPlant(Model):
    def __init__(self, **slab_kw):
        self.slab_kw = slab_kw
        super().__init__()

    def declare_components(self):
        self.add_component("slab", Slab(**self.slab_kw))
        self.add_component("sink", FixedTemperature(T_set=T_COLD))

    def declare_equations(self):
        self.connect(self["slab"].ports["cold_side_0"], self["sink"].ports["heat"])
        return []


def slab_Q_exact(t):
    """Heat flow INTO the slab through the cold face (Dirichlet-Dirichlet series)."""
    s = sum(((-1) ** n) * math.exp(-(n * math.pi) ** 2 * ALPHA * t / L**2)
            for n in range(1, 200))
    return K * AREA * (-(T_HOT - T_COLD) - 2 * (T_HOT - T_COLD) * s) / L


def slab_T_exact(x, t):
    s = sum((2 * (T_HOT - T_COLD) / (n * math.pi)) * math.sin(n * math.pi * x / L)
            * math.exp(-(n * math.pi) ** 2 * ALPHA * t / L**2) for n in range(1, 400))
    return T_COLD + (T_HOT - T_COLD) * (1 - x / L) - s


# ---------------------------------------------------------------------- #
# 2. Robin slab (steady analytic)
# ---------------------------------------------------------------------- #
H_ROBIN, T_INF = 25.0, 280.0


class RobinSlab(FEMModel):
    def declare_mesh(self, comm):
        fm = FEMMesh.box(comm, (0, 0, 0), (L, 0.1, 0.1), (16, 1, 1))
        fm.tag_surface("hot", lambda x: np.isclose(x[0], 0.0))
        fm.tag_surface("cooled", lambda x: np.isclose(x[0], L))
        return fm

    def declare_materials(self):
        return {"all": Material(k=K, rho=RHO, cp=CP)}

    def declare_fields(self):
        return {"T": Field(initial=T0)}

    def declare_components(self):
        self.add_parameter("h", H_ROBIN, "W/m2/K")
        self.add_parameter("T_inf", T_INF, "K")
        self.add_interface_bundle("hot_side", surface="hot", T_init=T_HOT)

    def declare_residual(self, f, v, m, D, dx, p):
        T = f.T
        return ((m.rho * m.cp * D(T) * v.T + m.k * ufl.inner(ufl.grad(T), ufl.grad(v.T))) * dx()
                + self.robin(T, v.T, h=p.h, T_inf=p.T_inf, on="cooled"))

    def declare_outputs(self, f, ds, p):
        return {"Q_loss": p.h * (f.T - p.T_inf) * ds("cooled")}


class RobinPlant(Model):
    def declare_components(self):
        self.add_component("slab", RobinSlab())
        self.add_component("src", FixedTemperature(T_set=T_HOT))

    def declare_equations(self):
        self.connect(self["slab"].ports["hot_side_0"], self["src"].ports["heat"])
        return []


# ---------------------------------------------------------------------- #
# 3. Joule-heated wire: phi on a submesh, sigma(T), k(T), cp(T), D(H(T))
# ---------------------------------------------------------------------- #
LX, LY, W, U = 0.2, 0.05, 0.01, 0.05
SIGMA0 = 5.8e7


def _in_wire(x):
    return np.abs(x[1] - LY / 2) <= W / 2 + 1e-12


class Sand(Material):
    rho = 1600.0

    def k(self, T):
        return 0.3 + 1e-3 * (T - 300.0)

    def cp(self, T):
        return 800.0 + 0.5 * (T - 300.0)


class Copper(Material):
    rho = 8900.0
    k = 390.0

    def cp(self, T):
        return 385.0 + 0.1 * (T - 300.0)

    def sigma(self, T):
        return SIGMA0 / (1 + 3.9e-3 * (T - 300.0))


class Heater(FEMModel):
    def declare_mesh(self, comm):
        fm = FEMMesh.box(comm, (0, 0), (LX, LY), (20, 10), cell="triangle")
        fm.tag_region("wire", _in_wire)
        fm.tag_region("sand", lambda x: ~_in_wire(x))
        fm.tag_surface("wire_a", lambda x: np.isclose(x[0], 0) & _in_wire(x))
        fm.tag_surface("wire_b", lambda x: np.isclose(x[0], LX) & _in_wire(x))
        return fm

    def declare_materials(self):
        return {"sand": Sand(), "wire": Copper()}

    def declare_fields(self):
        return {"T": Field(initial=300.0), "phi": Field(dynamic=False, region="wire")}

    def declare_components(self):
        self.add_input("U", 0.0, "V")

    def declare_residual(self, f, v, m, D, dx):
        T, phi = f.T, f.phi
        g = ufl.grad
        return ((m.rho * D(m.H(T)) * v.T + m.k(T) * ufl.inner(g(T), g(v.T))) * dx()
                + m.sigma(T) * ufl.inner(g(phi), g(v.phi)) * dx("wire")
                - m.sigma(T) * ufl.inner(g(phi), g(phi)) * v.T * dx("wire"))

    def declare_dirichlet(self, p):
        return [("phi", "wire_a", p.U), ("phi", "wire_b", 0.0)]

    def declare_outputs(self, f, m, dx, ds, n):
        # current leaving through terminal b, j = -sigma grad(phi)
        return {"I": -m.sigma(f.T) * ufl.inner(ufl.grad(f.phi), n) * ds("wire_b"),
                "P": m.sigma(f.T) * ufl.inner(ufl.grad(f.phi), ufl.grad(f.phi)) * dx("wire"),
                "E": m.rho * m.H(f.T) * dx()}


class HeaterRig(Model):
    def declare_components(self):
        self.add_component("src", Constant(k=U))
        self.add_component("heater", Heater())

    def declare_equations(self):
        self.connect(self["src"].ports["y"], self["heater"].ports["U"])
        return []
