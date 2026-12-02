"""Generic interfaces (`FEMModel.add_interface`): channel maps, local flux laws,
auto ports and dimension factors, against steady analytic solutions."""

from __future__ import annotations

import math

import numpy as np
import pytest
import ufl

from hydrogen import Model
from hydrogen.components.thermofluid.ports import ThermalPort_TQ
from hydrogen.components.thermofluid.walls import FixedTemperature
from hydrogen.fem import (AlongPath, Average, FEMMesh, FEMModel, Field, Input, LocalFlux,
                          Material, UniformFlux)

from .models import AREA, CP, K, L, RHO, T0, T_COLD, T_HOT
from .test_fem_io_mpi import _run

H_ROBIN = 40.0


def _steady(m, n=40, dt=5e6):
    m.set_scheme_coeffs(1.0, 0.0, 1.0, 0.0)          # implicit Euler
    for _ in range(n):
        m.solve_dae_step(dt)
        m.next_step()


class IfSlab(FEMModel):
    """Slab with a Dirichlet hot face; the cold face is a generic interface."""

    def __init__(self, kind="uniform", dim=3, n=20, **kw):
        self.kind, self.dim, self.n = kind, dim, n
        super().__init__(**kw)

    def declare_mesh(self, comm):
        if self.dim == 3:
            fm = FEMMesh.box(comm, (0, 0, 0), (L, 0.1, 0.1), (self.n, 2, 2))
        elif self.dim == 2:
            fm = FEMMesh.box(comm, (0, 0), (L, 0.1), (self.n, 2), cell="triangle")
        else:
            fm = FEMMesh.interval(comm, 0.0, L, self.n)
        fm.tag_surface("hot", lambda x: np.isclose(x[0], 0.0))
        fm.tag_surface("cold", lambda x: np.isclose(x[0], L))
        return fm

    def declare_materials(self):
        return {"all": Material(k=K, rho=RHO, cp=CP)}

    def declare_fields(self):
        return {"T": Field(initial=T0)}

    def declare_components(self):
        kw = {"initial": {"T": T0}}
        if self.dim == 2:
            kw["depth"] = 0.1                    # 2-D: per-depth model x depth
        elif self.dim == 1:
            kw["cross_section"] = AREA           # 1-D: x cross-section
        if self.kind == "uniform":               # = add_interface_bundle
            self.add_interface("cold_side", "cold", port=ThermalPort_TQ,
                               channels={"T": Average("T"), "Q_dot": UniformFlux("T")}, **kw)
        else:                                    # Robin film on the field side
            self.add_interface("cold_side", "cold", port="auto",
                               channels={"T": Input(), "Q_dot": LocalFlux(
                                   "T", lambda f, port: H_ROBIN * (port.T - f.T))}, **kw)

    def declare_residual(self, f, v, m, D, dx):
        T = f.T
        return (m.rho * m.cp * D(T) * v.T + m.k * ufl.inner(ufl.grad(T), ufl.grad(v.T))) * dx()

    def declare_dirichlet(self):
        return [("T", "hot", T_HOT)]


class IfPlant(Model):
    def __init__(self, **kw):
        self.kw = kw
        super().__init__()

    def declare_components(self):
        self.add_component("slab", IfSlab(**self.kw))
        self.add_component("sink", FixedTemperature(T_set=T_COLD))

    def declare_equations(self):
        self.connect(self["slab"].ports["cold_side_0"], self["sink"].ports["heat"])
        return []


def _plant(**kw):
    m = IfPlant(**kw)
    m.instantiate(lambda_cache_dir=False)
    m.initialise()
    _steady(m)
    return m


Q_EXACT = -K * AREA * (T_HOT - T_COLD) / L                  # into the slab at the cold face
Q_ROBIN = -(T_HOT - T_COLD) / (L / (K * AREA) + 1.0 / (H_ROBIN * AREA))


def test_uniform_flux_interface_equals_bundle():
    m = _plant(kind="uniform")
    assert m.state_value("IfPlant.slab.cold_side_Q_dot_0") == pytest.approx(Q_EXACT, rel=1e-9)
    assert m.state_value("IfPlant.slab.cold_side_T_0") == pytest.approx(T_COLD, abs=1e-8)


def test_local_robin_flux_with_auto_port():
    """The film law lives on the field side: the port brings the sink
    temperature in, the heat flow out (port kind adopted from the sink)."""
    m = _plant(kind="robin")
    assert m["slab"].ports["cold_side_0"].kind == m["sink"].ports["heat"].kind
    assert m.state_value("IfPlant.slab.cold_side_Q_dot_0") == pytest.approx(Q_ROBIN, rel=1e-9)


@pytest.mark.parametrize("dim", [2, 1])
def test_dimension_factors_give_physical_flows(dim):
    """2-D with depth, 1-D with cross-section: the same flow as the 3-D slab."""
    m = _plant(kind="robin", dim=dim)
    assert m.state_value("IfPlant.slab.cold_side_Q_dot_0") == pytest.approx(Q_ROBIN, rel=1e-9)


R1, R2, HZ = 0.05, 0.15, 0.2


class Shell(FEMModel):
    """Axisymmetric (r, z) cylindrical shell: T = T_HOT at r1, interface at r2."""

    def declare_mesh(self, comm):
        fm = FEMMesh.box(comm, (R1, 0), (R2, HZ), (40, 4), cell="triangle")
        fm.tag_surface("inner", lambda x: np.isclose(x[0], R1))
        fm.tag_surface("outer", lambda x: np.isclose(x[0], R2))
        return fm

    def declare_fields(self):
        return {"T": Field(dynamic=False, initial=T0)}

    def declare_components(self):
        self.add_interface("wall", "outer", axisymmetric=True, initial={"T": T0},
                           channels={"T": Average("T"), "Q_dot": UniformFlux("T")})

    def declare_residual(self, f, v, x, dx):
        r = x[0]
        return K * ufl.inner(ufl.grad(f.T), ufl.grad(v.T)) * 2 * math.pi * r * dx()

    def declare_dirichlet(self):
        return [("T", "inner", T_HOT)]


class ShellPlant(Model):
    def declare_components(self):
        self.add_component("shell", Shell())
        self.add_component("sink", FixedTemperature(T_set=T_COLD))

    def declare_equations(self):
        self.connect(self["shell"].ports["wall_0"], self["sink"].ports["heat"])
        return []


def test_axisymmetric_interface():
    m = ShellPlant()
    m.instantiate(lambda_cache_dir=False)
    m.initialise()
    Q = 2 * math.pi * K * HZ * (T_COLD - T_HOT) / math.log(R2 / R1)
    assert m.state_value("ShellPlant.shell.wall_Q_dot_0") == pytest.approx(Q, rel=2e-3)


class Bar1D(IfSlab):
    """Robin interface split into patches along the face (one per segment)."""

    def declare_mesh(self, comm):
        fm = FEMMesh.box(comm, (0, 0, 0), (L, 0.1, 0.1), (10, 4, 4))
        fm.tag_surface("hot", lambda x: np.isclose(x[0], 0.0))
        fm.tag_surface("cold", lambda x: np.isclose(x[0], L))
        return fm

    def declare_components(self):
        self.add_interface("cold_side", "cold", port="auto",
                           partition=AlongPath([[L, 0.0, 0.05], [L, 0.1, 0.05]], 4),
                           initial={"T": T0},
                           channels={"T": Input(), "Q_dot": LocalFlux(
                               "T", lambda f, port: H_ROBIN * (port.T - f.T))})


class MultiPlant(Model):
    def declare_components(self):
        self.add_component("slab", Bar1D(kind="robin"))
        for i in range(4):
            self.add_component(f"sink{i}", FixedTemperature(T_set=T_COLD))

    def declare_equations(self):
        for i in range(4):
            self.connect(self["slab"].ports[f"cold_side_{i}"], self[f"sink{i}"].ports["heat"])
        return []


def test_patched_robin_interface_sums_to_total():
    m = MultiPlant()
    m.instantiate(lambda_cache_dir=False)
    m.initialise()
    _steady(m)
    Q = [m.state_value(f"MultiPlant.slab.cold_side_Q_dot_{i}") for i in range(4)]
    assert sum(Q) == pytest.approx(Q_ROBIN, rel=1e-9)
    assert np.allclose(Q, Q_ROBIN / 4, rtol=1e-6)


def test_interfaces_mpi():
    ref = _run(1, "iface")
    par = _run(3, "iface")
    assert par["Q"] == pytest.approx(ref["Q"], rel=1e-9)
    assert par["Q"] == pytest.approx(Q_ROBIN, rel=1e-9)


# ---------------------------------------------------------------------- #
# finite-volume / weak-boundary helpers
# ---------------------------------------------------------------------- #
class HelperSlab(IfSlab):
    """Same slab, hot face imposed weakly: DG0 + two-point helpers, or CG +
    Nitsche."""

    def __init__(self, element, **kw):
        self.element = element
        super().__init__(kind="uniform", **kw)

    def declare_mesh(self, comm):
        fm = FEMMesh.box(comm, (0, 0, 0), (L, 0.1, 0.1), (20, 1, 1), cell="hexahedron")
        fm.tag_surface("hot", lambda x: np.isclose(x[0], 0.0))
        fm.tag_surface("cold", lambda x: np.isclose(x[0], L))
        return fm

    def declare_fields(self):
        return {"T": Field(self.element, initial=T0)}

    def declare_residual(self, f, v, m, D, dx, model):
        T, w = f.T, v.T
        res = m.rho * m.cp * D(T) * w * dx() + model.weak_dirichlet(T, w, T_HOT, "hot", k=K)
        if self.element[1] == 0:
            return res + model.two_point_flux(K, T, w)
        return res + K * ufl.inner(ufl.grad(T), ufl.grad(w)) * dx()

    def declare_dirichlet(self):
        return []


class HelperPlant(IfPlant):
    def declare_components(self):
        self.add_component("slab", HelperSlab(**self.kw))
        self.add_component("sink", FixedTemperature(T_set=T_COLD))


@pytest.mark.parametrize("element", [("DG", 0), ("Lagrange", 1)])
def test_weak_dirichlet_helpers(element):
    m = HelperPlant(element=element)
    m.instantiate(lambda_cache_dir=False)
    m.initialise()
    _steady(m)
    Q = m.state_value("HelperPlant.slab.cold_side_Q_dot_0")
    if element[1] == 0:          # FV: exact, the interface reads the last cell centre
        assert Q == pytest.approx(-K * AREA * (T_HOT - T_COLD) / (L - 0.5 * L / 20), rel=1e-10)
    else:                        # Nitsche: consistent, converges to the exact flux
        assert Q == pytest.approx(Q_EXACT, rel=1e-6)
