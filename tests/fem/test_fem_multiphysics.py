"""Joule heating (submesh potential + nonlinear materials) and 1-D pipe coupling."""

from __future__ import annotations

import numpy as np
import pytest
import ufl
from mpi4py import MPI

import gmsh
from hydrogen import CoolPropMedium, Model
from hydrogen.components.thermofluid.flow import AmbientInlet, SegmentedChannel
from hydrogen.fem import AlongPath, FEMMesh, FEMModel, Field, Material
from hydrogen.fem.materials import Material as _M

from .models import LX, SIGMA0, U, W, HeaterRig


def test_enthalpy_is_derived_from_cp():
    class M(_M):
        T_ref = 300.0

        def cp(self, T):
            return 800.0 + 0.5 * (T - 300.0)

    from hydrogen.fem.materials import _enthalpy_expr
    import sympy as sp
    # evaluate the UFL result through the SymPy bridge with a float "field"
    H = _enthalpy_expr(M(), 350.0, {})
    assert float(H) == pytest.approx(800.0 * 50 + 0.25 * 50**2)


def test_joule_heating_submesh_energy_conservation():
    m = HeaterRig()
    m.instantiate(lambda_cache_dir=False)
    m.initialise()
    heater = m["heater"]
    assert not heater._affine            # sigma(T), k(T), cp(T): nonlinear
    for _ in range(12):
        m.solve_dae_step(5.0)
        m.next_step()
    t = np.asarray(m.record["time"])
    I = np.asarray(m.series("HeaterRig.heater.I"))
    P = np.asarray(m.series("HeaterRig.heater.P"))
    E = np.asarray(m.series("HeaterRig.heater.E"))
    # t = 0: cold wire, Ohm's law per unit depth
    assert I[0] == pytest.approx(U * SIGMA0 * W / LX, rel=1e-9)
    assert P[0] == pytest.approx(U * I[0], rel=1e-9)
    # CN on D(H(T)) conserves energy exactly: dE = trapezoid of the Joule power
    e_in = np.sum(0.5 * (P[1:] + P[:-1]) * np.diff(t))
    assert E[-1] - E[0] == pytest.approx(e_in, rel=1e-8)
    # the wire heats -> sigma drops -> current falls
    assert I[-1] < 0.9 * I[0]


# ---------------------------------------------------------------------- #
D_PIPE, L_PIPE, N_SEG, R_OUT = 0.05, 1.0, 6, 0.04
T_HOT, T_AMB, M_FLOW = 273.15 + 200, 273.15 + 20, 0.03


class SteelTube(FEMModel):
    """Steel pipe wall; ``dynamic=False`` makes the field algebraic (steady
    conduction solved at every instant)."""

    def __init__(self, dynamic=True, **kw):
        self.dynamic = dynamic
        super().__init__(**kw)

    def declare_mesh(self, comm):
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        if comm.rank == 0:
            occ = gmsh.model.occ
            outer = occ.addCylinder(0, 0, 0, 0, 0, L_PIPE, R_OUT)
            inner = occ.addCylinder(0, 0, 0, 0, 0, L_PIPE, D_PIPE / 2)
            (vol,), _ = occ.cut([(3, outer)], [(3, inner)])
            occ.synchronize()
            gmsh.model.addPhysicalGroup(3, [vol[1]], 1, name="steel")
            bore, outer_s, ends = [], [], []
            for dim, tag in gmsh.model.getBoundary([vol], oriented=False):
                bb = gmsh.model.getBoundingBox(dim, tag)
                if abs(bb[2] - bb[5]) < 1e-9:
                    ends.append(tag)
                elif max(abs(bb[0]), abs(bb[3])) < D_PIPE / 2 + 1e-6:
                    bore.append(tag)
                else:
                    outer_s.append(tag)
            gmsh.model.addPhysicalGroup(2, bore, 11, name="bore")
            gmsh.model.addPhysicalGroup(2, outer_s, 12, name="outer")
            gmsh.model.addPhysicalGroup(2, ends, 13, name="ends")
            gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.015)
            gmsh.model.mesh.generate(3)
        fm = FEMMesh.from_gmsh_model(gmsh.model, comm, 0, gdim=3)
        gmsh.finalize()
        return fm

    def declare_materials(self):
        return {"steel": Material(k=45.0, rho=7850.0, cp=490.0)}

    def declare_fields(self):
        return {"T": Field(initial=T_AMB, dynamic=self.dynamic)}

    def declare_components(self):
        self.add_parameter("h_ext", 15.0, "W/m2/K")
        self.add_parameter("T_amb", T_AMB, "K")
        self.add_interface_bundle("bore", surface="bore", T_init=T_AMB,
                                  partition=AlongPath([[0, 0, 0], [0, 0, L_PIPE]], N_SEG))

    def declare_residual(self, f, v, m, D, dx, p):
        T = f.T
        storage = m.rho * m.cp * D(T) * v.T if self.dynamic else 0
        return ((storage + m.k * ufl.inner(ufl.grad(T), ufl.grad(v.T))) * dx()
                + self.robin(T, v.T, h=p.h_ext, T_inf=p.T_amb, on="outer"))

    def declare_outputs(self, f, ds, p):
        return {"Q_loss": p.h_ext * (f.T - p.T_amb) * ds("outer")}


AIR = None


class HotGasPipe(Model):
    def __init__(self, **wall_kw):
        self.wall_kw = wall_kw
        super().__init__()

    def declare_components(self):
        self.add_component("inlet", AmbientInlet(AIR, p_ambient=101325, T_ambient=T_HOT,
                                                 m_flow=M_FLOW, D=D_PIPE))
        self.add_component("pipe", SegmentedChannel(AIR, D=D_PIPE, L=L_PIPE, epsilon=1e-4,
                                                    z_in=0, z_out=0, N=N_SEG, heat_port=True))
        self.add_component("wall", SteelTube(**self.wall_kw))

    def declare_equations(self):
        self.connect(self["inlet"].ports["outlet"], self["pipe"].ports["inlet"])
        for a, b in zip(self["pipe"].segment_wall_ports, self["wall"].bundle_ports("bore")):
            self.connect(a, b)
        return []


@pytest.mark.parametrize("coupling", ["monolithic", "nested"])
def test_pipe_with_fem_wall_conserves_energy(coupling):
    global AIR
    AIR = CoolPropMedium("air", disable_warnings=True, backend="BICUBIC&HEOS",
                         scalar_cache_maxsize=1000)
    m = HotGasPipe(coupling=coupling)
    m.instantiate(aditional_modules=AIR.modules, max_remove_trival_passes=5,
                  lambda_cache_dir=False)
    m.initialise(steady=True, steady_dt=1e12)
    wall = m["wall"]
    assert wall._affine == (coupling == "nested")
    names = m.record["vars_names"]
    st = np.asarray(m.record["state"])[-1]

    def v(suffix):
        return st[next(i for i, n in enumerate(names) if n.endswith(suffix))]

    q_fluid = sum(v(f".pipe.q_inflow_{i}") for i in range(N_SEG))
    q_solid = sum(v(f".wall.bore_Q_{i}") for i in range(N_SEG))
    q_loss = v(".wall.Q_loss")
    # the wire: what leaves the fluid enters the solid
    assert q_solid == pytest.approx(-q_fluid, rel=1e-10)
    # steady: everything entering the steel leaves through the outer film
    assert q_loss == pytest.approx(q_solid, rel=1e-6)
    assert q_solid > 0
    # patch temperatures fall along the flow (hot gas cools)
    T_patch = [v(f".wall.bore_T_{i}") for i in range(N_SEG)]
    assert T_patch[1] > T_patch[-1]
    assert all(T_AMB < T < T_HOT for T in T_patch)
