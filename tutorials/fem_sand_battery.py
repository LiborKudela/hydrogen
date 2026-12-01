"""Sand heat battery: 3-D FEM storage + 1-D air pipe + PID heater, one Newton solve.

A cylinder of sand with an insulating jacket stores heat.  An electric heater
(uniform volumetric source in the sand) is driven by a hydrogen `PID` that
holds the core temperature -- measured by an FEM point probe -- at a setpoint.
Air flows through an axial steel-free bore and picks the heat up; the bore
surface is split into one patch per pipe segment and wired segment by segment
to a 1-D `SegmentedChannel`.  The bore face is split by circles at the segment
boundaries, so the mesh has edges there and each patch matches its pipe
segment exactly (conformal coupling) without cutting the volume.

    Constant(T_set) -> PID.reference          AmbientInlet(air) -> SegmentedChannel
    battery.T_core  -> PID.feedback                                  | wall_i (x N)
    PID.y           -> battery.P_heat              battery.bore_i ---+

FEM side (`SandBattery`, a `hydrogen.fem.FEMModel`):
  * mesh from a gmsh script with named physical groups (sand, insulation,
    bore, outer, ends), bore face split at the pipe-segment boundaries,
  * temperature-dependent sand: k(T), cp(T); energy-conserving form D(m.H(T)),
  * Robin (Newton-cooling) loss on the jacket, per-patch Neumann coupling on
    the bore, heater power as a hydrogen input,
  * outputs: core probe (to the PID), stored energy, jacket loss,
  * fields written over time with `FieldStore` (ParaView: results/*_paraview.bp).

Validation printed at the end: energy balance of the whole run
    E_stored(t) - E_stored(0) = int (P_heat - Q_to_air - Q_loss) dt
The scheme itself conserves energy (see tests/fem: exact to ~1e-10 with
Crank-Nicolson); here the right-hand side is a trapezoid over the *accepted*
steps (up to 15 min long, with a sharp kink when the PID leaves its power
limit), so the check agrees to the accuracy of that quadrature (~1 %).

Solver setup (fastest measured for this model, ~15 s serial / ~8 s on 4 ranks):
  * the field is coupled monolithically: every Newton iteration of hydrogen
    solves one linear system for the 1-D unknowns and the temperature DOFs,
  * ``linear_solver="krylov"``: FGMRES + Schur fieldsplit (AMG on the field) --
    the choice for large meshes; ``"direct"`` (MUMPS LU) is the alternative,
  * ``jacobian="adaptive"``: the field Jacobian / preconditioner is rebuilt only
    when Newton slows down,
  * ``strategy="predictor_corrector"``: Crank-Nicolson steps with an
    explicit-predictor error control, one Newton solve per step.  Use
    ``"tr_bdf2"`` (L-stable, two solves per step) for stiff parts, frequent
    switching or very long steps, where Crank-Nicolson rings.
  * ``fast_math=True`` would add ~25 % more speed; it is off because NaN / Inf
    from a material law could then go unnoticed.

Run (pixi env):  pixi run python tutorials/fem_sand_battery.py
Parallel:        OMP_NUM_THREADS=1 pixi run mpirun -n 4 python tutorials/fem_sand_battery.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import gmsh  # noqa: E402
import numpy as np  # noqa: E402
import ufl  # noqa: E402
from mpi4py import MPI  # noqa: E402

from hydrogen import CoolPropMedium, Model, local_results_path  # noqa: E402
from hydrogen.components.control.control_components import PID, Constant  # noqa: E402
from hydrogen.components.thermofluid.flow import AmbientInlet, SegmentedChannel  # noqa: E402
from hydrogen.fem import (AlongPath, FEMMesh, FEMModel, Field, FieldStore,  # noqa: E402
                          Material, PointProbe)

# geometry [m]
H = 1.0          # height (= pipe length)
R_SAND = 0.25    # sand radius
T_INS = 0.06     # insulation thickness
R_BORE = 0.02    # air bore radius
N_SEG = 8        # pipe segments = bore patches
MESH_SIZE = 0.05

# operating point
T_START = 293.15
T_SET = 273.15 + 400.0          # core setpoint
T_AIR_IN = 293.15
M_AIR = 0.004                   # kg/s
P_MAX = 4000.0                  # W heater limit
STOP = 8 * 3600.0               # s

AIR = CoolPropMedium("air", disable_warnings=True, backend="BICUBIC&HEOS",
                     scalar_cache_maxsize=2000)


class Sand(Material):
    rho = 1600.0

    def k(self, T):
        return 0.25 + 3.0e-4 * (T - 273.15)

    def cp(self, T):
        return 750.0 + 0.40 * (T - 273.15)


class Insulation(Material):
    rho, cp = 120.0, 840.0

    def k(self, T):
        return 0.035 + 1.0e-4 * (T - 273.15)


class SandBattery(FEMModel):
    def declare_mesh(self, comm):
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        if comm.rank == 0:
            occ = gmsh.model.occ
            jacket = occ.addCylinder(0, 0, 0, 0, 0, H, R_SAND + T_INS)
            sand = occ.addCylinder(0, 0, 0, 0, 0, H, R_SAND)
            bore = occ.addCylinder(0, 0, 0, 0, 0, H, R_BORE)
            out, _ = occ.cut([(3, jacket), (3, sand)], [(3, bore)])
            # Split only the bore *surface* at the pipe-segment boundaries: circles
            # at z = k*H/N_SEG fragment the bore face into N_SEG faces.  The mesher
            # must put element edges on those circles (each bore facet then lies in
            # exactly one segment), but the volume is not cut, so the rest of the
            # mesh is unchanged.
            rings = [(1, occ.addCircle(0, 0, k * H / N_SEG, R_BORE))
                     for k in range(1, N_SEG)]
            occ.fragment(out, rings)
            occ.synchronize()
            vols = gmsh.model.getEntities(3)
            # classify volumes by their radial extent
            sand_v, ins_v = [], []
            for _, tag in vols:
                bb = gmsh.model.getBoundingBox(3, tag)
                (sand_v if bb[3] < R_SAND + 1e-6 else ins_v).append(tag)
            gmsh.model.addPhysicalGroup(3, sand_v, 1, name="sand")
            gmsh.model.addPhysicalGroup(3, ins_v, 2, name="insulation")
            bore_s, outer_s, ends_s = [], [], []
            for dim, tag in gmsh.model.getBoundary([(3, t) for t in sand_v + ins_v],
                                                   oriented=False, combined=True):
                bb = gmsh.model.getBoundingBox(dim, tag)
                if abs(bb[2] - bb[5]) < 1e-9:
                    ends_s.append(tag)
                elif bb[3] < R_BORE + 1e-6:
                    bore_s.append(tag)
                else:
                    outer_s.append(tag)
            gmsh.model.addPhysicalGroup(2, bore_s, 11, name="bore")
            gmsh.model.addPhysicalGroup(2, outer_s, 12, name="outer")
            gmsh.model.addPhysicalGroup(2, ends_s, 13, name="ends")
            gmsh.option.setNumber("Mesh.CharacteristicLengthMax", MESH_SIZE)
            gmsh.option.setNumber("Mesh.CharacteristicLengthMin", MESH_SIZE / 4)
            # refine near the bore where the gradients are
            f = gmsh.model.mesh.field
            dist = f.add("Distance")
            f.setNumbers(dist, "SurfacesList", bore_s)
            thr = f.add("Threshold")
            f.setNumber(thr, "InField", dist)
            f.setNumber(thr, "SizeMin", MESH_SIZE / 4)
            f.setNumber(thr, "SizeMax", MESH_SIZE)
            f.setNumber(thr, "DistMin", 0.01)
            f.setNumber(thr, "DistMax", 0.12)
            f.setAsBackgroundMesh(thr)
            gmsh.model.mesh.generate(3)
        fm = FEMMesh.from_gmsh_model(gmsh.model, comm, 0, gdim=3)
        gmsh.finalize()
        return fm

    def declare_materials(self):
        return {"sand": Sand(), "insulation": Insulation()}

    def declare_fields(self):
        return {"T": Field(initial=T_START)}

    def declare_components(self):
        self.add_parameter("h_ext", 8.0, "W/m2/K")
        self.add_parameter("T_amb", T_START, "K")
        self.add_input("P_heat", 0.0, "W")
        self.add_interface_bundle("bore", surface="bore", T_init=T_START,
                                  partition=AlongPath([[0, 0, 0], [0, 0, H]], N_SEG))

    def declare_residual(self, f, v, m, D, dx, p):
        T = f.T
        g = ufl.grad
        sand_volume = np.pi * (R_SAND**2 - R_BORE**2) * H
        return ((m.rho * D(m.H(T)) * v.T + m.k(T) * ufl.inner(g(T), g(v.T))) * dx()
                - (p.P_heat / sand_volume) * v.T * dx("sand")
                + self.robin(T, v.T, h=p.h_ext, T_inf=p.T_amb, on="outer"))

    def declare_outputs(self, f, m, dx, ds, p):
        return {
            "T_core": PointProbe(f.T, (0.5 * (R_BORE + R_SAND), 0.0, 0.5 * H)),
            "E_stored": m.rho * m.H(f.T) * dx(),
            "Q_loss": p.h_ext * (f.T - p.T_amb) * ds("outer"),
        }


class Plant(Model):
    def declare_components(self):
        self.add_component("air_in", AmbientInlet(AIR, p_ambient=101325, T_ambient=T_AIR_IN,
                                                  m_flow=M_AIR, D=2 * R_BORE))
        self.add_component("pipe", SegmentedChannel(AIR, D=2 * R_BORE, L=H, epsilon=1e-5,
                                                    z_in=0, z_out=H, N=N_SEG, heat_port=True))
        self.add_component("battery", SandBattery(jacobian="adaptive", linear_solver="krylov"))
        self.add_component("setpoint", Constant(k=T_SET))
        self.add_component("pid", PID(kp=200.0, ki=0.2, limited=True, y_min=0.0,
                                      y_max=P_MAX, y_start=P_MAX))

    def declare_equations(self):
        self.connect(self["air_in"].ports["outlet"], self["pipe"].ports["inlet"])
        for a, b in zip(self["pipe"].segment_wall_ports, self["battery"].bundle_ports("bore")):
            self.connect(a, b)
        self.connect(self["setpoint"].ports["y"], self["pid"].ports["reference"])
        self.connect(self["battery"].ports["T_core"], self["pid"].ports["feedback"])
        self.connect(self["pid"].ports["y"], self["battery"].ports["P_heat"])
        return []


def main():
    comm = MPI.COMM_WORLD
    out_dir = Path(local_results_path("tutorials", "fem_sand_battery"))
    plant = Plant()
    battery = plant["battery"]
    if comm.rank == 0:
        print(battery.fmesh)
    t0 = time.time()
    plant.instantiate(aditional_modules=AIR.modules, max_remove_trival_passes=5)
    plant.initialise()
    battery.attach_field_store(FieldStore(out_dir / "fields", every=1800.0))
    t_setup = time.time() - t0

    t0 = time.time()
    plant.run(stop_time=STOP, strategy="predictor_corrector", dt=60.0,
               dt_max=900.0)
    t_run = time.time() - t0

    t = np.asarray(plant.record["time"])
    P = np.asarray(plant.series("Plant.battery.P_heat"))
    Tc = np.asarray(plant.series("Plant.battery.T_core"))
    E = np.asarray(plant.series("Plant.battery.E_stored"))
    Ql = np.asarray(plant.series("Plant.battery.Q_loss"))
    Qa = -sum(np.asarray(plant.series(f"Plant.battery.bore_Q_{i}")) for i in range(N_SEG))
    net = P - Qa - Ql
    e_in = float(np.sum(0.5 * (net[1:] + net[:-1]) * np.diff(t)))
    if comm.rank == 0:
        print(f"\nsetup {t_setup:.1f} s, run {t_run:.1f} s, {len(t)} accepted steps")
        print(battery.stats_summary())
        for frac in (0.25, 0.5, 0.75, 1.0):
            k = min(len(t) - 1, int(np.searchsorted(t, frac * STOP)))
            print(f"  t = {t[k] / 3600:4.1f} h: T_core = {Tc[k] - 273.15:6.1f} C, "
                  f"P_heat = {P[k]:7.1f} W, to air = {Qa[k]:6.1f} W, loss = {Ql[k]:6.1f} W")
        dE = E[-1] - E[0]
        print(f"energy balance: stored {dE / 3.6e6:.4f} kWh vs int(P - Q_air - Q_loss) "
              f"{e_in / 3.6e6:.4f} kWh (rel. diff {abs(dE - e_in) / abs(e_in):.1e})")
        print(f"fields: {out_dir / 'fields'} (ParaView: parent_paraview.bp)")
        assert abs(dE - e_in) / abs(e_in) < 2e-2, "energy balance violated"
        assert Tc[-1] > Tc[0] + 50.0, "the battery did not charge"


if __name__ == "__main__":
    main()
