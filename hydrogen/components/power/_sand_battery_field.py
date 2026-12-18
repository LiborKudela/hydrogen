"""Field part of `hydrogen.components.power.sand_battery.SandBattery`:
mesh script, materials and the heat equation in sand, insulation and rods.

The geometry rules (positions, checks) live with the component, which must be
importable without dolfinx; this module is imported when a battery is built
for solving.
"""

from __future__ import annotations

import hashlib
import math
import shutil
from pathlib import Path

import ufl

from ...plotting import local_results_path
from ...fem.materials import Material
from ...fem.mesh import FEMMesh
from ...fem.model import FEMModel, Field, PointProbe
from ...fem.partition import AlongPath

__all__ = ["SandBatteryField", "sand_battery_mesh"]

#: meshes kept in the cache folder (one per geometry), newest first
MESH_CACHE_KEEP = 12


def sand_battery_mesh(model, *, d_sand, h_sand, t_ins, pipes, d_pipe, n_seg,
                      rods, d_rod, l_rod, mesh_size, n_around, fins=None, part=None,
                      growth=0.5):
    """gmsh script: insulated sand cylinder (sand from z = 0 to ``h_sand``,
    insulation ``t_ins`` thick on every side) with vertical heater rods and
    through-going pipe bores.  ``pipes`` / ``rods`` are lists of (x, y).

    ``bore_k`` is the wall of pipe ``k`` along the sand only.  Where a pipe
    passes the insulation its wall is ``bore_ends`` and exchanges no heat: a
    pipe segment spreads its heat flow evenly over its piece of wall, and the
    insulation could not supply its share (it would cool far below the gas).

    ``fins``: ``rod`` (number, length), ``pipe`` (number, length, height),
    ``thickness`` (also of the sleeves) and element ``size``.  The first fin
    points away from the axis, so every body is its own mirror image.
    ``part`` (first angle, opening angle): keep only this wedge; its cut faces
    are the surface ``mirror``, which no heat crosses."""
    import gmsh
    occ = model.occ
    z0, length = -t_ins, h_sand + 2 * t_ins
    jacket = occ.addCylinder(0, 0, z0, 0, 0, length, d_sand / 2 + t_ins)
    sand = occ.addCylinder(0, 0, 0, 0, 0, h_sand, d_sand / 2)
    rod_v = [occ.addCylinder(x, y, (h_sand - l_rod) / 2, 0, 0, l_rod, d_rod / 2)
             for x, y in rods]
    bore_v = [occ.addCylinder(x, y, z0, 0, 0, length, d_pipe / 2) for x, y in pipes]
    finned = []

    def add_fins(x, y, d, sleeve, n, reach, z, height):
        """A sleeve (bottom, height) with ``n`` fins, as one body."""
        r, t = d / 2 + fins["thickness"], fins["thickness"]
        body = [(3, occ.addCylinder(x, y, sleeve[0], 0, 0, sleeve[1], r))]
        blades = [(3, occ.addBox(x, y - t / 2, z, r + reach, t, height)) for _ in range(n)]
        for i, blade in enumerate(blades):
            occ.rotate([blade], x, y, 0, 0, 0, 1, math.atan2(y, x) + 2 * math.pi * i / n)
        finned.extend(occ.fuse(body, blades)[0])

    if fins:
        n, reach = fins["rod"]
        for x, y in rods if n else ():
            bottom = (h_sand - l_rod) / 2
            add_fins(x, y, d_rod, (bottom, l_rod), n, reach, bottom, l_rod)
        n, reach, height = fins["pipe"]
        for x, y in pipes if n else ():
            add_fins(x, y, d_pipe, (0.0, h_sand), n, reach, (h_sand - height) / 2, height)

    # which volumes each region consists of, followed through the operations;
    # where several claim a volume the first one has it
    solids, origin = occ.fragment([(3, jacket)],
                                  [(3, r) for r in rod_v] + finned + [(3, sand)])
    n_rods = len(rod_v)
    claims = [sum(origin[1:1 + n_rods], []), sum(origin[1 + n_rods:-1], []), origin[-1], solids]
    owner = {}
    for name, volumes in zip(("heater", "fins", "sand", "insulation"), claims):
        for v in volumes:
            owner.setdefault(v, name)

    def follow(result):
        """The owners after an operation on ``solids`` (and its new solids)."""
        out, came_from = result
        new = {v: owner[old] for old, now in zip(solids, came_from) for v in now}
        return [v for v in out if v[0] == 3], new

    solids, owner = follow(occ.cut(solids, [(3, b) for b in bore_v]))
    # circles on the bore faces: facets never straddle two pipe segments
    rings = [(1, occ.addCircle(x, y, k * h_sand / n_seg, d_pipe / 2))
             for x, y in pipes for k in range(1, n_seg)]
    if rings:
        solids, owner = follow(occ.fragment(solids, rings))
    if part:
        wedge = occ.addCylinder(0, 0, z0 - t_ins, 0, 0, length + 2 * t_ins, d_sand + 2 * t_ins,
                                angle=part[1])
        occ.rotate([(3, wedge)], 0, 0, 0, 0, 0, 1, part[0])
        solids, owner = follow(occ.intersect(solids, [(3, wedge)]))
        occ.remove([e for dim in (2, 1, 0) for e in occ.getEntities(dim)], recursive=False)
    occ.synchronize()

    region = {"sand": [], "insulation": [], "heater": []}
    if fins:
        region["fins"] = []
    for (_, tag), name in owner.items():
        region[name].append(tag)
    for i, (name, tags) in enumerate(region.items(), start=1):
        model.addPhysicalGroup(3, tags, i, name=name)

    bores, ends, outer, mirror = [[] for _ in pipes], [], [], []
    cuts = [part[0], part[0] + part[1]] if part else []
    for _, tag in model.getBoundary(model.getEntities(3), oriented=False, combined=True):
        box = model.getBoundingBox(2, tag)
        x, y, _ = occ.getCenterOfMass(2, tag)
        if (model.getType(2, tag) == "Plane" and box[5] - box[2] > 1e-5 and any(
                abs(x * math.sin(a) - y * math.cos(a)) < 1e-7 for a in cuts)):
            mirror.append(tag)
            continue
        cx, cy = 0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4])
        upright, narrow = box[5] - box[2] > 1e-5, box[3] - box[0] < 1.5 * d_pipe
        k = (min(range(len(pipes)), key=lambda i: math.dist(pipes[i], (cx, cy)))
             if upright and narrow else None)
        in_sand = 0 < 0.5 * (box[2] + box[5]) < h_sand
        (outer if k is None else bores[k] if in_sand else ends).append(tag)
    model.addPhysicalGroup(2, outer, 10, name="outer")
    model.addPhysicalGroup(2, ends, 11 + len(pipes), name="bore_ends")
    if mirror:
        model.addPhysicalGroup(2, mirror, 12 + len(pipes), name="mirror")
    for k, tags in enumerate(bores):
        model.addPhysicalGroup(2, tags, 11 + k, name=f"bore_{k}")

    for opt in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints",
                "Mesh.MeshSizeFromCurvature"):
        gmsh.option.setNumber(opt, 0)
    gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
    # how exactly the size is integrated along an edge to place its points; with
    # the default, 1e-9, this takes most of the meshing time
    gmsh.option.setNumber("Mesh.LcIntegrationPrecision", 1e-4)
    # fine at pipes and rods (``n_around`` edges around each), growing to
    # ``mesh_size`` away from them
    field = model.mesh.field
    rod_s = [t for _, t in model.getBoundary([(3, v) for v in region["heater"]],
                                             oriented=False)]
    limits = []
    near = [(sum(bores, ends), math.pi * d_pipe / n_around),
            (rod_s, math.pi * d_rod / n_around)]
    if fins:
        near.append(([t for _, t in model.getBoundary([(3, v) for v in region["fins"]],
                                                      combined=False, oriented=False)],
                     fins["size"]))
    for surfaces, fine in near:
        fine = min(mesh_size, fine)
        dist = field.add("Distance")
        field.setNumbers(dist, "SurfacesList", surfaces)
        field.setNumber(dist, "Sampling", 20)
        # fine + growth * distance
        grow = field.add("Threshold")
        field.setNumber(grow, "InField", dist)
        for option, value in (("SizeMin", fine), ("SizeMax", mesh_size), ("DistMin", 0.0),
                              ("DistMax", max((mesh_size - fine) / growth, 1e-9))):
            field.setNumber(grow, option, value)
        limits.append(grow)
    smallest = field.add("Min")
    field.setNumbers(smallest, "FieldsList", limits)
    field.setAsBackgroundMesh(smallest)
    model.mesh.generate(3)


def _linear(value, slope):
    """Property ``value`` at 20 degC with a linear temperature slope."""
    if not slope:
        return value
    return lambda T: value + slope * (T - 293.15)


def _cached_mesh(comm, kwargs, version=1) -> FEMMesh:
    """One folder per geometry, so going back to an earlier one is instant.
    ``version`` is that of the mesh script."""
    key = hashlib.sha1(repr((version, sorted(kwargs.items()))).encode()).hexdigest()[:16]
    root = Path(local_results_path("fem_meshes", "sand_battery"))
    mesh = FEMMesh.from_gmsh(sand_battery_mesh, root / key, comm, kwargs=kwargs)
    if comm.rank == 0:
        (root / key / "names.json").touch()
        kept = sorted(root.glob("*/names.json"), key=lambda p: -p.stat().st_mtime)
        for old in kept[MESH_CACHE_KEEP:]:
            shutil.rmtree(old.parent, ignore_errors=True)
    return mesh


class SandBatteryField(FEMModel):
    """Transient heat conduction with rod heating, pipe bores and outer loss."""

    def __init__(self, battery, **options):
        self.battery = battery
        super().__init__(**options)

    def mesh_kwargs(self):
        return self.battery.mesh_kwargs()

    def declare_mesh(self, comm):
        return _cached_mesh(comm, self.mesh_kwargs(), self.battery.MESH_VERSION)

    def view_copies(self):
        return self.battery.slice_copies()

    def declare_materials(self):
        b = self.battery
        fins = ({"fins": Material(rho=b.fin_rho, cp=b.fin_cp, k=b.fin_k)}
                if b.rod_fins or b.pipe_fins else {})
        return fins | {
            "sand": Material(rho=b.sand_rho, k=_linear(b.sand_k, b.sand_k_slope),
                             cp=_linear(b.sand_cp, b.sand_cp_slope)),
            "insulation": Material(rho=b.insulation_rho, cp=b.insulation_cp,
                                   k=_linear(b.insulation_k, b.insulation_k_slope)),
            "heater": Material(rho=b.rod_rho, cp=b.rod_cp, k=b.rod_k),
        }

    def declare_fields(self):
        return {"T": Field(initial=self.battery.T_init, unit="K")}

    def declare_components(self):
        b = self.battery
        self.use_parameter("h_ext", b["h_ext"])
        if b.ambient_signal:
            self.add_input("T_ambient", b.T_ambient, "K", require_connection=False)
        else:
            self.use_parameter("T_ambient", b["T_ambient"])
        # wired by the battery itself (variable to variable, not port to port)
        self.add_input("P_heat", 0.0, "W", require_connection=False)
        for k, ((x, y), _) in enumerate(b._pipes):
            axis = [[x, y, 0.0], [x, y, b.h_sand]]
            self.add_interface_bundle(f"bore_{k}", surface=f"bore_{k}", T_init=b.T_init,
                                      partition=AlongPath(axis, b.n_segments))

    def declare_integration_factor(self):
        # the solved slice counts for all the slices: every integral here, and
        # every heat flow to a pipe, is that of the whole battery
        return self.battery._parts

    def declare_residual(self, f, v, m, D, dx, p):
        T, grad = f.T, ufl.grad
        # The meshed rods are polygons: the power is spread over their meshed
        # volume, so exactly P_heat enters the solid on any mesh.
        source = p.P_heat / self.region_volume("heater")
        return ((m.rho * D(m.H(T)) * v.T
                 + m.k(T) * ufl.inner(grad(T), grad(v.T))) * dx()
                - source * v.T * dx("heater")
                + self.robin(T, v.T, h=p.h_ext, T_inf=p.T_ambient, on="outer"))

    def declare_outputs(self, f, m, dx, ds, p):
        out = {
            "T_sand": f.T / self.region_volume("sand") * dx("sand"),
            "T_heater": f.T / self.region_volume("heater") * dx("heater"),
            "E_stored": m.rho * m.H(f.T) * dx(),
            "Q_loss": p.h_ext * (f.T - p.T_ambient) * ds("outer"),
        }
        for point in self.battery.probes:
            out[f"T_{point.name}"] = PointProbe(f.T, self.battery.probe_position(point))
        return out
