"""Meshes and fields for looking at: what a UI needs to draw an FEM block.

A `FieldRecorder` is attached to every FEM block of a model running on a host
(`attach_recorders`).  It gathers the mesh on rank 0 once, and the fields after
every accepted step.  Serving a viewer is then only reading on rank 0: it needs
no MPI communication and never waits for, or disturbs, a running solve.

Fields are stored as they are drawn -- one ``float32`` value per mesh node --
in an unnamed file under `local_results` (not in ``/tmp``, which is often RAM),
so nothing is left behind, not even by a host that crashes.  When a long run
fills ``max_mb``, every other snapshot is dropped and recording continues at
half the rate, so the whole run stays covered.

This is not a checkpoint: use `FieldStore` for exact fields.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
from mpi4py import MPI

from dolfinx import fem
from dolfinx.mesh import compute_midpoints, create_submesh, entities_to_geometry

__all__ = ["FieldRecorder", "attach_recorders", "mesh_arrays", "preview_mesh"]

#: dolfinx cell -> (name, node order of VTK)
_CELLS = {"interval": [0, 1], "triangle": [0, 1, 2], "quadrilateral": [0, 1, 3, 2],
          "tetrahedron": [0, 1, 2, 3], "hexahedron": [0, 1, 3, 2, 4, 5, 7, 6],
          "prism": [0, 1, 2, 3, 4, 5], "pyramid": [0, 1, 3, 2, 4]}


def _gather(comm, part):
    """Rows of every rank, in rank order, on rank 0 (None elsewhere)."""
    parts = comm.gather(np.ascontiguousarray(part), root=0)
    return np.concatenate(parts) if comm.rank == 0 else None


def mesh_arrays(mesh, cell_regions=None) -> dict | None:
    """The whole mesh on rank 0: ``points`` (n x 3), ``cells`` (VTK node
    order), ``cell_type`` and the ``region`` index of each cell.  Collective."""
    comm = mesh.comm
    tdim = mesh.topology.dim
    n_cells = mesh.topology.index_map(tdim).size_local
    name = mesh.topology.cell_name()
    order = _CELLS[name]
    nodes = mesh.geometry.index_map()
    dofs = mesh.geometry.dofmaps[0][:n_cells][:, order]
    cells = nodes.local_to_global(dofs.reshape(-1).astype(np.int32)).reshape(dofs.shape)
    points = _gather(comm, mesh.geometry.x[:nodes.size_local].astype(np.float32))
    cells = _gather(comm, cells.astype(np.int32))
    region = (np.zeros(n_cells, np.int32) if cell_regions is None
              else np.asarray(cell_regions[:n_cells], np.int32))
    region = _gather(comm, region)
    if comm.rank != 0:
        return None
    return {"cell_type": name, "points": points, "cells": cells, "region": region}


def _fmesh_arrays(fmesh, block) -> dict | None:
    """`mesh_arrays` of a block's `FEMMesh`, with its region names, tagged
    surfaces and the patches that couple to 1-D segments."""
    mesh = fmesh.mesh
    imap = mesh.topology.index_map(mesh.topology.dim)
    index = np.full(imap.size_local + imap.num_ghosts, -1, np.int32)
    names = []
    for name in fmesh.regions:
        cells = fmesh.region_cells(name)
        # groups repeat cells of other regions: the first name wins
        new = cells[index[cells] < 0]
        if mesh.comm.allreduce(len(new), op=MPI.SUM):
            index[new] = len(names)
            names.append(name)
    out = mesh_arrays(mesh, index)
    more = _surface_arrays(fmesh, block._bundles + block._ifaces)
    dofs = _dof_counts(fmesh, block)
    if out is not None:
        out.update(regions=names, dofs=dofs, **more)
        for patch, area in zip(more["patches"], _patch_areas(out)):
            patch["area"] = float(area)
        out["copies"] = _copies(block)
    return out


def _copies(block) -> list:
    return [np.asarray(m, float).tolist() for m in block.view_copies()]


def _dof_counts(fmesh, block):
    """``{field: {"dofs", "element", "region"}}``.  Collective."""
    # (asking a block that is not built for an attribute would build it)
    out, spaces = {}, vars(block).get("_V") or {}
    for name, spec in (block.declare_fields() if not spaces else block._fields).items():
        V = spaces.get(name)
        if V is None:                        # not built: only the numbering is made
            mesh = fmesh.mesh
            if spec.region is not None:
                mesh = create_submesh(mesh, mesh.topology.dim,
                                      fmesh.region_cells(spec.region))[0]
            V = fem.functionspace(mesh, spec.element)
        element = (" ".join(str(e) for e in spec.element[:2])
                   if isinstance(spec.element, tuple) else str(spec.element))
        out[name] = {"dofs": int(V.dofmap.index_map.size_global * V.dofmap.index_map_bs),
                     "element": element, "region": spec.region or ""}
    return out


def _surface_arrays(fmesh, bundles):
    """Facets that carry a surface tag, gathered on rank 0.  Collective.

    ``facets``: their points, one row per facet; ``surface``: index into
    ``surfaces``, the names; ``patch``: index into ``patches``, or -1, with
    ``{"bundle", "segment"}`` for each part a bundle's surface is split into."""
    mesh, tags = fmesh.mesh, fmesh.facet_tags
    if mesh.topology.dim != 3:               # lines: nothing to colour
        none = np.zeros(0, np.int32)
        return {"facets": none.reshape(0, 3), "surface": none, "surfaces": [],
                "patch": none, "patches": []}
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, mesh.topology.dim)
    owned = tags.indices < mesh.topology.index_map(fdim).size_local
    facets, values = tags.indices[owned], tags.values[owned]
    index, names = np.full(len(facets), -1, np.int32), []
    for name in fmesh.surfaces:
        # groups repeat facets of other surfaces: the first name wins
        new = np.isin(values, fmesh.surface_tags(name)) & (index < 0)
        if mesh.comm.allreduce(int(new.sum()), op=MPI.SUM):
            index[new] = len(names)
            names.append(name)
    facets, index = facets[index >= 0], index[index >= 0]
    points = entities_to_geometry(mesh, fdim, facets.astype(np.int32), False)
    nodes = mesh.geometry.index_map().local_to_global(
        points.reshape(-1).astype(np.int32)).reshape(points.shape)
    patch, patches = np.full(len(facets), -1, np.int32), []
    for b in bundles:
        mine, part = _facet_patches(fmesh, b)
        at = np.searchsorted(facets, mine)   # (facet_tags are sorted)
        found = at < len(facets)
        found[found] = facets[at[found]] == mine[found]
        at, part = at[found], part[found]
        new = patch[at] < 0                  # on one surface twice: the first wins
        patch[at[new]] = len(patches) + part[new]
        patches += [{"bundle": b["name"], "segment": i} for i in range(b["partition"].n)]
    return {"facets": _gather(mesh.comm, nodes.astype(np.int32)), "surfaces": names,
            "surface": _gather(mesh.comm, index),
            "patch": _gather(mesh.comm, patch), "patches": patches}


def _facet_patches(fmesh, bundle):
    """(local facets, segment of each) of a bundle: those the solver uses, or
    for a model that is not built, what its partition gives."""
    if "facet_patch" in bundle:
        return bundle["facet_patch"]
    facets = np.unique(np.asarray(fmesh.surface_facets(bundle["surface"]), np.int32))
    mids = (compute_midpoints(fmesh.mesh, fmesh.fdim, facets) if len(facets)
            else np.zeros((0, 3)))
    return facets, np.asarray(bundle["partition"].assign(fmesh, facets, mids.T))


def _patch_areas(mesh):
    """Meshed area of every patch."""
    p = mesh["points"][mesh["facets"]].astype(float)
    area = np.zeros(len(p))
    # a quadrilateral's points are in rows: 0 1 / 2 3
    for a, b, c in ((0, 1, 2), (1, 3, 2))[:p.shape[1] - 2]:
        area += 0.5 * np.linalg.norm(np.cross(p[:, b] - p[:, a], p[:, c] - p[:, a]), axis=1)
    on = mesh["patch"] >= 0
    return np.bincount(mesh["patch"][on], area[on], minlength=len(mesh["patches"]))


def _add_connections(model, recorders):
    """Name in every patch the port it is wired to (``"to"``)."""
    path_of = {}

    def walk(node, path):
        path_of[id(node)] = path
        for name, child in getattr(node, "components", {}).items():
            if getattr(child, "components", None) is not None:
                walk(child, f"{path}.{name}" if path else name)

    walk(model, "")
    for rec in recorders.values():
        ports = [p for b in rec.block._bundles + rec.block._ifaces for p in b["ports"]]
        for patch, port in zip((rec.meshes.get("") or {}).get("patches", ()), ports):
            other = getattr(port, "_connected_to", None)
            if other is not None and id(other.owner) in path_of:
                patch["to"] = f"{path_of[id(other.owner)]}.{other.name}".lstrip(".")


class FieldRecorder:
    """Mesh and field history of one FEM block (see module docstring)."""

    def __init__(self, block, max_mb: float = 300.0):
        self.block = block
        self.max_bytes = max_mb * 1e6
        self.times: list[float] = []
        self.version = 0             # goes up when the history starts again
        self._slots: list[int] = []  # place in the file of each stored time
        self._every = 0.0
        self._file = None
        self._readers = {}
        self.meshes, self.fields = {}, {}
        root = block.comm.rank == 0
        for name, u in block.fields.items():
            spec = block._fields[name]
            mesh_id = spec.region or ""
            if mesh_id not in self.meshes:
                self.meshes[mesh_id] = (_fmesh_arrays(block.fmesh, block) if not mesh_id
                                        else mesh_arrays(u.function_space.mesh))
                if root and mesh_id:
                    self.meshes[mesh_id].update(regions=[mesh_id], copies=_copies(block))
            self._readers[name] = self._node_reader(u)
            self.fields[name] = {"unit": getattr(spec, "unit", None), "mesh": mesh_id,
                                 "components": self._readers[name][2]}
        #: bytes of one snapshot
        self._size = block.comm.bcast(4 * sum(
            len(self.meshes[f["mesh"]]["points"]) * f["components"]
            for f in self.fields.values()) if root else None, root=0)
        if root:
            from .. import local_results_path
            folder = os.path.dirname(local_results_path("fem_fields", "x"))
            self._file = tempfile.TemporaryFile(dir=folder)

    @staticmethod
    def _node_reader(u):
        """(linear function to interpolate into, its dof per mesh node, number
        of components) for the node values of ``u``."""
        V = u.function_space
        mesh = V.mesh
        shape = V.value_shape
        n_comp = int(np.prod(shape)) if len(shape) else 1
        element = V.ufl_element()
        linear = u
        if not (element.family_name in ("P", "Lagrange") and element.degree == 1
                and not element.discontinuous):
            linear = fem.Function(fem.functionspace(
                mesh, ("Lagrange", 1, shape) if len(shape) else ("Lagrange", 1)))
        dofmap = linear.function_space.dofmap
        nodes = mesh.geometry.index_map()
        n_corner = dofmap.list.shape[1]
        dof_of = np.zeros(nodes.size_local + nodes.num_ghosts, np.int64)
        dof_of[mesh.geometry.dofmaps[0][:, :n_corner].reshape(-1)] = dofmap.list.reshape(-1)
        return linear, dof_of[:nodes.size_local], n_comp

    # -- recording (collective) ------------------------------------------ #
    def restart(self):
        """Forget the history (a new run)."""
        self.times, self._slots, self._every = [], [], 0.0
        self.version += 1

    def record(self, t: float):
        """Store the fields of the state just accepted.  Collective."""
        t = float(t)
        if self.times and t <= self.times[-1]:
            self._drop([i for i, ti in enumerate(self.times) if ti >= t])
        if self.times and t - self.times[-1] < self._every * (1 - 1e-9):
            return
        comm = self.block.comm
        parts = []
        for name, (linear, dofs, n_comp) in self._readers.items():
            u = self.block.fields[name]
            if linear is not u:
                linear.interpolate(u)
            values = linear.x.array.real.reshape(-1, n_comp)[dofs].astype(np.float32)
            parts.append(_gather(comm, values))
        self.times.append(t)
        used = set(self._slots)
        slot = next(i for i in range(len(used) + 1) if i not in used)
        self._slots.append(slot)
        if comm.rank == 0:
            self._file.seek(slot * self._size)
            for p in parts:
                self._file.write(p.tobytes())
        if len(self.times) * self._size > self.max_bytes and len(self.times) > 2:
            # keep the first and every other one; from now on at that spacing
            self._drop(list(range(1, len(self.times) - 1, 2)))
            self._every = 2 * max(self._every, (self.times[-1] - self.times[0])
                                  / max(2 * len(self.times), 1))

    def _drop(self, positions):
        gone = set(positions)
        self.times = [t for k, t in enumerate(self.times) if k not in gone]
        self._slots = [i for k, i in enumerate(self._slots) if k not in gone]

    # -- reading (rank 0) ------------------------------------------------ #
    def describe(self) -> dict:
        return {"fields": self.fields,
                "meshes": {k: {"regions": m["regions"], "points": len(m["points"]),
                               "cells": len(m["cells"])} for k, m in self.meshes.items()},
                "surfaces": list(self.block.fmesh.surfaces)}

    def snapshots(self) -> dict:
        return {"version": self.version, "times": self.times}

    def read_new(self, field: str, version=None, after=None, times=(),
                 max_mb: float = 8.0) -> dict:
        """What a viewer that keeps its own copy still lacks, in one answer.

        The newest snapshot comes first, then those at ``times``, then the rest
        stored later than ``after``, as many as fit in ``max_mb`` (at least one).
        ``version`` is the history the viewer knows; of another one it has nothing."""
        out = {**self.snapshots(), "got": [], "values": None}
        if not self.times:
            return out
        index = {t: i for i, t in enumerate(self.times)}
        if version != self.version:
            after, times = None, ()
        newer = [t for t in self.times if after is None or t > after]
        wanted = list(dict.fromkeys([*newer[-1:], *(t for t in times if t in index), *newer]))
        rows, size = [], 0
        for t in wanted:
            values = self.read(field, index[t])["values"]
            size += values.nbytes
            if rows and size > max_mb * 1e6:
                break
            rows.append(values)
            out["got"].append(t)
        if rows:
            out["values"] = np.stack(rows)
        return out

    def read(self, field: str, index: int = -1) -> dict:
        """Node values of ``field`` in snapshot ``index`` (-1: the latest)."""
        if field not in self.fields:
            raise ValueError(f"no field {field!r}; this block has {list(self.fields)}")
        if not self.times:
            raise ValueError("no field has been recorded yet")
        index = range(len(self.times))[index]
        offset = self._slots[index] * self._size
        for name, info in self.fields.items():
            count = len(self.meshes[info["mesh"]]["points"]) * info["components"]
            if name == field:
                break
            offset += 4 * count
        self._file.seek(offset)
        values = np.frombuffer(self._file.read(4 * count), np.float32)
        if info["components"] > 1:
            values = values.reshape(-1, info["components"])
        return {"time": self.times[index], "index": index, "version": self.version,
                "values": values}


def _paths(model):
    """``{path: FEM block}`` of a model tree (paths as in variable names)."""
    out = {}

    def walk(node, path):
        if getattr(node, "_is_external_block", False):
            out[path] = node
        for name, child in getattr(node, "components", {}).items():
            if getattr(child, "components", None):
                walk(child, f"{path}.{name}" if path else name)

    walk(model, "")
    return out


def attach_recorders(model) -> dict[str, FieldRecorder]:
    """Record every FEM block of an instantiated model.  Collective."""
    out = {}
    for path, block in _paths(model).items():
        block._recorder = out[path] = FieldRecorder(block)
    _add_connections(model, out)
    return out


def preview_mesh(model, say=lambda text: None) -> dict:
    """``{block path: mesh arrays}`` of a model that was only constructed:
    makes the meshes, and nothing else, in this process alone.  ``say(text)``
    hears of the steps after the mesher's own."""
    out = {}
    for path, block in _paths(model).items():
        fmesh = block.declare_mesh(MPI.COMM_SELF)
        say("Splitting the surfaces, counting DOFs")
        out[path] = _fmesh_arrays(fmesh, block)
    return out
