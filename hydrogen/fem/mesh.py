"""Meshes with *named* regions (cell tags) and surfaces (facet tags).

Every FEM model talks about its geometry by name -- ``dx("sand")``,
``ds("outer_shell")`` -- never by raw integer tag.  `FEMMesh` carries the
dolfinx mesh, its cell/facet `MeshTags`, and the name -> tag-tuple maps that
make that possible.

Sources:

* :meth:`FEMMesh.from_gmsh_model` / :meth:`FEMMesh.from_msh` -- gmsh physical
  groups become the names (``addPhysicalGroup(dim, tags, name="sand")``);
* :meth:`FEMMesh.box` / :meth:`FEMMesh.interval_box` -- dolfinx builtin meshes
  for tests and quick studies, tagged geometrically with :meth:`tag_region`
  and :meth:`tag_surface`.

Named *groups* (``add_group("solid", ["sand", "steel"])``) resolve to the
union of their members' tags, so ``dx("solid")`` integrates over both.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from mpi4py import MPI

import dolfinx
from dolfinx import mesh as dmesh

__all__ = ["FEMMesh", "release_heap"]


def release_heap() -> None:
    """Hand freed heap pages back to the OS (glibc ``malloc_trim``).

    Mesh generators free their working memory into the process heap, which
    glibc keeps mapped: after ``gmsh.finalize()`` the generating rank stays
    ~170 MB (512 bore couplings) above the others until later allocations
    happen to reuse it.  Trimming makes that drop immediate, so the meshing
    spike does not stack on top of the FEM/1-D build.  No-op where glibc
    is not available.
    """
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _meshtags_from(msh, dim, entities, values):
    order = np.argsort(entities)
    return dmesh.meshtags(msh, dim, entities[order].astype(np.int32),
                          values[order].astype(np.int32))


class FEMMesh:
    """A dolfinx mesh plus named regions (cells) and surfaces (facets)."""

    def __init__(self, msh, cell_tags=None, facet_tags=None,
                 regions: dict | None = None, surfaces: dict | None = None):
        self.mesh = msh
        self.tdim = msh.topology.dim
        self.fdim = self.tdim - 1
        msh.topology.create_connectivity(self.fdim, self.tdim)
        msh.topology.create_connectivity(self.tdim, self.fdim)
        if cell_tags is None:
            n_local = msh.topology.index_map(self.tdim).size_local + \
                msh.topology.index_map(self.tdim).num_ghosts
            cells = np.arange(n_local, dtype=np.int32)
            cell_tags = _meshtags_from(msh, self.tdim, cells,
                                       np.full(cells.size, 1, dtype=np.int32))
            regions = dict(regions or {})
            regions.setdefault("all", (1,))
        if facet_tags is None:
            facet_tags = _meshtags_from(msh, self.fdim, np.zeros(0, np.int32),
                                        np.zeros(0, np.int32))
        self.cell_tags = cell_tags
        self.facet_tags = facet_tags
        self.regions: dict[str, tuple[int, ...]] = {
            k: tuple(v) for k, v in (regions or {}).items()}
        self.surfaces: dict[str, tuple[int, ...]] = {
            k: tuple(v) for k, v in (surfaces or {}).items()}

    # ------------------------------------------------------------------ #
    # constructors
    # ------------------------------------------------------------------ #
    @classmethod
    def from_meshdata(cls, data) -> "FEMMesh":
        """From a `dolfinx.io.gmsh.MeshData` (physical names -> regions/surfaces)."""
        msh = data.mesh
        tdim = msh.topology.dim
        regions, surfaces = {}, {}
        for name, grp in (data.physical_groups or {}).items():
            if grp.dim == tdim:
                regions[name] = (int(grp.tag),)
            elif grp.dim == tdim - 1:
                surfaces[name] = (int(grp.tag),)
        return cls(msh, data.cell_tags, data.facet_tags, regions, surfaces)

    @classmethod
    def from_gmsh_model(cls, model, comm=MPI.COMM_WORLD, rank: int = 0,
                        gdim: int = 3) -> "FEMMesh":
        """From the current in-memory gmsh model (generated on ``rank``)."""
        from dolfinx.io import gmsh as gmshio
        return cls.from_meshdata(gmshio.model_to_mesh(model, comm, rank, gdim=gdim))

    @classmethod
    def from_msh(cls, path: str | Path, comm=MPI.COMM_WORLD, rank: int = 0,
                 gdim: int = 3) -> "FEMMesh":
        """From a gmsh ``.msh`` file with named physical groups."""
        from dolfinx.io import gmsh as gmshio
        return cls.from_meshdata(gmshio.read_from_msh(str(path), comm, rank, gdim=gdim))

    @classmethod
    def box(cls, comm, p0, p1, n, cell="tetrahedron") -> "FEMMesh":
        """Builtin box (3-D) or rectangle (2-D, when ``len(p0) == 2``)."""
        ct = getattr(dmesh.CellType, cell)
        if len(p0) == 2:
            msh = dmesh.create_rectangle(comm, [list(p0), list(p1)], list(n),
                                         cell_type=ct)
        else:
            msh = dmesh.create_box(comm, [list(p0), list(p1)], list(n),
                                   cell_type=ct)
        return cls(msh)

    @classmethod
    def interval(cls, comm, x0: float, x1: float, n: int) -> "FEMMesh":
        """Builtin 1-D interval (handy for slab-vs-analytic tests)."""
        return cls(dmesh.create_interval(comm, n, [x0, x1]))

    # ------------------------------------------------------------------ #
    # geometric tagging (builtin meshes)
    # ------------------------------------------------------------------ #
    def _next_tag(self, tags) -> int:
        local = int(tags.values.max()) if tags.values.size else 0
        used = [t for v in list(self.regions.values()) + list(self.surfaces.values())
                for t in v]
        local = max([local] + used)
        return self.mesh.comm.allreduce(local, op=MPI.MAX) + 1

    def tag_region(self, name: str, predicate) -> None:
        """Tag cells whose midpoints satisfy ``predicate(x) -> bool[]`` as ``name``.

        Cells keep a single tag: newly tagged cells move out of their old region.
        """
        cells = dmesh.locate_entities(self.mesh, self.tdim, predicate)
        tag = self._next_tag(self.cell_tags)
        n_local = self.mesh.topology.index_map(self.tdim).size_local + \
            self.mesh.topology.index_map(self.tdim).num_ghosts
        values = np.zeros(n_local, dtype=np.int32)
        values[self.cell_tags.indices] = self.cell_tags.values
        values[cells] = tag
        keep = values > 0
        self.cell_tags = _meshtags_from(self.mesh, self.tdim,
                                        np.flatnonzero(keep), values[keep])
        self.regions[name] = (tag,)

    def tag_surface(self, name: str, predicate, boundary_only: bool = True) -> None:
        """Tag (boundary) facets satisfying ``predicate(x) -> bool[]`` as ``name``."""
        if boundary_only:
            facets = dmesh.locate_entities_boundary(self.mesh, self.fdim, predicate)
        else:
            facets = dmesh.locate_entities(self.mesh, self.fdim, predicate)
        tag = self._next_tag(self.facet_tags)
        idx = np.concatenate([self.facet_tags.indices, facets])
        val = np.concatenate([self.facet_tags.values,
                              np.full(facets.size, tag, dtype=np.int32)])
        # last assignment wins for facets tagged twice
        _, first = np.unique(idx[::-1], return_index=True)
        sel = idx.size - 1 - first
        self.facet_tags = _meshtags_from(self.mesh, self.fdim, idx[sel], val[sel])
        self.surfaces[name] = (tag,)

    def split_surface(self, name: str, facets: np.ndarray, patch: np.ndarray,
                      n: int) -> list[str]:
        """Re-tag the facets of surface ``name`` with one new tag per patch.

        ``facets`` (local indices of the surface) get tag ``base + patch[i]``.
        Every surface/group that contained the old tags is rewritten to the
        patch tags its facets now carry, so ``ds(name)`` still means the whole
        surface; patch ``i`` is registered as surface ``"{name}#{i}"``.
        Collective.
        """
        comm = self.mesh.comm
        base = self._next_tag(self.facet_tags)
        old_vals = np.zeros(facets.size, dtype=np.int32)
        if facets.size:
            pos = np.searchsorted(self.facet_tags.indices, facets)
            old_vals = self.facet_tags.values[pos]
        new_vals = (base + patch).astype(np.int32)
        pairs_local = set(zip(old_vals.tolist(), new_vals.tolist()))
        pairs = set().union(*comm.allgather(pairs_local))
        idx = self.facet_tags.indices.copy()
        val = self.facet_tags.values.copy()
        if facets.size:
            val[np.searchsorted(idx, facets)] = new_vals
        self.facet_tags = _meshtags_from(self.mesh, self.fdim, idx, val)
        old_to_new: dict[int, set] = {}
        for o, nw in pairs:
            old_to_new.setdefault(o, set()).add(nw)
        for sname, tags in list(self.surfaces.items()):
            if any(t in old_to_new for t in tags):
                out = []
                for t in tags:
                    out.extend(sorted(old_to_new.get(t, {t})))
                self.surfaces[sname] = tuple(dict.fromkeys(out))
        names = []
        for i in range(n):
            pname = f"{name}#{i}"
            self.surfaces[pname] = (base + i,)
            names.append(pname)
        return names

    def add_group(self, name: str, members) -> None:
        """Name a union of regions (or of surfaces)."""
        members = list(members)
        if all(m in self.regions for m in members):
            self.regions[name] = tuple(t for m in members for t in self.regions[m])
        elif all(m in self.surfaces for m in members):
            self.surfaces[name] = tuple(t for m in members for t in self.surfaces[m])
        else:
            raise KeyError(f"group {name!r}: members {members} are not all regions "
                           f"or all surfaces (regions={list(self.regions)}, "
                           f"surfaces={list(self.surfaces)})")

    # ------------------------------------------------------------------ #
    # lookups
    # ------------------------------------------------------------------ #
    def region_tags(self, name: str) -> tuple[int, ...]:
        try:
            return self.regions[name]
        except KeyError:
            raise KeyError(f"no region {name!r}; known regions: {sorted(self.regions)}") from None

    def surface_tags(self, name: str) -> tuple[int, ...]:
        try:
            return self.surfaces[name]
        except KeyError:
            raise KeyError(f"no surface {name!r}; known surfaces: {sorted(self.surfaces)}") from None

    def region_cells(self, name: str) -> np.ndarray:
        tags = self.region_tags(name)
        return np.sort(self.cell_tags.indices[np.isin(self.cell_tags.values, tags)]).astype(np.int32)

    def surface_facets(self, name: str) -> np.ndarray:
        tags = self.surface_tags(name)
        return np.sort(self.facet_tags.indices[np.isin(self.facet_tags.values, tags)]).astype(np.int32)

    def describe(self) -> dict:
        imap = self.mesh.topology.index_map(self.tdim)
        return {"cells": imap.size_global, "tdim": self.tdim,
                "regions": dict(self.regions), "surfaces": dict(self.surfaces)}

    def __repr__(self):
        d = self.describe()
        return (f"FEMMesh({d['cells']} cells, tdim={d['tdim']}, "
                f"regions={list(d['regions'])}, surfaces={list(d['surfaces'])})")
