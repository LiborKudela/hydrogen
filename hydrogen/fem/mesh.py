"""Meshes with *named* regions (cell tags) and surfaces (facet tags).

Every FEM model talks about its geometry by name -- ``dx("sand")``,
``ds("outer_shell")`` -- never by raw integer tag.  `FEMMesh` carries the
dolfinx mesh, its cell/facet `MeshTags`, and the name -> tag-tuple maps that
make that possible.

Sources:

* :meth:`FEMMesh.from_gmsh_model` / :meth:`FEMMesh.from_msh` -- gmsh physical
  groups become the names (``addPhysicalGroup(dim, tags, name="sand")``);
* :meth:`FEMMesh.from_gmsh` -- run a gmsh script ONCE in a separate process,
  cache the mesh, and read it in parallel on every run (large meshes: no rank
  ever holds the whole mesh or the mesher's memory);
* :meth:`FEMMesh.save` / :meth:`FEMMesh.load` -- parallel mesh + tags + names;
* :meth:`FEMMesh.box` / :meth:`FEMMesh.interval_box` -- dolfinx builtin meshes
  for tests and quick studies, tagged geometrically with :meth:`tag_region`
  and :meth:`tag_surface`.

Named *groups* (``add_group("solid", ["sand", "steel"])``) resolve to the
union of their members' tags, so ``dx("solid")`` integrates over both.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from mpi4py import MPI

import dolfinx
from dolfinx import mesh as dmesh

__all__ = ["FEMMesh", "release_heap"]

#: version of the on-disk layout written by `FEMMesh.save`
_SAVE_VERSION = 1


def _partitioner(ghost_mode):
    """Cell partitioner for ``ghost_mode`` (``"none"`` / ``"shared_facet"`` /
    a `GhostMode`); ``None`` keeps dolfinx's default."""
    if ghost_mode is None:
        return None
    gm = getattr(dmesh.GhostMode, ghost_mode) if isinstance(ghost_mode, str) else ghost_mode
    return dmesh.create_cell_partitioner(gm, 2)


def _ghost(ghost_mode):
    gm = "shared_facet" if ghost_mode is None else ghost_mode
    return getattr(dmesh.GhostMode, gm) if isinstance(gm, str) else gm


#: environment variables of MPI launchers: a helper process started from an
#: MPI rank must not inherit them, or its own MPI_Init tries to join the job
_MPI_ENV_PREFIXES = ("PMI_", "PMIX_", "HYDRA_", "HYDI_", "MPIR_", "MPICH_",
                     "OMPI_", "I_MPI_", "MPI_LOCAL", "SLURM_STEP")


#: in the folder of a cached mesh: what its mesher reported, and the lock that
#: is held while it is made
_LOG, _LOCK = "mesh.log", "mesh.lock"


def _mesh_worker(fn, args, kwargs, path, gdim, key, conn):
    """Child process of `FEMMesh.from_gmsh`: build, mesh, save (serial)."""
    import multiprocessing
    import threading

    def end_with_parent(parent=multiprocessing.parent_process()):
        parent.join()                # killed: nobody wants this mesh any more
        os._exit(1)

    threading.Thread(target=end_with_parent, daemon=True).start()
    log = os.open(Path(path) / _LOG, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(log, 1)                  # gmsh writes there from C
    try:
        import gmsh
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 1)
        os.write(1, b"Making the geometry\n")
        fn(gmsh.model, *args, **kwargs)
        os.write(1, b"Saving the mesh\n")
        fm = FEMMesh.from_gmsh_model(gmsh.model, MPI.COMM_SELF, 0, gdim=gdim)
        gmsh.finalize()
        fm.save(path, meta={"key": key})
        conn.send(None)
    except BaseException as exc:      # noqa: BLE001 -- reported to the parent
        import traceback
        conn.send(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
    finally:
        conn.close()


def _reports_progress():
    return bool(os.environ.get("HYDROGEN_MESH_PROGRESS"))


@contextmanager
def _mesher_lock(path: Path):
    """Held by the one process that fills ``path``; the system releases it when
    that process dies.  Repeats the mesher's log on stdout if asked to."""
    import fcntl
    import threading
    path.mkdir(parents=True, exist_ok=True)
    log, stop = path / _LOG, threading.Event()

    def repeat():
        seen = 0
        while True:
            last = stop.is_set()
            try:
                with open(log, "rb") as f:
                    if os.fstat(f.fileno()).st_size < seen:
                        seen = 0             # another mesher began
                    f.seek(seen)
                    new = f.read()
            except OSError:
                new = b""
            # whole lines only (gmsh ends some with a carriage return)
            new = new[:max(new.rfind(b"\n"), new.rfind(b"\r")) + 1]
            seen += len(new)
            if new:
                print(new.decode(errors="replace").replace("\r", "\n"), end="", flush=True)
            if last:
                return
            stop.wait(0.1)

    with open(path / _LOCK, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            waiting = False
            log.unlink(missing_ok=True)      # of an earlier mesh
        except BlockingIOError:
            waiting = True
        thread = threading.Thread(target=repeat, daemon=True)
        if _reports_progress():
            if waiting:
                print("Waiting for another process that makes this mesh", flush=True)
            thread.start()
        try:
            if waiting:
                fcntl.flock(lock, fcntl.LOCK_EX)
            yield
        finally:
            stop.set()
            if thread.is_alive():
                thread.join()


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
                        gdim: int = 3, ghost_mode="shared_facet") -> "FEMMesh":
        """From the current in-memory gmsh model (generated on ``rank``).

        ``ghost_mode="shared_facet"`` (default) gives every rank the cells
        across its partition facets, which interior-facet integrals (``dS``:
        DG, finite volume) need under MPI; ``"none"`` saves a little memory
        for purely continuous-Galerkin models."""
        from dolfinx.io import gmsh as gmshio
        return cls.from_meshdata(gmshio.model_to_mesh(
            model, comm, rank, gdim=gdim, partitioner=_partitioner(ghost_mode)))

    @classmethod
    def from_msh(cls, path: str | Path, comm=MPI.COMM_WORLD, rank: int = 0,
                 gdim: int = 3, ghost_mode="shared_facet") -> "FEMMesh":
        """From a gmsh ``.msh`` file with named physical groups (read on
        ``rank``, then distributed; for large meshes prefer `from_gmsh` /
        `load`, which read in parallel)."""
        from dolfinx.io import gmsh as gmshio
        return cls.from_meshdata(gmshio.read_from_msh(
            str(path), comm, rank, gdim=gdim, partitioner=_partitioner(ghost_mode)))

    @classmethod
    def from_gmsh(cls, build, path: str | Path, comm=MPI.COMM_WORLD, *, args=(),
                  kwargs=None, gdim: int = 3, ghost_mode="shared_facet",
                  key=None, rebuild: bool = False) -> "FEMMesh":
        """Mesh with a gmsh script once, then read the cached mesh in parallel.

        ``build(model, *args, **kwargs)`` creates geometry, physical groups and
        the mesh on a `gmsh.model` (gmsh is initialised and finalised around
        it).  It runs in a separate, serial process started by rank 0 (so it
        must be importable: a module-level function), whose result is saved to
        ``path`` (`save`).  Every rank then reads its own part (`load`): no
        rank holds the whole mesh or gmsh's working memory.

        Two processes that want the same mesh make it once: the second waits.
        gmsh's messages go to ``mesh.log`` in ``path``, and with
        ``HYDROGEN_MESH_PROGRESS`` set in the environment also to stdout.

        The cache is reused while ``key`` (default: the function's qualified
        name with ``args`` / ``kwargs``) matches what is stored; pass
        ``rebuild=True`` to force meshing.
        """
        import json
        kwargs = dict(kwargs or {})
        path = Path(path)
        if key is None:
            key = f"{getattr(build, '__module__', '')}.{getattr(build, '__qualname__', build)}" \
                  f"{getattr(build, 'version', '')}{args!r}{sorted(kwargs.items())!r}"
        key = str(key)
        err = None
        if comm.rank == 0:
            meta = path / "names.json"

            def fresh():
                return (not rebuild and meta.exists() and json.loads(
                    meta.read_text()).get("meta", {}).get("key") == key)

            if not fresh():
                with _mesher_lock(path):
                    if not fresh():          # another process made it meanwhile?
                        err = cls._run_mesher(build, args, kwargs, path, gdim, key)
        err = comm.bcast(err, root=0)
        if err:
            raise RuntimeError(f"FEMMesh.from_gmsh: meshing failed:\n{err}")
        if comm.rank == 0 and _reports_progress():
            print("Reading the mesh", flush=True)
        return cls.load(path, comm, ghost_mode=ghost_mode)

    @staticmethod
    def _run_mesher(build, args, kwargs, path, gdim, key):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe(duplex=False)
        saved = {k: os.environ.pop(k) for k in list(os.environ)
                 if k.startswith(_MPI_ENV_PREFIXES)}
        # A spawned child re-runs the main script unless told otherwise; that
        # is only needed when the build function lives in it.  Otherwise hide
        # the main module from the spawn preparation, so scripts without an
        # ``if __name__ == "__main__"`` guard work.
        import sys
        main = sys.modules.get("__main__")
        in_main = getattr(build, "__module__", None) == "__main__"
        hidden = {}
        if main is not None and not in_main:
            for attr in ("__spec__", "__file__"):
                if attr in main.__dict__:
                    hidden[attr] = main.__dict__.pop(attr)
            main.__spec__ = None
        try:
            proc = ctx.Process(target=_mesh_worker,
                               args=(build, args, kwargs, str(path), gdim, key, child))
            proc.start()
        finally:
            os.environ.update(saved)
            if main is not None and not in_main:
                main.__dict__.pop("__spec__", None)
                main.__dict__.update(hidden)
        child.close()
        try:
            err = parent.recv()
        except EOFError:
            err = ("mesher process died without a result" + (
                " (the build function is defined in the main script: guard the "
                "script's top-level code with `if __name__ == \"__main__\":`, or "
                "move the function into an importable module)" if in_main else ""))
        proc.join()
        if err is None and proc.exitcode not in (0, None):
            err = f"mesher process exited with code {proc.exitcode}"
        return err

    # ------------------------------------------------------------------ #
    # parallel save / load (mesh + tags + names)
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path, meta: dict | None = None) -> None:
        """Write mesh, cell / facet tags (io4dolfinx, parallel) and the
        region / surface names (``names.json``) into directory ``path``.
        Collective."""
        import json

        import io4dolfinx
        path = Path(path)
        comm = self.mesh.comm
        if comm.rank == 0:
            path.mkdir(parents=True, exist_ok=True)
        comm.Barrier()
        fname = path / "mesh.bp"
        io4dolfinx.write_mesh(fname, self.mesh)
        io4dolfinx.write_meshtags(fname, self.mesh, self.cell_tags, meshtag_name="cell_tags")
        io4dolfinx.write_meshtags(fname, self.mesh, self.facet_tags, meshtag_name="facet_tags")
        if comm.rank == 0:
            info = {"version": _SAVE_VERSION, "tdim": self.tdim,
                    "gdim": int(self.mesh.geometry.dim),
                    "regions": {k: list(v) for k, v in self.regions.items()},
                    "surfaces": {k: list(v) for k, v in self.surfaces.items()},
                    "meta": dict(meta or {})}
            tmp = path / "names.json.tmp"
            tmp.write_text(json.dumps(info, indent=1))
            tmp.replace(path / "names.json")       # atomic: readers see old or new
        comm.Barrier()

    @classmethod
    def load(cls, path: str | Path, comm=MPI.COMM_WORLD,
             ghost_mode="shared_facet") -> "FEMMesh":
        """Read a mesh written by `save`; every rank reads its own part."""
        import json

        import io4dolfinx
        path = Path(path)
        info = None
        if comm.rank == 0:
            info = json.loads((path / "names.json").read_text())
        info = comm.bcast(info, root=0)
        if info.get("version") != _SAVE_VERSION:
            raise ValueError(f"{path}: unsupported mesh format version {info.get('version')}")
        fname = path / "mesh.bp"
        msh = io4dolfinx.read_mesh(fname, comm, ghost_mode=_ghost(ghost_mode))
        tdim = msh.topology.dim
        msh.topology.create_connectivity(tdim - 1, tdim)
        ct = io4dolfinx.read_meshtags(fname, msh, meshtag_name="cell_tags")
        ft = io4dolfinx.read_meshtags(fname, msh, meshtag_name="facet_tags")
        fm = cls(msh, ct, ft,
                 {k: tuple(v) for k, v in info["regions"].items()},
                 {k: tuple(v) for k, v in info["surfaces"].items()})
        fm.meta = info.get("meta", {})
        return fm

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
