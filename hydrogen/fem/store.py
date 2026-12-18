"""Field time series and checkpoint / restart for FEM models.

`FieldStore` -- fields over time, the FEM counterpart of ``model.record``:

    store = model["battery"].attach_field_store(
        FieldStore("results/battery", every=600.0))     # seconds of sim time

Each accepted step (or every ``every`` seconds / ``every_steps`` steps) the
store appends the fields to an io4dolfinx/ADIOS2 file (re-readable on any
number of ranks), optionally to a VTX file for ParaView, and keeps
``index.json`` mapping each snapshot to its time and to the row of
``model.record`` it belongs to -- so a UI can line field snapshots up with the
scalar charts.  `read_snapshot` loads one back.

`save_checkpoint` / `load_checkpoint` -- everything a run needs to continue:
hydrogen's state vector (+ optionally its record) and each FEM block's field
history (current fields, previous step, rates, quadrature-point histories).
FEM data is stored per cell, keyed by the mesh's *original* cell index, so a
checkpoint written on N ranks restarts on M ranks, provided the model rebuilds
the same mesh (same .msh file / same deterministic gmsh script).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI

import dolfinx
from dolfinx import fem

from ..model import RUN_COLUMNS

__all__ = ["FieldStore", "read_snapshot", "save_checkpoint", "load_checkpoint"]

CHECKPOINT_FORMAT = "hydrogen-fem-checkpoint"
CHECKPOINT_VERSION = 1


# ====================================================================== #
# field time series
# ====================================================================== #
class FieldStore:
    """Write FEM fields over time (see module docstring)."""

    def __init__(self, path, fields=None, every: float | None = None,
                 every_steps: int = 1, vtx: bool = True):
        self.path = Path(path)
        self.fields = fields
        self.every = every
        self.every_steps = max(1, int(every_steps))
        self.vtx = vtx
        self._model = None
        self._next_t = None
        self._count = 0
        self._index = {"format": "hydrogen-fem-fields", "version": 1,
                       "fields": {}, "snapshots": []}

    def bind(self, model):
        import io4dolfinx
        self._model = model
        comm = model.comm
        names = self.fields or list(model._u)
        self._names = names
        if comm.rank == 0:
            self.path.mkdir(parents=True, exist_ok=True)
        comm.barrier()
        self._files = {}
        meshes_written = set()
        for n in names:
            u = model._u[n]
            msh = u.function_space.mesh
            mesh_key = "parent" if msh is model.mesh else f"region_{model._fields[n].region}"
            fname = self.path / f"{mesh_key}.bp"
            if mesh_key not in meshes_written:
                io4dolfinx.write_mesh(fname, msh, mode=io4dolfinx.FileMode.write)
                meshes_written.add(mesh_key)
            self._files[n] = fname
            el = model._fields[n].element
            self._index["fields"][n] = {"file": fname.name, "element": list(el)
                                        if isinstance(el, (tuple, list)) else str(el),
                                        "mesh": mesh_key}
        self._vtx = {}
        if self.vtx:
            by_mesh: dict = {}
            for n in names:
                by_mesh.setdefault(self._index["fields"][n]["mesh"], []).append(model._u[n])
            for key, fns in by_mesh.items():
                self._vtx[key] = dolfinx.io.VTXWriter(
                    comm, str(self.path / f"{key}_paraview.bp"), fns, engine="BP4")
        self._next_t = None
        self._count = 0
        self._write_index()
        # snapshot of the state at attach time (e.g. t = 0 after initialise)
        root = model._root
        if root is not None and root.record.get("time"):
            t0 = float(root.get_t_value())
            self.write(t0, len(root.record["time"]) - 1)
            if self.every is not None:
                self._next_t = t0 + self.every

    def maybe_write(self, t: float, record_step: int):
        """Called by the model after every accepted step."""
        self._count += 1
        if self.every is not None:
            if self._next_t is not None and t + 1e-9 * max(1.0, abs(t)) < self._next_t:
                return
            self._next_t = (t if self._next_t is None else self._next_t) + self.every
        elif self._count % self.every_steps:
            return
        self.write(t, record_step)

    def write(self, t: float, record_step: int | None = None):
        import io4dolfinx
        m = self._model
        for n in self._names:
            io4dolfinx.write_function(self._files[n], m._u[n], time=float(t), name=n)
        for w in self._vtx.values():
            w.write(float(t))
        self._index["snapshots"].append({"t": float(t), "record_step": record_step,
                                         "wall": time.time()})
        self._write_index()

    def _write_index(self):
        if self._model.comm.rank == 0:
            (self.path / "index.json").write_text(json.dumps(self._index, indent=1))

    def close(self):
        for w in self._vtx.values():
            w.close()
        self._vtx = {}


def read_snapshot(path, field: str, t: float | None = None, comm=MPI.COMM_WORLD):
    """Load field ``field`` at time ``t`` (default: last) from a `FieldStore`.

    Returns ``(function, times)``; works on any number of ranks."""
    import io4dolfinx
    path = Path(path)
    index = json.loads((path / "index.json").read_text())
    info = index["fields"][field]
    times = [s["t"] for s in index["snapshots"]]
    if not times:
        raise ValueError(f"{path}: no snapshots written")
    if t is None:
        t = times[-1]
    t = min(times, key=lambda x: abs(x - t))
    msh = io4dolfinx.read_mesh(path / info["file"], comm)
    el = info["element"]
    V = fem.functionspace(msh, tuple(el) if isinstance(el, list) else el)
    u = fem.Function(V, name=field)
    io4dolfinx.read_function(path / info["file"], u, time=t, name=field)
    return u, times


# ====================================================================== #
# checkpoint / restart
# ====================================================================== #
def _cell_keys(fn, block):
    """(original parent-cell index, local cell) pairs for the OWNED cells of
    ``fn``'s mesh (submesh cells map to their parent)."""
    V = fn.function_space
    msh = V.mesh
    tdim = msh.topology.dim
    n_own = msh.topology.index_map(tdim).size_local
    cells = np.arange(n_own, dtype=np.int32)
    parent = block.mesh
    if msh is parent:
        pcells = cells
    else:
        emap = None
        for sub, em in block._submeshes.values():
            if sub is msh:
                emap = em
        pcells = np.asarray(emap.sub_topology_to_topology(cells, inverse=False), dtype=np.int32)
    keys = np.asarray(parent.topology.original_cell_index, dtype=np.int64)[pcells]
    return keys, cells


def _cellwise_values(fn, block):
    V = fn.function_space
    bs = V.dofmap.bs
    keys, cells = _cell_keys(fn, block)
    dm = V.dofmap.list[cells]                    # (ncells, ndofs_per_cell)
    idx = (dm[:, :, None] * bs + np.arange(bs)[None, None, :]).reshape(len(cells), -1)
    return keys, fn.x.array[idx]


def _set_cellwise(fn, block, keys_all, vals_all):
    V = fn.function_space
    bs = V.dofmap.bs
    keys, cells = _cell_keys(fn, block)
    order = np.argsort(keys_all)
    sk = keys_all[order]
    pos = np.searchsorted(sk, keys)
    if np.any(pos >= sk.size) or np.any(sk[np.minimum(pos, sk.size - 1)] != keys):
        raise ValueError("checkpoint does not match this mesh (cell indices differ); "
                         "the model must rebuild the same mesh it was saved with")
    vals = vals_all[order][pos]
    dm = V.dofmap.list[cells]
    idx = (dm[:, :, None] * bs + np.arange(bs)[None, None, :]).reshape(len(cells), -1)
    fn.x.array[idx.reshape(-1)] = vals.reshape(-1)
    fn.x.scatter_forward()


def _gather_cellwise(comm, keys, vals):
    allk = comm.gather(keys, root=0)
    allv = comm.gather(vals, root=0)
    if comm.rank == 0:
        return np.concatenate(allk), np.concatenate(allv)
    return None, None


def _block_path(root, blk):
    def walk(node, prefix):
        for name, child in getattr(node, "components", {}).items():
            if child is blk:
                return f"{prefix}.{name}" if prefix else name
            if hasattr(child, "components"):
                r = walk(child, f"{prefix}.{name}" if prefix else name)
                if r:
                    return r
        return None
    return walk(root, "") or type(blk).__name__


def save_checkpoint(root, path, *, include_record: bool = True) -> Path:
    """Write a restartable checkpoint of ``root`` (an instantiated hydrogen model
    with FEM blocks) to directory ``path``.  Collective; call at a step
    boundary (after ``next_step``)."""
    path = Path(path)
    blocks = getattr(root, "_ext_blocks_list", ())
    comm = blocks[0].comm if blocks else MPI.COMM_WORLD
    if comm.rank == 0:
        path.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    manifest = {"format": CHECKPOINT_FORMAT, "version": CHECKPOINT_VERSION,
                "time": float(root.get_t_value()), "ranks": comm.size,
                "dolfinx": dolfinx.__version__, "blocks": {}}
    try:
        from .. import __version__ as hv
        manifest["hydrogen"] = hv
    except Exception:  # noqa: BLE001
        pass
    for bi, blk in enumerate(blocks):
        name = _block_path(root, blk)
        fns = blk._history_functions()
        entry = {"functions": [], "step_counter": int(blk._step_counter),
                 "last_tblock": list(blk._last_tblock) if blk._last_tblock else None,
                 "n_cells": int(blk.mesh.topology.index_map(blk.mesh.topology.dim).size_global)}
        arrays = {}
        for k, fn in enumerate(fns):
            keys, vals = _cellwise_values(fn, blk)
            K, Vv = _gather_cellwise(comm, keys, vals)
            if comm.rank == 0:
                arrays[f"k{k}"] = K
                arrays[f"v{k}"] = Vv
            entry["functions"].append(fn.name)
        if comm.rank == 0:
            np.savez_compressed(path / f"fem_{bi}.npz", **arrays)
        manifest["blocks"][name] = entry
    if comm.rank == 0:
        state = {"values": np.asarray(root.values)}
        if include_record:
            rec = root.record
            state["rec_time"] = np.asarray(rec["time"])
            state["rec_state"] = np.asarray(rec["state"])
            state["rec_wall"] = np.asarray(rec["step_wall_time"])
            state["rec_err"] = np.asarray(rec["step_error"])
            state["rec_run"] = np.asarray(rec["run"])
        np.savez_compressed(path / "hydrogen.npz", **state)
        manifest["n_values"] = int(np.asarray(root.values).size)
        manifest["vars_names"] = list(root.record["vars_names"])
        (path / "manifest.json").write_text(json.dumps(manifest, indent=1))
    comm.barrier()
    return path


def load_checkpoint(root, path, *, restore_record: bool = True) -> float:
    """Restore a checkpoint into an *instantiated* (not necessarily
    initialised) model built the same way.  Returns the restored time."""
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: not a hydrogen FEM checkpoint")
    if list(root.record["vars_names"]) != manifest["vars_names"]:
        raise ValueError("checkpoint was written for a different model (variable "
                         "names differ)")
    blocks = getattr(root, "_ext_blocks_list", ())
    state = np.load(path / "hydrogen.npz")
    values = state["values"]
    if values.size != np.asarray(root.values).size:
        raise ValueError("checkpoint state size does not match this model")
    root.values[:] = values
    root._refresh_inputs()
    if restore_record and "rec_time" in state:
        root.record["time"] = list(state["rec_time"])
        root.record["state"] = list(state["rec_state"])
        root.record["step_wall_time"] = list(state["rec_wall"])
        root.record["step_error"] = list(state["rec_err"])
        # (a checkpoint from before these were recorded has none)
        run = (state["rec_run"] if "rec_run" in state
               else np.full((len(state["rec_time"]), len(RUN_COLUMNS)), np.nan))
        root.record["run"] = [tuple(r) for r in run.tolist()]
        root._run_step = int(np.nan_to_num(run[-1][1])) if len(run) else 0
    for bi, blk in enumerate(blocks):
        name = _block_path(root, blk)
        entry = manifest["blocks"].get(name)
        if entry is None:
            raise ValueError(f"checkpoint has no data for FEM block {name!r}")
        data = np.load(path / f"fem_{bi}.npz")
        fns = blk._history_functions()
        if [fn.name for fn in fns] != entry["functions"]:
            raise ValueError(f"FEM block {name!r}: field layout differs from checkpoint")
        for k, fn in enumerate(fns):
            _set_cellwise(fn, blk, data[f"k{k}"], data[f"v{k}"])
        blk._step_counter = entry["step_counter"]
        blk._last_tblock = tuple(entry["last_tblock"]) if entry["last_tblock"] else None
        blk._memo = None
        blk._jac_valid = {}
        blk._jac_want = {}
    return float(manifest["time"])
