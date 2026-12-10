"""Tree-less model ranks for the distributed 1-D Newton step.

Rank 0 builds and instantiates the model as in a serial run.  The other
ranks never build the component tree or any SymPy object: they take rank 0's
numeric plan and generated source (`Model._export_runtime`) and run the time
loop on a `ModelRuntime`, which is a `Model` without components.  Every
point where the time loop reads the tree -- start vectors, per-variable
tolerances, `Input` signals, derived parameters, events, the media -- comes
from the image instead.  Only rank 0 records.

Use `instantiate_distributed` (a script on every rank) or, inside the MPI
host, `lead_instantiate` / `follow_instantiate`.  When a model cannot run
without its tree (external FEM blocks, an `Input` signal that does not
pickle, a medium function the spec's media do not provide), the other ranks
fall back to building and instantiating the model themselves.
"""

from __future__ import annotations

import os
import pickle
import time
import types
import warnings

import numpy as np

from .model import Model, _release_heap

__all__ = ["ModelRuntime", "quiet_bcast", "instantiate_distributed", "lead_instantiate",
           "follow_instantiate", "lean_ranks_enabled"]


def quiet_bcast(comm, obj=None, root=0, max_sleep=0.05):
    """``comm.bcast(obj, root)`` whose non-root ranks wait sleeping.

    MPI implementations (MPICH here) wait in a blocking collective by
    spinning: while rank 0 instantiates or the host is idle, every other
    rank keeps a core at 100 %.  On the cluster that slowed rank 0's own
    instantiate by about 28 % at 30 ranks (busy cores lower the clock of the
    others and share cache and memory bandwidth).  Here the non-root ranks
    first poll an ``Ibarrier`` with a growing sleep (0.5 ms up to
    ``max_sleep``), then take the broadcast.  Every rank must call this --
    not a plain ``bcast`` -- for the same message."""
    req = comm.Ibarrier()
    if comm.rank == root:
        req.Wait()
    else:
        nap = 0.0005
        while not req.Test():
            time.sleep(nap)
            nap = min(nap * 2.0, max_sleep)
    return comm.bcast(obj, root=root)


def lean_ranks_enabled() -> bool:
    """``HYDROGEN_LEAN_RANKS=0`` keeps a full model on every rank."""
    return os.environ.get("HYDROGEN_LEAN_RANKS", "1") != "0"


class _InputStub:
    """What `Model._refresh_inputs` reads of an `Input`: ``func`` and the
    ``cur`` / ``prev`` values."""

    __slots__ = ("func", "components")

    def __init__(self, func):
        self.func = func
        self.components = {"cur": types.SimpleNamespace(value=0.0),
                           "prev": types.SimpleNamespace(value=0.0)}


def media_from_spec(spec):
    """The media of a model spec (its ``media`` table) and their lambdify
    modules, as `from_dict` and the host's module gathering build them."""
    from .serialization.registry import make_medium
    media = [make_medium(m) for m in (spec.get("media") or {}).values()]
    mods = []
    for med in media:
        mods.extend(getattr(med, "modules", None) or [])
    return media, mods


class ModelRuntime(Model):
    """A `Model` that holds only the numeric plan of an instantiated model
    (see the module docstring).  ``run`` / ``iter_run`` / ``initialise`` /
    ``distribute`` work as on the full model; it does not record states and
    has no components, so name lookups, ``diagnose`` and ``instantiate`` are
    not available."""

    def __init__(self, image, media, modules):
        # no `Model.__init__`: that builds the component tree
        self.can_evaluate = True
        self.components = {}
        self.connections = []
        self.ports = {}
        self._equations_declared = True
        self.name = self.full_name = ""
        self.t_values = [0.0, 0.0, 0.0]
        self.record = {"time": [], "state": [], "vars_names": [], "subs": [],
                       "step_wall_time": [], "step_error": []}
        self._media = list(media)
        rt = image["runtime"]
        all_modules = self._import_plan(image, modules, raw=False)
        # a split-only runtime holds no whole-system index arrays; its rows'
        # part comes from rank 0 in `distribute`
        self._own_rows = bool(rt.get("own_rows"))
        if self._own_rows:
            for k in Model._GLOBAL_PLAN_ATTRS:
                setattr(self, k, None)
        self._init_values = np.asarray(rt["init_values"], dtype=float).copy()
        self._init_params = np.asarray(rt["init_params"], dtype=float).copy()
        self._atol_over = np.asarray(rt["atol_over"], dtype=float)
        self._diff_var_index_pairs_cache = [tuple(p) for p in rt["diff_pairs"]]
        self._diff_state_index_cache = np.asarray(rt["diff_states"], dtype=int)
        self._input_refs = [(_InputStub(pickle.loads(data)), i_cur, i_prev)
                            for data, i_cur, i_prev in rt["inputs"]]
        self._event_times = list(rt["events"])
        self._derived = None
        if rt["derived"] is not None:
            slots, name, src = rt["derived"][:3]
            used = rt["derived"][3] if len(rt["derived"]) > 3 else None
            fn = self._exec_source(name, src, self._build_lambdify_namespace(all_modules))
            self._derived = (np.asarray(slots, dtype=np.int64),
                             [types.SimpleNamespace(value=0.0) for _ in slots], fn)
            if used is not None:
                self._derived += (np.asarray(used, dtype=np.int64),)
        self._update_derived_params()
        _release_heap()

    # --- what the full model reads from its tree -----------------------------

    def _initial_vectors(self):
        return self._init_values.copy(), self._init_params.copy()

    def _get_var_atols(self, fallback_atol):
        return np.where(np.isnan(self._atol_over), float(fallback_atol), self._atol_over)

    def _extendable_media(self):
        return [m for m in self._media
                if getattr(m, "extend", False) and hasattr(m, "grow_to")]

    def record_state(self, step_wall_time=np.nan, step_error=np.nan):
        """Rank 0 records; here only the step times are kept."""
        self.record["time"].append(self.get_t_value())
        self.record["step_wall_time"].append(float(step_wall_time))
        self.record["step_error"].append(float(step_error))

    def distribute(self, comm=None, solver="schur"):
        """As `Model.distribute`; once split, the serial block (BLT) plan is
        released -- this rank solves only its piece from then on (undoing the
        split falls back to the whole-system sparse LU).  A split-only
        runtime (``own_rows``) cannot be undone."""
        if self._own_rows and (comm is False or (comm is not None and comm.size == 1)):
            raise RuntimeError("this rank holds only its own rows of the model; "
                               "it cannot solve the whole system")
        d = super().distribute(comm, solver=solver)
        if d is not None:
            self._blt_plan = None
        return d

    def update_delta(self):
        if self._own_rows and getattr(self, "_ext_newton", None) is None:
            raise RuntimeError("this rank holds only its own rows of the model: "
                               "call distribute(comm) before initialise / run "
                               "(the MPI host's order)")
        return super().update_delta()

    def set_param_slots(self, slots):
        """Live parameter change ``{parameter slot: value}`` (rank 0
        resolves the names, see `param_slots`)."""
        base = 2 * self.n_v
        for i, v in slots.items():
            i = int(i)
            self.values[base + i] = float(v)
            self._init_params[i] = float(v)

    @property
    def raw_vars_references(self):
        raise AttributeError("ModelRuntime has no component tree")

    @property
    def raw_param_references(self):
        raise AttributeError("ModelRuntime has no component tree")

    def instantiate(self, *args, **kwargs):
        raise RuntimeError("ModelRuntime is instantiated from rank 0's image")

    def diagnose(self, *args, **kwargs):
        raise RuntimeError("diagnose() needs the component tree (rank 0)")


def param_slots(model, assignments):
    """``{name: value}`` -> ``{parameter slot: value}`` on a full model
    (the names resolve as in the host's ``set_param``)."""
    from .service.host import _match_index
    params = list(model.raw_param_references)
    names = [getattr(p, "full_name", None) or getattr(p, "name", "") or ""
             for p in params]
    out = {}
    for req, val in assignments.items():
        i = _match_index(names, req)
        if i is not None:
            out[i] = float(val)
    return out


# --- collective instantiate --------------------------------------------------

def lead_instantiate(model, comm, aditional_modules=None, own_rows=True, **opts):
    """Rank 0: instantiate ``model`` and send the runtime image to the
    other ranks (`follow_instantiate`).  A failure here is raised on every
    rank; a model that needs its tree makes the other ranks instantiate
    their own copy.

    ``own_rows`` (bool, or a callable of the instantiated model): the
    model will be split (`distribute`) before it is initialised, so the
    other ranks get no whole-system index arrays -- each receives only its
    own rows' part in `distribute`.  ``False``: they get the whole plan and
    can also solve unsplit."""
    if aditional_modules is None:
        from .service.host import _gather_modules
        aditional_modules = _gather_modules(model)
    try:
        model.instantiate(aditional_modules=aditional_modules, **opts)
    except BaseException as exc:
        quiet_bcast(comm, {"error": f"{type(exc).__name__}: {exc}"})
        raise
    if callable(own_rows):
        own_rows = own_rows(model)
    try:
        img = model._export_runtime(list(aditional_modules or []), own_rows=bool(own_rows))
    except Exception as exc:                     # noqa: BLE001 - fall back
        img = {"fallback": str(exc)}
    quiet_bcast(comm, img)
    return model


def follow_instantiate(spec, comm, **opts):
    """Other ranks: a `ModelRuntime` from rank 0's image (`lead_instantiate`),
    or -- when the model needs its tree -- a model built and instantiated
    here from ``spec``."""
    img = quiet_bcast(comm)
    if "error" in img:
        raise RuntimeError(f"instantiate failed on rank 0: {img['error']}")
    reason = img.get("fallback")
    if reason is None:
        t0 = time.perf_counter()
        try:
            media, mods = media_from_spec(spec)
            have = {k for mod in mods if isinstance(mod, dict)
                    for k, v in mod.items() if callable(v)}
            missing = set(img["runtime"]["module_names"]) - have
            if missing:
                raise RuntimeError(f"medium functions not in the spec's media: "
                                   f"{sorted(missing)[:5]}")
            rt = ModelRuntime(img, media, mods)
            print(f"Runtime from rank 0's plan in {time.perf_counter() - t0:.2f} s "
                  f"({rt.n_v} unknowns, no component tree)")
            return rt
        except Exception as exc:                 # noqa: BLE001 - fall back
            reason = f"{type(exc).__name__}: {exc}"
    del img
    warnings.warn(f"rank {comm.rank}: full model instantiated on this rank "
                  f"({reason})", RuntimeWarning, stacklevel=2)
    from .serialization import from_dict
    from .service.host import _gather_modules
    m = from_dict(spec)
    opts.setdefault("aditional_modules", _gather_modules(m))
    m.instantiate(**opts)
    return m


def instantiate_distributed(spec, comm=None, own_rows=True, **opts):
    """Build and instantiate the model of ``spec`` for a distributed 1-D
    run, called on every rank of ``comm`` (default ``COMM_WORLD``): the full
    model on rank 0, a tree-less `ModelRuntime` on the others (see the
    module docstring).  ``opts`` go to `Model.instantiate`.  Follow with
    ``m.distribute(comm)`` -- before ``initialise``: with ``own_rows``
    (default) the other ranks hold only their own rows' part of the model --
    and run in lock step on all ranks."""
    from .serialization import from_dict
    if comm is None:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    if comm.size == 1 or not lean_ranks_enabled():
        m = from_dict(spec)
        if "aditional_modules" not in opts:
            from .service.host import _gather_modules
            opts["aditional_modules"] = _gather_modules(m)
        m.instantiate(comm=comm if comm.size > 1 else None, **opts)
        return m
    if comm.rank == 0:
        try:
            m = from_dict(spec)
        except BaseException as exc:
            quiet_bcast(comm, {"error": f"{type(exc).__name__}: {exc}"})
            raise
        return lead_instantiate(m, comm, own_rows=own_rows, **opts)
    opts.pop("aditional_modules", None)
    return follow_instantiate(spec, comm, **opts)
