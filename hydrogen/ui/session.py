"""A long-lived simulation session that keeps a hydrogen host + an instantiated
model alive across runs, re-instantiating only when the system's *structure*
changes.

``instantiate`` (compiling the DAE) is the expensive step.  Once a model is
built it is kept on the host; subsequent runs reuse it.  A *pure* numeric
parameter can be pushed into the live model with ``set_param`` (no rebuild),
while a *structural* change -- topology (connections), media, or a parameter
flagged ``structural`` / typed object|list -- forces a fresh ``load_json`` +
``instantiate``.

:func:`structural_param_names` is the single classifier the UI shares: it drives
both the rebuild decision here and the green/red colouring in the properties
editor.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
from functools import lru_cache
from typing import Callable

import hydrogen as hd
from hydrogen.serialization.registry import has_external_blocks

__all__ = ["structural_param_names", "SimulationSession", "Cancelled"]

#: A log sink: ``log(message, level)`` where level is one of
#: ``status`` / ``host`` / ``warning`` / ``error`` (mirrors :class:`LogPanel`).
LogFn = Callable[[str, str], None]


@lru_cache(maxsize=None)
def structural_param_names(type_name: str) -> frozenset[str]:
    """Names of the parameters whose value changes a component's *structure*.

    Sourced from the catalog's ``literals`` (constructor args flagged
    ``structural=True``, which change the emitted equation set) plus any
    object/list-valued parameter (these swap whole sub-models / topology).  Every
    other parameter is "pure" -- a numeric coefficient that can be updated on a
    live model without recompiling.
    """
    try:
        spec = hd.component_spec(type_name)
    except Exception:
        return frozenset()
    names = {lit["name"] for lit in spec.get("literals", [])}
    for p in spec.get("parameters", []):
        if p.get("type") in ("object", "list"):
            names.add(p["name"])
    return frozenset(names)


#: Real-time cadence [s] of the host's run status events (step, sim time,
#: progress) while a UI run streams -- independent of the model's speed.
STATUS_INTERVAL_S = 1.0


class Cancelled(RuntimeError):
    """What was under way was stopped by the user."""


#: Seconds the host may take to leave an initialisation (or to free a model)
#: before its process is ended; one solver iteration has to fit in.
STOP_GRACE_S = 15.0


class SimulationSession:
    """Owns the host connection + the currently-built model.

    Call :meth:`ensure_built` before :meth:`run`; it decides between reusing the
    live model (optionally pushing changed pure parameters) and a full rebuild.
    The session outlives any single dialog so the model stays warm between runs;
    :meth:`shutdown` tears the host down (e.g. on app exit).

    Builds, initialisations and launches block: run them on a worker thread.
    Everything the GUI thread calls returns at once -- :meth:`stop`,
    :meth:`abort`, :meth:`reset`, the run controls, :meth:`poll_logs` -- so
    ``_lock`` is never held during a call to the host.
    """

    def __init__(self, host_workers: int = 1, threads=0):
        self._service = None             # hd.HostService
        self._service_workers = 1        # its rank count
        # Host type for FEM models: 1 = serial host process, > 1 = MPI host
        # under mpirun with that many ranks.  A model without FEM blocks
        # always gets a serial host (`_workers_for`).
        self._host_workers = max(1, int(host_workers))
        # compiled-kernel threads per rank (`hydrogen.parallel`; 0 = auto)
        self._threads = threads
        self._sysp = None                # hd.SystemProxy (the live model)
        # The proxy of a build that is currently compiling on the host.  It is
        # exposed (separately from `_sysp`, which is only set once the build
        # commits) so `poll_logs` can stream the host's `instantiate` progress
        # live while the worker thread is blocked in the call.
        self._inflight = None
        self._sig: str | None = None     # structural signature of the built model
        self._params: dict = {}          # {comp_id: {pure_name: value}} as built
        self._inst_kw: dict | None = None
        # Run lifecycle for a *streaming* run (the run keeps advancing on the
        # host after `start_run` returns; the phase is refreshed from the host's
        # status/done events by `poll_logs`).  ``None`` means no run has been
        # launched on the current model; otherwise one of the host phases
        # ("running" / "paused" / "finished" / "stopped" / "error").
        # Wall-clock timing of the run counts only time the run is actually
        # advancing (phase "running"): `_run_wall_accum` holds the closed
        # running segments, `_run_wall_seg` the start of the open one (None
        # while paused / finished / stopped, so time spent afterwards -- e.g.
        # in the settings -- is never added).  `_run_wall_base` is the total
        # before a `continue_run`, to which the host's `done` elapsed adds.
        self._run_wall_t0: float | None = None
        self._run_wall_accum = 0.0
        self._run_wall_seg: float | None = None
        self._run_wall_base = 0.0
        # (wall time, step, time) at the first news of the run, for `run_time_left`
        self._run_first: tuple[float, int, float] | None = None
        self._run_phase_v: str | None = None
        self._run_phase: str | None = None
        self._run_serial = 0              # launches so far (runs + continues)
        self._stopping = False            # a stop was requested; label the finish
        # Latest run status (from the host's throttled status/done events), for
        # the table's step / progress rows.
        self._run_step = 0
        self._run_total = 0
        self._run_t = 0.0
        self._run_stop_time: float | None = None
        self._continuable = False
        # Compact solver post-mortem carried by the host's `error` event
        # (summary + culprit components); the full report is fetched on demand
        # via :meth:`diagnose`.  Reset when a new run starts.
        self._last_error: dict | None = None
        # Snapshot of the canvas model when the current run started / was paused;
        # resume/continue is only offered while this still matches.
        self._run_checkpoint: dict | None = None
        self._run_stale = False
        # Guards state transitions so a background build and a GUI-thread abort
        # don't interleave; `_gen` bumps on every abort/reset so a build that
        # finishes *after* it was aborted discards its (now-dead) result.
        self._lock = threading.RLock()
        self._gen = 0
        # What a worker thread is doing: "starting" (between the parts of an
        # operation), "building", "initialising" or None; `_op_done` is set
        # when the part is over, `_cancel` while the user wants it stopped.
        self._activity: str | None = None
        self._op_done = threading.Event()
        self._cancel = threading.Event()
        self._held = 0                    # operations open (`begin` / `end`)
        # (give up the start, it is over) of a host being started
        self._host_start: tuple | None = None
        self._teardown: list[threading.Thread] = []   # hosts / models being ended
        # Per-component modelling warnings raised by the host during build/run
        # (``{comp_id: [message, ...]}``), plus a monotonic version so a poller
        # can cheaply tell when the set changed.  Populated from host WARNING
        # log events (see :meth:`_forward_events`); read by the GUI to badge the
        # offending canvas nodes.
        self._warn_lock = threading.Lock()
        # Taking events off the queue and folding them into the run phase is
        # one operation: the live pump, the Simulate window and a launching
        # worker all drain, and an older "running" must not land after "done".
        self._event_lock = threading.RLock()
        self._component_warnings: dict[str, list[str]] = {}
        self._warnings_version = 0

    # --- warnings ---------------------------------------------------------- #
    def component_warnings(self) -> dict[str, list[str]]:
        """Snapshot of ``{comp_id: [message, ...]}`` for components that raised
        a modelling warning on the host."""
        with self._warn_lock:
            return {k: list(v) for k, v in self._component_warnings.items()}

    @property
    def warnings_version(self) -> int:
        """Bumped whenever :meth:`component_warnings` would change (add / clear)
        -- lets a poller detect updates without diffing the whole map."""
        with self._warn_lock:
            return self._warnings_version

    def clear_warnings(self):
        """Drop all accumulated component warnings (e.g. on a fresh build)."""
        with self._warn_lock:
            if self._component_warnings:
                self._component_warnings = {}
                self._warnings_version += 1

    def _record_warning(self, comp_id: str, message: str):
        with self._warn_lock:
            msgs = self._component_warnings.setdefault(comp_id, [])
            if message not in msgs:            # collapse identical repeats
                msgs.append(message)
                self._warnings_version += 1

    # --- state ------------------------------------------------------------- #
    @property
    def built(self) -> bool:
        """A model is instantiated and kept alive on the host."""
        return self._sysp is not None

    @property
    def sysp(self):
        return self._sysp

    @property
    def last_error(self) -> dict | None:
        """Compact info from the most recent run failure: ``{kind, message,
        diagnostic_summary, diagnostic_components, has_diagnostic}``.  ``None``
        until a run fails (cleared when a new run starts)."""
        return self._last_error

    def diagnose(self, top_k: int = 12, fresh: bool = False) -> dict | None:
        """Fetch the solver post-mortem from the host (blocking host call --
        run it off the GUI thread).  Returns ``None`` if no model is built."""
        if self._sysp is None:
            return None
        return self._sysp.diagnose(top_k=top_k, fresh=fresh)

    @property
    def run_phase(self) -> str | None:
        """Host phase of the streaming run on the current model, or ``None``."""
        return self._run_phase

    @property
    def run_serial(self) -> int:
        """Counts launches, so that a poller notices a run that started and
        finished between two of its looks at :attr:`run_phase`."""
        return self._run_serial

    @property
    def run_active(self) -> bool:
        """A streaming run is advancing or parked (i.e. controllable)."""
        return self._run_phase in ("running", "paused")

    @property
    def can_continue(self) -> bool:
        """The built model can integrate further without re-initialising."""
        return (self._continuable and not self._run_stale
                and self._run_checkpoint is not None
                and self._sysp is not None
                and self._run_phase in ("finished", "stopped"))

    def set_run_checkpoint(self, system: dict, inst_kw: dict):
        """Remember the model definition the current run belongs to."""
        self._run_checkpoint = {
            "structural": self._structural_signature(system, inst_kw),
            "params": self._pure_params(system),
        }
        self._run_stale = False

    def is_checkpoint_current(self, system: dict, inst_kw: dict) -> bool:
        if self._run_stale or self._run_checkpoint is None:
            return False
        if self._structural_signature(system, inst_kw) != self._run_checkpoint["structural"]:
            return False
        return self._pure_params(system) == self._run_checkpoint["params"]

    def can_steering_resume(self, system: dict, inst_kw: dict) -> bool:
        """True when pause/resume or continue is valid for this canvas state."""
        if not self.is_checkpoint_current(system, inst_kw):
            return False
        if self._run_phase == "paused":
            return True
        return self.can_continue

    def mark_model_stale(self):
        """The canvas model no longer matches the run checkpoint."""
        if self._run_checkpoint is None and not self._run_stale:
            return
        self._run_stale = True
        self._continuable = False
        self._run_checkpoint = None

    @property
    def run_step(self) -> int:
        """Latest solver step index of the current run (0 before/at start)."""
        return self._run_step

    @property
    def run_progress(self) -> float | None:
        """Run completion as a fraction 0..1, or ``None`` if it can't be
        estimated.  Uses the step count when the run is step-bounded, otherwise
        the sim time against the target ``stop_time``."""
        if self._run_total:
            return max(0.0, min(1.0, self._run_step / self._run_total))
        if self._run_stop_time and self._run_stop_time > 0:
            return max(0.0, min(1.0, self._run_t / self._run_stop_time))
        return None

    @property
    def _run_phase(self) -> str | None:
        return self._run_phase_v

    @_run_phase.setter
    def _run_phase(self, phase: str | None):
        """Set the run phase and open / close the wall-clock segment: only
        time spent in "running" counts as run wall time."""
        now = time.monotonic()
        if phase == "running":
            if self._run_wall_seg is None and self._run_wall_t0 is not None:
                self._run_wall_seg = now
        elif self._run_wall_seg is not None:
            self._run_wall_accum += now - self._run_wall_seg
            self._run_wall_seg = None
        self._run_phase_v = phase

    def _reset_run_wall(self):
        self._run_wall_t0 = None
        self._run_wall_accum = 0.0
        self._run_wall_seg = None
        self._run_wall_base = 0.0
        self._run_first = None

    @property
    def run_wall_time(self) -> float | None:
        """Wall-clock seconds the current run has spent advancing -- counting
        live while it runs, not while it is paused or after it ended (time in
        the settings, say).  ``None`` before any run."""
        if self._run_wall_t0 is None:
            return None
        seg = self._run_wall_seg
        return self._run_wall_accum + (time.monotonic() - seg if seg is not None else 0.0)

    @property
    def run_relative_time(self) -> float | None:
        """Simulated seconds per wall-clock second, over the whole run."""
        wall = self.run_wall_time
        return self._run_t / wall if wall and self._run_t > 0 else None

    @property
    def run_time_left(self) -> float | None:
        """Estimated wall-clock seconds until the run is done, or ``None`` while
        there is nothing to tell it from.  From the average speed since the first
        step, which can include compilation."""
        if self._run_total:
            which, now, end = 1, self._run_step, self._run_total
        elif self._run_stop_time:
            which, now, end = 2, self._run_t, self._run_stop_time
        else:
            return None
        if now >= end:
            return 0.0
        first, wall = self._run_first, self.run_wall_time
        if first is None or wall is None or now <= first[which]:
            return None
        return (end - now) * (wall - first[0]) / (now - first[which])

    # --- stopping what is under way ---------------------------------------- #
    @property
    def activity(self) -> str | None:
        """What a worker thread is doing with the host: ``"starting"``,
        ``"building"``, ``"initialising"``; None when nothing is prepared."""
        return self._activity

    def begin(self):
        """An operation of several calls (build, initialise, launch) begins;
        from here to :meth:`end`, :meth:`stop` ends all that is left of it.
        Call it before its worker thread starts."""
        with self._lock:
            if not self._held:
                self._cancel.clear()
                self._activity = "starting"
            self._held += 1

    def end(self):
        with self._lock:
            self._held = max(0, self._held - 1)
            if not self._held:
                self._activity = None
                self._cancel.clear()

    @contextlib.contextmanager
    def _doing(self, what: str):
        """One blocking part of an operation.  What fails after the user
        stopped it raises :class:`Cancelled`."""
        with self._lock:
            self._check_wanted()
            before, self._activity = self._activity, what
            self._op_done = done = threading.Event()
        try:
            yield
        except Cancelled:
            raise
        except Exception as exc:
            if self._cancel.is_set():
                raise Cancelled("stopped") from exc
            raise
        finally:
            done.set()
            with self._lock:
                if self._held:
                    self._activity = before
                else:
                    self._activity = None
                    self._cancel.clear()

    def _check_wanted(self, gen: int | None = None):
        if self._cancel.is_set() or gen is not None and gen != self._gen:
            raise Cancelled("stopped")

    def stop(self) -> str | None:
        """Stop whatever is under way: a build, an initialisation or a run.
        Does not wait for it.

        An initialisation and a run end at the next solver iteration and the
        model stays built (``"stopping"``).  A build cannot be left that way,
        so the host process is ended and the next build starts a new one
        (``"ended"``); the same for an initialisation that has not reacted
        after `STOP_GRACE_S`, and for anything on a second call.  None when
        there is nothing to stop."""
        with self._lock:
            act, done = self._activity, self._op_done
            if act is None and not self.run_active:
                return None
            again = self._stopping if act is None else self._cancel.is_set()
            if act is not None:
                self._cancel.set()
            if act == "building" or again:
                self.abort()
                return "ended"
            self._stopping = act is None
            sysp = self._sysp
        self._dispatch_run_cmd("stop")
        if act == "initialising":
            def watch():
                if not done.wait(STOP_GRACE_S) and self._sysp is sysp:
                    self.abort()
            threading.Thread(target=watch, name="hydrogen-stop-watch",
                             daemon=True).start()
        return "stopping"

    def _later(self, fn, *args):
        """Run ``fn`` in the background; the next build waits for it."""
        thread = threading.Thread(target=fn, args=args, daemon=True,
                                  name="hydrogen-teardown")
        with self._lock:
            self._teardown = [t for t in self._teardown if t.is_alive()] + [thread]
            thread.start()

    def _free(self, service, sysp):
        """Close a model on the host; a host that does not react is ended."""
        try:
            sysp.close(timeout=STOP_GRACE_S)
        except TimeoutError:
            service.terminate()
            with self._lock:
                if self._service is service:
                    self._service = None
        except Exception:
            pass                             # already gone

    # --- structural classification ----------------------------------------- #
    @staticmethod
    def _structural_signature(system: dict, inst_kw: dict) -> str:
        """A stable fingerprint of everything that, if changed, needs a rebuild:
        component types, media, structural parameter values, the wiring, and the
        instantiate options.  Pure parameter values are deliberately excluded."""
        comps = {}
        for cid, tmpl in system.get("components", {}).items():
            type_name = tmpl.get("type")
            sparams = structural_param_names(type_name)
            params = tmpl.get("params") or {}
            comps[cid] = {
                "type": type_name,
                "medium": tmpl.get("medium"),
                "structural": {k: params.get(k) for k in sorted(sparams)},
            }
        conns = sorted(
            (c.get("from"), c.get("to")) for c in system.get("connections", []))
        payload = {
            "components": comps,
            "connections": conns,
            "media": system.get("media", {}),
            "instantiate": inst_kw,
        }
        return json.dumps(payload, sort_keys=True, default=str)

    @staticmethod
    def _pure_params(system: dict) -> dict:
        """``{comp_id: {pure_param_name: value}}`` -- the live-updatable knobs."""
        out: dict = {}
        for cid, tmpl in system.get("components", {}).items():
            sparams = structural_param_names(tmpl.get("type"))
            params = tmpl.get("params") or {}
            out[cid] = {k: v for k, v in params.items() if k not in sparams}
        return out

    def _changed_pure_params(self, system: dict) -> dict:
        """``{f"{comp_id}.{name}": value}`` for pure params that differ from the
        values the live model was built / last synced with."""
        new = self._pure_params(system)
        changed: dict = {}
        for cid, params in new.items():
            old = self._params.get(cid, {})
            for name, val in params.items():
                if old.get(name) != val:
                    changed[f"{cid}.{name}"] = val
        return changed

    # --- build / reuse ----------------------------------------------------- #
    def ensure_built(self, system: dict, inst_kw: dict, log: LogFn) -> str:
        """Make the live model match ``system``.

        Returns ``"built"`` if it (re)instantiated, or ``"reused"`` if it kept
        the existing model (pushing any changed pure parameters live).
        """
        sig = self._structural_signature(system, inst_kw)
        if self._sysp is None:
            self._build(system, inst_kw, sig, log)
            return "built"
        if self._run_stale:
            log("model changed since last run — re-instantiating model.",
                "status")
            self._build(system, inst_kw, sig, log)
            return "built"
        if sig != self._sig:
            log("structure changed — re-instantiating model.", "status")
            self._build(system, inst_kw, sig, log)
            return "built"

        changed = self._changed_pure_params(system)
        if not changed:
            log("no changes — reusing the live model.", "status")
            return "reused"
        if self._try_set_params(changed, log):
            self._params = self._pure_params(system)
            return "reused"
        log("a changed parameter isn't live-settable — re-instantiating.",
            "status")
        self._build(system, inst_kw, sig, log)
        return "built"

    def force_build(self, system: dict, inst_kw: dict, log: LogFn) -> str:
        """Unconditionally (re)instantiate the model, even if its structure is
        unchanged.

        Bypasses the reuse / live-parameter path :meth:`ensure_built` takes --
        use it to force a fresh compile (e.g. to pick up an external change the
        structural signature can't see).
        """
        sig = self._structural_signature(system, inst_kw)
        log("forced rebuild — re-instantiating model.", "status")
        self._build(system, inst_kw, sig, log)
        return "rebuilt"

    def initialise(self, init_kw: dict, log: LogFn) -> str:
        """Re-solve the built model to a Newton-consistent state at t=0, without
        launching a run.

        Use it to force a fresh initialise (e.g. after a live parameter change)
        so the next run starts from a clean t=0 state.
        """
        if self._sysp is None:
            raise RuntimeError("no model has been built")
        with self._doing("initialising"):
            self._initialise(init_kw, log)
        # State is back at t=0 and no run is in flight anymore.
        self._run_phase = None
        self._run_step = 0
        self._run_t = 0.0
        log("model initialised to t=0.", "status")
        return "initialised"

    def _try_set_params(self, changed: dict, log: LogFn) -> bool:
        """Push changed pure params onto the live model. Only numeric values are
        live-settable (the host writes them straight into the solver buffer); a
        non-numeric or unmatched change returns ``False`` to request a rebuild."""
        numeric: dict = {}
        for name, val in changed.items():
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                log(f"  {name} = {val!r} is not a live-settable number.",
                    "status")
                return False
            numeric[name] = float(val)
        try:
            applied = self._sysp.set_params(numeric)
        except Exception as exc:  # unknown name etc. -> fall back to rebuild
            log(f"  live update failed: {type(exc).__name__}: {exc}", "warning")
            return False
        self._drain(log)
        log(f"  updated {len(applied)} parameter(s) live: {applied}", "status")
        return True

    def _build(self, system: dict, inst_kw: dict, sig: str, log: LogFn):
        # A (re)build produces a fresh set of warnings; drop the previous
        # model's so stale badges don't linger on the canvas.
        self.clear_warnings()
        # The lock guards only the bookkeeping, never a host call: `abort` (and
        # the GUI's log poller) need it while this thread waits for the host.
        with self._doing("building"):
            with self._lock:
                gen, service = self._gen, self._service
                old, self._sysp = self._sysp, None
            if old is not None:
                self._free(service, old)
            for thread in list(self._teardown):
                while thread.is_alive():     # (a model that still runs, say)
                    thread.join(0.1)
                    self._check_wanted(gen)
            service = self._ensure_service(log, self._workers_for(system), gen)
            sysp = service.load_json(json.dumps(system))
            # Publish the in-flight proxy so the UI's log pump can stream the
            # host's `instantiate` diagnostics live while we block below.
            with self._lock:
                self._check_wanted(gen)
                self._inflight = sysp
            try:
                log(f"instantiating model with {inst_kw} … (compiling DAE)", "status")
                host_kw = dict(inst_kw)
                host_kw["threads"] = self._threads
                sysp.instantiate(**host_kw)
                # Commit only if we weren't aborted/reset while compiling;
                # otherwise the host is gone and this proxy is dead.
                with self._lock:
                    self._check_wanted(gen)
                    self._sysp = sysp
                    self._sig = sig
                    self._inst_kw = dict(inst_kw)
                    self._params = self._pure_params(system)
            finally:
                with self._lock:
                    if self._inflight is sysp:
                        self._inflight = None
        self._drain(log)
        log("model built and kept alive on the host.", "status")

    def _workers_for(self, system: dict) -> int:
        """Host ranks for ``system``: the MPI setting for a model with FEM
        blocks, 1 otherwise (a 1-D model runs in one process, with threads)."""
        if self._host_workers <= 1:
            return 1
        return self._host_workers if has_external_blocks(system) else 1

    def _ensure_service(self, log: LogFn, n: int, gen: int):
        """A running host with ``n`` ranks (a host with another rank count is
        stopped first); there is no live model.  Blocks."""
        with self._lock:
            self._check_wanted(gen)
            service = self._service
            if service is not None and self._service_workers != n:
                self._service = None
        if service is not None:
            if self._service_workers == n:
                return service
            service.shutdown()
        if n == 1 and self._host_workers > 1:
            log("model without FEM blocks: one process (MPI ranks apply to FEM "
                "models only; threads speed up 1-D models)", "status")
        log("starting hydrogen host …" if n == 1
            else f"starting MPI hydrogen host ({n} ranks) …", "status")
        with self._lock:
            self._check_wanted(gen)
            give_up, over = self._host_start = (threading.Event(), threading.Event())
        try:
            service = hd.start_host(workers=n, cancel=give_up)
            with self._lock:
                wanted = gen == self._gen and not self._cancel.is_set()
                if wanted:
                    self._service, self._service_workers = service, n
            if not wanted:
                service.terminate()
                raise Cancelled("stopped")
            return service
        finally:
            over.set()
            self._host_start = None

    # --- host type ---------------------------------------------------------- #
    @property
    def host_workers(self) -> int:
        return self._host_workers

    @property
    def threads(self):
        return self._threads

    def set_host_config(self, workers: int, threads=None) -> bool:
        """Change the host type.  A different rank count stops the running host
        (its model and any run with it); the next build starts the new one.  A
        different thread count (``None``: keep) only forces the next build to
        re-instantiate.  Returns True when anything changed."""
        workers = max(1, int(workers))
        changed = False
        if workers != self._host_workers:
            self._host_workers = workers
            self.shutdown(wait=False)
            changed = True
        if threads is not None and threads != self._threads:
            self._threads = threads
            with self._lock:
                self._sig = None             # applied by the next instantiate
            changed = True
        return changed

    # --- run --------------------------------------------------------------- #
    def start_run(self, init_kw: dict, run_kw: dict, log: LogFn):
        """Initialise to t=0 and launch a *streaming* run, returning as soon as
        the host acknowledges.

        The run then advances asynchronously on the host: it keeps going even if
        every UI window is closed, and is steerable via :meth:`pause_run` /
        :meth:`resume_run` / :meth:`stop_run`.  Progress + completion are
        surfaced through the host's status/done events (drained by
        :meth:`poll_logs`, which also refreshes :attr:`run_phase`).  Live values
        flow over the separate variable stream, unchanged.
        """
        if self._sysp is None:
            raise RuntimeError("no model has been built")
        with self._doing("initialising"):
            sysp = self._initialise(init_kw, log)
            return self._launch(sysp, run_kw, log)

    def _initialise(self, init_kw: dict, log: LogFn):
        """Initialise the model on the host; its proxy."""
        with self._lock:
            sysp, gen = self._sysp, self._gen
        log(f"initialising with {init_kw} …", "status")
        try:
            self._check_wanted()
            sysp.initialise(**init_kw)
            self._check_wanted(gen)
        except Exception:
            if self._cancel.is_set() and gen == self._gen:
                self._launch_failed()       # built, but with no state to go on from
            raise
        finally:
            self._drain(log)
        return sysp

    def _launch(self, sysp, run_kw: dict, log: LogFn):
        # Force streaming so run() returns after the host ack instead of
        # blocking to completion; throttle status progress events (the live data
        # arrives over vars_stream, so status is only needed for phase/progress).
        stream_kw = dict(run_kw)
        stream_kw["stream"] = True
        stream_kw.setdefault("status_interval", STATUS_INTERVAL_S)
        self._stopping = False
        self._reset_run_wall()
        self._run_wall_t0 = time.monotonic()
        self._run_phase = "running"
        self._run_serial += 1
        self._last_error = None
        # Reset run-status tracking so step/progress restart for this run.
        self._run_step = 0
        self._run_t = 0.0
        self._run_total = int(run_kw.get("steps") or 0)
        st = run_kw.get("stop_time")
        self._run_stop_time = float(st) if st is not None else None
        log(f"starting run with {run_kw} … (streaming; keeps running in the "
            f"background)", "status")
        try:
            ack = sysp.run(**stream_kw)
        except Exception:
            self._launch_failed()           # nothing runs: no event will come
            raise
        if self._cancel.is_set():           # stopped just before it was launched
            self._stopping = True
            sysp.stop()
        self._drain(log)
        return ack

    def _launch_failed(self):
        self._run_phase = "stopped"
        self._continuable = False

    def _dispatch_run_cmd(self, name: str):
        """Send a run-control command (``pause`` / ``resume`` / ``stop``) off the
        GUI thread.

        The host may honour it only at the next step boundary and reply then, so
        the call can block; running it on a throwaway daemon thread keeps the
        UI responsive.  The resulting phase change comes back via events.
        """
        sysp = self._sysp
        if sysp is None:
            return

        def go():
            try:
                getattr(sysp, name)()
            except Exception:
                pass

        threading.Thread(target=go, name=f"hydrogen-run-{name}",
                         daemon=True).start()

    def pause_run(self):
        if self.run_active:
            self._dispatch_run_cmd("pause")

    def resume_run(self):
        if self._run_phase == "paused" and not self._run_stale:
            self._dispatch_run_cmd("resume")

    def stop_and_drain(self, log: LogFn):
        """Cooperatively stop a running/paused stream and wait for confirmation."""
        sysp = self._sysp
        if sysp is None or not self.run_active:
            return
        self._stopping = True
        try:
            sysp.stop()
        except Exception:
            pass
        deadline = time.monotonic() + STOP_GRACE_S
        while self._sysp is sysp:
            self._drain(log)
            if not self.run_active:
                break
            self._check_wanted()
            if time.monotonic() > deadline:
                log("the run does not react — ending the host process.", "warning")
                self._end_host(cancel=False)
                break
            time.sleep(0.05)
        self._stopping = False

    def continue_run(self, *, status_interval: float | None = None):
        """Continue integrating from the current model time (no re-init).
        The run's wall time carries on from where it stopped."""
        sysp = self._sysp
        if sysp is None or not self.can_continue or self._run_stale:
            return
        if status_interval is None:
            status_interval = STATUS_INTERVAL_S
        self._stopping = False
        if self._run_wall_t0 is None:
            self._run_wall_t0 = time.monotonic()
        self._run_wall_base = self.run_wall_time or 0.0
        self._run_phase = "running"
        self._run_serial += 1
        self._continuable = False

        def go():
            try:
                sysp.continue_run(stream=True, status_interval=status_interval)
            except Exception as exc:
                self._launch_failed()
                self._last_error = {"kind": type(exc).__name__, "message": str(exc)}

        threading.Thread(target=go, name="hydrogen-run-continue",
                         daemon=True).start()

    def push_run_config(self, config: dict, log: LogFn | None = None):
        """Push live simulate knobs to the host (pause / finished / stopped).
        Blocks until the host answers."""
        sysp = self._sysp
        if sysp is None or not config:
            return
        try:
            applied = sysp.update_run_config(**config)
        except Exception as exc:
            if log is not None:
                log(f"update_run_config failed: {type(exc).__name__}: {exc}",
                    "error")
            return
        if "continuable" in applied:
            self._continuable = bool(applied["continuable"])
        if applied.get("stop_time") is not None:
            self._run_stop_time = float(applied["stop_time"])
        if log is not None:
            bits = []
            if "stop_time" in applied:
                bits.append(f"stop_time={applied['stop_time']}")
            rc = applied.get("run_control") or {}
            if "dt_max" in rc:
                bits.append(f"dt_max={rc['dt_max']}")
            if bits:
                log("Live run config: " + ", ".join(bits), "status")

    # --- teardown ---------------------------------------------------------- #
    def _forget(self, cancel=True):
        """Forget the model and any run, and cancel what is under way;
        ``(service, model)`` as they were."""
        with self._lock:
            self._gen += 1            # invalidate any in-flight build's commit
            if cancel and self._activity is not None:
                self._cancel.set()
            sysp, self._sysp = self._sysp, None
            self._inflight = None
            self._sig = None
            self._params = {}
            self._inst_kw = None
            self._run_phase = None
            self._stopping = False
            self._run_step = 0
            self._run_total = 0
            self._run_t = 0.0
            self._run_stop_time = None
            self._reset_run_wall()
            self._continuable = False
            self._run_checkpoint = None
            self._run_stale = False
            service = self._service
        self.clear_warnings()
        return service, sysp

    def reset(self):
        """Drop the built model (e.g. on new/open project) but keep the host up
        so the next build doesn't pay the host start-up cost again.  The host
        frees the model in the background; a build is aborted."""
        if self._activity == "building":
            self.abort()
            return
        service, sysp = self._forget()
        if sysp is not None:
            self._later(self._free, service, sysp)

    def shutdown(self, wait=True, timeout=3.0):
        """Close the model and stop the host process; one that does not end by
        itself within ``timeout`` is ended.  ``wait=False``: in the background."""
        busy, start = self._activity == "building", self._host_start
        service, _sysp = self._forget()
        with self._lock:
            self._service = None
        if start is not None:
            start[0].set()
        if service is not None:
            if busy:
                self._later(service.terminate)
            else:
                self._later(service.shutdown, timeout)
        if wait:
            if start is not None:
                start[1].wait(timeout)
            for thread in list(self._teardown):
                thread.join(3.0 * timeout)

    def abort(self):
        """End the host process, whatever it is doing, without waiting.

        Any blocked client call then fails (:class:`Cancelled` in a build, an
        initialisation or a launch), and the next build starts a fresh host.
        """
        with self._lock:
            start = self._host_start
            self._end_host()
        if start is not None:
            start[0].set()

    def _end_host(self, cancel=True):
        with self._lock:
            service, _sysp = self._forget(cancel)
            self._service = None
        if service is not None:
            self._later(service.terminate)

    # --- events ------------------------------------------------------------ #
    def _forward_events(self, sysp, log: LogFn):
        """Drain a proxy's queued host events to the log sink, tagged by level,
        and fold streaming-run ``status`` / ``done`` events into
        :attr:`run_phase` as a side effect (so the phase stays fresh no matter
        which poller drains the queue)."""
        with self._event_lock:
            for ev in sysp.poll_events():
                etype = ev.get("type")
                if etype == "log":
                    message = ev.get("message", "")
                    level = ev.get("level") or ""
                    is_warning = ("warn" in level.lower()
                                  or "warning" in message.lower())
                    if is_warning:
                        comp = ev.get("component")
                        where = ev.get("where")
                        full = message + (f" ({where})" if where else "")
                        tag = f" [{comp}]" if comp else ""
                        log(f"  [warning{tag}] {full}", "warning")
                        if comp:
                            self._record_warning(comp, full)
                    else:
                        log(f"  [host] {message}", "host")
                elif etype == "error":
                    log(f"  [host error] {ev.get('kind')}: {ev.get('message')}",
                        "error")
                    self._run_phase = "error"
                    self._last_error = {
                        "kind": ev.get("kind"),
                        "message": ev.get("message"),
                        "diagnostic_summary": ev.get("diagnostic_summary"),
                        "diagnostic_components": ev.get("diagnostic_components"),
                        "has_diagnostic": bool(ev.get("has_diagnostic")),
                    }
                    summary = ev.get("diagnostic_summary")
                    if summary:
                        log(f"  [diagnosis] {summary}", "error")
                        log("  [diagnosis] Open Diagnostics (or the toolbar "
                            "'Diagnose' button) for the full Jacobian post-mortem.",
                            "host")
                elif etype == "status":
                    phase = ev.get("phase")
                    if phase:
                        self._run_phase = phase
                    if "continuable" in ev:
                        self._continuable = bool(ev["continuable"])
                    if ev.get("stop_time") is not None:
                        self._run_stop_time = float(ev["stop_time"])
                    self._capture_run_stats(ev)
                elif etype == "done":
                    self._capture_run_stats(ev)
                    # Prefer the phase the host reports; fall back to inferring a
                    # user-requested stop vs. a natural finish.
                    phase = ev.get("phase") or (
                        "stopped" if self._stopping else "finished")
                    self._run_phase = phase
                    if "continuable" in ev:
                        self._continuable = bool(ev["continuable"])
                    if ev.get("stop_time") is not None:
                        self._run_stop_time = float(ev["stop_time"])
                    self._stopping = False
                    self._log_run_summary(ev, phase, log)
                elif etype == "closed":         # the host is gone: no "done" follows
                    if self.run_active:
                        self._run_phase = "error"
                        self._continuable = False
                        self._last_error = {"kind": "HostConnectionError",
                                            "message": "the host process ended"}
                        log("  [host error] the host process ended during the run",
                            "error")

    def _capture_run_stats(self, ev: dict):
        """Fold a host status/done event's step / total / time into the tracked
        run status (drives the table's step + progress rows)."""
        step = ev.get("step")
        if isinstance(step, int):
            self._run_step = step
        total = ev.get("total")
        if isinstance(total, int) and total:
            self._run_total = total
        t = ev.get("t")
        if isinstance(t, (int, float)):
            self._run_t = float(t)
        # only on `done`: the host's running time of this run / continuation
        # (pauses excluded) -- the exact total, replacing the local clock
        elapsed = ev.get("elapsed")
        if isinstance(elapsed, (int, float)) and self._run_wall_t0 is not None:
            self._run_wall_seg = None
            self._run_wall_accum = self._run_wall_base + float(elapsed)
        if self._run_first is None and self._run_step and self._run_wall_t0 is not None:
            self._run_first = (self.run_wall_time, self._run_step, self._run_t)

    def _log_run_summary(self, ev: dict, phase: str, log: LogFn):
        """Emit an end-of-run summary block (steps, sim/wall time, last solve)
        from the host's ``done`` event fields (all optional for old hosts)."""
        steps = ev.get("step")
        detail: list[str] = []
        if steps is not None:
            total = ev.get("total") or 0
            detail.append(f"  steps taken : {steps}"
                          + (f" / {total}" if total else ""))
        t_final = ev.get("t")
        if isinstance(t_final, (int, float)):
            detail.append(f"  sim time    : {t_final:.6g} s")
        elapsed = ev.get("elapsed")
        if isinstance(elapsed, (int, float)):
            rate = (f", {steps / elapsed:.1f} steps/s"
                    if steps and elapsed > 0 else "")
            detail.append(f"  wall time   : {elapsed:.3g} s{rate}")
        iters = ev.get("last_iters")
        resid = ev.get("last_residual")
        bits = []
        if iters:
            bits.append(f"{iters} Newton iters")
        if isinstance(resid, float) and resid == resid:   # not NaN
            bits.append(f"residual {resid:.2e}")
        if bits:
            detail.append("  last solve  : " + ", ".join(bits))

        if detail:
            log(f"\nrun {phase} — summary:", "status")
            for line in detail:
                log(line, "status")
        else:
            log(f"\nrun {phase}.", "status")

    def _drain(self, log: LogFn):
        """Forward queued host events for the committed model (if any)."""
        if self._sysp is None:
            return
        self._forward_events(self._sysp, log)

    def poll_logs(self, log: LogFn):
        """Stream any host events queued so far for the active model -- the one
        being built *or* the committed one.

        Safe (and intended) to call repeatedly from the GUI thread while a
        worker thread is blocked in a host call: the host emits its ``print``
        diagnostics line-by-line over the wire, so polling here surfaces
        ``instantiate`` / ``run`` progress *as it happens* instead of in one
        burst when the blocking call finally returns.
        """
        with self._lock:
            sysp = self._sysp or self._inflight
        if sysp is None:
            return
        try:
            self._forward_events(sysp, log)
        except Exception:
            # A teardown (abort) can close the proxy mid-poll; ignore.
            pass
