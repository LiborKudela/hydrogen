"""Events whose time the solution decides, and the restart after any event.

A component with logic (a switch, a timer, a sampled controller) keeps its
mode in `DiscreteParameter`s.  Equations read a mode like any parameter, so
it is constant during a step and Newton never meets a switch.  Modes are
plain floats in the solver's value vector (0.0 / 1.0 for off / on); they are
only written here, between steps, by exact comparisons.

Hooks of `Model` (``read(variable)`` gives a solved value, ``read.time`` the
time)::

    event_guards(read)   numbers that become > 0 when the mode has to change
                         (always the same number of them)
    event_next(t)        the next time known by itself (a timer), or None
    event_update(read)   called at an event: set the modes, start timers
    event_reset()        back to the start (`initialise`)

`Model.iter_run` ends a step where a guard becomes positive or a timer is
due, calls ``event_update`` of all logic until no mode changes any more (one
switch may trigger the next at the same instant), solves for what jumps, and
starts again with a step from `first_step`.
"""
import math

import numpy as np

#: Passes at one instant before the logic counts as circular.
MAX_PASSES = 50
#: This many switches in a row, each closer than `CHATTER_TIME` [s] to the
#: one before, stop the run.
MAX_CHATTER, CHATTER_TIME = 200, 1e-3
#: An instant is searched to this fraction of the step it lies in...
LOCATE_TOL = 1e-4
#: ...in at most this many attempts.
MAX_LOCATE = 8


class _Read:
    """Solved values at one instant."""

    def __init__(self, logic, time):
        self.time = float(time)
        self._logic = logic
        self._row = logic._row()

    def __call__(self, variable):
        pos = self._logic._pos.get(id(variable))
        if pos is None:                  # asked for the first time
            pos = self._logic._watch(variable)
        if pos >= len(self._row):
            self._row = self._logic._row()
        return float(self._row[pos])


class EventLogic:
    """The logic of one run of ``model``: what to watch and when."""

    def __init__(self, model, parts, eps):
        from .model import DiscreteParameter
        self.model, self.parts = model, parts
        self.modes = [c for p in parts for c in p.components.values()
                      if isinstance(c, DiscreteParameter)]
        self._index = None           # id(variable) -> raw column
        self._pos, self._cols = {}, np.zeros(0, dtype=np.int64)   # those read
        self._blocks = getattr(model, "_ext_blocks_list", ())
        #: shortest step towards an instant (a shorter one of a FEM block is
        #: dominated by round-off)
        self.shortest = 1e-3 if self._blocks else eps
        self.armed = None            # guards that were not positive yet
        self.start = None            # (t, guards) where the step begins
        self.before = None           # the same of the step before
        self._last, self._chatter = -math.inf, 0

    # --- values ------------------------------------------------------------
    def _watch(self, variable):
        if self._index is None:
            self._index = {id(v): i for i, v in enumerate(self.model.raw_vars_references)}
        pos = self._pos[id(variable)] = self._cols.size
        self._cols = np.append(self._cols, self._index[id(variable)])
        return pos

    def _row(self):
        """The watched variables in the model's present state."""
        m = self.model
        if not self._cols.size:
            return np.zeros(0)
        if not self._blocks:
            slots = m._record_slots()
            return m._raw_columns(slots, [m.values[slots]], self._cols)[0]
        row = m._raw_from_values(m.values)[self._cols]
        comm = self._blocks[0].comm
        # every rank has to decide the same
        return comm.bcast(row, root=0) if comm.size > 1 else row

    def read(self):
        return _Read(self, self.model.get_t_value())

    def guards(self, read):
        return np.array([float(g) for p in self.parts for g in p.event_guards(read)])

    def next_time(self, t):
        """The next time known by itself (inf: none)."""
        due = [p.event_next(t) for p in self.parts]
        return min((float(d) for d in due if d is not None), default=math.inf)

    # --- before and after a step --------------------------------------------
    def pending(self, guard):
        """Is there anything to do where the model stands now?"""
        read = self.read()
        g = self.guards(read)
        first = self.armed is None
        fired = first or bool(np.any(self.armed & (g > 0.0)))
        self.armed = (g <= 0.0) if first else self.armed | (g <= 0.0)
        self.before, self.start = self.start, (read.time, g)
        self._by_guard = fired and not first
        return fired or self.next_time(read.time) <= read.time + guard

    def restarted(self):
        """The step before does not belong to the present modes."""
        self.start = self.before = None

    def crossing(self):
        """``(t, tolerance)`` where the step just solved first makes an armed
        guard positive; None if it does not."""
        m, (t0, g0) = self.model, self.start
        end = self.read()
        t1 = end.time
        # (fields have no values at the inner nodes: the step before helps)
        inner = [] if len(self._blocks) else list(m._stage_nodes or ())
        pts = [(t0, g0)]
        if len(self._blocks) and self.before is not None and self.before[0] < t0:
            pts.insert(0, self.before)
        if inner:
            saved = m.values.copy()
            try:
                for t, x in inner:
                    m.values[:m.n_v] = x[:m.n_v]
                    m.set_t(t)
                    pts.append((float(t), self.guards(_Read(self, t))))
            finally:
                m.values[:] = saved
                m._refresh_inputs()
                m.values[:] = saved
        pts.append((t1, self.guards(end)))
        tol = max(self.shortest, LOCATE_TOL * (t1 - t0))
        best = None
        for k in np.flatnonzero(self.armed):
            up = next((i for i, (t, g) in enumerate(pts) if t > t0 and g[k] > 0.0), None)
            if up is not None:
                t = _first_root([p[0] for p in pts], [p[1][k] for p in pts], up)
                best = t if best is None else min(best, t)
        return None if best is None else (max(best, t0), tol)

    # --- at an event -------------------------------------------------------
    def settle(self, solve):
        """Let the modes follow the solution until none changes; ``solve()``
        finds what jumps with the new ones.  Were any changed?"""
        changed = False
        for _ in range(MAX_PASSES):
            old = [c.value for c in self.modes]
            read = self.read()
            for p in self.parts:
                p.event_update(read)
            moved = [c for c, v in zip(self.modes, old) if c.value != v]
            if not moved:
                break
            changed = True
            solve()
        else:
            raise RuntimeError(
                f"the logic does not settle at t = {read.time:g} s: "
                f"{_names(moved)} keep(s) changing.  Does an output act on its "
                "own input without delay?")
        if changed and self._by_guard:
            near = read.time - self._last < CHATTER_TIME
            self._chatter = self._chatter + 1 if near else 0
            self._last = read.time
            if self._chatter > MAX_CHATTER:
                raise RuntimeError(
                    f"{MAX_CHATTER} switches within moments at t = {read.time:g} s "
                    f"({_names(self.modes)}).  Give the comparison a gap, or a delay.")
        g = self.guards(self.read())
        self.armed = g <= 0.0
        return changed


def _names(params):
    return ", ".join(sorted({str(getattr(p, "full_name", None) or getattr(p, "name", p))
                             for p in params})[:5])


def _first_root(ts, gs, up):
    """Where the polynomial through the points ``(ts, gs)`` crosses zero
    between point ``up - 1`` (not positive) and ``up`` (positive)."""
    def p(t):
        out = 0.0
        for i, (a, g) in enumerate(zip(ts, gs)):
            w = g
            for j, b in enumerate(ts):
                if j != i:
                    w *= (t - b) / (a - b)
            out += w
        return out
    lo, hi = ts[up - 1], ts[up]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if not lo < mid < hi:
            break
        if p(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    return hi


#: Newton iterations the look ahead in `first_step` is worth: when it needs
#: more, the step has to be shorter anyway.
PROBE_ITER = 10
#: Order of the error estimate per strategy (`first_step`).
_ORDER = {"kencarp4": 3, "tr_bdf2": 2, "richardson": 2}


def first_step(model, limit, strategy, params, newton):
    """Length of the first step after an event, at most ``limit``, from how
    fast the model starts to change (Hairer & Wanner I, II.4): the slopes
    now, and those a short way along them.  The model must hold the solution
    right after the event, rates included (`Model._solve_rates`)."""
    from . import kencarp
    from .model import _adaptive_scale
    tol = float(params.get("tol_local", 1e-3))
    states = model._get_diff_state_indices()
    blocks = getattr(model, "_ext_blocks_list", ())
    f0 = kencarp._raw_slopes(model, states) if states.size else np.zeros(0)
    if f0 is None:
        return 0.01 * limit
    if strategy == "kencarp4":           # it need not measure them again
        h = kencarp._history(model, model.get_t_value(), model.values[:model.n_v])
        h.f, h.f_step = [f0] + [b._ext_rk_start()[1] for b in blocks], 0.0
    atols = model._get_var_atols(params.get("atol", 1e-8))[states]
    x = model.values[states].copy()
    scale = _adaptive_scale(x, x, atols)

    def size(v):
        return kencarp._largest(v / scale)
    fields = [b._ext_rk_start() for b in blocks]
    d1 = max([size(f0)] + [float(b._ext_rk_error(xb, fb))
                           for b, (xb, fb) in zip(blocks, fields)])
    if not np.isfinite(d1):
        return 1e-3 * limit
    # 1 % of the state's size, and not far on the way to the limit: signals
    # that only begin to move have no slope yet
    h0 = min(0.01 * limit, 0.01 / d1 if d1 > 0.0 else math.inf)
    if states.size:
        snap = model._snapshot_state()
        probe = dict(newton, max_iter=min(newton["max_iter"], PROBE_ITER))
        ok = model._solve_rates(snap["t"] + h0, states=x + h0 * f0, **probe)
        f1 = kencarp._raw_slopes(model, states) if ok else None
        model._restore_state(snap)
        model._drop_kept_lu()
        if f1 is None:
            return 0.1 * h0
        d2 = size(f1 - f0) / h0
    else:
        d2 = 0.0
    steep = max(d1, d2) / tol
    h1 = (0.01 / steep) ** (1.0 / (_ORDER.get(strategy, 1) + 1)) if steep > 0.0 else math.inf
    return min(limit, 100.0 * h0, h1)
