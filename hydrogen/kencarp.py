"""KenCarp4: fourth-order, L-stable, stiffly accurate time stepping.

The implicit part of ARK4(3)6L[2]SA (Kennedy & Carpenter, Appl. Numer. Math.
44, 2003): an explicit first stage (the slope the previous step ended with)
and five implicit stages that share the diagonal coefficient 1/4, with an
embedded third-order result for the error estimate.  Strategy ``"kencarp4"``
of `Model.run`.

Two things make a step cheap:

* Every stage is written on the generalised closure of
  `DifferentialVariable`, ``x = X + 1/4 dt der`` with the known part ``X`` in
  the state's ``prev`` slot.  All stages then have the same iteration matrix,
  so a step builds and factors one Jacobian.
* Newton stops where its error no longer matters next to the time-step error
  (`KAPPA` x ``tol_local``; Hairer & Wanner II, IV.8) instead of at a fixed
  tight tolerance.  The start values are extrapolated from the solved states
  nearest in time, which leaves one or two iterations per stage.

A stage this short iteration cannot settle (it diverges, meets a variable
bound, leaves the medium's domain) is solved by `Model.custom_solve` with the
run's ``tol``; ``model.kencarp_stats`` counts those ``fallbacks``.

FEM blocks take part with all their fields: each keeps its own stage slopes
(`FEMModel._ext_rk_*`), and its fields enter the error estimate.
"""
from fractions import Fraction as _F

import numpy as np

from . import parallel as _parallel
from .numerics import step_kernel

GAMMA = 0.25

#: Rows of the Butcher matrix (stages 2-6, without the diagonal); the last
#: row is also the result's weights (stiffly accurate).
A = [[float(a) for a in row] for row in (
    (_F(1, 4),),
    (_F(8611, 62500), _F(-1743, 31250)),
    (_F(5012029, 34652500), _F(-654441, 2922500), _F(174375, 388108)),
    (_F(15267082809, 155376265600), _F(-71443401, 120774400),
     _F(730878875, 902184768), _F(2285395, 8070912)),
    (_F(82889, 524892), _F(0), _F(15625, 83664), _F(69875, 102672),
     _F(-2260, 8211)),
)]
#: Stage times (fraction of dt) of stages 2-6.
C = [sum(row) + GAMMA for row in A]
#: Weights of the embedded third-order result.
B_HAT = [float(b) for b in (
    _F(4586570599, 29645900160), _F(0), _F(178811875, 945068544),
    _F(814220225, 1159782912), _F(-3700637, 11593932), _F(61727, 225920))]
#: Error estimate = dt * sum(E_i * slope_i).
E = [b - bh for b, bh in zip(A[-1] + [GAMMA], B_HAT)]

#: A stage's remaining Newton error, as a fraction of ``tol_local``.
KAPPA = 0.05
#: Slower contraction than this rebuilds the Jacobian within the step.
THETA_REFRESH = 0.2
#: Iterations before a stage is handed to the full Newton solve.
MAX_ITER = 5
#: iterations of the damped Newton that a stage falls back to: after so many a
#: shorter step is cheaper than going on (far from a solution it can wander for
#: all of `max_iter`)
MAX_FALLBACK_ITER = 25
#: Length of the Euler step that gives the first slope, as a fraction of dt.
SLOPE_STEP = 1e-4
#: Start values: polynomial through at most this many solved states.
N_POINTS = 4


class _History:
    """What one accepted step hands to the next: the accepted states
    (``pts``: (t, unknowns)), the slope ``f`` of the differential states at
    the last one, and the contraction rate ``theta`` last measured."""

    def __init__(self, params):
        self.params = params
        self.pts = []
        self.f = None             # [1-D states, then one vector per FEM block]
        self.f_step = 0.0         # length of the Euler step `f` came from
        self.theta = None


def _history(model, t, x):
    """The model's `_History` if it leads to state ``x`` at ``t`` under the
    current parameters, else a new one (start, event, edited state)."""
    from .model import _constant_params
    h = model._kencarp
    p = _constant_params(model)
    if (h is None or not h.pts or h.pts[-1][0] != t
            or not np.array_equal(h.params, p) or not np.array_equal(h.pts[-1][1][:x.size], x)):
        h = model._kencarp = _History(p)
        h.pts = [(t, _with_fields(model, x))]
    return h


def _blocks(model):
    """The model's external (FEM) blocks."""
    return getattr(model, "_ext_blocks_list", ())


def _with_fields(model, x):
    """The unknowns ``x`` followed by the field values of the FEM blocks."""
    blocks = _blocks(model)
    if not blocks:
        return x
    return np.concatenate([x] + [b._ext_rk_fields() for b in blocks])


def _raw_slopes(model, states):
    """Slopes of the differential ``states`` from the model's derivative
    variables (eliminated ones are reconstructed); None if one is missing."""
    from .model import DifferentialVariable, Model
    cached = model.__dict__.get("_kencarp_der_slots")
    if cached is None or cached[0] is not states:
        raw = {id(v): i for i, v in enumerate(model.raw_vars_references)}
        active = {id(v): i for i, v in enumerate(model.active_vars_references)}
        found = {}

        def walk(node):
            if isinstance(node, DifferentialVariable) and id(node) in active:
                found[active[id(node)]] = raw.get(id(node.der_variable))
            if isinstance(node, Model):
                for child in node.components.values():
                    walk(child)
        walk(model)
        cached = model._kencarp_der_slots = (states, [found.get(int(s)) for s in states])
    if None in cached[1]:
        return None
    f = model._raw_from_values(model.values)[np.asarray(cached[1], dtype=int)]
    return f if np.all(np.isfinite(f)) else None


def _restart(model, hist, states, newton):
    """Start (again) a model with FEM blocks: `Model._solve_rates` moves the
    fields to the boundary values that hold from now on and gives every slope.
    (The short Euler step of `_Step.slope`, which stays the fallback, would
    read a jump of a Dirichlet value as an enormous slope.)"""
    if not model._solve_rates(model.get_t_value(), **newton):
        return
    model._ext_call("_ext_commit", False)
    hist.pts = [(model.get_t_value(), _with_fields(model, model.values[:model.n_v].copy()))]
    f = _raw_slopes(model, states)
    if f is not None:
        hist.f = [f] + [b._ext_rk_start()[1] for b in _blocks(model)]
        hist.f_step = 0.0


def _extrapolate(pts, t):
    """Polynomial through the `N_POINTS` states nearest to ``t``, evaluated
    there.  Fewer when ``t`` is further away than three times their spread."""
    near = sorted(pts, key=lambda p: abs(p[0] - t))[:N_POINTS]
    while len(near) > 1:
        ts = [p[0] for p in near]
        if min(abs(ti - t) for ti in ts) <= 3.0 * (max(ts) - min(ts)):
            break
        near.pop()
    weights = []
    for i, (ti, _) in enumerate(near):
        w = 1.0
        for j, (tj, _) in enumerate(near):
            if j != i:
                w *= (t - tj) / (ti - tj)
        weights.append(w)
    kern = step_kernel("combine4")
    if kern is not None and len(near) == 4:
        args = [a for w, (_, x) in zip(weights, near) for a in (w, x)]
        out = np.empty(near[0][1].size)
        _parallel.map_blocks(lambda i0, i1: kern(i0, i1, *args, out), out.size)
        return out
    return sum(w * x for w, (_, x) in zip(weights, near))


def _largest(v):
    return float(np.max(np.abs(v))) if v.size else 0.0


class _Step:
    """The stages of one step attempt from the snapshot ``snap``."""

    def __init__(self, model, snap, hist, states, atols, tol_local, newton):
        self.m, self.snap, self.hist = model, snap, hist
        self.states, self.newton = states, newton
        x = snap["values"]
        self.blocks = _blocks(model)
        self.x_d = x[states]
        self.target = KAPPA * tol_local
        # the error norm of the step (largest differential state), and the
        # rms over all unknowns with Newton's weights: algebraic ones count too
        self.w_d = 1.0 / np.maximum(np.abs(self.x_d), atols[states])
        scales = getattr(model, "var_scales", None)
        self.w_all = 1.0 / np.maximum(np.abs(x), 1.0 if scales is None else scales)
        self.iters = 0
        self.measuring = False     # in `slope`

    def _norm(self, delta):
        square, largest = step_kernel("weighted_square_sum"), step_kernel("weighted_max")
        if square is not None and largest is not None:
            n = delta.size
            total = sum(_parallel.map_blocks(
                lambda i0, i1: square(i0, i1, delta, self.w_all), n))
            top = _parallel.map_blocks(
                lambda i0, i1: largest(i0, i1, delta, self.states, self.w_d), self.states.size)
            # a NaN may not get lost in max()
            return float("nan") if total != total else max((total / max(n, 1)) ** 0.5, *top)
        v = delta * self.w_all
        rms = np.sqrt(np.dot(v, v) / max(v.size, 1))
        return max(float(rms), _largest(delta[self.states] * self.w_d))

    def solve(self, X, h, t, start):
        """Unknowns (and fields) at ``t`` with ``x = X + h der`` for the
        differential states; ``X`` is ordered like `_History.f`.  Raises
        `NewtonConvergenceFailure`."""
        from .model import (ExternalSolveError, PropertyEvaluationError,
                            _keep_within_bounds)
        m, nv = self.m, self.m.n_v
        m.set_scheme_coeffs(1.0, 0.0, 1.0, 0.0)
        m.values[nv + self.states] = X[0]
        m.set_dt(h)
        m.set_t(t)
        plain = m.values[:nv].copy()
        if getattr(m, "_derived", None) is not None:
            m._update_derived_params()
        self._set_fields(X, start)
        if not self.newton["line_search"] and self.newton["relaxation"] == 1.0:
            m.values[:nv] = start[:nv]
            _keep_within_bounds(m, plain)
            try:
                if self._iterate():
                    return _with_fields(m, m.values[:nv].copy())
            except (*PropertyEvaluationError, ExternalSolveError):
                pass
            except RuntimeError as exc:
                if "singular" not in str(exc).lower():
                    raise
            m.kencarp_stats["fallbacks"] += 1
            m.values[:nv] = plain
            self._set_fields(X, start)
        m._drop_kept_lu()
        self.hist.theta = None
        newton = dict(self.newton)
        if not self.measuring:
            newton["max_iter"] = min(newton["max_iter"], MAX_FALLBACK_ITER)
        m.custom_solve(raise_on_no_convergence=True, **newton)
        self.iters += m._last_solve_iters
        return _with_fields(m, m.values[:nv].copy())

    def _set_fields(self, X, start):
        i = self.m.n_v
        for b, Xb in zip(self.blocks, X[1:]):
            n = b._ext_rk_fields().size
            b._ext_rk_stage(Xb, start[i:i + n])
            i += n

    def _slopes(self, y, X, h):
        return ([(y[self.states] - X[0]) / h]
                + [b._ext_rk_slope(h) for b in self.blocks])

    def _iterate(self):
        """Chord iterations until the error left is below the target; False
        when they do not settle."""
        m, hist = self.m, self.hist
        x = m.values[:m.n_v]
        bounded = getattr(m, "_var_bounds", None) is not None
        m._jac_refresh = m._jac_reuse_off = False
        ext = getattr(m, "_ext_newton", None)      # fields inside the iteration
        prev, n_it, ok = None, 0, False
        for b in self.blocks:
            b._rk_lag = True
        try:
            while n_it < MAX_ITER:
                m.update_delta()
                n_it += 1
                delta = m.delta_values
                size = self._norm(delta)
                if ext is not None:
                    size = max(size, ext.step_norm())
                if not np.isfinite(size) or (
                        bounded and m._bounded_step_fraction(x, delta) < 1.0):
                    return False
                if prev is not None:
                    hist.theta = size / prev if prev > 0.0 else 0.0
                    if hist.theta >= 1.0 and size > self.target:
                        return False
                elif hist.theta is not None:
                    # not measured this time: trust the last rate less and
                    # less, so it is measured again now and then
                    hist.theta = max(hist.theta, 1e-6) ** 0.8
                x -= delta
                if ext is not None:
                    ext.apply_step(1.0)
                prev = size
                th = hist.theta
                ok = size == 0.0 or (th is not None and th < 1.0
                                     and th / (1.0 - th) * size <= self.target)
                if ok:
                    return True
                if th is not None and th > THETA_REFRESH:
                    m._drop_kept_lu()              # too slow: new Jacobian
                    for b in self.blocks:
                        b._ext_rk_refresh()
            return False
        finally:
            for b in self.blocks:
                b._rk_lag = False
            self.iters += n_it
            m._last_solve_iters = n_it
            m._last_solve_error_norm = 0.0 if ok else np.inf
            st = m.newton_stats
            st["solves"] += 1
            st["iterations"] += n_it

    def slope(self, h):
        """Slopes at the start, without a previous
        step to take it from: an Euler step too short to matter."""
        t, e = self.snap["t"], SLOPE_STEP * h
        # the division by e magnifies what Newton leaves
        target, self.target = self.target, self.target * SLOPE_STEP
        self.measuring = True
        try:
            y = self.solve(self.x0, e, t, self.hist.pts[-1][1])
        finally:
            self.target = target
            self.measuring = False
        self.m._drop_kept_lu()
        return self._slopes(y, self.x0, e)

    def run(self, h):
        """``(unknowns at t + h, slope there, error estimate)``."""
        m, snap, states = self.m, self.snap, self.states
        t0 = snap["t"]
        m._restore_state(snap)
        self.x0 = [self.x_d] + [b._ext_rk_start()[0] for b in self.blocks]
        m._drop_kept_lu()                          # one new Jacobian per step
        # also when the step was cut far below the one `f` was measured for
        if self.hist.f is None or self.hist.f_step > 1e-2 * h:
            self.hist.f, self.hist.f_step = self.slope(h), SLOPE_STEP * h
        fs = [self.hist.f]
        pts = list(self.hist.pts)
        for row, c in zip(A, C):
            X = [x + h * sum(a * f[k] for a, f in zip(row, fs) if a)
                 for k, x in enumerate(self.x0)]
            t = t0 + c * h if c < 1.0 - 1e-12 else t0 + h
            y = self.solve(X, GAMMA * h, t, _extrapolate(pts, t))
            fs.append(self._slopes(y, X, GAMMA * h))
            pts.append((t, y))
        if m._stage_nodes is not None:
            # with the two ends: four well spread points for `saveat`
            m._stage_nodes = pts[len(self.hist.pts) + 1:][:2]
        return y, fs[-1], [h * sum(e * f[k] for e, f in zip(E, fs))
                           for k in range(len(self.x0))]

    def error(self, y, est, atols):
        """The estimate's norm: the largest of all states and field values."""
        from .model import _adaptive_scale
        st = self.states
        err = _largest(est[0] / _adaptive_scale(self.x_d, y[st], atols[st]))
        for b, x, e in zip(self.blocks, self.x0[1:], est[1:]):
            err = max(err, float(b._ext_rk_error(x, e)))
        return err


def strategy_kencarp4(model, *, dt_target, dt_min, dt_max, grow, shrink,
                      max_retries, relaxation, tol, max_iter, line_search,
                      params):
    """One accepted KenCarp4 step (the module docstring has the method); the
    step size follows the embedded error estimate like ``tr_bdf2``'s."""
    from .model import _CN_COEFFS, NewtonConvergenceFailure
    states = model._get_diff_state_indices()
    if states.size == 0 and not _blocks(model):
        raise ValueError("strategy 'kencarp4' requires at least one "
                         "DifferentialVariable in the active set")
    tol_local, safety = params["tol_local"], params["safety"]
    atols = model._get_var_atols(params["atol"])
    snap = model._snapshot_state()
    model.__dict__.setdefault("newton_stats", {"solves": 0, "iterations": 0,
                                               "failures": 0, "max_iter_hits": 0})
    model.__dict__.setdefault("kencarp_stats", {"fallbacks": 0})
    newton = dict(relaxation=relaxation, tol=tol, max_iter=max_iter,
                  line_search=line_search)
    hist = _history(model, snap["t"], snap["values"])
    # the stages have their own start values
    predictor, model._predictor = model._predictor, None
    dt = max(dt_min, min(dt_target, dt_max))
    rejections, failed, iters, err = 0, 0, 0, float("inf")
    try:
        if hist.f is None and _blocks(model):
            _restart(model, hist, states, newton)
            snap = model._snapshot_state()
        for _ in range(max_retries):
            step = _Step(model, snap, hist, states, atols, tol_local, newton)
            try:
                y, f, est = step.run(dt)
            except NewtonConvergenceFailure:
                iters += step.iters
                rejections += 1
                failed += 1                # shrink more the next time: they are dear
                dt = max(dt_min, dt * shrink ** min(failed, 3))
                if dt <= dt_min:
                    raise RuntimeError(
                        f"kencarp4: hit dt_min={dt_min} after Newton "
                        f"non-convergence ({rejections} rejections)")
                continue
            iters += step.iters
            err = step.error(y, est, atols)
            ratio = (tol_local / err) ** 0.25 if err > 0.0 else 5.0
            if not np.isfinite(err):
                ratio = shrink
            dt_next = max(dt_min, min(dt_max, dt * min(5.0, max(0.1, safety * ratio))))
            if err <= tol_local:
                model.set_prev_vars_values(snap["prev_values"])
                model.set_t_prev(snap["t_prev"])
                model._dt_hint = dt_next
                hist.f, hist.f_step = f, 0.0
                hist.pts = (hist.pts + [(model.get_t_value(), y)])[-N_POINTS + 1:]
                model._last_solve_iters = iters
                return dt, {"strategy": "kencarp4", "rejections": rejections,
                            "metric": err, "n_iters": iters}
            rejections += 1
            dt = dt_next
            if dt <= dt_min:
                raise RuntimeError(f"kencarp4: hit dt_min={dt_min} with err={err:.3e} "
                                   f"still above tol_local={tol_local}")
        raise RuntimeError(f"kencarp4: exceeded {max_retries} retries "
                           f"(last err={err:.3e})")
    finally:
        model._predictor = predictor
        model._drop_kept_lu()
        model.set_scheme_coeffs(*_CN_COEFFS)
