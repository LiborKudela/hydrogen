"""``run(saveat=...)``: the record has no gap longer than asked for.

Every accepted step is recorded as always (so the short steps around an event
stay in the record).  A step that passes save points also records the state
there, interpolated -- the steps themselves do not change, so denser output
costs no solves.

The interpolant is the polynomial through the states solved at within the step:
its start, its end and the inner stages the strategy leaves in
``model._stage_nodes`` (KenCarp4: two, a cubic; TR-BDF2 and Richardson: one, a
parabola).  Unlike an interpolant built on the states' slopes it serves every
unknown, algebraic ones included.  A strategy without inner stages uses the
previous accepted step (a parabola), or a straight line where there is none.
No node lies beyond an event, so nothing is smoothed across one.

Models with FEM blocks keep their fields outside the state vector; their steps
are shortened to land on the save points instead.
"""
import math
import warnings

import numpy as np

#: Warn when the save points of a run would take more memory than this.
WARN_BYTES = 2e9


class SaveAt:
    """The save points: multiples of an interval, or a list of times."""

    def __init__(self, saveat):
        self.every = self.times = None
        if np.ndim(saveat) == 0:
            self.every = float(saveat)
            if not (math.isfinite(self.every) and self.every > 0.0):
                raise ValueError(f"saveat must be a positive interval or a list "
                                 f"of times, got {saveat!r}")
        else:
            self.times = np.unique(np.asarray(saveat, dtype=float))
            if not np.all(np.isfinite(self.times)):
                raise ValueError("saveat times must be finite")

    def between(self, t0, t1):
        """The save points inside ``(t0, t1)``, without those that coincide
        with an end up to round-off."""
        eps = 1e-9 * max(abs(t0), abs(t1), t1 - t0)
        if self.every is None:
            ts = self.times
        else:
            eps = max(eps, 1e-6 * min(self.every, t1 - t0))
            ts = self.every * np.arange(math.floor(t0 / self.every),
                                        math.floor(t1 / self.every) + 2)
        return ts[(ts > t0 + eps) & (ts < t1 - eps)]

    def warn_if_large(self, t0, t1, row_bytes):
        if t1 is None:
            return
        n = (t1 - t0) / self.every if self.every else len(self.times)
        if n * row_bytes > WARN_BYTES:
            warnings.warn(f"saveat: {n:.3g} save points need about "
                          f"{n * row_bytes / 1e9:.1f} GB of memory", stacklevel=4)


def _weights(nodes, t):
    """Lagrange weights of ``nodes`` at ``t``."""
    return [math.prod((t - b) / (a - b) for b in nodes if b != a) for a in nodes]


def record_between(model, times, start, previous):
    """Record the interpolated states at ``times``, inside the step the model
    just took (accepted, not yet recorded) from ``start``; ``start`` and
    ``previous`` (the step before, or None) are ``(t, unknowns)``."""
    from .model import _keep_within_bounds
    nv = model.n_v
    t0, x0 = start
    t1 = float(model.get_t_value())
    saved = model.values.copy()
    nodes = [start, *model._stage_nodes, (t1, saved[:nv])]
    if len(nodes) == 2 and previous is not None and t0 - previous[0] > 0.1 * (t1 - t0):
        nodes.insert(0, previous)
    ts = [n[0] for n in nodes]
    try:
        for t in times:
            s = (t - t0) / (t1 - t0)
            x = model.values[:nv]
            x[:] = sum(w * n[1] for w, n in zip(_weights(ts, t), nodes))
            _keep_within_bounds(model, (1.0 - s) * x0 + s * saved[:nv])
            model.set_t(t)                        # the inputs at t
            model.record_state(step_size=t1 - t0, step=model._run_step + 1)
    finally:
        model.values[:] = saved
        model._refresh_inputs()
        model.values[:] = saved
