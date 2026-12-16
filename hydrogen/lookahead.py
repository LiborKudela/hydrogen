"""Step-size look-ahead on the time-dependent inputs.

An adaptive step samples an `Input` only at the few times its method solves at
(TR-BDF2: start, ``gamma*dt`` and end).  A pulse that fits between them changes
nothing the error estimate can see, so it is stepped over without a rejection.
Inputs are known functions of time, so this can be checked before the step, at
no solve: `InputLookahead.limit` shortens the step until every input stays
within ``tol`` times its range of the curve through the sampled points.

An input whose shape is known exactly passes ``samples(t0, t1) -> (times,
values)`` (`Input(..., samples=)`, e.g. the rows of a `CsvTable`).  Any other
signal is probed at `N_PROBES` even points, so a pulse shorter than
``dt / N_PROBES`` can still be missed there: declare it as an event.

No step can represent noise, e.g. the round-off of a ramp that only starts
after the stop time.  An input that forces `NOISE_STEPS` smallest steps in a
row is taken to be noisy, and deviations of that size are allowed from then on.
"""
import numpy as np

#: Default allowed deviation, as a fraction of the input's range (over
#: the run when its stop time is known, else over what was probed so far).
INPUT_TOL = 0.01

#: Even probes per step for an input without its own ``samples``.
N_PROBES = 64

#: A jump takes one or two smallest steps to cross; more in a row are noise.
NOISE_STEPS = 4

#: Interior points of the step (fraction of dt) each strategy solves at.
_INTERIOR_NODE = {"tr_bdf2": 2.0 - 2.0 ** 0.5, "richardson": 0.5,
                  "kencarp4": 0.5}


class InputLookahead:
    """Limits the step size of one run (see the module docstring).

    ``limited`` counts the steps it shortened."""

    def __init__(self, inputs, tol, eps, t_start, stop_time=None):
        self.inputs = list(inputs)
        self.tol, self.eps = float(tol), float(eps)
        self.limited = 0
        self._smallest = [0] * len(self.inputs)     # such steps in a row
        self._noise = [0.0] * len(self.inputs)
        self._lo = [np.inf] * len(self.inputs)
        self._hi = [-np.inf] * len(self.inputs)
        if stop_time is not None and t_start < stop_time < np.inf:
            # the range over the whole run, so that small early noise is not
            # judged by its own size
            for k in range(len(self.inputs)):
                self._probe(k, t_start, stop_time)

    def limit(self, t, dt, strategy):
        """The largest step ``<= dt`` from ``t`` found to represent every input.

        Never below ``eps``: a jump cannot be represented by any step, so it
        is approached to within ``eps`` and then crossed, like an event."""
        # an event crossing (te - eps -> te + eps) holds a declared jump
        if dt <= 2.5 * self.eps:
            return dt
        node = _INTERIOR_NODE.get(strategy)
        h = dt
        for k in range(len(self.inputs)):
            h = self._limit_one(k, t, h, node)
        if h < dt:
            self.limited += 1
        return h

    def _limit_one(self, k, t, dt, node):
        if self._fits(k, t, dt, node):
            self._smallest[k] = 0
            return dt
        hi, lo = dt, 0.5 * dt
        while lo > self.eps and not self._fits(k, t, lo, node):
            hi, lo = lo, 0.5 * lo
        if lo <= self.eps:
            self._smallest[k] += 1
            if self._smallest[k] >= NOISE_STEPS:
                # only what is seen within smallest steps: a pulse stays visible
                self._noise[k] = 2.0 * max(self._noise[k],
                                           self._deviation(k, t, self.eps, node))
            return min(dt, self.eps)
        self._smallest[k] = 0
        for _ in range(5):                       # to ~3 % of the step
            mid = 0.5 * (lo + hi)
            if self._fits(k, t, mid, node):
                lo = mid
            else:
                hi = mid
        return lo

    def _probe(self, k, t, t1):
        """Input ``k`` over ``[t, t1]``: both end values and the points
        between; updates its range."""
        inp = self.inputs[k]
        f = inp.func
        out = inp.samples(t, t1) if inp.samples is not None else None
        if out is None:
            ts = t + (t1 - t) * np.arange(1, N_PROBES) / N_PROBES
            us = np.array([f(x) for x in ts], dtype=float)
        else:
            ts, us = out
        u0, u1 = float(f(t)), float(f(t1))
        lo, hi = min(u0, u1), max(u0, u1)
        if len(us):
            lo, hi = min(lo, float(np.min(us))), max(hi, float(np.max(us)))
        self._lo[k] = min(lo, self._lo[k])
        self._hi[k] = max(hi, self._hi[k])
        return u0, u1, ts, us

    def _fits(self, k, t, h, node):
        off = self._deviation(k, t, h, node)     # (also updates the range)
        lo, hi = self._lo[k], self._hi[k]
        allowed = max(self.tol * (hi - lo), 1e-9 * max(abs(lo), abs(hi)), self._noise[k])
        return not off > allowed

    def _deviation(self, k, t, h, node):
        """How far input ``k`` gets from the curve through the points that a
        step from ``t`` to ``t + h`` solves at."""
        u0, u1, ts, us = self._probe(k, t, t + h)
        if not len(us) or self._hi[k] == self._lo[k]:
            return 0.0
        s = (np.asarray(ts, dtype=float) - t) / h
        seen = u0 + (u1 - u0) * s
        if node is not None:                     # quadratic through the three points
            um = float(self.inputs[k].func(t + node * h))
            bend = (um - u0 - (u1 - u0) * node) / (node * (node - 1.0))
            seen = seen + bend * s * (s - 1.0)
        return float(np.max(np.abs(us - seen)))
