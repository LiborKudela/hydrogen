"""Regenerate `reference.json`: quick-tier reference values and typical
magnitudes for the test-set problems, from SciPy's Radau at rtol 1e-12.

Also checks the transcription: the SciPy solution at `t_end` must match the
published reference (`Problem.reference`).  Akzo Nobel is integrated with
its algebraic variable substituted (y6 = ks*y1*y4); the transistor
amplifier's singular mass matrix (three 2x2 blocks [[-c, c], [c, -c]] and two
diagonal entries) is reduced exactly to five ODEs -- the block differences
z = y_{k+1} - y_k and y3, y6 -- plus three algebraic equations (the block
row sums f_k + f_{k+1} = 0), solved for y1, y4 (scalar, monotone) and y7
(linear) inside every right-hand-side call.

    python -m benchmarks.zoo.make_reference
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
from scipy.integrate import solve_ivp

from benchmarks.zoo.problems import PROBLEMS, REFERENCE_FILE, _AKZO, _TA, _NumLib, scd


def _newton_scalar(g, dg, x):
    for _ in range(100):
        step = g(x) / dg(x)
        x -= step
        if abs(step) <= 1e-15 * max(1.0, abs(x)):
            return x
    raise RuntimeError("scalar Newton did not converge")


def _transamp_ode(p):
    c = _TA
    ub, uf, al, be, r0, r = c["ub"], c["uf"], c["alpha"], c["beta"], c["r0"], c["r"]
    c1, c2, c3, c4, c5 = (c[k] for k in ("c1", "c2", "c3", "c4", "c5"))
    uet = p.inputs["uet"]
    last = {"y1": 0.0, "y4": 6.0}

    def algebraic(t, z):
        z1, y3, z2, y6, z3 = z
        u = uet(t)
        e1 = lambda y1: be * math.exp((y1 + z1 - y3) / uf)
        y1 = _newton_scalar(
            lambda y1: (y1 - u) / r0 + (2 * (y1 + z1) - ub) / r + (1 - al) * (e1(y1) - be),
            lambda y1: 1 / r0 + 2 / r + (1 - al) * e1(y1) / uf, last["y1"])
        fac1 = e1(y1) - be
        e2 = lambda y4: be * math.exp((y4 + z2 - y6) / uf)
        y4 = _newton_scalar(
            lambda y4: (y4 - ub) / r + al * fac1 + (2 * (y4 + z2) - ub) / r
            + (1 - al) * (e2(y4) - be),
            lambda y4: 3 / r + (1 - al) * e2(y4) / uf, last["y4"])
        fac2 = e2(y4) - be
        y7 = (ub - al * fac2 * r - z3) / 2
        last.update(y1=y1, y4=y4)
        return [y1, y1 + z1, y3, y4, y4 + z2, y6, y7, y7 + z3]

    def f(t, z):
        y = algebraic(t, z)
        fv = p.rhs(y, {"uet": uet(t)}, _NumLib)
        # rows: C1 z1' = f1, -C2 y3' = f3, C3 z2' = f4, -C4 y6' = f6, C5 z3' = f7
        return [fv[0] / c1, -fv[2] / c2, fv[3] / c3, -fv[5] / c4, fv[6] / c5]

    y0 = p.y0
    z0 = [y0[1] - y0[0], y0[2], y0[4] - y0[3], y0[5], y0[7] - y0[6]]

    def full_t(ts, zs):
        return np.array([algebraic(t, zz) for t, zz in zip(ts, zs.T)]).T

    return f, z0, full_t


def _ode(p):
    if p.name == "transamp":
        return _transamp_ode(p)
    if p.name == "chemakzo":
        ks = _AKZO["ks"]

        def f(t, y):
            full = list(y) + [ks * y[0] * y[3]]
            return p.rhs(full, {}, _NumLib)[:5]
        return f, p.y0[:5], lambda ts, y: np.vstack([y, ks * y[0] * y[3]])
    return (lambda t, y: p.rhs(list(y), {}, _NumLib)), p.y0, (lambda ts, y: y)


def main():
    out = {}
    ok = True
    for name, p in PROBLEMS.items():
        f, y0, full = _ode(p)
        t_quick = p.t_quick or p.t_end
        sol = solve_ivp(f, (0.0, p.t_end), y0, method="Radau", rtol=1e-12,
                        atol=1e-20, dense_output=True)
        y_end = full(sol.t[-1:], sol.y[:, -1:])[:, 0]
        digits = scd(y_end, p.reference, atol=1e-30)
        print(f"{name:10s} scipy vs published: {digits:5.1f} digits "
              f"({sol.t.size} steps)", flush=True)
        ok &= digits > 6
        ts = np.concatenate([np.linspace(0.0, t_quick, 400),
                             np.geomspace(max(t_quick, 1e-12), p.t_end, 400)])
        traj = full(ts, sol.sol(ts))
        typical = np.max(np.abs(traj), axis=1)
        y_quick = full(np.array([t_quick]), sol.sol(np.array([t_quick])))[:, 0]
        out[name] = {"t_quick": t_quick, "quick": [float(v) for v in y_quick],
                     "typical": [float(v) for v in typical]}
    REFERENCE_FILE.write_text(json.dumps(out, indent=1) + "\n")
    print("written", REFERENCE_FILE)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
