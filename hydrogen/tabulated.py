"""Tabulated (spline-surrogate) medium: a fast, vectorised, backend-agnostic
property layer built on top of any source medium.

`TabulatedMedium` samples a SOURCE medium (`CoolPropMedium`, `FeosMedium`,
or anything implementing the small sampling protocol below) once over a
user-chosen `(p, h)` window and replaces every property lookup with smooth
spline evaluations:

* **fast**: ~2 us/point batched (vs ~50-100 us per HEOS flash) -- and truly
  vectorised: one call evaluates all pipe cells at once (every evaluator
  accepts scalars OR numpy arrays and carries the ``_hydrogen_vectorised``
  marker consumed by the model's per-template batch path).  On the LN2
  hammer benchmark the end-to-end speedup vs HEOS is ~7x per time step
  (the remainder is python/template overhead, not property cost).
* **Analytic, exactly consistent derivatives**: first AND second partials
  are the derivatives *of the interpolant itself*, so values and Jacobian
  never disagree (no finite-difference noise) -- which is precisely what
  an implicit Newton solve wants.
* **Dome-safe by construction**: the two-phase region is NOT spanned by a
  2-D surface (the thing that breaks CoolProp's own BICUBIC tables).
  Instead the saturation line is represented by 1-D splines and the
  single-phase surfaces are fitted on dome-conforming mapped coordinates:

      liquid:  sigma = (h - h_lo) / (h_liq(p) - h_lo)      in [0, 1]
      vapor:   sigma = (h - h_vap(p)) / (h_hi - h_vap(p))  in [0, 1]

  Inside the dome the properties follow the exact homogeneous-equilibrium
  mixture rules driven by the saturation splines (rho from mass-weighted
  specific volume; T, transport and entropy linear in quality -- T runs
  from the bubble to the dew temperature, which differ for pseudo-pure
  fluids such as CoolProp "Air" and are equal for pure fluids).  VALUES are
  piecewise-exact across the saturation lines (both sides sample the same
  source, so they are continuous); the one-sided FIRST derivatives are
  blended with a C^2 quintic smoothstep over a ``blend_width`` band in
  enthalpy -- the analytic analogue of the finite-difference HEM smoothing
  in `CoolPropMedium`.  The ``*_ph_hem`` functions are therefore the SAME
  functions as the single-phase ones (the tabulated surface *is* the
  smooth HEM surface).
* **Windows crossing the critical pressure** (source with
  ``critical_point()``): two pressure blocks meet at the seam
  ``p_s = p_crit (1 + 1e-9)`` (CoolProp cannot flash liquid-like states at
  exactly p_crit).  Below it, the dome-conforming block, fitted in
  ``xi = ((p_s - p) / (p_s - p_min))^(1/3)``: the saturation lines have a
  vertical tangent at the critical point (``h_v - h_l ~ (p_crit - p)^0.33``),
  and fitted in p their mapping pollutes ``d/dp`` even far from the dome,
  while in xi they and the mapped surfaces are smooth.  Both lines end at
  ``h_crit``, with the properties of the seam row there.  Above it, a
  single-phase block whose liquid-like / gas-like surfaces split at the
  constant ``h_crit``, so its nodes on the seam row coincide with the dome
  block's: values are continuous across p_crit by construction (slopes are
  blended across ``h_crit`` like at a saturation edge, and jump slightly
  across p_crit).

Backend protocol (what a source medium must provide):

* ``medium`` (fluid name, used for the lambdify module names -- keeping the
  source's name makes the tabulated medium a drop-in replacement whose
  equation templates and disk-cached lambdas are reused unchanged);
* scalar value evaluators ``eval_rho_ph``, ``eval_T_ph``, ``eval_mu_ph``,
  ``eval_k_ph``, ``eval_s_ph`` (batch variants are used when present);
* ``eval_h_pT`` + partials (kept DELEGATED to the source -- boundary-node
  only, never hot);
* ``sample_saturation(p_array)`` -- only needed when the window intersects
  the two-phase dome; returns the saturation-line arrays (see
  `CoolPropMedium.sample_saturation`).  Temperatures come as ``T_l``
  (bubble) and ``T_v`` (dew); a source that only gives ``T_sat`` is treated
  as a pure fluid (``T_l = T_v = T_sat``).
* ``critical_point()`` -- optional; a dict with at least ``p``, ``h``
  (see `CoolPropMedium.critical_point`).  Needed only for a dome window that
  crosses the critical pressure.

Outside the window, evaluation clamps to the window edge and extends
linearly (C^1), so a stray Newton iterate gets a finite, monotone pull
back instead of polynomial-extrapolation garbage.

The sampled tables are cached on disk (`~/.cache/hydrogen`, same location
and env overrides as the lambdify cache) keyed by fluid/backend/window/
resolution, the source library version and its enthalpy reference state, so
the one-time sampling cost (~n_p*n_h source flashes) is paid once per
configuration.  Files are written atomically; with ``comm`` (an MPI
communicator) rank 0 builds or loads the tables and broadcasts them.

Extendable tables (``extend=True``, single-phase windows)
----------------------------------------------------------
The window is laid on a fixed lattice of TILES, uniform in ``(ln p, h)`` and
anchored to the initial window: every tile has ``tile_n`` intervals per axis
and its nodes sit on global lattice indices, so a tile's samples never depend
on when, where or on which MPI rank it was built.  When a run leaves the built
tiles, `Model` notices it at the next ACCEPTED step (or after `initialise`):
it re-evaluates the residuals once at the committed state with the media in
probe mode, and each medium grows its rectangle of tiles to cover the probed
``(p, h)`` box plus a quarter-tile margin -- so the table normally grows
before a state leaves it.  Newton trial iterates never trigger sampling; they
use the clamped C^1 extension.  New tiles are sampled (or loaded from their
own cache file), the global surface is re-fitted over the grown rectangle and
the evaluation caches are cleared.  Growth stops at the source's validity
limits (``T_min``/``T_max``/``p_max`` when it exposes them), at
``max_tiles`` tiles per axis, and at the two-phase dome (an extendable table
is single-phase; a dome window keeps the fixed dome-conforming tables).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import warnings
from bisect import bisect_left
from collections import OrderedDict
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.interpolate import CubicSpline, RectBivariateSpline

from .caching import lambda_cache_default_dir
from .medium import get_symbolic_property_function

__all__ = ["TabulatedMedium"]

#: Properties tabulated as 2-D surfaces.  `order` is the highest derivative
#: exposed through the lambdify modules (rho needs consistent SECOND partials
#: because the primitive dynamic levels differentiate `drho/dp` again in the
#: Jacobian; the others only ever appear under a single derivative).
_PROPS = {"rho": 2, "T": 1, "mu": 1, "k": 1, "s": 1}

#: Saturation-line quantities required from `sample_saturation` (all arrays
#: over the pressure grid).
_SAT_KEYS = ("h_l", "h_v", "T_l", "T_v", "rho_l", "rho_v", "mu_l", "mu_v",
             "k_l", "k_v", "s_l", "s_v")

#: Optional saturation keys and the key they default to when a source does
#: not provide them (single-temperature sources describe a pure fluid).
_SAT_FALLBACK = {"T_l": "T_sat", "T_v": "T_l"}

#: 2: bubble + dew temperatures (``sat_T_l`` / ``sat_T_v``) replace ``sat_T_sat``.
#: 3: source library version + enthalpy reference state in the key.
_TABLE_CACHE_VERSION = 3


def _source_signature(source):
    """What must invalidate a cached table besides the window: the source's
    property library version and its enthalpy reference state (h at a fixed
    reference point -- CoolProp's IIR / NBP / ASHRAE / user reference states
    all shift it)."""
    lib = type(source).__module__.split(".")[0]
    try:
        if "CoolProp" in str(getattr(source, "backend", "")) or \
                type(source).__name__ == "CoolPropMedium":
            import CoolProp
            lib = f"CoolProp {CoolProp.__version__}"
    except Exception:
        pass
    ref = "na"
    for p, T in ((101325.0, 298.15), (1e6, 500.0)):
        try:
            ref = f"{float(source.eval_h_pT(p, T)):.9g}@{p:g},{T:g}"
            break
        except Exception:
            continue
    return {"lib": lib, "href": ref}


def _atomic_savez(path, data):
    """Write an ``.npz`` atomically (temp file + rename): concurrent writers
    (MPI ranks, parallel test runs) never leave a half-written cache file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **data)
    os.replace(tmp, path)


def _load_npz(path):
    try:
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    except Exception:
        return None


def _is_parallel(comm):
    return comm is not None and getattr(comm, "size", 1) > 1


class _LogPSurface:
    """Single-phase surface fitted on ``(x = ln p, h)`` -- the lattice of an
    extendable table.  Same evaluation interface as `_MappedSurface`; the
    chain rule through ``x = ln p`` gives ``f_p = F_x / p`` and
    ``f_pp = (F_xx - F_x) / p^2``."""

    def __init__(self, x_grid, h_grid, values):
        self._spl = _Bicubic2D(x_grid, h_grid, values)

    def eval(self, p, h, order=2, sat_t=None):
        F, Fx, Fh, Fxx, Fxh, Fhh = self._spl.ev_all(np.log(p), h, order=order)
        ip = 1.0 / p
        if order < 2:
            zero = np.zeros_like(F)
            return F, Fx * ip, Fh, zero, zero, zero
        return F, Fx * ip, Fh, (Fxx - Fx) * ip * ip, Fxh * ip, Fhh

    def scalar_eval(self, p, h, order=2, sat_t=None):
        F, Fx, Fh, Fxx, Fxh, Fhh = self._spl.scalar_all(math.log(p), h, order=order)
        ip = 1.0 / p
        if order < 2:
            return F, Fx * ip, Fh, 0.0, 0.0, 0.0
        return F, Fx * ip, Fh, (Fxx - Fx) * ip * ip, Fxh * ip, Fhh


def _quintic_smoothstep(t):
    """C^2 smoothstep q(t) with q(0)=0, q(1)=1 and zero first/second
    derivatives at both ends; returns (q, q', q'') with t clamped to [0,1]."""
    tc = np.clip(t, 0.0, 1.0)
    q = tc ** 3 * (10.0 + tc * (-15.0 + 6.0 * tc))
    qp = 30.0 * tc ** 2 * (1.0 + tc * (-2.0 + tc))
    qpp = 60.0 * tc * (1.0 + tc * (-3.0 + 2.0 * tc))
    return q, qp, qpp


def _join(A, B, S, use_B):
    """Join two region evaluations (6-tuples ``(f, fp, fh, fpp, fph, fhh)``)
    at a saturation edge.

    * VALUE is piecewise-exact: ``B`` where `use_B`, else ``A``.  Property
      values are continuous across the edge (both regions are sampled from
      the same source up to the saturation line), only their slope kinks.
    * FIRST derivatives are S-blended across the band, which is precisely
      the analytic analogue of `CoolPropMedium`'s finite-difference HEM
      smoothing: a central difference of a continuous, kinked value equals a
      smeared blend of the one-sided slopes.  This keeps values EXACT
      everywhere while giving Newton a continuous Jacobian through the dome
      edge.
    * SECOND derivatives are the exact derivatives OF the blended first
      derivatives (product rule in S), so the second-order entries stay
      consistent with the first-order ones.
    """
    a, ap, ah, app, aph, ahh = A
    b, bp, bh, bpp, bph, bhh = B
    s, sp_, sh, spp, sph, shh = S
    f = np.where(use_B, b, a)
    fp = ap + s * (bp - ap)
    fh = ah + s * (bh - ah)
    fpp = app + s * (bpp - app) + sp_ * (bp - ap)
    # `ddrho_ph_dp_dh` and `ddrho_ph_dh_dp` bind to the same evaluator, so
    # use the symmetrised cross term.
    fph = (aph + s * (bph - aph)
           + 0.5 * (sh * (bp - ap) + sp_ * (bh - ah)))
    fhh = ahh + s * (bhh - ahh) + sh * (bh - ah)
    return f, fp, fh, fpp, fph, fhh


def _smoothstep_s(t):
    """Scalar `_quintic_smoothstep`."""
    tc = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return (tc ** 3 * (10.0 + tc * (-15.0 + 6.0 * tc)),
            30.0 * tc ** 2 * (1.0 + tc * (-2.0 + tc)),
            60.0 * tc * (1.0 + tc * (-3.0 + 2.0 * tc)))


def _join_s(A, B, S, use_B):
    """Scalar `_join` (same formulas on Python floats)."""
    a, ap, ah, app, aph, ahh = A
    b, bp, bh, bpp, bph, bhh = B
    s, sp_, sh, spp, sph, shh = S
    return (b if use_B else a,
            ap + s * (bp - ap),
            ah + s * (bh - ah),
            app + s * (bpp - app) + sp_ * (bp - ap),
            aph + s * (bph - aph) + 0.5 * (sh * (bp - ap) + sp_ * (bh - ah)),
            ahh + s * (bhh - ahh) + sh * (bh - ah))


class _Sat1D:
    """Saturation-line quantity as a cubic spline of pressure, evaluated
    together with its first and second derivatives in a single pass (one
    shared `searchsorted` + Horner instead of three `PPoly` calls -- these
    evaluations sit on the hot path of every dome-window property lookup)."""

    def __init__(self, p_grid, values):
        cs = CubicSpline(p_grid, values, extrapolate=True)
        self._x = cs.x
        self._c = np.ascontiguousarray(cs.c)     # (4, n-1), highest power first
        # plain-Python copies for the scalar path (no NumPy per call)
        self._xl = self._x.tolist()
        self._cl = self._c.T.tolist()

    def scalar(self, p):
        """``__call__`` for one float pressure."""
        xl = self._xl
        i = bisect_left(xl, p) - 1
        i = 0 if i < 0 else (len(xl) - 2 if i > len(xl) - 2 else i)
        t = p - xl[i]
        c3, c2, c1, c0 = self._cl[i]
        return (((c3 * t + c2) * t + c1) * t + c0,
                (3.0 * c3 * t + 2.0 * c2) * t + c1,
                6.0 * c3 * t + 2.0 * c2)

    def __call__(self, p):
        p = np.asarray(p, dtype=float)
        i = np.clip(np.searchsorted(self._x, p) - 1, 0, self._x.size - 2)
        t = p - self._x[i]
        c3, c2, c1, c0 = (self._c[0, i], self._c[1, i],
                          self._c[2, i], self._c[3, i])
        f = ((c3 * t + c2) * t + c1) * t + c0
        f1 = (3.0 * c3 * t + 2.0 * c2) * t + c1
        f2 = 6.0 * c3 * t + 2.0 * c2
        return f, f1, f2


class _XiMap:
    """``xi(p) = ((p_s - p) / D)^(1/3)`` with its first two p-derivatives:
    the abscissa of the dome block of a window that crosses p_crit, in which
    the saturation lines (vertical tangent at the critical point) are
    smooth.  Pressures at or above the seam use a tiny floor on xi (the
    caller only sends pressures below the seam)."""

    _R_FLOOR = 1e-15

    def __init__(self, p_s, D):
        self.p_s = float(p_s)
        self.D = float(D)

    def __call__(self, p):
        r = np.maximum((self.p_s - np.asarray(p, dtype=float)) / self.D,
                       self._R_FLOOR)
        x = np.cbrt(r)
        x1 = -1.0 / (3.0 * self.D * x * x)
        x2 = -2.0 / (9.0 * self.D * self.D * x ** 5)
        return x, x1, x2

    def scalar(self, p):
        r = (self.p_s - p) / self.D
        r = self._R_FLOOR if r < self._R_FLOOR else r
        x = r ** (1.0 / 3.0)
        return (x, -1.0 / (3.0 * self.D * x * x),
                -2.0 / (9.0 * self.D * self.D * x ** 5))


class _SatOnXi:
    """A `_Sat1D` fitted over xi, evaluated as a function of p (chain rule
    through `_XiMap`); same interface as `_Sat1D`."""

    def __init__(self, spl, xmap):
        self._spl = spl
        self._xmap = xmap

    def __call__(self, p):
        x, x1, x2 = self._xmap(p)
        f, fx, fxx = self._spl(x)
        return f, fx * x1, fxx * x1 * x1 + fx * x2

    def scalar(self, p):
        x, x1, x2 = self._xmap.scalar(p)
        f, fx, fxx = self._spl.scalar(x)
        return f, fx * x1, fxx * x1 * x1 + fx * x2


class _Bicubic2D:
    """Tensor-product cubic spline stored as per-cell bicubic patch
    coefficients.

    Fitting still uses FITPACK (`RectBivariateSpline`, s=0), but the fitted
    surface is converted EXACTLY to monomial patches: within every data cell
    the C^2 spline is a single bicubic polynomial, which is uniquely
    determined by (f, fx, fy, fxy) at the cell corners -- all four read off
    the fitted spline on the grid.  Evaluation is then one `searchsorted` +
    a handful of einsums returning the value and ALL five derivatives at
    once, ~6x faster than six separate FITPACK `parder` calls (the hot path
    of every Newton iteration).
    """

    def __init__(self, x, y, Z):
        kx = min(3, len(x) - 1)
        ky = min(3, len(y) - 1)
        spl = RectBivariateSpline(x, y, Z, kx=kx, ky=ky, s=0)
        self._x = np.asarray(x, dtype=float)
        self._y = np.asarray(y, dtype=float)
        if kx < 3 or ky < 3:
            # Tiny grids: keep the FITPACK object (cold path, tests only).
            self._spl = spl
            self._A = None
            return
        self._spl = None
        f = spl(x, y)
        fx = spl(x, y, dx=1)
        fy = spl(x, y, dy=1)
        fxy = spl(x, y, dx=1, dy=1)
        nx1, ny1 = len(x) - 1, len(y) - 1
        HX = np.diff(self._x)[:, None]                  # (nx-1, 1)
        HY = np.diff(self._y)[None, :]                  # (1, ny-1)
        # Per-cell Hermite data on the unit square (derivatives scaled by the
        # cell widths): D[i,j] = [[f00, f01, fy00, fy01],
        #                         [f10, f11, fy10, fy11],
        #                         [fx00, fx01, fxy00, fxy01],
        #                         [fx10, fx11, fxy10, fxy11]]
        D = np.empty((nx1, ny1, 4, 4))
        D[..., 0, 0] = f[:-1, :-1];   D[..., 0, 1] = f[:-1, 1:]
        D[..., 1, 0] = f[1:, :-1];    D[..., 1, 1] = f[1:, 1:]
        D[..., 0, 2] = fy[:-1, :-1] * HY;  D[..., 0, 3] = fy[:-1, 1:] * HY
        D[..., 1, 2] = fy[1:, :-1] * HY;   D[..., 1, 3] = fy[1:, 1:] * HY
        D[..., 2, 0] = fx[:-1, :-1] * HX;  D[..., 2, 1] = fx[:-1, 1:] * HX
        D[..., 3, 0] = fx[1:, :-1] * HX;   D[..., 3, 1] = fx[1:, 1:] * HX
        D[..., 2, 2] = fxy[:-1, :-1] * HX * HY
        D[..., 2, 3] = fxy[:-1, 1:] * HX * HY
        D[..., 3, 2] = fxy[1:, :-1] * HX * HY
        D[..., 3, 3] = fxy[1:, 1:] * HX * HY
        # Hermite -> monomial: p(u) = [1,u,u^2,u^3] @ H @ (f0,f1,d0,d1)^T
        H = np.array([[1.0, 0.0, 0.0, 0.0],
                      [0.0, 0.0, 1.0, 0.0],
                      [-3.0, 3.0, -2.0, -1.0],
                      [2.0, -2.0, 1.0, 1.0]])
        self._A = np.einsum("mk,ijkl,nl->ijmn", H, D, H)
        self._A = np.ascontiguousarray(self._A)
        self._xl = self._x.tolist()
        self._yl = self._y.tolist()

    def scalar_all(self, X, Y, order=2):
        """``ev_all`` for one point, on Python floats (Horner on the cell's
        bicubic patch): same values as the array path up to rounding."""
        if self._A is None:
            return tuple(float(np.asarray(r).reshape(-1)[0])
                         for r in self.ev_all(X, Y, order))
        xl, yl = self._xl, self._yl
        i = bisect_left(xl, X) - 1
        i = 0 if i < 0 else (len(xl) - 2 if i > len(xl) - 2 else i)
        j = bisect_left(yl, Y) - 1
        j = 0 if j < 0 else (len(yl) - 2 if j > len(yl) - 2 else j)
        hx = xl[i + 1] - xl[i]
        hy = yl[j + 1] - yl[j]
        u = (X - xl[i]) / hx
        v = (Y - yl[j]) / hy
        A = self._A[i, j].tolist()
        AV = [a0 + v * (a1 + v * (a2 + v * a3)) for a0, a1, a2, a3 in A]
        ADv = [a1 + v * (2.0 * a2 + 3.0 * v * a3) for _a0, a1, a2, a3 in A]
        f = AV[0] + u * (AV[1] + u * (AV[2] + u * AV[3]))
        fx = (AV[1] + u * (2.0 * AV[2] + 3.0 * u * AV[3])) / hx
        fy = (ADv[0] + u * (ADv[1] + u * (ADv[2] + u * ADv[3]))) / hy
        if order < 2:
            return f, fx, fy, 0.0, 0.0, 0.0
        AVv = [2.0 * a2 + 6.0 * v * a3 for _a0, _a1, a2, a3 in A]
        fxx = (2.0 * AV[2] + 6.0 * u * AV[3]) / (hx * hx)
        fxy = (ADv[1] + u * (2.0 * ADv[2] + 3.0 * u * ADv[3])) / (hx * hy)
        fyy = (AVv[0] + u * (AVv[1] + u * (AVv[2] + u * AVv[3]))) / (hy * hy)
        return f, fx, fy, fxx, fxy, fyy

    def ev_all(self, X, Y, order=2):
        """Value and derivatives (f, fx, fy, fxx, fxy, fyy) at (X, Y)."""
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        if self._A is None:                              # tiny-grid fallback
            ev = self._spl.ev
            f = ev(X, Y)
            fx = ev(X, Y, dx=1)
            fy = ev(X, Y, dy=1)
            if order < 2:
                z = np.zeros_like(f)
                return f, fx, fy, z, z, z
            return (f, fx, fy, ev(X, Y, dx=2), ev(X, Y, dx=1, dy=1),
                    ev(X, Y, dy=2))
        x, y = self._x, self._y
        i = np.clip(np.searchsorted(x, X) - 1, 0, x.size - 2)
        j = np.clip(np.searchsorted(y, Y) - 1, 0, y.size - 2)
        hx = x[i + 1] - x[i]
        hy = y[j + 1] - y[j]
        u = (X - x[i]) / hx
        v = (Y - y[j]) / hy
        A = self._A[i, j]                                # (...,4,4)
        one = np.ones_like(u)
        zero = np.zeros_like(u)
        U = np.stack([one, u, u * u, u ** 3], axis=-1)
        V = np.stack([one, v, v * v, v ** 3], axis=-1)
        Du = np.stack([zero, one, 2.0 * u, 3.0 * u * u], axis=-1)
        Dv = np.stack([zero, one, 2.0 * v, 3.0 * v * v], axis=-1)
        AV = np.einsum("...mn,...n->...m", A, V)
        f = np.einsum("...m,...m->...", U, AV)
        fx = np.einsum("...m,...m->...", Du, AV) / hx
        ADv = np.einsum("...mn,...n->...m", A, Dv)
        fy = np.einsum("...m,...m->...", U, ADv) / hy
        if order < 2:
            return f, fx, fy, zero, zero, zero
        Duu = np.stack([zero, zero, 2.0 * one, 6.0 * u], axis=-1)
        Dvv = np.stack([zero, zero, 2.0 * one, 6.0 * v], axis=-1)
        fxx = np.einsum("...m,...m->...", Duu, AV) / hx ** 2
        fxy = np.einsum("...m,...m->...", Du, ADv) / (hx * hy)
        AVv = np.einsum("...mn,...n->...m", A, Dvv)
        fyy = np.einsum("...m,...m->...", U, AVv) / hy ** 2
        return f, fx, fy, fxx, fxy, fyy


class _MappedSurface:
    """Single-phase property surface on dome-conforming mapped coordinates.

    ``kind="plain"``:  F(p, h) directly on the rectangular window.
    ``kind="liquid"``: F(p, sigma), sigma = (h - h_lo) / (h_l(p) - h_lo).
    ``kind="vapor"``:  F(p, sigma), sigma = (h - h_v(p)) / (h_hi - h_v(p)).

    Evaluation returns the 6-tuple (f, fp, fh, fpp, fph, fhh) with the full
    chain rule through the coordinate mapping, so the partials are exact
    derivatives of the interpolant.
    """

    def __init__(self, p_grid, sigma_grid, values, kind, h_lo, h_hi,
                 sat_a=None, sat_b=None, xmap=None):
        # With `xmap` (an `_XiMap`) the abscissa is xi(p), not p: `p_grid`
        # then holds the xi nodes and `_spl_all` converts to p-derivatives.
        self._spl = _Bicubic2D(p_grid, sigma_grid, values)
        self._xmap = xmap
        self._kind = kind
        self._h_lo = float(h_lo)
        self._h_hi = float(h_hi)
        # `sat_a`: the h-offset spline (h_l for liquid upper edge, h_v for
        # vapor lower edge); only the relevant one is used per kind.
        self._sat = sat_a if kind == "liquid" else sat_b

    def _spl_all(self, p, sc, order):
        if self._xmap is None:
            return self._spl.ev_all(p, sc, order=order)
        x, x1, x2 = self._xmap(p)
        F, Fx, Fs, Fxx, Fxs, Fss = self._spl.ev_all(x, sc, order=2)
        return F, Fx * x1, Fs, Fxx * x1 * x1 + Fx * x2, Fxs * x1, Fss

    def _spl_all_s(self, p, sc, order):
        if self._xmap is None:
            return self._spl.scalar_all(p, sc, order=order)
        x, x1, x2 = self._xmap.scalar(p)
        F, Fx, Fs, Fxx, Fxs, Fss = self._spl.scalar_all(x, sc, order=2)
        return F, Fx * x1, Fs, Fxx * x1 * x1 + Fx * x2, Fxs * x1, Fss

    def _sigma(self, p, h, sat_t=None):
        """sigma and its mapping derivatives; returns
        (sigma, s_p, s_h, s_pp, s_ph) -- s_hh is identically zero.
        `sat_t` optionally passes a precomputed saturation-edge tuple."""
        if self._kind == "plain":
            one = np.ones_like(p)
            zero = np.zeros_like(p)
            return h, zero, one, zero, zero
        if self._kind == "liquid":
            hl, hl1, hl2 = sat_t if sat_t is not None else self._sat(p)
            a, a1, a2 = self._h_lo, 0.0, 0.0
            d = hl - self._h_lo
            d1, d2 = hl1, hl2
        else:                                   # vapor
            hv, hv1, hv2 = sat_t if sat_t is not None else self._sat(p)
            a, a1, a2 = hv, hv1, hv2
            d = self._h_hi - hv
            d1, d2 = -hv1, -hv2
        sig = (h - a) / d
        s_h = 1.0 / d
        s_p = -(a1 + sig * d1) / d
        s_ph = -d1 / d ** 2
        s_pp = -(a2 + 2.0 * s_p * d1 + sig * d2) / d
        return sig, s_p, s_h, s_pp, s_ph

    def eval(self, p, h, order=2, sat_t=None):
        sig, s_p, s_h, s_pp, s_ph = self._sigma(p, h, sat_t)
        # FITPACK CLAMPS out-of-range arguments, so the spline value would go
        # flat past sigma = 0/1 while the chain-rule derivatives kept their
        # interior slope -- inconsistent.  Evaluate at the clamped sigma and
        # extend linearly in the overshoot `e` ourselves (the overshoot only
        # occurs inside the dome-blend band, where the surface's weight is
        # already fading).
        if self._kind != "plain":
            sc = np.clip(sig, 0.0, 1.0)
            e = sig - sc
            extended = bool(np.any(e != 0.0))
        else:
            sc, e, extended = sig, 0.0, False
        F, Fp, Fs, Fpp, Fps, Fss = self._spl_all(
            p, sc, order=2 if (order >= 2 or extended) else 1)
        if extended:
            F = F + Fs * e
            Fp = Fp + Fps * e
            Fs = Fs + Fss * e          # dF/dsigma of the extended surface
        fp = Fp + Fs * s_p
        fh = Fs * s_h
        if order < 2:
            zero = np.zeros_like(F)
            return F, fp, fh, zero, zero, zero
        # Second derivatives use the clamped-point curvature (exact where
        # e == 0; approximate in the small extension strip).
        fpp = Fpp + 2.0 * Fps * s_p + Fss * s_p ** 2 + Fs * s_pp
        fph = Fps * s_h + Fss * s_p * s_h + Fs * s_ph
        fhh = Fss * s_h ** 2
        return F, fp, fh, fpp, fph, fhh

    def scalar_eval(self, p, h, order=2, sat_t=None):
        """`eval` for one float point (same mapping, clamping and linear
        extension, on Python floats)."""
        if self._kind == "plain":
            sig, s_p, s_h, s_pp, s_ph = h, 0.0, 1.0, 0.0, 0.0
        else:
            if self._kind == "liquid":
                hl, hl1, hl2 = sat_t if sat_t is not None else self._sat.scalar(p)
                a, a1, a2 = self._h_lo, 0.0, 0.0
                d, d1, d2 = hl - self._h_lo, hl1, hl2
            else:
                hv, hv1, hv2 = sat_t if sat_t is not None else self._sat.scalar(p)
                a, a1, a2 = hv, hv1, hv2
                d, d1, d2 = self._h_hi - hv, -hv1, -hv2
            sig = (h - a) / d
            s_h = 1.0 / d
            s_p = -(a1 + sig * d1) / d
            s_ph = -d1 / d ** 2
            s_pp = -(a2 + 2.0 * s_p * d1 + sig * d2) / d
        if self._kind != "plain":
            sc = 0.0 if sig < 0.0 else (1.0 if sig > 1.0 else sig)
            e = sig - sc
        else:
            sc, e = sig, 0.0
        extended = e != 0.0
        F, Fp, Fs, Fpp, Fps, Fss = self._spl_all_s(
            p, sc, order=2 if (order >= 2 or extended) else 1)
        if extended:
            F = F + Fs * e
            Fp = Fp + Fps * e
            Fs = Fs + Fss * e
        fp = Fp + Fs * s_p
        fh = Fs * s_h
        if order < 2:
            return F, fp, fh, 0.0, 0.0, 0.0
        return (F, fp, fh,
                Fpp + 2.0 * Fps * s_p + Fss * s_p ** 2 + Fs * s_pp,
                Fps * s_h + Fss * s_p * s_h + Fs * s_ph,
                Fss * s_h ** 2)


# ---------------------------------------------------------------------------
# numba kernel (compiled templates; see `TabulatedMedium.numba_table`)
# ---------------------------------------------------------------------------

#: evaluator key -> (property, derivative component); components are
#: 0 f, 1 f_p, 2 f_h, 3 f_pp, 4 f_ph, 5 f_hh
_EV_TABLE_SPEC = {}
for _prop, _order in _PROPS.items():
    _EV_TABLE_SPEC[f"{_prop}_ph"] = (_prop, 0)
    _EV_TABLE_SPEC[f"d{_prop}_ph_dp"] = (_prop, 1)
    _EV_TABLE_SPEC[f"d{_prop}_ph_dh"] = (_prop, 2)
    if _order >= 2:
        _EV_TABLE_SPEC[f"dd{_prop}_ph_dp_dp"] = (_prop, 3)
        _EV_TABLE_SPEC[f"dd{_prop}_ph_dp_dh"] = (_prop, 4)
        _EV_TABLE_SPEC[f"dd{_prop}_ph_dh_dh"] = (_prop, 5)
del _prop, _order


def _uniform_axis(x):
    """``(x0, 1/dx)`` of a uniformly spaced axis (to 1e-9 of the spacing),
    else ``(0, 0)``: the table kernels then index its cells directly instead
    of searching (`_tab_kernel_py`, the corrected index is exact either
    way)."""
    if x.size < 3:
        return 0.0, 0.0
    dx = np.diff(x)
    mean = (x[-1] - x[0]) / (x.size - 1)
    if not (mean > 0.0) or np.max(np.abs(dx - mean)) > 1e-9 * mean:
        return 0.0, 0.0
    return float(x[0]), float(1.0 / mean)


def _tab_kernel_py(p, h, x, y, A, lim, comp):
    """One derivative component of a single-phase table surface over arrays
    ``p``, ``h`` -- the numba counterpart of `TabulatedMedium._eval_prop`:
    window clamping, the bicubic patch ``A`` on axes ``x`` (p, or ln p when
    ``lim[5]``) and ``y`` (h), and the same C^1 extension outside the window
    (log-linear for positive properties, ``lim[4]``).  ``lim[6:10]``:
    ``x0, 1/dx, y0, 1/dy`` of uniform axes (``1/d = 0``: search)."""
    p_min, p_max, h_min, h_max = lim[0], lim[1], lim[2], lim[3]
    positive = lim[4] != 0.0
    log_p = lim[5] != 0.0
    nx2 = x.shape[0] - 2
    ny2 = y.shape[0] - 2
    n = p.shape[0]
    out = np.empty(n)
    for k in range(n):
        pk = p[k]
        hk = h[k]
        pc = min(max(pk, p_min), p_max)
        hc = min(max(hk, h_min), h_max)
        xc = math.log(pc) if log_p else pc
        # cell of (xc, hc): direct index on a uniform grid (lim[6:10]), then
        # corrected against the stored nodes, so it is exactly the clipped
        # `searchsorted(x, xc) - 1` (binary search otherwise, or for NaN)
        if lim[7] != 0.0 and xc == xc:
            i = int((xc - lim[6]) * lim[7])
            if i < 0:
                i = 0
            elif i > nx2:
                i = nx2
            while i > 0 and xc <= x[i]:
                i -= 1
            while i < nx2 and xc > x[i + 1]:
                i += 1
        else:
            i = np.searchsorted(x, xc) - 1
            if i < 0:
                i = 0
            elif i > nx2:
                i = nx2
        if lim[9] != 0.0 and hc == hc:
            j = int((hc - lim[8]) * lim[9])
            if j < 0:
                j = 0
            elif j > ny2:
                j = ny2
            while j > 0 and hc <= y[j]:
                j -= 1
            while j < ny2 and hc > y[j + 1]:
                j += 1
        else:
            j = np.searchsorted(y, hc) - 1
            if j < 0:
                j = 0
            elif j > ny2:
                j = ny2
        hx = x[i + 1] - x[i]
        hy = y[j + 1] - y[j]
        u = (xc - x[i]) / hx
        v = (hc - y[j]) / hy
        # patch f = U(u) . A[i, j] . V(v)^T: Horner in v per row, then in u
        s0 = s1 = s2 = s3 = 0.0
        d0 = d1 = d2 = d3 = 0.0
        e0 = e1 = e2 = e3 = 0.0
        for m in range(4):
            a0 = A[i, j, m, 0]
            a1 = A[i, j, m, 1]
            a2 = A[i, j, m, 2]
            a3 = A[i, j, m, 3]
            sv = ((a3 * v + a2) * v + a1) * v + a0
            sdv = (3.0 * a3 * v + 2.0 * a2) * v + a1
            sddv = 6.0 * a3 * v + 2.0 * a2
            if m == 0:
                s0, d0, e0 = sv, sdv, sddv
            elif m == 1:
                s1, d1, e1 = sv, sdv, sddv
            elif m == 2:
                s2, d2, e2 = sv, sdv, sddv
            else:
                s3, d3, e3 = sv, sdv, sddv
        f = ((s3 * u + s2) * u + s1) * u + s0
        fx = ((3.0 * s3 * u + 2.0 * s2) * u + s1) / hx
        fxx = (6.0 * s3 * u + 2.0 * s2) / (hx * hx)
        fy = (((d3 * u + d2) * u + d1) * u + d0) / hy
        fxy = ((3.0 * d3 * u + 2.0 * d2) * u + d1) / (hx * hy)
        fyy = (((e3 * u + e2) * u + e1) * u + e0) / (hy * hy)
        if log_p:                       # x = ln p: chain rule to p
            ip = 1.0 / pc
            fpp = (fxx - fx) * ip * ip
            fp = fx * ip
            fph = fxy * ip
        else:
            fp, fpp, fph = fx, fxx, fxy
        dp = pk - pc
        dh = hk - hc
        if dp != 0.0 or dh != 0.0:
            if positive:
                uarg = (fp * dp + fy * dh) / f
                if uarg > 40.0:
                    uarg = 40.0
                elif uarg < -40.0:
                    uarg = -40.0
                g = math.exp(uarg)
                f *= g
                fp *= g
                fy *= g
                fpp *= g
                fph *= g
                fyy *= g
            else:
                f = f + fp * dp + fy * dh
        if comp == 0:
            out[k] = f
        elif comp == 1:
            out[k] = fp
        elif comp == 2:
            out[k] = fy
        elif comp == 3:
            out[k] = fpp
        elif comp == 4:
            out[k] = fph
        else:
            out[k] = fyy
    return out


_TAB_KERNEL = None


def numba_table_kernel():
    """The compiled `_tab_kernel_py` (numba, cached on disk), built on first
    use; None when numba is not installed."""
    global _TAB_KERNEL
    if _TAB_KERNEL is None:
        try:
            from numba import njit
        except ImportError:
            return None
        _TAB_KERNEL = njit(cache=True, nogil=True)(_tab_kernel_py)
    return _TAB_KERNEL


class TabulatedMedium:
    """Spline-surrogate medium wrapping a slow source backend.

    Drop-in replacement for `CoolPropMedium` / `FeosMedium`: exposes the
    identical public surface (sympy-able property functions, scalar and
    batch ``eval_*`` evaluators, ``modules`` / ``batch_modules`` for
    lambdify, ``default_vars``) with all `(p, h)` properties served from
    smooth spline tables.  See the module docstring for the construction.

    Parameters
    ----------
    source :
        The medium to sample (kept for `h(p, T)` delegation, which is
        boundary-node-only and never hot).
    p_range, h_range :
        The `(min, max)` window the table covers.  Choose it to enclose the
        full transient envelope (peaks included) with some margin;
        evaluation outside is clamped + linearly extended (C^1).
    n_p, n_h :
        Grid resolution (default 160x160; bicubic error scales ~ h^4).
    two_phase :
        ``"auto"`` (default) samples the saturation line when the source
        provides ``sample_saturation`` and the dome intersects the window;
        ``True`` / ``False`` force the choice.
    blend_width :
        Enthalpy band [J/kg] over which the one-sided property SLOPES are
        smoothed across the saturation lines (values stay exact; same role
        as `CoolPropMedium.hem_fd_dh`).
    cache :
        Cache the sampled tables on disk (default True; location and
        disable/override via the ``HYDROGEN_LAMBDA_CACHE`` env var, shared
        with the lambdify cache).
    validate :
        After building, compare the surrogate against the source on an
        offset probe grid and warn if the relative error exceeds ~1e-3.
    extend :
        Grow the table on demand when a run leaves it (see the module
        docstring; single-phase windows only -- a window that meets the
        two-phase dome keeps the fixed dome-conforming tables and ignores it).
    tile_n :
        Intervals per tile axis of an extendable table; the initial window
        holds ``~(n_p - 1) / tile_n`` x ``~(n_h - 1) / tile_n`` tiles.
    max_tiles :
        Cap on the tiles per axis an extendable table may grow to.
    comm :
        Optional MPI communicator: rank 0 builds / loads the tables and
        broadcasts them, and growth decisions are reduced over all ranks so
        every rank keeps an identical table.
    """

    def __init__(self, source, p_range, h_range, n_p=160, n_h=160,
                 two_phase="auto", blend_width=2000.0, cache=True,
                 validate=True, disable_warnings=None, extend=False,
                 tile_n=40, max_tiles=64, comm=None):
        self.source = source
        self.medium = source.medium
        self.backend = f"TAB({getattr(source, 'backend', type(source).__name__)})"
        self.disable_warnings = (getattr(source, "disable_warnings", False)
                                 if disable_warnings is None
                                 else disable_warnings)
        self.p_min, self.p_max = (float(p_range[0]), float(p_range[1]))
        self.h_min, self.h_max = (float(h_range[0]), float(h_range[1]))
        if not (self.p_max > self.p_min and self.h_max > self.h_min):
            raise ValueError("TabulatedMedium: empty (p, h) window")
        self.n_p = int(n_p)
        self.n_h = int(n_h)
        self.blend_width = float(blend_width)
        self.comm = comm
        self._cache_enabled = bool(cache)
        # Small LRU so the value + up-to-5 partial lookups a single template
        # makes at the SAME (p, h) pay the surface evaluation once.
        self._eval_cache = OrderedDict()
        self._eval_cache_size = 64
        self._scalar_cache = {}
        self._base_p_range = (self.p_min, self.p_max)
        self._base_h_range = (self.h_min, self.h_max)
        self._probing = False
        self._probe_box = None
        self._growth_notes = set()
        # (p_crit, h_crit) and the single-phase surfaces above p_crit, for a
        # dome window that crosses the critical pressure
        self._crit = None
        self._sup_surf = {}
        #: number of times the table grew (extendable tables)
        self.n_extensions = 0

        # --- decide two-phase handling -------------------------------------
        can_sat = hasattr(source, "sample_saturation")
        if two_phase == "auto":
            self._two_phase = can_sat and self._dome_intersects_window()
        else:
            self._two_phase = bool(two_phase)
        if self._two_phase and not can_sat:
            raise ValueError(
                "TabulatedMedium(two_phase=True): the source medium does not "
                "implement `sample_saturation(p_array)`; implement it or "
                "restrict the window to a single-phase region "
                "(two_phase=False).")

        self.extend = bool(extend) and not self._two_phase
        if extend and self._two_phase:
            self._note("the window meets the two-phase dome; extendable tables "
                       "are single-phase, so this one keeps its fixed window")
        if self.p_min <= 0.0 and self.extend:
            raise ValueError("TabulatedMedium(extend=True): p_range must be > 0 "
                             "(the lattice is uniform in ln p)")

        # --- build or load the tables ---------------------------------------
        if self.extend:
            self._init_lattice(int(tile_n), int(max_tiles))
        else:
            data = self._root_only(self._build_or_load)
            self._build_splines(data)

        if validate:
            self._validate()

        # --- symbolic property functions + lambdify modules -----------------
        self._init_symbolic_interface()

    # =====================================================================
    # construction helpers
    # =====================================================================

    @staticmethod
    def _chebyshev(n):
        """Chebyshev-extrema abscissae on [0, 1]: node density ~1/sqrt(x(1-x))
        concentrates resolution at both interval ends, where property
        curvature peaks (saturation line, near-critical corner, window
        edges).  Cuts the worst-corner interpolation error by ~2 orders of
        magnitude vs a uniform grid at equal n."""
        return 0.5 * (1.0 - np.cos(np.pi * np.arange(n) / (n - 1)))

    def _p_grid(self):
        return self.p_min + (self.p_max - self.p_min) * self._chebyshev(self.n_p)

    def _sigma_grid(self):
        return self._chebyshev(self.n_h)

    def _dome_intersects_window(self):
        """Probe the saturation line at a few pressures to see whether the
        dome overlaps the (p, h) window."""
        try:
            sat = self.source.sample_saturation(
                np.linspace(self.p_min, self.p_max, 12))
        except Exception:
            return False
        h_l, h_v = np.asarray(sat["h_l"]), np.asarray(sat["h_v"])
        ok = np.isfinite(h_l) & np.isfinite(h_v)
        if not ok.any():
            return False
        return bool(np.any((h_v[ok] > self.h_min) & (h_l[ok] < self.h_max)))

    #: Max points per batch source call while sampling the tables.  A source
    #: batch evaluator (e.g. `CoolPropMedium`) may allocate ONE heavyweight
    #: EoS state object per array element and keep them pooled -- fine for the
    #: model's per-template calls (a handful of pipe cells) but catastrophic
    #: for a full n_p*n_h sampling grid (32768 HEOS states ~ 22 GB, enough to
    #: freeze a machine).  Chunking bounds the TRANSIENT state pool to ~this
    #: many objects.  32 sits just above the memory floor (~300 MB, dominated
    #: by library imports): dropping it further saves little (the HEOS flash
    #: cost dominates the build, not the pool) but keeps a little batch width
    #: for sources whose batch path genuinely vectorises.
    _SAMPLE_BATCH_CHUNK = 32

    def _source_batch(self, name, p, h):
        """Value sampling through the source's batch evaluator when present,
        else a scalar loop; per-point failures become NaN (filled later).

        The batch path is chunked (`_SAMPLE_BATCH_CHUNK`) so a large sampling
        grid never forces the source to materialise one EoS state per grid
        point at once."""
        out = np.empty(p.shape, dtype=float)
        flat_p, flat_h, flat_o = p.ravel(), h.ravel(), out.ravel()
        n = flat_p.size
        batch = getattr(self.source, f"eval_{name}_ph_batch", None)
        if batch is not None:
            ok = True
            for s in range(0, n, self._SAMPLE_BATCH_CHUNK):
                e = min(s + self._SAMPLE_BATCH_CHUNK, n)
                try:
                    flat_o[s:e] = np.asarray(
                        batch(flat_p[s:e], flat_h[s:e]), dtype=float).ravel()
                except Exception:
                    ok = False
                    break
            if ok:
                return out
        scalar = getattr(self.source, f"eval_{name}_ph")
        for i in range(n):
            try:
                flat_o[i] = float(scalar(float(flat_p[i]), float(flat_h[i])))
            except Exception:
                flat_o[i] = np.nan
        return out

    @staticmethod
    def _fill_nans_along_h(vals):
        """Replace NaN samples by the nearest valid neighbour along the
        h-axis (per pressure row); rows with no valid sample raise."""
        bad_total = 0
        for row in vals:
            bad = ~np.isfinite(row)
            if not bad.any():
                continue
            if bad.all():
                raise RuntimeError(
                    "TabulatedMedium: an entire constant-pressure sample row "
                    "failed; shrink the (p, h) window to the EoS's valid "
                    "domain")
            idx = np.arange(row.size)
            row[bad] = np.interp(idx[bad], idx[~bad], row[~bad])
            bad_total += int(bad.sum())
        return bad_total

    def _sample_tables(self):
        """Sample the source over the mapped grids; returns a plain dict of
        arrays (picklable / npz-able).

        Sampling touches every grid point exactly once, so the source's
        batch-evaluator state pool (which keeps ``batch_state_pool_size``
        distinct chunks alive -- heavyweight EoS objects) offers no reuse and
        only inflates peak memory.  We pin it to a single chunk for the
        duration and release the pool afterwards."""
        prev_pool = getattr(self.source, "batch_state_pool_size", None)
        try:
            if prev_pool is not None:
                self.source.batch_state_pool_size = 1
            return self._sample_tables_impl()
        finally:
            if prev_pool is not None:
                self.source.batch_state_pool_size = prev_pool
            clear = getattr(self.source, "clear_cache", None)
            if callable(clear):
                clear()
            # `clear_cache()` empties the (p,h) batch cache dict but leaves the
            # FREE pool of reusable EoS state objects parked (one per chunk
            # element ~ 0.7 MB each for HEOS).  Sampling is one-shot, so drop
            # it too -- otherwise ~`_SAMPLE_BATCH_CHUNK` heavyweight states
            # stay resident for the life of the medium.
            free = getattr(self.source, "_batch_state_free_ph", None)
            if isinstance(free, list):
                free.clear()

    #: The two blocks of a window crossing p_crit meet at the SEAM pressure
    #: p_crit * (1 + this): CoolProp cannot flash liquid-like states at
    #: exactly p_crit, a hair above it can.
    _SEAM_OFFSET = 1e-9

    def _crossing_critical_point(self):
        """The source's critical point (dict, see
        `CoolPropMedium.critical_point`) when this dome window crosses the
        critical pressure, else None."""
        fn = getattr(self.source, "critical_point", None)
        if not self._two_phase or fn is None:
            return None
        try:
            crit = fn()
        except Exception:
            return None
        return crit if self.p_min < crit["p"] < self.p_max else None

    def _split_counts(self, p_c):
        """Pressure nodes below / above ``p_c`` (both blocks share the node
        at ``p_c``): ``n_p`` split by pressure span, at least 16 each."""
        f = (p_c - self.p_min) / (self.p_max - self.p_min)
        n_sub = max(16, int(round((self.n_p - 1) * f)) + 1)
        n_sup = max(16, int(round((self.n_p - 1) * (1.0 - f))) + 1)
        return n_sub, n_sup

    def _sample_tables_impl(self):
        sg = self._sigma_grid()
        crit = self._crossing_critical_point()
        if crit is not None:
            # Two pressure blocks meeting at the seam p_s (= p_crit): the
            # dome-conforming block below and a single-phase block above.
            # Below, the saturation lines have a vertical tangent at p_crit
            # (h_v - h_l ~ (p_crit - p)^0.33), so that block is fitted in
            # xi = ((p_s - p) / (p_s - p_min))^(1/3), in which the lines and
            # the mapped surfaces are smooth; xi = 0 is the seam.
            p_s = float(crit["p"]) * (1.0 + self._SEAM_OFFSET)
            h_c = float(crit["h"])
            n_sub, n_sup = self._split_counts(p_s)
            xi = np.sin(0.5 * np.pi * np.arange(n_sub) / (n_sub - 1))
            pg = p_s - (p_s - self.p_min) * xi ** 3      # descending, pg[0] = p_s
            pg[-1] = self.p_min
            data_xi = {"xi_grid": xi, "xi_map": np.array([p_s, p_s - self.p_min])}
        else:
            pg = self._p_grid()
        data = {"p_grid": pg, "sigma_grid": sg,
                "two_phase": np.array(self._two_phase)}
        if crit is not None:
            data.update(data_xi)

        if self._two_phase:
            if crit is not None:
                # No saturation flash exists at p_crit: the dome closes there,
                # both lines end at the critical state.
                # The line ends take the properties of the shared p_crit row at
                # h_crit (sampled like that row), so the dome block and the
                # single-phase block meet exactly there too.
                sat = dict(self.source.sample_saturation(pg[1:]))
                p_row = np.array([[p_s]])
                at_c = {"h": h_c}
                for prop in _PROPS:
                    v = float(self._source_batch(prop, p_row, np.array([[h_c]]))[0, 0])
                    at_c[prop] = v if np.isfinite(v) else float(crit.get(prop, np.nan))
                for key in list(sat):
                    base = key.split("_")[0]
                    sat[key] = np.insert(np.asarray(sat[key], dtype=float), 0,
                                         at_c.get(base, np.nan))
            else:
                sat = self.source.sample_saturation(pg)
            h_l_raw = np.asarray(sat["h_l"], dtype=float)
            n_bad = int((~np.isfinite(h_l_raw)).sum())
            if n_bad > max(2, 0.02 * h_l_raw.size):
                raise ValueError(
                    f"TabulatedMedium({self.medium}): the saturation line "
                    f"could not be sampled at {n_bad}/{h_l_raw.size} grid "
                    f"pressures -- the window likely crosses the critical "
                    f"pressure, and the source has no `critical_point()` to "
                    f"split it there.  Cap p_range below p_crit (or pass "
                    f"two_phase=False for a supercritical window).")
            sat = dict(sat)
            for key, alt in _SAT_FALLBACK.items():
                if key not in sat:
                    sat[key] = sat[alt]
            for key in _SAT_KEYS:
                arr = np.asarray(sat[key], dtype=float)
                if arr.shape != pg.shape:
                    raise ValueError(
                        f"sample_saturation: '{key}' has shape {arr.shape}, "
                        f"expected {pg.shape}")
                bad = ~np.isfinite(arr)
                if bad.any():
                    idx = np.arange(arr.size)
                    arr = arr.copy()
                    arr[bad] = np.interp(idx[bad], idx[~bad], arr[~bad])
                data[f"sat_{key}"] = arr
            h_l, h_v = data["sat_h_l"], data["sat_h_v"]
            regions = []
            # A single-phase surface only exists where its mapped width stays
            # positive over the WHOLE pressure grid; a saturation edge that
            # crosses a window edge would make the sigma mapping degenerate.
            if np.all(h_l > self.h_min):
                regions.append(("liq", h_l))
            elif np.any(h_l > self.h_min):
                raise ValueError(
                    f"TabulatedMedium({self.medium}): the saturated-liquid "
                    f"line crosses h_range[0] inside the pressure window "
                    f"(h_l spans [{h_l.min():.4g}, {h_l.max():.4g}] J/kg, "
                    f"h_range[0]={self.h_min:.4g}).  Lower h_range[0] below "
                    f"min(h_l) so the liquid surface has positive width.")
            if np.all(h_v < self.h_max):
                regions.append(("vap", h_v))
            elif np.any(h_v < self.h_max):
                raise ValueError(
                    f"TabulatedMedium({self.medium}): the saturated-vapor "
                    f"line crosses h_range[1] inside the pressure window "
                    f"(h_v spans [{h_v.min():.4g}, {h_v.max():.4g}] J/kg, "
                    f"h_range[1]={self.h_max:.4g}).  Raise h_range[1] above "
                    f"max(h_v) (or cap it below min(h_v) for a liquid/dome "
                    f"window).")
            if not regions:
                raise ValueError(
                    f"TabulatedMedium({self.medium}): the whole (p, h) window "
                    f"lies inside the two-phase dome; enclose at least one "
                    f"single-phase region.")
        else:
            regions = [("all", None)]

        n_filled = 0
        for tag, edge in regions:
            if tag == "liq":
                H = self.h_min + sg[None, :] * (edge[:, None] - self.h_min)
            elif tag == "vap":
                H = edge[:, None] + sg[None, :] * (self.h_max - edge[:, None])
            else:
                H = np.broadcast_to(
                    self.h_min + sg[None, :] * (self.h_max - self.h_min),
                    (pg.size, sg.size)).copy()
            P = np.broadcast_to(pg[:, None], H.shape).copy()
            for prop in _PROPS:
                vals = self._source_batch(prop, P, H)
                n_filled += self._fill_nans_along_h(vals)
                data[f"{tag}_{prop}"] = vals
        if crit is not None:
            # Above p_crit the single-phase surfaces keep the liquid-like /
            # gas-like split at the constant enthalpy h_crit, so their
            # nodes on the p_crit row coincide with the dome block's (whose
            # saturation lines both end at h_crit): values are continuous
            # across p_crit by construction.
            pg_s = p_s + (self.p_max - p_s) * self._chebyshev(n_sup)
            pg_s[0], pg_s[-1] = p_s, self.p_max
            data["crit"] = np.array([p_s, h_c])
            data["sup_p_grid"] = pg_s
            for tag, _edge in regions:
                if tag == "liq":
                    H = self.h_min + sg[None, :] * (h_c - self.h_min)
                else:
                    H = h_c + sg[None, :] * (self.h_max - h_c)
                H = np.broadcast_to(H, (pg_s.size, sg.size)).copy()
                P = np.broadcast_to(pg_s[:, None], H.shape).copy()
                for prop in _PROPS:
                    vals = self._source_batch(prop, P, H)
                    n_filled += self._fill_nans_along_h(vals)
                    data[f"sup_{tag}_{prop}"] = vals
        if n_filled and not self.disable_warnings:
            print(f"TabulatedMedium({self.medium}): {n_filled} failed source "
                  f"samples filled by neighbour interpolation")
        return data

    def _build_splines(self, data):
        pg = np.asarray(data["p_grid"])
        sg = np.asarray(data["sigma_grid"])
        self._two_phase = bool(np.asarray(data["two_phase"]))
        self._sat = {}
        self._surf = {}
        xmap = None
        if "xi_map" in data:
            xmap = _XiMap(*(float(v) for v in np.asarray(data["xi_map"])))
            pg = np.asarray(data["xi_grid"])        # the dome block's abscissa
        if self._two_phase:
            for key in _SAT_KEYS:
                spl = _Sat1D(pg, np.asarray(data[f"sat_{key}"]))
                self._sat[key] = spl if xmap is None else _SatOnXi(spl, xmap)
            sat_hl = self._sat["h_l"]
            sat_hv = self._sat["h_v"]
            self._has_liq = f"liq_{next(iter(_PROPS))}" in data
            self._has_vap = f"vap_{next(iter(_PROPS))}" in data
            for prop in _PROPS:
                if self._has_liq:
                    self._surf[f"liq_{prop}"] = _MappedSurface(
                        pg, sg, np.asarray(data[f"liq_{prop}"]), "liquid",
                        self.h_min, self.h_max, sat_a=sat_hl, xmap=xmap)
                if self._has_vap:
                    self._surf[f"vap_{prop}"] = _MappedSurface(
                        pg, sg, np.asarray(data[f"vap_{prop}"]), "vapor",
                        self.h_min, self.h_max, sat_b=sat_hv, xmap=xmap)
        else:
            self._has_liq = self._has_vap = False
            h_grid = self.h_min + sg * (self.h_max - self.h_min)
            for prop in _PROPS:
                self._surf[f"all_{prop}"] = _MappedSurface(
                    pg, h_grid, np.asarray(data[f"all_{prop}"]), "plain",
                    self.h_min, self.h_max)
        self._crit = None
        self._sup_surf = {}
        if "crit" in data:
            p_c, h_c = (float(v) for v in np.asarray(data["crit"]))
            self._crit = (p_c, h_c)
            pg_s = np.asarray(data["sup_p_grid"])
            edge = _Sat1D(pg_s, np.full(pg_s.shape, h_c))
            for prop in _PROPS:
                for tag, kind in (("liq", "liquid"), ("vap", "vapor")):
                    key = f"sup_{tag}_{prop}"
                    if key in data:
                        self._sup_surf[f"{tag}_{prop}"] = _MappedSurface(
                            pg_s, sg, np.asarray(data[key]), kind,
                            self.h_min, self.h_max, sat_a=edge, sat_b=edge)

    # --- disk cache ---------------------------------------------------------

    def _signature(self):
        if not hasattr(self, "_sig"):
            self._sig = _source_signature(self.source)
        return self._sig

    def _cache_key(self):
        payload = json.dumps({
            "v": _TABLE_CACHE_VERSION, "fluid": self.medium,
            "src": f"{type(self.source).__name__}:{getattr(self.source, 'backend', '')}",
            "sig": self._signature(),
            "p": [self.p_min, self.p_max], "h": [self.h_min, self.h_max],
            "n": [self.n_p, self.n_h], "two_phase": self._two_phase,
            # windows crossing p_crit: layout tag (dome block in xi + block above)
            **({"xcrit": 1} if self._crossing_critical_point() is not None else {}),
        }, sort_keys=True)
        return hashlib.md5(payload.encode()).hexdigest()

    def _cache_path(self):
        base = lambda_cache_default_dir() if self._cache_enabled else None
        if base is None:
            return None
        return Path(base) / f"proptab_{self._cache_key()}.npz"

    def _load_cached_tables(self):
        path = self._cache_path()
        if path is None or not path.exists():
            return None
        return _load_npz(path)

    def _store_cached_tables(self, data):
        path = self._cache_path()
        if path is None:
            return
        try:
            _atomic_savez(path, data)
        except Exception:
            pass  # cache is best-effort (e.g. read-only sandbox)

    def _build_or_load(self):
        data = self._load_cached_tables()
        if data is None:
            data = self._sample_tables()
            self._store_cached_tables(data)
        return data

    def _root_only(self, fn):
        """Run ``fn`` on rank 0 only and broadcast its result (serial: just
        call it).  An exception on rank 0 is re-raised on every rank."""
        if not _is_parallel(self.comm):
            return fn()
        res, err = None, None
        if self.comm.rank == 0:
            try:
                res = fn()
            except Exception as exc:          # noqa: BLE001 - re-raised below
                err = f"{type(exc).__name__}: {exc}"
        res, err = self.comm.bcast((res, err), root=0)
        if err is not None:
            raise RuntimeError(f"TabulatedMedium (rank 0): {err}")
        return res

    def _note(self, text):
        """One warning per distinct message (growth limits, dome, ...)."""
        if text in self._growth_notes:
            return
        self._growth_notes.add(text)
        # not gated by `disable_warnings` (that silences property-library
        # noise): a table that cannot cover the run is the user's business
        warnings.warn(f"TabulatedMedium({self.medium}): {text}", stacklevel=3)

    # --- extendable tables: tile lattice ------------------------------------

    def _init_lattice(self, tile_n, max_tiles):
        m = max(4, tile_n)
        tp = max(1, round((self.n_p - 1) / m))
        th = max(1, round((self.n_h - 1) / m))
        x_lo, x_hi = math.log(self.p_min), math.log(self.p_max)
        self._lat = {"m": m, "x0": x_lo, "dx": (x_hi - x_lo) / (tp * m),
                     "y0": self.h_min, "dy": (self.h_max - self.h_min) / (th * m)}
        self._max_tiles = int(max_tiles)
        self._tiles = {}
        self._rect = (0, tp - 1, 0, th - 1)          # (i0, i1, j0, j1)
        self._limits = self._source_limits()
        self._load_tiles(self._tiles_of(self._rect))
        self._rebuild_from_tiles()

    def _source_limits(self):
        """``(p_max, T_min, T_max)`` of the source's equation of state where
        it exposes them (CoolProp), else ``None`` entries."""
        st = getattr(self.source, "abstarct_state_ph", None)
        try:
            return (float(st.pmax()), float(st.Tmin()), float(st.Tmax()))
        except Exception:
            return (None, None, None)

    @staticmethod
    def _tiles_of(rect):
        i0, i1, j0, j1 = rect
        return [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)]

    def _node_x(self, g):
        return self._lat["x0"] + self._lat["dx"] * np.asarray(g, dtype=float)

    def _node_h(self, g):
        return self._lat["y0"] + self._lat["dy"] * np.asarray(g, dtype=float)

    def _tile_key(self):
        lat = self._lat
        payload = json.dumps({
            "v": _TABLE_CACHE_VERSION, "fluid": self.medium,
            "src": f"{type(self.source).__name__}:{getattr(self.source, 'backend', '')}",
            "sig": self._signature(),
            "lat": [repr(lat["x0"]), repr(lat["dx"]), repr(lat["y0"]),
                    repr(lat["dy"]), lat["m"]],
        }, sort_keys=True)
        return hashlib.md5(payload.encode()).hexdigest()

    def _tile_path(self, i, j):
        base = lambda_cache_default_dir() if self._cache_enabled else None
        if base is None:
            return None
        return Path(base) / f"proptab_{self._tile_key()}_t{i}_{j}.npz"

    def _sample_tile(self, i, j):
        """Raw source samples (NaN where the source fails) on tile (i, j);
        nodes on global lattice indices, so shared edges are identical."""
        m = self._lat["m"]
        P = np.exp(self._node_x(i * m + np.arange(m + 1)))[:, None]
        H = self._node_h(j * m + np.arange(m + 1))[None, :]
        P, H = np.broadcast_arrays(P, H)
        P, H = P.copy(), H.copy()
        prev_pool = getattr(self.source, "batch_state_pool_size", None)
        try:
            if prev_pool is not None:
                self.source.batch_state_pool_size = 1
            return {prop: self._source_batch(prop, P, H) for prop in _PROPS}
        finally:
            if prev_pool is not None:
                self.source.batch_state_pool_size = prev_pool
            free = getattr(self.source, "_batch_state_free_ph", None)
            if isinstance(free, list):
                free.clear()

    def _load_tiles(self, tiles):
        """Make every tile in ``tiles`` available (cache, else sample); rank 0
        does the work under MPI."""
        missing = [t for t in tiles if t not in self._tiles]
        if not missing:
            return

        def work():
            out = {}
            for (i, j) in missing:
                path = self._tile_path(i, j)
                data = _load_npz(path) if path is not None and path.exists() else None
                if data is None:
                    data = self._sample_tile(i, j)
                    if path is not None:
                        try:
                            _atomic_savez(path, data)
                        except Exception:
                            pass
                out[(i, j)] = data
            return out

        self._tiles.update(self._root_only(work))

    def _rebuild_from_tiles(self):
        """Assemble the built rectangle into one grid and re-fit the surfaces."""
        i0, i1, j0, j1 = self._rect
        m = self._lat["m"]
        nx, ny = (i1 - i0 + 1) * m + 1, (j1 - j0 + 1) * m + 1
        x = self._node_x(i0 * m + np.arange(nx))
        h = self._node_h(j0 * m + np.arange(ny))
        n_filled = 0
        surf = {}
        for prop in _PROPS:
            G = np.full((nx, ny), np.nan)
            for (i, j) in self._tiles_of(self._rect):
                a, b = (i - i0) * m, (j - j0) * m
                G[a:a + m + 1, b:b + m + 1] = self._tiles[(i, j)][prop]
            n_filled += self._fill_nans_along_h(G)
            surf[f"all_{prop}"] = _LogPSurface(x, h, G)
        self._surf = surf
        self._has_liq = self._has_vap = False
        self.p_min, self.p_max = float(math.exp(x[0])), float(math.exp(x[-1]))
        self.h_min, self.h_max = float(h[0]), float(h[-1])
        self.clear_cache()
        if n_filled:
            self._note(f"{n_filled} failed source samples filled by neighbour "
                       f"interpolation (part of the table lies outside the "
                       f"source's valid region)")

    # --- extendable tables: probe + growth ----------------------------------

    def begin_probe(self):
        """Start recording the (p, h) box of every property call (the model
        evaluates its residuals once at an accepted state in between)."""
        self.clear_cache()
        self._probing = True
        self._probe_box = [math.inf, -math.inf, math.inf, -math.inf]

    def end_probe(self):
        self._probing = False
        box, self._probe_box = self._probe_box, None
        return box

    def note_probe_box(self, box):
        """Add a ``(p_min, p_max, h_min, h_max)`` box of property calls to an
        open probe (the fused kernels report their table calls this way;
        same filtering as `_probe_note`, applied by the kernel)."""
        b = self._probe_box
        if b is None or not getattr(self, "_probing", False):
            return
        b[0] = min(b[0], float(box[0]))
        b[1] = max(b[1], float(box[1]))
        b[2] = min(b[2], float(box[2]))
        b[3] = max(b[3], float(box[3]))

    def _probe_note(self, p, h):
        b = self._probe_box
        p = np.asarray(p, dtype=float)
        h = np.asarray(h, dtype=float)
        ok = np.isfinite(p) & np.isfinite(h) & (p > 0.0)
        if not np.any(ok):
            return
        p, h = p[ok], h[ok]
        b[0] = min(b[0], float(p.min()))
        b[1] = max(b[1], float(p.max()))
        b[2] = min(b[2], float(h.min()))
        b[3] = max(b[3], float(h.max()))

    def grow_to(self, box):
        """Grow the tile rectangle to cover ``box = (p_lo, p_hi, h_lo, h_hi)``
        plus a quarter-tile margin, within the source's limits and
        ``max_tiles``.  Collective when ``comm`` is set (the box is reduced
        over all ranks first).  Returns True if the table changed."""
        if not self.extend or box is None:
            return False
        if _is_parallel(self.comm):
            from mpi4py import MPI
            box = tuple(self.comm.allreduce(float(v), op=op) for v, op in
                        zip(box, (MPI.MIN, MPI.MAX, MPI.MIN, MPI.MAX)))
        p_lo, p_hi, h_lo, h_hi = box
        if not (math.isfinite(p_lo) and math.isfinite(h_lo) and p_lo > 0.0):
            return False
        lat, m = self._lat, self._lat["m"]
        tx, ty = m * lat["dx"], m * lat["dy"]
        x_lo, x_hi = math.log(p_lo) - 0.25 * tx, math.log(p_hi) + 0.25 * tx
        y_lo, y_hi = h_lo - 0.25 * ty, h_hi + 0.25 * ty
        p_max_src, T_min, T_max = self._limits
        if p_max_src is not None:
            x_hi = min(x_hi, math.log(p_max_src))
        i0, i1, j0, j1 = self._rect
        n_i0 = min(i0, math.floor((x_lo - lat["x0"]) / tx))
        n_i1 = max(i1, math.ceil((x_hi - lat["x0"]) / tx) - 1)
        if T_min is not None or T_max is not None:
            y_lo, y_hi = self._clip_h_to_T_limits(
                y_lo, y_hi, math.exp(lat["x0"] + n_i0 * tx),
                math.exp(lat["x0"] + (n_i1 + 1) * tx), T_min, T_max)
        n_j0 = min(j0, math.floor((y_lo - lat["y0"]) / ty))
        n_j1 = max(j1, math.ceil((y_hi - lat["y0"]) / ty) - 1)
        cap = self._max_tiles
        if n_i1 - n_i0 + 1 > cap or n_j1 - n_j0 + 1 > cap:
            self._note(f"growth capped at max_tiles={cap} per axis; states "
                       f"beyond use the linear extension")
            n_i0, n_i1 = self._cap_axis(i0, i1, n_i0, n_i1, cap)
            n_j0, n_j1 = self._cap_axis(j0, j1, n_j0, n_j1, cap)
        new = (n_i0, n_i1, n_j0, n_j1)
        if new == self._rect:
            return False
        if self._dome_in(new):
            self._note("the run reaches the two-phase dome; an extendable "
                       "table is single-phase, so it stops growing there")
            return False
        old_rect, old_tiles = self._rect, dict(self._tiles)
        try:
            self._load_tiles(self._tiles_of(new))
            self._rect = new
            self._rebuild_from_tiles()
        except Exception as exc:              # noqa: BLE001 - keep the old table
            self._rect, self._tiles = old_rect, old_tiles
            self._rebuild_from_tiles()
            self._note(f"could not grow the table ({exc}); keeping the "
                       f"current window")
            return False
        self.n_extensions += 1
        return True

    @staticmethod
    def _cap_axis(a0, a1, n0, n1, cap):
        """Shrink a grown index range to ``cap`` tiles, keeping the current
        range and growing evenly on both sides."""
        room = cap - (a1 - a0 + 1)
        if room <= 0:
            return a0, a1
        lo = min(a0 - n0, room // 2 + max(0, room - room // 2 - (n1 - a1)))
        hi = min(n1 - a1, room - lo)
        return a0 - lo, a1 + hi

    def _clip_h_to_T_limits(self, y_lo, y_hi, p_lo, p_hi, T_min, T_max):
        """Keep the enthalpy range inside ``h(p, T_min) .. h(p, T_max)`` of
        the source over the pressure range (where it can say)."""
        ps = np.exp(np.linspace(math.log(p_lo), math.log(p_hi), 5))
        try:
            if T_min is not None:
                h_floor = min(float(self.source.eval_h_pT(float(p), T_min + 0.01))
                              for p in ps)
                y_lo = max(y_lo, h_floor)
            if T_max is not None:
                h_ceil = max(float(self.source.eval_h_pT(float(p), T_max - 0.01))
                             for p in ps)
                y_hi = min(y_hi, h_ceil)
        except Exception:
            pass
        return y_lo, y_hi

    def _dome_in(self, rect):
        """Does the rectangle of tiles meet the two-phase dome?"""
        if not hasattr(self.source, "sample_saturation"):
            return False
        lat, m = self._lat, self._lat["m"]
        i0, i1, j0, j1 = rect
        p_lo = math.exp(lat["x0"] + i0 * m * lat["dx"])
        p_hi = math.exp(lat["x0"] + (i1 + 1) * m * lat["dx"])
        h_lo = lat["y0"] + j0 * m * lat["dy"]
        h_hi = lat["y0"] + (j1 + 1) * m * lat["dy"]
        try:
            sat = self.source.sample_saturation(
                np.exp(np.linspace(math.log(p_lo), math.log(p_hi), 24)))
        except Exception:
            return False
        h_l, h_v = np.asarray(sat["h_l"]), np.asarray(sat["h_v"])
        ok = np.isfinite(h_l) & np.isfinite(h_v)
        return bool(np.any((h_v[ok] > h_lo) & (h_l[ok] < h_hi)))

    # --- validation -----------------------------------------------------------

    def _validate(self, n_probe=200, tol=2e-3):
        """Probe the surrogate against the source on random in-window points
        (biased away from the blend bands, where the surrogate INTENTIONALLY
        deviates to smooth the phase kink)."""
        rng = np.random.default_rng(1234)
        p = rng.uniform(self.p_min, self.p_max, n_probe)
        h = rng.uniform(self.h_min, self.h_max, n_probe)
        if self._two_phase:
            hl = self._sat["h_l"](p)[0]
            hv = self._sat["h_v"](p)[0]
            keep = np.ones(p.shape, dtype=bool)
            if self._crit is not None:
                p_c, h_c = self._crit
                up = p >= p_c
                hl = np.where(up, h_c, hl)
                hv = np.where(up, h_c, hv)
                # the critical point itself is singular (compressibility and
                # conductivity diverge): no fixed grid resolves its
                # neighbourhood to 1e-3, so it is not part of the check
                keep &= ~((np.abs(p / p_c - 1.0) < 0.05)
                          & (np.abs(h - h_c) < 0.1 * (self.h_max - self.h_min)))
            keep &= (np.abs(h - hl) > 2 * self.blend_width) & \
                    (np.abs(h - hv) > 2 * self.blend_width)
            p, h = p[keep], h[keep]
        worst = {}
        for prop in ("rho", "T"):
            ref = self._source_batch(prop, p[:, None], h[:, None]).ravel()
            ok = np.isfinite(ref)
            if not ok.any():
                continue
            got = self._eval_prop(prop, p[ok], h[ok], order=0)[0]
            rel = np.abs(got - ref[ok]) / np.maximum(np.abs(ref[ok]), 1e-30)
            worst[prop] = float(rel.max())
        self.validation_max_rel_err = worst
        bad = {k: v for k, v in worst.items() if v > tol}
        if bad and not self.disable_warnings:
            print(f"TabulatedMedium({self.medium}) WARNING: surrogate error "
                  f"exceeds {tol:g}: " +
                  ", ".join(f"{k}: {v:.2e}" for k, v in bad.items()) +
                  "  (raise n_p/n_h or shrink the window)")

    # =====================================================================
    # evaluation core
    # =====================================================================

    def _blend_S(self, p, h, edge_t):
        """Smoothstep tuple (S, Sp, Sh, Spp, Sph, Shh) rising 0 -> 1 across a
        band of width `blend_width` CENTRED on the saturation edge (passed as
        a precomputed `(e, e', e'')` tuple); used to blend the one-sided
        FIRST derivatives (see `_join`)."""
        w = self.blend_width
        e, e1, e2 = edge_t
        t = (h - e) / w + 0.5
        q, qp, qpp = _quintic_smoothstep(t)
        t_h = 1.0 / w
        t_p = -e1 / w
        t_pp = -e2 / w
        S = q
        Sp = qp * t_p
        Sh = qp * t_h
        Spp = qpp * t_p ** 2 + qp * t_pp
        Sph = qpp * t_p * t_h
        Shh = qpp * t_h ** 2
        return S, Sp, Sh, Spp, Sph, Shh

    def _dome_eval(self, prop, p, h, hl_t, hv_t, order=2):
        """Homogeneous-equilibrium mixture rules driven by the saturation
        splines; exact analytic derivatives.  `hl_t` / `hv_t` are the
        precomputed `(h, h', h'')` saturation-edge tuples."""
        hl, hl1, hl2 = hl_t
        hv, hv1, hv2 = hv_t
        # The dome closes at p_crit; a floor keeps the mixture rules finite
        # in the last pressure interval below it.
        W = np.maximum(hv - hl, self._w_floor)
        W1 = hv1 - hl1
        W2 = hv2 - hl2
        # Clip the quality with a wide margin: points far outside the dome
        # still evaluate this branch (their contribution is masked in
        # `_join`), and an unclipped x << 0 could drive the mixture specific
        # volume through zero (1/v -> inf -> NaN after masking).  The clip
        # never activates inside the dome or the blend bands.
        x = np.clip((h - hl) / W, -0.1, 1.1)
        x_h = 1.0 / W
        x_p = -(hl1 + x * W1) / W
        x_ph = -W1 / W ** 2
        x_pp = -(hl2 + 2.0 * x_p * W1 + x * W2) / W

        if prop == "rho":
            rl, rl1, rl2 = self._sat["rho_l"](p)
            rv, rv1, rv2 = self._sat["rho_v"](p)
            vl, vv = 1.0 / rl, 1.0 / rv
            vl1 = -rl1 / rl ** 2
            vv1 = -rv1 / rv ** 2
            vl2 = (2.0 * rl1 ** 2 / rl - rl2) / rl ** 2
            vv2 = (2.0 * rv1 ** 2 / rv - rv2) / rv ** 2
            dv = vv - vl
            dv1 = vv1 - vl1
            dv2 = vv2 - vl2
            v = vl + x * dv
            v_p = vl1 + x_p * dv + x * dv1
            v_h = x_h * dv
            v_pp = vl2 + x_pp * dv + 2.0 * x_p * dv1 + x * dv2
            v_ph = x_ph * dv + x_h * dv1
            v_hh = np.zeros_like(v)
            r = 1.0 / v
            r2 = r * r
            r3 = r2 * r
            f = r
            fp = -v_p * r2
            fh = -v_h * r2
            fpp = 2.0 * v_p ** 2 * r3 - v_pp * r2
            fph = 2.0 * v_p * v_h * r3 - v_ph * r2
            fhh = 2.0 * v_h ** 2 * r3 - v_hh * r2
            return f, fp, fh, fpp, fph, fhh

        # T / mu / k / s: linear in quality.  For T this is exact for a pure
        # fluid (T_l == T_v: T = T_sat(p), dT/dh = 0) and, for a pseudo-pure
        # fluid or mixture, runs from the bubble to the dew temperature so the
        # value stays continuous at both saturation lines.
        gl, gl1, gl2 = self._sat[f"{prop}_l"](p)
        gv, gv1, gv2 = self._sat[f"{prop}_v"](p)
        dg = gv - gl
        dg1 = gv1 - gl1
        dg2 = gv2 - gl2
        f = gl + x * dg
        fp = gl1 + x_p * dg + x * dg1
        fh = x_h * dg
        fpp = gl2 + x_pp * dg + 2.0 * x_p * dg1 + x * dg2
        fph = x_ph * dg + x_h * dg1
        fhh = np.zeros_like(f)
        return f, fp, fh, fpp, fph, fhh

    @property
    def _w_floor(self):
        return 1e-9 * (self.h_max - self.h_min)

    def _eval_prop_core(self, prop, p, h, order):
        """Blended in-window evaluation (p, h already clipped)."""
        if not self._two_phase:
            return self._surf[f"all_{prop}"].eval(p, h, order)
        if self._crit is None:
            return self._eval_dome_block(prop, p, h, order)
        up = p >= self._crit[0]
        if not np.any(up):
            return self._eval_dome_block(prop, p, h, order)
        if np.all(up):
            return self._eval_super_block(prop, p, h, order)
        shape = p.shape
        pf, hf, uf = p.ravel(), h.ravel(), up.ravel()
        A = self._eval_dome_block(prop, pf[~uf], hf[~uf], order)
        B = self._eval_super_block(prop, pf[uf], hf[uf], order)
        out = []
        for a, b in zip(A, B):
            o = np.empty(pf.shape)
            o[~uf] = a
            o[uf] = b
            out.append(o.reshape(shape))
        return tuple(out)

    def _eval_super_block(self, prop, p, h, order):
        """Above p_crit: liquid-like and gas-like surfaces split at h_crit,
        slopes blended across it like at a saturation edge."""
        h_c = self._crit[1]
        e = (np.full(np.shape(p), h_c), np.zeros(np.shape(p)),
             np.zeros(np.shape(p)))
        liq = self._sup_surf.get(f"liq_{prop}")
        vap = self._sup_surf.get(f"vap_{prop}")
        if liq is None or vap is None:
            return (liq or vap).eval(p, h, order, sat_t=e)
        return _join(liq.eval(p, h, order, sat_t=e),
                     vap.eval(p, h, order, sat_t=e),
                     self._blend_S(p, h, e), use_B=(h > h_c))

    def _eval_dome_block(self, prop, p, h, order):
        # Saturation-edge tuples computed ONCE and shared by the sigma
        # mapping, the dome mixture rules, and the blend smoothstep.
        hl_t = self._sat["h_l"](p)
        hv_t = self._sat["h_v"](p)
        dome = self._dome_eval(prop, p, h, hl_t, hv_t, order)
        if self._has_liq:
            liq = self._surf[f"liq_{prop}"].eval(p, h, order, sat_t=hl_t)
            S = self._blend_S(p, h, hl_t)
            F = _join(liq, dome, S, use_B=(h > hl_t[0]))
        else:
            F = dome
        if self._has_vap:
            vap = self._surf[f"vap_{prop}"].eval(p, h, order, sat_t=hv_t)
            S = self._blend_S(p, h, hv_t)
            F = _join(F, vap, S, use_B=(h > hv_t[0]))
        return F

    #: Positive-definite properties get a LOG-linear (exponential) window
    #: extension: `f_edge * exp((fp*dp + fh*dh)/f_edge)` matches value and
    #: first derivatives at the window edge (C^1) but can never cross zero --
    #: essential because unseeded boundary components may sit VERY far outside
    #: the window (e.g. ambient gas vs a cryogenic-liquid table), where a
    #: linear extension would hand Newton a negative viscosity/density and a
    #: NaN friction factor.  Entropy stays linear (sign-indefinite).
    _POSITIVE_PROPS = frozenset({"rho", "T", "mu", "k"})

    def _eval_prop(self, prop, p, h, order=2):
        """Public evaluation with window clamping + C^1 extension."""
        p, h = np.broadcast_arrays(np.asarray(p, dtype=float),
                                   np.asarray(h, dtype=float))
        pc = np.clip(p, self.p_min, self.p_max)
        hc = np.clip(h, self.h_min, self.h_max)
        f, fp, fh, fpp, fph, fhh = self._eval_prop_core(prop, pc, hc,
                                                        max(order, 1))
        dp = p - pc
        dh = h - hc
        if np.any(dp != 0.0) or np.any(dh != 0.0):
            if prop in self._POSITIVE_PROPS:
                u = np.clip((fp * dp + fh * dh) / f, -40.0, 40.0)
                g = np.exp(u)
                f = f * g
                fp = fp * g
                fh = fh * g
                fpp = fpp * g
                fph = fph * g
                fhh = fhh * g
            else:
                f = f + fp * dp + fh * dh
        return f, fp, fh, fpp, fph, fhh

    def _eval_cached(self, prop, p, h):
        """LRU over the full 6-tuple so value + partial calls at the same
        (p, h) (typical within one template) evaluate the surfaces once."""
        p_arr = np.asarray(p, dtype=float)
        h_arr = np.asarray(h, dtype=float)
        key = (prop, p_arr.tobytes(), h_arr.tobytes())
        hit = self._eval_cache.get(key)
        if hit is not None:
            self._eval_cache.move_to_end(key)
            return hit
        res = self._eval_prop(prop, p_arr, h_arr, order=_PROPS[prop])
        self._eval_cache[key] = res
        if len(self._eval_cache) > self._eval_cache_size:
            self._eval_cache.popitem(last=False)
        return res

    # --- scalar fast path ----------------------------------------------------
    #
    # A model whose equation templates have few instances evaluates them one
    # instance at a time, so the medium is called with plain floats.  The
    # array path above costs ~200 us per such call (NumPy overhead on 0-d
    # arrays dominates: clip / stack / einsum on single values).  The chain
    # below repeats the same formulas on Python floats -- bisect + Horner on
    # the cell's bicubic patch -- a few us per call, same values up to
    # rounding.

    def _blend_S_s(self, h, edge_t):
        w = self.blend_width
        e, e1, e2 = edge_t
        q, qp, qpp = _smoothstep_s((h - e) / w + 0.5)
        t_h, t_p, t_pp = 1.0 / w, -e1 / w, -e2 / w
        return (q, qp * t_p, qp * t_h, qpp * t_p ** 2 + qp * t_pp,
                qpp * t_p * t_h, qpp * t_h ** 2)

    def _dome_eval_s(self, prop, p, h, hl_t, hv_t):
        hl, hl1, hl2 = hl_t
        hv, hv1, hv2 = hv_t
        W, W1, W2 = max(hv - hl, self._w_floor), hv1 - hl1, hv2 - hl2
        x = (h - hl) / W
        x = -0.1 if x < -0.1 else (1.1 if x > 1.1 else x)
        x_h = 1.0 / W
        x_p = -(hl1 + x * W1) / W
        x_ph = -W1 / W ** 2
        x_pp = -(hl2 + 2.0 * x_p * W1 + x * W2) / W
        if prop == "rho":
            rl, rl1, rl2 = self._sat["rho_l"].scalar(p)
            rv, rv1, rv2 = self._sat["rho_v"].scalar(p)
            vl, vv = 1.0 / rl, 1.0 / rv
            vl1, vv1 = -rl1 / rl ** 2, -rv1 / rv ** 2
            vl2 = (2.0 * rl1 ** 2 / rl - rl2) / rl ** 2
            vv2 = (2.0 * rv1 ** 2 / rv - rv2) / rv ** 2
            dv, dv1, dv2 = vv - vl, vv1 - vl1, vv2 - vl2
            v = vl + x * dv
            v_p = vl1 + x_p * dv + x * dv1
            v_h = x_h * dv
            v_pp = vl2 + x_pp * dv + 2.0 * x_p * dv1 + x * dv2
            v_ph = x_ph * dv + x_h * dv1
            r = 1.0 / v
            r2 = r * r
            r3 = r2 * r
            return (r, -v_p * r2, -v_h * r2, 2.0 * v_p ** 2 * r3 - v_pp * r2,
                    2.0 * v_p * v_h * r3 - v_ph * r2, 2.0 * v_h ** 2 * r3)
        gl, gl1, gl2 = self._sat[f"{prop}_l"].scalar(p)
        gv, gv1, gv2 = self._sat[f"{prop}_v"].scalar(p)
        dg, dg1, dg2 = gv - gl, gv1 - gl1, gv2 - gl2
        return (gl + x * dg, gl1 + x_p * dg + x * dg1, x_h * dg,
                gl2 + x_pp * dg + 2.0 * x_p * dg1 + x * dg2,
                x_ph * dg + x_h * dg1, 0.0)

    def _eval_prop_s(self, prop, p, h, order):
        """`_eval_prop` for one float point."""
        pc = self.p_min if p < self.p_min else (self.p_max if p > self.p_max else p)
        hc = self.h_min if h < self.h_min else (self.h_max if h > self.h_max else h)
        o = max(order, 1)
        if not self._two_phase:
            F = self._surf[f"all_{prop}"].scalar_eval(pc, hc, o)
        elif self._crit is not None and pc >= self._crit[0]:
            h_c = self._crit[1]
            e = (h_c, 0.0, 0.0)
            liq = self._sup_surf.get(f"liq_{prop}")
            vap = self._sup_surf.get(f"vap_{prop}")
            if liq is None or vap is None:
                F = (liq or vap).scalar_eval(pc, hc, o, sat_t=e)
            else:
                F = _join_s(liq.scalar_eval(pc, hc, o, sat_t=e),
                            vap.scalar_eval(pc, hc, o, sat_t=e),
                            self._blend_S_s(hc, e), hc > h_c)
        else:
            hl_t = self._sat["h_l"].scalar(pc)
            hv_t = self._sat["h_v"].scalar(pc)
            F = self._dome_eval_s(prop, pc, hc, hl_t, hv_t)
            if self._has_liq:
                liq = self._surf[f"liq_{prop}"].scalar_eval(pc, hc, o, sat_t=hl_t)
                F = _join_s(liq, F, self._blend_S_s(hc, hl_t), hc > hl_t[0])
            if self._has_vap:
                vap = self._surf[f"vap_{prop}"].scalar_eval(pc, hc, o, sat_t=hv_t)
                F = _join_s(F, vap, self._blend_S_s(hc, hv_t), hc > hv_t[0])
        dp, dh = p - pc, h - hc
        if dp != 0.0 or dh != 0.0:
            f, fp, fh, fpp, fph, fhh = F
            if prop in self._POSITIVE_PROPS:
                u = (fp * dp + fh * dh) / f
                g = math.exp(-40.0 if u < -40.0 else (40.0 if u > 40.0 else u))
                F = (f * g, fp * g, fh * g, fpp * g, fph * g, fhh * g)
            else:
                F = (f + fp * dp + fh * dh, fp, fh, fpp, fph, fhh)
        return F

    #: entries of the scalar cache (value + all partials per (prop, p, h))
    _SCALAR_CACHE_SIZE = 4096

    def _eval_scalar_cached(self, prop, p, h):
        key = (prop, p, h)
        cache = self._scalar_cache
        hit = cache.get(key)
        if hit is not None:
            return hit
        res = self._eval_prop_s(prop, p, h, _PROPS[prop])
        if len(cache) >= self._SCALAR_CACHE_SIZE:
            cache.clear()              # cheap; a Newton iteration refills it
        cache[key] = res
        return res

    # =====================================================================
    # public evaluator surface (mirrors CoolPropMedium)
    # =====================================================================

    def _make_eval(self, prop, comp):
        """Build a scalar-or-array evaluator returning component `comp` of
        the derivative tuple (0=f, 1=fp, 2=fh, 3=fpp, 4=fph, 5=fhh)."""
        def _eval(p, h):
            if self._probing:
                self._probe_note(p, h)
            scalar = not (isinstance(p, np.ndarray) and np.ndim(p) > 0) and \
                     not (isinstance(h, np.ndarray) and np.ndim(h) > 0)
            if scalar:
                return self._eval_scalar_cached(prop, float(p), float(h))[comp]
            res = self._eval_cached(prop, p, h)[comp]
            shape = np.broadcast_shapes(np.shape(p), np.shape(h))
            return np.broadcast_to(res, shape).copy() if res.shape != shape \
                else res
        _eval._hydrogen_vectorised = True
        return _eval

    def _init_symbolic_interface(self):
        med = self.medium
        src = self.source

        # (p, h) property evaluators from the tables.
        ev = {}
        for prop, order in _PROPS.items():
            ev[f"{prop}_ph"] = self._make_eval(prop, 0)
            ev[f"d{prop}_ph_dp"] = self._make_eval(prop, 1)
            ev[f"d{prop}_ph_dh"] = self._make_eval(prop, 2)
            if order >= 2:
                ev[f"dd{prop}_ph_dp_dp"] = self._make_eval(prop, 3)
                ev[f"dd{prop}_ph_dp_dh"] = self._make_eval(prop, 4)
                ev[f"dd{prop}_ph_dh_dh"] = self._make_eval(prop, 5)

        # Expose the standard `eval_*` names (used by seeding / calibration
        # code and by the symbolic-function plumbing below).
        self.eval_rho_ph = ev["rho_ph"]
        self.eval_drho_ph_dp = ev["drho_ph_dp"]
        self.eval_drho_ph_dh = ev["drho_ph_dh"]
        self.eval_d2rho_ph_dp2 = ev["ddrho_ph_dp_dp"]
        self.eval_d2rho_ph_dpdh = ev["ddrho_ph_dp_dh"]
        self.eval_d2rho_ph_dh2 = ev["ddrho_ph_dh_dh"]
        self.eval_T_ph = ev["T_ph"]
        self.eval_dT_ph_dp = ev["dT_ph_dp"]
        self.eval_dT_ph_dh = ev["dT_ph_dh"]
        self.eval_mu_ph = ev["mu_ph"]
        self.eval_dmu_ph_dp = ev["dmu_ph_dp"]
        self.eval_dmu_ph_dh = ev["dmu_ph_dh"]
        self.eval_k_ph = ev["k_ph"]
        self.eval_dk_ph_dp = ev["dk_ph_dp"]
        self.eval_dk_ph_dh = ev["dk_ph_dh"]
        self.eval_s_ph = ev["s_ph"]
        self.eval_ds_ph_dp = ev["ds_ph_dp"]
        self.eval_ds_ph_dh = ev["ds_ph_dh"]
        # HEM aliases: the blended surface IS the smooth HEM surface.
        self.eval_drho_ph_hem_dp = ev["drho_ph_dp"]
        self.eval_drho_ph_hem_dh = ev["drho_ph_dh"]
        self.eval_dT_ph_hem_dp = ev["dT_ph_dp"]
        self.eval_dT_ph_hem_dh = ev["dT_ph_dh"]
        self.eval_dmu_ph_hem_dp = ev["dmu_ph_dp"]
        self.eval_dmu_ph_hem_dh = ev["dmu_ph_dh"]
        self.eval_dk_ph_hem_dp = ev["dk_ph_dp"]
        self.eval_dk_ph_hem_dh = ev["dk_ph_dh"]
        self.eval_d2rho_ph_hem_dp2 = ev["ddrho_ph_dp_dp"]
        self.eval_d2rho_ph_hem_dpdh = ev["ddrho_ph_dp_dh"]
        self.eval_d2rho_ph_hem_dh2 = ev["ddrho_ph_dh_dh"]

        # h(p, T) family: delegated to the source (boundary-node only).
        self.eval_h_pT = src.eval_h_pT
        self.eval_dh_pT_dp = src.eval_dh_pT_dp
        self.eval_dh_pT_dT = src.eval_dh_pT_dT

        # --- sympy function objects (same names/derivative wiring as
        # CoolPropMedium so components are agnostic) ------------------------
        self.h, self.p, self.T = sp.symbols('h p T', real=True)
        gspf = get_symbolic_property_function
        self.h_pT = gspf(self.eval_h_pT, {1: self.eval_dh_pT_dp, 2: self.eval_dh_pT_dT}, ["p", "T"], med, "h_pT")
        self.rho_ph = gspf(self.eval_rho_ph, {1: self.eval_drho_ph_dp, 2: self.eval_drho_ph_dh}, ["p", "h"], med, "rho_ph")
        self.mu_ph = gspf(self.eval_mu_ph, {1: self.eval_dmu_ph_dp, 2: self.eval_dmu_ph_dh}, ["p", "h"], med, "mu_ph")
        self.T_ph = gspf(self.eval_T_ph, {1: self.eval_dT_ph_dp, 2: self.eval_dT_ph_dh}, ["p", "h"], med, "T_ph")
        self.s_ph = gspf(self.eval_s_ph, {1: self.eval_ds_ph_dp, 2: self.eval_ds_ph_dh}, ["p", "h"], med, "s_ph")
        self.k_ph = gspf(self.eval_k_ph, {1: self.eval_dk_ph_dp, 2: self.eval_dk_ph_dh}, ["p", "h"], med, "k_ph")
        self.rho_ph_hem = gspf(self.eval_rho_ph, {1: self.eval_drho_ph_dp, 2: self.eval_drho_ph_dh}, ["p", "h"], med, "rho_ph_hem")
        self.T_ph_hem = gspf(self.eval_T_ph, {1: self.eval_dT_ph_dp, 2: self.eval_dT_ph_dh}, ["p", "h"], med, "T_ph_hem")
        self.mu_ph_hem = gspf(self.eval_mu_ph, {1: self.eval_dmu_ph_dp, 2: self.eval_dmu_ph_dh}, ["p", "h"], med, "mu_ph_hem")
        self.k_ph_hem = gspf(self.eval_k_ph, {1: self.eval_dk_ph_dp, 2: self.eval_dk_ph_dh}, ["p", "h"], med, "k_ph_hem")
        self.drho_ph_dp = gspf(self.eval_drho_ph_dp, {1: self.eval_d2rho_ph_dp2, 2: self.eval_d2rho_ph_dpdh}, ["p", "h"], med, "drho_ph_dp")
        self.drho_ph_dh = gspf(self.eval_drho_ph_dh, {1: self.eval_d2rho_ph_dpdh, 2: self.eval_d2rho_ph_dh2}, ["p", "h"], med, "drho_ph_dh")
        self.drho_ph_hem_dp = gspf(self.eval_drho_ph_dp, {1: self.eval_d2rho_ph_dp2, 2: self.eval_d2rho_ph_dpdh}, ["p", "h"], med, "drho_ph_hem_dp")
        self.drho_ph_hem_dh = gspf(self.eval_drho_ph_dh, {1: self.eval_d2rho_ph_dpdh, 2: self.eval_d2rho_ph_dh2}, ["p", "h"], med, "drho_ph_hem_dh")

        self.default_vars = dict(getattr(src, "default_vars", {}))

        # --- lambdify modules: SAME names as the source medium, so cached
        # equation templates bind to the tabulated callables unchanged -------
        self.modules = [
            {f"{med}_h_pT": self.eval_h_pT}, {f"{med}_dh_pT_dp": self.eval_dh_pT_dp}, {f"{med}_dh_pT_dT": self.eval_dh_pT_dT},
            {f"{med}_rho_ph": ev["rho_ph"]}, {f"{med}_drho_ph_dp": ev["drho_ph_dp"]}, {f"{med}_drho_ph_dh": ev["drho_ph_dh"]},
            {f"{med}_mu_ph": ev["mu_ph"]}, {f"{med}_dmu_ph_dp": ev["dmu_ph_dp"]}, {f"{med}_dmu_ph_dh": ev["dmu_ph_dh"]},
            {f"{med}_T_ph": ev["T_ph"]}, {f"{med}_dT_ph_dp": ev["dT_ph_dp"]}, {f"{med}_dT_ph_dh": ev["dT_ph_dh"]},
            {f"{med}_s_ph": ev["s_ph"]}, {f"{med}_ds_ph_dp": ev["ds_ph_dp"]}, {f"{med}_ds_ph_dh": ev["ds_ph_dh"]},
            {f"{med}_k_ph": ev["k_ph"]}, {f"{med}_dk_ph_dp": ev["dk_ph_dp"]}, {f"{med}_dk_ph_dh": ev["dk_ph_dh"]},
            {f"{med}_ddrho_ph_dp_dp": ev["ddrho_ph_dp_dp"]}, {f"{med}_ddrho_ph_dp_dh": ev["ddrho_ph_dp_dh"]},
            {f"{med}_ddrho_ph_dh_dp": ev["ddrho_ph_dp_dh"]}, {f"{med}_ddrho_ph_dh_dh": ev["ddrho_ph_dh_dh"]},
            # HEM names bind to the same (already smooth) tabulated surface.
            {f"{med}_rho_ph_hem": ev["rho_ph"]}, {f"{med}_drho_ph_hem_dp": ev["drho_ph_dp"]}, {f"{med}_drho_ph_hem_dh": ev["drho_ph_dh"]},
            {f"{med}_T_ph_hem": ev["T_ph"]}, {f"{med}_dT_ph_hem_dp": ev["dT_ph_dp"]}, {f"{med}_dT_ph_hem_dh": ev["dT_ph_dh"]},
            {f"{med}_mu_ph_hem": ev["mu_ph"]}, {f"{med}_dmu_ph_hem_dp": ev["dmu_ph_dp"]}, {f"{med}_dmu_ph_hem_dh": ev["dmu_ph_dh"]},
            {f"{med}_k_ph_hem": ev["k_ph"]}, {f"{med}_dk_ph_hem_dp": ev["dk_ph_dp"]}, {f"{med}_dk_ph_hem_dh": ev["dk_ph_dh"]},
            {f"{med}_ddrho_ph_hem_dp_dp": ev["ddrho_ph_dp_dp"]}, {f"{med}_ddrho_ph_hem_dp_dh": ev["ddrho_ph_dp_dh"]},
            {f"{med}_ddrho_ph_hem_dh_dp": ev["ddrho_ph_dp_dh"]}, {f"{med}_ddrho_ph_hem_dh_dh": ev["ddrho_ph_dh_dh"]},
        ]
        # Every tabulated evaluator is natively array-capable.
        self.batch_modules = self.modules

        # numba: each evaluator names the table and the derivative component
        # it reads.  `Model.instantiate(numba=True)` compiles equation templates
        # that call the module-level `_tab_kernel` with this table's CURRENT
        # arrays as arguments (`numba_table`), so an extendable table can grow
        # without recompiling.  numba itself is imported only when requested.
        for key, fn in ev.items():
            spec = _EV_TABLE_SPEC.get(key)
            if spec is not None:
                fn._hydrogen_numba_table = (self, spec[0], spec[1])

    # =====================================================================
    # numba (single-phase tables)
    # =====================================================================

    def numba_table(self, prop):
        """``(x, y, A, lim)`` for `_tab_kernel`: the grid axes, the per-cell
        bicubic coefficients and ``[p_min, p_max, h_min, h_max, positive,
        log_p]`` of property ``prop``'s CURRENT surface, or None when the
        table has no numba form (dome windows, whose blend logic is Python;
        tiny FITPACK grids).  The tuple is cached until the surface changes
        (an extendable table's growth replaces it)."""
        if self._two_phase:
            return None
        surf = self._surf.get(f"all_{prop}")
        cache = self.__dict__.setdefault("_numba_tables", {})
        hit = cache.get(prop)
        if hit is not None and hit[0] is surf:
            return hit[1]
        spl = getattr(surf, "_spl", None)
        if spl is None or spl._A is None:
            return None
        log_p = 1.0 if isinstance(surf, _LogPSurface) else 0.0
        x = np.ascontiguousarray(spl._x, dtype=float)
        y = np.ascontiguousarray(spl._y, dtype=float)
        lim = np.array([self.p_min, self.p_max, self.h_min, self.h_max,
                        1.0 if prop in self._POSITIVE_PROPS else 0.0, log_p,
                        *_uniform_axis(x), *_uniform_axis(y)])
        tab = (x, y, np.ascontiguousarray(spl._A, dtype=float), lim)
        cache[prop] = (surf, tab)
        return tab

    # --- introspection / cache management (interface parity) ----------------

    def get_default_vars(self):
        return self.default_vars

    def clear_cache(self):
        self._eval_cache.clear()
        self._scalar_cache.clear()

    def print_cache_info(self):
        print(f"TabulatedMedium({self.medium}): eval LRU holds "
              f"{len(self._eval_cache)} array + {len(self._scalar_cache)} scalar entries; "
              f"validation max rel err: "
              f"{getattr(self, 'validation_max_rel_err', {})}")
