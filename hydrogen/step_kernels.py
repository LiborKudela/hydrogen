"""numba kernels of the Newton step bookkeeping (`Model.custom_solve`).

Imported on demand (numba is optional); each kernel gives the same result
as the numpy code it replaces in `hydrogen.model`.
"""
import numba as nb


@nb.njit(cache=True, nogil=True)
def bound_fraction(x, delta, ilo, lo, ihi, hi, tau):
    """`Model._bounded_step_fraction`: the largest ``alpha <= 1`` such that
    ``x - alpha*delta`` covers at most ``tau`` of the distance from ``x`` to
    every bound it moves towards (bounds already reached do not count)."""
    alpha = 1.0
    for k in range(ilo.size):
        i = ilo[k]
        d = delta[i]
        gap = x[i] - lo[k]
        if d > 0.0 and gap > 0.0:
            a = tau * gap / d
            if a < alpha:
                alpha = a
    for k in range(ihi.size):
        i = ihi[k]
        d = delta[i]
        gap = hi[k] - x[i]
        if d < 0.0 and gap > 0.0:
            a = tau * gap / -d
            if a < alpha:
                alpha = a
    return alpha


@nb.njit(cache=True, nogil=True)
def same_bits(a, b):
    """Are the int64 views ``a`` and ``b`` (same length) equal?  Stops at
    the first difference (the evaluation-cache test, usually a miss)."""
    for i in range(a.size):
        if a[i] != b[i]:
            return False
    return True


@nb.njit(cache=True, nogil=True)
def weighted_square_sum(i0, i1, v, w):
    """Sum of ``(v * w)**2`` over ``i0:i1``."""
    s = 0.0
    for i in range(i0, i1):
        a = v[i] * w[i]
        s += a * a
    return s


@nb.njit(cache=True, nogil=True)
def weighted_max(i0, i1, v, idx, w):
    """Largest ``|v[idx[k]] * w[k]|`` over ``i0:i1`` (NaN if any is)."""
    top = 0.0
    for k in range(i0, i1):
        a = abs(v[idx[k]] * w[k])
        if not a <= top:
            top = a
            if a != a:
                return a
    return top


@nb.njit(cache=True, nogil=True)
def combine4(i0, i1, a, xa, b, xb, c, xc, d, xd, out):
    """``out = a xa + b xb + c xc + d xd`` over ``i0:i1``."""
    for i in range(i0, i1):
        out[i] = a * xa[i] + b * xb[i] + c * xc[i] + d * xd[i]
