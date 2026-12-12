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
