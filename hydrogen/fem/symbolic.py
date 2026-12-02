"""SymPy faces of an FEM block.

Each FEM *output* ``y_o`` (patch-average wall temperature, probe value, ...)
enters hydrogen's DAE as a residual row ``y_o - Out(k_o, u_1..u_m, t-block)``.
``Out`` is an opaque `sympy.Function` -- exactly like a CoolProp property
(`hydrogen.medium.get_symbolic_property_function`) -- so the reducers, BLT
and lambdify treat it as any other differentiable callable.  Its numeric value
and its partials ``dOut/du_j`` come from the FEM block.

Outputs with the same argument structure share ONE function class; the output
is selected by its first argument ``k_o``, a constant index parameter.  All
output rows of a block therefore form a single equation template that hydrogen
evaluates vectorised (one call for every patch of every bundle) instead of one
template -- and one Python call per Newton iteration -- per output.

Names are deterministic (derived from the owning model's symbol prefix) so the
on-disk lambda cache stays warm across runs.
"""

from __future__ import annotations

import numpy as np
import sympy as sp

__all__ = ["build_output_functions"]


def _vec(fn):
    fn._hydrogen_vectorised = True
    return fn


def build_output_functions(block, prefix: str, n_out: int, n_args, n_diff_args,
                           modules: dict, deferrable=True):
    """Function classes for ``n_out`` outputs, called as ``cls(k_o, *args)``.

    ``n_args`` / ``n_diff_args`` are ints (same for every output) or one per
    output: the ``n_diff_args[o]`` leading arguments (after the index) are
    differentiable inputs, the trailing ones (the time block) have zero
    partials.  Outputs with equal ``(n_args, n_diff_args)`` share a class.
    Numeric implementations are registered into ``modules`` (a lambdify module
    dict) under the class names; they accept scalars or arrays (vectorised
    templates pass one array per argument).

    Returns the class of every output (list, length ``n_out``).
    """
    if isinstance(n_args, int):
        n_args = [n_args] * n_out
    if isinstance(n_diff_args, int):
        n_diff_args = [n_diff_args] * n_out
    groups: dict = {}
    out_classes = []
    for o in range(n_out):
        sig = (n_args[o], n_diff_args[o])
        cls = groups.get(sig)
        if cls is None:
            cls = groups[sig] = _make_group(block, prefix, len(groups), sig[0], sig[1],
                                            modules, deferrable)
        out_classes.append(cls)
    return out_classes


def _make_group(block, prefix, g, n_args, n_diff, modules, deferrable):
    jac_names = [f"{prefix}_dOutG{g}_d{j}" for j in range(n_diff)]
    jac_classes = {}

    def jac_class(j):
        cls = jac_classes.get(j)
        if cls is None:
            class _Jac(sp.Function):
                nargs = n_args + 1
                _hydrogen_ext_fn = True

                @classmethod
                def eval(cls, *args):
                    return None

                def fdiff(self, argindex=1):
                    raise NotImplementedError(
                        "second derivatives of FEM outputs are not available")

            cls = jac_classes[j] = type(jac_names[j], (_Jac,), {})
        return cls

    class _Out(sp.Function):
        nargs = n_args + 1
        _n_diff = n_diff
        # marks an output whose pure-output rows the reducers may move to
        # post-processing: it never raises and evaluating it has no side
        # effects (monolithic coupling; a nested output re-solves the field)
        _hydrogen_ext_output = deferrable
        # an external-block call: never a constant, whatever its arguments
        _hydrogen_ext_fn = True

        @classmethod
        def eval(cls, *args):
            # Never evaluate during symbolic manipulation: it would trigger
            # an FEM solve from inside the reducers.
            return None

        def fdiff(self, argindex=1):
            j = argindex - 2            # argument 1 is the output index
            if j < 0 or j >= self._n_diff:
                return sp.S.Zero
            return jac_class(j)(*self.args)

    name = f"{prefix}_OutG{g}"
    cls = type(name, (_Out,), {})

    def value(k, *a):
        if np.ndim(k) == 0:
            return block.output_value(int(k), a)
        return block.output_values(np.asarray(k), a)

    modules[name] = _vec(value)

    # Numeric partials are registered eagerly: a lambda-cache hit re-execs the
    # Jacobian source without ever differentiating symbolically, so the names
    # must exist in the namespace regardless.
    for j in range(n_diff):
        def partial(k, *a, _j=j):
            if np.ndim(k) == 0:
                return block.output_partial(int(k), _j, a)
            kk = np.asarray(k)
            cols = [np.broadcast_to(x, kk.shape) for x in a]
            return np.array([block.output_partial(int(kk[i]), _j,
                                                  tuple(c[i] for c in cols))
                             for i in range(kk.size)])
        modules[jac_names[j]] = _vec(partial)
    return cls
