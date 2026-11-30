"""SymPy faces of an FEM block.

Each FEM *output* ``y_o`` (patch-average wall temperature, probe value, ...)
enters hydrogen's DAE as a residual row ``y_o - Out_o(u_1..u_m, t-block)``.
``Out_o`` is an opaque `sympy.Function` -- exactly like a CoolProp property
(`hydrogen.medium.get_symbolic_property_function`) -- so the reducers, BLT
and lambdify treat it as any other differentiable callable.  Its numeric value
and its partials ``dOut_o/du_j`` (the condensed Schur block ``S``) come from the
FEM block, which solves the field problem for the given interface inputs.

Names are deterministic (derived from the owning model's symbol prefix) so the
on-disk lambda cache stays warm across runs.
"""

from __future__ import annotations

import sympy as sp

__all__ = ["build_output_functions"]


def build_output_functions(block, prefix: str, n_out: int, n_args: int,
                           n_diff_args: int, modules: dict):
    """Create ``n_out`` Function classes ``Out_o(*args)`` (+ lazy Jacobians).

    ``n_diff_args`` leading arguments are differentiable inputs; the trailing
    ``n_args - n_diff_args`` (the time block) have zero partials.
    Numeric implementations are registered into ``modules`` (a lambdify
    module dict) under the class names.
    """
    jac_cache: dict = {}

    def jac_class(o, j):
        key = (o, j)
        cls = jac_cache.get(key)
        if cls is not None:
            return cls
        name = f"{prefix}_dOut{o}_d{j}"

        class _Jac(sp.Function):
            nargs = n_args

            @classmethod
            def eval(cls, *args):
                return None

            def fdiff(self, argindex=1):
                raise NotImplementedError(
                    "second derivatives of FEM outputs are not available")

        cls = type(name, (_Jac,), {})
        jac_cache[key] = cls
        return cls

    # Numeric partials are registered eagerly: a lambda-cache hit re-execs the
    # Jacobian source without ever differentiating symbolically, so the names
    # must exist in the namespace regardless.
    for o in range(n_out):
        for j in range(n_diff_args):
            modules[f"{prefix}_dOut{o}_d{j}"] = (
                lambda *a, _o=o, _j=j: block.output_partial(_o, _j, a))

    out_classes = []
    for o in range(n_out):
        name = f"{prefix}_Out{o}"

        class _Out(sp.Function):
            nargs = n_args
            _o = o

            @classmethod
            def eval(cls, *args):
                # Never evaluate during symbolic manipulation: it would trigger
                # an FEM solve from inside the reducers.
                return None

            def fdiff(self, argindex=1):
                j = argindex - 1
                if j >= n_diff_args:
                    return sp.S.Zero
                return jac_class(self._o, j)(*self.args)

        cls = type(name, (_Out,), {})
        out_classes.append(cls)
        modules[name] = (lambda *a, _o=o: block.output_value(_o, a))
    return out_classes
