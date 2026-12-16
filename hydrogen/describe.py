"""Build components only to look at them.

A UI constructs a component to read its ports and variables.  A component that
holds an FEM block would load dolfinx, PETSc and MPI for that -- in the UI
process, which never solves anything, and which may run in an environment
without them.  Inside `describe_only` such components leave the FEM block out;
everything declared on the component itself (ports, variables) is there.
"""

from __future__ import annotations

import contextlib
import contextvars

__all__ = ["describe_only", "is_describe_only"]

_DESCRIBE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "hydrogen_describe_only", default=False)


@contextlib.contextmanager
def describe_only():
    """Components built inside this block are for inspection, not for solving."""
    token = _DESCRIBE.set(True)
    try:
        yield
    finally:
        _DESCRIBE.reset(token)


def is_describe_only() -> bool:
    return _DESCRIBE.get()
