"""Stop a solve from outside, between two Newton iterations.

Whoever drives a model (the service host) runs its solver calls inside
:class:`allowed`, with a function that tells whether a stop was asked for.
The solver asks at every iteration (:func:`check`) and leaves with
:class:`Interrupted`.  The ranks of a model whose solve is collective decide
together: were one to leave alone, the others would wait for it for ever.
Outside :class:`allowed` -- every plain script -- a check costs nothing.
"""

from __future__ import annotations

_asked = None


class Interrupted(BaseException):
    """The solve was stopped on request.

    Like ``KeyboardInterrupt`` not an ``Exception``: what catches a failing
    solve to try it in another way must not catch this."""


class allowed:
    """Solver calls in this context may be interrupted: ``asked()`` is True
    when they should be.  With several ranks every rank enters it; those that
    cannot be asked pass nothing."""

    def __init__(self, asked=lambda: False):
        self._new = asked

    def __enter__(self):
        global _asked
        self._old, _asked = _asked, self._new

    def __exit__(self, *exc):
        global _asked
        _asked = self._old
        return False


def active() -> bool:
    return _asked is not None


def check(comm=None):
    """Raise :class:`Interrupted` if a stop was asked for.  ``comm``: the
    ranks that solve together; all of them must call this."""
    if _asked is None:
        return
    asked = int(bool(_asked()))
    if comm is not None and comm.size > 1:
        asked = comm.allreduce(asked)
    if asked:
        raise Interrupted("stopped")
