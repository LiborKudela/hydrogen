"""Thread budget for the compiled (numba) equation kernels.

The fused template kernels (`hydrogen.fused`) loop over independent
instances: every instance writes only its own residual rows and Jacobian
entries, so the loop runs in parallel (``prange``) with results identical to
the serial loop.  The kernels are compiled ``nogil``: they release the GIL,
so a threaded evaluation does not block the interpreter (a UI host stays
responsive), and only compiled code runs in parallel -- the Python Newton
glue, the table probe and the sparse LU stay serial.

The count is per process, i.e. per MPI rank.  Keep ``ranks x threads`` at
or below the physical cores: an oversubscribed core time-slices its threads,
and a rank descheduled for a slice stalls every other rank at the next
collective of the Newton iteration.

``threads``:

* ``1`` (the default for scripts; ``HYDROGEN_THREADS`` overrides it) --
  serial kernels, as before;
* ``n > 1`` -- at most ``n`` threads per process;
* ``0`` / ``"auto"`` -- physical cores divided by the MPI ranks on this
  node (at least 1).

Templates with fewer than `PAR_MIN_INSTANCES` instances keep the serial
kernel: starting the thread team costs microseconds, more than such a loop
takes.
"""

from __future__ import annotations

import os
import sys
import threading

#: Instances a template needs before its parallel kernel is used.
PAR_MIN_INSTANCES = 256

_REQUEST = None          # what was asked for (int or "auto")
_THREADS = None          # resolved count
_APPLIED = threading.local()


def physical_cores() -> int:
    """Physical cores of this machine (SMT siblings counted once), from the
    Linux CPU topology; ``os.cpu_count()`` elsewhere."""
    seen = set()
    base = "/sys/devices/system/cpu"
    try:
        for name in os.listdir(base):
            if not (name.startswith("cpu") and name[3:].isdigit()):
                continue
            topo = os.path.join(base, name, "topology")
            try:
                with open(os.path.join(topo, "core_id")) as f:
                    core = f.read().strip()
                with open(os.path.join(topo, "physical_package_id")) as f:
                    pkg = f.read().strip()
            except OSError:
                continue
            seen.add((pkg, core))
    except OSError:
        pass
    return len(seen) or (os.cpu_count() or 1)


def local_ranks() -> int:
    """MPI ranks on this node (1 outside MPI)."""
    for key in ("OMPI_COMM_WORLD_LOCAL_SIZE", "MPI_LOCALNRANKS",
                "MV2_COMM_WORLD_LOCAL_SIZE", "PMI_LOCAL_SIZE"):
        v = os.environ.get(key)
        if v and v.isdigit():
            return max(1, int(v))
    mpi = sys.modules.get("mpi4py.MPI")
    if mpi is not None:
        try:
            return max(1, mpi.COMM_WORLD.Split_type(mpi.COMM_TYPE_SHARED).size)
        except Exception:                               # noqa: BLE001
            return max(1, mpi.COMM_WORLD.size)
    return 1


def resolve(request) -> int:
    """Thread count for ``request`` (int, ``0``/``"auto"``/None)."""
    if request is None or request == "" or str(request).lower() == "auto":
        request = 0
    n = int(request)
    if n <= 0:
        n = max(1, physical_cores() // local_ranks())
    return max(1, n)


def _numba_cap() -> int:
    """numba's thread pool size (its team cannot grow past it); the logical
    CPU count while numba is not imported (imported on demand only: it costs
    ~110 MB per process)."""
    nb = sys.modules.get("numba")
    if nb is not None:
        try:
            return int(nb.config.NUMBA_NUM_THREADS)
        except Exception:                               # noqa: BLE001
            pass
    return os.cpu_count() or 1


def set_threads(request) -> int:
    """Set the per-process thread budget (see the module docstring);
    returns the resolved count."""
    global _REQUEST, _THREADS
    _REQUEST = request
    _THREADS = min(resolve(request), _numba_cap())
    _APPLIED.n = None
    return _THREADS


def threads() -> int:
    """The current per-process thread budget."""
    if _THREADS is None:
        set_threads(os.environ.get("HYDROGEN_THREADS", "1"))
    return _THREADS


def use_parallel(n_instances: int) -> bool:
    """Whether a template with ``n_instances`` instances runs threaded."""
    return n_instances >= PAR_MIN_INSTANCES and threads() > 1


def apply() -> None:
    """Make numba's team size match the budget in the calling thread (numba
    keeps the count per thread)."""
    n = threads()
    if getattr(_APPLIED, "n", None) != n:
        import numba
        numba.set_num_threads(min(n, int(numba.config.NUMBA_NUM_THREADS)))
        _APPLIED.n = n
