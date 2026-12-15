"""Thread budget for the compiled (numba) equation kernels.

The fused template kernels (`hydrogen.fused`) loop over independent
instances: every instance writes only its own residual rows and Jacobian
entries.  `run_kernels` splits every template's instances into one range
per thread and runs the ranges on a small pool of Python threads; the same
compiled kernel computes every instance, so the result is bit-identical to
the serial loop for any thread count, and no kernel is compiled twice.  The
kernels are compiled ``nogil``: they release the GIL, so a threaded
evaluation does not block the interpreter (a UI host stays responsive).
The Jacobian equilibration of the sparse LU runs the same way
(`hydrogen.numerics.equilibrate`); the table probe, the sparse LU itself
and the Python Newton glue stay serial.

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

Templates with fewer than `PAR_MIN_INSTANCES` instances run in one piece:
handing a range to a thread costs microseconds, more than such a loop takes.
"""

from __future__ import annotations

import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

#: Instances a template needs before it is split over threads.
PAR_MIN_INSTANCES = 256
#: Items (instances) of a `run_kernels` batch per thread: a smaller batch
#: uses fewer threads (each helper costs a hand-off and GIL round trips).
PAR_ITEMS_PER_THREAD = 4096

_REQUEST = None          # what was asked for (int or "auto")
_THREADS = None          # resolved count
_POOL = None             # (size, ThreadPoolExecutor) of the helper threads
_POOL_LOCK = threading.Lock()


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


def set_threads(request) -> int:
    """Set the per-process thread budget (see the module docstring);
    returns the resolved count."""
    global _REQUEST, _THREADS
    _REQUEST = request
    _THREADS = min(resolve(request), max(os.cpu_count() or 1, 1))
    return _THREADS


def threads() -> int:
    """The current per-process thread budget."""
    if _THREADS is None:
        set_threads(os.environ.get("HYDROGEN_THREADS", "1"))
    return _THREADS


def _pool(n_helpers):
    global _POOL
    with _POOL_LOCK:
        if _POOL is None or _POOL[0] < n_helpers:
            if _POOL is not None:
                _POOL[1].shutdown(wait=False)
            _POOL = (n_helpers, ThreadPoolExecutor(
                max_workers=n_helpers, thread_name_prefix="hydrogen-kernel"))
        return _POOL[1]


def run_kernels(jobs):
    """Run ``jobs``: ``[(kernel, n, args)]``, each ``kernel(c0, c1, *args)``
    computing items ``c0`` to ``c1 - 1`` of ``n`` independent ones (writing
    only their own outputs).  With a budget of ``T > 1`` threads the jobs of
    at least `PAR_MIN_INSTANCES` items are split into ``t`` ranges (``t <=
    T``, at most one per `PAR_ITEMS_PER_THREAD` items of those jobs): range
    ``k`` of every such job runs on thread ``k`` (this thread runs ``k = 0``),
    so a call costs one hand-off per helper thread.  Exceptions propagate."""
    t = threads()
    if t > 1:
        big = [j for j in jobs if j[1] >= PAR_MIN_INSTANCES]
        t = min(t, sum(j[1] for j in big) // PAR_ITEMS_PER_THREAD)
        if big and t > 1:
            for fn, n, args in jobs:
                if n < PAR_MIN_INSTANCES:
                    fn(0, n, *args)

            def part(k):
                for fn, n, args in big:
                    fn(k * n // t, (k + 1) * n // t, *args)
            futures = [_pool(t - 1).submit(part, k) for k in range(1, t)]
            try:
                part(0)
            finally:
                for f in futures:
                    f.result()
            return
    for fn, n, args in jobs:
        fn(0, n, *args)


#: Elements per block of `map_blocks`, and the size from which the blocks go
#: to threads.  Below it waking the threads gains next to nothing and costs
#: power, which a laptop on a tight budget pays for with its clock speed.
BLOCK = 16384
BLOCKS_PAR_MIN = 1_000_000


def map_blocks(fn, n):
    """``[fn(i0, i1), ...]`` over blocks of `BLOCK` elements of ``n``, on the
    thread budget.  The blocks never depend on the threads, so a sum over
    them is the same for every thread count."""
    k = max(1, -(-n // BLOCK))
    if k == 1:
        return [fn(0, n)]
    def one(b):
        return fn(b * BLOCK, min(n, (b + 1) * BLOCK))
    return map_parts(one, k) if n >= BLOCKS_PAR_MIN else [one(b) for b in range(k)]


def map_parts(fn, n):
    """``[fn(0), ..., fn(n - 1)]``, spread over the thread budget (``fn``
    must release the GIL to gain anything).  Exceptions propagate."""
    t = min(threads(), n)
    if t < 2:
        return [fn(k) for k in range(n)]
    out = [None] * n

    def run(i):
        for k in range(i, n, t):
            out[k] = fn(k)
    futures = [_pool(t - 1).submit(run, i) for i in range(1, t)]
    try:
        run(0)
    finally:
        for f in futures:
            f.result()
    return out
