"""Memory of this process, for benchmarks and diagnostics (Linux ``/proc``).

``rss`` counts every resident page in full, shared ones included, so ranks on
one node that share library code or memory windows each report it again.
``pss`` (proportional set size) divides each shared page among the processes
mapping it: summed over the ranks of a node it is the node's real use."""

from __future__ import annotations


def memory_mb() -> dict:
    """``{"rss", "peak", "pss", "shared"}`` of this process in MB (NaN where
    ``/proc`` does not provide them)."""
    nan = float("nan")
    out = {"rss": nan, "peak": nan, "pss": nan, "shared": nan}
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    out["rss"] = int(line.split()[1]) / 1024
                elif line.startswith("VmHWM:"):
                    out["peak"] = int(line.split()[1]) / 1024
    except OSError:
        pass
    try:
        shared = 0
        with open("/proc/self/smaps_rollup") as fh:
            for line in fh:
                if line.startswith("Pss:"):
                    out["pss"] = int(line.split()[1]) / 1024
                elif line.startswith(("Shared_Clean:", "Shared_Dirty:")):
                    shared += int(line.split()[1])
        out["shared"] = shared / 1024
    except OSError:
        pass
    return out
