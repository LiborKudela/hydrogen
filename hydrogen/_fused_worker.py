"""Compile worker for the fused kernels (`hydrogen.fused.compile_parallel`).

Run as ``python -P _fused_worker.py <job file>``: compiles the listed
kernels into numba's disk cache and exits; the parent process then loads
them from there.  numba compiles under the GIL, so parallel compiles need
processes.

The worker loads ``hydrogen.fused`` under a bare package stub, so the
package ``__init__`` (CoolProp, sympy, ... ~3 s) is not imported: the
generated kernel modules import only ``hydrogen.fused``.
"""
from __future__ import annotations

import importlib.util
import os
import pickle
import sys
import types


def _load(path, modname):
    mod = sys.modules.get(modname)
    if mod is None:
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod             # numba's cache re-imports it by name
        spec.loader.exec_module(mod)
    return mod


def main(job_file):
    with open(job_file, "rb") as fh:
        pkg_dir = pickle.load(fh)
        if "hydrogen" not in sys.modules:
            pkg = types.ModuleType("hydrogen")
            pkg.__path__ = [pkg_dir]
            sys.modules["hydrogen"] = pkg
        import numba  # noqa: F401 - the signatures unpickle into numba types
        kernels = pickle.load(fh)
    from hydrogen import fused
    fused.helpers()
    failed = 0
    for path, modname, name, sig in kernels:
        try:
            getattr(_load(path, modname), name).compile(sig)
        except Exception as exc:                # noqa: BLE001 - parent compiles it
            failed += 1
            print(f"fused worker: {name} in {os.path.basename(path)}: "
                  f"{type(exc).__name__}: {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
