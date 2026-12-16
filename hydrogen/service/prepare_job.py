"""Do the slow work of one component before a run, in a process of its own.

``python -m hydrogen.service.prepare_job OUT`` reads a system spec with the one
component from stdin and prints what it does line by line.  The result lands in
the component's own cache, so a later run finds it there.

* A component with a ``prepare(say)`` method (``_prepares``, e.g. one that
  downloads data) does its work there; ``OUT`` is its ``prepared_file()``.
* One with an FEM block gets its mesh made, with gmsh's own messages, and the
  mesh written to ``OUT``, for `read_mesh_file`.

To give up, kill the whole process group: the mesher is a child of this
process.  This module itself needs neither dolfinx nor Qt.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

__all__ = ["read_mesh_file", "write_mesh_file"]

_ARRAYS = ("points", "cells", "region", "facets", "surface", "patch")
#: first word of the line that says why there is no mesh
FAILED = "FAILED:"


def write_mesh_file(file: Path, block: str, mesh: dict) -> None:
    """Keep a mesh, as `hydrogen.fem.view.preview_mesh` gives it."""
    rest = {k: v for k, v in mesh.items() if k not in _ARRAYS}
    part = file.with_suffix(f".{os.getpid()}.part")
    with open(part, "wb") as f:
        np.savez(f, rest=json.dumps({"block": block, **rest}),
                 **{k: mesh[k] for k in _ARRAYS})
    part.replace(file)


def read_mesh_file(file: Path) -> tuple[str, dict] | None:
    """``(block, mesh)``, or None if the file is missing or damaged."""
    try:
        with np.load(file) as d:
            mesh = {**json.loads(str(d["rest"])), **{k: d[k] for k in _ARRAYS}}
        file.touch()                         # the least recently used go first
        return mesh.pop("block"), mesh
    except Exception:  # noqa: BLE001 - whatever is wrong with it: made again
        return None


def main() -> int:
    def say(text):
        print(text, flush=True)

    spec = json.load(sys.stdin)
    os.environ["HYDROGEN_MESH_PROGRESS"] = "1"
    try:
        from ..describe import describe_only
        from ..serialization import from_dict
        from ..serialization.registry import is_external_block_type
        (name, component), = spec["components"].items()
        if not is_external_block_type(component["type"]):
            with describe_only():
                model = from_dict(spec)
            model[name].prepare(say)
            say("Done")
            return 0
        say("Loading the FEM libraries")
        model = from_dict(spec)
        from ..fem.view import preview_mesh
        block, mesh = next(iter(preview_mesh(model, say).items()))
        say("Writing the preview")
        write_mesh_file(Path(sys.argv[1]), block, mesh)
        say("Done")
        return 0
    except Exception as exc:  # noqa: BLE001 - shown to the user
        say(FAILED + " " + str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
