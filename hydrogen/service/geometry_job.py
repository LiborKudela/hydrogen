"""Build the geometry script of the geometry editor, in a process of its own.

``python -m hydrogen.service.geometry_job OUT`` reads ``{"language", "script",
"values"}`` from stdin and prints what it does line by line.  The mesh lands in
``OUT``, for `hydrogen.service.prepare_job.read_mesh_file`.

* ``"shapes"``: a script with one `hydrogen.fem.geometry.geometry` function;
* ``"gmsh"``: a script that defines ``build(model, name=default, ...)``, as
  `FEMMesh.from_gmsh` takes it: geometry, physical groups and mesh.

Before it builds, a line `PARAMETERS` + JSON lists what the script exposes.  The
script is run here and nowhere else, so whatever it does the UI survives.
"""

from __future__ import annotations

import inspect
import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

from .prepare_job import FAILED, write_mesh_file

__all__ = ["PARAMETERS", "LINE"]

#: first word of the line with the parameters of the script
PARAMETERS = "PARAMETERS:"
#: first word of the line with the number of the script's line that failed
LINE = "LINE:"


def _load(language, path):
    """(parameters, function of (gmsh model, values), function values -> channels)"""
    if language == "shapes":
        from ..fem.geometry import load_geometry
        script = load_geometry(path)
        about = [{"name": n, "value": script.defaults[n], "description": s.description,
                  "unit": s.unit, "min": s.min, "max": s.max}
                 for n, s in script.parameters.items()]
        return (about, lambda model, values: script(model, **values),
                lambda values: script.channels(**values))
    if language != "gmsh":
        raise ValueError(f"unknown script type {language!r}")
    space = {"__name__": "hydrogen_geometry_script", "__file__": str(path)}
    exec(compile(path.read_text(), str(path), "exec"), space)      # noqa: S102
    build = space.get("build")
    if not callable(build):
        raise ValueError("a GMSH script must define build(model, name=value, ...)")
    about = []
    for a in list(inspect.signature(build).parameters.values())[1:]:
        if isinstance(a.default, bool) or not isinstance(a.default, (int, float)):
            raise ValueError(f"build: parameter {a.name!r} needs a number as its default")
        about.append({"name": a.name, "value": a.default, "description": "", "unit": "",
                      "min": None, "max": None})
    return about, lambda model, values: build(model, **values), lambda values: {}


def _mesh_arrays(model, channels):
    """The mesh in gmsh as `hydrogen.fem.view.preview_mesh` gives one."""
    dim = model.getDimension()
    if dim not in (2, 3):
        raise ValueError("the script makes no solid (or flat) body")
    kind, per, simplex = {3: ("tetrahedron", 4, 4), 2: ("triangle", 3, 2)}[dim]
    tags, xyz, _ = model.mesh.getNodes()
    number = np.full(int(tags.max()) + 1 if len(tags) else 1, -1)
    number[tags.astype(np.int64)] = np.arange(len(tags))

    def elements(d, of_type, n):
        """Per named group: its elements, as rows of points."""
        for _, group in sorted(model.getPhysicalGroups(d)):
            name = model.getPhysicalName(d, group) or f"group_{group}"
            rows = [number[np.asarray(model.mesh.getElementsByType(of_type, e)[1], np.int64)]
                    for e in model.getEntitiesForPhysicalGroup(d, group)]
            yield name, np.concatenate([np.zeros(0, np.int64), *rows]).reshape(-1, n)

    regions = list(elements(dim, simplex, per))
    if not sum(len(c) for _, c in regions):
        raise ValueError(f"there is no mesh of {kind}s in a named region: the script must add a "
                         f"physical group of dimension {dim} and generate the mesh")
    cells = np.concatenate([c for _, c in regions])
    surfaces = list(elements(2, 2, 3)) if dim == 3 else []
    facets = np.concatenate([np.zeros((0, 3), np.int64), *(f for _, f in surfaces)])
    used, small = np.unique(cells, return_inverse=True)
    new = np.full(len(tags), -1)
    new[used] = np.arange(len(used))
    points = xyz.reshape(-1, 3)[used]
    facets = new[facets]
    patch, patches, at = np.full(len(facets), -1, np.int32), [], 0
    for name, f in surfaces:
        c = channels.get(name)
        if c is not None:
            axis = np.subtract(c.end, c.start) / c.length
            s = (points[new[f]].mean(axis=1) - c.start) @ axis / c.length
            patch[at:at + len(f)] = len(patches) + np.clip(
                (s * c.segments).astype(int), 0, c.segments - 1)
            patches += [{"bundle": name, "segment": i} for i in range(c.segments)]
        at += len(f)
    for i, p in enumerate(patches):
        a, b, c = points[facets[patch == i]].transpose(1, 0, 2)
        p["area"] = float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())
    return {"cell_type": kind, "points": points.astype(np.float32),
            "cells": small.reshape(cells.shape).astype(np.int32),
            "region": np.repeat(np.arange(len(regions)), [len(c) for _, c in regions]
                                ).astype(np.int32),
            "regions": [n for n, _ in regions], "dofs": {}, "copies": [],
            "facets": facets.astype(np.int32), "surfaces": [n for n, _ in surfaces],
            "surface": np.repeat(np.arange(len(surfaces)), [len(f) for _, f in surfaces]
                                 ).astype(np.int32),
            "patch": patch, "patches": patches}


def main() -> int:
    def say(text):
        print(text, flush=True)

    job = json.load(sys.stdin)
    with tempfile.TemporaryDirectory(prefix="hydrogen_geometry_") as folder:
        path = Path(folder).resolve() / "script.py"
        path.write_text(job["script"])
        try:
            say("Loading the FEM libraries")
            about, build, channels = _load(job["language"], path)
            say(PARAMETERS + json.dumps(about))
            known = {p["name"] for p in about}
            values = {k: v for k, v in job["values"].items() if k in known}
            import gmsh
            gmsh.initialize()
            gmsh.option.setNumber("General.Terminal", 1)
            say("Making the geometry")
            build(gmsh.model, values)
            say("Writing the preview")
            write_mesh_file(Path(sys.argv[1]), "geometry",
                            _mesh_arrays(gmsh.model, channels(values)))
            say("Done")
            return 0
        except BaseException as exc:  # noqa: BLE001 - shown to the user
            lines = [f.lineno for f in traceback.extract_tb(exc.__traceback__)
                     if f.filename == str(path)]
            if isinstance(exc, SyntaxError) and exc.filename == str(path):
                lines.append(exc.lineno)
                exc = f"{type(exc).__name__}: {exc.msg}"
            elif not isinstance(exc, ValueError) and type(exc) is not Exception:
                exc = f"{type(exc).__name__}: {exc}"
            if lines:
                say(f"{LINE}{lines[-1]}")
            say(f"{FAILED} " + " ".join(str(exc).split()))
            return 1


if __name__ == "__main__":
    sys.exit(main())
