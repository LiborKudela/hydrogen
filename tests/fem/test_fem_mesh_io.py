"""Mesh workflow: out-of-process gmsh meshing, cached parallel save / load."""

from __future__ import annotations

import math

import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI

from hydrogen.fem import FEMMesh

from ._mesh_build import plate_with_hole
from .test_fem_io_mpi import _run

HOLE_AREA = 2 * math.pi * 0.2 * 0.5          # lateral surface of the hole


def _area(fm, name):
    one = fem.Constant(fm.mesh, 1.0)
    ds = ufl.Measure("ds", domain=fm.mesh, subdomain_data=fm.facet_tags)
    loc = fem.assemble_scalar(fem.form(one * ds(fm.surface_tags(name))))
    return fm.mesh.comm.allreduce(loc, op=MPI.SUM)


def test_from_gmsh_meshes_once_and_reloads(tmp_path):
    marker = tmp_path / "ran"
    path = tmp_path / "plate"
    fm = FEMMesh.from_gmsh(plate_with_hole, path, kwargs={"h": 0.15, "marker": str(marker)})
    assert marker.read_text() == "1"
    assert set(fm.regions) == {"solid"} and {"hole", "outer"} <= set(fm.surfaces)
    assert abs(_area(fm, "hole") - HOLE_AREA) < 0.03 * HOLE_AREA
    n_cells = fm.mesh.topology.index_map(3).size_global
    # same key: cache reused, the script does not run again
    fm2 = FEMMesh.from_gmsh(plate_with_hole, path, kwargs={"h": 0.15, "marker": str(marker)})
    assert marker.read_text() == "1"
    assert fm2.mesh.topology.index_map(3).size_global == n_cells
    assert np.isclose(_area(fm2, "hole"), _area(fm, "hole"), rtol=1e-12)
    # different arguments: meshed again
    FEMMesh.from_gmsh(plate_with_hole, path, kwargs={"h": 0.2, "marker": str(marker)})
    assert marker.read_text() == "2"


def test_from_gmsh_reports_script_errors(tmp_path):
    import pytest
    with pytest.raises(RuntimeError, match="meshing failed"):
        FEMMesh.from_gmsh(plate_with_hole, tmp_path / "bad", kwargs={"h": "oops"})


def test_saved_mesh_loads_in_parallel_with_names(tmp_path):
    path = tmp_path / "plate"
    fm = FEMMesh.from_gmsh(plate_with_hole, path, kwargs={"h": 0.15})
    ref = {"cells": fm.mesh.topology.index_map(3).size_global,
           "hole": _area(fm, "hole"), "outer": _area(fm, "outer")}
    out = _run(3, "meshload", str(path))
    assert out["cells"] == ref["cells"]
    assert np.isclose(out["hole"], ref["hole"], rtol=1e-12)
    assert np.isclose(out["outer"], ref["outer"], rtol=1e-12)
    assert out["ghosts"] > 0              # shared-facet ghost cells exist


def test_from_gmsh_under_mpi(tmp_path):
    """Rank 0 starts the mesher from inside an MPI job; all ranks then load."""
    out = _run(2, "meshgmsh", str(tmp_path / "plate"))
    assert out["cells"] > 0 and abs(out["hole"] - HOLE_AREA) < 0.03 * HOLE_AREA
