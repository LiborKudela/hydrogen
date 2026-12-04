"""Finite-element field models (FEniCSx / dolfinx) as first-class hydrogen models.

Optional: requires ``dolfinx`` (>= 0.11), ``petsc4py`` and ``mpi4py`` -- use the
project's pixi environment (``pixi install``).  Core hydrogen never imports this
package, so it keeps working (incl. on Windows) without the FEM stack.

Quick tour::

    from hydrogen.fem import FEMModel, Field, Material, FEMMesh, AlongPath

    class Slab(FEMModel):
        def declare_mesh(self, comm):
            fm = FEMMesh.box(comm, (0, 0, 0), (1, .1, .1), (40, 2, 2))
            fm.tag_surface("hot",  lambda x: np.isclose(x[0], 0))
            fm.tag_surface("cold", lambda x: np.isclose(x[0], 1))
            return fm
        def declare_materials(self):
            return {"all": Material(k=15.0, rho=7900.0, cp=500.0)}
        def declare_fields(self):
            return {"T": Field(initial=300.0)}
        def declare_components(self):
            self.add_interface_bundle("cold_side", surface="cold")
        def declare_residual(self, f, v, m, D, dx):
            T = f.T
            return (m.rho * m.cp * D(T) * v.T + m.k * ufl.inner(ufl.grad(T), ufl.grad(v.T))) * dx()
        def declare_dirichlet(self):
            return [("T", "hot", 400.0)]

See `hydrogen.fem.model` for the full hook list and the coupling math.
"""

from __future__ import annotations

try:
    import dolfinx as _dolfinx  # noqa: F401
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise ImportError(
        "hydrogen.fem needs dolfinx (FEniCSx). Install the FEM environment with "
        "`pixi install` in the hydrogen repository (dolfinx is not pip-installable)."
    ) from exc

from .materials import Material, MaterialView, sympy_to_ufl
from .interfaces import (Average, Distributed, Input, Integral, InterfacePort, LocalFlux,
                         Mean, UniformFlux)
from .mesh import FEMMesh
from .model import FEMModel, FEMSolveError, Field, PointProbe
from .partition import AlongPath, ByFunction, ByTags, Whole, helix_path
from .store import FieldStore, load_checkpoint, read_snapshot, save_checkpoint
from .spec import FEMSpecError, SpecFEM, validate_fem_spec
from .builder import FEMBuilder
from .options import OPTIONS as FEM_OPTIONS

__all__ = [
    "FEMModel", "Field", "PointProbe", "FEMSolveError",
    "Material", "MaterialView", "sympy_to_ufl",
    "FEMMesh",
    "Average", "Mean", "Integral", "LocalFlux", "Input", "UniformFlux", "Distributed",
    "InterfacePort",
    "AlongPath", "ByTags", "ByFunction", "Whole", "helix_path",
    "FieldStore", "read_snapshot", "save_checkpoint", "load_checkpoint",
    "SpecFEM", "FEMBuilder", "validate_fem_spec", "FEMSpecError", "FEM_OPTIONS",
]
