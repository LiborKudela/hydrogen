"""Subprocess driver for the MPI tests (run under mpirun).

    python -m tests.fem._mpi_driver slab [solver]  -> prints JSON {Q, probe, steps}
    python -m tests.fem._mpi_driver pipe <solver|nested> [dist] -> CoolProp pipe + FEM wall
    python -m tests.fem._mpi_driver bores <solver> <dist 0|1> -> 4 bores x 4 segments
    python -m tests.fem._mpi_driver save  <dir>    -> heater rig, checkpoint at 6 steps
    python -m tests.fem._mpi_driver load  <dir>    -> restart, 6 more steps
    python -m tests.fem._mpi_driver meshload <dir> -> FEMMesh.load: cells, areas
    python -m tests.fem._mpi_driver meshgmsh <dir> -> FEMMesh.from_gmsh under MPI
    python -m tests.fem._mpi_driver fvslab <n> <dir> -> DG0 FV slab, mesh saved/loaded
    python -m tests.fem._mpi_driver twoblocks <solver> -> two FEM blocks in series
    python -m tests.fem._mpi_driver iface -> patched Robin interface (sum of flows)
"""

from __future__ import annotations

import json
import sys

from mpi4py import MPI

from hydrogen.fem import load_checkpoint, save_checkpoint

from .models import HeaterRig, SlabPlant


def main(argv):
    comm = MPI.COMM_WORLD
    what = argv[0]
    out = {}
    if what == "iface":
        import contextlib
        import io

        from .test_fem_interfaces import MultiPlant, _steady
        with contextlib.redirect_stdout(io.StringIO()):
            m = MultiPlant()
            m.instantiate(lambda_cache_dir=False)
            m.initialise()
            _steady(m)
        out = {"Q": sum(m.state_value(f"MultiPlant.slab.cold_side_Q_dot_{i}") for i in range(4))}
    if what in ("fvslab", "twoblocks"):
        import contextlib
        import io

        from hydrogen.fem import FEMMesh

        from .models import L
        from .probe_models import FVPlant, TwoBlocks
        with contextlib.redirect_stdout(io.StringIO()):
            if what == "fvslab":
                n = int(argv[1])
                fm = FEMMesh.box(comm, (0, 0, 0), (L, 0.1, 0.1), (n, 1, 1), cell="hexahedron")
                import numpy as np
                fm.tag_surface("hot", lambda x: np.isclose(x[0], 0.0))
                fm.tag_surface("cold", lambda x: np.isclose(x[0], L))
                fm.save(argv[2])
                m, qname = FVPlant(n=n, mesh_dir=argv[2]), "FVPlant.slab.cold_side_Q_0"
            else:
                m, qname = TwoBlocks(linear_solver=argv[1]), "TwoBlocks.b.contact_Q_0"
            m.instantiate(lambda_cache_dir=False)
            m.initialise()
            m.set_scheme_coeffs(1.0, 0.0, 1.0, 0.0)
            for _ in range(30):
                m.solve_dae_step(5e6)
                m.next_step()
        out = {"Q": m.state_value(qname)}
    if what in ("meshload", "meshgmsh"):
        from .test_fem_mesh_io import _area
        from hydrogen.fem import FEMMesh
        if what == "meshgmsh":
            from ._mesh_build import plate_with_hole
            fm = FEMMesh.from_gmsh(plate_with_hole, argv[1], comm, kwargs={"h": 0.15})
        else:
            fm = FEMMesh.load(argv[1], comm)
        imap = fm.mesh.topology.index_map(3)
        out = {"cells": imap.size_global, "hole": _area(fm, "hole"),
               "outer": _area(fm, "outer"),
               "ghosts": comm.allreduce(imap.num_ghosts)}
    if what == "pipe":
        # quasi-steady CoolProp pipe + transient steel wall, monolithic coupling
        from hydrogen import CoolPropMedium

        from . import test_fem_multiphysics as mp
        mp.AIR = CoolPropMedium("air", disable_warnings=True, backend="BICUBIC&HEOS",
                                scalar_cache_maxsize=1000)
        kw = {"linear_solver": argv[1]} if len(argv) > 1 and argv[1] != "nested" \
            else {"coupling": "nested"}
        if len(argv) > 2 and argv[2] == "dist":
            kw["distribute_1d"] = True
        m = mp.HotGasPipe(**kw)
        m.instantiate(aditional_modules=mp.AIR.modules, max_remove_trival_passes=5,
                      lambda_cache_dir=False)
        m.initialise()
        m.run(stop_time=300.0, strategy="tr_bdf2", dt=5.0, dt_max=60.0)
        out = {"T": [m.state_value(f"HotGasPipe.wall.bore_T_{i}") for i in range(mp.N_SEG)],
               "Q_loss": m.state_value("HotGasPipe.wall.Q_loss"),
               "steps": len(m.record["time"])}
    elif what == "bores":
        # several pipes (one connected 1-D component each) around one block
        import contextlib
        import io
        import os

        import numpy as np
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "benchmarks"))
        import fem_scaling as fs
        with contextlib.redirect_stdout(io.StringIO()):
            Plant, air = fs.build(4, 4, 0.06, argv[1], "adaptive", False, None, "bicubic")
            fs_block = Plant.declare_components

            def declare_components(self, _orig=fs_block):
                _orig(self)
                self["block"]._distribute_1d = bool(int(argv[2]))
            Plant.declare_components = declare_components
            m = Plant()
            m.instantiate(aditional_modules=air.modules, max_remove_trival_passes=5,
                          lambda_cache_dir=False)
            m.initialise()
            for _ in range(5):
                m.solve_dae_step(600.0, raise_on_no_convergence=True)
                m.next_step()
        c = m._ext_newton
        out = {"T_core": m.state_value("Plant.block.T_core"),
               "y": np.asarray(m.get_vars_values(), dtype=float).tolist(),
               "dist": bool(c._dist),
               "rows_local": comm.allgather(int(c._n_sys_local)),
               "fallback": c.stats.get("sys_fallback", 0),
               "fallback_reasons": [int(r) for r in c.stats.get("sys_fallback_reasons", [])],
               "ksp_its": c.stats.get("ksp_its", 0), "newton": c.stats.get("iterations", 0)}
    elif what == "slab":
        kw = {"linear_solver": argv[1]} if len(argv) > 1 else {}
        m = SlabPlant(n=(24, 3, 3), **kw)
        m.instantiate(lambda_cache_dir=False)
        m.initialise()
        m.run(stop_time=30000.0, dt=500.0,
              strategy=argv[2] if len(argv) > 2 else "tr_bdf2")
        out = {"Q": m.state_value("SlabPlant.slab.cold_side_Q_0"),
               "probe": m.state_value("SlabPlant.slab.T_probe"),
               "steps": len(m.record["time"])}
    elif what in ("save", "load", "ref"):
        m = HeaterRig()
        m.instantiate(lambda_cache_dir=False)
        if what == "load":
            load_checkpoint(m, argv[1])
        else:
            m.initialise()
            for _ in range(6):
                m.solve_dae_step(5.0)
                m.next_step()
            if what == "save":
                save_checkpoint(m, argv[1])
        for _ in range(6):
            m.solve_dae_step(5.0)
            m.next_step()
        out = {"t": m.get_t_value(), "E": m.state_value("HeaterRig.heater.E"),
               "I": m.state_value("HeaterRig.heater.I")}
    if comm.rank == 0:
        print("JSON" + json.dumps(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
