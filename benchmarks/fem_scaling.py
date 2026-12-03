"""Scaling benchmark: FEM heat battery x 1-D air pipes, monolithic coupling.

A sand block with ``M`` parallel axial bores; every bore is split into ``S``
conformal patches (ring curves on the bore surface) and coupled patch-by-patch
to its own `SegmentedChannel` air pipe (CoolProp) with ``S`` segments:

    couplings = M * S            elements ~ (block volume) / h^3

Physics as in `tutorials/fem_sand_battery.py`: nonlinear sand (k(T), cp(T),
energy-conserving ``D(m.H(T))``), uniform heater, Robin loss on the outer
faces.  After ``initialise()`` the run takes ``N`` FIXED Crank-Nicolson steps
of ``dt`` -- every configuration does the same amount of time stepping, so the
per-step costs are comparable across sizes.

Reported (rank 0): mesh / instantiate / initialise time, per-step wall time
split into field residual, field Jacobian, FEM outputs, 1-D model (hydrogen
residual + Jacobian), coupling-matrix build, linear solve; Newton and Krylov
iterations; peak memory (max over ranks).

    # one configuration (JSON line on stdout)
    pixi run python benchmarks/fem_scaling.py run --bores 4 --segments 8 --h 0.04
    OMP_NUM_THREADS=1 pixi run mpirun -n 4 python benchmarks/fem_scaling.py run ...

    # sweeps: each configuration in fresh processes -- a timing pass (median of
    # --repeats uninstrumented runs, warm caches) plus one profile pass
    # (tracemalloc, PETSc event log; --no-profile skips it), optional --cold
    # (empty caches: first-run experience) and --cprofile; table + CSV + history
    pixi run python benchmarks/fem_scaling.py sweep --h 0.08 0.05 0.035 --bores 4 --segments 8
    pixi run python benchmarks/fem_scaling.py sweep --h 0.05 --bores 1 4 16 --segments 8 32
    pixi run python benchmarks/fem_scaling.py sweep --h 0.035 --bores 4 --segments 8 --ranks 1 2 4
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _bench import add_pass_args, child, mesh_dir, passes_from, python_cmd, run_passes  # noqa: E402

# geometry [m]
H = 1.0            # block height = pipe length
PITCH = 0.12       # bore spacing
MARGIN = 0.10      # block edge to the outer bore centres
R_BORE = 0.02
T_START = 293.15
M_AIR = 0.003      # kg/s per pipe
P_HEAT_PER_BORE = 600.0   # W


def make_air(kind="bicubic"):
    """Air medium: CoolProp ``bicubic`` (BICUBIC&HEOS), plain ``heos``, or a
    `TabulatedMedium` spline surrogate over HEOS (``tabulated``) or over
    BICUBIC (``tabulated-bicubic``)."""
    from hydrogen import CoolPropMedium, TabulatedMedium
    backend = "HEOS" if kind in ("heos", "tabulated") else "BICUBIC&HEOS"
    air = CoolPropMedium("air", disable_warnings=True, backend=backend,
                         scalar_cache_maxsize=20000)
    if kind.startswith("tabulated"):
        p_rng = (0.8e5, 1.3e5)   # ambient inlet + channel pressure drop
        h_rng = (float(air.eval_h_pT(p_rng[1], T_START - 40.0)),
                 float(air.eval_h_pT(p_rng[0], T_START + 700.0)))
        air = TabulatedMedium(air, p_range=p_rng, h_range=h_rng)
    return air


def _layout(bores):
    nx = math.ceil(math.sqrt(bores))
    ny = math.ceil(bores / nx)
    centres = [(MARGIN + (k % nx) * PITCH, MARGIN + (k // nx) * PITCH) for k in range(bores)]
    LX = 2 * MARGIN + (nx - 1) * PITCH
    LY = 2 * MARGIN + (ny - 1) * PITCH
    return centres, LX, LY


def block_mesh(model, bores, segments, h):
    """gmsh script of the storage block (run once, in a separate process, by
    `FEMMesh.from_gmsh`; the result is cached under local_results/meshes)."""
    import gmsh
    centres, LX, LY = _layout(bores)
    occ = model.occ
    box = occ.addBox(0, 0, 0, LX, LY, H)
    holes = [(3, occ.addCylinder(x, y, 0, 0, 0, H, R_BORE)) for x, y in centres]
    out, _ = occ.cut([(3, box)], holes)
    rings = [(1, occ.addCircle(x, y, k * H / segments, R_BORE))
             for x, y in centres for k in range(1, segments)]
    occ.fragment(out, rings)
    occ.synchronize()
    vols = [t for _, t in model.getEntities(3)]
    model.addPhysicalGroup(3, vols, 1, name="sand")
    bore_s = {b: [] for b in range(bores)}
    outer = []
    for dim, tag in model.getBoundary([(3, v) for v in vols], oriented=False, combined=True):
        xmin, ymin, _z0, xmax, ymax, _z1 = model.getBoundingBox(dim, tag)
        cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        hit = [b for b, (x, y) in enumerate(centres)
               if abs(cx - x) < 1e-6 and abs(cy - y) < 1e-6
               and xmax - xmin < 2 * R_BORE + 1e-6]
        (bore_s[hit[0]] if hit else outer).append(tag)
    for b, tags in bore_s.items():
        model.addPhysicalGroup(2, tags, 100 + b, name=f"bore{b}")
    model.addPhysicalGroup(2, outer, 99, name="outer")
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", h)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", h / 3)
    f = model.mesh.field
    dist = f.add("Distance")
    f.setNumbers(dist, "SurfacesList", [t for ts in bore_s.values() for t in ts])
    # 20 samples per surface direction: same mesh as 60 (57.1k vs 57.2k cells
    # at 256 couplings), 3x faster meshing, a third of the mesher's memory
    f.setNumber(dist, "Sampling", 20)
    thr = f.add("Threshold")
    f.setNumber(thr, "InField", dist)
    f.setNumber(thr, "SizeMin", h / 2)
    f.setNumber(thr, "SizeMax", h)
    f.setNumber(thr, "DistMin", 0.005)
    f.setNumber(thr, "DistMax", 0.05)
    f.setAsBackgroundMesh(thr)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    model.mesh.generate(3)


def build(bores, segments, h, solver, jacobian, fast_math, ksp=None, medium="bicubic"):
    import numpy as np
    import ufl

    from hydrogen import Model
    from hydrogen.components.thermofluid.flow import AmbientInlet, SegmentedChannel
    from hydrogen.fem import AlongPath, FEMMesh, FEMModel, Field, Material, PointProbe

    air = make_air(medium)
    centres, LX, LY = _layout(bores)
    volume = (LX * LY - bores * math.pi * R_BORE**2) * H

    class Sand(Material):
        rho = 1600.0

        def k(self, T):
            return 0.25 + 3.0e-4 * (T - 273.15)

        def cp(self, T):
            return 750.0 + 0.40 * (T - 273.15)

    class Block(FEMModel):
        def declare_mesh(self, comm):
            # meshed once (separate process), then read in parallel
            path = mesh_dir(_ROOT / "local_results" / "meshes") / \
                f"fem_scaling_b{bores}_s{segments}_h{h:g}"
            return FEMMesh.from_gmsh(block_mesh, path, comm, args=(bores, segments, h))

        def declare_materials(self):
            return {"sand": Sand()}

        def declare_fields(self):
            return {"T": Field(initial=T_START)}

        def declare_components(self):
            self.add_parameter("h_ext", 5.0, "W/m2/K")
            self.add_parameter("T_amb", T_START, "K")
            self.add_parameter("P_heat", P_HEAT_PER_BORE * bores, "W")
            for b, (x, y) in enumerate(centres):
                self.add_interface_bundle(
                    f"bore{b}", surface=f"bore{b}", T_init=T_START,
                    partition=AlongPath([[x, y, 0.0], [x, y, H]], segments))

        def declare_residual(self, f, v, m, D, dx, p):
            T = f.T
            g = ufl.grad
            return ((m.rho * D(m.H(T)) * v.T + m.k(T) * ufl.inner(g(T), g(v.T))) * dx()
                    - (p.P_heat / volume) * v.T * dx()
                    + self.robin(T, v.T, h=p.h_ext, T_inf=p.T_amb, on="outer"))

        def declare_outputs(self, f, m, dx, ds, p):
            # in the sand halfway between the first bore and the block edge
            probe = (centres[0][0] - 0.5 * MARGIN, centres[0][1], 0.5 * H)
            return {"T_core": PointProbe(f.T, probe),
                    "E_stored": m.rho * m.H(f.T) * dx(),
                    "Q_loss": p.h_ext * (f.T - p.T_amb) * ds("outer")}

    class Plant(Model):
        def declare_components(self):
            for b in range(bores):
                self.add_component(f"in{b}", AmbientInlet(air, p_ambient=101325, T_ambient=T_START,
                                                          m_flow=M_AIR, D=2 * R_BORE))
                self.add_component(f"pipe{b}", SegmentedChannel(
                    air, D=2 * R_BORE, L=H, epsilon=1e-5, z_in=0, z_out=H, N=segments,
                    heat_port=True))
            self.add_component("block", Block(jacobian=jacobian, linear_solver=solver,
                                              fast_math=fast_math, ksp_options=ksp))

        def declare_equations(self):
            for b in range(bores):
                self.connect(self[f"in{b}"].ports["outlet"], self[f"pipe{b}"].ports["inlet"])
                for a, c in zip(self[f"pipe{b}"].segment_wall_ports,
                                self["block"].bundle_ports(f"bore{b}")):
                    self.connect(a, c)
            return []

    return Plant, air


def run(args):
    """One configuration in one benchmark pass (see `benchmarks/_bench.py`):
    timing / cold passes are uninstrumented; the profile pass adds the PETSc
    event log, tracemalloc and peak memory."""
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    ev_names = ("KSPSolve", "PCSetUp", "PCApply", "MatLUFactorSym", "MatLUFactorNum",
                "MatSolve", "MatMult", "MatConvert", "MatTranspose")
    with child(mpi_comm=comm) as b:
        for k, v in {"bores": args.bores, "segments": args.segments,
                     "couplings": args.bores * args.segments, "h": args.h,
                     "ranks": comm.size, "solver": args.solver, "jacobian": args.jacobian,
                     "steps": args.steps, "dt": args.dt, "fast_math": args.fast_math,
                     "medium": args.medium}.items():
            b.put(k, v)
        if b.profiling:
            from petsc4py import PETSc

            def ev_times():
                return {n: PETSc.Log.Event(n).getPerfInfo()["time"] for n in ev_names}
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink):
            with b.phase("mesh"):
                Plant, air = build(args.bores, args.segments, args.h, args.solver,
                                   args.jacobian, args.fast_math,
                                   json.loads(args.ksp) if args.ksp else None, args.medium)
                plant = Plant()
                plant["block"]._ext_build()          # mesh (cached file) + forms
            with b.phase("instantiate"):
                plant.instantiate(aditional_modules=air.modules, max_remove_trival_passes=5)
            with b.phase("initialise"):
                plant.initialise()
            blk = plant["block"]
            blk.reset_stats()
            ev0 = ev_times() if b.profiling else None
            with b.phase("steps"):
                for _ in range(args.steps):
                    plant.solve_dae_step(args.dt, raise_on_no_convergence=True)
                    plant.next_step()
            ev1 = ev_times() if b.profiling else None
        s = blk.stats
        c = plant._ext_newton.stats
        msh = blk.mesh
        per = 1.0 / args.steps
        build_coupling = c["t_build"] - s["t_residual"] - s["t_jacobian"]
        vals = {
            "cells": msh.topology.index_map(msh.topology.dim).size_global,
            "dofs": sum(V.dofmap.index_map.size_global for V in blk._V.values()),
            "n_1d": plant.n_v,
            "t_step": b.phases["steps"] * per,
            "newton_per_step": c["iterations"] * per,
            "ksp_per_solve": c["ksp_its"] / max(c["iterations"], 1),
            "factorisations_per_step": c["factorisations"] * per,
            "t_residual": s["t_residual"] * per, "t_jacobian": s["t_jacobian"] * per,
            "t_outputs": s["t_outputs"] * per, "t_1d": c["t_1d"] * per,
            "t_coupling_build": build_coupling * per, "t_linear": c["t_solve"] * per,
            "sys_fallback": c.get("sys_fallback", 0),
            "sys_recoveries": c.get("sys_recoveries", 0),
            "T_core": plant.state_value("Plant.block.T_core"),
        }
        vals["t_other"] = vals["t_step"] - sum(vals[k] for k in (
            "t_residual", "t_jacobian", "t_outputs", "t_1d", "t_coupling_build", "t_linear"))
        for k, v in vals.items():
            b.put(k, v)
        if b.pass_ == "timing" and "HYDROGEN_BENCH_PASS" not in os.environ \
                and comm.rank == 0:
            row = {**b.values, **vals, "ranks": comm.size,
                   **{f"t_{k}": v for k, v in b.phases.items()}}
            _report([row], {k: getattr(args, k) for k in
                            ("bores", "segments", "h", "solver", "medium", "steps", "dt")},
                    note="Single run (`fem_scaling.py run`), not a median.")
        if b.profiling:
            # PETSc event times (max over ranks) per step
            for n in ev_names:
                b.put("ev_" + n, comm.allreduce(ev1[n] - ev0[n], op=MPI.MAX) * per)


_COLS = [("ranks", "{:>3}"), ("cells", "{:>8}"), ("dofs", "{:>7}"), ("couplings", "{:>5}"),
         ("n_1d", "{:>6}"), ("t_instantiate", "{:>7.1f}"), ("t_step", "{:>7.2f}"),
         ("newton_per_step", "{:>5.1f}"), ("ksp_per_solve", "{:>5.1f}"),
         ("t_residual", "{:>6.3f}"), ("t_jacobian", "{:>6.3f}"), ("t_outputs", "{:>6.3f}"),
         ("t_1d", "{:>6.3f}"), ("t_coupling_build", "{:>6.3f}"), ("t_linear", "{:>6.3f}"),
         ("t_other", "{:>6.3f}"), ("t_mesh", "{:>6.1f}"), ("peak_rss_mb", "{:>7.0f}"),
         ("peak_rss_total_mb", "{:>7.0f}")]
_HEAD = ["rk", "cells", "dofs", "cpl", "n_1d", "inst[s]", "step[s]", "Nwt", "KSP",
         "resid", "jac", "outp", "1-D", "cplbld", "linsol", "other", "build", "RSSmax",
         "RSSsum"]


_REPORT_COLS = [
    ("ranks", "Ranks", None), ("couplings", "Couplings", None), ("cells", "Cells", None),
    ("dofs", "FEM dofs", None), ("n_1d", "1-D unknowns", None),
    ("t_instantiate", "Instantiate [s]", "{:.1f}"), ("t_step", "Step [s]", "{:.3f}"),
    ("newton_per_step", "Newton its/step", "{:.1f}"), ("ksp_per_solve", "Krylov its/solve", "{:.1f}"),
    ("t_residual", "Field residual [s]", "{:.3f}"), ("t_jacobian", "Field Jacobian [s]", "{:.3f}"),
    ("t_1d", "1-D model [s]", "{:.3f}"), ("t_linear", "Linear solve [s]", "{:.3f}"),
    ("peak_rss_mb", "Peak RSS/rank [MB]", "{:.0f}"), ("T_core", "T_core [K]", "{:.3f}")]


def _report(rows, config, note=""):
    from benchmarks._report import Report
    with Report("fem_scaling", "FEM heat battery coupled to 1-D air pipes: scaling",
                purpose="A sand block with parallel bores, each coupled patch by patch "
                        "to its own 1-D air pipe, solved monolithically (`FEMModel` + "
                        "hydrogen 1-D).  Build, instantiate and per-step cost against "
                        "mesh size, number of couplings and MPI ranks.  Step times split "
                        "into field residual / Jacobian, 1-D model and linear solve.",
                config=config) as rep:
        rep.table("Configurations (timing pass: median of uninstrumented runs)", rows,
                  _REPORT_COLS, note=note)
        if rows:
            big = max(rows, key=lambda r: (r.get("couplings", 0), r.get("cells", 0)))
            rep.metric(f"step time, {big.get('couplings')} couplings, {big.get('ranks')} "
                       f"rank(s)", big.get("t_step"), "s", "{:.3f}")
            rep.metric("instantiate time, same case", big.get("t_instantiate"), "s", "{:.1f}")
            tc = [r["T_core"] for r in rows if isinstance(r.get("T_core"), float)]
            same = {}
            for r in rows:
                same.setdefault((r.get("h"), r.get("bores"), r.get("segments")), set()).add(
                    round(r.get("T_core", float("nan")), 6))
            rep.check("same T_core across rank counts for each configuration",
                      all(len(v) == 1 for v in same.values()),
                      f"{len(tc)} runs")


def _table(rows):
    widths = [max(len(h), 7) for h in _HEAD]
    lines = ["  ".join(h.rjust(w) for h, w in zip(_HEAD, widths))]
    for r in rows:
        lines.append("  ".join((f.format(r[k]) if isinstance(r.get(k), (int, float)) else "-")
                               .rjust(w) for (k, f), w in zip(_COLS, widths)))
    return "\n".join(lines)


def sweep(args):
    """Every configuration in fresh processes, per pass (`benchmarks/_bench.py`):
    the table shows the timing pass (median of ``--repeats`` uninstrumented
    runs); profile-pass extras (Python heap, PETSc events) and the cold pass go
    to the CSV / history."""
    out_dir = _ROOT / "local_results" / "benchmarks" / "fem_scaling"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    csv_path = out_dir / f"sweep_{stamp}.csv"
    history = out_dir / "history.jsonl"
    prof_dir = out_dir / f"prof_{stamp}" if args.cprofile else None
    passes = passes_from(args)
    rows, all_rows = [], []
    for h, bores, segs, ranks in itertools.product(args.h, args.bores, args.segments, args.ranks):
        child_args = ["run", "--h", h, "--bores", bores, "--segments", segs,
                      "--steps", args.steps, "--dt", args.dt, "--solver", args.solver,
                      "--jacobian", args.jacobian, "--medium", args.medium]
        if args.fast_math:
            child_args.append("--fast-math")
        if args.ksp:
            child_args += ["--ksp", args.ksp]
        t0 = time.perf_counter()
        try:
            res = run_passes(python_cmd(Path(__file__).resolve(), *child_args, ranks=ranks),
                             config={"h": h, "bores": bores, "segments": segs, "ranks": ranks},
                             passes=passes, repeats=args.repeats, history=history,
                             timeout=args.timeout, cprofile_dir=prof_dir)
        except RuntimeError as exc:
            print(f"FAILED h={h} bores={bores} segments={segs} ranks={ranks} "
                  f"({time.perf_counter() - t0:.0f} s):\n{str(exc)[-1500:]}", flush=True)
            continue
        row = res["timing"]
        rows.append(row)
        extra = []
        if "cold" in res:
            extra.append(f"cold: build {res['cold']['t_mesh']:.1f} s, "
                         f"inst {res['cold']['t_instantiate']:.1f} s")
        if "profile" in res:
            pr = res["profile"]
            extra.append(f"profile: py heap {pr.get('py_heap_peak_mb', float('nan')):.0f} MB, "
                         f"KSPSolve {pr.get('ev_KSPSolve', float('nan')):.3f} s/step")
        print((_table([row]).splitlines()[-1] if len(rows) > 1 else _table([row]))
              + ("   [" + "; ".join(extra) + "]" if extra else ""), flush=True)
        all_rows += list(res.values())
        keys = list(dict.fromkeys(k for r in all_rows for k in r))
        with csv_path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(all_rows)
    print(f"\ntimes in seconds (timing pass: median of {args.repeats} uninstrumented runs, "
          f"warm caches); CSV (all passes): {csv_path}; history: {history}")
    _report(rows, {"h": args.h, "bores": args.bores, "segments": args.segments,
                   "ranks": args.ranks, "solver": args.solver, "medium": args.medium,
                   "steps": args.steps, "repeats": args.repeats},
            note=f"All passes in `{csv_path}`.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--steps", type=int, default=10)
    common.add_argument("--dt", type=float, default=600.0)
    common.add_argument("--solver", default="krylov", choices=("krylov", "direct"))
    common.add_argument("--jacobian", default="adaptive",
                        choices=("newton", "step", "frozen", "adaptive"))
    common.add_argument("--fast-math", action="store_true")
    common.add_argument("--medium", default="bicubic",
                        choices=("bicubic", "heos", "tabulated", "tabulated-bicubic"))
    common.add_argument("--ksp", default="", help="JSON dict of ksp_options")
    r = sub.add_parser("run", parents=[common])
    r.add_argument("--bores", type=int, default=4)
    r.add_argument("--segments", type=int, default=8)
    r.add_argument("--h", type=float, default=0.05)
    s = sub.add_parser("sweep", parents=[common])
    s.add_argument("--bores", type=int, nargs="+", default=[4])
    s.add_argument("--segments", type=int, nargs="+", default=[8])
    s.add_argument("--h", type=float, nargs="+", default=[0.05])
    s.add_argument("--ranks", type=int, nargs="+", default=[1])
    s.add_argument("--timeout", type=float, default=3600.0)
    add_pass_args(s)
    args = ap.parse_args(argv)
    (run if args.cmd == "run" else sweep)(args)


if __name__ == "__main__":
    main()
