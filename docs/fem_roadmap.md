# dolfinx blocks in hydrogen — roadmap

Order of work, spec/templates/diagnostics and the example catalogue: see
[`docs/fem_platform_plan.md`](fem_platform_plan.md).

Goal: any dolfinx-based model (FEM, DG, cell-centred FV) is a first-class
hydrogen block. A user picks a dolfinx model, gives a weak form (or a PDE in
conservation form), a mesh source, fields, materials, outputs and interfaces,
and connects it to 1-D models and to other dolfinx models. Everything is solved
in one monolithic Newton system per step, serially or under MPI.

This document lists where the backend stands and what remains, in the order we
intend to do it. The UI (model editor, mesh editor, AI-built models) sits on top
of phase 4 and is out of scope here.

## Status (2026-12-02, later)

Done in this round:

- **Scaling (A1-A7)**:
  - interface data on facet submeshes (one sparse operator per bundle);
  - FEM output rows share one SymPy class (template count constant in couplings);
  - outputs precomputed collectively, so distributed ranks evaluate only their own rows;
  - `Allgatherv` for the step, and additive Schwarz for the distributed 1-D block;
  - out-of-process gmsh meshing with a cached, parallel-read mesh (`FEMMesh.from_gmsh` / `save` / `load`) and shared-facet ghosts;
  - deferred build at `instantiate`;
  - rank-0 instantiate with broadcast to the other ranks.

  1024 couplings: build 97 -> 7 s, step 0.31 -> 0.15 s (1 rank) and 0.25 -> 0.08 s (4 ranks), memory about halved.
- **Phase 0 probes pass**:
  - DG0 finite volume (serial, and MPI on a loaded mesh);
  - two FEM blocks on non-matching meshes (direct, Krylov, MPI);
  - a vector elasticity bar;
  - Taylor-Hood Stokes in one coupled step.
- **Phase 1 generic interfaces** (`add_interface`) are in:
  - channels `Average` / `Mean` / `Integral` / `LocalFlux` / `Input` / `UniformFlux` / `Distributed`;
  - `port="auto"`;
  - `depth` / `axisymmetric` / `cross_section`;
  - FV helpers and `weak_dirichlet`.

Cluster runs (40-core box, at most 30 ranks; `local_results/benchmarks/cluster/`):

- coarse block, 16 to 4096 couplings:
  - build from the cached mesh 3.7-4.7 s at every size;
  - 4096 couplings: 1.45 s/step serial, 0.40 s on 30 ranks;
  - ~810 MB per rank;
  - identical T_core on 1-30 ranks, no fallbacks.
- 1.9M cells / 1024 couplings: 0.87 s/step on 16 ranks, 7.6 s build from the cached mesh.
- Re-run 2026-12-03 after shaped instantiate (`local_results/benchmarks/cluster/2026-12-03/`):
  - 4096 couplings: instantiate 93.6 -> 7.6 s on 1 rank, 125.8 -> 17.2 s on 30 ranks;
    1024 couplings: 22.4 -> 2.0 s (1 rank), 30.4 -> 4.2 s (30 ranks);
  - step times unchanged (4096: 1.45 s serial, 0.37 s on 30 ranks); ~720 MB per rank;
  - 1.9M cells / 1024 couplings: instantiate 3.4-4.2 s (was ~20 s), 0.86 s/step on
    16 ranks, 0.94 s on 30 (Krylov 12 -> 32 iterations);
  - identical T_core on 1-30 ranks for every size, no fallbacks.
- Limits now (see `docs/performance_plan.md`):
  - the 1-D Krylov block: iterations ~49 on 1-4 ranks, 92-100 on 8-30 ranks at
    4096 couplings (12 -> 42 already at 256); the linear solve is 0.28 of the
    0.37 s step on 30 ranks;
  - instantiate under MPI is ~2x the serial time (7.6 s vs 14-17 s).

Still open from below:

- phase 2 (conformal / mortar FEM-FEM interfaces beyond patches);
- phase 3 Navier-Stokes specifics (stabilisation, PCD/LSC fieldsplit, backflow, fluid port);
- phases 4-5;
- performance items (instantiate, 1-D Krylov block at high rank counts,
  TabulatedMedium extensions): see [`docs/performance_plan.md`](performance_plan.md).
  Instantiate since this status: 4096 couplings 43 -> 7.3 s locally (shaped
  equations); the cluster numbers above predate that.

## Where we were (2026-12-02)

Works today:

- `FEMModel` with user UFL residual (`declare_residual`), `D()` time
  derivatives on hydrogen's integrators (CN, implicit Euler, TR-BDF2, adaptive),
  several fields per model, any element (`Field(element=...)`), algebraic
  fields, regions / submeshes, named measures `dx` / `ds` / `dS`, materials,
  parameters, signal inputs, scalar-functional outputs and point probes.
- 3-D, 2-D and 1-D meshes (2-D covered by the Joule-heating test; 1-D interval
  checked by hand against the analytic slab).
- DG0 cell-centred finite volume: two-point fluxes over `dS` assemble and couple
  unchanged; exact to round-off on an orthogonal mesh, identical on 2 ranks
  (script: `local_results/fvm/fvm_slab.py`).
- Monolithic coupling to 1-D models, direct or Krylov solver, ILU fallback with
  recovery, distributed 1-D equations, field store (ParaView VTX) and
  checkpoints.
- Thermal interface bundles: per-patch T/Q ports, partitions `Whole`,
  `AlongPath`, `ByTags`, `ByFunction`.

Known limits:

- The interface is hard-wired: `ThermalPort_TQ`, output = patch average of one
  field, input = uniform flux Q/A. No other port types, no local flux laws.
- In 2-D / 1-D the interface "area" is a length / a point measure, so Q is per
  metre of depth / per m²; no depth, cross-section or axisymmetric (2πr) factor.
- Strong Dirichlet only (DOFs on facets) — not usable for DG0.
- Only scalar P1 fields are tested; vector, mixed and DG fields are untested.
  Two dolfinx models in one plant are supported by the coupler but untested.
- Field-level coupling between two dolfinx models does not exist (only through
  patch-averaged ports).
- Forms are built in the model constructor, before connections are known.

## Phase 0 — probe tests (find what breaks)

Small tests, each documenting one capability:

1. DG0 finite volume slab (from `local_results/fvm/fvm_slab.py`), serial and
   2 ranks; also on a gmsh tetrahedral mesh to check shared-facet ghosting.
2. Two `FEMModel` blocks in one plant, coupled through bundles (serial, MPI,
   direct and Krylov).
3. A vector field (linear elasticity) and a mixed field (Taylor–Hood Stokes)
   with point probes and functional outputs.
4. 2-D and 1-D meshes coupled to a 1-D pipe, with the unit convention checked.

Done when: each test passes or the failure is turned into a phase-1/2 item.

## Phase 1 — generic interfaces

Replace `add_interface_bundle` by a general interface declaration. An interface
is defined by **what it connects to** and maps the port's channels onto fields:

```python
self.add_interface(
    "wall", surface="bore", partition=AlongPath(path, n),
    port="auto",                      # resolved from the connected port's class
    potentials={"T": Average("T")},   # port across-variable  <- field
    flows={"Q_dot": LocalFlux(        # port flow  <-> field residual
        "T", lambda f, port: port.h * (f.T - port.T_wall))},
)
```

Channel mappings (per patch):

- **Potential outputs**
  - `Average(field)`: true area-weighted mean over the patch facets,
    `∫ u ds / ∫ ds`.
  - `Expression(ufl)`: any user functional, e.g. a face-value reconstruction for
    DG0 FV (`T_c - q d/k`).
- **Flow inputs** (port flow enters the field equation):
  - `UniformFlux(field)`: `Q/A` spread uniformly over the patch (today's
    behaviour).
  - `Distributed(field, weight)`: `Q * w / ∫ w ds`.
- **Flow outputs computed locally** (the flux law lives on the FEM side):
  - `LocalFlux(field, q)`: local flux `q(f, port, p, x, n)` is added to the
    residual on the patch facets, and the port flow is its facet-weighted sum
    `∫ q ds`.
  - `q` may use the local field values and any variable of the connected 1-D
    segment (wall temperature, heat-transfer coefficient, fluid temperature):
    a Robin condition `q = h (T_local - T_pipe)` is one line.
- **Several fields:** each channel names its field, so a multi-field model
  chooses per field which way it is coupled (e.g. T through a thermal port,
  φ through an electrical port).
- **Port classes:**
  - presets for thermal (T, Q), fluid (p, ṁ / ∫u·n), electrical (V, I) and
    signal ports;
  - `port="auto"` picks the class of the counterpart at connect time.
- **Dimension factors:** `depth=` for 2-D planar, `axisymmetric=True` (2πr
  weights in areas, averages and flows), `cross_section=` for 1-D, so port
  flows are always in physical units (W, kg/s, A).

Prerequisite: **deferred build**. Forms are compiled at `instantiate`, after
connections are known (needed for `port="auto"` and for flux laws that read
counterpart variables). Existing hooks stay unchanged.

Compatibility: `add_interface_bundle(...)` becomes a thin preset
(`Average` + `UniformFlux` on a thermal port); existing models and tests run
unchanged.

Done when: thermal bundle, Robin `LocalFlux`, multi-field, a fluid port and the
2-D/axisymmetric factors are tested against analytic cases; MPI and Krylov
covered.

## Phase 2 — dolfinx-to-dolfinx interfaces

Connecting interfaces of two dolfinx models:

- **Coupling modes:**
  - `patch`: today's mechanism, per-patch averages and flows. It is a mortar
    method with piecewise-constant multipliers; conservative, works on any
    meshes.
  - `conformal`: interface DOFs matched one-to-one; continuity imposed exactly
    on the trace. Only possible when the two traces coincide.
  - `mortar`: non-matching traces; an L2 projection onto a multiplier space on
    one side (mortar), conservative and stable. Built from dolfinx non-matching
    interpolation / projection matrices placed in the monolithic Jacobian.
  - `expression`: a local law across the interface,
    e.g. contact conductance `q = h_c (T_A - T_B^interp)`. No multipliers;
    works on non-matching meshes through interpolation of the other trace.
- **`mode="auto"`** detects conformity (trace vertices / facet midpoints
  coincide within a tolerance, same element on the trace) and falls back to
  `mortar`; the user can force any mode.
- Coupler work: off-diagonal FEM–FEM blocks in the bordered system and the
  fieldsplit layout for several FEM blocks.

Done when: two-block heat conduction across conformal and non-conformal
interfaces matches a single-mesh reference; contact conductance tested; MPI.

## Phase 3 — formulation building blocks

- `weak_dirichlet` / Nitsche helper (needed for DG and FV, optional for CG).
- FV helpers for DG0:
  - cell-centre field, centre–centre and centre–face distances;
  - two-point diffusive flux;
  - upwind advective flux.

  The skewed-mesh (non-orthogonal) error of the two-point flux is documented.
- Navier–Stokes, coupled (no pressure correction):
  - Taylor–Hood P2–P1;
  - skew-symmetric convection;
  - grad-div stabilisation; SUPG / PSPG or VMS when convection dominates;
  - TR-BDF2 / BDF2;
  - pressure as an algebraic field;
  - backflow stabilisation on open boundaries;
  - fluid port to 1-D pipes (pressure in as traction, ∫u·n out).
- Saddle-point solver: nested fieldsplit (velocity / pressure) inside the FEM
  split, PCD or LSC Schur preconditioner; MUMPS as fallback.
- Outputs:
  - field-valued outputs (profiles along a line, surface maps);
  - vector-field probes.
- Mesh sources: XDMF and meshio import alongside gmsh.

## Phase 4 — model description for UI and AI

- Declarative, serialisable model spec (JSON):
  - fields and elements;
  - weak form as UFL text, or PDE terms;
  - mesh source;
  - regions, materials and parameters;
  - BCs, interfaces and outputs;
  - solver options.

  It builds the same `FEMModel`; round-trips to and from Python.
- PDE-to-weak-form templates: the user gives storage, flux and source of a
  conservation law and picks a discretisation (CG, DG, DG0 FV); the backend
  writes the weak form.
- Validation with clear errors (units, missing BCs, unknown symbols), suitable
  for an editor and for AI-generated models.

## Phase 5 — generic array blocks

- Extract the non-dolfinx core of `FEMModel` into `ArrayModel`:
  - owns a vector of unknowns;
  - supplies residual, sparse Jacobian and sparsity pattern numerically;
  - same interfaces, coupling, solvers and MPI.

  `FEMModel` becomes the dolfinx implementation.
- Uses: large networks, state-space / reduced-order models, learned surrogates;
  fast instantiate regardless of size.

## Performance and infrastructure (in parallel)

Moved to [`docs/performance_plan.md`](performance_plan.md) (done, next steps,
measurements).  Not covered there: an adjoint / optimisation layer (planned,
not started).
