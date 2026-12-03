# Flexible FEM models, physics templates, diagnostics, array variables — plan

Goal: a backend in which a FEM model (alone, or coupled to 1-D models) is
described completely and declaratively -- every setting that affects
stability, accuracy or performance is visible and adjustable -- so a user in
the UI, or an AI agent working for the user, can build it from a physics
template, run it, and, when something fails, get a structured report with
concrete fixes.  Every template ships with an example, a verification test and
a benchmark, so progress is tracked and regressions are caught.

Related: `docs/fem_roadmap.md` (FEM capabilities, phases 2-5),
`docs/performance_plan.md` (speed work).  This plan sets the order for both
(section 8).

## 1. Principles

- **One description, two front ends.**  A serialisable *FEM spec* (dict/JSON)
  is the source of truth; the Python API builds the same spec.  `FEMModel`
  subclasses stay as the expert escape hatch and can be wrapped by a spec.
- **Every knob is named, typed, defaulted and explained.**  Each option carries
  its default, valid range, what it affects (stability / accuracy / speed /
  memory), when to change it, and where its value came from (default,
  template, user, agent).
- **Fail early, fail with a fix.**  Validate the spec before building; check
  physics/numerics before running; on failure return machine-readable cause
  codes with suggested spec patches -- never a bare `diverged`.
- **No silent fallbacks.**  Every automatic decision (solver fallback, quadrature
  raise, Jacobian reuse, distributed 1-D) is reported in the run record.
- **Same answers on 1 or N ranks, deterministic builds.**
- **Everything measured.**  Each template has verification (exact or
  manufactured solutions, convergence order), validation where data exist,
  and a benchmark report with tracked metrics.

## 2. The FEM spec

A FEM block in the system spec (next to the existing 1-D components in
`hydrogen/serialization`), with these sections:

| Section | Content | Examples of knobs |
|---|---|---|
| `domain` | mesh source and its preparation | gmsh script + args, file (`.msh`, XDMF, meshio), built-in box/rectangle/interval; refinement; partitioner, ghost mode; cached path |
| `regions` / `surfaces` | named cell and facet sets, groups, surface partitions | tag by function / physical group; `split_surface` patches |
| `fields` | unknowns | element family/degree/shape (CG, DG, DG0, vector, mixed Taylor-Hood), region, dynamic/algebraic, initial value, `atol` |
| `materials` | per-region properties | constants, expressions in fields/parameters, tabulated or CoolProp media evaluated at quadrature points (section 2.2) |
| `physics` | the residual | template instances (section 3) and/or raw terms: UFL text, or conservation-law terms (storage, flux, source) per field and region |
| `boundary` | BCs | Dirichlet (strong, weak/Nitsche, two-point), Neumann, Robin, periodic later; values from parameters/inputs/expressions |
| `interfaces` | coupling to 1-D models and other FEM blocks | existing `add_interface` channels; FEM-FEM mode `patch`/`conformal`/`mortar`/`expression`, `auto` detection |
| `outputs` | what comes back | functionals, probes (with component), profiles along lines, surface maps, field exports (VTX/XDMF) with cadence |
| `numerics` | discretisation choices | quadrature degree, stabilisation (SUPG/PSPG, grad-div, shock capturing, upwinding), time scheme per field class, mass lumping |
| `solver` | nonlinear and linear | Newton (line search, damping, max its, tolerances), Jacobian policy (`newton/step/frozen/adaptive`), linear: direct (MUMPS) or a **fieldsplit tree** (which fields in which block, Schur type, PC per block: AMG/ILU/ASM/LU, PCD/LSC), tolerances, fallbacks allowed |
| `parallel` | MPI | distribute 1-D, ranks hint, partition quality checks |
| `compile` | JIT | fast-math (off), optimisation flags, cache dir |
| `diagnostics` | monitoring level | preflight on/off, runtime monitors, what to record |

### 2.1 Option catalogue
One registry (`hydrogen/fem/options.py`) describing every option: type, units,
default, range/choices, `affects`, short explanation, "change when ...",
related cause codes.  Used for validation, UI forms (like `ParamSpec` for 1-D
components), the agent's JSON schema, and documentation (generated table).

### 2.2 Media in fields (prerequisite for real-fluid templates)
Properties of a `CoolPropMedium`/`TabulatedMedium` evaluated at quadrature
points on each Newton iterate (vectorised), values and derivatives fed to the
forms as quadrature-space coefficients; Jacobian contribution through the
derivatives.  Needs the `TabulatedMedium` robustness items of the performance
plan (MPI-safe cache, lazy range extension, critical-pressure windows).

### 2.3 Round trip and provenance
`FEMSpec -> FEMModel -> FEMSpec` round-trips; each value records its origin
(`default` / `template:<name>` / `user` / `agent`) so the UI can show what a
template filled and an agent can see what it changed.

## 3. Physics templates

A template is a function `(domain, regions, choices) -> spec fragment` plus
metadata.  It fills what it can know: fields and elements, weak form,
stabilisation, quadrature, time scheme, solver tree and preconditioners,
tolerances, typical scales (for variable scaling and `atol`), required
material data, offered interface ports, preflight checks with thresholds, and
output presets.  The user (or agent) overrides any of it; overrides are kept
when the template is re-applied.  Templates compose: different templates on
different regions, coupled by template-provided interface laws (e.g. fluid
template + solid template -> conjugate heat transfer).

Template catalogue, in the order capabilities allow (section 8):

| Template | Fields / elements | Solver preset | Preflight checks | Needs |
|---|---|---|---|---|
| Heat conduction (linear / nonlinear k(T), cp(T)) | T: P1/P2 | CG+AMG, `linear=auto` | Fourier number vs dt, missing BC on pure-Neumann | now |
| Heat, finite volume | T: DG0, two-point flux | AMG or ILU | mesh orthogonality (two-point error) | now |
| Phase change (enthalpy method) | T or H: P1, energy-conserving `D(H(T))` | Newton + line search, smaller dt | latent-heat smoothing width vs mesh | now (+2.2 for real media) |
| Joule heating (electro-thermal) | phi (region), T | fieldsplit phi / T | conductivity contrast, floating potential | now |
| Linear elasticity / thermo-elasticity | u: vector P1/P2 (+T) | AMG with rigid-body near-null space | rigid-body modes without BCs, locking (nu -> 0.5) | now (+near-null space) |
| Darcy / porous flow | p: P1 (or mixed RT later) | AMG | permeability contrast | now |
| Advection-diffusion (species, scalar transport) | c: P1+SUPG or DG0 upwind | GMRES+ILU/ASM | cell Peclet, CFL | now |
| Reactive transport (N species + reactions) | vector c | block ILU per point | stiffness (Damkohler), positivity | species field + reaction helpers |
| Stokes | (u,p): Taylor-Hood | Schur fieldsplit (LSC) or MUMPS | inf-sup pair, pressure null space | per-field fieldsplit |
| Incompressible Navier–Stokes | (u,p): TH + SUPG/PSPG/grad-div, BDF2 | Schur PCD/LSC | Re, cell Re, CFL, backflow on outlets | per-field fieldsplit, phase 3 |
| Natural convection (Boussinesq) | (u,p,T) | nested fieldsplit | Rayleigh number regime | NS |
| Conjugate heat transfer | fluid (u,p,T_f) + solid T_s | per-region blocks | interface conformity | phase 2 region coupling + NS |
| Real-fluid heat/flow (gas, water, H2) | as above + media | as above | property window vs state range | 2.2 |
| Compressible flow (Euler/NS, DG) | conserved vars, DG + Rusanov/HLLC | implicit, ILU/ASM | Mach, shock capturing | later |
| Electrostatics / magnetostatics (A-form, 2-D) | phi / A_z | AMG | gauge, permeability contrast | later, cheap |

## 4. Diagnostics with suggestions

One report format for 1-D and FEM (extends `Model.diagnose`): `severity`,
`cause_codes`, `summary`, and a list of findings
`{code, severity, where: {block, field, region, term, component}, message,
evidence: {...numbers...}, suggestions: [{action, spec_patch, rationale,
confidence}]}`.  `spec_patch` is a JSON patch against the spec, so an agent can
apply and re-run directly; the UI shows the same findings in plain language.

Three stages:

1. **Spec validation** (before build): types, units, ranges, unknown names,
   missing materials, incompatible element/quadrature, regions without fields,
   BCs on non-existent surfaces.  Errors point to the spec path.
2. **Preflight** (after build, before solve; cheap): mesh quality (aspect
   ratio, inverted cells, orthogonality for FV), dimensionless numbers per
   region from typical scales (Peclet, Reynolds, CFL, Fourier, Damkohler,
   Rayleigh) against the chosen stabilisation and dt, null spaces (pure
   Neumann, free rigid body, pressure level), inf-sup pairs, solver/fieldsplit
   consistent with fields, property windows covering the expected state range,
   memory estimate vs available.
3. **Runtime and post-mortem**: SNES/KSP converged reasons, stagnation vs
   divergence, Krylov iterations growing, fallbacks taken, NaN/Inf located by
   field and region (with the cells), residual norm per field and per physics
   term, worst dofs/cells, Jacobian reuse failures, step rejections and why
   (Newton vs error estimate); the existing 1-D findings (non-finite rows,
   singular structure, conditioning) for the 1-D part and the interface.

A **cause-code catalogue** (`docs/diagnostics.md`, generated from the code)
lists every code with its meaning, typical fixes and the test that triggers it.

## 5. Array variables (1-D)

- `ArrayVariable(n)`, `ArrayParameter(n)`, indexing `x[i]`, offsets `x[i-1]`,
  slices for boundary cells, `for_each(i in cells)` array equations.
- Ports on array elements (`x[0]`, `x[-1]`) and whole arrays (per-cell wall
  heat flux to a FEM interface bundle).
- Pipeline: an array equation is a shape plus an index table -- it enters the
  shaped instantiate (`hydrogen/shaped.py`) directly, no per-cell SymPy.
- Results and recording: array-valued variables with per-cell names; plots of
  profiles.
- First users: a new `ArrayPipe` (same physics as `SegmentedChannel`), heat
  exchanger, packed bed, battery string.  Verified against the existing
  segmented components (identical results).
- Later: `ArrayModel` (numeric residual/Jacobian blocks: surrogates, external
  codes), phase 5 of the FEM roadmap.

## 5a. System structure: hierarchy, labels, libraries, editors

Applies to 1-D and FEM alike; modelled on KiCad (hierarchical sheets, net
labels, symbol/footprint editors).  Goal: large systems stay readable and are
built from reusable, versioned blocks.

### Python and JSON
The spec (data, JSON on disk) is canonical: the UI and the agent only read and
write it.  Python is where physics is written: a fluent builder API produces
the same spec (anything built in Python saves to JSON and loads back
unchanged); custom terms and laws go into the spec as expressions parsed in a
restricted namespace (never `eval`); anything beyond that is **registered
code** -- a component class, material law or `FEMModel` subclass registered
under a name and version and referenced from the spec by name, with its
options declared in the catalogue so the UI and agent can still edit them.
The spec never contains executable Python.  A Python-built model opens in the
UI if all its parts are registered and its values encodable; otherwise the
codec names the part to register.

### Hierarchy (sheets)
- A composite is a **sheet**; its exposed ports are **sheet pins** (inline
  composites with `exposed_ports` already exist in the spec).
- **Sheet definitions** are reusable: defined once (own file or library),
  placed many times, with **sheet parameters** passed down from the parent
  (derived values inside via `ParameterExpression`).
- FEM blocks are ordinary sheet members.
- Hierarchical names everywhere (`pack.module_3.cold_plate.T_out`): results,
  plots, diagnostics, agent patches.

### Labels and nets
- **Local labels** (within a sheet), **hierarchical labels** (become sheet
  pins on the parent) and **global labels** (design-wide, e.g.
  `coolant_supply`), in addition to drawn wires.
- A **net resolution** step before instantiate collects all ports on one net
  (wires and labels), checks it and connects it.  Net names name the shared
  variables (`coolant_supply.T` in plots).
- Checks with clear messages: dangling label, single-member net, port domain
  or medium mismatch, flow-orientation conflict, several drivers on a signal
  net.
- N-way nets: thermal nets join any number of ports (equal T, heat flows sum
  to zero); signal nets have one driver and any number of readers.  **Fluid
  nets join at most two ports**; three or more is an error whose suggestion
  is to place an explicit junction component (mixing, or with losses).
  Automatically inserted mixing junctions may come later.

### Component libraries
- A library is a Python package of registered components, discovered through
  a Python entry point and shown in the UI catalog.
- Library metadata per component: category, symbol/icon, port placement on
  the symbol, documentation, version.
- The system file pins library versions (extends the existing `requires`
  block); a missing or incompatible library fails with a clear message.

### Component check API (backend of the component editor)
The UI gets a component editor (code pane + symbol pane, like KiCad's
symbol/footprint editors); the backend gives it, and the agent writing a
component, one call that runs on every save:
- builds a standalone harness (a boundary source on each port) and
  instantiates it;
- equation vs unknown balance and singular structure (`diagnose` findings);
- port completeness: units, flow orientation, required ports;
- cache-friendliness: structural flags declared, shared-parameter arguments in
  `_cache_key_params`, no numbers baked in where parameters belong;
- a smoke solve at default parameters, and a generated test skeleton;
- publish: add to a library with a version.

### Domain (CAD and meshing) contract
- A domain is geometry + mesh with **named regions and surfaces**, a version
  and a cache key, and dimensions as parameters.  FEM specs, interfaces and
  BCs refer only to those names, never to mesher tags.
- The mesher stays replaceable (gmsh now via `FEMMesh.from_gmsh` with
  `names.json`; CadQuery/OpenCASCADE or CAD import later); the CAD editor is a
  later UI decision.
- A changed dimension is a structural change (re-mesh, rebuild); a changed
  material value is not.

## 6. Tests, benchmarks and regression tracking

For every template and every example:

| Kind | What | Where / when |
|---|---|---|
| Verification | exact or manufactured solution; observed convergence order in h and dt | `tests/fem/templates/`, CI |
| Validation | published benchmark or measured data (references in the example) | benchmark reports |
| Performance | build, instantiate, per-step time, Newton/Krylov iterations, memory; dofs/s | `benchmarks/` via `_report.py`; smoke size in CI, large size on the cluster |
| MPI parity | 1 vs 2..4 ranks same results (and 1..30 on the cluster for large cases) | `tests/fem/_mpi_driver.py` |
| Diagnostics | every cause code triggered by a deliberately broken spec; suggestion applied -> run succeeds | `tests/diagnostics/` |
| Spec | validation errors, round trip, provenance, template re-apply keeps overrides | `tests/fem/spec/` |
| Examples | every tutorial runs (smoke size) | `tests/test_tutorials.py` |

Regression tracking: `reports.jsonl` already keeps every run; add
`benchmarks/compare.py` that compares the latest run of each benchmark with a
stored baseline and flags slowdowns over a threshold, changed iteration
counts, or failed checks -- run in CI on the smoke sizes and on the cluster for
the large ones.  Baselines updated deliberately (committed file).

## 7. Example catalogue

Three tiers per example where it makes sense: **smoke** (seconds, CI),
**standard** (a minute, the tutorial), **large** (cluster benchmark).

### 7.1 1-D only

| Example | Covers | Reference |
|---|---|---|
| Vessel filling (exists: `fill_vessel`) | basic transient, adaptive dt | analytic limits |
| Pipe tree (exists) | large networks, instantiate scaling | conservation |
| Boiler / two-phase (exists) | HEM, dome crossing | energy balance |
| Water / LN2 hammer (exists) | acoustic level, cavitation | DLR data |
| Control valve + PID (exists) | control blocks, events | — |
| Pump loop (exists), mixing junction (exists) | loops, flow reversal | conservation |
| H2 permeation (exists) | wall permeation | analytic |
| **Gas pipeline line pack** | compressible long pipe, demand swings, array variables | Osiadacz-type benchmark |
| **District heating network** | many pipes, delays, array pipes | measured/literature |
| **Counter-flow heat exchanger** | array variables, two streams, effectiveness | epsilon-NTU |
| **Hydrogen tank refuelling** | real gas heating, wall heat, 700 bar | SAE J2601 trends |
| **Refrigeration / heat-pump cycle** | two-phase loop, compressor, expansion valve | cycle COP |
| **CSTR chain / plug-flow reactor** | species, reactions, stiffness | analytic first-order |
| **Battery string thermal (lumped)** | array of cells, heat generation, cooling | lumped analytic |

### 7.2 FEM only

| Example | Template | Reference |
|---|---|---|
| Transient conduction in a plate | heat | analytic (series solution) |
| Nonlinear conduction k(T) | heat | manufactured solution |
| Stefan problem (melting slab) | phase change | Neumann analytic |
| Busbar Joule heating (exists as test) | Joule | energy balance |
| Cantilever / thermal stress | elasticity, thermo-elasticity | beam theory |
| Groundwater / porous flow | Darcy | analytic well |
| Pollutant plume | advection-diffusion (SUPG and FV) | Ogata-Banks / Gaussian |
| Two-species reactive transport | reactive transport | analytic first-order decay |
| Lid-driven cavity | Stokes, NS | Ghia et al. |
| Flow past a cylinder | NS | Schafer-Turek benchmark |
| Natural convection in a square cavity | Boussinesq | de Vahl Davis |
| Conjugate heat transfer channel | CHT | Nusselt correlations |
| Capacitor / electrostatics | electrostatics | analytic |

### 7.3 Combined 1-D + FEM

| Example | FEM part | 1-D part | Notes |
|---|---|---|---|
| Sand battery (exists) | nonlinear heat in sand | air pipes in bores | scaling benchmark |
| Borehole thermal storage | ground heat (2-D axisymmetric / 3-D) | U-tube pipe loops | long time scales, array pipes |
| PCM storage tank | phase change in PCM | heat-transfer-fluid pipes | latent heat + flow |
| Battery module cold plate | heat in cells (Joule source) | coolant channels | many couplings |
| Plate heat exchanger / cold plate | conduction in plate (3-D) | two fluid channels | counter-flow |
| Hydrogen tank wall during filling | axisymmetric wall/liner heat | tank gas + feed line | real gas |
| Electrolyser stack thermal | stack conduction + Joule | manifolds / coolant | electro-thermal |
| Packed-bed reactor | species + heat in bed | gas distribution pipes | reactive transport |
| Buried pipe freezing | soil phase change | pipe flow | Stefan + advection |
| CFD-in-the-loop (later) | NS in a mixing chamber | pipe network around it | fluid ports |

## 8. Phases and order (combined with the performance plan)

Each phase ends with its examples, tests and benchmark reports green, and the
plans updated.

| Phase | Content | Depends on |
|---|---|---|
| P0 | Cluster measurement of current code (running) | — |
| P1 | Performance fixes it points to (1-D Krylov block at many ranks, rank contention), small fillers (tearing analysis off by default, BLT decision) | P0 |
| F1 | **Spec foundation**: FEM spec + option catalogue + validation (wrap all existing `FEMModel` features, provenance, round trip); Python builder API, expressions in the spec, registered-code references; hierarchy (sheet definitions, sheet parameters), labels and net resolution (fluid nets two ports, explicit junctions), library references; domain contract (section 5a); regression `compare.py` | — |
| F2 | **Diagnostics framework**: unified report, preflight checks, runtime monitors, post-mortem, cause-code catalogue, failure-injection tests | F1 |
| F3 | **Templates v1 on existing capability**: heat (CG, FV), phase change, Joule, elasticity (+ near-null space), Darcy, advection-diffusion; their FEM-only examples, verification, benchmarks | F1, F2 |
| L1 | **Libraries and component check**: entry-point discovery, library metadata, version pinning; component check API (harness, balance, ports, cache-friendliness, smoke solve, test skeleton, publish) | F1, F2 |
| A1 | **Array variables** in 1-D (+ `ArrayPipe`, heat exchanger, gas pipeline examples) | shaped instantiate (done) |
| F4 | **Media in fields** + `TabulatedMedium` robustness; real-fluid heat; combined examples (sand battery on the spec, borehole, PCM tank, cold plate) | F3 |
| F5 | **Region-to-region and FEM-FEM interfaces** (roadmap phase 2); conjugate heat transfer template | F4 |
| F6 | **Per-field fieldsplit trees**, Stokes / Navier–Stokes / Boussinesq templates (roadmap phase 3), fluid ports to 1-D pipes | F5 |
| F7 | **Species and reactions**; reactive-transport templates and examples (packed bed) | F6 (flow), F4 (media) |
| F8 | **Agent interface**: JSON schema of spec + options, `validate / preflight / apply_patch / run / diagnose` service calls (extends `hydrogen/service`), template discovery; UI forms generated from the option catalogue | F2, F3 |
| later | Compressible DG, `ArrayModel`, adjoints/optimisation | — |

Order rationale: the spec (F1) and diagnostics (F2) are the foundation every
template, the UI and the agent build on, and they are cheap to get right now
and expensive to retrofit.  Templates first use what already works (F3), so
the catalogue, tests and benchmarks grow from day one.  Array variables (A1)
are independent and can run alongside F2-F4.  Media in fields (F4) unlocks
real-fluid physics and forces the `TabulatedMedium` robustness work; region
coupling (F5) and the fieldsplit tree (F6) are the prerequisites of flow;
species (F7) builds on flow and media.  The agent interface (F8) can start as
soon as F2/F3 give it something to call, and grows with each phase.

Milestones worth checking with the user:

- after F1: the spec format (it is the contract for UI and agent), including
  sheets and labels;
- after L1: library packaging and the component check report;
- after F2: the cause-code catalogue and suggestion format;
- after F3: one full template end to end (heat), including how the template
  fills values and how overrides survive re-application.
