# hydrogen

A small, readable symbolic DAE/ODE framework. You compose **components** into a
tree, declare conservation/closure laws as SymPy expressions, and hydrogen
symbolically reduces them, generates the residual + Jacobian via `sympy.lambdify`,
and time-steps the system with implicit Crank–Nicolson.

It ships component libraries for several physics domains — **fluid**, **thermal**,
**power** (coupled fluid+thermal), and **control** — and they interoperate in one solve. Every stage (symbol assignment,
equation reduction, lambdify, Newton loop, recording) is short Python you can step
through.

## Key ideas

- **Declarative residuals.** Write each equation once as a SymPy expression
  (implicitly `= 0`); the runtime residual + Jacobian are auto-generated (with
  optional CSE).
- **Crank–Nicolson for free.** Declare a `DifferentialVariable` and hydrogen adds
  its `der_x` companion and the implicit time-step constraint. You only write the
  algebraic equation defining `der_x` (the ODE right-hand side).
- **Symbolic reduction before lambdify.** Linear identities (`x − y = 0`, …,
  connection "wires") are substituted away, so the Newton vector holds only the
  variables that actually need solving. Eliminated variables are still
  reconstructed and recorded under their full hierarchical name.
- **CoolProp-backed media.** `(p, h)`-based properties (`ρ, T, s, μ, k`) and their
  partial derivatives are wrapped as differentiable SymPy callables, so they enter
  the symbolic Jacobian.
- **Numba-JITed kernels** for the Newton inner loop; an **on-disk lambda cache** so
  repeated runs skip code generation.
- **Save / load as data.** Any system round-trips to a versioned `{components,
  connections}` spec (`to_dict`/`from_dict`, `to_json`/`from_json`).
- **Drive it from another process.** Launch a system in its own host process and
  control it live over a socket (`start_host`) — stream any variables on demand,
  pause/resume/stop mid-run, browse a variable tree — ideal for a separate UI.

## Install

Use a fresh virtual environment. hydrogen lambdifies `sp.Min`/`sp.Max` (smoothed
Nusselt blending in `StraightPipe`), and that path only generates correct numpy
code on **sympy ≥ 1.12** — older distro sympy silently emits broken `np.amin`/
`np.amax` calls that fail at solve time.

```bash
git clone https://github.com/LiborKudela/hydrogen.git
cd hydrogen
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # or: pip install -e ".[dev]"  (adds pytest)
```

Requires Python ≥ 3.10. Runtime deps (pinned in `pyproject.toml`): `numpy ≥ 1.24`,
`sympy ≥ 1.12`, `numba ≥ 0.58`, `CoolProp ≥ 6.5`, `plotly`, `line_profiler`. The
live host/client example also needs `matplotlib`.

## Quickstart

A harmonic oscillator `y'' = −ω²y`, built from `DifferentialVariable`s. hydrogen
generates `der_y`, `der_z` and the Crank–Nicolson constraints; you write only the
ODE right-hand sides.

```python
import numpy as np
from hydrogen import DifferentialVariable, Model, Parameter

class Oscillator(Model):
    def declare_components(self):
        self.add_component('omega', Parameter(2 * np.pi))
        self.add_component('y', DifferentialVariable(1.0))   # y(0) = 1
        self.add_component('z', DifferentialVariable(0.0))   # z(0) = 0, z = dy/dt

    def declare_equations(self):
        return [
            self['der_y'].symbol - self['z'].symbol,
            self['der_z'].symbol + self['omega'].symbol ** 2 * self['y'].symbol,
        ]

m = Oscillator()
m.instantiate()
m.initialise()
for _ in range(25):
    m.solve_dae_step(0.04)
    m.next_step()

t = np.array(m.record['time'])
y = np.array(m.record['state'])[:, m.record['vars_names'].index('Oscillator.y')]
print(f"max |y − cos(ωt)| = {np.max(np.abs(y - np.cos(2*np.pi*t))):.3e}")
```

## Core concepts

- **`Model`** — the composition primitive. Override `declare_components()` to
  register sub-models / `Variable`s / `Parameter`s via `self.add_component(...)`,
  and `declare_equations()` to return a list of SymPy expressions (each `= 0`).
- **`Variable`** — an algebraic unknown Newton solves for. Optional physical
  bounds `Variable(value, unit, min=..., max=...)`: Newton shortens any step
  that would carry the variable past a bound (it moves at most 99 % of the way
  there), so a converged solution is unchanged. The thermofluid components put
  `min=0` on their fluid properties (T, ρ, μ, k).
- **`Parameter`** — a constant lambdified as a runtime argument; mutate
  `param.value` between solves to sweep without recompiling.
- **`DifferentialVariable`** — a state advanced by Crank–Nicolson
  (`x_{n+1} = x_n + ½·dt·(der_x_{n+1} + der_x_n)`); adding it auto-creates `der_x`.
- **`Input`** — a time-dependent signal sampled at `t_k`/`t_{k+1}` during the CN
  step, *not* part of the solved unknowns.
- **`Port`** — a typed bundle of variables. Connect ports with `self.connect(a, b)`
  / `add_connection(...)` in `declare_equations`; the union-find pass collapses
  each wire into a single shared symbol, so connections are free at runtime.
- **`CoolPropMedium`** — wraps a CoolProp `AbstractState` and exposes
  `(p, h)`-based property callables (`rho_ph`, `T_ph`, `s_ph`, `mu_ph`, `k_ph`,
  plus `h_pT`) with derivatives, usable directly inside equations.

## Components

`import` any class from `hydrogen` (or `hydrogen.components`). The libraries:

| Domain | Connector | Components |
|---|---|---|
| **fluid** | `FluidPort_phm` `(p, h, m_dot)` | `AmbientInlet`, `AmbientOutlet`, `PressureSource`, `PressureOutlet`, `PressureVessel`, `LoopBuffer`, `Splitter`, `MixingJunction`, `TwoPortSegment`, `StraightPipe`, `AdiabaticPump`, `Valve`, `ThrottleValve` |
| **thermal** | `ThermalPort_TQ` `(T, Q_dot)` | `FixedTemperature`, `FixedHeatFlow`, `ConvectiveBoundary`, `ThermalConductor`, `FlatWall`, `CylindricalWall` (`TwoNodeWall` base) |
| **power** | (fluid + thermal) | `ConjugatePipe` — a fluid pipe wrapped segment-by-segment in a metal wall |
| **building** | weather wire, `RealSignal` | `Building` — indoor temperature and heating and cooling demand under real weather |
| **control** | `RealSignal` | `Constant`, `Step`, `Ramp`, `Sine`, `Gain`, `Add`, `Sum`, `Product`, `Feedback`, `Limiter`, `Integrator`, `FirstOrder`, `PID` |

The fluid library uses a **`(p, h, m_dot)`** port convention: mass flow `m_dot`
[kg/s] is the conserved variable across every joint (no `ρ·w·A` translation that
could drift), and velocity is reconstructed internally as `w = m_dot / (ρ·A)`.

For the authoritative, always-current list (constructor parameters, structural
flags, which need a medium), call the catalogue helpers:

```python
import hydrogen
print(hydrogen.format_component_catalog())            # human-readable table
print(hydrogen.format_component_catalog("thermal"))   # one domain
rows = hydrogen.component_catalog()                   # structured, for tooling/UIs
hydrogen.available_domains()                          # ['control','fluid','power','thermal']
```

`hydrogen.test_models` also exports synthetic ODE models (`IntegrationTest`,
`SimpleODE`, …) with known closed forms, used by the integrator tests.

## Saving & loading systems (`hydrogen.serialization`)

Any system round-trips to a portable spec stamped with the hydrogen + schema
version, and you can build one entirely from data — no Python subclass — including
nested inline composites (`"type": "Model"`). Builtin component types are named by
their fully-qualified path (`hydrogen.<domain>.<Class>`) so leaves in different
domains never collide.

```python
from hydrogen import to_json, from_json, from_dict

open("system.json", "w").write(to_json(system, indent=2))   # also: to_dict
system = from_json(open("system.json").read())
system.instantiate(); system.initialise(n=1)

spec = {
    "schema_version": 1,
    "components": {
        "hot":  {"type": "hydrogen.thermofluid.FixedTemperature", "params": {"T_set": 400.0}},
        "cold": {"type": "hydrogen.thermofluid.FixedTemperature", "params": {"T_set": 300.0}},
        "rod":  {"type": "hydrogen.thermofluid.ThermalConductor",  "params": {"G": 5.0}},
    },
    "connections": [
        {"from": "hot.heat",  "to": "rod.heat_a"},
        {"from": "cold.heat", "to": "rod.heat_b"},
    ],
}
model = from_dict(spec)
```

See `tutorials/serialize_system.py` for a round-trip plus a data-defined nested
network.

## Driving a system from another tool (host/client)

For a UI or any separate tool, run the system in its **own host process** and talk
to it over a socket. The client side is stdlib-only and non-blocking, so the UI
loop stays responsive. `start_host(workers=N)` launches the host under
`mpirun -n N` when `N > 1` (needs `mpi4py`); the default `workers=1` runs a plain
subprocess with no MPI dependency. Under MPI the follower ranks build and run
a FEM model in lock step (its blocks and coupled solve span the ranks); a model
without FEM blocks is solved on rank 0 alone -- 1-D models are sped up by
threads (`instantiate(threads=...)`, see *Performance & tuning*).

```python
import hydrogen

service = hydrogen.start_host(workers=1)                  # spawn + connect
system  = service.load_json(open("system.json").read())   # or service.load_dict(spec)

system.instantiate(max_remove_trival_passes=5)            # heavy compile step
system.initialise(n=1)

# Streaming run: returns immediately and advances in the host. `delay` paces it to
# ~real time; `every` throttles status events. Variable data is requested separately.
system.run(dt=0.05, steps=1200, stream=True, every=20, delay=0.05)
```

**Chart any variables, any time** with on-demand streams (open several, add/drop
mid-run). `time()` / `series()` / `series_values()` each return a **live handle**
whose `.array` is refreshed together by a single `stream.update()` call (which
also returns `True` on new rows) — so every handle stays the same length each frame with no
manual clipping, and only the watched columns are transferred (never the full
record). The stream watches nothing until you ask: `series` / `series_values`
register what they need on first use (expanding a suffix to every match, so
`series_values` aggregates per-instance quantities across segments) and backfill
the full history. `list_watched_names()` reports what was registered:

```python
stream = system.vars_stream()                 # nothing watched yet
p  = stream.series("p_in")                    # 1-D handle (registers on first use)
qa = stream.series_values("m_dot_a_leak")     # 2-D handle (cols = matches)
t  = stream.time()                            # 1-D handle
while running:
    if stream.update():                       # refills every .array; True on new rows
        redraw(t.array, p.array, qa.array.sum(axis=1))
    for ev in system.poll_events():           # status / log / done / error
        if ev["type"] in ("done", "closed", "error"):
            running = False
stream.list_watched_names()                   # ['…p_in', '…seg0.m_dot_a_leak', …]
```

**Control the run**: `system.pause()` and `system.resume()` act between steps.
`system.stop()` ends a run or a stuck `initialise` at the next solver iteration
and takes the unfinished step back, so `continue_run` can go on from there.
Building a model does not react to it; `service.terminate()` ends the host
process, all its ranks included.

**Discover variables for a picker** with `system.var_tree()` — a nested tree whose
nodes have a unique `path` (use as the UI key), a `leaf` flag, a `count` of
selectable descendants, and, on leaves, the exact `full` name to hand to
`stream.series` / `get_series`. Point queries (`get_state`), history slices
(`get_record` row-major, `get_series` column-major), `list_vars`, and `status()`
are available too. Finish with `service.shutdown()` (or use
`with hydrogen.start_host() as service:`).

A complete live example — a matplotlib window with Pause/Resume/Stop buttons fed by
a variable stream — is `tutorials/host_client/run_client.py`.

## FEM field models (`hydrogen.fem`, optional)

`hydrogen.fem.FEMModel` is a finite-element (FEniCSx / dolfinx) model that is an
ordinary hydrogen `Model`: it has ports, parameters and recorded outputs, and it
is solved **in the same Newton iteration** as the 1-D components around it.
By default (`coupling="monolithic"`) the field DOFs join hydrogen's Newton step:
each iteration solves one bordered linear system

    [ A  C ] [dx]   [R]     A  field Jacobian (dolfinx)
    [ B  J ] [dy] = [r]     C  dR/d(1-D unknowns), B  d(1-D rows)/dx (patch averages,
                            probes, functionals), J  hydrogen's own Jacobian

so there is no inner FEM Newton loop and no sensitivity solve -- the cost per
iteration does not grow with the number of couplings.  hydrogen's reducers,
lambdify and all time steppers (CN, Richardson, TR-BDF2, KenCarp4,
predictor-corrector) apply unchanged; all but Richardson also control the error on the
field DOFs.  Models without any FEM block never touch this path.
`coupling="nested"` keeps the older scheme (field converged per evaluation,
coupled through Schur sensitivities `dOut/du = L A^-1 dR/du`).

```python
import ufl
from hydrogen.fem import FEMModel, FEMMesh, Field, Material, AlongPath, PointProbe

class Sand(Material):
    rho = 1600.0
    def k(self, T):  return 0.25 + 3e-4 * (T - 273.15)      # any UFL expression of
    def cp(self, T): return 750.0 + 0.4 * (T - 273.15)      # fields, t, x, inputs

def battery_mesh(model):                     # gmsh script (module level)
    ...                                       # physical names -> regions/surfaces

class Battery(FEMModel):
    def declare_mesh(self, comm):             # meshed once (separate process),
        return FEMMesh.from_gmsh(battery_mesh, "meshes/battery", comm)   # read in parallel
    def declare_materials(self):
        return {"sand": Sand(), "insulation": Material(k=0.04, rho=120, cp=840)}
    def declare_fields(self):
        return {"T": Field(initial=293.15)}   # Field(dynamic=False, region=...) too
    def declare_components(self):             # hydrogen side
        self.add_parameter("h_ext", 8.0)
        self.add_input("P_heat")              # RealSignal port
        self.add_interface_bundle("bore", surface="bore",          # one ThermalPort_TQ
                                  partition=AlongPath([[0,0,0],[0,0,1]], 8))   # per patch
    def declare_residual(self, f, v, m, D, dx, p):
        T = f.T
        return ((m.rho * D(m.H(T)) * v.T + m.k(T) * ufl.inner(ufl.grad(T), ufl.grad(v.T))) * dx()
                - p.P_heat / V_SAND * v.T * dx("sand")
                + self.robin(T, v.T, h=p.h_ext, T_inf=293.15, on="outer"))
    def declare_outputs(self, f, m, dx):
        return {"T_core": PointProbe(f.T, (0.1, 0, 0.5)), "E": m.rho * m.H(f.T) * dx()}

# wire it like any component:
#   for a, b in zip(pipe.segment_wall_ports, battery.bundle_ports("bore")): self.connect(a, b)
#   self.connect(battery.ports["T_core"], pid.ports["feedback"])
```

* **Physics** is any UFL weak form: several fields (dynamic or algebraic, scalar,
  vector or mixed -- e.g. Taylor-Hood velocity/pressure solved in one coupled
  step), fields restricted to a region (submesh), Dirichlet values from hydrogen
  variables (scalars, vectors or callables), Neumann/Robin helpers, nonlinear
  materials; `D(T)` or the energy-conserving `D(m.H(T))` (H derived from `cp`
  automatically).  3-D, 2-D and 1-D meshes.  Cell-centred finite volume is DG0
  with interior-facet fluxes: `two_point_flux`, `upwind_flux`, `cell_centres`,
  and `weak_dirichlet` (two-point for FV, Nitsche for CG).  `PointProbe(f.u, x,
  component=0)` probes vector fields.  The build (mesh, spaces, forms) runs at
  `instantiate`, after the model tree exists.
* **Integration factor**: `declare_integration_factor(x)` returns what every
  integral is multiplied by, e.g. `2 * ufl.pi * x[0]` for an axisymmetric body
  meshed in (r, z), the depth of a plane one, the number of copies of a solved
  slice. `dx`, `ds` and `dS` contain it, so write the equations without it;
  sources, outputs, `region_volume`, patch areas and port flows are then those of
  the real body. Plain `ufl.dx` does not contain it and is refused in the residual.
  Extra terms of vector equations (hoop strain `u_r / r`) stay yours to write, and
  a slice without mirror planes needs periodic boundaries, which do not exist yet.
* **Interfaces**: `add_interface_bundle` (thermal T/Q per patch) or the general
  `add_interface(name, surface, channels={...}, partition=..., port="auto")`:
  each port channel is an output (`Average(field)` -- facet-area weighted,
  `Mean(expr)`, `Integral(expr)`, `LocalFlux(field, q)` -- a flux law on the
  field side, e.g. Robin `q = h (port.T - f.T)` with the port flow its patch
  integral) or an input (`Input()` -> `port.<channel>` in expressions,
  `UniformFlux(field)`, `Distributed(field, w)`).  `port="auto"` adopts the
  kind of the connected port; `depth=` / `axisymmetric=True` / `cross_section=`
  make flows physical for 2-D / axisymmetric / 1-D models (planar and 1-D field
  equations per unit depth / cross-section, axisymmetric ones with `2*pi*r`).
  None of these is needed with an integration factor, below.
  Every patch quantity is one sparse operator per interface (a facet submesh
  coefficient), so build and per-iteration cost do not grow with Python loops
  over patches.  Two FEM blocks connect through their interfaces (meshes need
  not match: the patches act as a piecewise-constant mortar).
* **Linear solvers** (`linear_solver=`): `"direct"` (default; MUMPS LU of the
  bordered matrix, factorisation kept between Newton iterations and reused as a
  GMRES preconditioner) or `"krylov"` (FGMRES + Schur-complement fieldsplit: AMG
  on the field block, `selfp` Schur preconditioner on the 1-D block -- robust
  also when an interface flux acts as a Lagrange multiplier).  The 1-D block is
  preconditioned with ILU(1) (its equations are reordered by a maximum matching
  so every diagonal is structurally nonzero); if ILU fails it switches to MUMPS
  LU and retries ILU after 10 steps (the wait doubles when it fails again soon
  after; a zero pivot before ILU ever completed a step is treated as structural
  and stays on MUMPS).  Override PETSc options with `ksp_options={...}`.
* **Performance levers**: `jacobian="newton" | "step" | "frozen" | "adaptive"`
  (Jacobian / preconditioner reuse; `adaptive` refreshes only when Newton slows
  down, `dt*a` changes > 4x or a step is rejected), `predictor=True` (each step
  starts from the extrapolated fields), linear outputs (patch averages) are dot
  products with cached weights, automatic quadrature degree `2p`, per-region
  kernels, `fast_math=True` (opt-in `-O3 -ffast-math` kernels, ~2x faster
  assembly -- off by default because NaN / Inf from a material law may then go
  unnoticed), `model.stats_summary()`.
* **Output-only equations** (`instantiate(eliminate_output_only=...)`): an output
  that nothing else uses (e.g. stored energy, a loss integral) is moved out of
  the Newton system and evaluated once per accepted step when the state is
  recorded.  Default `"fem"` (FEM outputs only -- they cannot fail); `"all"`
  also moves pure 1-D diagnostics (then a property evaluation that is invalid at
  the converged state raises at record time instead of rejecting the step);
  `False` disables.
* Sand-battery tutorial (7.5k DOFs, 8 h): nested + TR-BDF2 103 s; monolithic
  Krylov + `jacobian="adaptive"` + predictor-corrector stepper 14.5 s serial,
  8.3 s on 4 ranks.
* **Static / quasi-steady**: 1-D sides without any `DifferentialVariable` (static
  pipes) run with every adaptive stepper, driven by the field error;
  `Field(dynamic=False)` gives fully static coupled solves (`initialise()` is the
  steady solution; re-solve after parameter changes with `solve_dae_step`).
* **MPI**: run the same script under `OMP_NUM_THREADS=1 pixi run mpirun -n 4 python
  script.py` -- the mesh and the coupled linear system are distributed and
  results match the serial run (direct and Krylov).  From 1000 1-D unknowns
  (`distribute_1d="auto"`; `True` / `False` to force) the 1-D equations are split
  across ranks too: grouped by connected component (each pipe on one rank where
  possible), each rank evaluates and owns only its rows (FEM outputs are
  precomputed collectively first), the 1-D block gets additive Schwarz (overlap
  1) with ILU per rank.  Only rank 0 runs the symbolic instantiate; the other
  ranks rebuild the evaluators from its numeric plan and generated source
  (`HYDROGEN_INSTANTIATE_BROADCAST=0` disables).  Every rank keeps its own copy of
  the compiled 1-D model, which
  is small (~35 MB at 2.4k 1-D unknowns); a process costs ~350 MB before any
  model is built, almost all of it library imports (CoolProp ~70, dolfinx ~60,
  mpi4py ~45, numba ~45 via ffcx, SymPy ~35, the rest numpy/scipy/PETSc/gmsh);
  a `TabulatedMedium` adds ~30 MB, a CoolProp `BICUBIC` medium ~170 MB.
  Large meshes: `FEMMesh.from_gmsh(script, path)` meshes once in a separate
  process and caches the result (`FEMMesh.save` / `load`: io4dolfinx, names in
  `names.json`); every rank then reads only its part -- no rank holds the whole
  mesh or the mesher's memory.  gmsh / file meshes get shared-facet ghosts by
  default (interior-facet integrals under MPI).
* **Scaling** (coarse mesh, 1024 couplings, 4 ranks): build 90 -> 8 s, step
  0.245 -> 0.079 s, memory 930 -> 540 MB per rank after the interface
  operators (one per bundle), shared output templates (constant template count)
  and the distributed evaluation above.
* **Output**: probes/outputs are recorded like any variable; `FieldStore` writes
  fields over time (io4dolfinx + ParaView VTX, `index.json` maps snapshots to
  `record` rows); `save_checkpoint` / `load_checkpoint` restart a run, also on a
  different number of ranks.
* **Install**: dolfinx is not pip-installable -- use the project-local pixi env
  (`pixi install`, `pixi run test-fem`).  Core hydrogen does not import it.

In the UI: `SandBattery` (catalogue domain *power*) is a ready component with a
FEM block. *Plots → Add 3-D view* shows the mesh and fields of any FEM block of
the running model, with a cut plane and a time slider; *Show mesh…* in the
component's right-click menu shows the mesh before a run. The same data is
available from a client: `fem_blocks`, `fem_mesh`, `fem_snapshots`, `fem_field` and
`fem_history` on a loaded system, also during a run. Worked guide: `tutorials/sand_battery/`.
*Edit → Undo / Redo* (Ctrl+Z, Ctrl+Y) covers every edit of the project since it was
opened; how one looks at it (zoom, camera, time shown) is not an edit.

See `tutorials/fem_sand_battery.py` (sand battery + air pipe + PID heater) and
`tests/fem/` (analytic, energy-conservation, MPI and restart checks).

## Tutorials

Practical, self-validating worked guides in `tutorials/` (each writes artifacts
under the git-ignored `local_results/tutorials/`, overridable via
`HYDROGEN_LOCAL_RESULTS`). Run any with `python tutorials/<script>.py`:

| Script | What it shows |
|---|---|
| `run_system.py` | Heated mass-flow loop; integrator validated against analytics |
| `fill_vessel.py` | Pressure-driven vessel charging transient |
| `pipe_tree.py` | Recursive K-ary tree of pipes (`Splitter` + `PressureOutlet`) |
| `loop_pump_pipe.py` | Closed pump+pipe loop using a `LoopBuffer` |
| `mixing_junction_reversal.py` | Reversible-flow `MixingJunction` |
| `flat_wall.py`, `conjugate_pipe.py` | Thermal wall / coupled power pipe |
| `control_valve.py` | Control blocks driving a compressible valve |
| `two_phase_boiler.py` | Single-phase closures vs smooth HEM boiling |
| `serialize_system.py` | Save/load JSON + build a system from a dict |
| `saved_system_2.py` | Headless twin of a UI project (source → valve → pipe → tank) |
| `data_structures_info.py` | Inspect the component catalogue (UI tooling view) |
| `host_client/run_client.py` | Drive a host from a separate (UI) process, live chart |
| `h2_permeation_pressurize/` | Author a model, save JSON, run it locally and via a host |
| `fem_sand_battery.py` | 3-D FEM sand battery coupled to a 1-D air pipe and a PID heater (pixi env) |
| `sand_battery/` | A sand battery charged by photovoltaics, in the UI: geometry, mesh, power limiter, 3-D view (pixi env, internet once) |
| `house_sand_battery/` | That battery heats a house by air: one fan and a three-way valve that keeps the intake temperature, in the UI (pixi env, internet once) |

## Benchmarks

Scaling / simulation-speed / correctness harnesses in `benchmarks/` (artifacts
under `local_results/benchmarks/`). The analytical and validation ones also
assert correctness against closed-form solutions or measured data, so they
double as regression checks. The list of scripts, how to run them and how to
compare runs (`benchmarks/compare.py`) are in
[tests/README.md](tests/README.md#7-benchmarks).

**Measure like a user, profile separately.** `bench_pipe_tree.py` and
`fem_scaling.py sweep` use `benchmarks/_bench.py`: every configuration runs in
fresh processes, in passes that never mix:

* *timing* (default): no instrumentation at all, warm caches, `--repeats` runs
  (median shown, min kept) -- what a user sees;
* *cold* (`--cold`): empty lambda / medium-table / form-compiler / mesh caches
  -- the first-run experience;
* *profile* (on by default, `--no-profile` to skip): the same run once more
  with tracemalloc, peak RSS and the PETSc event log (`--cprofile` adds
  cProfile stats) -- separate columns, since tracemalloc alone slows
  instantiate 3-5x.

Rows go to a `.jsonl` history under `local_results/benchmarks/` with the commit,
CPU, governor / power profile and thread count, so runs compare like with like.

## API Documentation

This README is the narrative documentation. A full **API reference** is generated
directly from the package docstrings with [MkDocs](https://www.mkdocs.org/) +
[mkdocstrings](https://mkdocstrings.github.io/) (Material theme), so it never goes
stale — the reference pages and nav are produced by `docs/gen_ref_pages.py` at
build time.

```bash
pip install -e ".[docs]"     # mkdocs-material, mkdocstrings, gen-files, literate-nav
mkdocs serve                 # live preview at http://127.0.0.1:8000 (auto-reloads)
mkdocs build                 # render the static site into ./site
```

`mkdocs serve` is the easiest way to browse: the **Home** page is this README and
**API Reference** is the per-module docstring documentation. Without building the
site you can still read the same content directly as docstrings (`help(obj)` /
your IDE), and `hydrogen.format_component_catalog()` prints the live component
reference (parameters, flags, domains).

## Tests

How to run the tests and benchmarks -- setup, live and parallel runs, the
watchdog for stuck tests, the solver zoo, comparing benchmark runs -- is in
**[tests/README.md](tests/README.md)**. In short:

```bash
pixi run test-live        # core suite, 4 processes, one coloured line per test
pixi run test-tutorials   # tutorial scripts, one line each
pixi run test-bench       # benchmark scripts (add --stream to see their output)
pixi run test-zoo         # stiff test set, full intervals
```

(`pixi` not found? It is at `~/.pixi/bin/pixi`; see the setup section there.)

## Performance & tuning

Defaults favour accuracy and clean cold-cache numbers. The levers that move the
needle, roughly in impact order:

- **`CoolPropMedium(backend="BICUBIC&HEOS")`** — bicubic interpolation table
  (lazy, HEOS fallback). ~2.7× faster solve / ~3.6× faster init vs the default
  `"HEOS"`, at ~1e-4 accuracy on `ρ`. Use it whenever you don't need
  reference-grade thermodynamics.
- **`CoolPropMedium(scalar_cache_maxsize=...)`** — `lru_cache` size on each scalar
  property eval (default 100). Critical for HEOS at scale: if the working set of
  unique `(p, h)` states exceeds it the cache thrashes and HEOS goes super-linear.
  Rule of thumb: set `≈ 5 × n_active_vars`. RAM cost is negligible.
- **`Model.instantiate(cse=True, max_remove_trival_passes=N, aditional_modules=...,
  lambda_cache_dir=...)`** — CSE before codegen (keep on); more trivial-removal
  passes (`4–5`) shrink the Newton vector a few % more on deep compositions; pass
  `aditional_modules=medium.modules` to keep the scalar cache benefit; the on-disk
  lambda cache (content-addressed) lets repeated runs skip codegen.
- **`Model.solve_adaptive_step(dt_target=..., strategy=...)`** — adaptive
  time-stepping for stiff/uneven transients (`"predictor_corrector"` default,
  also `"derivative_limit"`, `"richardson"`, `"fixed"`). Typically 2–3× faster
  than the right fixed `dt`; the caller still drives `next_step()`.
- **Newton knobs** (shared by `initialise` / `solve_dae_step`): `relaxation` (drop
  to `0.5` for hard `t=0` solves), `tol`, `max_iter`,
  `raise_on_no_convergence`.
- **`strategy={"name": "kencarp4", "tol_local": 1e-4}`**: an L-stable,
  fourth-order method (KenCarp4, `hydrogen/kencarp.py`) that takes fewer, longer
  steps than `"tr_bdf2"`.  About 3x faster at equal accuracy on an advective
  temperature front (10,000 cells) and 2x on water hammer, where `dt_max` must
  not hold it at the wave time; no gain on a boiling pipe.  Its longer steps
  leave a larger error at the same `tol_local`, so use one about 10x smaller
  than for `"tr_bdf2"`.  Works with FEM blocks too: fourth order in the fields,
  one field Jacobian per step (20 -> 6 s against `"tr_bdf2"` on a 3-D slab with
  the default `jacobian="newton"`; about equal with `"adaptive"` and Krylov).
- **Dense output: `run(saveat=0.1)`** (also in the UI): no gap in the record is
  longer than `saveat`.  Every accepted step stays in the record, so the short
  steps at events are kept; inside a longer step the state is also recorded at
  the multiples of `saveat` (or at the times of a list), interpolated through
  the step's own stages.  No extra solves, and the steps do not change.  Models
  with FEM blocks step onto the points instead.
- **Run status in the record**: every recorded row also holds the simulation
  time, step number, step size, wall time, progress, estimated time to finish
  and relative simulation time.  Read them like a variable under the names in
  `hydrogen.model.RUN_COLUMNS`, e.g. `model.series("__sim_dt__")`.  In the UI
  drag them from a table into a timeseries, or use *Add run status* in the
  chart's menu.
- **Inputs are never stepped over**: `run(...)` checks every time-dependent
  input over the whole coming step and shortens it when the method would miss a
  change (`input_tol=0.01`: 1 % of the input's range; 0 = off).  Table rows
  are checked exactly; for a plain `Input(func)` declare very short pulses as
  events (`declare_events`).
- **Events**: times known in advance (`declare_events`) and decisions taken from
  the solution (`Comparator`, `OnOffDelay`, `Latch`, `Sampler`, or your own:
  `hydrogen/components/control/README.md`) end a step exactly there.  Stored
  quantities stay, what jumps is solved anew, and the first step afterwards is
  chosen from how fast the model starts to change; `dt_start` is its upper
  limit.  A parameter changed during or between runs is treated the same way.
- **Jacobian reuse: `run(jacobian="adaptive")`** (the default; also
  `Model.jacobian_policy`, and the *jacobian* option in the UI). The sparse LU of
  the Jacobian is kept across Newton iterations, TR-BDF2 stages and steps while
  the iteration contracts fast (`theta = |delta_k| / |delta_k-1| <= 0.1`) and the
  effective step `a*dt` stays within 4x; those iterations evaluate only the
  residual (dead-code-eliminated twins of the generated templates). A lagged step
  that contracts worse is not taken (a lagged step before it is undone) and the
  rest of that solve runs plain Newton, so on stiff states the iterates are
  exactly Newton's. `jacobian="newton"` refactors every iteration. On a 100-cell
  advected temperature front and a 130-cell CO2 fill (tabulated media) the run
  is 1.3-1.8x faster; converged results agree within the Newton tolerance.
- **Threads: `hydrogen.parallel`** (UI: *Settings → Simulation host →
  Threads per rank*; host: instantiate option `threads`; scripts:
  `hydrogen.parallel.set_threads(n)` or `HYDROGEN_THREADS`, `0` = physical
  cores / MPI ranks on the node). The compiled (numba) equation kernels of
  templates with many instances run threaded; results are bit-identical for
  any thread count. 1-D models are not split over MPI ranks: a split was built
  and measured, and lost to one threaded process on a workstation -- see
  `docs/lessons_mpi_1d.md`.
- **Env vars**: `HYDROGEN_LAMBDA_CACHE` (cache dir; `""`/`"0"` disables),
  `HYDROGEN_PARALLEL_LAMBDIFY` (worker count for parallel codegen),
  `HYDROGEN_VECTORISE_MIN` (min instances/template before the vectorised evaluator
  engages, default 8; with numba, rarer templates still get a compiled kernel
  where possible, unless this is set).

## Notes & limitations

- **Two-phase via a smooth HEM flag.** Fluid segments default to `multiphase="single"`
  (single-phase property closures: correct and fast in one phase, but Newton goes
  singular at the saturation line because CoolProp's `(p, h)` partials collapse / are
  undefined in the dome). Pass `multiphase="HEM"` (`TwoPortSegment`/`StraightPipe`) to
  use the smooth homogeneous-equilibrium variants — same CoolProp values, but with
  consistent, continuous finite-difference partials — so Newton boils cleanly
  from liquid through the dome to superheated steam (no events). See
  `tutorials/two_phase_boiler.py`. Boiling density falls off a cliff (`vg/vf ~ 300`), so
  the HEM path either needs a damped step (`relaxation ~ 0.2`) with a fine continuation
  ramp, or — preferably — `line_search=True` (see below) to take full steps and cross
  the dome on a coarse ramp with no hand-tuned damping.
- **Globalization: backtracking line search.** Pass `line_search=True` to `initialise`,
  `solve_dae_step`, or `custom_solve` for a feasibility-guarded backtracking step: it
  takes the full Newton step (`relaxation=1.0`) wherever that lands in a valid state and
  automatically backs off (halving the step) only where the full step would overshoot
  into an infeasible region — e.g. a Newton step from the liquid side of a boiling
  density cliff that would predict negative density (the residual goes non-finite / a
  property call raises, so that step is rejected). This removes the need to hand-tune
  `relaxation` on stiff property cliffs. It costs `1 + n_backtracks` extra residual
  evaluations per iteration and is opt-in (default `line_search=False` = plain damped
  Newton). A pure Armijo decrease test is deliberately avoided because the mixed-unit
  residual (Pa `~1e5` dwarfs continuity `~1e-3`) makes the raw norm a poor merit.
- **Physical bounds keep large jumps solvable.** A property such as μ is an
  unknown in the Newton system (`mu_j = mu_ph(p_j, h_j)`), so one Newton step
  moves it along its tangent; after a large jump in `h` (e.g. a 50 K step of an
  inlet temperature) that linear update can go negative and the friction law
  returns NaN. The `min=0` bounds on fluid properties shorten such a step
  instead (no line search needed); the step is never shortened near a
  solution, where the bounds hold with room to spare.
- **Initial guesses matter.** Strong startup transients can need warm starts and
  `initialise(relaxation=0.5)` or `initialise(line_search=True)`.
- **Ill-conditioned Jacobians** (mixing Pa, J/kg, m/s, kg in one vector) can show
  high `cond`; Newton still converges in practice. Per-variable `atol` overrides
  (`Variable(value, unit, atol=...)`) help.

## Project layout

```
hydrogen/
├── hydrogen/
│   ├── model.py            # Model, Variable, DifferentialVariable, Input, Newton, CN
│   ├── ports.py            # Port base + connection machinery
│   ├── medium.py           # CoolPropMedium + sympy-able property functions
│   ├── numerics.py         # lambdify_compat + numba-JITed Newton primitives
│   ├── caching.py          # numpy_cache + on-disk lambda cache
│   ├── plotting.py         # plot_results (plotly) + local_results_path
│   ├── components/         # fluid / thermal / power / control libraries
│   ├── serialization/      # to_dict/from_dict/to_json/from_json + component registry
│   ├── service/            # out-of-process host + client (start_host, SystemProxy)
│   ├── fem/                # optional FEniCSx field models (FEMModel, FieldStore, checkpoints)
│   └── utilities/          # Interpolation1D / Interpolation2D
├── tutorials/              # practical, self-validating worked guides
├── benchmarks/             # scaling / speed / analytical-correctness harnesses
├── tests/
└── docs/                   # mkdocs sources
```
