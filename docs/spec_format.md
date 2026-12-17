# System spec format (F1 draft)

The system spec is the canonical description of a hydrogen model: plain data,
JSON on disk.  The UI and the AI agent only read and write it; Python builds
the same data (`docs/fem_platform_plan.md`, section 5a).  This document extends
the existing spec (`hydrogen/serialization/spec.py`, `schema_version` 1:
media table, `requires`, leaf components, inline composites, variables,
connections, exposed ports) with what phase F1 adds:

1. FEM blocks described as data (`"type": "FEM"`),
2. expressions (restricted, never `eval`),
3. references to registered code (`plugin`),
4. reusable sheets with sheet parameters,
5. labels and nets.

The UI project file (`hydrogen-ui-project`) keeps only layout (positions,
rotation, overlays) and simulation options next to a system spec; it does not
duplicate physics.

## 1. Expressions

Strings in a small, safe language: Python syntax parsed with `ast` and
evaluated by walking a whitelist of nodes -- numbers, names, `+ - * / **`,
unary minus, comparisons, calls to whitelisted functions, attribute access on
the context namespaces only, subscripts (`x[0]`).  No attribute starting with
`_`, no lambdas, comprehensions, imports or assignments.

Where an expression appears, its names come from the context:

| Context | Names |
|---|---|
| material property | field names (`T`, `phi`), `t`, `x`, model parameters / inputs, the material's own constants |
| residual term | `f.<field>`, `v.<field>` (test functions), `m.<prop>(...)`, `D(...)` (time derivative), `dx(...)`, `ds(...)`, `dS(...)`, `p.<param>`, `x`, `n`, `t`, `model.<helper>` (`weak_dirichlet`, `two_point_flux`, `upwind_flux`, `cell_centres`) |
| Dirichlet value, output | as residual, without test functions |
| region / surface predicate | `x` (coordinates as arrays), numpy functions, `isclose`, `near(a, b, tol)` |

Functions: `grad, div, curl, inner, dot, outer, jump, avg, sqrt, exp, ln, sin,
cos, tanh, abs, conditional, lt, gt, le, ge, max_value, min_value, Identity,
sym, tr, as_vector`.

## 2. A FEM block

```json
{
  "type": "FEM",
  "fem": {
    "options": {"linear_solver": "krylov", "jacobian": "adaptive"},
    "domain": {
      "mesh": {"kind": "box", "p0": [0, 0, 0], "p1": [1.0, 0.1, 0.1], "n": [20, 1, 1]},
      "surfaces": {"hot": "isclose(x[0], 0.0)", "cold": "isclose(x[0], 1.0)"}
    },
    "parameters": {"T_hot": {"value": 400.0, "unit": "K"}},
    "inputs": {},
    "materials": {"all": {"k": 15.0, "rho": 7900.0, "cp": 500.0}},
    "fields": {"T": {"element": ["Lagrange", 1], "initial": 300.0}},
    "residual": [
      {"name": "storage", "expr": "m.rho * m.cp * D(f.T) * v.T * dx()"},
      {"name": "conduction", "expr": "m.k * inner(grad(f.T), grad(v.T)) * dx()"}
    ],
    "dirichlet": [{"field": "T", "surface": "hot", "value": "p.T_hot"}],
    "interfaces": {
      "cold_side": {"kind": "bundle", "surface": "cold", "T_init": 300.0}
    },
    "outputs": {
      "T_probe": {"probe": "f.T", "at": [0.37, 0.05, 0.05]},
      "T_cold_avg": "(f.T / 0.01) * ds('cold')"
    }
  }
}
```

Sections:

- `options`: every `FEMModel` constructor option (`coupling`,
  `linear_solver`, `ksp_options`, `jacobian`, `predictor`, `linear`,
  `quadrature_degree`, `fast_math`, `distribute_1d`, `petsc_options`), typed
  and documented by the option catalogue (`hydrogen/fem/options.py`).
- `domain.mesh`: `box` (2-D/3-D, `cell`), `interval`, `file` (a saved
  `FEMMesh` directory), `gmsh` (a registered mesh script `plugin` + args,
  cached).  `regions` / `surfaces`: predicates (built-in meshes) or names that
  the mesh already carries (`file`, `gmsh`); `groups`: unions of regions or
  surfaces.
- `materials`: per region (or `all`), each property a number or an
  expression; or `{"plugin": "lib.name", "params": {...}}` for a material
  class written in Python.
- `fields`: element (`["Lagrange", 1]`, `["DG", 0]`, vector:
  `["Lagrange", 2, [3]]`), `dynamic`, `initial` (number, expression in `x`,
  or a parameter name), `region`, `atol`.
- `residual`: a list of named terms summed into the weak form.  Named terms
  let diagnostics report residual norms per term and let templates mark
  their own terms.
- `integration_factor` (optional): number or expression of `x` that `dx`, `ds` and
  `dS` multiply every integral by, e.g. `"2*pi*x[0]"` for an axisymmetric body.
- `dirichlet`: strong BCs; weak (Nitsche / two-point) BCs are residual terms
  using `model.weak_dirichlet(...)`.
- `interfaces`: `bundle` (`add_interface_bundle`) or generic `interface`
  (`add_interface` with channel specs such as
  `{"T": {"channel": "Average", "field": "T"}, "Q": {"channel": "UniformFlux", "field": "T"}}`).
- `outputs`: functional expressions or probes (`component` for vectors).

## 3. Registered code

```json
{"plugin": "mylab.materials.CeramicK", "version": ">=1.2", "params": {"k0": 2.1}}
```

A plugin is a Python object registered under a dotted name by an installed
library (entry point `hydrogen.plugins`).  Kinds in F1: material, mesh
script, FEM model class (a hand-written `FEMModel` subclass used as a block),
component class (as today).  The spec's `requires` block lists libraries and
versions; a missing plugin fails validation with the library to install.

## 4. Sheets

```json
{
  "sheets": {
    "cooling_loop": {
      "parameters": {"D": {"value": 0.02, "unit": "m"}, "L": {"value": 5.0, "unit": "m"}},
      "ports": {"inlet": "pipe.inlet", "outlet": "pipe.outlet"},
      "components": {
        "pipe": {"type": "Pipe", "medium": "water", "params": {"D": "$D", "L": "$L"}}
      }
    }
  },
  "components": {
    "loop_a": {"type": "sheet:cooling_loop", "params": {"L": 8.0}},
    "loop_b": {"type": "sheet:cooling_loop"}
  }
}
```

A sheet is a reusable composite: defined once (here, in a library, or in its
own file referenced by path), placed as `"type": "sheet:<name>"` with
parameter overrides.  `$name` refers to a sheet parameter (also allowed inside
expressions); sheet parameters whose value is an expression of other sheet
parameters are derived.  `ports` are the sheet pins.

## 5. Labels and nets

In any composite or sheet, next to pairwise `connections`:

```json
"nets": [
  {"label": "coolant_supply", "scope": "global", "ports": ["pump.outlet"]},
  {"label": "coolant_supply", "scope": "global", "ports": ["loop_a.inlet", "loop_b.inlet"]},
  {"label": "hot_side", "scope": "local", "ports": ["hx.wall", "block.contact_0", "sensor.heat"]}
]
```

- `local`: joins ports with the same label inside this composite (port paths
  may go deeper: `loop_a.pipe.inlet`);
- `global`: joins ports with the same label anywhere in the design.
  Hierarchical labels are a sheet's `ports` (its pins).

Resolution runs when the system is built (`hydrogen/serialization/nets.py`):
two ports are connected directly; a signal net has exactly one driver (an
output) and any number of readers; a thermal or permeation net of three or
more ports meets at a visible Kirchhoff node `net_<label>` (common across
value, flows sum to zero); a fluid net joins at most two ports -- three or
more is an error suggesting a junction component.  Errors name the net and the
port: unknown port, label with one member, port kinds that differ, no / several
signal drivers.

## 6. Versioning

`schema_version` 2 adds the keys above; version-1 specs load unchanged, and a
loaded spec echoes back with its own version unless it uses version-2
features.  A loaded spec is echoed back as written: sheets stay sheets, nets
stay nets.

## 7. Media: tabulated properties

A media-table entry may carry `"tabulated"`.  Properties then come from
hydrogen's own spline table (`hydrogen.tabulated.TabulatedMedium`), sampled
once from the reference equation of state (CoolProp `HEOS`, or feos with
`"provider": "feos"`) and cached on disk; `"backend"` is then ignored.

```json
"media": {
  "CO2": {"fluid": "CO2", "tabulated": true},
  "H2":  {"fluid": "Hydrogen", "tabulated": {
            "p_range": [1e5, 900e5], "T_range": [200, 450],
            "n": 81, "extend": true}}
}
```

| Key | Meaning | Default |
|---|---|---|
| `p_range` | initial pressure window [Pa] | half to twice the default pressure (1 atm) |
| `T_range` / `h_range` | initial temperature [K] or enthalpy [J/kg] window | default temperature ±40 K |
| `n` | nodes per axis of the initial window | 81 |
| `extend` | grow the table when a run leaves it | `true` |

New media made in the UI are `"tabulated": true` (the fastest choice from
about 30 pipe cells up; see section 8).  If the automatic window cannot be
tabulated -- it cuts the two-phase dome of a fluid that boils near ambient,
such as R134a -- `make_medium` uses the entry's CoolProp `backend` instead and
raises a `MediumFallbackWarning`; an explicit window still raises.

An extendable table lies on a fixed tile lattice in `(ln p, h)`; after
`initialise` and after every accepted step the model checks the states the
residuals were evaluated at and samples the missing tiles (cached per tile).
It stops at the equation of state's limits, at 64 tiles per axis and at the
two-phase dome (a window that already contains the dome keeps a fixed
dome-conforming table).  Accuracy vs `HEOS` is about 1e-8 in single phase.

A window that contains the dome may also cross the critical pressure (e.g.
CO2 from 50 to 100 bar, a liquid pumped or a gas compressed through
p_crit = 73.8 bar).  The table then has two blocks that meet at p_crit: the
dome-conforming one below and a single-phase one above, split at h_crit.
Values are continuous across p_crit; the error against `HEOS` stays below
1e-5 except within a few percent of the critical point itself (about 1e-3
there).  Such a table has a fixed window (`extend` does not apply).

With the instantiate option `numba` (also in the UI's Simulate panel) the
vectorised equation templates are compiled with numba, the property calls of
single-phase tabulated media included: the compiled code receives each
table's current arrays on every call, so an extendable table keeps growing
without a recompile.  Windows that contain the dome, and CoolProp media, keep
the numpy path for the templates that use them.  The first build compiles
(tens of seconds); the generated sources and numba's cache are stored in the
lambda cache directory, so later builds load them in about a second.  The
compiled kernels are cached per equation template, not per model: another
model built from the same components (any size, any parameter values,
components added or removed) compiles only the templates it has not met
before.  An update of hydrogen's kernel generator or of numba compiles
everything once more.  New kernels compile in as many processes as the
thread setting allows (UI: "Threads per rank"; scripts:
`hydrogen.parallel.set_threads(n)` before `instantiate`): a 1000-cell water
front with no cached kernels builds in 17 s on one, 8.4 s on six.  On a
100-cell advective water pipe the run time drops by about 40 %.

The option `numba_inline` (UI: next to `numba`) picks which table lookups
numba inlines into the compiled kernels.  It only changes how long the first
build takes against how fast the model runs; results are identical, and a
build from the cache takes the same time with every choice.  On a
1000-cell water front:

| `numba_inline` | first build | run |
|---|---|---|
| `"all"` (default) | 22.6 s | 2.55 s |
| `"value"` | 16.9 s | 2.69 s |
| `"none"` | 14.0 s | 2.82 s |

From a script: `model.instantiate(numba=True, numba_inline="value")`, or
`"numba_inline": "value"` in the `sim_options.instantiate` group of a spec.

If a requested CoolProp backend cannot be built -- e.g. `BICUBIC&HEOS`, whose
tables start at the triple-point pressure (CO2: 5.2 bar) -- `make_medium`
uses `"tabulated": true` instead and raises a `MediumFallbackWarning`.

## 8. Media: batch property evaluation

A CoolProp media entry (no `tabulated`, provider `coolprop`) takes
`"batch"` (default `true`).  A vectorised equation template then hands the
medium all its cells in one array call (`CoolPropMedium.batch_modules`)
instead of a Python loop over the cached scalar evaluators.  Results are
identical.  Measured on a water pipe with an advected temperature front
(`BICUBIC&HEOS`, 150 s):

| cells | scalar | batch | tabulated |
|---|---|---|---|
| 10 | 0.8 s | 0.7 s | 0.9 s |
| 30 | 2.5 s | 2.3 s | 1.9 s |
| 100 | 10.4 s | 8.6 s | 5.1 s |
| 300 | 37.7 s | 28.6 s | 13.8 s |

Batch is never slower, so it has no size threshold; `"batch": false` keeps
the scalar path.  A tabulated medium is faster still from about 30 cells on.
With full `HEOS` the equation-of-state flash dominates (water: ~200 s at 10
cells) and both paths tie.  `serialize_medium` writes the key only when it
is `false`.  In Python, `CoolPropMedium(..., batch=True)` makes
`medium.modules` the batch set (the default there stays `False`).
