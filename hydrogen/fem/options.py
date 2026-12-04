"""Catalogue of FEM block options: one entry per setting that affects
stability, accuracy, speed or memory.

Each `Option` carries its type, default, valid choices or range, what it
affects, an explanation and when to change it.  The catalogue validates the
``options`` section of a FEM spec (`hydrogen.fem.spec`), drives UI forms and
the agent's schema (`schema()`), and is the place diagnostics point to when
they suggest a change.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["Option", "OPTIONS", "validate_options", "schema", "option_table"]

STABILITY, ACCURACY, SPEED, MEMORY = "stability", "accuracy", "speed", "memory"


@dataclass(frozen=True)
class Option:
    name: str
    type: str                       # "choice" | "bool" | "int" | "dict" | "int|None" ...
    default: object
    doc: str
    affects: tuple = ()
    choices: tuple | None = None
    when: str = ""                  # when to change it
    minimum: float | None = None
    group: str = "solver"
    related: tuple = field(default=())   # diagnostic cause codes that point here

    def check(self, value) -> str | None:
        """Error text for ``value``, or None."""
        t = self.type
        if self.choices is not None:
            if value not in self.choices:
                return f"{self.name}: {value!r} is not one of {list(self.choices)}"
            return None
        if value is None and "None" in t:
            return None
        if t.startswith("bool") and not isinstance(value, bool):
            return f"{self.name}: expected true/false, got {value!r}"
        if t.startswith("int") and not (isinstance(value, int) and not isinstance(value, bool)):
            return f"{self.name}: expected an integer, got {value!r}"
        if t.startswith("dict") and not isinstance(value, dict):
            return f"{self.name}: expected an object, got {value!r}"
        if self.minimum is not None and isinstance(value, (int, float)) and value < self.minimum:
            return f"{self.name}: {value!r} is below the minimum {self.minimum}"
        return None


OPTIONS: dict[str, Option] = {o.name: o for o in [
    Option("coupling", "choice", "monolithic", choices=("monolithic", "nested"),
           affects=(SPEED, STABILITY), group="coupling",
           doc="How the field joins the 1-D Newton system. 'monolithic': field "
               "unknowns are part of one coupled linear solve per Newton iteration "
               "(cost independent of the number of couplings). 'nested': the field "
               "is converged for every evaluation and coupled through Schur "
               "sensitivities.",
           when="Keep 'monolithic'; generic interfaces need it. 'nested' only for "
                "comparisons."),
    Option("linear_solver", "choice", "direct", choices=("direct", "krylov"),
           affects=(SPEED, MEMORY, STABILITY),
           doc="Linear solver of the coupled system: 'direct' (LU, MUMPS) or "
               "'krylov' (FGMRES + Schur fieldsplit: AMG on the field block, "
               "ILU/Schwarz on the 1-D block).",
           when="'direct' up to ~1e5 field dofs or for hard saddle-point problems; "
                "'krylov' for large meshes and many MPI ranks.",
           related=("linear_solve_failed", "memory_high")),
    Option("ksp_options", "dict", {}, affects=(SPEED, STABILITY),
           doc="PETSc options of the coupled solver (names without prefix), e.g. "
               "{'ksp_rtol': 1e-8, 'fieldsplit_fem_pc_type': 'hypre'}.",
           when="Tuning preconditioners per block; diagnostics suggest entries "
                "when Krylov iterations grow."),
    Option("petsc_options", "dict", {}, affects=(SPEED, STABILITY),
           doc="PETSc options of the field's own nonlinear solver (nested "
               "coupling / stand-alone field solves).",
           when="Rarely; the monolithic path uses ksp_options."),
    Option("jacobian", "choice", "newton", choices=("newton", "step", "frozen", "adaptive"),
           affects=(SPEED, STABILITY),
           doc="Field Jacobian policy: 'newton' (every iteration), 'step' (once "
               "per time step), 'frozen' (only when dt / scheme changes -- exact "
               "for linear problems), 'adaptive' (kept until Newton's contraction "
               "degrades, dt*a changes by >4x, or a step is rejected).",
           when="'adaptive' for mildly nonlinear transients (large speed-up); "
                "'newton' when Newton stalls.",
           related=("newton_stagnation",)),
    Option("predictor", "bool", True, affects=(SPEED,),
           doc="Start each step from the extrapolated fields x_n + dt*xdot_n.",
           when="Turn off if the extrapolation overshoots a physical bound "
                "(phase change fronts)."),
    Option("linear", "choice", "auto", choices=("auto", True, False),
           affects=(SPEED,),
           doc="Exploit problems linear in the fields and affine in interface "
               "inputs: one field solve per step. 'auto' detects it.",
           when="False to force the general path when debugging."),
    Option("quadrature_degree", "int|None", None, affects=(ACCURACY, SPEED),
           group="numerics", minimum=1,
           doc="Fixed quadrature degree for all integrals (None: automatic; 2p "
               "when D(expression) needs it).",
           when="Raise for strongly nonlinear material laws; lower to cut "
                "assembly time on high-order elements.",
           related=("quadrature_degree_high",)),
    Option("fast_math", "bool", False, affects=(SPEED, STABILITY), group="compile",
           doc="Compile kernels with -O3 -ffast-math (30-40 % faster assembly); "
               "NaN/Inf may then go undetected.",
           when="Only for production runs of a model already known to be robust."),
    Option("jit_options", "dict|None", None, affects=(SPEED,), group="compile",
           doc="Raw dolfinx JIT options (override fast_math)."),
    Option("distribute_1d", "choice", "auto", choices=("auto", True, False),
           affects=(SPEED, MEMORY), group="parallel",
           doc="MPI: split the 1-D equations across ranks (each rank evaluates "
               "its share) instead of replicating them. 'auto': from 1000 1-D "
               "unknowns.",
           when="Force True for large 1-D networks on few ranks; False to debug."),
]}


def validate_options(options: dict, where: str = "options") -> list[str]:
    errors = []
    if not isinstance(options, dict):
        return [f"{where}: must be an object"]
    for k, v in options.items():
        opt = OPTIONS.get(k)
        if opt is None:
            errors.append(f"{where}.{k}: unknown option; known: {sorted(OPTIONS)}")
            continue
        msg = opt.check(v)
        if msg:
            errors.append(f"{where}.{msg}")
    return errors


def schema() -> dict:
    """JSON-schema-like description of every option (for UI and agent)."""
    out = {}
    for o in OPTIONS.values():
        out[o.name] = {
            "type": o.type, "default": o.default, "choices": list(o.choices) if o.choices else None,
            "minimum": o.minimum, "affects": list(o.affects), "group": o.group,
            "doc": o.doc, "when": o.when, "related_causes": list(o.related),
        }
    return out


def option_table() -> str:
    """Markdown table of the catalogue (for docs)."""
    lines = ["| Option | Default | Choices | Affects | What it does | When to change |",
             "|---|---|---|---|---|---|"]
    for o in OPTIONS.values():
        ch = ", ".join(repr(c) for c in o.choices) if o.choices else o.type
        lines.append(f"| `{o.name}` | `{o.default!r}` | {ch} | {', '.join(o.affects)} "
                     f"| {o.doc} | {o.when} |")
    return "\n".join(lines)
