"""`FEMModel` -- a finite-element field model that is a first-class hydrogen `Model`.

The model exposes a few *interface* variables (patch temperatures, heat flows,
probe values, input signals) and adds one residual row per output::

    y_o - Out_o(u, t-block) = 0

``Out_o`` is an opaque SymPy function (see `hydrogen.fem.symbolic`), so
hydrogen's reducers / BLT / lambdify run unchanged.  Two couplings:

* ``coupling="monolithic"`` (default): ``Out_o`` is the output functional at
  the CURRENT fields and the field DOFs ``x`` join hydrogen's Newton step --
  `hydrogen.fem.monolithic` solves ``[[A, C], [B, J]] [dx; dy] = [R; r]`` once
  per iteration (``A = dR/dx``, ``C = dR/du du/dy``, ``B = dr/dOut dOut/dx``).
* ``coupling="nested"``: ``Out_o`` solves ``R(x; u) = 0`` for the given inputs
  and its partials are the condensed Schur block
  ``dOut/du = L * dx/du + dJ/du``, ``A dx/du = -dR/du``.

Both are Newton on the same coupled (1-D + FEM) system.

Time integration uses hydrogen's global one-step closure
``x = p0*x_prev + dt*a*der + (p1 + dt*b)*der_prev`` for every dynamic field, so
Crank-Nicolson, implicit Euler and TR-BDF2 (and the adaptive controllers built
on them) apply to the fields too.  At ``dt == 0`` (``initialise``) dynamic
fields are pinned and their rates (plus every algebraic field) are solved for
-- the FEM analogue of hydrogen's consistency solve.

Subclass hooks (all optional except mesh/fields/residual)::

    declare_mesh(comm)                -> FEMMesh
    declare_integration_factor(x)     -> number | UFL expression: how much of the
                                         real body a unit of the mesh stands for
    declare_regions()                 -> {group: [regions...]}
    declare_materials()               -> {region: Material}
    declare_fields()                  -> {name: Field}
    declare_components()              -> hydrogen side: add_parameter / add_input /
                                         add_interface_bundle
    declare_residual(f, v, m, D, dx, ds, p, x, n, t)   -> UFL form (sum over fields)
    declare_dirichlet(p)              -> [(field, surface, value), ...]
    declare_outputs(f, m, dx, ds, p)  -> {name: scalar UFL form | PointProbe}

Hook arguments are bound by *name*, so declare only what you use.

``dx``, ``ds`` and ``dS`` contain the integration factor, so equations, sources,
outputs, `region_volume`, `energy` and interfaces (patch areas, averages, flows)
are those of the real body.  Plain ``ufl.dx`` does not contain it.
"""

from __future__ import annotations

import inspect
import itertools
import os
import time
import warnings
import weakref

import numpy as np
import scipy.sparse as sps
import sympy as sp
from mpi4py import MPI
from petsc4py import PETSc

import basix
import dolfinx
import ufl
from dolfinx import fem
from dolfinx import mesh as dmesh
from dolfinx.fem import petsc as fpetsc

from ..components.control.control_components import RealSignal
from ..components.thermofluid.ports import ThermalPort_TQ
from ..model import Model, NewtonConvergenceFailure, Parameter, Variable
from .materials import Material, MaterialView
from .interfaces import Average, Distributed, Input, Integral, InterfacePort, LocalFlux, \
    Mean, UniformFlux
from .mesh import FEMMesh, release_heap
from .partition import Partition, Whole
from .symbolic import build_output_functions

__all__ = ["FEMModel", "Field", "PointProbe", "FEMSolveError"]

_SCALAR = PETSc.ScalarType
_T_BLOCK = ("t", "t_prev", "dt", "sch_p0", "sch_p1", "sch_a", "sch_b")
_uid = itertools.count()


class FEMSolveError(RuntimeError):
    pass


class Field:
    """An FEM unknown -- the field analogue of `Variable` / `DifferentialVariable`.

    ``dynamic=True`` fields carry a time derivative (``D(T)`` in the residual)
    and are advanced by hydrogen's integration scheme; ``dynamic=False`` fields
    are algebraic (solved at every instant, e.g. an electric potential).
    ``region`` restricts the field to a named region (a submesh).
    ``initial`` is a number, a callable ``f(x) -> array`` or the name of a
    model parameter.
    """

    def __init__(self, element=("Lagrange", 1), *, dynamic: bool = True,
                 initial=0.0, region: str | None = None, atol: float = 1e-6,
                 unit: str | None = None):
        self.element = element
        self.dynamic = bool(dynamic)
        self.initial = initial
        self.region = region
        #: absolute tolerance used by adaptive step control on this field
        self.atol = float(atol)
        #: shown by viewers; not used in the equations
        self.unit = unit

    def __repr__(self):
        kind = "dynamic" if self.dynamic else "algebraic"
        where = f", region={self.region!r}" if self.region else ""
        return f"Field({self.element!r}, {kind}{where})"


class PointProbe:
    """Value of a field at a point (an FEM output); ``component`` selects the
    component of a vector field."""

    def __init__(self, field, point, component=None):
        self.field = field
        self.point = np.asarray(point, dtype=float)
        self.component = component


class _NeedQuadrature(Exception):
    """Internal: D(expression) needs a fixed quadrature degree -> rebuild forms."""


class _NS:
    """Attribute namespace (``f.T``, ``v.T``, ``p.T_amb``)."""

    def __init__(self, items: dict):
        self.__dict__.update(items)

    def __getitem__(self, k):
        return self.__dict__[k]

    def __contains__(self, k):
        return k in self.__dict__

    def __iter__(self):
        return iter(self.__dict__)


class _WeightedMeasure(ufl.Measure):
    """A UFL measure that multiplies every integrand by the model's integration
    factor.  Choosing a subdomain, a degree etc. of it keeps the factor."""

    __slots__ = ("_factor",)
    __array_ufunc__ = None                   # (numpy numbers: use __rmul__)

    def __init__(self, base: ufl.Measure, factor):
        super().__init__(base.integral_type(), **self._parts(base))
        self._factor = factor

    @staticmethod
    def _parts(m):
        return dict(domain=m.ufl_domain(), subdomain_id=m.subdomain_id(),
                    metadata=m.metadata(), subdomain_data=m.subdomain_data(),
                    intersect_measures=m.intersect_measures())

    def reconstruct(self, *args, **kw):
        return _WeightedMeasure(super().reconstruct(*args, **kw), self._factor)

    def __rmul__(self, integrand):
        if isinstance(integrand, (int, float, np.number)):
            integrand = ufl.as_ufl(float(integrand))
        if not isinstance(integrand, ufl.core.expr.Expr):
            return NotImplemented
        # the same on both sides of an interior facet
        w = self._factor("+") if self.integral_type() == "interior_facet" else self._factor
        return (w * integrand) * ufl.Measure(self.integral_type(), **self._parts(self))


class _NamedMeasure:
    """``dx("sand")`` / ``ds("outer")`` / ``dx()`` resolved through `FEMMesh` names."""

    def __init__(self, base: ufl.Measure, lookup, whole_names=("all",)):
        self._base, self._lookup, self._whole = base, lookup, whole_names

    def __call__(self, name=None, **kw):
        if name is None or name in self._whole:
            return self._base(**kw) if kw else self._base
        if isinstance(name, (list, tuple)):
            tags = tuple(t for n in name for t in self._lookup(n))
        else:
            tags = self._lookup(name)
        return self._base(tags, **kw)

    def __rmul__(self, integrand):
        return integrand * self._base


def _bind_hook(fn, available: dict, hook: str):
    sig = inspect.signature(fn)
    kw = {}
    for name, prm in sig.parameters.items():
        if prm.kind in (prm.VAR_POSITIONAL, prm.VAR_KEYWORD):
            continue
        if name in available:
            kw[name] = available[name]
        elif prm.default is prm.empty:
            raise TypeError(f"{hook}(): unknown argument {name!r}; available: "
                            f"{sorted(available)}")
    return fn(**kw)


def _lowered(e):
    from ufl.algorithms.apply_algebra_lowering import apply_algebra_lowering
    return apply_algebra_lowering(e)


def _diff_wrt(expr, target):
    """d expr / d target for an expression (``target`` a Function or Constant)."""
    from ufl.algorithms.apply_derivatives import apply_derivatives
    var = ufl.variable(target)
    e = ufl.replace(_lowered(expr), {target: var})
    return apply_derivatives(ufl.diff(e, var))


_CONST_INDEX: dict = {}      # id(form) -> (form, {id(constant): [integrals]})
_DIFF_CACHE: dict = {}       # (id(form), id(constant)) -> derivative form | None


def _integrals_by_constant(form):
    """Which integrals of ``form`` contain which constants (built once per form:
    with one surface integral per coupling patch, differentiating every
    integral for every input would be quadratic in the number of couplings)."""
    hit = _CONST_INDEX.get(id(form))
    if hit is not None and hit[0] is form:
        return hit[1]
    from ufl.algorithms.analysis import extract_constants
    index: dict = {}
    for itg in form.integrals():
        for c in extract_constants(itg.integrand()):
            index.setdefault(id(c), []).append(itg)
    _CONST_INDEX[id(form)] = (form, index)
    return index


def _diff_form_wrt_constant(form, const):
    """Form derivative w.r.t. a `fem.Constant` (UFL's `derivative` refuses
    Constants); returns ``None`` when ``const`` does not appear."""
    if form is None:
        return None
    key = (id(form), id(const))
    hit = _DIFF_CACHE.get(key)
    if hit is not None and hit[0] is form:
        return hit[1]
    out = []
    for itg in _integrals_by_constant(form).get(id(const), ()):
        d = _diff_wrt(itg.integrand(), const)
        if isinstance(d, ufl.constantvalue.Zero):
            continue
        out.append(itg.reconstruct(integrand=d))
    res = ufl.Form(out) if out else None
    _DIFF_CACHE[key] = (form, res)
    return res


def _nonempty(form):
    if form is None:
        return None
    from ufl.algorithms import expand_derivatives
    form = expand_derivatives(form)
    return None if form.empty() else form


class FEMModel(Model):
    """Base class for FEM field models (see module docstring)."""

    _is_external_block = True

    #: default PETSc options (direct LU, plain Newton); override per model
    default_petsc_options = {
        "snes_type": "newtonls",
        "snes_linesearch_type": "basic",
        "snes_rtol": 1e-10,
        "snes_atol": 1e-12,
        "snes_stol": 1e-14,
        "snes_max_it": 50,
        "ksp_type": "preonly",
        "pc_type": "lu",
        # MUMPS when PETSc has it (works in serial and under MPI)
        **({"pc_factor_mat_solver_type": "mumps"}
           if PETSc.Sys.hasExternalPackage("mumps") else {}),
    }

    def __init__(self, *, comm=None, petsc_options: dict | None = None,
                 jacobian: str = "newton", quadrature_degree: int | None = None,
                 linear="auto", coupling: str = "monolithic",
                 linear_solver: str = "direct", ksp_options: dict | None = None,
                 fast_math: bool = False, jit_options: dict | None = None,
                 predictor: bool = True, distribute_1d="auto"):
        """Options:

        ``coupling``  ``"monolithic"`` (default): the field unknowns join
                      hydrogen's Newton system -- one coupled linear solve per
                      Newton iteration, no inner FEM Newton loop and no
                      sensitivity solves (cost independent of the number of
                      couplings).  ``"nested"``: the field is converged for every
                      evaluation and coupled through Schur sensitivities.
        ``linear_solver``  monolithic only: ``"direct"`` (LU, MUMPS) or
                      ``"krylov"`` (FGMRES + Schur fieldsplit: GAMG on the field block,
                      LU on the 1-D block).  ``ksp_options`` overrides PETSc
                      options of that solver (names without prefix, e.g.
                      ``{"ksp_rtol": 1e-8, "fieldsplit_fem_pc_type": "gamg"}``).

        ``jacobian``  ``"newton"`` (exact, every iteration), ``"step"``
                      (assembled once per time step), ``"frozen"`` (assembled
                      only when ``dt`` / the scheme changes -- exact for linear
                      problems) or ``"adaptive"`` (kept until Newton's
                      contraction degrades, the effective step ``dt*a`` changes
                      by more than 4x, or a step is rejected).
        ``predictor``  start each step's Newton iteration from the extrapolated
                      fields ``x_n + dt * xdot_n`` (TR-BDF2 stage 2: from the
                      stage-1 state and slope) instead of ``x_n``.
        ``linear``    ``"auto"`` detects problems that are linear in the fields
                      and affine in the interface inputs (constant properties,
                      flux coupling); for those every evaluation after the first
                      of a step is the exact update ``x0 + X du`` -- one field
                      solve per step instead of one per Newton iteration.
                      ``False`` disables, ``True`` asserts it.
        ``fast_math`` compile the FEM kernels with ``-O3 -ffast-math`` (about
                      30-40 % faster assembly).  Off by default: fast-math lets
                      the compiler assume NaN / Inf never occur, so a material
                      law that produces them (e.g. ``sqrt`` of a negative
                      argument in a bad Newton iterate) may then fail
                      silently or late instead of being caught.
        ``jit_options``  raw dolfinx JIT options (override ``fast_math``).
        ``distribute_1d``  monolithic, MPI only: split the 1-D equations
                      across ranks (each rank evaluates and owns its share of
                      the rows; rows calling FEM outputs are evaluated on
                      every rank) instead of replicating the whole 1-D system.
                      ``"auto"`` (default) enables it from 1000 1-D unknowns.
        ``quadrature_degree``  fixed degree for all integrals (``None``: automatic,
                      fixed to ``2p`` only when ``D(expression)`` needs it --
                      the usual rule for degree-``p`` Lagrange elements).
        """
        if jacobian not in ("newton", "step", "frozen", "adaptive"):
            raise ValueError("jacobian must be 'newton', 'step', 'frozen' or 'adaptive'")
        self._predictor = bool(predictor)
        self._rk_lag = False         # set during `hydrogen.kencarp`'s iteration
        if linear not in ("auto", True, False):
            raise ValueError("linear must be 'auto', True or False")
        if coupling not in ("monolithic", "nested"):
            raise ValueError("coupling must be 'monolithic' or 'nested'")
        if linear_solver not in ("direct", "krylov"):
            raise ValueError("linear_solver must be 'direct' or 'krylov'")
        self._coupling = coupling
        jit = {"cffi_extra_compile_args": ["-O3", "-ffast-math"]} if fast_math else {}
        jit.update(jit_options or {})
        self._jit = jit or None
        self._linear_solver = linear_solver
        if distribute_1d not in ("auto", True, False):
            raise ValueError("distribute_1d must be 'auto', True or False")
        self._distribute_1d = distribute_1d
        self._ksp_user = dict(ksp_options or {})
        self._xver = 0
        self._inver = 0          # bumped when interface input values change
        self._linear_opt = linear
        self.comm = comm if comm is not None else MPI.COMM_WORLD
        if self.comm.size > 1 and "OMP_NUM_THREADS" not in os.environ:
            warnings.warn(
                "running FEM under MPI without OMP_NUM_THREADS set: threaded "
                "BLAS/MUMPS on every rank oversubscribes the cores (often ~10x "
                "slower); launch with OMP_NUM_THREADS=1", RuntimeWarning, stacklevel=2)
        self._petsc_user = dict(petsc_options or {})
        self._jac_policy = jacobian
        self._qdeg = quadrature_degree
        self._uid = next(_uid)
        self._inputs: list[tuple[str, object]] = []      # (name, Parameter|Variable)
        self._bundles: list[dict] = []
        #: bundle heat-flow inputs ``{name: (bundle index, patch)}``: applied
        #: through one facet coefficient per bundle, not one Constant each
        self._bundle_inputs: dict[str, tuple[int, int]] = {}
        #: generic interfaces (`add_interface`) and their input channels
        #: ``{name: (interface index, channel, patch)}``
        self._ifaces: list[dict] = []
        self._iface_inputs: dict[str, tuple[int, str, int]] = {}
        self._user_output_vars: dict[str, Variable] = {}
        self._fem_modules: dict = {}
        self._root = None
        self._store = None
        self._recorder = None          # `hydrogen.fem.view.FieldRecorder`
        self.reset_stats()
        self._built = False
        self.build_stats: dict = {}
        super().__init__()
        # mesh, spaces and forms are built at `instantiate` (`_ext_build`), when
        # the whole model tree -- and later its connections -- exist; touching
        # a built attribute earlier builds on demand (`__getattr__`)
        self._ready = True

    def __getattr__(self, name):
        d = self.__dict__
        if d.get("_ready") and d.get("_built") is False and not name.startswith("__"):
            self._ext_build()
            return getattr(self, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def _ext_build(self):
        """Build mesh, function spaces, forms and outputs (once)."""
        if self.__dict__.get("_built"):
            return
        self._built = True
        _t0 = time.perf_counter()
        self._build()
        self.build_stats["t_total"] = time.perf_counter() - _t0

    def _form(self, f, entity_maps=None):
        """`fem.form` with this model's JIT options.

        Per-patch forms (one exterior-facet integral over one facet tag -- patch
        areas, patch averages, their derivatives, interface flux columns) are
        compiled ONCE per family and instantiated for every other patch from
        the compiled template with its own facet entities, constants and
        coefficients: no UFL analysis / JIT-cache lookup per patch (~7 ms
        each), so building a model with thousands of couplings stays cheap."""
        if isinstance(f, (list, tuple)) and f and all(isinstance(x, ufl.Form) for x in f):
            return [self._form(x, entity_maps) for x in f]
        if isinstance(f, ufl.Form) and not entity_maps:
            tf = self._templated_form(f)
            if tf is not None:
                return tf
        return fem.form(f, entity_maps=entity_maps, jit_options=self._jit)

    def _templated_form(self, f):
        integrals = f.integrals()
        if len(integrals) != 1:
            return None
        itg = integrals[0]
        sid = itg.subdomain_id()
        if itg.integral_type() != "exterior_facet" or not isinstance(sid, int):
            return None
        sd = itg.subdomain_data()
        if sd is None:
            return None
        from ufl.algorithms.analysis import extract_coefficients, extract_constants
        consts = extract_constants(f)
        coeffs = extract_coefficients(f)
        text = str(itg.integrand())
        # positional renaming (longest labels first so c_1 does not hit c_12)
        labels = [(str(c), f"@C{k}") for k, c in enumerate(consts)] + \
                 [(str(c), f"@F{k}") for k, c in enumerate(coeffs)]
        for lab, rep in sorted(labels, key=lambda t: -len(t[0])):
            text = text.replace(lab, rep)
        key = (text, tuple(sorted(itg.metadata().items(), key=str)), id(sd),
               tuple(c.ufl_shape for c in consts),
               tuple(id(c.ufl_function_space()) for c in coeffs),
               tuple(id(a.ufl_function_space()) for a in f.arguments()))
        cache = self.__dict__.setdefault("_form_templates", {})
        tpl = cache.get(key)
        if tpl is None:
            compiled = fem.compile_form(self.comm, f, jit_options=self._jit)
            cache[key] = {"cf": compiled, "sid": sid, "consts": consts, "coeffs": coeffs}
            self.stats["templates"] = self.stats.get("templates", 0) + 1
            return fem.create_form(compiled, [a.ufl_function_space() for a in f.arguments()],
                                   self.mesh, self._facet_domains(sd, sid, sid),
                                   dict(zip(coeffs, coeffs)), dict(zip(consts, consts)))
        if len(consts) != len(tpl["consts"]) or len(coeffs) != len(tpl["coeffs"]):
            return None
        self.stats["templated_forms"] = self.stats.get("templated_forms", 0) + 1
        return fem.create_form(tpl["cf"], [a.ufl_function_space() for a in f.arguments()],
                               self.mesh, self._facet_domains(sd, sid, tpl["sid"]),
                               dict(zip(tpl["coeffs"], coeffs)), dict(zip(tpl["consts"], consts)))

    def _facet_domains(self, tags, sid, as_id):
        """Integration entities of facet tag ``sid``, registered under the
        template's subdomain id ``as_id``."""
        from dolfinx.fem.forms import get_integration_domains
        ents = get_integration_domains(fem.IntegralType.exterior_facet, tags, [sid])
        return {fem.IntegralType.exterior_facet: [(as_id, e) for _, e in ents]}

    # ================================================================== #
    # user-facing declaration helpers (call from declare_components)
    # ================================================================== #
    def add_parameter(self, name, value, unit=None, description=None):
        """A hydrogen `Parameter` visible to the FEM forms as ``p.<name>``."""
        self.add_component(name, Parameter(value, unit, description))
        self._inputs.append((name, self.components[name]))
        return self.components[name]

    def use_parameter(self, name, parameter):
        """Make a `Parameter` of another component (usually the one that holds
        this block) visible to the FEM forms as ``p.<name>``."""
        self._inputs.append((name, parameter))
        return parameter

    def add_input(self, name, value=0.0, unit=None, require_connection=True):
        """An input signal (``RealSignal`` port ``name``) visible as ``p.<name>``."""
        var = Variable(value, unit)
        self.add_component(name, var)
        self.add_port(name, RealSignal.as_input(self, var, name=name,
                                                require_connection=require_connection))
        self._inputs.append((name, var))
        return var

    def add_interface_bundle(self, name, surface, n=None, partition=None,
                             field="T", T_init=293.15, Q_atol=1e-6):
        """``n`` thermal ports ``{name}_{i}`` on the patches of ``surface``.

        Per patch ``i``: ``Q_dot`` (flow into the solid) is an *input* applied as a
        uniform Neumann flux ``Q_i / A_i`` over the patch; ``T`` is an *output*,
        the patch-average of ``field``.  ``partition`` defaults to `Whole` for
        ``n in (None, 1)``; otherwise pass e.g. ``AlongPath(path, n)``.
        ``Q_atol`` [W] is the absolute tolerance the adaptive step controllers
        use for the patch heat flows (they start from zero).
        """
        if partition is None:
            if n not in (None, 1):
                raise ValueError("add_interface_bundle: n > 1 needs a partition "
                                 "(e.g. AlongPath(path, n))")
            partition = Whole()
        if not isinstance(partition, Partition):
            raise TypeError("partition must be a hydrogen.fem partition")
        n = partition.n if n is None else int(n)
        if n != partition.n:
            raise ValueError(f"add_interface_bundle: n={n} but partition has {partition.n}")
        ports, T_vars, Q_vars = [], [], []
        for i in range(n):
            T = Variable(T_init, "K")
            Q = Variable(0.0, "W", atol=Q_atol)
            self.add_component(f"{name}_T_{i}", T)
            self.add_component(f"{name}_Q_{i}", Q)
            port = ThermalPort_TQ(self, channels={"T": T, "Q_dot": Q},
                                  flow_orientation="in")
            self.add_port(f"{name}_{i}", port)
            ports.append(port)
            T_vars.append(T)
            Q_vars.append(Q)
            self._inputs.append((f"{name}_Q_{i}", Q))
            self._bundle_inputs[f"{name}_Q_{i}"] = (len(self._bundles), i)
        self._bundles.append({"name": name, "surface": surface, "partition": partition,
                              "field": field, "ports": ports, "T": T_vars, "Q": Q_vars})

    def bundle_ports(self, name):
        """The list of `ThermalPort_TQ` of bundle ``name`` (patch order)."""
        for b in self._bundles:
            if b["name"] == name:
                return list(b["ports"])
        raise KeyError(f"no interface bundle {name!r}")

    def add_interface(self, name, surface, channels, *, n=None, partition=None,
                      port="auto", initial=None, depth=None, axisymmetric=False,
                      cross_section=None, flow_orientation="in", atol=None):
        """Couple ``surface`` (split into patches by ``partition``) through one
        port per patch, ``{name}_{i}``, whose ``channels`` map onto fields --
        see `hydrogen.fem.interfaces` (``Average``, ``Mean``, ``Integral``,
        ``LocalFlux``, ``Input``, ``UniformFlux``, ``Distributed``).

        ``port``: a port class (e.g. ``ThermalPort_TQ``) or ``"auto"`` (adopt
        the kind of the connected port).  ``initial``: ``{channel: value}``.
        ``depth`` / ``axisymmetric`` / ``cross_section``: measure factor for
        2-D planar, 2-D axisymmetric (r = x[0]) and 1-D models whose equations
        do not declare an integration factor (with one, leave them out), so averages
        and flows are physical.  ``atol``: ``{channel: tol}`` for the step
        controllers.  Monolithic coupling only.
        """
        if self._coupling != "monolithic":
            raise NotImplementedError("add_interface needs coupling='monolithic'")
        if partition is None:
            if n not in (None, 1):
                raise ValueError("add_interface: n > 1 needs a partition")
            partition = Whole()
        if not isinstance(partition, Partition):
            raise TypeError("partition must be a hydrogen.fem partition")
        n = partition.n if n is None else int(n)
        if n != partition.n:
            raise ValueError(f"add_interface: n={n} but partition has {partition.n}")
        if sum(x is not None and x is not False for x in (depth, axisymmetric or None,
                                                         cross_section)) > 1:
            raise ValueError("add_interface: give at most one of depth / axisymmetric / "
                             "cross_section")
        initial, atol = dict(initial or {}), dict(atol or {})
        known = (Average, Mean, Integral, LocalFlux, Input, UniformFlux, Distributed)
        for ch, spec in channels.items():
            if not isinstance(spec, known):
                raise TypeError(f"interface {name!r}: channel {ch!r} must be one of "
                                f"{[k.__name__ for k in known]}")
        ii = len(self._ifaces)
        flows = tuple(ch for ch, spec in channels.items() if spec.flux)
        ports, vars_ = [], {ch: [] for ch in channels}
        for i in range(n):
            bind = {}
            for ch, spec in channels.items():
                var = Variable(float(initial.get(ch, 0.0)), atol=atol.get(ch))
                vname = f"{name}_{ch}_{i}"
                self.add_component(vname, var)
                bind[ch] = var
                vars_[ch].append(var)
                if not spec.output:
                    self._inputs.append((vname, var))
                    self._iface_inputs[vname] = (ii, ch, i)
            if port == "auto":
                pt = InterfacePort(self, bind, flow_channels=flows,
                                   flow_orientation=flow_orientation)
            else:
                pt = port(self, channels=bind, flow_orientation=flow_orientation)
            self.add_port(f"{name}_{i}", pt)
            ports.append(pt)
        self._ifaces.append({"name": name, "surface": surface, "partition": partition,
                             "channels": dict(channels), "vars": vars_, "ports": ports,
                             "depth": depth, "axisymmetric": bool(axisymmetric),
                             "cross_section": cross_section, "iface": True})

    def interface_ports(self, name):
        """The ports ``{name}_{i}`` of interface ``name`` (patch order)."""
        for I in self._ifaces:
            if I["name"] == name:
                return list(I["ports"])
        raise KeyError(f"no interface {name!r}")

    # residual helpers ------------------------------------------------- #
    def robin(self, u, v, h, T_inf, on):
        """Robin / Newton-cooling term ``h (u - T_inf) v ds(on)``."""
        return h * (u - T_inf) * v * self._ds(on)

    def neumann(self, v, q, on):
        """Prescribed flux ``q`` INTO the domain on ``on`` (``-q v ds``)."""
        return -q * v * self._ds(on)

    # -- finite-volume (DG0) and weak-boundary helpers ------------------- #
    def cell_centres(self):
        """Cell midpoints as a DG0 vector field (cached)."""
        xc = self.__dict__.get("_xc")
        if xc is None:
            gdim = self.mesh.geometry.dim
            xc = fem.Function(fem.functionspace(self.mesh, ("DG", 0, (gdim,))))
            xc.interpolate(lambda X: X[:gdim])          # DG0 interpolation = midpoint
            self._xc = xc
        return xc

    def two_point_flux(self, k, u, v, on=None):
        """Cell-centred FV diffusion ``k (u_K - u_L) / d_KL`` over interior
        facets (``on``: a named interior surface, default all).  Exact for
        linear fields on orthogonal meshes (boxes, extrusions); on skewed
        cells it carries the usual non-orthogonality error."""
        xc = self.cell_centres()
        d = ufl.sqrt(ufl.dot(ufl.jump(xc), ufl.jump(xc)))
        dS = self._dS_base if on is None else self._dS(on)
        k_f = ufl.avg(k) if isinstance(k, ufl.core.expr.Expr) and k.ufl_shape == () \
            and not isinstance(k, (ufl.constantvalue.ConstantValue, fem.Constant)) else k
        return k_f * ufl.jump(u) * ufl.jump(v) / d * dS

    def upwind_flux(self, b, u, v, on=None):
        """First-order upwind advection ``(b.n) u_upwind`` over interior facets
        (``b`` a velocity field / vector)."""
        n = self._n
        bn = ufl.dot(ufl.avg(b) if isinstance(b, fem.Function) else b, n("+"))
        up = ufl.conditional(ufl.gt(bn, 0), u("+"), u("-"))
        dS = self._dS_base if on is None else self._dS(on)
        return bn * up * ufl.jump(v) * dS

    def weak_dirichlet(self, u, v, g, on, k=1.0, kind="auto", penalty=10.0):
        """``u = g`` on ``on`` imposed weakly.

        ``kind="two_point"`` (DG0 / FV): flux ``k (u - g) / d`` to the face,
        ``d`` the centre-to-face distance.  ``kind="nitsche"`` (continuous or
        DG fields): symmetric Nitsche with penalty ``penalty * k / h``.
        ``"auto"`` picks two-point for degree-0 fields."""
        ds = self._ds(on)
        if kind == "auto":
            deg = u.function_space.ufl_element().embedded_superdegree
            kind = "two_point" if deg == 0 else "nitsche"
        if kind == "two_point":
            d = ufl.dot(ufl.SpatialCoordinate(self.mesh) - self.cell_centres(), self._n)
            return k * (u - g) / d * v * ds
        if kind == "nitsche":
            n, h = self._n, ufl.CellDiameter(self.mesh)
            return (-k * ufl.dot(ufl.grad(u), n) * v
                    - k * ufl.dot(ufl.grad(v), n) * (u - g)
                    + penalty * k / h * (u - g) * v) * ds
        raise ValueError("weak_dirichlet kind must be 'auto', 'two_point' or 'nitsche'")

    # default (empty) hooks -------------------------------------------- #
    def declare_mesh(self, comm):
        raise NotImplementedError("FEMModel subclasses must implement declare_mesh(comm)")

    def declare_integration_factor(self, x):
        """What every integral is multiplied by, at the coordinates ``x``: e.g.
        ``2 * ufl.pi * x[0]`` for an axisymmetric body meshed in (r, z), the depth
        of a plane one, the number of copies of a solved slice.  A number or a
        UFL expression of ``x``, positive inside the mesh; None: 1.

        It must not change during a run.  Terms that the weak form itself gains in
        other coordinates (the hoop strain ``u_r / r``) stay up to the residual."""
        return None

    def declare_regions(self):
        return {}

    def declare_materials(self):
        return {}

    def declare_fields(self):
        raise NotImplementedError("FEMModel subclasses must implement declare_fields()")

    def declare_residual(self):
        raise NotImplementedError("FEMModel subclasses must implement declare_residual(...)")

    def declare_dirichlet(self):
        return []

    def declare_outputs(self):
        return {}

    def view_copies(self):
        """For a block that solves only a part of a symmetric body: the matrices
        (3 x 3) that turn or mirror it into all parts, itself first.  Only the
        3-D view uses them; integrals must be scaled where they are declared."""
        return []

    # ================================================================== #
    # build
    # ================================================================== #
    def _build(self):
        comm = self.comm
        bs = self.build_stats
        _t0 = time.perf_counter()
        fm = self.declare_mesh(comm)
        bs["t_mesh"] = time.perf_counter() - _t0
        if not isinstance(fm, FEMMesh):
            raise TypeError("declare_mesh must return a hydrogen.fem.FEMMesh")
        release_heap()   # mesh generator (gmsh) scratch -> back to the OS
        for gname, members in (self.declare_regions() or {}).items():
            fm.add_group(gname, members)
        self.fmesh = fm
        msh = fm.mesh
        self.mesh = msh
        tdim, fdim = fm.tdim, fm.fdim

        # ---- constants: inputs + time block --------------------------
        self._consts = {}
        for name, comp in self._inputs:
            if name in self._bundle_inputs or name in self._iface_inputs:
                continue
            self._consts[name] = fem.Constant(msh, _SCALAR(comp.value))
        #: generic inputs (one fem.Constant each) as (input index, name)
        self._gen_in = [(j, name) for j, (name, _) in enumerate(self._inputs)
                        if name not in self._bundle_inputs and name not in self._iface_inputs]
        for ii, I in enumerate(self._ifaces):
            I["in_pos"] = {ch: np.array([j for j, (name, _) in enumerate(self._inputs)
                                         if self._iface_inputs.get(name, (None, None))[:2]
                                         == (ii, ch)], dtype=np.int64)
                           for ch, spec in I["channels"].items() if not spec.output}
        for bi, b in enumerate(self._bundles):
            b["in_pos"] = np.array([j for j, (name, _) in enumerate(self._inputs)
                                    if self._bundle_inputs.get(name, (None,))[0] == bi],
                                   dtype=np.int64)
        self._tconst = {k: fem.Constant(msh, _SCALAR(0.0)) for k in _T_BLOCK}
        for k, v in zip(("sch_p0", "sch_p1", "sch_a", "sch_b"), (1.0, 0.0, 0.5, 0.5)):
            self._tconst[k].value = v

        # ---- fields ---------------------------------------------------
        specs = self.declare_fields()
        if not specs:
            raise ValueError("declare_fields() returned no fields")
        self._field_names = list(specs)
        self._fields = specs
        self._submeshes = {}
        self._entity_maps = []
        self._V, self._u, self._uprev, self._udotprev = {}, {}, {}, {}
        self._W, self._ph = {}, {}
        for name, spec in specs.items():
            if spec.region is None:
                dom = msh
            else:
                if spec.region not in self._submeshes:
                    cells = fm.region_cells(spec.region)
                    sub, emap, _vmap, _gmap = dmesh.create_submesh(msh, tdim, cells)
                    self._submeshes[spec.region] = (sub, emap)
                    self._entity_maps.append(emap)
                dom = self._submeshes[spec.region][0]
            V = fem.functionspace(dom, spec.element)
            self._V[name] = V
            self._u[name] = fem.Function(V, name=name)
            if spec.dynamic:
                self._uprev[name] = fem.Function(V, name=f"{name}_prev")
                self._udotprev[name] = fem.Function(V, name=f"{name}_rate_prev")
                self._W[name] = fem.Function(V, name=f"{name}_rate")
                self._ph[name] = fem.Function(V, name=f"__D_{name}")
        if not any(s.dynamic for s in specs.values()):
            self._dynamic = False
        else:
            self._dynamic = True

        # ---- interface patches: facet -> patch index ----------------------
        for b in self._bundles + self._ifaces:
            self._bundle_facets(b)

        _t0 = time.perf_counter()
        try:
            self._build_forms()
        except _NeedQuadrature:
            deg = max((spec.element[1] if isinstance(spec.element, tuple) else 1)
                      for spec in self._fields.values())
            # what the factor adds (the history lives at these points)
            self._qdeg = 2 * deg + self._factor_degree
            self._build_forms()
        bs["t_forms_outputs"] = time.perf_counter() - _t0 - bs.get("t_outputs", 0.0)

    def _integration_factor(self, x):
        """The declared factor as a UFL scalar, or None for 1."""
        w = _bind_hook(self.declare_integration_factor, {"x": x, "model": self},
                       "declare_integration_factor")
        if w is None:
            return None
        if isinstance(w, (int, float, np.number)):
            if not (np.isfinite(w) and w > 0):
                raise ValueError(f"declare_integration_factor: must be positive, got {w!r}")
            return None if w == 1 else fem.Constant(self.mesh, _SCALAR(float(w)))
        w = ufl.as_ufl(w)
        if w.ufl_shape != () or w.ufl_free_indices:
            raise ValueError("declare_integration_factor: must be a scalar")
        return w

    def _check_weighted(self, F):
        """Every term of the residual must carry the factor, or none balances."""
        if self._factor is None or not isinstance(F, ufl.Form):
            return
        from ufl.corealg.traversal import unique_pre_traversal
        for integ in F.integrals():
            if not any(e is self._factor or e == self._factor
                       for e in unique_pre_traversal(integ.integrand())):
                raise ValueError(
                    "declare_residual: a term is integrated without the model's "
                    "integration factor; use the measures given as arguments (dx, ds, "
                    "dS), not ufl.dx or a ufl.Measure")

    def _build_forms(self):
        fm, msh = self.fmesh, self.mesh
        specs = self._fields
        # ---- measures --------------------------------------------------
        md = {"quadrature_degree": self._qdeg} if self._qdeg else {}
        self._dx_base = ufl.Measure("dx", domain=msh, subdomain_data=fm.cell_tags, metadata=md)
        self._ds_base = ufl.Measure("ds", domain=msh, subdomain_data=fm.facet_tags, metadata=md)
        self._dS_base = ufl.Measure("dS", domain=msh, subdomain_data=fm.facet_tags, metadata=md)
        x = ufl.SpatialCoordinate(msh)
        self._factor = self._integration_factor(x)
        self._factor_degree = 0
        if self._factor is not None:
            self._factor_degree = int(
                ufl.algorithms.estimate_total_polynomial_degree(self._factor))
            self._dx_base, self._ds_base, self._dS_base = (
                _WeightedMeasure(m, self._factor)
                for m in (self._dx_base, self._ds_base, self._dS_base))
        self._dx = _NamedMeasure(self._dx_base, fm.region_tags)
        self._ds = _NamedMeasure(self._ds_base, fm.surface_tags, whole_names=())
        self._dS = _NamedMeasure(self._dS_base, fm.surface_tags, whole_names=())

        # ---- materials ---------------------------------------------------
        mats = self.declare_materials() or {}
        DG0 = fem.functionspace(msh, ("DG", 0))
        self._chi = {}
        self._region_sig = None
        for region in mats:
            chi = fem.Function(DG0, name=f"chi_{region}")
            if region == "all":
                chi.x.array[:] = 1.0
            else:
                cells = fm.region_cells(region)
                chi.x.array[:] = 0.0
                chi.x.array[DG0.dofmap.list[cells].reshape(-1)] = 1.0
            self._chi[region] = chi
        self._x = x
        ctx = {"t": self._tconst["t"], "x": x}
        ctx.update(self._consts)
        ctx.update(self._u)
        self._mview = MaterialView(mats, self._chi, ctx)

        # ---- interface bundles: facet submesh, flux coefficient, areas -------
        self._bundle_emaps = []
        for b in self._bundles:
            self._bundle_setup(b)
        for I in self._ifaces:
            I["wgt"] = self._iface_weight(I)
            self._bundle_setup(I)

        # ---- D() machinery -------------------------------------------------
        self._qexprs = []        # [(placeholder, expr)]
        p_ns = _NS(dict(self._consts, t=self._tconst["t"], dt=self._tconst["dt"]))
        self._p = p_ns

        def D(expr):
            for name, u in self._u.items():
                if expr is u:
                    if name not in self._ph:
                        raise ValueError(f"D({name}): field {name!r} is algebraic "
                                         "(Field(dynamic=False)); it has no time derivative")
                    return self._ph[name]
            return self._quadrature_rate(expr)

        f_ns = _NS(dict(self._u))
        multi = len(self._V) > 1
        v_ns = _NS({k: (ufl.TestFunction(V, part=i) if multi else ufl.TestFunction(V))
                    for i, (k, V) in enumerate(self._V.items())})
        self._v = v_ns
        n_vec = ufl.FacetNormal(msh)
        available = {"f": f_ns, "v": v_ns, "m": self._mview, "D": D, "dx": self._dx,
                     "ds": self._ds, "dS": self._dS, "p": p_ns, "x": x, "n": n_vec,
                     "t": self._tconst["t"], "model": self}
        self._n = n_vec
        F = _bind_hook(self.declare_residual, available, "declare_residual")
        self._check_weighted(F)
        # interface Neumann terms: Q_i / A_i into the solid over patch i, as
        # ONE integral per bundle with a per-facet flux coefficient (one kernel
        # however many patches; values set by `_set_args`)
        for b in self._bundles:
            F = F - b["qf"] * v_ns[b["field"]] * self._ds(b["surface"])
        self._iface_avail = {"f": f_ns, "p": p_ns, "x": x, "n": n_vec, "m": self._mview,
                             "model": self}
        for I in self._ifaces:
            term = self._iface_terms(I, v_ns)
            if term is not None:
                F = F + term

        # ---- step / init residuals ----------------------------------------
        tc = self._tconst
        step_map, init_map = {}, {}
        for name, ph in self._ph.items():
            u = self._u[name]
            step_map[ph] = (u - tc["sch_p0"] * self._uprev[name]
                            - (tc["sch_p1"] + tc["dt"] * tc["sch_b"]) * self._udotprev[name]
                            ) / (tc["dt"] * tc["sch_a"])
            init_map[ph] = self._W[name]
        for q in self._qexprs:
            step_map[q["ph"]] = (q["expr"] - tc["sch_p0"] * q["prev"]
                                 - (tc["sch_p1"] + tc["dt"] * tc["sch_b"]) * q["rate_prev"]
                                 ) / (tc["dt"] * tc["sch_a"])
            init_map[q["ph"]] = q["chain"]
        # per-region kernels after the D() substitution (H(T) carries materials)
        F_step = self._specialise_regions(ufl.replace(F, step_map))
        F_init = self._specialise_regions(ufl.replace(F, init_map)) if self._dynamic else None

        self._unknowns = {
            "step": [self._u[n] for n in self._field_names],
            "init": [self._W[n] if specs[n].dynamic else self._u[n]
                     for n in self._field_names],
        }
        self._F = {"step": self._split_blocks(F_step)}
        if F_init is not None:
            self._F["init"] = self._split_blocks(F_init)
        self._J = {mode: self._jacobian_blocks(Fb, self._unknowns[mode])
                   for mode, Fb in self._F.items()}

        # ---- Dirichlet BCs ---------------------------------------------------
        self._build_bcs()

        # ---- nonlinear problems ------------------------------------------------
        opts = dict(self.default_petsc_options)
        opts.update(self._petsc_user)
        self._problems = {}
        self._compiled_F, self._compiled_J = {}, {}
        for mode in self._F:
            prefix = f"hfem{self._uid}_{mode}_"
            prob = fpetsc.NonlinearProblem(
                self._F[mode], self._unknowns[mode], petsc_options_prefix=prefix,
                bcs=self._bcs[mode], J=self._J[mode], kind="mpi",
                petsc_options=opts,
                entity_maps=(self._entity_maps + self._bundle_emaps) or None,
                jit_options=self._jit)
            self._wrap_jacobian(mode, prob)
            self._problems[mode] = prob
            self._compiled_F[mode] = prob.F
            self._compiled_J[mode] = prob.J

        # ---- interface bundle operators (one sparse matrix per bundle) -------
        for b in self._bundles:
            self._bundle_operator(b)
        self._bundle_layout()
        for I in self._ifaces:
            self._iface_forms(I)

        # ---- outputs -----------------------------------------------------------
        _to = time.perf_counter()
        self._build_outputs()
        self.build_stats["t_outputs"] = time.perf_counter() - _to
        self._affine = self._detect_affine() if self._coupling == "nested" else False
        if self._linear_opt is True and not self._affine:
            raise ValueError(f"{type(self).__name__}(linear=True): the problem is not "
                             "linear in the fields / affine in the interface inputs")
        if self._affine and self._jac_policy == "newton":
            # the Jacobian only changes with dt / scheme / parameters: keep it
            self._jac_policy = "frozen"
        self._memo = None
        self._base = None
        self._step_counter = 0
        # build-time UFL derivative caches hold forms alive: release them
        _CONST_INDEX.clear()
        _DIFF_CACHE.clear()
        self._apply_initial()

    def _variable_input_idx(self):
        return [j for j, (_, c) in enumerate(self._inputs) if not isinstance(c, Parameter)]

    def _detect_affine(self):
        """Linear in the unknowns and affine in the *variable* inputs (signals /
        interface flows)?  Parameters, dt and the scheme may enter anyhow: they
        only change between bases."""
        if self._linear_opt is False:
            return False
        var_consts = [self._consts[self._inputs[j][0]] for j in self._variable_input_idx()
                      if self._inputs[j][0] in self._consts]
        for mode, unk in self._unknowns.items():
            for row in self._J[mode]:
                for Jij in row:
                    if Jij is None:
                        continue
                    coeffs = Jij.coefficients()
                    if any(u in coeffs for u in unk):
                        return False
                    consts = Jij.constants()
                    if any(c in consts for c in var_consts):
                        return False
            for Fi in self._F[mode]:
                for c in var_consts:
                    d = _diff_form_wrt_constant(Fi, c)
                    if d is None:
                        continue
                    if any(u in d.coefficients() for u in unk) or \
                            any(c2 in d.constants() for c2 in var_consts):
                        return False
            for o in self._outputs:
                if "form" in o:
                    if not o["linear"][mode]:
                        return False
                    if any(c in o["form"].constants() for c in var_consts):
                        return False
        for q in self._qexprs:
            return False   # quadrature histories make the update nonlinear in general
        return True

    # ------------------------------------------------------------------ #
    def _wrap_jacobian(self, mode, prob):
        """Route SNES Jacobian evaluations through the reuse policy.

        When the policy keeps the current Jacobian, assembly is skipped and the
        KSP is told to reuse its factorisation (no refactor)."""
        J, P, (func, fargs, fkargs) = prob.solver.getJacobian()
        fargs = fargs or ()
        fkargs = fkargs or {}
        # PETSc keeps the callback where Python's garbage collector cannot see
        # it: a reference to the model or the solver in here would keep the
        # whole model, and its MPI communicators (2048 per process), for ever.
        ref = weakref.ref(self)

        def assemble_in(snes, x, J, P):
            self = ref()
            _t0 = time.perf_counter()
            func(snes, x, J, P, *fargs, **fkargs)
            self._jac_version += 1
            self.stats["jacobians"] += 1
            self.stats["t_jacobian"] += time.perf_counter() - _t0
            snes.getKSP().getPC().setReusePreconditioner(False)
            self._jac_valid[mode] = self._cur_jkey

        def callback(snes, x, J, P):
            self = ref()
            if self._jac_policy == "newton" or self._jac_want.get(mode, True):
                assemble_in(snes, x, J, P)
                self._jac_want[mode] = False
            else:
                snes.getKSP().getPC().setReusePreconditioner(True)

        prob.solver.setJacobian(callback, J, P)
        self._jac_assemble = getattr(self, "_jac_assemble", {})
        self._jac_assemble[mode] = lambda x: assemble_in(prob.solver, x, J, P)

    def _quadrature_rate(self, expr):
        """``D(expr)`` for a non-field expression (e.g. enthalpy ``H(T)``):
        history lives at quadrature points."""
        if not self._qdeg:
            raise _NeedQuadrature
        msh = self.mesh
        qe = basix.ufl.quadrature_element(msh.basix_cell(), value_shape=(),
                                          degree=self._qdeg)
        Q = fem.functionspace(msh, qe)
        ph = fem.Function(Q, name=f"__Dq{len(self._qexprs)}")
        prev = fem.Function(Q, name=f"q{len(self._qexprs)}_prev")
        rate_prev = fem.Function(Q, name=f"q{len(self._qexprs)}_rate_prev")
        # chain rule for the dt = 0 (rate) problem: d expr/dt = sum_f dexpr/df * W_f
        chain = None
        for name, u in self._u.items():
            if name not in self._W:
                continue
            if u not in ufl.algorithms.extract_coefficients(expr):
                continue
            term = _diff_wrt(expr, u) * self._W[name]
            chain = term if chain is None else chain + term
        if chain is None:
            chain = 0.0 * ph
        pts = Q.element.interpolation_points
        self._qexprs.append({
            "ph": ph, "expr": expr, "prev": prev, "rate_prev": rate_prev,
            "Q": Q, "chain": chain,
            "expr_c": fem.Expression(expr, pts, jit_options=self._jit),
            "chain_c": fem.Expression(chain, pts, jit_options=self._jit),
        })
        return ph

    def _split_blocks(self, F):
        blocks = ufl.extract_blocks(F) if len(self._field_names) > 1 else [F]
        if isinstance(blocks, ufl.Form):
            blocks = [blocks]
        out = []
        for name in self._field_names:
            V = self._V[name]
            match = None
            for blk in blocks:
                if blk is None or blk.empty():
                    continue
                args = blk.arguments()
                if len(args) == 1 and args[0].ufl_function_space() == V:
                    match = blk
                    break
            if match is None:
                raise ValueError(f"residual has no equation for field {name!r} "
                                 f"(no term with v.{name})")
            out.append(match)
        return out

    def _jacobian_blocks(self, F_blocks, unknowns):
        J = []
        for Fi in F_blocks:
            row = []
            for uj in unknowns:
                du = ufl.TrialFunction(uj.function_space)
                row.append(_nonempty(ufl.derivative(Fi, uj, du)))
            J.append(row)
        return J

    # ------------------------------------------------------------------ #
    # interface bundles: facet submesh + one sparse operator per bundle
    # ------------------------------------------------------------------ #
    def _bundle_facets(self, b):
        """Facets of the bundle surface (local, sorted)."""
        facets = np.unique(np.asarray(self.fmesh.surface_facets(b["surface"]), dtype=np.int32))
        b["facets"] = facets

    def _bundle_setup(self, b):
        """Facet submesh of the bundle surface, the per-facet flux coefficient
        ``qf = Q_i / A_i`` (DG0 on that submesh) and the patch areas -- one
        assembly however many patches."""
        fm, msh, fdim = self.fmesh, self.mesh, self.fmesh.fdim
        n = b["partition"].n
        sub, emap, _vmap, _gmap = dmesh.create_submesh(msh, fdim, b["facets"])
        Qf = fem.functionspace(sub, ("DG", 0))
        imap = sub.topology.index_map(fdim)
        n_c = imap.size_local + imap.num_ghosts
        parent = emap.sub_topology_to_topology(np.arange(n_c, dtype=np.int32), inverse=False)
        mids = (dmesh.compute_midpoints(msh, fdim, parent) if n_c else np.zeros((0, 3)))
        cell_patch = np.asarray(b["partition"].assign(
            fm, parent, mids.T if n_c else np.zeros((3, 0))), dtype=np.int64)
        if cell_patch.size and (cell_patch.min() < 0 or cell_patch.max() >= n):
            raise ValueError(f"bundle {b['name']!r}: some facets of {b['surface']!r} "
                             "were not assigned to a patch")
        qmap = Qf.dofmap.index_map
        dof_patch = np.zeros(qmap.size_local + qmap.num_ghosts, dtype=np.int64)
        dof_patch[Qf.dofmap.list[:n_c, 0]] = cell_patch
        w = ufl.TestFunction(Qf)
        wgt = b.get("wgt")
        af = fem.assemble_vector(fem.form((w if wgt is None else w * wgt)
                                          * self._ds(b["surface"]), entity_maps=[emap],
                                          jit_options=self._jit))
        af.scatter_reverse(dolfinx.la.InsertMode.add)
        n_own = qmap.size_local
        A = np.bincount(dof_patch[:n_own], weights=af.array[:n_own],
                        minlength=n).astype(np.float64)
        A = self.comm.allreduce(A, op=MPI.SUM) if self.comm.size > 1 else A
        if np.any(A <= 0):
            i = int(np.flatnonzero(A <= 0)[0])
            raise ValueError(f"bundle {b['name']!r}: patch {i} has zero area "
                             "(partition too fine for the mesh?)")
        b.update(sub=sub, emap=emap, Qf=Qf, qf=fem.Function(Qf, name=f"q_{b['name']}"),
                 dof_patch=dof_patch, A=A, areas=[float(a) for a in A], cell_patch=cell_patch,
                 facet_patch=(parent, cell_patch))
        self._bundle_emaps.append(emap)

    def _bundle_operator(self, b):
        """``K[dof, i] = (1/A_i) int_patch_i phi_dof ds`` (owned field dofs x
        patches).  The same matrix is the patch-average output row (``T = K^T u``)
        and, negated, the residual's dependence on the patch heat flows."""
        V = self._V[b["field"]]
        if V.dofmap.index_map_bs != 1 or V.value_size != 1:
            raise NotImplementedError("interface bundles need a scalar field")
        n = b["partition"].n
        frm = fem.form(ufl.TrialFunction(b["Qf"]) * ufl.TestFunction(V) * self._ds(b["surface"]),
                       entity_maps=(self._entity_maps + [b["emap"]]), jit_options=self._jit)
        Am = fem.assemble_matrix(frm)
        Am.scatter_reverse()
        G = Am.to_scipy(ghosted=False).tocsr()
        # patch of every matrix column: the column map may carry ghosts the
        # field's own facets do not -- send the owners' values forward
        cmap = Am.index_map(1)
        pv = dolfinx.la.vector(cmap, dtype=np.float64)
        n_own_q = b["Qf"].dofmap.index_map.size_local
        pv.array[:n_own_q] = b["dof_patch"][:n_own_q]
        pv.scatter_forward()
        col_patch = np.rint(pv.array[:G.shape[1]]).astype(np.int64)
        S = sps.csr_matrix((1.0 / b["A"][col_patch], (np.arange(G.shape[1]), col_patch)),
                           shape=(G.shape[1], n))
        K = (G @ S).tocsr()
        K.eliminate_zeros()
        b["K"] = K
        # owned field dofs carrying Dirichlet values (their residual rows do
        # not depend on the heat flows)
        n_own = K.shape[0]
        mask = np.zeros(n_own, dtype=bool)
        for rec in self._bc_specs:
            if rec["field"] == b["field"]:
                d = np.asarray(rec["dofs"])
                mask[d[d < n_own]] = True
        b["dir_mask"] = mask

    # ------------------------------------------------------------------ #
    # generic interfaces (`add_interface`)
    # ------------------------------------------------------------------ #
    def _iface_weight(self, I):
        if self._factor is not None:         # the measures have it already
            if I["depth"] is not None or I["cross_section"] is not None or I["axisymmetric"]:
                raise ValueError(
                    f"interface {I['name']!r}: the model declares an integration factor, "
                    "which counts here too; leave out depth / axisymmetric / cross_section")
            return None
        if I["depth"] is not None:
            return fem.Constant(self.mesh, _SCALAR(float(I["depth"])))
        if I["cross_section"] is not None:
            return fem.Constant(self.mesh, _SCALAR(float(I["cross_section"])))
        if I["axisymmetric"]:
            return 2.0 * np.pi * ufl.SpatialCoordinate(self.mesh)[0]
        return None

    def _facet_function(self, I, per_patch, name):
        fn = fem.Function(I["Qf"], name=name)
        fn.x.array[:] = np.asarray(per_patch, dtype=float)[I["dof_patch"]]
        return fn

    def _facet_sums(self, I, form_c):
        """Patch sums of a vector form on the facet space (collective)."""
        vec = fem.assemble_vector(form_c)
        vec.scatter_reverse(dolfinx.la.InsertMode.add)
        n_own = I["Qf"].dofmap.index_map.size_local
        # float64 always: with no local facets bincount returns int64, and a
        # buffer Allreduce must see the same datatype on every rank
        loc = np.bincount(I["dof_patch"][:n_own], weights=vec.array[:n_own],
                          minlength=I["partition"].n).astype(np.float64)
        if self.comm.size == 1:
            return loc
        out = np.empty_like(loc)
        self.comm.Allreduce(loc, out, op=MPI.SUM)
        return out

    def _facet_cols(self, I, form_c, n):
        """Bilinear form (field test x facet trial) -> owned field rows x
        patches (columns summed per patch).  Collective."""
        Am = fem.assemble_matrix(form_c)
        Am.scatter_reverse()
        G = Am.to_scipy(ghosted=False).tocsr()
        pv = dolfinx.la.vector(Am.index_map(1), dtype=np.float64)
        n_own_q = I["Qf"].dofmap.index_map.size_local
        pv.array[:n_own_q] = I["dof_patch"][:n_own_q]
        pv.scatter_forward()
        col_patch = np.rint(pv.array[:G.shape[1]]).astype(np.int64)
        S = sps.csr_matrix((np.ones(G.shape[1]), (np.arange(G.shape[1]), col_patch)),
                           shape=(G.shape[1], n))
        M = (G @ S).tocsr()
        M.eliminate_zeros()
        return M

    def _iface_terms(self, I, v_ns):
        """Coefficients of the interface and its residual terms."""
        Qf = I["Qf"]
        I["coef"] = {ch: fem.Function(Qf, name=f"{I['name']}_{ch}")
                     for ch, sp in I["channels"].items() if not sp.output}
        I["area_f"] = self._facet_function(I, I["A"], f"{I['name']}_area")
        avail = dict(self._iface_avail, port=_NS(dict(I["coef"], area=I["area_f"])))
        w = I["wgt"] if I["wgt"] is not None else ufl.as_ufl(1.0)
        # the field equations are written per unit depth (planar 2-D) / per
        # unit cross-section (1-D) and with the full 2*pi*r (axisymmetric):
        # interface terms enter the residual with that same weight, while
        # flows and averages use the physical measure `w`
        rw = w if I["axisymmetric"] else ufl.as_ufl(1.0)
        ds = self._ds(I["surface"])
        I["w"], I["rw"], I["dsI"] = w, rw, ds
        I["flux"] = []                       # (field, coefficient expression)
        I["out_expr"] = {}                   # channel -> (expr, divide by area)
        for ch, spec in I["channels"].items():
            if isinstance(spec, UniformFlux):
                I["flux"].append((spec.field, -I["coef"][ch] / I["area_f"]))
            elif isinstance(spec, Distributed):
                wexpr = _bind_hook(spec.w, avail, f"interface {I['name']!r} weight")
                norm = self._facet_sums(I, fem.form(
                    wexpr * w * ufl.TestFunction(Qf) * ds,
                    entity_maps=self._entity_maps + [I["emap"]], jit_options=self._jit))
                if np.any(norm <= 0):
                    raise ValueError(f"interface {I['name']!r}: Distributed weight "
                                     "integrates to <= 0 on a patch")
                norm_f = self._facet_function(I, norm, f"{I['name']}_{ch}_norm")
                I["flux"].append((spec.field, -I["coef"][ch] * wexpr / norm_f))
            elif isinstance(spec, LocalFlux):
                # q: flux INTO the field (as the port flow); residual -q v ds
                q = _bind_hook(spec.q, avail, f"interface {I['name']!r} flux")
                I["flux"].append((spec.field, -q))
                I["out_expr"][ch] = (q, False)
            elif isinstance(spec, Average):
                I["out_expr"][ch] = (self._u[spec.field], True)
            elif isinstance(spec, Mean):
                I["out_expr"][ch] = (_bind_hook(spec.expr, avail, "Mean"), True)
            elif isinstance(spec, Integral):
                I["out_expr"][ch] = (_bind_hook(spec.expr, avail, "Integral"), False)
        term = None
        for fld, cexpr in I["flux"]:
            t = cexpr * v_ns[fld] * rw * ds
            term = t if term is None else term + t
        return term

    def _iface_forms(self, I):
        """Compiled forms for the interface's coupling blocks and outputs."""
        em = self._entity_maps + [I["emap"]]
        Qf = I["Qf"]
        dq, wq = ufl.TrialFunction(Qf), ufl.TestFunction(Qf)
        w, ds = I["w"], I["dsI"]
        dyn = set(id(u) for u in self._u.values()) | set(id(c) for c in I["coef"].values())

        def static(form):
            return not any(id(c) in dyn for c in form.coefficients())

        def comp(form):
            return fem.form(form, entity_maps=em, jit_options=self._jit)
        ones = fem.Function(Qf)
        ones.x.array[:] = 1.0
        # C: dR/d(input channel) per field
        I["Cform"] = {}
        for cj, c in I["coef"].items():
            ent = []
            for fld in dict.fromkeys(f for f, _ in I["flux"]):
                v = ufl.TestFunction(self._V[fld])
                body = sum((ce for f, ce in I["flux"] if f == fld), ufl.as_ufl(0.0))
                d = _nonempty(ufl.derivative(body * v * I["rw"] * ds, c, dq))
                if d is not None:
                    ent.append([fld, comp(d), static(d), None])
            I["Cform"][cj] = ent
        # outputs: values, field rows, direct partials
        I["vform"], I["Lform"], I["dform"] = {}, {}, {}
        for ch, (expr, _mean) in I["out_expr"].items():
            I["vform"][ch] = comp(expr * wq * w * ds)
            rows = []
            for fld, u in self._u.items():
                v = ufl.TestFunction(self._V[fld])
                d = _nonempty(ufl.derivative(expr * dq * w * ds, u, v))
                if d is not None:
                    rows.append([fld, comp(d), static(d), None])
            I["Lform"][ch] = rows
            parts = []
            for cj, c in I["coef"].items():
                d = _nonempty(ufl.derivative(expr * wq * w * ds, c, ones))
                parts.append([cj, comp(d) if d is not None else None,
                              d is None or static(d), None])
            I["dform"][ch] = parts

    def _iface_values(self):
        """Interface output values and direct partials at the current fields
        and inputs (collective; cached per field / input update)."""
        key = (self._xver, self._inver)
        cache = self.__dict__.get("_iface_cache")
        if cache is not None and cache[0] == key:
            return cache[1], cache[2]
        vals, parts = {}, {}
        for I in self._ifaces:
            A = I["A"]
            for ch, (_expr, mean) in I["out_expr"].items():
                v = self._facet_sums(I, I["vform"][ch])
                if mean:
                    v = v / A
                pos = I["out_pos"][ch]
                for i, o in enumerate(pos):
                    vals[int(o)] = v[i]
                cols = []
                for ent in I["dform"][ch]:
                    _cj, fc, st, cached = ent
                    if fc is None:
                        arr = np.zeros(len(pos))
                    elif st and cached is not None:
                        arr = cached
                    else:
                        arr = self._facet_sums(I, fc)
                        if mean:
                            arr = arr / A
                        if st:
                            ent[3] = arr
                    cols.append(arr)
                for i, o in enumerate(pos):
                    parts[int(o)] = np.array([c[i] for c in cols]) if cols else np.zeros(0)
        self._iface_cache = (key, vals, parts)
        return vals, parts

    def _iface_blocks(self, mode):
        """dR/d(interface inputs) (n_loc x n_inputs) and d(interface
        outputs)/d(fields) transposed (n_loc x n_outputs), current state."""
        n_loc = self._problems[mode].x.getLocalSize()
        cr, cc, cv, lr, lc, lv = [], [], [], [], [], []
        for I in self._ifaces:
            n = I["partition"].n
            for cj, ents in I["Cform"].items():
                for ent in ents:
                    fld, fc, st, cached = ent
                    M = cached if (st and cached is not None) else self._facet_cols(I, fc, n)
                    if st:
                        ent[3] = M
                    K = M.tocoo()
                    keep = ~self._dir_mask[fld][K.row]
                    cr.append(self._field_pos[fld][K.row[keep]])
                    cc.append(I["in_pos"][cj][K.col[keep]])
                    cv.append(K.data[keep])
            for ch, ents in I["Lform"].items():
                mean = I["out_expr"][ch][1]
                for ent in ents:
                    fld, fc, st, cached = ent
                    k = self._field_names.index(fld)
                    if self._unknowns[mode][k] is not self._u[fld]:
                        continue                 # init mode: the unknown is the rate
                    M = cached if (st and cached is not None) else self._facet_cols(I, fc, n)
                    if st:
                        ent[3] = M
                    K = M.tocoo()
                    data = K.data / I["A"][K.col] if mean else K.data
                    lr.append(self._field_pos[fld][K.row])
                    lc.append(I["out_pos"][ch][K.col])
                    lv.append(data)

        def _mat(r, c, v, ncol):
            if not r:
                return sps.csr_matrix((n_loc, ncol))
            return sps.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))),
                                  shape=(n_loc, ncol))
        return (_mat(cr, cc, cv, len(self._inputs)), _mat(lr, lc, lv, len(self._outputs)))

    def _bundle_layout(self):
        """Owned dof ``k`` of field ``f`` -> local index in the problem vector."""
        self._field_pos = {}
        self._bundle_blk = {}
        if not self._bundles and not self._ifaces:
            return
        prob = self._problems["step"]
        unk = self._unknowns["step"]
        vec = prob.x.duplicate()
        for k, name in enumerate(self._field_names):
            arrays = [fem.Function(u.function_space) for u in unk]
            imap = arrays[k].function_space.dofmap.index_map
            n_own = imap.size_local * arrays[k].function_space.dofmap.index_map_bs
            arrays[k].x.array[:n_own] = np.arange(1, n_own + 1, dtype=np.float64)
            fpetsc.assign(arrays, vec)
            a = vec.getArray(readonly=True)
            nz = np.flatnonzero(a)
            pos = np.empty(n_own, dtype=np.int64)
            pos[np.rint(a[nz]).astype(np.int64) - 1] = nz
            self._field_pos[name] = pos
        vec.destroy()
        self._dir_mask = {}
        for name in self._field_names:
            n_own = self._field_pos[name].size
            mask = np.zeros(n_own, dtype=bool)
            for rec in self._bc_specs:
                if rec["field"] == name:
                    bs = rec["V"].dofmap.index_map_bs
                    d = np.asarray(rec["dofs"], dtype=np.int64)
                    d = (d[:, None] * bs + np.arange(bs)).reshape(-1) if bs > 1 else d
                    mask[d[d < n_own]] = True
            self._dir_mask[name] = mask

    def _bundle_blocks(self, mode):
        """Static coupling blocks of all bundles in ``mode``'s problem layout:
        ``C`` (n_loc x n_inputs) = dR/dQ, ``L`` (n_loc x n_outputs) = dT/dx."""
        blk = self._bundle_blk.get(mode)
        if blk is not None:
            return blk
        n_loc = self._problems[mode].x.getLocalSize()
        n_in, n_out = len(self._inputs), len(self._outputs)
        cr, cc, cv, lr, lc, lv = [], [], [], [], [], []
        for b in self._bundles:
            K = b["K"].tocoo()
            pos = self._field_pos[b["field"]]
            rows = pos[K.row]
            keep = ~b["dir_mask"][K.row]
            cr.append(rows[keep])
            cc.append(b["in_pos"][K.col[keep]])
            cv.append(-K.data[keep])
            k = self._field_names.index(b["field"])
            if self._unknowns[mode][k] is self._u[b["field"]]:
                lr.append(rows)
                lc.append(b["out_pos"][K.col])
                lv.append(K.data)

        def _mat(r, c, v, ncol):
            if not r:
                return sps.csr_matrix((n_loc, ncol))
            return sps.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))),
                                  shape=(n_loc, ncol))
        blk = {"C": _mat(cr, cc, cv, n_in), "L": _mat(lr, lc, lv, n_out)}
        blk["Cc"] = blk["C"].tocsc()
        blk["Lc"] = blk["L"].tocsc()
        self._bundle_blk[mode] = blk
        return blk

    def _region_signatures(self):
        """``{cell tag: frozenset(material regions containing it)}`` and whether
        every cell carries a tag (collective, cached)."""
        if getattr(self, "_region_sig", None) is not None:
            return self._region_sig
        fm, msh = self.fmesh, self.mesh
        imap = msh.topology.index_map(msh.topology.dim)
        n_cells = imap.size_local + imap.num_ghosts
        ct = fm.cell_tags
        local_tags = set(np.unique(ct.values).tolist()) if ct is not None else set()
        all_tags = sorted(set().union(*self.comm.allgather(local_tags)))
        covered = ct is not None and np.unique(ct.indices).size == n_cells
        covered = bool(self.comm.allreduce(int(covered), op=MPI.MIN))
        region_tags = {r: (None if r == "all" else set(fm.region_tags(r))) for r in self._chi}
        sig = {t: frozenset(r for r, tags in region_tags.items() if tags is None or t in tags)
               for t in all_tags}
        self._region_sig = (sig, all_tags, covered)
        return self._region_sig

    def _specialise_regions(self, form):
        """Rewrite cell integrals that contain material indicators ``chi_r``
        into one integral per group of cell tags with the same materials, with
        ``chi_r`` replaced by 1 or 0.  Each kernel then evaluates only the
        material that is actually there, instead of every material times its
        indicator on every cell."""
        chis = getattr(self, "_chi", None)
        if not chis or form is None or not isinstance(form, ufl.Form):
            return form
        chi_set = set(chis.values())
        sig, all_tags, covered = self._region_signatures()
        new, changed = [], False
        for integ in form.integrals():
            sid = integ.subdomain_id()
            uses_chi = (integ.integral_type() == "cell"
                        and integ.ufl_domain() == self.mesh.ufl_domain()
                        and chi_set & set(ufl.algorithms.extract_coefficients(integ.integrand())))
            if not uses_chi or sid == "otherwise" or (sid == "everywhere" and not covered):
                new.append(integ)
                continue
            tags = all_tags if sid == "everywhere" else (list(sid) if isinstance(sid, tuple) else [sid])
            groups: dict[frozenset, list] = {}
            for t in tags:
                groups.setdefault(sig.get(t, frozenset()), []).append(int(t))
            for regions, ts in groups.items():
                mapping = {c: (ufl.as_ufl(1.0) if r in regions else ufl.as_ufl(0))
                           for r, c in chis.items()}
                e = ufl.replace(integ.integrand(), mapping)
                if isinstance(e, ufl.constantvalue.Zero):
                    continue
                ts = sorted(ts)
                new.append(integ.reconstruct(integrand=e,
                                             subdomain_id=ts[0] if len(ts) == 1 else tuple(ts)))
            changed = True
        return ufl.Form(new) if changed else form

    # ------------------------------------------------------------------ #
    def _locate_dofs(self, name, surface):
        fm = self.fmesh
        V = self._V[name]
        facets = fm.surface_facets(surface)
        spec = self._fields[name]
        if spec.region is None:
            return fem.locate_dofs_topological(V, fm.fdim, facets)
        # restricted field: match dof coordinates against the surface geometry
        from scipy.spatial import cKDTree
        geom = dmesh.entities_to_geometry(self.mesh, fm.fdim, facets)
        pts = self.mesh.geometry.x[geom.reshape(-1)] if geom.size else np.zeros((0, 3))
        if spec.element[1] > 1 if isinstance(spec.element, tuple) else False:
            # add edge midpoints of surface facets for P2
            gx = self.mesh.geometry.x[geom]
            extra = []
            k = gx.shape[1]
            for a, c in itertools.combinations(range(k), 2):
                extra.append(0.5 * (gx[:, a] + gx[:, c]))
            if extra:
                pts = np.vstack([pts] + extra)
        coords = V.tabulate_dof_coordinates()
        if pts.shape[0] == 0:
            return np.zeros(0, dtype=np.int32)
        tree = cKDTree(pts)
        h = np.ptp(self.mesh.geometry.x, axis=0).max() or 1.0
        d, _ = tree.query(coords, k=1)
        return np.flatnonzero(d < 1e-9 * h).astype(np.int32)

    def _build_bcs(self):
        avail = {"p": self._p, "x": self._x, "model": self}
        specs = _bind_hook(self.declare_dirichlet, avail, "declare_dirichlet") or []
        self._bc_specs = []
        bcs_step, bcs_init = [], []
        const_to_input = {id(self._consts[n]): j for j, n in self._gen_in}
        for entry in specs:
            field, surface, value = entry
            if field not in self._V:
                raise KeyError(f"Dirichlet on unknown field {field!r}")
            V = self._V[field]
            dofs = self._locate_dofs(field, surface)
            dep = None
            if isinstance(value, fem.Constant):
                gval = value
                dep = const_to_input.get(id(value))
            elif callable(value):
                g = fem.Function(V)
                g.interpolate(value)
                gval = g
            elif np.ndim(value) > 0:                    # vector / tensor value
                gval = fem.Constant(V.mesh, np.asarray(value, dtype=_SCALAR))
            else:
                gval = fem.Constant(V.mesh, _SCALAR(float(value)))
            if isinstance(gval, fem.Function):
                bc = fem.dirichletbc(gval, dofs)
            else:
                bc = fem.dirichletbc(gval, dofs, V)
            vshape = tuple(V.value_shape) if hasattr(V, "value_shape") else ()
            one = fem.Constant(V.mesh, np.ones(vshape, dtype=_SCALAR) if vshape
                               else _SCALAR(1.0))
            zero = fem.Constant(V.mesh, np.zeros(vshape, dtype=_SCALAR) if vshape
                                else _SCALAR(0.0))
            rec = {"field": field, "V": V, "dofs": dofs, "bc": bc, "dep": dep,
                   "value": gval,
                   "one": fem.dirichletbc(one, dofs, V),
                   "zero": fem.dirichletbc(zero, dofs, V)}
            self._bc_specs.append(rec)
            bcs_step.append(bc)
            # at dt = 0 a dynamic field is pinned: its rate is 0 on the boundary
            bcs_init.append(rec["zero"] if self._fields[field].dynamic else bc)
        self._bcs = {"step": bcs_step, "init": bcs_init}

    def _build_outputs(self):
        """Outputs: bundle patch averages + user outputs (forms / point probes)."""
        outs = []      # dict(kind, var, form | probe | bundle patch)
        for bi, b in enumerate(self._bundles):
            pos = []
            for i, Tv in enumerate(b["T"]):
                pos.append(len(outs))
                # patch average = (K^T u)_i (`_bundle_operator`), no form
                outs.append({"name": f"{b['name']}_T_{i}", "var": Tv, "kind": "bundle",
                             "bundle": bi, "patch": i})
            b["out_pos"] = np.asarray(pos, dtype=np.int64)
        for ii, I in enumerate(self._ifaces):
            I["out_pos"] = {}
            ins = [ch for ch, sp in I["channels"].items() if not sp.output]
            for ch, spec in I["channels"].items():
                if not spec.output:
                    continue
                pos = []
                for i, var in enumerate(I["vars"][ch]):
                    pos.append(len(outs))
                    deps = ([] if isinstance(spec, Average) else
                            [int(I["in_pos"][c][i]) for c in ins])
                    outs.append({"name": f"{I['name']}_{ch}_{i}", "var": var,
                                 "kind": "iface", "iface": ii, "channel": ch,
                                 "patch": i, "deps": deps})
                I["out_pos"][ch] = np.asarray(pos, dtype=np.int64)
        avail = {"f": _NS(dict(self._u)), "m": self._mview, "dx": self._dx,
                 "ds": self._ds, "dS": self._dS, "p": self._p, "x": self._x,
                 "n": self._n, "model": self}
        user = _bind_hook(self.declare_outputs, avail, "declare_outputs") or {}
        for name, spec in user.items():
            if name in self.components:
                raise ValueError(f"output {name!r} clashes with an existing component")
            var = Variable(0.0)
            self.add_component(name, var)
            self.add_port(name, RealSignal.as_output(self, var, name=name))
            self._user_output_vars[name] = var
            if isinstance(spec, PointProbe):
                outs.append({"name": name, "var": var, "probe": self._make_probe(spec)})
            else:
                outs.append({"name": name, "var": var,
                             "form": self._specialise_regions(spec)})
        # derivative data per output and mode
        for o in outs:
            if "form" in o:
                o["form_c"] = self._form(o["form"], entity_maps=self._entity_maps or None)
                o["dform"] = {}
                o["linear"] = {}
                for mode, unk in self._unknowns.items():
                    row, linear = [], True
                    for u in unk:
                        d = _nonempty(ufl.derivative(o["form"], u, ufl.TestFunction(u.function_space)))
                        if d is not None:
                            coeffs = d.coefficients()
                            linear = linear and not any(c in coeffs for c in unk)
                        row.append(self._form(d, entity_maps=self._entity_maps or None)
                                   if d is not None else None)
                    o["dform"][mode] = row
                    o["linear"][mode] = linear
                o["direct"] = {}
                for j, iname in self._gen_in:
                    d = _diff_form_wrt_constant(o["form"], self._consts[iname])
                    if d is not None:
                        o["direct"][j] = self._form(d, entity_maps=self._entity_maps or None)
            o["lcache"] = {}
            if "form" in o:
                o["dot"] = self._linear_output_rows(o["form"])
        for k, o in enumerate(outs):
            o["index"] = k
            # constant index argument: outputs share one SymPy function class
            # (one vectorised equation template for all output rows)
            pname = f"_fem_out_index_{k}"
            if pname not in self.components:
                self.add_component(pname, Parameter(float(k)))
            o["kpar"] = self.components[pname]
        self._outputs = outs
        self._cheap_idx = [k for k, o in enumerate(outs)
                           if "form" not in o or o.get("dot")]
        self._cheap_set = set(self._cheap_idx)
        # derivative of the residual w.r.t. each input constant, per mode
        self._dF = {}
        dF_ufl = {}
        zero_blocks = {}
        for mode, Fb in self._F.items():
            cols = {}
            for j, iname in self._gen_in:
                c = self._consts[iname]
                blocks = [_diff_form_wrt_constant(Fi, c) for Fi in Fb]
                if all(bk is None for bk in blocks):
                    continue
                # fields the input does not act on get a shared zero block
                # (compiled once, not once per input)
                compiled = []
                for k, (bk, n) in enumerate(zip(blocks, self._field_names)):
                    if bk is None:
                        if n not in zero_blocks:
                            zf = (fem.Constant(self.mesh, _SCALAR(0.0))
                                  * ufl.TestFunction(self._V[n]) * self._dx_base)
                            zero_blocks[n] = (zf, self._form(
                                zf, entity_maps=self._entity_maps or None))
                        blocks[k], cf = zero_blocks[n]
                    else:
                        cf = self._form(bk, entity_maps=self._entity_maps or None)
                    compiled.append(cf)
                cols[j] = compiled
                dF_ufl[(mode, j)] = blocks
            self._dF[mode] = cols
        # dR/du_j vectors that only depend on constants (flux / source inputs)
        # are cached, keyed by the values of the constants they contain.
        changing = set(id(f) for f in self._history_functions()) | \
            set(id(u) for unk in self._unknowns.values() for u in unk)
        self._dF_static = {}
        for (mode, j), blocks in dF_ufl.items():
            coeffs = [c for blk in blocks for c in blk.coefficients()]
            if any(id(c) in changing for c in coeffs):
                continue
            consts = list(dict.fromkeys(c for blk in blocks for c in blk.constants()))
            self._dF_static[(mode, j)] = consts
        self._dF_cache = {}
        self._bc_dep_inputs = {rec["dep"] for rec in self._bc_specs if rec["dep"] is not None}
        # X_j = A^-1 (-dR/du_j) depends on the state only through the (possibly
        # lagged) factorised Jacobian, unless dR/du_j itself depends on the
        # fields.  Such X_j are reused while the factorisation is unchanged;
        # the cheap dot products with the output rows are always redone.
        self._X_reusable = {}
        for mode, Fb in self._F.items():
            unk = self._unknowns[mode]
            # bundle heat flows: dR/dQ is the static `K` block
            cols = {j: True for j, (name, _) in enumerate(self._inputs)
                    if name in self._bundle_inputs}
            for j, iname in self._gen_in:
                c = self._consts[iname]
                dep = False
                for Fi in Fb:
                    d = _diff_form_wrt_constant(Fi, c)
                    if d is not None and any(u in d.coefficients() for u in unk):
                        dep = True
                cols[j] = not dep
            self._X_reusable[mode] = cols

    def _make_probe(self, probe: PointProbe):
        name = None
        for n, u in self._u.items():
            if probe.field is u:
                name = n
        if name is None:
            raise ValueError("PointProbe.field must be one of the model fields (f.<name>)")
        if self._fields[name].region is not None:
            raise NotImplementedError("point probes on region-restricted fields")
        msh, V = self.mesh, self._V[name]
        bs = V.dofmap.index_map_bs
        comp = probe.component
        if bs > 1 and comp is None:
            raise ValueError(f"PointProbe on vector field {name!r}: pass component=")
        comp = 0 if comp is None else int(comp)
        if not 0 <= comp < bs:
            raise ValueError(f"PointProbe component {comp} out of range for {name!r}")
        pt = np.zeros(3)
        pt[:probe.point.size] = probe.point
        tree = dolfinx.geometry.bb_tree(msh, msh.topology.dim)
        cand = dolfinx.geometry.compute_collisions_points(tree, pt.reshape(1, 3))
        cells = dolfinx.geometry.compute_colliding_cells(msh, cand, pt.reshape(1, 3)).links(0)
        n_owned = msh.topology.index_map(msh.topology.dim).size_local
        cells = [c for c in cells if c < n_owned]
        mine = len(cells) > 0
        owner = self.comm.allreduce(self.comm.rank if mine else self.comm.size, op=MPI.MIN)
        if owner == self.comm.size:
            raise ValueError(f"point probe {probe.point} lies outside the mesh")
        rec = {"field": name, "owner": owner, "point": pt}
        if self.comm.rank == owner:
            cell = int(cells[0])
            geom = msh.geometry.x[msh.geometry.dofmaps[0][cell]]
            X = msh.geometry.cmaps[0].pull_back(pt.reshape(1, 3)[:, :msh.geometry.dim],
                                            geom[:, :msh.geometry.dim])
            phi = V.element.basix_element.tabulate(0, X)[0, 0, :, 0]
            # entries of the (blocked) dof array: block dof * bs + component
            rec["dofs"] = (V.dofmap.cell_dofs(cell) * bs + comp).astype(np.int64)
            rec["phi"] = phi.copy()
        return rec

    # ================================================================== #
    # hydrogen side: rows
    # ================================================================== #
    def declare_equations(self):
        in_syms = [comp.symbol for _, comp in self._inputs]
        t_syms = list(Model.t_symbols)
        args = in_syms + t_syms
        first = self._outputs[0]["var"].symbol.name if self._outputs else f"fem{self._uid}"
        prefix = f"FEM_{first}"
        self._fem_modules.clear()
        if not self._outputs:
            return []
        if self._coupling == "monolithic":
            # an output depends on the fields (B block) and only DIRECTLY on
            # the inputs that appear in its own form: keep exactly those as
            # arguments -- all inputs for every output would make a dense,
            # mostly-zero n_out x n_in block in hydrogen's Jacobian
            deps = [o["deps"] if o.get("kind") == "iface" else
                    (sorted(o.get("direct", {})) if "form" in o else [])
                    for o in self._outputs]
        else:
            deps = [list(range(len(in_syms)))] * len(self._outputs)
        self._out_deps = deps
        arg_lists = [[in_syms[j] for j in d] + t_syms for d in deps]
        classes = build_output_functions(self, prefix, len(self._outputs),
                                         [len(a) for a in arg_lists], [len(d) for d in deps],
                                         self._fem_modules,
                                         deferrable=self._coupling == "monolithic")
        self._out_classes = list(classes)
        self._kpar_index = {o["kpar"].symbol: k for k, o in enumerate(self._outputs)}
        return [o["var"].symbol - cls(o["kpar"].symbol, *a)
                for o, cls, a in zip(self._outputs, classes, arg_lists)]

    # ================================================================== #
    # numerics
    # ================================================================== #
    def _set_args(self, args):
        n_in = len(self._inputs)
        for j, name in self._gen_in:
            self._consts[name].value = args[j]
        if self._bundles or self._ifaces:
            a = np.asarray(args[:n_in], dtype=np.float64)
            for b in self._bundles:
                if b["in_pos"].size:
                    b["qf"].x.array[:] = (a[b["in_pos"]] / b["A"])[b["dof_patch"]]
            changed = False
            for I in self._ifaces:
                for ch, c in I.get("coef", {}).items():
                    new = a[I["in_pos"][ch]][I["dof_patch"]]
                    if not np.array_equal(new, c.x.array):
                        c.x.array[:] = new
                        changed = True
            if changed:
                self._inver += 1
        for k, val in zip(_T_BLOCK, args[n_in:]):
            self._tconst[k].value = val

    def _solve(self, args):
        if self._coupling == "monolithic":
            return self._mono_eval(args)
        key = tuple(float(a) for a in args)
        if self._memo is not None and self._memo["key"] == key:
            return self._memo
        if self._affine:
            return self._affine_eval(key)
        return self._solve_real(key)

    def _solve_real(self, key):
        self._set_args(key)
        n_in = len(self._inputs)
        self._last_tblock = key[n_in:]
        dt = key[n_in + 2]
        # dt == 0 is hydrogen's consistency solve: pin dynamic fields, solve
        # their rates.  A purely algebraic model has no "init" problem.
        mode = "init" if (dt == 0.0 and "init" in self._problems) else "step"
        prob = self._problems[mode]
        snes = prob.solver
        jkey = (mode,) + key[n_in + 2:]
        self._cur_jkey = jkey
        self._maybe_predict(key, mode)
        if self._jac_policy == "adaptive":
            if self._adaptive_want(mode, jkey):
                self._jac_want[mode] = True
        elif self._jac_policy != "newton" and (
                self._jac_valid.get(mode) != jkey or
                (self._jac_policy == "step" and self._jac_step.get(mode) != self._step_counter)):
            self._jac_want[mode] = True
            self._jac_step[mode] = self._step_counter
        if mode == "init":
            self._impose_init_bc_values()
        _t0 = time.perf_counter()
        stale = self._jac_policy == "adaptive" and not self._jac_want.get(mode, True)
        try:
            prob.solve()
        except Exception as exc:  # noqa: BLE001
            raise NewtonConvergenceFailure(np.inf, 0, 0, 0.0) from exc
        reason = snes.getConvergedReason()
        if self._jac_policy == "adaptive":
            if reason <= 0 and stale:
                self._jac_want[mode] = True          # retry once with a fresh Jacobian
                prob.solve()
                reason = snes.getConvergedReason()
            if snes.getIterationNumber() >= 3:
                self._jac_want[mode] = True          # slow contraction: refresh next time
        if reason <= 0:
            raise NewtonConvergenceFailure(np.inf, snes.getIterationNumber(),
                                           snes.getTolerances()[3], snes.getTolerances()[0])
        st = self.stats
        st["solves"] += 1
        st["newton_its"] += snes.getIterationNumber()
        st["t_solve"] += time.perf_counter() - _t0
        _t0 = time.perf_counter()
        out = self._eval_outputs()
        st["t_outputs"] += time.perf_counter() - _t0
        self._memo = {"key": key, "mode": mode, "jkey": jkey, "out": out, "S": {}}
        return self._memo

    def _base_key(self, key):
        n_in = len(self._inputs)
        var = set(self._variable_input_idx())
        pars = tuple(v for j, v in enumerate(key[:n_in]) if j not in var)
        return (pars, tuple(key[n_in:]), self._hist_version)

    def _affine_eval(self, key):
        """Exact affine update from the current base (no field solve)."""
        bk = self._base_key(key)
        base = self._base
        if base is None or base["bk"] != bk:
            # new base: real solve + all variable-input Schur columns
            self._base = None
            entry = self._solve_real(key)
            X = {}
            for j in self._variable_input_idx():
                col, Xj = self._schur_column(entry, j, keep_X=True)
                entry["S"][j] = col
                X[j] = Xj
            self._base = {"bk": bk, "key": key, "out": entry["out"].copy(),
                          "S": dict(entry["S"]), "X": X,
                          "x": [u.x.array.copy() for u in self._unknowns[entry["mode"]]],
                          "mode": entry["mode"], "jkey": entry["jkey"]}
            return entry
        n_in = len(self._inputs)
        du = {j: key[j] - base["key"][j] for j in base["X"]}
        out = base["out"].copy()
        for j, d in du.items():
            if d != 0.0:
                out += base["S"][j] * d
        # move the fields to x0 + sum_j X_j du_j (exact for affine problems)
        prob = self._problems[base["mode"]]
        xv = prob.x
        unknowns = self._unknowns[base["mode"]]
        for u, x0 in zip(unknowns, base["x"]):
            u.x.array[:] = x0
        fpetsc.assign(unknowns, xv)
        for j, d in du.items():
            if d != 0.0:
                xv.axpy(d, base["X"][j])
        xv.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        fpetsc.assign(xv, unknowns)
        self._set_args(key)
        self._last_tblock = key[n_in:]
        self.stats["affine_updates"] += 1
        self._memo = {"key": key, "mode": base["mode"], "jkey": base["jkey"],
                      "out": out, "S": dict(base["S"])}
        return self._memo

    @staticmethod
    def _write_bc_values(arr, rec):
        """Dirichlet values of ``rec`` into a field's dof array (blocked spaces:
        the located dofs are blocks, ``bs`` entries each)."""
        val = rec["value"]
        dofs = np.asarray(rec["dofs"], dtype=np.int64)
        bs = rec["V"].dofmap.index_map_bs
        idx = (dofs[:, None] * bs + np.arange(bs)).reshape(-1) if bs > 1 else dofs
        if isinstance(val, fem.Function):
            arr[idx] = val.x.array[idx]
        else:
            v = np.asarray(val.value, dtype=arr.dtype)
            arr[idx] = np.tile(v.reshape(-1), dofs.size) if v.size > 1 else float(v)

    def _impose_init_bc_values(self):
        """At dt = 0 a pinned dynamic field takes its Dirichlet values directly."""
        for rec in self._bc_specs:
            if not self._fields[rec["field"]].dynamic:
                continue
            self._write_bc_values(self._u[rec["field"]].x.array, rec)

    def _linear_output_rows(self, form):
        """For an output that is LINEAR and homogeneous in the fields (patch
        averages, field integrals with fixed weights) return ``{field: form of
        dJ/du}``: the value is then ``sum_f L_f . u_f`` -- a dot product
        instead of an assembly.  ``None`` for anything else (nonlinear, affine
        with a constant part, or weights that depend on inputs)."""
        in_consts = {id(c) for c in self._consts.values()}
        fields = list(self._u.values())
        from ufl.algorithms import expand_derivatives
        try:
            zeroed = expand_derivatives(
                ufl.replace(form, {u: ufl.zero(*u.ufl_shape) for u in fields}))
        except Exception:  # noqa: BLE001
            return None
        if any(not isinstance(i.integrand(), ufl.constantvalue.Zero)
               for i in zeroed.integrals()):
            return None          # has a field-independent (affine) part
        rows = {}
        for name, u in self._u.items():
            d = _nonempty(ufl.derivative(form, u, ufl.TestFunction(u.function_space)))
            if d is None:
                continue
            if any(c in fields for c in d.coefficients()) or \
                    any(id(c) in in_consts for c in d.constants()) or \
                    any(id(c) in {id(t) for t in self._tconst.values()} for c in d.constants()):
                return None
            rows[name] = self._form(d, entity_maps=self._entity_maps or None)
        return rows or None

    def _output_dot_vectors(self, o):
        """Owned part of ``dJ/du_f`` per field (assembled once)."""
        vecs = o.get("dot_vecs")
        if vecs is None:
            vecs = {}
            for name, frm in o["dot"].items():
                fn = fem.Function(self._u[name].function_space)
                fem.assemble_vector(fn.x.array, frm)
                fn.x.scatter_reverse(dolfinx.la.InsertMode.add)
                imap = fn.function_space.dofmap.index_map
                n_own = imap.size_local * fn.function_space.dofmap.index_map_bs
                vecs[name] = (fn.x.array[:n_own].copy(), n_own)
            o["dot_vecs"] = vecs
        return vecs

    def _eval_outputs(self, only=None):
        """Outputs (all, or the indices ``only``) with ONE reduction: linear
        outputs are dot products with cached weight vectors, the rest local
        assemblies, probes the owner's interpolation."""
        idx = range(len(self._outputs)) if only is None else list(only)
        loc = np.zeros(len(idx))
        bvals = {}
        for k, i in enumerate(idx):
            o = self._outputs[i]
            if o.get("kind") == "iface":
                continue                     # `_iface_values` (all at once)
            if o.get("kind") == "bundle":
                v = bvals.get(o["bundle"])
                if v is None:
                    b = self._bundles[o["bundle"]]
                    K = b["K"]
                    v = bvals[o["bundle"]] = K.T @ self._u[b["field"]].x.array[:K.shape[0]]
                loc[k] = v[o["patch"]]
            elif "form" in o:
                if o.get("dot"):
                    v = 0.0
                    for name, (w, n_own) in self._output_dot_vectors(o).items():
                        v += float(w @ self._u[name].x.array[:n_own])
                    loc[k] = v
                    self.stats["outputs_dot"] += 1
                else:
                    loc[k] = fem.assemble_scalar(o["form_c"])
            else:
                pr = o["probe"]
                if self.comm.rank == pr["owner"]:
                    loc[k] = float(self._u[pr["field"]].x.array[pr["dofs"]] @ pr["phi"])
        if self.comm.size == 1:
            return loc
        vals = np.empty_like(loc)
        self.comm.Allreduce(loc, vals, op=MPI.SUM)
        self.comm.Bcast(vals, root=0)      # bitwise-identical on every rank
        return vals

    def _output_row(self, o, mode, prob, entry=None):
        """L row of output ``o`` as a PETSc vector in the problem's block layout.

        Linear rows are cached for good; state-dependent rows once per solve
        (in ``entry``)."""
        cache = o["lcache"]
        if mode in cache:
            return cache[mode]
        if entry is not None:
            rows = entry.setdefault("rows", {})
            if id(o) in rows:
                return rows[id(o)]
        vec = prob.x.duplicate()
        vec.setAttr("_blocks", prob.x.getAttr("_blocks"))
        if o.get("kind") == "bundle":
            col = self._bundle_blocks(mode)["Lc"][:, o["index"]]
            vec.zeroEntries()
            arr = vec.getArray()
            arr[col.indices] = col.data
            vec.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
            cache[mode] = vec
            return vec
        arrays = [fem.Function(u.function_space) for u in self._unknowns[mode]]
        if "form" in o:
            for fn, df in zip(arrays, o["dform"][mode]):
                if df is None:
                    continue
                fn.x.array[:] = 0.0
                fem.assemble_vector(fn.x.array, df)
                fn.x.scatter_reverse(dolfinx.la.InsertMode.add)
                fn.x.scatter_forward()
            linear = o["linear"][mode]
        else:
            pr = o["probe"]
            k = self._field_names.index(pr["field"])
            unknown_is_field = self._unknowns[mode][k] is self._u[pr["field"]]
            if unknown_is_field and self.comm.rank == pr["owner"]:
                arrays[k].x.array[pr["dofs"]] += pr["phi"]
            arrays[k].x.scatter_reverse(dolfinx.la.InsertMode.add)
            arrays[k].x.scatter_forward()
            linear = True
        fpetsc.assign(arrays, vec)
        if linear:
            cache[mode] = vec
        elif entry is not None:
            entry["rows"][id(o)] = vec
        return vec

    def _ensure_operator(self, mode, prob, jkey):
        """Make sure the KSP holds a Jacobian (possibly lagged) for ``mode``."""
        if self._jac_valid.get(mode) == jkey:
            return
        self._cur_jkey = jkey
        self._jac_assemble[mode](prob.x)
        P = prob.P_mat if prob.P_mat is not None else prob.A
        prob.solver.getKSP().setOperators(prob.A, P)

    def _schur_column(self, entry, j, keep_X=False):
        mode = entry["mode"]
        prob = self._problems[mode]
        self._ensure_operator(mode, prob, entry["jkey"])
        rhs = prob.b.duplicate()
        rhs.setAttr("_blocks", prob.b.getAttr("_blocks"))
        rhs.zeroEntries()
        form = self._dF[mode].get(j)
        if self._inputs[j][0] in self._bundle_inputs:
            col = self._bundle_blocks(mode)["Cc"][:, j]
            arr = rhs.getArray()
            arr[col.indices] = -col.data          # rhs = -dR/dQ_j
            del arr
        elif form is not None:
            static = self._dF_static.get((mode, j))
            ck = None
            if static is not None:
                ck = (mode, j, tuple(np.asarray(c.value).tobytes() for c in static))
                cached = self._dF_cache.get(ck)
            if ck is not None and cached is not None:
                cached.copy(rhs)
            else:
                fpetsc.assemble_vector(rhs, form)
                rhs.scale(-1.0)
                if ck is not None:
                    if len(self._dF_cache) > 4 * max(1, len(self._inputs)):
                        for v in self._dF_cache.values():
                            v.destroy()
                        self._dF_cache.clear()
                    keep = rhs.duplicate()
                    rhs.copy(keep)
                    keep.setAttr("_blocks", rhs.getAttr("_blocks"))
                    self._dF_cache[ck] = keep
        # Dirichlet direction: bc values that depend on input j move by +1
        dir_bcs = [rec["one"] if (rec["dep"] == j and mode == "step") or
                   (rec["dep"] == j and not self._fields[rec["field"]].dynamic)
                   else rec["zero"] for rec in self._bc_specs]
        if dir_bcs:
            from dolfinx.fem import bcs_by_block, extract_function_spaces
            J = self._compiled_J[mode]
            bcs1 = bcs_by_block(extract_function_spaces(J, 1), dir_bcs)
            fpetsc.apply_lifting(rhs, J, bcs=bcs1, alpha=1.0)
        rhs.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        if dir_bcs:
            bcs0 = bcs_by_block(extract_function_spaces(self._compiled_F[mode]), dir_bcs)
            fpetsc.set_bc(rhs, bcs0)
        rhs.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        X = prob.x.duplicate()
        prob.solver.getKSP().solve(rhs, X)
        rhs.destroy()
        col = self._schur_dots(entry, j, X)
        if keep_X:
            return col, X
        X.destroy()
        return col

    def _schur_dots(self, entry, j, X):
        """``dOut_o/du_j = L_o . X_j + dJ_o/du_j`` for every output."""
        mode = entry["mode"]
        prob = self._problems[mode]
        col = np.empty(len(self._outputs))
        for i, o in enumerate(self._outputs):
            val = X.dot(self._output_row(o, mode, prob, entry))
            dform = o.get("direct", {}).get(j) if "form" in o else None
            if dform is not None:
                val += self.comm.allreduce(fem.assemble_scalar(dform), op=MPI.SUM)
            col[i] = val
        return self.comm.bcast(col, root=0)

    # called from the lambdified residual / Jacobian ------------------- #
    def output_value(self, o, args):
        if self._coupling == "monolithic":
            return self._mono_output(o, args)
        return self._solve(args)["out"][o]

    def _mono_cheap_array(self):
        """All field-only outputs at the current fields (one reduction per
        field update), as an array over output indices (NaN elsewhere)."""
        cache = self._mono_ocache
        if cache.get("xver") != self._xver:
            cache.clear()
            cache["xver"] = self._xver
        arr = cache.get("cheap")
        if arr is not None and self._ifaces and cache.get("inver") != self._inver:
            arr = None
        if arr is None:
            _t0 = time.perf_counter()
            arr = np.full(len(self._outputs), np.nan)
            if self._cheap_idx:
                arr[self._cheap_idx] = self._eval_outputs(only=self._cheap_idx)
            if self._ifaces:
                vals, _parts = self._iface_values()
                for o, v in vals.items():
                    arr[o] = v
                cache["inver"] = self._inver
            cache["cheap"] = arr
            self.stats["t_outputs"] += time.perf_counter() - _t0
        return arr

    def output_values(self, k, args):
        """Vectorised `output_value`: ``k`` an array of output indices, ``args``
        one scalar or array (same shape) per argument."""
        k = np.asarray(k).astype(np.int64)
        if self._coupling == "monolithic":
            out = self._mono_cheap_array()[k]
            bad = np.flatnonzero(np.isnan(out))
        else:
            out = np.empty(k.shape)
            bad = np.arange(k.size)
        if bad.size:
            cols = [np.broadcast_to(np.asarray(x, dtype=float), k.shape) for x in args]
            for i in bad:
                out[i] = self.output_value(int(k[i]), tuple(c[i] for c in cols))
        return out

    def _mono_precompute(self, args):
        """Evaluate every output (and its direct partials) at the current
        state, collectively.  Afterwards hydrogen's row evaluation only reads
        caches: no MPI collective runs inside it, so each rank may evaluate
        just its own rows (distributed 1-D)."""
        self._mono_cheap_array()
        n_in = len(self._inputs)
        tb = [float(a) for a in args[n_in:]]
        for o, out in enumerate(self._outputs):
            if o in self._cheap_set:
                continue
            deps = self._out_deps[o]
            sub = tuple([float(args[j]) for j in deps] + tb)
            self._mono_output(o, sub)
            for jj in range(len(deps)):
                self.output_partial(o, jj, sub)

    def _mono_set_sub_args(self, o, args):
        """Monolithic outputs carry only their own direct inputs + the time block."""
        deps = self._out_deps[o]
        for j, val in zip(deps, args[:len(deps)]):
            self._consts[self._inputs[j][0]].value = val
        for k, val in zip(_T_BLOCK, args[len(deps):]):
            self._tconst[k].value = val

    def _mono_output(self, o, args):
        cache = self._mono_ocache
        if cache.get("xver") != self._xver:
            cache.clear()
            cache["xver"] = self._xver
        out = self._outputs[o]
        cheap = "form" not in out or bool(out.get("dot"))
        if cheap:
            # fields only (no input / time dependence): one shared reduction
            return self._mono_cheap_array()[o]
        key = ("v", o, tuple(args))
        if key not in cache:
            _t0 = time.perf_counter()
            self._mono_set_sub_args(o, args)
            cache[key] = self.comm.bcast(
                self.comm.allreduce(fem.assemble_scalar(out["form_c"]), op=MPI.SUM), root=0)
            self.stats["t_outputs"] += time.perf_counter() - _t0
        return cache[key]

    def output_partial(self, o, j, args):
        if self._coupling == "monolithic" and self._outputs[o].get("kind") == "iface":
            return float(self._iface_values()[1][o][j])
        if self._coupling == "monolithic":
            # only the direct dependence (the field part is the B block);
            # ``j`` indexes this output's own input arguments
            cache = self._mono_ocache
            if cache.get("xver") != self._xver:
                cache.clear()
                cache["xver"] = self._xver
            key = ("d", o, j, tuple(args))
            if key not in cache:
                self._mono_set_sub_args(o, args)
                form = self._outputs[o]["direct"][self._out_deps[o][j]]
                cache[key] = self.comm.bcast(
                    self.comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM), root=0)
            return cache[key]
        entry = self._solve(args)
        col = entry["S"].get(j)
        if col is None:
            mode = entry["mode"]
            reuse = (self._jac_policy != "newton" and self._X_reusable[mode].get(j, False)
                     and self._jac_valid.get(mode) == entry["jkey"])
            ck = (mode, entry["jkey"], self._jac_version, j)
            _t0 = time.perf_counter()
            if reuse and ck in self._S_cache:
                col = self._schur_dots(entry, j, self._S_cache[ck])
                self.stats["schur_reused"] += 1
            else:
                if reuse:
                    if len(self._S_cache) > 2 * max(1, len(self._inputs)):
                        for X in self._S_cache.values():
                            X.destroy()
                        self._S_cache.clear()
                    col, X = self._schur_column(entry, j, keep_X=True)
                    self._S_cache[ck] = X
                else:
                    col = self._schur_column(entry, j)
                self.stats["schur_columns"] += 1
            self.stats["t_schur"] += time.perf_counter() - _t0
            entry["S"][j] = col
        return col[o]

    # ================================================================== #
    # monolithic coupling (fields inside hydrogen's Newton system)
    # ================================================================== #
    def _mode_of(self, args):
        dt = args[len(self._inputs) + 2]
        return "init" if (dt == 0.0 and "init" in self._problems) else "step"

    def _mono_eval(self, args):
        """Outputs at the CURRENT fields (no solve) -- the field unknowns are
        updated by the coupled Newton step."""
        # Always (re)apply the requested inputs / time block: output evaluations
        # (`_mono_output`) set constants from their own arguments -- at record
        # time with a scheme a stepper may already have reset -- and the
        # history commit relies on the constants matching ITS arguments.
        # NOTE: no `_last_tblock` update here either (same reason).
        self._set_args(args)
        key = (tuple(float(a) for a in args), self._xver)
        memo = self._memo
        if memo is not None and memo["key"] == key:
            return memo
        # outputs are evaluated lazily (`_mono_output`): pure outputs moved to
        # post-processing are then only assembled when the step is recorded
        self._memo = {"key": key, "mode": self._mode_of(args), "vals": {}, "dpart": {}}
        return self._memo

    def _maybe_predict(self, args, mode):
        """Once per solve: move the dynamic fields to the extrapolated state."""
        state, self._pred_state = self._pred_state, None
        if isinstance(state, np.ndarray):            # handed over by the stepper
            if self._predictor and mode == "step":
                self._unpack(state, [u.x.array for u in self._u.values()])
                self._impose_init_bc_values()
                self._xver += 1
                self._memo = None
                self.stats["predictions"] += 1
            return
        if not self._predictor or state is None or mode != "step" or not self._uprev:
            return
        n_in = len(self._inputs)
        t, t_prev, dt = args[n_in], args[n_in + 1], args[n_in + 2]
        if dt <= 0.0:
            return
        if state == "stage2":
            data = getattr(self, "_trbdf2", None)
            if not data:
                return
            from ..model import _TRBDF2_GAMMA
            h = (1.0 - _TRBDF2_GAMMA) * dt
            for name, (_x_n, _f_n, f_g) in data.items():
                u = self._u[name].x.array
                u += h * f_g
        else:
            h = t - t_prev
            for name in self._uprev:
                self._u[name].x.array[:] = (self._uprev[name].x.array
                                            + h * self._udotprev[name].x.array)
        # Dirichlet values of the new time level
        for rec in self._bc_specs:
            if not self._fields[rec["field"]].dynamic:
                continue
            self._write_bc_values(self._u[rec["field"]].x.array, rec)
        self._xver += 1
        self._memo = None
        self.stats["predictions"] += 1

    def _adaptive_want(self, mode, jkey):
        """``jacobian="adaptive"``: does the (lagged) Jacobian need refreshing?"""
        old = self._jac_valid.get(mode)
        if self._jac_force or old is None:
            return True
        h_old, h_new = old[1] * old[4], jkey[1] * jkey[4]     # dt * sch_a
        if h_old <= 0.0 or h_new <= 0.0:
            return h_old != h_new
        return not (0.25 <= h_new / h_old <= 4.0)

    def _mono_prepare(self):
        """Before hydrogen evaluates its residual: set the inputs / time block
        from the current hydrogen state and pin Dirichlet values at dt = 0."""
        args = self._root_args()
        self._set_args(args)
        mode = self._mode_of(args)
        if mode == "init":
            self._impose_init_bc_values()
            self._xver += 1
        self._maybe_predict(args, mode)
        return args, mode

    def _ext_capture(self, root):
        """Symbolic pieces of the coupling blocks, taken from hydrogen's reduced
        system before its AST is released:

        * ``du_j/dy``   inputs as functions of the surviving unknowns,
        * ``dF_r/dOut_o`` how each residual row depends on each output value.
        """
        import sympy as _sp
        from ..numerics import lambdify_compat
        syms = root.all_improved_symbols_matrix
        var_col = {v: c for c, v in enumerate(root.improved_vars)}
        subs = root.improve_subs or {}
        modules = root._raw_modules
        # input values straight from the surviving unknowns (instead of
        # reconstructing every raw variable -- which would also evaluate the
        # output-only functionals moved to post-processing)
        var_inputs = [(j, comp) for j, (_, comp) in enumerate(self._inputs)
                      if not isinstance(comp, Parameter)]
        self._input_fn = None
        self._input_cols = None
        if var_inputs:
            self._input_idx = [j for j, _ in var_inputs]
            exprs = [subs.get(c.symbol, c.symbol) for _, c in var_inputs]
            if all(e in var_col for e in exprs):
                # inputs ARE surviving unknowns (bundle heat flows): gather
                self._input_cols = np.array([var_col[e] for e in exprs], dtype=np.int64)
            else:
                self._input_fn = lambdify_compat(
                    syms, _sp.Matrix(exprs), modules=modules, cse=True, docstring_limit=-1)
        if self._coupling != "monolithic" or not self._outputs and not self._inputs:
            return
        u_idx, u_expr = [], []
        var_set = set(var_col)
        for j, (_, comp) in enumerate(self._inputs):
            if isinstance(comp, Parameter):
                continue
            e = subs.get(comp.symbol, comp.symbol)
            if e in var_col:                     # the input IS an unknown
                u_idx.append((j, var_col[e]))
                u_expr.append(_sp.S.One)
                continue
            for sym in sorted(e.free_symbols & var_set, key=lambda z: var_col[z]):
                d = _sp.diff(e, sym)
                if d != 0:
                    u_idx.append((j, var_col[sym]))
                    u_expr.append(d)
        ext_classes = set(getattr(self, "_out_classes", []))
        kidx = getattr(self, "_kpar_index", {})
        w_idx, w_expr = [], []
        eqs = root.improved_equations
        store = getattr(root, "_shape_store", None)
        if store is not None and hasattr(eqs, "_eqs"):
            # shaped: only rows whose shape calls an output are materialised
            has = {}
            rows = []
            for row, (sid, tup) in enumerate(eqs._eqs):
                h = has.get(sid)
                if h is None:
                    h = has[sid] = any(type(a) in ext_classes
                                       for a in store.T[sid].atoms(_sp.Function))
                if h:
                    rows.append((row, store.expr(sid, tup)))
        else:
            rows = list(enumerate(eqs))
        for row, eq in rows:
            apps = [a for a in eq.atoms(_sp.Function) if type(a) in ext_classes]
            for a in apps:
                w = _sp.Dummy("w")
                d = _sp.diff(eq.xreplace({a: w}), w).xreplace({w: a})
                if d != 0:
                    w_idx.append((kidx[a.args[0]], row))
                    w_expr.append(d)

        def _lam(exprs):
            if not exprs:
                return None
            if all(e.is_Number for e in exprs):
                # constant derivatives (plain-variable inputs, y - Out rows):
                # numbers, not a function of every unknown
                return np.array([float(e) for e in exprs])
            return lambdify_compat(syms, _sp.Matrix(exprs), modules=modules, cse=True,
                                   docstring_limit=-1)
        self._mono_u = (np.asarray(u_idx, dtype=np.int64).reshape(-1, 2), _lam(u_expr))
        self._mono_w = (np.asarray(w_idx, dtype=np.int64).reshape(-1, 2), _lam(w_expr))
        self._mono_n_v = root.n_v

    def _ext_export(self):
        """What `_ext_capture` derived from the symbolic system, as plain data
        (instantiate broadcast), or ``None`` when it holds compiled functions
        of the symbols (expression inputs / non-constant coupling rows)."""
        if getattr(self, "_input_fn", None) is not None:
            return None
        data = {"input_cols": getattr(self, "_input_cols", None),
                "input_idx": getattr(self, "_input_idx", None)}
        for k in ("_mono_u", "_mono_w"):
            spec = getattr(self, k, None)
            if spec is not None and spec[1] is not None and not isinstance(spec[1], np.ndarray):
                return None
            data[k] = spec
        data["_mono_n_v"] = getattr(self, "_mono_n_v", None)
        return data

    def _ext_import(self, data):
        self._input_fn = None
        self._input_cols = data["input_cols"]
        if data["input_idx"] is not None:
            self._input_idx = data["input_idx"]
        for k in ("_mono_u", "_mono_w", "_mono_n_v"):
            if data[k] is not None:
                setattr(self, k, data[k])

    @staticmethod
    def _lam_values(spec, vals):
        idx, fn = spec
        if fn is None:
            return idx, np.zeros(0)
        if isinstance(fn, np.ndarray):
            return idx, fn
        return idx, np.asarray(fn(*vals), dtype=float).reshape(-1)

    def _local_sparse(self, vec):
        arr = vec.getArray(readonly=True)
        nz = np.flatnonzero(arr)
        return nz.astype(np.int64), arr[nz].copy()

    def _mono_input_column(self, mode, j, prob):
        """``dR/du_j`` in the problem layout (owned part, sparse), including the
        Dirichlet rows when the boundary value is input ``j``."""
        if self._inputs[j][0] in self._bundle_inputs:
            col = self._bundle_blocks(mode)["Cc"][:, j]
            return col.indices.astype(np.int64), col.data.copy()
        if self._inputs[j][0] in self._iface_inputs:
            col = self._iface_blocks(mode)[0].tocsc()[:, j]
            return col.indices.astype(np.int64), col.data.copy()
        static = self._dF_static.get((mode, j))
        ck = None
        if static is not None:
            ck = (mode, j, tuple(np.asarray(c.value).tobytes() for c in static))
            hit = self._mono_gcache.get(ck)
            if hit is not None:
                return hit
        elif self._mono_glag.get((mode, j)) is not None and not self._mono_refreshing:
            return self._mono_glag[(mode, j)]
        vec = prob.b.duplicate()
        vec.setAttr("_blocks", prob.b.getAttr("_blocks"))
        vec.zeroEntries()
        form = self._dF[mode].get(j)
        if form is not None:
            fpetsc.assemble_vector(vec, form)
        dir_bcs = [rec["one"] if (rec["dep"] == j and (mode == "step" or
                                                     not self._fields[rec["field"]].dynamic))
                   else rec["zero"] for rec in self._bc_specs]
        if dir_bcs:
            from dolfinx.fem import bcs_by_block, extract_function_spaces
            J = self._compiled_J[mode]
            fpetsc.apply_lifting(vec, J, bcs=bcs_by_block(extract_function_spaces(J, 1),
                                                          dir_bcs), alpha=-1.0)
        vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        if dir_bcs:
            from dolfinx.fem import bcs_by_block, extract_function_spaces
            fpetsc.set_bc(vec, bcs_by_block(extract_function_spaces(self._compiled_F[mode]),
                                            dir_bcs), alpha=-1.0)
        col = self._local_sparse(vec)
        vec.destroy()
        if ck is not None:
            self._mono_gcache[ck] = col
        else:
            self._mono_glag[(mode, j)] = col
        return col

    def _mono_output_row(self, mode, o, prob):
        out = self._outputs[o]
        key = (mode, o)
        if key in self._mono_lcache:
            return self._mono_lcache[key]
        if key in self._mono_rows and not self._mono_refreshing:
            return self._mono_rows[key]
        vec = self._output_row(out, mode, prob, entry={})
        row = self._local_sparse(vec)
        if mode in out["lcache"]:
            self._mono_lcache[key] = row
        else:
            vec.destroy()
            self._mono_rows[key] = row
        return row

    def _stacked_columns(self, key, hits, n_loc):
        """Sparse ``n_loc x len(hits)`` matrix whose column k is the sparse
        vector ``hits[k] = (rows, values)``.  The column helpers return cached
        tuples while nothing they depend on changed, so the stacked matrix is
        reused when every column is the very same object as last time."""
        ident = tuple(map(id, hits))
        memo = self._mono_stack.get(key)
        if memo is not None and memo[0] == ident:
            return memo[2]
        sizes = np.fromiter((h[0].size for h in hits), dtype=np.int64, count=len(hits))
        rows = (np.concatenate([h[0] for h in hits]) if hits
                else np.zeros(0, np.int64))
        data = (np.concatenate([h[1] for h in hits]) if hits else np.zeros(0))
        cols = np.repeat(np.arange(len(hits), dtype=np.int64), sizes)
        mat = sps.csc_matrix((data, (rows, cols)), shape=(n_loc, len(hits)))
        # keep `hits` alive so their ids stay unique while memoised
        self._mono_stack[key] = (ident, hits, mat)
        return mat

    def _mono_linearise(self, vals):
        """Field residual, Jacobian (per the reuse policy) and the coupling
        blocks at the current state."""
        args = self._root_args()
        self._set_args(args)
        n_in = len(self._inputs)
        self._last_tblock = tuple(float(a) for a in args[n_in:])
        mode = self._mode_of(args)
        prob = self._problems[mode]
        unknowns = self._unknowns[mode]
        fpetsc.assign(unknowns, prob.x)
        prob.x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        jkey = (mode,) + tuple(float(a) for a in args[n_in + 2:])
        pol = self._jac_policy
        if self._rk_lag and pol == "newton":
            pol = "step"                 # the stages of a step share one Jacobian
        if pol == "adaptive":
            refreshed = self._adaptive_want(mode, jkey)
        else:
            refreshed = (pol == "newton" or self._jac_valid.get(mode) != jkey
                         or (pol == "step" and self._jac_step.get(mode) != self._step_counter))
        st = self.stats
        _t0 = time.perf_counter()
        prob.solver.computeFunction(prob.x, prob.b)
        st["residuals"] += 1
        st["t_residual"] += time.perf_counter() - _t0
        if refreshed:
            self._cur_jkey = jkey
            self._jac_assemble[mode](prob.x)
            self._jac_step[mode] = self._step_counter
            self._jac_force = False
        self._mono_refreshing = refreshed
        n_loc, N = prob.x.getLocalSize(), prob.x.getSize()
        n_v = self._mono_n_v
        n_in, n_out = len(self._inputs), len(self._outputs)
        blk = self._bundle_blocks(mode) if self._bundles else None
        iblk = self._iface_blocks(mode) if self._ifaces else None
        # C = dR/du du/dy: bundle heat flows through the static block, other
        # inputs column by column
        _tc = time.perf_counter()
        uidx, uval = self._lam_values(self._mono_u, vals)
        memo = self._mono_cmemo.get(("C", mode))
        if iblk is None and memo is not None and memo[0] is not None \
                and np.array_equal(memo[0], uidx) and np.array_equal(memo[1], uval):
            C = memo[2]
        else:
            C = sps.csr_matrix((n_loc, n_v))
            static = True
            if uidx.size:
                D = sps.csr_matrix((uval, (uidx[:, 0], uidx[:, 1])), shape=(n_in, n_v))
                if blk is not None:
                    C = blk["C"] @ D
                if iblk is not None:
                    C = C + iblk[0] @ D
                gen = [int(j) for j in np.unique(uidx[:, 0])
                       if self._inputs[j][0] not in self._bundle_inputs
                       and self._inputs[j][0] not in self._iface_inputs]
                if gen:
                    static = False
                    hits = [self._mono_input_column(mode, j, prob) for j in gen]
                    G = self._stacked_columns(("G", mode), hits, n_loc)
                    C = C + G @ D[gen, :]
                C = C.tocsr()
            self._mono_cmemo[("C", mode)] = ((uidx.copy(), uval.copy(), C) if static
                                             else (None, None, None))
        st["t_cblock"] = st.get("t_cblock", 0.0) + time.perf_counter() - _tc
        _tc = time.perf_counter()
        # Bt = sum_o L_o^T dF/dOut_o  (n_loc x n_v)
        widx, wval = self._lam_values(self._mono_w, vals)
        Bt = sps.csr_matrix((n_loc, n_v))
        if widx.size:
            W = sps.csr_matrix((wval, (widx[:, 0], widx[:, 1])), shape=(n_out, n_v))
            if blk is not None:
                Bt = blk["L"] @ W
            if iblk is not None:
                Bt = Bt + iblk[1] @ W
            gen = [int(o) for o in np.unique(widx[:, 0])
                   if self._outputs[o].get("kind") not in ("bundle", "iface")]
            if gen:
                hits = [self._mono_output_row(mode, o, prob) for o in gen]
                L = self._stacked_columns(("L", mode), hits, n_loc)
                Bt = Bt + L @ W[gen, :]
            Bt = Bt.tocsr()
        st["t_bblock"] = st.get("t_bblock", 0.0) + time.perf_counter() - _tc
        self._mono_mode = mode
        self._mono_prob = prob
        x0 = getattr(self, "_mono_x0", None)
        if x0 is None or x0.getLocalSize() != n_loc:
            x0 = self._mono_x0 = prob.x.duplicate()
        prob.x.copy(x0)
        return {"A": prob.A, "R": prob.b, "C": C, "Bt": Bt, "n_loc": n_loc, "N": N,
                "refreshed": refreshed}

    def _mono_set_step(self, dx):
        """Store the field Newton step; return its scaled max-norm."""
        old = getattr(self, "_mono_dx", None)
        if old is not None:
            old.destroy()
        self._mono_dx = dx
        x0 = self._mono_x0.getArray(readonly=True)
        d = dx.getArray(readonly=True)
        atol = min(f.atol for f in self._fields.values())
        loc = float(np.max(np.abs(d) / np.maximum(np.abs(x0), atol))) if d.size else 0.0
        return self.comm.allreduce(loc, op=MPI.MAX)

    def _mono_apply(self, lam):
        """Fields := x0 - lam * dx."""
        prob = self._mono_prob
        x = prob.x
        self._mono_x0.copy(x)
        x.axpy(-lam, self._mono_dx)
        x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        fpetsc.assign(x, self._unknowns[self._mono_mode])
        self._xver += 1
        self._memo = None

    # ================================================================== #
    # time-history management (hooks called by hydrogen's Model)
    # ================================================================== #
    def _apply_initial(self):
        for name, spec in self._fields.items():
            u = self._u[name]
            init = spec.initial
            if isinstance(init, str):
                init = float(self.components[init].value)
            if callable(init):
                u.interpolate(init)
            else:
                u.x.array[:] = float(init)
            if spec.dynamic:
                self._uprev[name].x.array[:] = u.x.array
                self._udotprev[name].x.array[:] = 0.0
                self._W[name].x.array[:] = 0.0
        for q in self._qexprs:
            q["prev"].interpolate(q["expr_c"])
            q["rate_prev"].x.array[:] = 0.0
        self._memo = None
        self._xver += 1
        self._last_tblock = None
        self._hist_version = 0
        self._base = None
        self._jac_step = {}
        self._jac_valid = {}
        self._jac_want = {}
        self._cur_jkey = None
        self._jac_version = getattr(self, "_jac_version", 0) + 1
        for X in getattr(self, "_S_cache", {}).values():
            X.destroy()
        self._S_cache = {}
        self._step_counter = 0
        self._pred_state = "fresh"
        self._jac_force = False
        self._mono_ocache = {}
        self._mono_gcache, self._mono_glag = {}, {}
        self._mono_lcache, self._mono_rows = {}, {}
        self._mono_stack = {}
        self._mono_cmemo = {}
        self._mono_refreshing = True

    def _invalidate_base(self):
        self._hist_version = getattr(self, "_hist_version", 0) + 1
        base = getattr(self, "_base", None)
        if base is not None:
            for X in base["X"].values():
                X.destroy()
        self._base = None

    def _ext_lambdify_modules(self):
        return self._fem_modules

    def _ext_comm_size(self):
        return self.comm.size

    def _ext_bind(self, root):
        self._root = root
        raw_vars = list(root.raw_vars_references)
        raw_params = list(root.raw_param_references)
        var_idx = {id(v): i for i, v in enumerate(raw_vars)}
        par_idx = {id(p): i for i, p in enumerate(raw_params)}
        self._arg_src = []
        for name, comp in self._inputs:
            if isinstance(comp, Parameter):
                self._arg_src.append(("p", par_idx[id(comp)]))
            else:
                self._arg_src.append(("v", var_idx[id(comp)]))
        kinds = np.array([k for k, _ in self._arg_src], dtype=object)
        idx = np.array([i for _, i in self._arg_src], dtype=np.int64)
        par = np.flatnonzero(kinds == "p") if len(kinds) else np.zeros(0, np.int64)
        self._arg_arrays = {
            "par_pos": par.astype(np.int64), "par_idx": idx[par] if par.size else par,
            "var_pos": (np.flatnonzero(kinds == "v").astype(np.int64) if len(kinds)
                        else np.zeros(0, np.int64))}
        if self._coupling == "monolithic" and getattr(root, "_ext_newton", None) is None:
            from .monolithic import MonolithicCoupler
            blocks = [b for b in root._ext_blocks_list
                      if getattr(b, "_coupling", None) == "monolithic"]
            root._ext_newton = MonolithicCoupler(root, blocks)

    def _root_args(self):
        """Inputs + time block from the current hydrogen state (a list)."""
        root = self._root
        n_in = len(self._inputs)
        args = np.empty(n_in + len(_T_BLOCK))
        src = self._arg_arrays
        if src["par_pos"].size:
            args[src["par_pos"]] = np.asarray(root.get_param_values(),
                                              dtype=float)[src["par_idx"]]
        if src["var_pos"].size:
            cols = getattr(self, "_input_cols", None)
            if cols is not None:
                # every variable input is a surviving unknown: plain gather
                args[src["var_pos"]] = root.values[cols]
            else:
                vals = np.asarray(self._input_fn(*root.values), dtype=float).reshape(-1)
                args[np.asarray(self._input_idx, dtype=np.int64)] = vals
        base = 2 * root.n_v + root.n_p
        args[n_in:] = root.values[base:base + len(_T_BLOCK)]
        return args.tolist()

    def _ext_reset(self):
        self._apply_initial()
        if self._recorder is not None:
            self._recorder.restart()

    def _ext_commit(self, record=True):
        """Advance the field history to the state hydrogen just accepted.

        The interface inputs come from hydrogen's accepted state; the time /
        scheme values come from the last FEM solve, because a stepper may
        already have reset the scheme coefficients (TR-BDF2 restores
        Crank-Nicolson before ``next_step``)."""
        args = self._root_args()
        last = getattr(self, "_last_tblock", None)
        if last is not None:
            args[len(self._inputs):] = list(last)
        entry = self._solve(args)
        tc = {k: float(c.value) for k, c in self._tconst.items()}
        if entry["mode"] == "init":
            for name in self._W:
                self._udotprev[name].x.array[:] = self._W[name].x.array
                self._uprev[name].x.array[:] = self._u[name].x.array
            for q in self._qexprs:
                q["prev"].interpolate(q["expr_c"])
                if q["chain_c"] is not None:
                    q["rate_prev"].interpolate(q["chain_c"])
                else:
                    q["rate_prev"].x.array[:] = 0.0
        else:
            dt, p0, p1, a, b = tc["dt"], tc["sch_p0"], tc["sch_p1"], tc["sch_a"], tc["sch_b"]
            for name in self._uprev:
                u = self._u[name].x.array
                rate = (u - p0 * self._uprev[name].x.array
                        - (p1 + dt * b) * self._udotprev[name].x.array) / (dt * a)
                self._udotprev[name].x.array[:] = rate
                self._uprev[name].x.array[:] = u
            for q in self._qexprs:
                H = fem.Function(q["Q"])
                H.interpolate(q["expr_c"])
                rate = (H.x.array - p0 * q["prev"].x.array
                        - (p1 + dt * b) * q["rate_prev"].x.array) / (dt * a)
                q["rate_prev"].x.array[:] = rate
                q["prev"].x.array[:] = H.x.array
        self._memo = None
        self._invalidate_base()
        self._step_counter += 1
        self._pred_state = "fresh"
        if record and self._store is not None:
            self._store.maybe_write(tc["t"], len(self._root.record["time"]) - 1)
        if record and self._recorder is not None:
            self._recorder.record(tc["t"])

    def _ext_fold(self, c2, c1):
        """TR-BDF2 stage 2: prev := c2 * x_n + c1 * x_gamma (x_gamma = current).

        Called while hydrogen still holds the stage-1 (trapezoidal) time and
        scheme values, so the re-solve below reproduces ``x_gamma`` exactly.
        Also keeps ``x_n``, ``f_n`` and ``f_gamma`` for the embedded estimate.
        """
        self._solve(self._root_args())
        tc = {k: float(c.value) for k, c in self._tconst.items()}
        dt, p0, p1, a, b = tc["dt"], tc["sch_p0"], tc["sch_p1"], tc["sch_a"], tc["sch_b"]
        self._trbdf2 = {}
        for name in self._uprev:
            x_n = self._uprev[name].x.array.copy()
            f_n = self._udotprev[name].x.array.copy()
            x_g = self._u[name].x.array.copy()
            f_g = (x_g - p0 * x_n - (p1 + dt * b) * f_n) / (dt * a)
            self._trbdf2[name] = (x_n, f_n, f_g)
            self._uprev[name].x.array[:] = c2 * x_n + c1 * x_g
        for q in self._qexprs:
            H = fem.Function(q["Q"])
            H.interpolate(q["expr_c"])
            q["prev"].x.array[:] = c2 * q["prev"].x.array + c1 * H.x.array
        self._memo = None
        self._invalidate_base()
        self._pred_state = "stage2"

    def _ext_predictor_error(self, dt):
        """``max |x - (x_prev + dt * xdot_prev)| / scale`` over the field DOFs
        (hydrogen's predictor-corrector metric)."""
        self._solve(self._root_args())
        err = 0.0
        for name in self._uprev:
            x = self._u[name].x.array
            x_n = self._uprev[name].x.array
            pred = x_n + dt * self._udotprev[name].x.array
            scale = np.maximum(np.maximum(np.abs(x_n), np.abs(x)), self._fields[name].atol)
            n_own = self._V[name].dofmap.index_map.size_local * self._V[name].dofmap.index_map_bs
            if n_own:
                err = max(err, float(np.max(np.abs(x[:n_own] - pred[:n_own]) / scale[:n_own])))
        return self.comm.allreduce(err, op=MPI.MAX)

    def _ext_trbdf2_error(self, dt):
        """Embedded TR-BDF2 error (max-norm, scaled like hydrogen's) on the field DOFs."""
        from ..model import (_TRBDF2_D, _TRBDF2_E0, _TRBDF2_E1, _TRBDF2_E2,
                             _TRBDF2_K)
        data = getattr(self, "_trbdf2", None)
        if not data:
            return 0.0
        self._solve(self._root_args())
        err = 0.0
        for name, (x_n, f_n, f_g) in data.items():
            x = self._u[name].x.array
            f_np1 = (x - self._uprev[name].x.array) / (_TRBDF2_D * dt)
            est = _TRBDF2_K * dt * (_TRBDF2_E0 * f_n + _TRBDF2_E1 * f_g + _TRBDF2_E2 * f_np1)
            scale = np.maximum(np.maximum(np.abs(x_n), np.abs(x)), self._fields[name].atol)
            n_own = self._V[name].dofmap.index_map.size_local * self._V[name].dofmap.index_map_bs
            if n_own:
                err = max(err, float(np.max(np.abs(est[:n_own]) / scale[:n_own])))
        self._trbdf2 = None
        return self.comm.allreduce(err, op=MPI.MAX)

    # --- Runge-Kutta stages (`hydrogen.kencarp`) ------------------------- #
    # A stage solves ``u = X + h D(u)``: the closure with the scheme
    # coefficients (1, 0, 1, 0), dt = h and the stage's known part X in the
    # history slots.  ``D(expression)`` terms keep their own X and slope at
    # the quadrature points, so what they conserve stays conserved.
    @staticmethod
    def _pack(arrays):
        return np.concatenate(arrays) if arrays else np.zeros(0)

    @staticmethod
    def _unpack(vec, arrays):
        i = 0
        for a in arrays:
            a[:] = vec[i:i + a.size]
            i += a.size

    def _rk_slots(self):
        return ([f.x.array for f in self._uprev.values()]
                + [q["prev"].x.array for q in self._qexprs])

    def _ext_rk_fields(self):
        """All field values, one vector (points of the start-value history)."""
        return self._pack([u.x.array for u in self._u.values()])

    def _ext_rk_start(self):
        """``(x_n, slope at t_n)`` of the time-dependent quantities."""
        return (self._pack(self._rk_slots()),
                self._pack([f.x.array for f in self._udotprev.values()]
                           + [q["rate_prev"].x.array for q in self._qexprs]))

    def _ext_rk_stage(self, X, start):
        """Prepare the stage with the known part ``X``; its solve starts from
        the field values ``start``."""
        self._unpack(X, self._rk_slots())
        self._memo = None
        self._invalidate_base()
        self._pred_state = start

    def _ext_rk_refresh(self):
        """Build a new field Jacobian at the next iteration."""
        self._jac_valid.clear()
        self._jac_force = True

    def _ext_rk_slope(self, h):
        """Slope of the time-dependent quantities at the stage just solved."""
        self._solve(self._root_args())
        now = [self._u[name].x.array for name in self._uprev]
        for q in self._qexprs:
            H = fem.Function(q["Q"])
            H.interpolate(q["expr_c"])
            now.append(H.x.array)
        return (self._pack(now) - self._pack(self._rk_slots())) / h

    def _ext_rk_error(self, x_n, est):
        """Largest estimate over the field DOFs, scaled like hydrogen's."""
        err, i = 0.0, 0
        for name in self._uprev:
            x = self._u[name].x.array
            old, e = x_n[i:i + x.size], est[i:i + x.size]
            i += x.size
            imap = self._V[name].dofmap
            n_own = imap.index_map.size_local * imap.index_map_bs
            if n_own:
                scale = np.maximum(np.maximum(np.abs(old), np.abs(x)), self._fields[name].atol)
                err = max(err, float(np.max(np.abs(e[:n_own]) / scale[:n_own])))
        return self.comm.allreduce(err, op=MPI.MAX)

    def _history_functions(self):
        fns = list(self._u.values()) + list(self._uprev.values()) + \
            list(self._udotprev.values()) + list(self._W.values())
        for q in self._qexprs:
            fns += [q["prev"], q["rate_prev"]]
        return fns

    def _ext_snapshot(self):
        return [fn.x.array.copy() for fn in self._history_functions()] + [self._step_counter]

    def _ext_restore(self, snap):
        *arrays, counter = snap
        for fn, arr in zip(self._history_functions(), arrays):
            fn.x.array[:] = arr
        self._step_counter = counter
        self._memo = None
        self._xver += 1
        self._pred_state = "fresh"
        if self._jac_policy == "adaptive":
            self._jac_force = True       # a rejected step: do not trust a lagged Jacobian
        self._invalidate_base()

    # ================================================================== #
    # convenience
    # ================================================================== #
    def reset_stats(self):
        """Zero the solver counters in ``self.stats``."""
        self.stats = {"solves": 0, "affine_updates": 0, "newton_its": 0, "jacobians": 0,
                      "schur_columns": 0, "schur_reused": 0, "residuals": 0,
                      "outputs_dot": 0, "predictions": 0,
                      "t_solve": 0.0, "t_jacobian": 0.0, "t_schur": 0.0, "t_outputs": 0.0,
                      "t_residual": 0.0}
        root = getattr(self, "_root", None)
        coupler = getattr(root, "_ext_newton", None) if root is not None else None
        if coupler is not None:
            for k in coupler.stats:
                coupler.stats[k] = 0 if isinstance(coupler.stats[k], int) else 0.0

    def stats_summary(self) -> str:
        s = self.stats
        n_dofs = sum(V.dofmap.index_map.size_global * V.dofmap.index_map_bs
                     for V in self._V.values())
        if self._coupling == "monolithic":
            c = self._root._ext_newton.stats if self._root is not None else {}
            return (f"{type(self).__name__}: {n_dofs} DOFs, {len(self._inputs)} inputs, "
                    f"{len(self._outputs)} outputs, monolithic/{self._linear_solver} | "
                    f"coupled Newton its {c.get('iterations', 0)}, factorisations "
                    f"{c.get('factorisations', 0)}, KSP its {c.get('ksp_its', 0)} | "
                    f"residuals {s['residuals']} {s['t_residual']:.2f}s, Jacobians "
                    f"{s['jacobians']} {s['t_jacobian']:.2f}s, outputs {s['t_outputs']:.2f}s, "
                    f"1-D {c.get('t_1d', 0.0):.2f}s, build {c.get('t_build', 0.0):.2f}s, "
                    f"linear solve {c.get('t_solve', 0.0):.2f}s")
        return (f"{type(self).__name__}: {n_dofs} DOFs, {len(self._inputs)} inputs, "
                f"{len(self._outputs)} outputs{' (affine)' if self._affine else ''} | "
                f"solves {s['solves']}, affine updates {s['affine_updates']} (newton its "
                f"{s['newton_its']}, {s['t_solve']:.2f}s incl. {s['jacobians']} Jacobian "
                f"assemblies {s['t_jacobian']:.2f}s) | Schur columns {s['schur_columns']} "
                f"(+{s['schur_reused']} reused) "
                f"{s['t_schur']:.2f}s | outputs {s['t_outputs']:.2f}s")

    @property
    def fields(self):
        """``{name: dolfinx Function}`` -- the current field values."""
        return dict(self._u)

    def field_values(self, name):
        return self._u[name]

    def energy(self, expr, region=None):
        """Assemble a scalar functional (collective) e.g. stored heat."""
        return self.comm.allreduce(
            fem.assemble_scalar(self._form(self._specialise_regions(expr * self._dx(region)),
                                         entity_maps=self._entity_maps or None)),
            op=MPI.SUM)

    def region_volume(self, name):
        """Meshed volume of a region, with the integration factor (without one: the
        area in 2-D); collective.  A coarse mesh
        turns round bodies into polygons, so this is less than the exact
        volume: use it for sources and averages that must add up."""
        one = fem.Constant(self.mesh, _SCALAR(1.0))
        return self.comm.allreduce(
            np.real(fem.assemble_scalar(fem.form(one * self._dx(name)))), op=MPI.SUM)

    def attach_field_store(self, store):
        self._store = store
        store.bind(self)
        return store


