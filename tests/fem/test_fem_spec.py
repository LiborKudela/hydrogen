"""FEM blocks from a spec (`hydrogen.fem.spec.SpecFEM`): the same physics as
the hand-written test models, built from plain data, gives the same results;
invalid specs are rejected with every problem and its path."""

from __future__ import annotations

import json

import numpy as np
import pytest

from hydrogen import Model
from hydrogen.components.control.control_components import Constant
from hydrogen.components.thermofluid.walls import FixedTemperature
from hydrogen.expr import ExprError, evaluate
from hydrogen.fem.options import OPTIONS, schema
from hydrogen.fem.spec import FEMSpecError, SpecFEM, validate_fem_spec

from .models import AREA, CP, K, L, LX, LY, RHO, T0, T_COLD, T_HOT, U, W, HeaterRig, SlabPlant

SLAB = {
    "domain": {
        "mesh": {"kind": "box", "p0": [0, 0, 0], "p1": [L, 0.1, 0.1], "n": [20, 1, 1]},
        "surfaces": {"hot": "isclose(x[0], 0.0)", "cold": f"isclose(x[0], {L})"},
    },
    "parameters": {"T_hot": {"value": T_HOT, "unit": "K"}},
    "materials": {"all": {"k": K, "rho": RHO, "cp": CP}},
    "fields": {"T": {"element": ["Lagrange", 1], "initial": T0}},
    "residual": [
        {"name": "storage", "expr": "m.rho * m.cp * D(f.T) * v.T * dx()"},
        {"name": "conduction", "expr": "m.k * inner(grad(f.T), grad(v.T)) * dx()"},
    ],
    "dirichlet": [{"field": "T", "surface": "hot", "value": "p.T_hot"}],
    "interfaces": {"cold_side": {"kind": "bundle", "surface": "cold", "T_init": T0}},
    "outputs": {
        "T_probe": {"probe": "f.T", "at": [0.37, 0.05, 0.05]},
        "T_cold_avg": f"(f.T / {AREA}) * ds('cold')",
    },
}

_WIRE = f"abs(x[1] - {LY / 2}) <= {W / 2} + 1e-12"
HEATER = {
    "domain": {
        "mesh": {"kind": "box", "p0": [0, 0], "p1": [LX, LY], "n": [20, 10],
                 "cell": "triangle"},
        "regions": {"wire": _WIRE, "sand": f"not ({_WIRE})"},
        "surfaces": {"wire_a": f"isclose(x[0], 0) and {_WIRE}",
                     "wire_b": f"isclose(x[0], {LX}) and {_WIRE}"},
    },
    "inputs": {"U": {"value": 0.0, "unit": "V"}},
    "materials": {
        "sand": {"rho": 1600.0, "k": "0.3 + 1e-3*(T - 300.0)",
                 "cp": "800.0 + 0.5*(T - 300.0)"},
        "wire": {"rho": 8900.0, "k": 390.0, "cp": "385.0 + 0.1*(T - 300.0)",
                 "sigma": "5.8e7 / (1 + 3.9e-3*(T - 300.0))"},
    },
    "fields": {"T": {"initial": 300.0}, "phi": {"dynamic": False, "region": "wire"}},
    "residual": [
        {"name": "storage", "expr": "m.rho * D(m.H(f.T)) * v.T * dx()"},
        {"name": "conduction", "expr": "m.k(f.T) * inner(grad(f.T), grad(v.T)) * dx()"},
        {"name": "current", "expr": "m.sigma(f.T) * inner(grad(f.phi), grad(v.phi)) * dx('wire')"},
        {"name": "joule", "expr": "-m.sigma(f.T) * inner(grad(f.phi), grad(f.phi)) * v.T * dx('wire')"},
    ],
    "dirichlet": [{"field": "phi", "surface": "wire_a", "value": "p.U"},
                  {"field": "phi", "surface": "wire_b", "value": 0.0}],
    "outputs": {
        "I": "-m.sigma(f.T) * inner(grad(f.phi), n) * ds('wire_b')",
        "P": "m.sigma(f.T) * inner(grad(f.phi), grad(f.phi)) * dx('wire')",
        "E": "m.rho * m.H(f.T) * dx()",
    },
}


class SpecSlabPlant(Model):
    def declare_components(self):
        self.add_component("slab", SpecFEM(json.loads(json.dumps(SLAB))))
        self.add_component("sink", FixedTemperature(T_set=T_COLD))

    def declare_equations(self):
        self.connect(self["slab"].ports["cold_side_0"], self["sink"].ports["heat"])
        return []


class SpecHeaterRig(Model):
    def declare_components(self):
        self.add_component("src", Constant(k=U))
        self.add_component("heater", SpecFEM(HEATER))

    def declare_equations(self):
        self.connect(self["src"].ports["y"], self["heater"].ports["U"])
        return []


def _run(m, dt, n):
    m.instantiate(lambda_cache_dir=False)
    m.initialise()
    for _ in range(n):
        m.solve_dae_step(dt)
        m.next_step()
    return m


def test_slab_from_spec_matches_python_model():
    ref = _run(SlabPlant(), 50.0, 6)
    new = _run(SpecSlabPlant(), 50.0, 6)
    for name in ("slab.cold_side_Q_0", "slab.T_probe", "slab.T_cold_avg"):
        a = np.asarray(ref.series(f"SlabPlant.{name}"))
        b = np.asarray(new.series(f"SpecSlabPlant.{name}"))
        np.testing.assert_allclose(b, a, rtol=1e-11, atol=1e-9)


def test_joule_heater_from_spec_matches_python_model():
    """Two fields (phi only on the wire submesh), T-dependent k / cp / sigma,
    auto-derived enthalpy, an input driving a Dirichlet BC, three outputs."""
    ref = _run(HeaterRig(), 5.0, 6)
    new = _run(SpecHeaterRig(), 5.0, 6)
    for name in ("I", "P", "E"):
        a = np.asarray(ref.series(f"HeaterRig.heater.{name}"))
        b = np.asarray(new.series(f"SpecHeaterRig.heater.{name}"))
        np.testing.assert_allclose(b, a, rtol=1e-10)


def test_spec_round_trip():
    m = SpecFEM(SLAB)
    assert m.to_spec() == SLAB
    assert json.loads(json.dumps(m.to_spec())) == SLAB


def test_validation_reports_every_problem_with_its_path():
    bad = json.loads(json.dumps(SLAB))
    bad["options"] = {"linear_solver": "fast", "nonsense": 1}
    bad["dirichlet"].append({"field": "Q", "surface": "nowhere", "value": 1.0})
    bad["residual"].append({"name": "evil", "expr": "__import__('os')"})
    bad["residual"].append({"name": "lam", "expr": "(lambda: 1)()"})
    bad["fields"]["T"]["colour"] = "red"
    errs = validate_fem_spec(bad)
    joined = "\n".join(errs)
    for frag in ("options.linear_solver", "options.nonsense", "dirichlet[1].field",
                 "dirichlet[1].surface", "residual[2].expr", "residual[3].expr",
                 "fields.T.colour"):
        assert frag in joined, (frag, joined)
    with pytest.raises(FEMSpecError):
        SpecFEM(bad)


def test_unknown_name_in_material_law_is_reported():
    bad = json.loads(json.dumps(HEATER))
    bad["materials"]["sand"]["k"] = "0.3 + k1*T"
    m = SpecFEM(bad)
    with pytest.raises(FEMSpecError, match="k1"):
        m._ext_build()


def test_expressions_are_restricted():
    env = {"x": 2.0, "f": lambda v: v}
    assert evaluate("x**2 + 1", env) == 5.0
    for text in ("__import__('os')", "x.__class__", "(lambda: 1)()", "[i for i in x]",
                 "x if x else 1", "f(*[1])"):
        with pytest.raises(ExprError):
            evaluate(text, env)


def test_option_catalogue_is_complete():
    import inspect

    from hydrogen.fem import FEMModel
    args = [p for p in inspect.signature(FEMModel.__init__).parameters
            if p not in ("self", "comm")]
    assert sorted(args) == sorted(OPTIONS)
    sch = schema()
    assert all(sch[k]["doc"] for k in sch)


def test_system_spec_with_fem_block_round_trips_and_runs():
    """A whole system (FEM slab + 1-D sink, wired) saved with `to_dict`,
    through JSON, loaded with `from_dict`: same results as the original."""
    import hydrogen as hd
    ref = _run(SpecSlabPlant(), 50.0, 4)
    sys_spec = hd.to_dict(SpecSlabPlant())
    assert sys_spec["components"]["slab"] == {"type": "FEM", "fem": SLAB}
    loaded = hd.from_dict(json.loads(json.dumps(sys_spec)))
    new = _run(loaded, 50.0, 4)
    a = np.asarray(ref.series("SpecSlabPlant.slab.cold_side_Q_0"))
    root = type(loaded).__name__
    b = np.asarray(new.series(f"{root}.slab.cold_side_Q_0"))
    np.testing.assert_allclose(b, a, rtol=1e-11)


def test_system_spec_reports_fem_errors_with_paths():
    import hydrogen as hd
    sys_spec = hd.to_dict(SpecSlabPlant())
    sys_spec["components"]["slab"]["fem"]["dirichlet"][0]["field"] = "Tx"
    with pytest.raises(Exception, match=r"slab\.fem\.dirichlet\[0\]\.field"):
        hd.from_dict(sys_spec)


def test_builder_produces_the_same_spec():
    from hydrogen.fem.builder import FEMBuilder
    b = (FEMBuilder()
         .box((0, 0, 0), (L, 0.1, 0.1), (20, 1, 1))
         .surface("hot", "isclose(x[0], 0.0)").surface("cold", f"isclose(x[0], {L})")
         .parameter("T_hot", T_HOT, "K")
         .material("all", k=K, rho=RHO, cp=CP)
         .field("T", initial=T0)
         .term("storage", "m.rho * m.cp * D(f.T) * v.T * dx()")
         .term("conduction", "m.k * inner(grad(f.T), grad(v.T)) * dx()")
         .dirichlet("T", "hot", "p.T_hot")
         .bundle("cold_side", "cold", T_init=T0)
         .output("T_probe", probe="f.T", at=(0.37, 0.05, 0.05))
         .output("T_cold_avg", f"(f.T / {AREA}) * ds('cold')"))
    assert b.validate() == []
    assert b.spec() == SLAB


def test_material_plugin():
    from hydrogen.fem import Material
    from hydrogen.plugins import register

    class TestSteel(Material):
        rho = RHO
        cp = CP

        def __init__(self, k=K):
            self.k = k
    register("tests.TestSteel", TestSteel, "material")
    spec = json.loads(json.dumps(SLAB))
    spec["materials"]["all"] = {"plugin": "tests.TestSteel", "params": {"k": K}}
    ref = _run(SpecSlabPlant(), 50.0, 3)

    class P(SpecSlabPlant):
        def declare_components(self):
            self.add_component("slab", SpecFEM(spec))
            self.add_component("sink", FixedTemperature(T_set=T_COLD))
    new = _run(P(), 50.0, 3)
    np.testing.assert_allclose(np.asarray(new.series("P.slab.cold_side_Q_0")),
                               np.asarray(ref.series("SpecSlabPlant.slab.cold_side_Q_0")),
                               rtol=1e-11)
