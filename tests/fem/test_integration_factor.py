"""`FEMModel.declare_integration_factor`: one factor in every integral."""
import math

import numpy as np
import pytest
import ufl

import hydrogen as hd
from hydrogen.fem import (Average, FEMMesh, FEMModel, Field, LocalFlux, Input, Material,
                          SpecFEM, UniformFlux)
from tests.fem.models import FixedTemperature

K, R1, R2, H = 2.0, 0.05, 0.15, 0.4
T_HOT, T_COLD = 400.0, 300.0
LN = math.log(R2 / R1)
#: shape -> (dimension of the mesh, factor, heat flow through it, volume)
SHAPES = {
    "cylinder 1-D": (1, lambda x: 2 * math.pi * x[0] * H,
                     2 * math.pi * K * H * (T_HOT - T_COLD) / LN, math.pi * (R2**2 - R1**2) * H),
    "cylinder 2-D": (2, lambda x: 2 * ufl.pi * x[0],
                     2 * math.pi * K * H * (T_HOT - T_COLD) / LN, math.pi * (R2**2 - R1**2) * H),
    "sphere": (1, lambda x: 4 * math.pi * x[0] ** 2,
               4 * math.pi * K * (T_HOT - T_COLD) / (1 / R1 - 1 / R2),
               4 / 3 * math.pi * (R2**3 - R1**3)),
    "plate": (1, lambda x: 0.7, 0.7 * K * (T_HOT - T_COLD) / (R2 - R1), 0.7 * (R2 - R1)),
}


class Wall(FEMModel):
    """Heat conduction between r = R1 and r = R2; the equations know nothing of
    the shape."""
    shape = "plate"
    interface = "bundle"
    cv = None                               # cp(T): then transient, with a source
    element = ("Lagrange", 1)

    def __init__(self, **attrs):
        for k, v in attrs.items():
            setattr(self, k, v)
        super().__init__()

    def declare_mesh(self, comm):
        if SHAPES[self.shape][0] == 1:
            fm = FEMMesh.interval(comm, R1, R2, 200)
        else:
            fm = FEMMesh.box(comm, (R1, 0), (R2, H), (100, 3), cell="triangle")
        fm.tag_surface("inner", lambda x: np.isclose(x[0], R1))
        fm.tag_surface("outer", lambda x: np.isclose(x[0], R2))
        return fm

    def declare_integration_factor(self, x):
        return SHAPES[self.shape][1](x)

    def declare_fields(self):
        return {"T": Field(self.element, dynamic=self.cv is not None, initial=T_COLD)}

    def declare_materials(self):
        return {"all": Material(k=K, rho=1000.0, cp=self.cv or 500.0)}

    def declare_components(self):
        if self.interface == "bundle":
            self.add_interface_bundle("wall", "outer", T_init=T_COLD)
        elif self.interface == "uniform":
            self.add_interface("wall", "outer", channels={
                "T": Average("T"), "Q_dot": UniformFlux("T")}, initial={"T": T_COLD})
        elif self.interface == "film":
            self.add_interface("wall", "outer", channels={
                "T": Input(), "Q_dot": LocalFlux("T", lambda f, port: 1e7 * (port.T - f.T))},
                initial={"T": T_COLD})

    def declare_residual(self, f, v, m, D, dx):
        T = f.T
        if self.cv is not None:
            return ((m.rho * D(m.H(T)) * v.T + m.k * ufl.inner(ufl.grad(T), ufl.grad(v.T))) * dx
                    - 1e5 * v.T * dx
                    + self.robin(T, v.T, h=50.0, T_inf=280.0, on="outer"))
        if self.element[0] == "DG":
            return (self.two_point_flux(K, T, v.T)
                    + self.weak_dirichlet(T, v.T, T_HOT, "inner", k=K)
                    + self.weak_dirichlet(T, v.T, T_COLD, "outer", k=K))
        return m.k * ufl.inner(ufl.grad(T), ufl.grad(v.T)) * dx()

    def declare_dirichlet(self):
        return [] if self.cv is not None or self.element[0] == "DG" else [("T", "inner", T_HOT)]

    def declare_outputs(self, f, m, dx, ds):
        return {"mean": f.T / self.region_volume("all") * dx,
                "E": m.rho * m.H(f.T) * dx, "loss": 50.0 * (f.T - 280.0) * ds("outer"),
                "in_": K * (T_HOT - f.T) * ds("inner")}


class Plant(hd.Model):
    def __init__(self, **attrs):
        self.attrs = attrs
        super().__init__()

    def declare_components(self):
        self.add_component("wall", Wall(**self.attrs))
        if self.attrs.get("interface", "bundle"):
            self.add_component("sink", FixedTemperature(T_set=T_COLD))

    def declare_equations(self):
        if "sink" in self.components:
            self.connect(self["wall"].ports["wall_0"], self["sink"].ports["heat"])
        return []


def _solved(**attrs):
    m = Plant(**attrs)
    m.instantiate(lambda_cache_dir=False)
    m.initialise()
    return m


@pytest.mark.parametrize("interface", ["bundle", "uniform", "film"])
@pytest.mark.parametrize("shape", SHAPES)
def test_heat_flow_through_round_walls(shape, interface):
    """The flow at the port, the volume and the mean are those of the real body."""
    _dim, _factor, flow, volume = SHAPES[shape]
    m = _solved(shape=shape, interface=interface)
    assert m["wall"].region_volume("all") == pytest.approx(volume, rel=1e-9)
    name = {"bundle": "wall_Q_0"}.get(interface, "wall_Q_dot_0")
    assert m.state_value(f"Plant.wall.{name}") == pytest.approx(-flow, rel=2e-4)
    r = np.linspace(R1, R2, 20001)
    w = {"plate": r**0, "sphere": r**2}.get(shape, r)
    T = {"plate": (R2 - r) / (R2 - R1), "sphere": (1 / r - 1 / R2) / (1 / R1 - 1 / R2)}.get(
        shape, np.log(R2 / r) / LN)
    mean = T_COLD + (T_HOT - T_COLD) * np.trapezoid(T * w, r) / np.trapezoid(w, r)
    assert m.state_value("Plant.wall.mean") == pytest.approx(mean, abs=0.01)


@pytest.mark.parametrize("shape", ["cylinder 1-D", "sphere"])
def test_finite_volumes_carry_the_factor_between_cells(shape):
    m = _solved(shape=shape, interface=None, element=("DG", 0))
    flow = SHAPES[shape][2]
    d = (R2 - R1) / 200 / 2                  # from the centre of the first cell to the wall
    assert m.state_value("Plant.wall.in_") / d == pytest.approx(flow, rel=1e-3)


@pytest.mark.parametrize("shape", SHAPES)
def test_energy_balance_of_a_transient(shape):
    """Source, heat loss and stored energy with cp(T), whose history lives at
    quadrature points: they need the factor's degree too."""
    m = _solved(shape=shape, interface=None, cv=lambda T: 400.0 + 0.5 * T)
    volume = SHAPES[shape][3]
    E = [m.state_value("Plant.wall.E")]
    loss = [m.state_value("Plant.wall.loss")]
    for _ in range(10):
        m.solve_dae_step(30.0)
        m.next_step()
        E.append(m.state_value("Plant.wall.E"))
        loss.append(m.state_value("Plant.wall.loss"))
    area = SHAPES[shape][1]((R2,)) * (H if shape == "cylinder 2-D" else 1.0)
    assert loss[0] == pytest.approx(50.0 * float(area) * 20.0, rel=1e-9)
    net = 1e5 * volume * 300.0 - np.trapezoid(loss, dx=30.0)
    assert E[-1] - E[0] == pytest.approx(net, rel=1e-6)


def test_measures_keep_the_factor_however_they_are_used():
    wall = _solved(shape="cylinder 1-D")["wall"]
    from dolfinx import fem
    volume = SHAPES["cylinder 1-D"][3]
    dx, ds = wall._dx, wall._ds

    def total(form):
        return float(np.real(fem.assemble_scalar(fem.form(form))))
    one = fem.Constant(wall.mesh, 1.0)
    for form in (one * dx, one * dx(), one * dx("all"), one * dx(degree=4),
                 one * dx()(metadata={"quadrature_degree": 3}), 1.0 * dx(), np.float64(1.0) * dx()):
        assert total(form) == pytest.approx(volume, rel=1e-9)
    ends = 2 * math.pi * H * (R1 + R2)
    assert total(one * ds(["inner", "outer"])) == pytest.approx(ends, rel=1e-9)
    assert total(one * (ds("inner") + ds("outer"))) == pytest.approx(ends, rel=1e-9)
    assert total(one * ufl.Measure("dx", domain=wall.mesh)) == pytest.approx(R2 - R1, rel=1e-9)


def test_what_would_count_wrongly_is_refused():
    class Raw(Wall):
        def declare_residual(self, f, v, m):
            return m.k * ufl.inner(ufl.grad(f.T), ufl.grad(v.T)) * ufl.dx

    class Twice(Wall):
        def declare_components(self):
            self.add_interface("wall", "outer", axisymmetric=True, channels={
                "T": Average("T"), "Q_dot": UniformFlux("T")}, initial={"T": T_COLD})

    class Negative(Wall):
        def declare_integration_factor(self):
            return -1.0

    class Vector(Wall):
        def declare_integration_factor(self, x):
            return x

    for block, says in ((Raw, "without the model's integration factor"), (Twice, "leave out"),
                        (Negative, "positive"), (Vector, "scalar")):
        with pytest.raises(ValueError, match=says):
            block(shape="cylinder 1-D").instantiate(lambda_cache_dir=False)


def test_factor_in_a_spec():
    spec = {"domain": {"mesh": {"kind": "interval", "x0": R1, "x1": R2, "n": 200},
                       "surfaces": {"inner": f"isclose(x[0], {R1})",
                                    "outer": f"isclose(x[0], {R2})"}},
            "fields": {"T": {"dynamic": False, "initial": 300.0}},
            "integration_factor": f"2*pi*x[0]*{H}",
            "residual": [{"name": "k", "expr": f"{K}*inner(grad(f.T), grad(v.T))*dx()"}],
            "dirichlet": [{"field": "T", "surface": "inner", "value": T_HOT},
                          {"field": "T", "surface": "outer", "value": T_COLD}],
            "outputs": {"vol": "1.0*dx()"}}
    block = SpecFEM(spec)
    assert block.to_spec()["integration_factor"] == spec["integration_factor"]
    block.instantiate(lambda_cache_dir=False)
    assert block.region_volume("all") == pytest.approx(SHAPES["cylinder 1-D"][3], rel=1e-9)
    from hydrogen.fem.spec import validate_fem_spec
    assert validate_fem_spec({**spec, "integration_factor": [1]})
