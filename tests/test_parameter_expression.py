"""ParameterExpression: derived parameters evaluated from other parameters."""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from hydrogen import Model, Parameter, ParameterExpression, Variable


class Scaled(Model):
    """y = k * area, with area = pi * d^2 / 4 a derived parameter and k
    derived from area again (a chain)."""

    def __init__(self, d=0.1):
        self.d = d
        super().__init__()

    def declare_components(self):
        self.add_component("d", Parameter(self.d, "m"))
        self.add_component("area", ParameterExpression(
            lambda: sp.pi * self["d"].symbol ** 2 / 4, "m^2"))
        self.add_component("k", ParameterExpression(lambda: 2 * self["area"].symbol))
        self.add_component("y", Variable(0.0))

    def declare_equations(self):
        y = self["y"].symbol
        return [y ** 3 + y - self["k"].symbol]       # nonlinear: kept as an equation


def _y(k):
    return float(np.real([r for r in np.roots([1, 0, 1, -k]) if abs(r.imag) < 1e-12][0]))


class Two(Model):
    def declare_components(self):
        self.add_component("a", Scaled(0.1))
        self.add_component("b", Scaled(0.3))

    def declare_equations(self):
        return []


def _run(m):
    m.instantiate(lambda_cache_dir=False)
    m.initialise()
    return m


def test_derived_values_and_chain():
    m = _run(Scaled(0.2))
    assert m.state_value("Scaled.y") == pytest.approx(_y(2 * np.pi * 0.04 / 4), rel=1e-10)
    assert m["area"].value == pytest.approx(np.pi * 0.04 / 4, rel=1e-12)


def test_follows_base_parameter_changes():
    m = _run(Scaled(0.2))
    m["d"].set_value(0.4)
    m.solve_dae_step(1.0)
    m.next_step()
    assert m.state_value("Scaled.y") == pytest.approx(_y(2 * np.pi * 0.16 / 4), rel=1e-10)


def test_instances_differing_only_in_derived_values_share_a_template():
    m = Two()
    m.instantiate(lambda_cache_dir=False)
    m.initialise()
    assert m.state_value("Two.a.y") == pytest.approx(_y(2 * np.pi * 0.01 / 4), rel=1e-10)
    assert m.state_value("Two.b.y") == pytest.approx(_y(2 * np.pi * 0.09 / 4), rel=1e-10)
    assert len(m._template_lambdas) == 1


def test_cycle_is_rejected():
    class Cyc(Model):
        def declare_components(self):
            self.add_component("p", ParameterExpression(lambda: self["q"].symbol + 1))
            self.add_component("q", ParameterExpression(lambda: self["p"].symbol + 1))
            self.add_component("y", Variable(0.0))

        def declare_equations(self):
            return [self["y"].symbol - self["p"].symbol]

    with pytest.raises(ValueError, match="cyclic"):
        Cyc().instantiate(lambda_cache_dir=False)
