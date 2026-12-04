"""Sheets (reusable composites with parameters) and labels / nets in the
system spec (`hydrogen.serialization.sheets`, `.nets`)."""

from __future__ import annotations

import contextlib
import copy
import io
import json

import pytest

from hydrogen.serialization import from_dict, to_dict
from hydrogen.serialization.errors import SystemSpecError

FT = "hydrogen.thermofluid.FixedTemperature"
TC = "hydrogen.thermofluid.ThermalConductor"


def _solve(spec):
    m = from_dict(copy.deepcopy(spec))
    with contextlib.redirect_stdout(io.StringIO()):
        m.instantiate(lambda_cache_dir=False)
        m.initialise(tol=1e-12, max_iter=50)
    return m


def _rod_sheets():
    return {
        "rod": {
            "parameters": {"G0": {"value": 5.0, "unit": "W/K"},
                           "factor": {"value": 1.0},
                           "G": {"value": "G0 * factor"}},          # derived
            "ports": {"a": "cond.heat_a", "b": "cond.heat_b"},
            "components": {"cond": {"type": TC, "params": {"G": "$G"}}},
        },
        "pair": {
            "parameters": {"G0": {"value": 5.0}},
            "ports": {"a": "r1.a", "b": "r2.b"},
            "components": {"r1": {"type": "sheet:rod", "params": {"G0": "$G0"}},
                           "r2": {"type": "sheet:rod", "params": {"G0": "$G0",
                                                                "factor": 2.0}}},
            "connections": [{"from": "r1.b", "to": "r2.a"}],
        },
    }


def _series_spec():
    return {
        "hydrogen_version": "0.1.0", "schema_version": 2,
        "sheets": _rod_sheets(),
        "components": {
            "hot": {"type": FT, "params": {"T_set": 400.0}},
            "cold": {"type": FT, "params": {"T_set": 300.0}},
            "rods": {"type": "sheet:pair", "params": {"G0": 5.0}},
        },
        "connections": [{"from": "hot.heat", "to": "rods.a"},
                        {"from": "rods.b", "to": "cold.heat"}],
    }


def test_nested_sheets_with_derived_parameters():
    """pair = rod(G=5) + rod(G=5*2) in series: Q = 100 K / (1/5 + 1/10)."""
    m = _solve(_series_spec())
    q = m.state_value("rods.r1.cond.Q_dot_a")
    assert q == pytest.approx(100.0 / (1 / 5 + 1 / 10), rel=1e-10)
    assert m["rods"]["r2"]["cond"]["G"].value == pytest.approx(10.0)


def test_sheet_round_trip_keeps_the_sheets():
    spec = _series_spec()
    out = to_dict(from_dict(copy.deepcopy(spec)))
    assert out["sheets"] == spec["sheets"]
    assert out["components"] == spec["components"]
    assert json.loads(json.dumps(out)) == out


def test_three_way_thermal_net_gets_a_kirchhoff_node():
    """hot -c1- (mid) -c2- cold1, (mid) -c3- cold2, all G = 1: T_mid = 1000/3."""
    spec = {
        "hydrogen_version": "0.1.0", "schema_version": 2,
        "components": {
            "hot": {"type": FT, "params": {"T_set": 400.0}},
            "cold1": {"type": FT, "params": {"T_set": 300.0}},
            "cold2": {"type": FT, "params": {"T_set": 300.0}},
            "c1": {"type": TC, "params": {"G": 1.0}},
            "c2": {"type": TC, "params": {"G": 1.0}},
            "c3": {"type": TC, "params": {"G": 1.0}},
        },
        "connections": [{"from": "hot.heat", "to": "c1.heat_a"},
                        {"from": "c2.heat_b", "to": "cold1.heat"},
                        {"from": "c3.heat_b", "to": "cold2.heat"}],
        "nets": [{"label": "mid", "scope": "local",
                  "ports": ["c1.heat_b", "c2.heat_a", "c3.heat_a"]}],
    }
    m = _solve(spec)
    assert "net_mid" in m.components
    assert m.state_value("c1.Q_dot_a") == pytest.approx(200.0 / 3, rel=1e-10)
    assert m.state_value("c2.T_a") == pytest.approx(1000.0 / 3, rel=1e-10)


def test_global_label_across_sheets():
    """A label inside a sheet placement and one at the root join globally."""
    sheets = _rod_sheets()
    sheets["rod"]["nets"] = [{"label": "ground", "scope": "global", "ports": ["cond.heat_b"]}]
    spec = {
        "hydrogen_version": "0.1.0", "schema_version": 2, "sheets": sheets,
        "components": {
            "hot": {"type": FT, "params": {"T_set": 400.0}},
            "cold": {"type": FT, "params": {"T_set": 300.0}},
            "r": {"type": "sheet:rod", "params": {"G0": 4.0}},
        },
        "connections": [{"from": "hot.heat", "to": "r.a"}],
        "nets": [{"label": "ground", "scope": "global", "ports": ["cold.heat"]}],
    }
    m = _solve(spec)
    assert m.state_value("r.cond.Q_dot_a") == pytest.approx(400.0, rel=1e-10)


def test_signal_net_fans_out_from_one_driver():
    spec = {
        "hydrogen_version": "0.1.0", "schema_version": 2,
        "components": {"src": {"type": "hydrogen.control.Constant", "params": {"k": 3.0}},
                       "g1": {"type": "hydrogen.control.Gain", "params": {"k": 2.0}},
                       "g2": {"type": "hydrogen.control.Gain", "params": {"k": 5.0}}},
        "nets": [{"label": "u", "scope": "local", "ports": ["src.y", "g1.u", "g2.u"]}],
    }
    m = _solve(spec)
    assert m.state_value("g1.y") == pytest.approx(6.0)
    assert m.state_value("g2.y") == pytest.approx(15.0)


@pytest.mark.parametrize("mutate,match", [
    (lambda s: s["nets"].__setitem__(0, {"label": "mid", "ports": ["c1.heat_b"]}),
     "only one port"),
    (lambda s: s["nets"][0]["ports"].append("c1.nope"), "has no port 'nope'"),
    (lambda s: s["nets"][0]["ports"].append("src.y"), "different kinds"),
    (lambda s: s["components"].__setitem__("x", {"type": "sheet:missing"}), "unknown sheet"),
])
def test_net_and_sheet_errors_are_clear(mutate, match):
    spec = {
        "hydrogen_version": "0.1.0", "schema_version": 2,
        "components": {"hot": {"type": FT, "params": {"T_set": 400.0}},
                       "c1": {"type": TC, "params": {"G": 1.0}},
                       "c2": {"type": TC, "params": {"G": 1.0}},
                       "src": {"type": "hydrogen.control.Constant", "params": {"k": 1.0}}},
        "nets": [{"label": "mid", "scope": "local", "ports": ["c1.heat_b", "c2.heat_a"]}],
    }
    mutate(spec)
    with pytest.raises(SystemSpecError, match=match):
        from_dict(spec)


def test_sheet_parameter_errors():
    spec = _series_spec()
    spec["sheets"]["rod"]["parameters"]["G"] = {"value": "G0 * nope"}
    with pytest.raises(SystemSpecError, match="unknown name"):
        from_dict(copy.deepcopy(spec))
    spec = _series_spec()
    spec["sheets"]["rod"]["parameters"]["a1"] = {"value": "a2"}
    spec["sheets"]["rod"]["parameters"]["a2"] = {"value": "a1"}
    with pytest.raises(SystemSpecError, match="circular"):
        from_dict(copy.deepcopy(spec))
    spec = _series_spec()
    spec["components"]["rods"]["params"]["bogus"] = 1.0
    with pytest.raises(SystemSpecError, match="no parameter 'bogus'"):
        from_dict(copy.deepcopy(spec))


def test_fluid_net_of_three_ports_suggests_a_junction():
    from hydrogen.serialization.nets import resolve_nets

    class P:
        kind = "fluid_phm"
        flow_channels = ("m_dot",)
        channels = {}
        allow_fanout = False
        _adopt_kind = False

    class C:
        def __init__(self):
            self.ports = {"a": P()}

    class Root:
        components = {"x": C(), "y": C(), "z": C()}
    with pytest.raises(SystemSpecError, match="junction"):
        resolve_nets(Root(), [{"label": "f", "ports": ["x.a", "y.a", "z.a"]}])
