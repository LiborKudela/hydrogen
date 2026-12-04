"""Long pipes on a fast valve-opening transient.

System: a 10 bar pressure source opens into a 10 m pipe and a tank through a
compressible valve whose opening ramps over 1 s.  A quasi-steady ("static")
pipe used to fail at the end of the ramp: the Newton update drove a fluid
property of the pipe out of its physical range.  With the `min=0` bounds on
fluid properties (`Variable(min=)`) it now finishes, and its tank pressure
stays within ~1 % of the compressible pipe's.  The system is a frozen copy
(`tests/data/static_long_pipe_valve_ramp.json`, the `saved_system_2`
tutorial as of commit af4f041) so tutorial edits cannot change what this
test checks.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import hydrogen as hd
from hydrogen.serialization.registry import upgrade_legacy_type

_PROJECT = Path(__file__).resolve().parent / "data" / "static_long_pipe_valve_ramp.json"
_SIM = json.loads(_PROJECT.read_text())["sim_options"]


def _system(*, L: float, dynamic: str) -> str:
    data = json.loads(_PROJECT.read_text())
    components, media = {}, data.get("media") or {}
    for nd in data["canvas"]["nodes"]:
        # the project was saved with the retired CompressibleValve type: load
        # it the way the UI canvas does (rewritten to ThrottleValve)
        ntype, nparams = upgrade_legacy_type(nd["type"], nd.get("params"))
        nd = {**nd, "type": ntype, "params": nparams}
        spec = hd.component_spec(nd["type"])
        tmpl = dict(spec["template"])
        params = copy.deepcopy(nd.get("params") or tmpl.get("params") or {})
        if nd["comp_id"] == "pipe_2":
            params["L"] = L
            params["dynamic"] = dynamic
        tmpl["params"] = params
        if spec["needs_medium"]:
            key = nd.get("medium") or "Hydrogen"
            tmpl["medium"] = key
            media.setdefault(key, media[key])
        components[nd["comp_id"]] = tmpl
    return json.dumps({
        "hydrogen_version": hd.__version__,
        "schema_version": 1,
        "media": media,
        "components": components,
        "connections": data["canvas"]["connections"],
    })


def _run(spec_text: str) -> dict:
    inst, init, sim = _SIM["instantiate"], _SIM["initialise"], _SIM["simulate"]
    service = hd.start_host(workers=1)
    try:
        sysp = service.load_json(spec_text)
        sysp.instantiate(**inst)
        sysp.initialise(**init)
        sysp.run(
            stop_time=5.0, stream=False,
            strategy={"name": sim["strategy"], "tol_local": sim["tol_local"],
                      "atol": sim["atol"]},
            dt_start=sim["dt_start"], dt_min=sim["dt_min"],
            dt_max=sim["dt_max"], grow=sim["grow"], shrink=sim["shrink"],
            max_retries=sim["max_retries"], tol=sim["tol"],
            max_iter=sim["max_iter"], line_search=sim["line_search"],
        )
        return sysp.status()
    finally:
        service.shutdown()


def test_static_long_pipe_survives_valve_ramp():
    st = _run(_system(L=10.0, dynamic="static"))
    assert st["phase"] == "finished"
    assert st["t"] == pytest.approx(5.0, rel=1e-3)


def test_static_and_compressible_tank_pressure_agree():
    import contextlib
    import io
    import warnings

    import numpy as np

    from hydrogen.service.host import _gather_modules
    inst, init, sim = _SIM["instantiate"], _SIM["initialise"], _SIM["simulate"]
    t = np.linspace(0.0, 5.0, 11)
    p = {}
    for dyn in ("static", "compressible"):
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = hd.from_dict(json.loads(_system(L=10.0, dynamic=dyn)))
            m.instantiate(aditional_modules=_gather_modules(m), **inst)
            m.initialise(**init)
            s = m.run(stop_time=5.0, strategy={"name": sim["strategy"],
                      "tol_local": sim["tol_local"], "atol": sim["atol"]},
                      dt_start=sim["dt_start"], dt_min=sim["dt_min"],
                      dt_max=sim["dt_max"], grow=sim["grow"], shrink=sim["shrink"],
                      max_retries=sim["max_retries"], tol=sim["tol"],
                      max_iter=sim["max_iter"], line_search=sim["line_search"],
                      raise_on_no_convergence=False)
        assert s["stop_reason"] == "stop_time", (dyn, s)
        name = next(n for n in m.record["vars_names"] if n.endswith("tank_3.gas.p"))
        p[dyn] = m.interp_series(name, t)
    assert p["static"][-1] > 1.3e5
    np.testing.assert_allclose(p["static"], p["compressible"], rtol=0.02)


def test_compressible_long_pipe_survives_valve_ramp():
    st = _run(_system(L=10.0, dynamic="compressible"))
    assert st["phase"] == "finished"
    assert st["t"] == pytest.approx(5.0, rel=1e-3)
