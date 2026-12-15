"""Reading single recorded variables (`Model.record_columns`): the same
numbers as the full rows, at the cost of the variables asked for."""
import json
import tracemalloc
from pathlib import Path

import numpy as np

from hydrogen.serialization import from_dict
from hydrogen.service.host import _gather_modules

SPEC = Path(__file__).parent / "data" / "water_front_system.json"


def test_columns_match_full_rows_and_stay_cheap():
    d = json.loads(SPEC.read_text())
    for c in d["spec"]["components"].values():
        if "n_segments" in c.get("params", {}):
            c["params"]["n_segments"] = 40
    opts = d["sim_options"]
    m = from_dict(d["spec"])
    m.instantiate(aditional_modules=_gather_modules(m), **opts["instantiate"])
    m.initialise(**opts["initialise"])
    for _ in range(4):
        m.solve_dae_step(0.05)
        m.next_step()
    n = len(m.record["vars_names"])
    every = m.record_columns(range(n))
    few = [3, n - 1, 0, n // 2, 3]                  # any order, repeats
    np.testing.assert_array_equal(m.record_columns(few), every[:, few])
    np.testing.assert_array_equal(m.record_columns(few, [4, 1]), every[[4, 1]][:, few])
    assert m.record_columns([], [0, 1]).shape == (2, 0)

    # a long history: one trace must not copy the whole state per step
    st = m.record["state"]
    for _ in range(2000):
        st.append_slots(st._data[-1])
    tracemalloc.start()
    trace = m.record_columns([n // 2])
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert trace.shape == (len(st), 1)
    assert peak < 0.1 * 256 * m.values.size * 8     # a 256-step block of states

    rows = np.array([st[i] for i in range(5)])      # full rows, built last
    np.testing.assert_array_equal(every, rows)
