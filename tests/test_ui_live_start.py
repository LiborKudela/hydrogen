"""A table shows its values within the first steps of a run, however many
variables it has: a running host answers once per step."""
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from hydrogen.ui import plots  # noqa: E402
from hydrogen.ui.live import LiveController  # noqa: E402
from hydrogen.ui.qt import QtWidgets  # noqa: E402
from hydrogen.ui.session import SimulationSession  # noqa: E402

N, STEP = 12, 0.15


def test_all_values_come_with_the_first_steps():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    control = "hydrogen.control."
    spec = {
        "hydrogen_version": "0.1.0", "schema_version": 1,
        "components": {
            "src": {"type": control + "Constant", "params": {"k": 2.0}},
            **{f"lag{i}": {"type": control + "FirstOrder", "params": {"T": 1.0 + i}}
               for i in range(N)}},
        "connections": [{"from": "src.y", "to": f"lag{i}.u"} for i in range(N)]}
    names = [f"_SpecComposite.lag{i}.y" for i in range(N)]
    table = plots.VariableTable()
    table.consume_payload([{"full": n} for n in names])
    total = {"full": "derived:total", "agg": {
        "axis": "instances", "op": "sum", "regex": r"lag\d+\.y$"}}
    table.consume_payload([total])
    session = SimulationSession()
    live = LiveController(session, interval_ms=20)
    shown = [*names, "derived:total", plots.STEP_KEY]
    try:
        session.force_build(spec, {"max_remove_trival_passes": 2}, lambda *a: None)
        live.set_contents([table])
        session.start_run({"n": 1}, {"dt": 0.1, "steps": 100, "delay": STEP,
                                     "strategy": "fixed"}, lambda *a: None)
        live.start()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 20.0 and not all(live.latest(n) for n in shown):
            time.sleep(0.01)
        assert all(live.latest(n) for n in shown)
        rows = len(live.series(names[0])[0])
        assert rows <= 6                   # (one request per name: N + 1 or more)
    finally:
        live.shutdown()
        session.shutdown()
        del app
