"""FEM tests need dolfinx (the pixi environment); skip cleanly elsewhere."""
import os

import pytest

pytest.importorskip("dolfinx", reason="hydrogen.fem needs dolfinx (run `pixi run test-fem`)")
os.environ.setdefault("OMP_NUM_THREADS", "1")
