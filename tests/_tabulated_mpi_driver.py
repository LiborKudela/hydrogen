"""MPI driver for `test_tabulated_extend.test_mpi_ranks_grow_identical_tables`
(run under ``mpirun -n 2``): each rank probes a different (p, h) box, the
growth is collective, and every rank prints its table rectangle and a few
values as one ``JSON`` line."""

import json

import numpy as np
from mpi4py import MPI

from hydrogen.medium import CoolPropMedium
from hydrogen.tabulated import TabulatedMedium

comm = MPI.COMM_WORLD
src = CoolPropMedium("CO2", backend="HEOS", disable_warnings=True)


def h(p, T):
    return float(src.eval_h_pT(p, T))


tab = TabulatedMedium(src, (0.5e5, 2e5), (h(2e5, 260), h(0.5e5, 330)),
                      n_p=41, n_h=41, tile_n=20, extend=True, comm=comm)
# rank 0 reaches high pressure, rank 1 high temperature
p, T = (5e5, 300.0) if comm.rank == 0 else (1e5, 400.0)
tab.begin_probe()
tab.eval_rho_ph(np.array([p]), np.array([h(p, T)]))
grew = tab.grow_to(tab.end_probe())
pts = [(5e5, h(5e5, 300.0)), (1e5, h(1e5, 400.0)), (1.3e5, h(1.3e5, 300.0))]
vals = [repr(float(tab.eval_rho_ph(pp, hh))) for pp, hh in pts]
print("JSON" + json.dumps({"rank": comm.rank, "rect": list(tab._rect),
                           "vals": vals, "grew": grew}), flush=True)
