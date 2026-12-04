"""The pipe tree with every pipe model: the legacy straight engine and the
segmented engine at each dynamic level.  Each must solve, conserve mass at
the source, and agree with the others (static exactly with straight; the
transient levels, started from the steady state, within the discretisation
difference of their staggered momentum).  Acoustic pipes meet at junctions
with volume (`Splitter(V=...)`): inertial branches cannot meet at a node
without one."""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

from hydrogen import CoolPropMedium
from tutorials.pipe_tree import (DYNAMIC_MODES, TreeSystem, _bernoulli_warm_start,
                                 leaf_outlet_flows, seed_flows)


def _run(mode, N=1, M=3):
    s = TreeSystem(CoolPropMedium("Air", disable_warnings=True), N=N, K=2, M=M,
                   dynamic=mode)
    with contextlib.redirect_stdout(io.StringIO()):
        s.instantiate(aditional_modules=s.medium.modules, max_remove_trival_passes=4)
        seed_flows(s, _bernoulli_warm_start(s))
        if mode == "straight":
            s.initialise(relaxation=0.5, max_iter=400)
        else:
            s.initialise(line_search=True, max_iter=400, steady=True)
        for _ in range(3):
            s.solve_dae_step(0.05, raise_on_no_convergence=True)
            s.next_step()
    return s


_cache = {}


def _leaves(mode):
    if mode not in _cache:
        s = _run(mode)
        names = list(s.record["vars_names"])
        state = np.asarray(s.record["state"][-1])
        src = float(state[next(i for i, n in enumerate(names) if n.endswith(".source.m_dot_out"))])
        _cache[mode] = (np.asarray(leaf_outlet_flows(s)), src)
    return _cache[mode]


@pytest.mark.parametrize("mode", DYNAMIC_MODES)
def test_every_pipe_model_solves_and_conserves_mass(mode):
    leaves, src = _leaves(mode)
    assert np.all(np.isfinite(leaves)) and np.all(leaves < 0)       # flow leaves the tree
    assert leaves.max() - leaves.min() <= 1e-9 * abs(leaves).max()  # symmetric tree
    assert abs(leaves.sum()) == pytest.approx(abs(src), rel=1e-6)   # source = sum of leaves


def test_segmented_static_matches_straight_engine():
    a, _ = _leaves("straight")
    b, _ = _leaves("static")
    np.testing.assert_allclose(b, a, rtol=1e-6)


@pytest.mark.parametrize("mode", ["advective", "compressible", "acoustic"])
def test_transient_levels_agree_with_static(mode):
    a, _ = _leaves("static")
    b, _ = _leaves(mode)
    np.testing.assert_allclose(b, a, rtol=0.05)


def test_dynamic_levels_reach_the_same_steady_state():
    """From the steady start the three dynamic levels are the same flow
    (acoustic: through junctions with volume -- Splitter(V=...))."""
    ref, _ = _leaves("compressible")
    for mode in ("advective", "acoustic"):
        np.testing.assert_allclose(_leaves(mode)[0], ref, rtol=1e-5)
