# MPI for 1-D models: what was built, what it gave, why it was removed

From 2026-12-05 to 2026-12-11 hydrogen could split the Newton step of a pure
1-D model (no FEM block) over MPI ranks. It was removed on 2026-12-11: on a
workstation one process with threads is as fast or faster, uses a fraction
of the memory, and is one code path instead of two. MPI stays for FEM
models, whose monolithic coupler distributes the field and the 1-D rows
itself (`hydrogen/fem/monolithic.py`).

The last version with the split is commit **274f87d** (`hydrogen/distributed.py`,
`hydrogen/runtime.py`, `Model.distribute`, `benchmarks/bench_distributed_1d.py`,
`benchmarks/scaling_distributed_1d.py`, `tests/test_distributed_1d.py`, and
the full design notes in `docs/distributed_1d.md` there). Start from it if
the split is ever needed again; read this page first.

## What was built

* **Partition.** Rows and unknowns paired by a maximum matching; connected
  components whole to the least-loaded rank; a long pipe cut by METIS on the
  symbolic Jacobian graph, each row weighted by its measured evaluation cost
  (a property row costs ~100x a balance row).
* **Owner computes.** Inside a step each rank kept only its own unknowns
  plus a halo (4-10 values per rank on the front). Norms, step bounding, line
  search and the step controller's error were scalar reductions; one
  `Allgatherv` of the state per accepted step.
* **Linear solve**, two options:
  * Schur substructuring: each rank factored its interior block, rank 0
    gathered and factored the dense interface complement S (tens to a few
    hundred unknowns), then iterative refinement to match the serial direct
    solve (~1e-14). Singular or near-singular interior pieces (any cut can
    make one) were detected by inverse iteration and their null-mode unknown
    moved onto the interface.
  * Rank-0 LU: the rows' Jacobian entries gathered to rank 0, which used
    the serial sparse LU and broadcast the step. The simple reference.
* **Lean ranks.** Rank 0 instantiated alone and sent a numeric image
  (plan + generated source); the other ranks ran a `ModelRuntime` with no
  component tree and no SymPy, holding only their own rows' plan.
  `quiet_bcast` (an `Ibarrier` polled with a growing sleep) stopped the
  waiting ranks from spinning a core each.
* Collective table growth, Jacobian reuse, live parameter changes by slot,
  a UI setting for the split mode.

## What it gave

Water temperature front (tabulated water, numba, TR-BDF2, 150 s), run time
only, one thread per rank.

Cluster (40 cores, at most 30 ranks), before the serial speed-ups of
2026-12-10:

| unknowns | 1 rank | 8 ranks | 16 ranks | 30 ranks |
|---|---|---|---|---|
| 72k | 34.6 s | 11.7 s | 8.4 s | 8.3 s |
| 288k | 147.3 s | 42.2 s | 28.0 s | 23.3 s (6.3x) |

Memory, 288k on 30 ranks: 12.9 GB with lean ranks instead of ~90 GB with a
full model per rank. Instantiate on 30 ranks: 117 s instead of 696 s.

Laptop (6 physical cores), after the fused kernels and the LU refactorisation
had made serial 2.7x faster:

| case | serial, 1 thread | serial, 6 threads | Schur, 4 ranks | rank-0 LU, 4 ranks |
|---|---|---|---|---|
| 72k, run | 8.0 s | 7.1 s | 6.8 s | 6.5 s |
| 180k, 20 s of model time | 22.3 s | 17.5 s | 25.1 s | 18.2 s |
| 180k, 150 s through the UI's session path | 38.8 s | **27.4 s** | 48.2 s | 34.2 s |

## Why it was removed

1. **Threads won on the machine the UI runs on.** The UI case above is
   the decisive one: 6 threads in one process beat every split, with one
   copy of the model instead of four.
2. **Memory per rank.** Even a lean rank kept a fixed ~300-450 MB
   (CoolProp, SciPy, numba code, media); four ranks cost about 1.5 GB more
   than one threaded process.
3. **A second numeric path drifted.** The split had its own factorisation,
   probe and Schur code. When serial moved to the pivot-reusing LU and the
   fused probe (commit 6ae23c1) the split did not, and every rank count
   became slower than serial (72k: serial 8.2 s, 2 / 4 ranks 13.1 / 10.0 s).
   Nobody noticed for two commits.
4. **The checks could not see it.** The tests compared results only; the
   benchmark suite ran the distributed benchmark serially; its `t_solve`
   counter excluded the factorisation; `compare.py` tracked no MPI metric.
5. **Long pipes are hard for Schur.** At 180k unknowns the front refreshes
   the Jacobian every ~5 iterations; each refresh assembled S with one
   multi-column solve per interface row, and about half the solves needed a
   refinement sweep because cut pieces of a pipe are nearly singular on
   their own (14 positions moved onto the interface). Loosening the
   refinement tolerance barely helped.
6. **Rank 0 serialises the rest.** Recording, streaming to the UI, events
   and the dense interface solve all ran on rank 0 while the others waited.

## If it is needed again

It pays only beyond one node (models too large for one machine's memory or
cores) -- check that first with the threaded serial path at full core count.

* **One numeric path.** Distribute the data, not the algorithm: the serial
  Newton loop, the same factorisation object and the same probe, with a
  parallel back end behind one interface. Prefer an existing distributed
  direct solver (PETSc with MUMPS or SuperLU_DIST, both in the pixi
  environment and already used by the FEM coupler) over hand-written Schur
  substructuring with its own conditioning problems.
* **A scaling benchmark from day one**, in `pytest -m benchmarks`, that fails
  when no split beats serial (274f87d's `scaling_distributed_1d.py` caught the
  regression above in one run). Timing counters must include the
  factorisation; compare against serial *with* threads.
* **Memory per rank measured** with PSS (`hydrogen.memstat`), not RSS.
* **Keep what generalised.** The rank-0 instantiate broadcast, the sleeping
  broadcast wait (`hydrogen.service.host.quiet_bcast`), owner-computes with
  scalar reductions, and METIS cuts weighted by measured row cost all worked
  and are the right starting points.
* **Combine with threads**, don't replace them: a few ranks per node, threads
  inside each.
