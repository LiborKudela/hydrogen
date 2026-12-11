# Distributed 1-D Newton step (`Model.distribute`)

A pure 1-D model (no FEM block) can split its time stepping over MPI ranks:

```python
from mpi4py import MPI
from hydrogen.runtime import instantiate_distributed
m = instantiate_distributed(spec, MPI.COMM_WORLD, **instantiate_options)
m.distribute(MPI.COMM_WORLD)        # solver="schur" (default) | "root"
m.initialise(...)                   # split already (the MPI host's order)
m.run(...)                          # every rank, in lock step
```

`instantiate_distributed` gives the full model on rank 0 only. Rank 0 does
the symbolic work once, and every other rank receives a `ModelRuntime`: the
numeric plan and the generated (and numba) source, with no component tree and
no model symbols. Whatever the time loop would read from the tree comes with
the plan:
* start vectors and per-variable tolerances;
* differential-state indices;
* the `Input` signals (a `Step` is shipped as a copy holding only its plain
  data, checked against the original);
* the derived-parameter source and the event times.

The media are rebuilt from the spec's `media` table. Only rank 0 records.

**Own rows only.** By default (`own_rows=True`) the other ranks do not even
receive the whole-system index arrays (Jacobian pattern, template index
matrices, the serial block plan). `distribute` runs on rank 0: it times the
rows, partitions, and builds every rank's evaluation plan in one pass
(`Model.row_plans`); each rank receives only its part -- its rows' plan, the
value slots they read and their Jacobian entries. The Schur interface is the
union of the cross entries every rank finds in its own rows. Such a rank
must be split before `initialise` and cannot undo the split; with
`own_rows=False` it gets the whole plan (initialise first, or unsplit runs).
The MPI host sends own rows whenever it will split the model
(`distribute_1d`).
A live parameter change goes to the other ranks as (slot, value) pairs
(`ModelRuntime.set_param_slots`).

When a model cannot run without its tree, the other ranks build and
instantiate their own copy instead, with a warning. That happens for:
* FEM blocks;
* a signal that does not ship;
* a medium function the spec's media lack.

`HYDROGEN_LEAN_RANKS=0` keeps a full copy on every rank.
`m.instantiate(..., comm=comm)` on a model already built on every rank is
the middle way: rank 0 instantiates and the other ranks take the same plan
into their tree.

From the UI or the host: *Settings → Simulation host → MPI, N ranks*, with
the *1-D model split* mode (`distribute_1d` instantiate option of the host:
`"auto"` = Schur from 5000 unknowns, `"schur"`, `"root"`, `"off"`).

Benchmark on any saved editor project (its own instantiate / initialise /
simulate settings; `--segments` scales every pipe to N cells of the same
size):

```bash
mpirun -n 4 python -m benchmarks.bench_distributed_1d system_temp_front.json --segments 4000
```

## How the work is split

**Partition.** Rows and unknowns are paired by a maximum matching (a
*position* = a row and its matched unknown). Connected components go whole
to the least-loaded rank; a component too large for one rank (a long pipe, a
tree) is cut by METIS k-way on the graph of the symbolic Jacobian, every row
weighted by its *measured* evaluation cost (a property row costs ~100x a
balance row). METIS minimises the cut, so few unknowns couple the ranks.

**Owner computes.** Inside a time step each rank keeps up to date only

* its own unknowns, and
* a *halo*: the unknowns of other ranks that its rows read (current or
  previous value) and the partner of each own state/derivative pair. On the
  front this is 4–10 values per rank.

Per Newton iteration a rank:

1. evaluates the residual (and Jacobian, when fresh) of its own rows only
   (`Model.make_row_evaluator(..., local=True)`);
2. takes part in the linear solve (below), which yields the step of its own
   unknowns;
3. updates its own unknowns and exchanges the halo with its neighbour ranks
   (point to point, `apply_step`);
4. joins one reduction of a few scalars. Every rank then takes the same
   decision with no full vector:
   * step norm (sum of squares);
   * step bounding (min of the allowed fraction over the own bounded
     variables);
   * line-search residual norm;
   * the step controller's error metric (max over own variables, for every
     strategy).

At each **accepted step** (`next_step`) one `Allgatherv` gives every rank the
whole state. Recording, the host, events and user code therefore see a
complete state at step boundaries.

**Linear solve** (`solver=`):

* `"schur"` (default): Schur-complement substructuring, see below. Every rank
  factors its own interior. Only the interface, meaning the unknowns that
  another rank's rows read (tens to a few hundred), is solved on rank 0.
* `"root"`: the own rows' residual and Jacobian entries are gathered to rank
  0, which factors with the serial sparse LU and broadcasts the step. This is
  the simple reference; the serial factorisation caps its speed-up.

**Jacobian reuse** (`jacobian="adaptive"`) works as in the serial path: the
local interior factors and S are kept while the iteration contracts. Kept
iterations evaluate only the residual of the own rows.

**Extendable property tables**: each rank probes its own rows, and the media
get the communicator, so table growth is collective (same tiles on every
rank).

**Failures** (a property call out of range on one rank, a singular block) are
agreed collectively and raise `ExternalSolveError`, which every rank treats as
non-convergence at this `dt`.

## Schur substructuring

Ordering positions interior-by-rank, with the interface Γ last, gives a
bordered block-diagonal matrix:

    [A_11            A_1Γ]
    [      ...       ... ]
    [           A_PP A_PΓ]
    [A_Γ1  ...  A_ΓP A_ΓΓ]

Every block that rank q needs lies in rows it owns. Each step goes like this:

1. Each rank factors A_qq (equilibrated SuperLU, pivoting).
2. Each rank forms its rows of S = A_ΓΓ − Σ A_Γq A_qq⁻¹ A_qΓ.
3. Rank 0 gathers S (dense, a few hundred unknowns at most), equilibrates and
   factors it, solves for x_Γ and broadcasts it.
4. Every rank back-substitutes its interior.

Two details make the step match the serial direct solve (to ~1e-14):

* **The interface is the column ends only.** A cross-rank entry puts only its
  *unknown* on Γ. A flow referenced by a whole subtree is one interface
  unknown, not one per referencing row.
* **Iterative refinement.** Interior blocks can be far worse conditioned than
  the whole system. After each solve, every rank computes the residual of its
  own rows locally (they read only own positions and the interface, which
  every rank has) and refines with the kept factors, until the scaled
  residual is below 1e-11 of the rhs (at most 3 sweeps).

**Singular interior blocks.** A piece of the network can be singular on
its own while the whole Jacobian is fine. Example: a pipe piece whose
pressure level is set only through an interface unknown, at a
uniform-pressure initial guess (the MPI host distributes at instantiate, so
`initialise` runs split), or some cuts of a pipe at `dt > 0`. Any
partition can produce such a piece, so the guard does not depend on how the
pieces were chosen:

1. After factoring A_qq, each rank estimates its smallest singular value
   (4 sweeps of inverse iteration with the kept LU, on the equilibrated
   block). Below 1e-11, or when SuperLU refuses the block, the piece counts
   as singular. Healthy pieces of the front and the trees were at 1e-9 or
   above; the singular ones at 1e-21. The sweeps use numba forward and
   transposed substitutions on the kept factors: about 2 % of a 4-rank run.
2. The rank names the position where the left and right null vectors are
   both largest. All ranks exchange their choices, move those positions onto
   Γ and factor again (at most 32 rounds; Γ only grows).
3. Only if that fails does the iteration fall back to a rank-0 solve of the
   whole Jacobian (`stats["fallbacks"]`, with a warning).

`stats["interface_moves"]` counts the moved positions. On the small front,
an `initialise` split over 4 ranks moves 10 positions (Γ 31 → 43); normal
stepping of the 72k front moves none.

## Pipe levels for gas networks

`dynamic="advective"` (no mass storage, flow adjusts instantly) is meant for
nearly incompressible media. On a pressure-driven gas network it is
ill-posed: the enthalpy rates grow at +1.2 /s at `dt` = 0.05 s and faster at
smaller steps, until the Jacobian is singular at 0.01 s. Use `compressible`
(or `static`) pipes for gas.

## Scaling

Advected temperature front: `system_temp_front.json`, which is water,
tabulated with numba templates, adaptive TR-BDF2 over 150 s, 113 steps. The
segments are scaled up, and every configuration reaches the same outlet
temperature. Timings are for `run()` only (instantiate excluded), warm
caches, `OMP_NUM_THREADS=1`.

### Local, 6-core laptop (SMT; 8 ranks oversubscribe)

72,008 unknowns (4000 segments), Schur, 2026-12-09 (powersave governor,
balanced profile; consecutive runs vary by about 1 s):

| ranks | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| run | 22.7 s | 18.8 s | 16.7 s | 17.3 s |
| rank 0: evaluation / solve / interface collectives | | 7.8 / 2.7 / 0.2 s | 5.4 / 2.3 / 1.1 s | 3.8 / 2.1 / 2.8 s |
| rank 0: halo / reductions / step sync | | 0.03 / 0.14 / 0.04 s | 0.06 / 0.29 / 0.09 s | 0.11 / 0.61 / 0.20 s |
| instantiate (every rank) | 20.8 s | 22.7 s | 26.4 s | 51.1 s |

Before owner-computes, the same 4-rank run took 21.8 s. Of that, about 9 s
was repeated by every rank on the full vector:
* derived parameters re-evaluated at every solve: 1.3 s;
* full raw-state reconstruction at every recorded step: 2.1 s;
* step bounding: 0.9 s;
* full-length Newton vectors: about 0.7 s;
* the per-iteration gather of the whole step: about 2.7 s.

Each of these is gone or local now. The derived-parameter and recording fixes
also speed up serial runs.

Fused template kernels (`hydrogen.fused`, 2026-12-10) made the evaluation 2-3x
cheaper on every rank. 72k front, laptop, pinned partition for the comparison:

| ranks | 1 | 2 | 4 |
|---|---|---|---|
| run, array templates | 30.3 s | 24.0 s | 16.3 s |
| run, fused kernels | 18.9 s | 17.5 s | 12.5 s |

The final states are bit-identical with and without fusing at each rank count.
The run on 2 ranks now gains little over serial: the evaluation is no longer
the larger part, and the solve and the interface collectives remain.

### After the serial LU refactorisation (2026-12-11)

The fused kernels and the pivot-reusing LU refactorisation (6ae23c1) made
the serial run 2.7x faster, but the distributed solvers kept their own
factorisation code (SciPy SuperLU from scratch on every Jacobian refresh,
SciPy's multi-column solve for the Schur blocks) and their table probe ran
every template through numpy.  From then on every rank count was slower than
one process -- unnoticed, because the tests only compared results and the
benchmark counters left the factorisation out.  72k front, laptop:

| commit | serial | 2 ranks | 4 ranks |
|---|---|---|---|
| 521f814 (before) | 22.9 s | 18.5 s | 13.4 s |
| 6ae23c1 / e014ce0 | 8.2 s | 13.1 s | 10.0 s |
| now, Schur | 8.0 s | 8.0 s | 6.8 s |
| now, rank-0 LU | 8.0 s | 7.2 s | 6.5 s |

Now every path factors through the one `numerics.equilibrated_splu` (pivots
reused while the pattern holds; ``solve_t`` / ``solve_many`` /
``solve_many_t`` for the Schur assembly), the probe split is shared
(`Model._probe_split`), the Schur blocks keep their CSR patterns, S is
assembled through the side with fewer columns (``Z = A_II^-1 A_IG`` also
replaces the second interior solve of every Schur solve), the block
conditioning check runs after new pivots and every 8 refactorisations, and
``t_factor`` reports the factorisation.  `benchmarks/scaling_distributed_1d.py`
(in ``pytest -m benchmarks``) fails when no split beats serial.

At 180k unknowns (n_segments = 10000, 20 s, a factorisation every ~5
iterations) the Schur split still loses (serial 22.3 s; 2 / 4 ranks 28.0 /
25.1 s): each factorisation assembles S with one multi-column solve per
interface row, and about half the Schur solves need a refinement sweep
(interior pieces near singular, 14 positions moved onto the interface).
The rank-0 LU split wins there (19.7 / 18.2 s, bit-identical to serial).

### Cluster (40 cores, at most 30 ranks)

72,008 unknowns (4000 segments), Schur. The rows marked "before" are the
same runs with every rank still holding and processing the full state.

| ranks | 1 | 2 | 4 | 8 | 16 | 30 |
|---|---|---|---|---|---|---|
| run, owner computes | 34.6 s | 28.3 s | 17.3 s | 11.7 s | **8.4 s** (4.1x) | 8.3 s |
| run, before | 37.7 s | 33.2 s | 24.2 s | 18.3 s | 15.4 s | 19.1 s |
| rank 0: evaluation | | 11.5 s | 6.1 s | 3.5 s | 2.1 s | 1.9 s |
| rank 0: linear solve | | 3.7 s | 2.1 s | 1.2 s | 0.63 s | 0.69 s |
| rank 0: interface gather / broadcast | | 0.20 s | 0.23 s | 0.71 s | 1.08 s | 1.17 s |
| rank 0: halo + reductions + step sync | | 0.21 s | 0.25 s | 0.44 s | 0.53 s | 0.48 s |
| interface size | | 11 | 32 | 73 | 156 | 298 |

Up to 16 ranks, evaluation and solve scale close to linearly. The halo,
the reductions and the step sync stay around 0.5 s. At 30 ranks each rank
has only about 2,400 unknowns, so the interface solve on rank 0 and the
per-iteration latency take over; this size does not need more than 16 ranks.

288,008 unknowns (16000 segments), Schur:

| ranks | 1 | 2 | 4 | 8 | 16 | 30 |
|---|---|---|---|---|---|---|
| run, owner computes | 147.3 s | 120.0 s | 70.0 s | 42.2 s | 28.0 s | **23.3 s** (6.3x) |
| run, before | 158.3 s | 132.6 s | 91.5 s | 68.7 s | 56.7 s | — |
| rank 0: evaluation | | 43.9 s | 19.9 s | 9.5 s | 7.0 s | 5.2 s |
| rank 0: linear solve | | 15.6 s | 8.3 s | 3.9 s | 3.3 s | 2.4 s |
| rank 0: interface gather / broadcast | | 4.7 s | 4.8 s | 4.8 s | 1.6 s | 1.5 s |
| rank 0: halo + reductions + step sync | | 1.7 s | 2.3 s | 2.5 s | 0.9 s | 1.1 s |
| interface size | | 11 | 31 | 71 | 151 | 305 |

At this size the split keeps paying off up to the 30-rank cap.

The cluster numbers above were measured while every rank still
instantiated in full (42 s at 72k; 379 s at 288k on 1 rank, 696 s on 30,
from memory contention). Since then:
* three passes that grew with the square of the size are fixed (laptop,
  serial: 72k 41.7 -> 25.8 s, 288k 390 -> 104 s, see
  `docs/performance_plan.md`);
* rank 0 instantiates alone, so instantiate on any number of ranks costs a
  serial instantiate (see Memory for the 2026-12-10 cluster sweep: run
  times unchanged, instantiate 117 s instead of 696 s at 288k on 30 ranks);
* `collect_equations` builds the channel's per-face rows and the
  differential-variable rows once and renames them, and the duplicate pass,
  raw substitutions and derived parameters no longer work per instance
  (laptop, serial: 288k 102 -> 41.5 s, 72k 26.9 -> 10.8 s; see
  `docs/performance_plan.md`).

## Memory per rank

`bench_distributed_1d.py` reports per rank `rss_*` (resident memory),
`peak_*` and `pss_*` (proportional set size: shared library pages divided
among the processes mapping them; `pss_*_total` is the real use of all
ranks together; `hydrogen.memstat`). RSS overstates a node's use: every rank
counts the shared libraries in full.

Measured 2026-12-09 on the laptop: 72k unknowns, Schur, PSS of the other
ranks (largest) after the split / after the run, and the total at the end:

| | 2 ranks | 4 ranks |
|---|---|---|
| whole plan on every rank | 459 / 555 MB, total 1563 MB | 422 / 471 MB, total 2294 MB |
| own rows, one numba compile per template | 355 / 431 MB, total 1380 MB | 320 / 380 MB, total 1985 MB |
| run time | 24.3 -> 22.9 s | 17.0 -> 15.8 s |

Peak RSS of the other ranks: 648 -> 512 MB (2 ranks), 567 -> 485 MB (4).
Rank 0 and serial are unchanged (about 900 / 950 MB). Results: same steps
(113) as serial and the full-plan run.

Cluster, 2026-12-10, lean ranks with own rows (front project, Schur, 113
steps in every run; "others" is the largest PSS of the other ranks at the
end of the run, "total" the PSS of all ranks; before, every rank held about
the serial memory: 1.0 GB at 72k, 3.0 GB at 288k):

| 72k | 1 | 2 | 4 | 8 | 16 | 30 |
|---|---|---|---|---|---|---|
| instantiate (12-05 -> now) | 42 -> 27 s | 43 -> 29 s | 42 -> 29 s | 46 -> 30 s | 50 -> 32 s | 62 -> 38 s |
| run | 34.5 s | 27.9 s | 17.9 s | 11.5 s | 8.7 s | 9.1 s |
| PSS rank 0 / others | 935 MB | 951 / 396 MB | 845 / 352 MB | 824 / 304 MB | 801 / 286 MB | 795 / 277 MB |
| PSS total | 0.9 GB | 1.3 GB | 1.9 GB | 2.9 GB | 5.0 GB | 8.8 GB |

| 288k | 1 | 2 | 4 | 8 | 16 | 30 |
|---|---|---|---|---|---|---|
| instantiate (12-05 -> lean -> quiet wait) | 379 -> 115 -> 114 s | 424 -> 117 -> 115 s | 424 -> 118 -> 114 s | 467 -> 118 -> 115 s | 510 -> 121 -> 115 s | 696 -> 145 -> 117 s |
| run | 147.8 s | 117.6 s | 69.6 s | 41.7 s | 25.6 s | 23.3 s |
| PSS rank 0 / others | 2563 MB | 2541 / 661 MB | 2445 / 517 MB | 2405 / 460 MB | 2397 / 410 MB | 2389 / 370 MB |
| PSS total | 2.6 GB | 3.2 GB | 4.0 GB | 5.5 GB | 8.3 GB | 12.9 GB |

At 288k on 30 ranks the job needs 12.9 GB instead of about 90 GB. Run
times are unchanged from the 12-05 sweep within noise.

Instantiate first still grew with the ranks (115 -> 145 s at 288k, 27 -> 38 s
at 72k): rank 0's own instantiate got slower, while the other ranks waited in
`bcast`. MPICH waits by spinning, so 29 busy cores lowered rank 0's clock and
shared its cache and memory bandwidth (72k, 30 ranks: rank 0 instantiate
32.9 s with spinning ranks, 25.6 s with sleeping ones). The waiting ranks now
sleep (`hydrogen.runtime.quiet_bcast`: an `Ibarrier` polled with a growing
sleep up to 50 ms, then the broadcast), in instantiate and in the MPI host's
op loop, where the idle worker ranks used to keep a core each at 100 %.
Instantiate now costs a serial instantiate on any number of ranks
(288k: 114-117 s on 1-30 ranks; the "quiet wait" values above).

The numba templates used to compile twice on the split ranks: a rank's index
matrices were column slices (strided), so each template got a second,
strided signature. The plans are C-contiguous now (one compile, ~25 MB and
some compile time less per rank).

Private memory of an other rank at 72k, 2 ranks, as it builds up (PSS is
private plus a share of the libraries):
* imports: about 180 MB, of which CoolProp 65 (its fluid library is parsed
  into the heap at import), SymPy 20, hydrogen 20, SciPy 18, numba 10,
  Python with mpi4py 38;
* media: 17 MB (CoolProp source objects; the extendable tables themselves
  are 4 MB, 6 MB after the run -- too small to be worth sharing between
  ranks with MPI shared windows);
* templates (exec and numba load): 62 MB, plus 61 MB of numba code generated
  at the first call;
* the own part of the plan: about 30 MB at 2 ranks; it shrinks with the
  ranks and is the only part that grows with the model.

What is left is a fixed cost per rank. Dropping CoolProp and SymPy from the
other ranks (a slim worker) would need media built without SymPy and the
`h(p, T)` boundary delegation tabulated.

Rank 0 drops what instantiate no longer needs and returns the freed heap to
the OS (`malloc_trim`), which saves about 90 MB, serial runs included. The
rest is the component tree with its symbols (about 290 MB at 72k), plus heap
that the symbolic passes leave fragmented.
