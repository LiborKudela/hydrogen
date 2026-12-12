# Performance plan

Status of the speed work on hydrogen (1-D models, FEM coupling, media,
benchmarks) and what comes next.  Updated 2026-12-12.

Measured numbers come from `benchmarks/` (reports under
`local_results/benchmarks/`, see `benchmarks/_report.py`); cluster numbers
from the 40-core box, at most 30 ranks.

## Done

| Area | Result | Where |
|---|---|---|
| FEM scaling (A1–A7 in `docs/fem_roadmap.md`) | 1024 couplings: build 97 → 7 s, step 0.31 → 0.15 s (1 rank), 0.08 s (4 ranks).  Cluster: 4096 couplings 0.40 s/step on 30 ranks; 1.9 M cells 0.87 s/step on 16 ranks | `hydrogen/fem/` |
| Component templates + `ParameterExpression` | 4096-coupling instantiate 71.5 → 43.1 s | `hydrogen/model.py`, `flow.py` |
| Shaped instantiate (level 1): equations as (shape, symbol tuple) through every reducer; segmented-pipe cells emitted pre-shaped | 4096 couplings 45.2 → 7.3 s (symbolic part 43.6 → 5.7 s), bitwise-identical results; `HYDROGEN_SHAPED=0` keeps the SymPy path | `hydrogen/shaped.py` |
| Equation-cache key: shared Parameters keyed by their sharing pattern | 255-pipe tree 18.0 → 2.3 s instantiate; pipe segments replay instead of being declared per instance | `_cache_key_values`, `_cache_key_params` |
| `TabulatedMedium` scalar fast path | 200 → 14 µs per single-value call; boiling ramp 3.6 → 0.8 s | `hydrogen/tabulated.py` |
| 1-D Newton: adaptive Jacobian reuse (`run(jacobian="adaptive")`, default), residual-only template twins, numba substitution on SuperLU's factors (`SuperLU.solve` cost ~1-2 ms per call on ~2000 unknowns, the numba solve 30-90 us), numba twin sources cached (no `sp.diff` on a warm build), residual-only table probe | 2026-12-04, whole run incl. instantiate: 100-cell water front (tabulated, numba) 6.2 -> 2.6 s (run 3.2 -> 1.2 s, instantiate 2.9 -> 1.2 s); 130-cell CO2 fill (tabulated) 4.9 -> 3.9 s (run 3.3 -> 2.1 s).  `jacobian="newton"` matches the old results to 1e-12, adaptive to 1e-8 | `hydrogen/model.py`, `hydrogen/numerics.py` |
| Distributed 1-D time step (`Model.distribute`, MPI host `distribute_1d`, UI host setting): METIS split balanced by measured row cost, owner computes (own unknowns + halo inside a step, scalar reductions for norms / bounds / error metric, one state gather per accepted step), Schur substructuring (column-only interface, refinement), Jacobian reuse, collective table growth; derived parameters only when a base parameter changed; recorded state built on read; MPI host followers in lock step | 2026-12-05: 72k-unknown tabulated water front, 4 laptop ranks 21.8 -> 15.0 s (serial 25.9 s); cluster: see `docs/distributed_1d.md` | `hydrogen/distributed.py`, `hydrogen/model.py`, `hydrogen/service/host.py`, `hydrogen/ui/app.py` |
| Instantiate of long pipes: three passes that grew with the square of the model size | 2026-12-09, water front (one pipe, tabulated, numba), laptop serial: 72k unknowns 41.7 -> 25.8 s, 288k unknowns 390 -> 104 s; reduced model bit-identical (unknowns, Jacobian pattern, residual and Jacobian values, BLT plan).  (1) linear-block reducer: a pivot visits only the candidate equations containing it (was a scan of all candidates per pivot): 288k 390 -> 182 s; (2) BLT plan: nonzeros grouped by block with one stable sort (was a mask over all nonzeros per block): 41.4 -> 0.28 s at 288k; (3) pipe / valve assemblies read `segment_wall_ports` once (the property builds the list on every access, read per cell): 38 s profiled at 288k | `hydrogen/shaped.py`, `hydrogen/model.py`, `assemblies.py` |
| Singular pieces of the distributed split | a (near) singular interior block (smallest singular value of the equilibrated block below 1e-11, by power iteration with the kept LU) moves its null-mode unknown onto the Schur interface, whatever produced the split; the rank-0 fallback is a warned last resort.  The estimate uses numba forward / transposed substitutions (`lu_solver_t`): 0.3 s of a 17.6 s 4-rank run (scipy's `SuperLU.solve` cost 6 s) | `hydrogen/distributed.py`, `hydrogen/numerics.py` |
| Lean MPI ranks for the distributed 1-D model (`hydrogen.runtime`): rank 0 instantiates alone; the other ranks run a `ModelRuntime` holding the numeric plan and generated / numba source, with no component tree or model symbols (start vectors, tolerances, `Input` signals, derived parameters, events shipped with the plan; media from the spec; recording on rank 0; parameter changes by slot). MPI host followers keep only the spec until instantiate. Rank 0 releases instantiate-only data and trims the heap | 2026-12-09, 72k-unknown water front, laptop: other ranks 1000 -> 467 MB after instantiate, 1108 -> 619 MB after the run (2 ranks); rank 0 / serial 990 -> 903 MB; instantiate on N ranks = serial (was 29-32 s and 379 -> 696 s from 1 to 30 cluster ranks at 288k); results bit-identical to the full-rank run | `hydrogen/runtime.py`, `hydrogen/model.py`, `hydrogen/service/host.py` |
| Own rows per MPI rank: rank 0 partitions and sends each rank only its rows' plan (`Model.row_plans`, scattered in `Distributed1DNewton`); no whole-system index arrays on the other ranks; Schur interface from the union of the ranks' own cross entries; C-contiguous plan matrices (one numba compile per template instead of two). PSS in the benchmarks (`hydrogen.memstat`) | 2026-12-09, 72k water front, laptop, PSS of the other ranks at the end of the run: 555 -> 431 MB (2 ranks), 471 -> 380 MB (4); node total 1563 -> 1380 / 2294 -> 1985 MB; run 24.3 -> 22.9 s / 17.0 -> 15.8 s; same steps | `hydrogen/distributed.py`, `hydrogen/model.py`, `hydrogen/runtime.py` |
| Sleeping wait of the non-root ranks in instantiate and the MPI host op loop (`hydrogen.runtime.quiet_bcast`: `Ibarrier` polled with a growing sleep, then `bcast`); MPICH spins in blocking collectives, which slowed rank 0's instantiate | 2026-12-10, cluster, 288k water front: instantiate 115 / 145 s (1 / 30 ranks) -> 114 / 117 s; run unchanged (23.3 s at 30 ranks); idle host workers no longer use a core each | `hydrogen/runtime.py`, `hydrogen/service/host.py` |
| `collect_equations` without per-instance SymPy: the segmented channel's face closures (`M`, `T`, `rho`, `mu`, `k`), upwind face-enthalpy reconstruction (one template per stencil; they differ only near the ends), interior face pressures and interior momentum heights, and every `DifferentialVariable` closure row are built once on placeholders and renamed per face / state (`CellTemplate`, `(shape id, symbol tuple)` rows) | 2026-12-10, laptop, water front, serial: collect 46.7 -> 4.9 s at 288k; instantiate 102 -> 58 s (288k), 26.9 -> 14.6 s (72k); reduced models bit-identical (names, residuals, Jacobian pattern and values at the initial state; 9k, 72k front, `system.json`, `system_temp_front_old.json`) | `hydrogen/components/thermofluid/flow.py`, `hydrogen/model.py` |
| Duplicate pass on arrays (`shaped._dup_candidates`: symbols numbered, "other symbols" buckets keyed by a 64-bit hash sum, name ranks from one sort, per shape; the keeper / removal loop unchanged); raw-variable substitutions kept shaped and materialised on access (`shaped.LazySubs`); differential states computed once per instantiate; derived parameters lambdified over the parameters they read (not the whole parameter block) | 2026-12-10, laptop, water front, serial: duplicates 14.6 -> 6.6 s, other 12.0 -> 3.5 s at 288k; instantiate 58 -> 41.5 s (288k), 14.6 -> 10.8 s (72k); reduced models bit-identical on the same four projects | `hydrogen/shaped.py`, `hydrogen/model.py`, `hydrogen/runtime.py` |
| Fused template kernels (`hydrogen.fused`): every numba template becomes one numba loop over its instances on scalars, reading its inputs from the value vector by index and writing the residual and the Jacobian values in place (no array temporaries, no output copy or fancy-index scatter); a residual-only twin for the kept-Jacobian iterations (the numba templates used to compute and discard every Jacobian entry there); the property-table calls of one point (`rho`, `drho/dp`, `drho/dh` ... at the same `(p, h)`) are one table evaluation returning all six components. One generated module per model, numba disk cache; used by the serial, row-plan (MPI, lean ranks) and FEM evaluators; `HYDROGEN_FUSED=0` keeps the array templates | 2026-12-10, laptop, water front, pinned core: run 30.6 -> 18.9 s (72k, 113 steps), 2.34 -> 0.98 s as saved (1.8k, 102 steps); 72k on 2 / 4 ranks 24.0 -> 17.5 s / 16.3 -> 12.5 s; residuals, Jacobians and final states bit-identical (serial; MPI with a fixed partition); first compile +3.5 s as saved, +12 s at 72k, then from the disk cache | `hydrogen/fused.py`, `hydrogen/model.py` |
| Per-step glue: the table-growth probe after each accepted step runs fused probe kernels (only the table-call arguments are computed; each table group's (p, h) box goes to its medium, same filter as the numpy probe) instead of a full residual through the numpy templates; evaluators take the value array (`f(values)`) instead of one argument per slot (`f(*values)` still works). `HYDROGEN_FUSED_PROBE=0` keeps the numpy probe | 2026-12-11, laptop, water front, serial, pinned core: run 18.9 -> 15.7 s (72k; probe 1.64 s and argument splatting ~1.2 s per run before), 0.98 -> 0.70 s as saved; final states bit-identical, the same probe boxes, a growing-table run identical | `hydrogen/fused.py`, `hydrogen/model.py`, `hydrogen/tabulated.py` |
| Sparse LU refactorisation with reused pivots (`hydrogen.sparse_lu.RefactorLU`, KLU-style): one SuperLU factorisation gives the row/column permutations, the fill pattern of L and U is worked out once, and later Jacobians of the same pattern are refactored by a numba left-looking elimination; a pivot below 1e-3 of its column max (or zero / non-finite) sends that factorisation back to SuperLU. Adaptive Newton policy (`equilibrated_splu(A, reuse=)`). `HYDROGEN_REFACTOR_LU=0` keeps SuperLU every time | 2026-12-11, laptop, water front, serial, pinned core: factorisation 50 -> 3.3 ms (72k), 2.5 -> 0.2 ms (1.8k), solve 1.2 -> 0.9 ms; 3 of 78 factorisations still SuperLU; run 15.8 -> 12.6 s (72k), 0.70 -> 0.58 s (1.8k); same step counts, states differ at the Newton tolerance (<= 2e-7 relative where |x| > 1e-3), not bit-identical | `hydrogen/sparse_lu.py`, `hydrogen/numerics.py`, `hydrogen/model.py` |
| Table lookups: uniform table axes (extendable tables; `lim[6:10]` = x0, 1/dx, y0, 1/dy) are indexed directly, the index then corrected against the stored nodes so it equals the clipped `searchsorted` exactly (clustered axes keep the search); fused kernels whose code reads no derivative of a lookup call `_tab_value` (value rows only inside the window, the full point outside it) | 2026-12-11, laptop, water front, serial, pinned core: 72k run 12.6 -> 11.7 s (the value-only lookup is within noise of the direct index alone: the compiler already dropped most unused derivative work); 1.8k 0.58 s unchanged; final states bit-identical. Sharing lookups across templates was measured and not done: 1000 table points per evaluation, 901 distinct | `hydrogen/tabulated.py`, `hydrogen/fused.py` |
| Dynamic-level `SegmentedChannel` energy balance reads the `q_inflow_i` unknown (closed by its own row `q_inflow - q = 0`) instead of the inline Churchill + Gnielinski heat flow, so the correlation is evaluated once per cell (`flow._heat_term`). The static levels keep `q` inline: there it is divided by the regularised mass flow, and lifting it (tried) broke the static long pipe at the end of its valve ramp (residuals ~1e8 at zero flow) and slowed the FEM Krylov coupling (Krylov iterations per solve 10 -> 27), though it cut line-search Newton iterations 36-60 % | 2026-12-11, laptop, water front, serial, pinned core, three alternating runs: 72k 11.64 -> 10.82 s (residual kernels 4.00 -> 3.31 ms per evaluation), 1.8k within noise; same steps and Newton iterations; T, h agree to 1e-10 relative, heat flows to 7e-6; Jacobian 2 entries per cell sparser | `hydrogen/components/thermofluid/flow.py` |
| MPI paths back on the serial numerics: one factorisation (`equilibrated_splu`, pivot reuse) for serial, rank-0 LU and the Schur interior blocks; shared table-probe split; cached Schur block patterns; cheaper S assembly; vectorised run-time Peclet check (`SegmentedChannel._max_cell_peclet_vectorised`); MPI scaling benchmark `scaling_distributed_1d` | 2026-12-11, laptop, 72k front: Schur 2 / 4 ranks 13.1 / 10.0 s -> 8.0 / 6.8 s, rank-0 LU 7.2 / 6.5 s, serial 8.0 s; 180k (n_segments 10000, 20 s): Schur 77.8 / 60.4 s -> 28.0 / 25.1 s, rank-0 LU 19.7 / 18.2 s, serial 25.6 -> 22.3 s (Peclet check 60 ms -> <1 ms per step).  See docs/distributed_1d.md | - |
| Newton round-off floor (`Model.custom_solve`, `_FLOOR_THETA` / `_FLOOR_RMS`): `tol` bounds the 2-norm of the whole scaled step, so rounding noise grows with sqrt(n) and on large models the step stalls above `tol` (180k unknowns: 2-4e-6 with a fresh Jacobian every iteration, ~7e-9 per unknown) -- every such attempt ran to `max_iter` and was rejected.  Now two fresh-Jacobian steps in a row that shrink by less than 2x, with an RMS per unknown <= 0.1 x tol, count as converged (`jac_stats["floor_accepts"]`; serial and distributed 1-D, not FEM blocks; `HYDROGEN_NEWTON_FLOOR=0` disables) | 2026-12-11, laptop, water front at n_segments = 10000 (180k unknowns): 5 steps 128 s -> 2.2 s (15 rejections x 200 iterations -> 0, 3062 -> 47 iterations); 20 s of model time in 33 s, 82 steps, 0 rejections, 28 floor accepts.  Not a regression: e014ce0 / 6ae23c1 / edb1c28 / f10f504 need the same ~3050 iterations (and run 1.3-8x slower).  1.8k and 72k fronts bit-identical (the floor is never reached) | - |
| 1-D MPI split removed (`hydrogen/distributed.py`, `hydrogen/runtime.py`, `Model.distribute`, host `distribute_1d`, UI "1-D model split"); MPI host followers sit out models without FEM blocks; the UI starts MPI ranks for FEM models only | 2026-12-11: one threaded process beat every split through the UI (N=10000 front, 150 s: 6 threads 27.4 s, 4 ranks rank-0 LU 34.2 s, Schur 48.2 s) at a fraction of the memory.  Last version with the split: 274f87d | docs/lessons_mpi_1d.md |
| Threads without compiled twins: fused full / residual kernels take an instance range; `parallel.run_kernels` runs one range per thread on a Python thread pool (nogil kernels), every template of an evaluation in one batch, at most one thread per 4096 instances | 2026-12-11, laptop, 18k front (case_1000): cold instantiate with 6 threads 116 s -> 43.5 s (= 1 thread), peak +230 MB -> 0; run 1 / 6 threads 3.83 / 2.91 s.  Bit-identical for any thread count | hydrogen/parallel.py, hydrogen/fused.py |
| LU glue: equilibration on the kernel pool (rows through a cached CSR view, bit-identical), scatter fused into the refactorisation, scaling fused into the solve, one Jacobian matrix object per pattern, numba step bounding (`hydrogen/step_kernels.py`), early-exit evaluation-cache test | 2026-12-11, N=10000 front, 20 s: 1 / 6 threads 28.7 / 19.5 s -> 27.2 / 17.2 s, states bit-identical to 274f87d; instantiate and peak memory unchanged (1.8k / 54k / 180k) | hydrogen/numerics.py, hydrogen/sparse_lu.py |
| Tried, not kept: threaded sparse LU.  The SuperLU (COLAMD) factors of the 180k front have 20,009 elimination levels (~9 rows each); nested dissection after a weighted matching cuts that to ~4,400 but doubles the fill, refactor 10 -> 21 ms and solve 3.0 -> 5.7 ms serially, and fails the pivot check without row pivoting (growth ~8e3): at best ~3 s of a 17 s run at 6 threads, a loss at 1-2 threads | 2026-12-11 | - |
| Guard: `benchmarks/scaling_threads.py` (in `pytest -m benchmarks`): 1 thread vs auto on the water front, fails unless the state is bit-identical, threads are faster, and instantiate / peak memory stay within 10 % + 2 s / 5 % + 30 MB.  72k: run 18.6 -> 13.7 s, instantiate 10.58 / 10.63 s, peak 950 / 956 MB | 2026-12-11 | benchmarks/scaling_threads.py |
| Cheaper Jacobian refresh: a refactorisation reads the Jacobian values straight from the kernel output (`RefactorLU.refactor_scaled`, gather map composed once) and reuses the equilibration of the last fresh SuperLU factorisation (scaling only with new pivots) | 2026-12-12, N=10000 front, 150 s, 1 thread: 49.4 -> 46.3 s (scaling passes 460 -> 9); 72k at 6 threads 13.5 -> 13.2 s; +15 MB peak at 72k (gather map, weights) | hydrogen/sparse_lu.py, hydrogen/numerics.py |
| Kept-Jacobian convergence by the contraction estimate theta / (1 - theta) ||d|| (Hairer & Wanner IV.8; larger of the last two rates, both known), `Model._JAC_ETA_TEST`; `initialise` keeps the step-size test.  The step histories showed converged iterates at the rounding-noise level (theta meaningless there) refreshed and redone: ~2 of ~8 iterations per solve, most refactorisations beyond one per solve | 2026-12-12, N=10000 front, 150 s, 1 thread: 46.3 -> 37.3 s, factorisations 462 -> 217, iterations 2608 -> 2188; 72k: 1 / 6 threads 18.1 / 12.5 -> 14.2 / 11.3 s; final state vs plain Newton 3.4e-8 relative (step-size test 2.0e-8); benchmark suite 5-14 % fewer iterations | hydrogen/model.py (`custom_solve`) |
| Tried, not kept: good-Broyden updates of the kept LU (Kelley's inverse recursion, weighted inner product).  The chord steps already contract 30-1000x per iteration, so the update saves few iterations and costs O(n k) per step: 180k 37.3 -> 40.7 s, 72k 14.2 -> 15.1 s, small benchmarks fewer iterations at equal wall time | 2026-12-12 | - |
| Tried, not kept: other LU orderings and supernodes.  COLAMD fill is already 1.7x nnz(A) (L columns ~2.1 entries), the refactorisation is latency bound (~4 M flops in ~10 ms); values in factor order save ~15 % of it; 11 % of columns would join supernodes | 2026-12-12 | - |
| Threaded fused kernels (`hydrogen/parallel.py`): every fused full / residual kernel gets a `prange` twin (`parallel=True, nogil=True`, same body, so bit-identical: each instance writes only its own rows / entries), used for templates with >= 256 instances when the per-process budget is > 1; probe kernels, the Python Newton glue and the LU stay serial.  Budget: `HYDROGEN_THREADS` (scripts, default 1) or the UI Settings "Threads per rank" (0 = auto = physical cores / MPI ranks on the node), sent with `instantiate` to every host rank | 2026-12-11, laptop (6 cores / 12 SMT, low-power), 72k water front, serial process: run 10.96 -> 8.06 / 7.29 / 7.08 s at 2 / 4 / 6 threads (residual 3.44 -> 0.70 ms, residual+Jacobian 6.03 -> 1.83 ms), steps, iterations and final state bit-identical; the 1.8k model is below the threshold (unchanged).  The kernels release the GIL: a busy Python thread keeps ~90 % of its rate meanwhile (the glue between kernels does need the GIL).  MPI x threads, 72k (schur): 2x1 17.0, 2x3 16.0, 3x1 14.3, 3x2 13.9, 6x1 10.9 s; oversubscribed 2x6 16.2, 3x4 14.4, 3x6 14.7, 6x4 11.6 s (mild here: SMT absorbs it).  First instantiate with threads > 1 compiles the twins (72k: +100 s once, then cached) | - |
| (Tried, not kept) one friction-factor unknown per interior face (`f_fric_j - Churchill(Re_j) = 0`, the face momentum Re) read by the face momentum balance and the turbulent dispersion branch, instead of two Churchill evaluations per face (the dispersion at a Re from the mean cell density) | 2026-12-11, laptop, water front: +5.5 % unknowns, Newton iterations -6 to -7 % (1405 -> 1327, 1583 -> 1467), 72k run 10.94 -> 11.10 s (no gain: the extra row and the larger LU eat the saved Churchill); h agrees to 6e-8, dispersion fluxes to 3e-4 (1.8k); water hammer, advection and boiling validations unchanged. Worth revisiting only as a shared computed intermediate (cross-template CSE), which adds no unknowns | - |
| Benchmark harness | uninstrumented timing pass separate from profiling (tracemalloc, PETSc log, cProfile); Markdown reports with checks; pipe trees up to 255 pipes | `benchmarks/_bench.py`, `_report.py` |

Fixed along the way: linear-block reducer dropped parameter / previous-step
terms from solved pivots; hammer validation never converged (Newton
tolerance below the HEOS noise floor); `z_in` / `z_out` / `L` of
`TwoPortSegment` are no longer structural.

## Next, in order

Interleaved with the FEM platform work as phases P0/P1 of
[`docs/fem_platform_plan.md`](fem_platform_plan.md) section 8.

1. ~~**Re-measure on the cluster.**~~ Done 2026-12-03
   (`local_results/benchmarks/cluster/2026-12-03/`).  4096 couplings:
   instantiate 93.6 -> 7.6 s (1 rank), 125.8 -> 17.2 s (30 ranks); step
   unchanged (1.45 s serial, 0.37 s on 30 ranks).  1.9M cells: instantiate
   ~20 -> 3.4 s, 0.86 s/step on 16 ranks, 0.94 s on 30.  Same T_core on 1-30
   ranks, no fallbacks.  Confirms items 2 and 4 as the limits.
2. ~~**1-D Krylov block at high rank counts.**~~ P1, 2026-12-03.  Cause: a
   pipe cut across ranks loses its end-to-end coupling under additive Schwarz
   with overlap 1.  Cluster, 4096 couplings (4 pipes of 1024 segments):

   | 1-D preconditioner | 4 ranks | 8 ranks | 16 ranks | 30 ranks |
   |---|---|---|---|---|
   | ASM overlap 1 + ILU(1) (old default) | 49 its, 0.48 s | 98, 0.64 s | 93, 0.43 s | 91, 0.36 s |
   | ASM overlap 4 (**new default**) | 49, 0.48 s | 50, 0.35 s | – | 75, 0.34 s |
   | ASM overlap 8 / 16 | – | 50, 0.35 s | 59, 0.30-0.32 s | 71-77, 0.32-0.33 s |
   | exact MUMPS LU of the 1-D block | 46, 2.80 s | 47, 2.04 s | – | 46, 1.32 s |

   Exact LU barely lowers the iterations, so the remaining ~46-49 come from
   the field block / Schur coupling, not the 1-D preconditioner; the growth
   left at 16-30 ranks is the problem being small for that many ranks (~1000
   field dofs per rank).  Next lever, if needed: the field-block AMG at small
   per-rank sizes (e.g. telescoping / a coarser GAMG setup), measured on the
   1.9M-cell case where 30 ranks were slower than 16.
3. **Rest of instantiate.**  4096 couplings: 5.7 s spread over collect 1.4 s,
   duplicates 0.8 s, "other" 1.7 s, assign_symbols 0.5 s.  Done in P1: the
   tearing analysis (structural statistics only, never used by the solver) is
   opt-in (`HYDROGEN_TEARING_ANALYSIS=1`): 127-pipe tree 1.14 -> 0.90 s.
   Level 2 (skip declaring the first instances) is not worth it now.
   Long pipes (2026-12-09 profile, 72k-unknown front after the fixes above):
   instantiate now grows linearly with the cell count; the largest item is
   `SegmentedChannel.declare_equations` building face closures, the upwind
   face-enthalpy reconstruction and cell balances in SymPy per cell (~25 %);
   only the momentum rows use `CellTemplate`.  Next lever for long pipes.
4. ~~**Instantiate under MPI ~2x slower than serial.**~~ P1.  Cause: rank 0
   built the raw-variable reconstruction eagerly for the broadcast -- one
   lambdify over every substitution (0.7 s at 1024 couplings; in serial runs
   the same cost was paid at the first recorded step).  Now built per shape
   (4 shapes for 3099 substitutions at 1024 couplings), disk-cached,
   evaluated vectorised; identical values.  Cluster, 4096 couplings:
   instantiate 13.9 -> 9.3 s on 4 ranks, 17.2 -> 11.6 s on 30 (serial 7.6 s);
   the rest is the broadcast and rebuild.
5. **BLT gives no speed-up** (0.99x / 1.00x in `bench_blt`).  Kept on: it
   costs 0.02 s; the tearing analysis that came with it (0.25 s) is now
   opt-in.  Revisit when a workload with real block structure shows up.
6. ~~**`TabulatedMedium` robustness:**~~ Done (`eb37767`): lazy table
   extension when a run leaves its range; windows crossing the critical
   pressure; MPI-safe cache (rank 0 builds, atomic write); CoolProp version and
   reference state in the cache key.
7. **Explicit array variables** for component authors (convenience; level 1
   already finds repeated cells automatically, so not needed for speed).
8. **Small-model wall time after the Newton work** (2026-12-04 profile of the
   two UI systems): the run is now evaluation-bound -- per-template Python glue
   and numba dispatch (~18 template calls per evaluation, ~30 us each for a
   numba template with its table arguments).  Fused per-template kernels
   (done, 2026-12-10) cut the evaluation 2-3x, and the growth probe and
   argument splatting are gone (2026-12-11).  The numba dispatch is cheap
   (0.7 us a call); on the 1.8k front a residual is 110 us of kernel
   arithmetic plus 56 us of nine one-instance boundary templates (CoolProp
   calls, Python path).  The sparse LU factorisation is refactored with reused
   pivots since 2026-12-11 (15.8 -> 12.6 s at 72k).  Table lookups index uniform grids directly (12.6 -> 11.7 s at 72k);
   sharing lookups across templates would save ~10% of them (901 of 1000
   points distinct) and is not worth the restructuring.  Remaining factorisations cost ~2 ms each on the 2500-unknown CO2
   fill (a refactorisation that reuses the pivot order would cut it).
   `import hydrogen` takes ~3.5 s (CoolProp ~2.3 s); paid once per process.

## Housekeeping

- `benchmarks/plots/*.png` regenerated but not committed; the hammer chart is
  from the 20 ms smoke run -- regenerate from a full run before committing.
