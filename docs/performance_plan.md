# Performance plan

Status of the speed work on hydrogen (1-D models, FEM coupling, media,
benchmarks) and what comes next.  Updated 2026-12-03.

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
2. **1-D Krylov block at high rank counts.**  At 4096 couplings iterations
   are ~49 on 1-4 ranks and 92-100 on 8-30 ranks (256 couplings: 12 -> 42);
   the linear solve is 0.28 of the 0.37 s step on 30 ranks; on the 1.9M-cell
   mesh 30 ranks are slower than 16 (Krylov 12 -> 32).  Pipes cut across ranks.
   Options: a pipe-aware partition of the 1-D system (each pipe on one rank),
   or a stronger 1-D preconditioner.  Main step-time limit at scale.
3. **Rest of instantiate.**  4096 couplings: 5.7 s spread over collect 1.4 s,
   duplicates 0.8 s, "other" 1.7 s, assign_symbols 0.5 s.  Pipe tree:
   instantiate (1.1 s at 127 pipes) is now no larger than initialise (1.3 s).
   Small wins: profile "other"; skip the tearing analysis (0.25 s, diagnostic
   only) by default.  Level 2 (skip declaring the first instances by inferring
   the cell pattern) is not worth it now.
4. **Instantiate under MPI ~2x slower than serial** (4096 couplings: 7.6 s on
   1 rank, 13.9-17.2 s on 4-30 ranks; was 56 vs 80 s before shaped instantiate).
   Non-root ranks rebuild in 0.06 s, so likely contention while rank 0 works
   (busy-polling waiting ranks, lower clock under load).  Try a blocking wait
   instead of the busy-wait broadcast; confirm in the item-1 run.
5. **BLT gives no speed-up** (0.99x / 1.00x in `bench_blt`).  Find a workload
   where it pays, or default it off and save the analysis.
6. **`TabulatedMedium` robustness:** lazy table extension when a run leaves its
   range; windows crossing the critical pressure; MPI-safe cache (rank 0
   builds, atomic write); CoolProp version and reference state in the cache key.
7. **Explicit array variables** for component authors (convenience; level 1
   already finds repeated cells automatically, so not needed for speed).

## Housekeeping

- `benchmarks/plots/*.png` regenerated but not committed; the hammer chart is
  from the 20 ms smoke run -- regenerate from a full run before committing.
- `docs/fem_roadmap.md` cluster numbers predate shaped instantiate (item 1).
