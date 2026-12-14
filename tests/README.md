# Running the tests and benchmarks

Everything here runs with the project's own Python environment
(`.pixi/envs/default/`), never the system Python: the system `python` /
`pytest` lack the project's packages and fail on import.

## 1. One-time setup

The environment is managed by [pixi](https://pixi.sh). The binary is at
`~/.pixi/bin/pixi`; if your shell says `Unknown command: pixi`, that folder is
not on your `PATH`. Either call it by its full path
(`~/.pixi/bin/pixi run test-live`), or add it once:

| Where you need it | How |
|---|---|
| fish only | `fish_add_path ~/.pixi/bin` (stored in `~/.config/fish/fish_variables`) |
| bash | add `export PATH="$HOME/.pixi/bin:$PATH"` to `~/.bashrc` |
| zsh | add `export PATH="$HOME/.pixi/bin:$PATH"` to `~/.zshrc` |
| every shell and desktop app | file `~/.config/environment.d/pixi.conf` with `PATH=$HOME/.pixi/bin:$PATH`, then log out and in |

Then, in the project folder, `pixi install` creates the environment (the
first `pixi run` does it too).

## 2. Quick reference

| Command | What it runs | Time (laptop, 6 cores) |
|---|---|---|
| `pixi run test-live` | core suite in 4 processes, one coloured line per test | ~7.5 min |
| `pixi run test` | core suite, one process, plain pytest output | ~15 min |
| `pixi run test-par` | core suite in 4 processes, plain output | ~7.5 min |
| `pixi run test-tutorials` | every tutorial script, one line each | ~1.7 min |
| `pixi run test-bench` | every benchmark script (small sizes), one line each | ~8 min |
| `pixi run test-zoo` | stiff test set, full intervals, one process per problem | ~15 s |
| `pixi run test-fem` | only the FEM tests (`tests/fem`) | |

Extra arguments are passed to pytest, e.g.

```bash
pixi run test-live -k zoo                 # only tests whose name matches "zoo"
pixi run test-live tests/test_valve.py    # one file
pixi run test-bench -k solver_zoo         # one benchmark
pixi run test-bench --stream              # also show each script's own output as it runs
pixi run test-live -x                     # stop at the first failure
```

Plain pytest works inside the environment: run `pixi shell` once (then
`pytest`, `python` are the project's), or call the environment's Python
directly: `.pixi/envs/default/bin/python -m pytest tests`.

## 3. What runs when

`pytest` alone (`pixi run test`) runs the **core suite** (~620 tests): unit
and integration tests plus the solver zoo's quick tier. Three groups are left
out by default (`addopts` in `pyproject.toml`) because they run whole scripts
and take minutes; ask for them with `-m`:

| Marker | Tests | Notes |
|---|---|---|
| `tutorials` | `tests/test_tutorials.py`: each `tutorials/*.py` in its own process | 900 s limit per script |
| `benchmarks` | `tests/test_benchmarks.py`: each `benchmarks/*.py` at a small size | 1200 s limit per script; small sizes set in `_SCRIPT_ARGS` |
| `zoo` | `tests/test_zoo.py::test_full_tier`: stiff problems over their full intervals | one process per problem, killed after 300 s |

Before committing a change to the solver or the models, run all four
(`test-live`, `test-tutorials`, `test-bench`, and `python benchmarks/compare.py`,
section 7).

## 4. Live output

`pixi run test-live` (pytest flag `--live`) prints one line per test as it
finishes, and nothing else:

```
[ 40%]  245/623  tests/test_valve.py::test_gas_law_rejects_liquid_choking   PASS        0.01 s
```

| Status | Colour | Meaning |
|---|---|---|
| PASS | green | passed |
| FAIL | red | failed, and failed the last time it ran too |
| REGRESSION | bold magenta | passed the last time it ran, fails now |
| FIXED | bold cyan | failed the last time it ran, passes now |
| ERROR | bold red | broke in setup or teardown (a fixture), not in the test |
| CRASH | bold red | the worker process died in this test (segfault, abort); retried at most twice |
| SKIP / XFAIL | yellow | skipped / expected to fail |

A count per status closes the run. Last results live in
`local_results/tests/last_status.json` (git-ignored); delete it to reset what
"last time" means.

Two levels of output, as pytest flags (the `test-*` tasks pass `--live`):

| Flag | Shows |
|---|---|
| (none) | pytest's usual dots and summary |
| `--live` | one coloured line per test |
| `--live --stream` | also each tutorial / benchmark script's own output (instantiation, simulation progress) while it runs, indented under its name with the seconds since it started |

```
  ▶ benchmarks/solver_zoo.py --tier full --jobs 4
  │     6.9s  hires     pass        0.58 s  steps   246  rej   83  newton   1803  digits 2.90
```

Without `--stream` a script's output is still printed (last 40 lines) when it
fails. `--stream` has no effect in parallel workers (`-n`).

## 5. Running in parallel

The core suite runs in several processes with
[pytest-xdist](https://pytest-xdist.readthedocs.io): `-n 4 --dist loadfile`
(each test file stays in one process). Results are identical to a serial run;
4 processes take the suite from ~15 to ~7.5 min. More processes help little on
a laptop: a few long files (the MPI tests take ~3 min) set the floor, and each
process loads the full stack (~1 GB), so watch memory.

`test-live` and `test-par` replace a crashed worker at most twice
(`--max-worker-restart 2`), so a test that kills its process does not keep
restarting workers. Tests create Qt widgets off-screen
(`QT_QPA_PLATFORM=offscreen`, set in `tests/conftest.py` unless you set it), so
they also run over ssh or without a display.

Run tutorials and benchmarks without `-n`: the benchmarks measure speed and
need the machine to themselves, and in worker processes `--stream` shows
nothing.

## 6. Stuck or runaway tests

Nothing should make you wait on a hung test:

* **Watchdog per test** (`tests/conftest.py`). A test that runs past its limit
  fails with `TestTimeout` and the suite carries on. Limit: 120 s by default,
  1500 s for tutorial / benchmark / zoo tests; change one test with
  `@pytest.mark.timeout(300)`, all with `HYDROGEN_TEST_TIMEOUT=300`, switch
  off with `HYDROGEN_TEST_TIMEOUT=0` (e.g. under a debugger). If the test is
  stuck inside native code (numba, SuperLU, MPI) where the signal cannot get
  through, the process is ended 30 s later with every thread's stack printed,
  so you see where it hung.
* **Run guard** (`hydrogen/guard.py`) inside the zoo tests (and usable in any
  script): stops a simulation at the first sign of trouble -- wall time,
  Newton at its iteration cap, too many Newton iterations per step or in total,
  repeated rejected steps, a step size stuck near zero, NaN / inf -- and says
  which limit tripped, at which t and dt:

  ```python
  from hydrogen.guard import Limits, guarded_setup, guarded_run
  lim = Limits(wall_s=30, max_newton_iters=20000)
  guarded_setup(model, lim)              # instantiate + initialise, time-limited
  res = guarded_run(model, lim, stop_time=10.0, strategy="tr_bdf2")
  # GuardTripped: guard tripped: Newton keeps hitting max_iter (step=222, t=0.8068, dt=1.161e-07, ...)
  ```

* **Subprocess timeouts** for scripts: tutorials 900 s, benchmarks 1200 s,
  zoo problems 120 s (quick) / 300 s (full).

## 7. Benchmarks

Scripts in `benchmarks/` measure speed and scaling and check results against
analytical solutions or measurements. `pixi run test-bench` runs them all at
small sizes; run one by hand at its full size with

```bash
pixi run python benchmarks/<script>.py [options]      # --help for the options
```

| Script | What it measures |
|---|---|
| `analytical_integrator.py` | integrator accuracy vs closed form (Crank-Nicolson order check) |
| `bench_adaptive.py` | adaptive vs fixed time stepping: steps, Newton iterations, error |
| `bench_advection_validation.py` | advective pipe: axial dispersion vs analytic, and vs measured data |
| `bench_blt.py` | solve time with vs without block-triangular decomposition |
| `bench_boiling_multiphase.py` | heated pipe through the whole two-phase dome vs analytic steady states |
| `bench_feos_vs_coolprop.py` | CoolProp vs feos medium |
| `bench_hammer_validation.py` | acoustic pipe vs measured liquid-nitrogen fluid hammer (DLR PS-LN2) |
| `bench_line_search.py` | damped Newton vs backtracking line search |
| `bench_pipe_tree.py` | pipe-tree instantiate / solve scaling per pipe model |
| `bench_segmented.py` | `SegmentedChannel` vs `StraightPipe`: speed and match |
| `fem_scaling.py` | FEM block + pipes: build / instantiate / step vs mesh size and MPI ranks |
| `scaling_segmented_pipe.py` | cost per segment count, straight vs segmented engine |
| `scaling_threads.py` | threaded kernels: run time, instantiate time, memory, 1 thread vs auto |
| `solver_zoo.py` | stiff ODE / DAE problems from other domains (section 8) |

Each run writes a report to `local_results/benchmarks/<name>/latest.md` (and
`latest.json`). To see what changed against an earlier run:

```bash
pixi run python benchmarks/compare.py --update        # save the current reports as the baseline
# ... change code, rerun the benchmarks ...
pixi run python benchmarks/compare.py                 # REGRESSION / changed / same per benchmark
pixi run python benchmarks/compare.py --baseline my_baseline.json --threshold 0.4
```

A time more than 25 % slower (`--threshold`), a failed check or a worse status
is a REGRESSION (exit code 1); other numbers that moved are reported as
"changed". Timings depend on the machine: keep one baseline per machine and
compare runs of the same size (pytest smoke sizes vs full sizes). The table
is written to `local_results/benchmarks/COMPARE.md`.

## 8. Solver zoo (stiff test set)

Seven stiff problems from the Bari IVP test set
(<https://archimede.uniba.it/~testset/>), built as hydrogen models, so solver
changes are judged outside the pipe models too:

| Problem | Domain | Size | Character |
|---|---|---|---|
| `rober` | chemistry | 3 | Robertson kinetics, stiffness ratio ~1e11 |
| `hires` | biology | 8 | plant physiology |
| `pollu` | chemistry | 20 | atmospheric chemistry, 25 reactions |
| `orego` | chemistry | 3 | Oregonator relaxation oscillator |
| `vdpol` | electrical | 2 | Van der Pol, eps = 1e-6, sharp jumps |
| `chemakzo` | chemistry | 6 | Akzo Nobel, index-1 DAE |
| `transamp` | electrical | 8 | transistor amplifier, singular mass matrix |

* **Quick tier** (in the default suite, ~10 s): short horizons at a loose
  tolerance against SciPy Radau references (`benchmarks/zoo/reference.json`).
  Catches breakage.
* **Full tier** (`pixi run test-zoo`, `pytest -m zoo`): the full intervals
  against the published references, reported as significant correct digits,
  steps, rejected steps and Newton iterations.

Expected results per problem are in `EXPECT` in `benchmarks/zoo/core.py`.
`vdpol` and `transamp` are known full-tier failures (Newton stalls at the
jumps; the guard stops them in seconds). A known failure that starts passing
shows as "fixed?" -- update `EXPECT` then.

```bash
pixi run python -m benchmarks.solver_zoo --tier quick                  # all problems, quick tier
pixi run python -m benchmarks.solver_zoo --only rober hires --strategy richardson
pixi run python -m benchmarks.zoo.make_reference                       # regenerate reference.json
```

On the remote benchmark box (`ssh cluster-claude`; at most 30 processes, the
machine is shared):

```bash
bash benchmarks/zoo/cluster.sh full 30
```

It syncs the checkout (never deleting remote files), runs there and copies
the report back to `local_results/benchmarks/solver_zoo_cluster/`.

## 9. Environment variables

| Variable | Effect |
|---|---|
| `HYDROGEN_TEST_TIMEOUT=s` | per-test watchdog limit in seconds (`0`: off) |
| `HYDROGEN_THREADS=n` | threads for equation kernels (scripts default to 1) |
| `HYDROGEN_LOCAL_RESULTS=dir` | where tests and tutorials write plots and other artifacts (default `local_results/`) |
| `HYDROGEN_PREDICTOR=0..2` | order of the Newton start predictor (default 2; 0 = off) |
