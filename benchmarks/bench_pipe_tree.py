"""Benchmark + correctness harness for pipe_tree, used to drive optimisation work.

For several tree sizes (N levels, K branches, M segments per pipe) it measures,
in a fresh process per size and pass (see `benchmarks/_bench.py`):

* **timing pass** (default, ``--repeats`` x, median): wall time of
  `Model.instantiate`, `Model.initialise` and a 5-step solve loop, with NO
  instrumentation -- what a user sees with warm caches;
* **profile pass** (once, unless ``--no-profile``): the same run with
  tracemalloc (peak Python heap), peak RSS and optionally cProfile
  (``--cprofile``) -- reported separately, never mixed into the timings
  (tracemalloc alone slows instantiate 3-5x);
* **cold pass** (``--cold``): empty lambda / medium-table caches -- the
  first-run experience.

Each run also records a correctness fingerprint (steady-state source flow and a
hash of every leaf-pipe ``m_dot_out``) so refactors can be checked for an
unchanged answer.  Rows are appended to
``local_results/benchmarks/bench_pipe_tree.jsonl`` with commit / CPU / power
profile.

Run as:  python benchmarks/bench_pipe_tree.py [--sizes 0 1 2] [--repeats 3]
         [--cold] [--no-profile] [--cprofile]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from _bench import add_pass_args, child, passes_from, python_cmd, run_passes  # noqa: E402

# Sizes to benchmark.  Tuned so the smallest finishes in ~seconds on the
# baseline and the biggest is large enough that O(N^2) effects are visible.
SIZES = [
    dict(N=2, K=2, M=2),  # 7 pipes
    dict(N=3, K=2, M=3),  # 15 pipes
    dict(N=4, K=2, M=3),  # 31 pipes
    dict(N=5, K=2, M=3),  # 63 pipes
    dict(N=6, K=2, M=3),  # 127 pipes
    dict(N=7, K=2, M=3),  # 255 pipes
]


def _state_fingerprint(system) -> dict:
    """Robust end-state numbers + a hash of every leaf outlet m_dot."""
    from tutorials.pipe_tree import leaf_outlet_flows
    record = system.record
    state = np.asarray(record["state"])
    names = list(record["vars_names"])

    def trace_last(suffix):
        idx = next(i for i, n in enumerate(names) if n.endswith(suffix))
        return float(state[-1, idx])

    leaf_m_dot = sorted(leaf_outlet_flows(system))
    m_dot_src = trace_last(".source.m_dot_out")
    h = hashlib.md5(json.dumps([round(m, 9) for m in leaf_m_dot]).encode()).hexdigest()[:12]
    return {
        "n_vars_active": int(system.n_v),
        "m_dot_source_g_s": round(m_dot_src * 1000, 6),
        "leaf_m_dot_min_g_s": round(min(leaf_m_dot) * 1000, 6),
        "leaf_m_dot_max_g_s": round(max(leaf_m_dot) * 1000, 6),
        "leaf_m_dot_hash": h,
        "n_leaves": len(leaf_m_dot),
    }


def run_child(size: dict, mode: str) -> None:
    """One size and pipe model, one pass (called in a fresh process by the
    parent).  A failing solve is recorded (``error``), not raised, so one
    broken mode does not hide the others."""
    import contextlib
    import io

    from hydrogen import CoolPropMedium
    from tutorials.pipe_tree import TreeSystem, _bernoulli_warm_start, seed_flows

    with child() as b:
        b.put("mode", mode)
        sink = io.StringIO()
        try:
            with contextlib.redirect_stdout(sink):
                medium = CoolPropMedium("Air", disable_warnings=True)
                system = TreeSystem(medium, dynamic=mode, **size)
                n_pipes, n_splitters, n_outlets = system.topology()
                b.put("n_pipes", n_pipes)
                b.put("n_splitters", n_splitters)
                b.put("n_outlets", n_outlets)
                with b.phase("instantiate"):
                    system.instantiate(aditional_modules=system.medium.modules,
                                       max_remove_trival_passes=4)
                seed_flows(system, _bernoulli_warm_start(system))
                with b.phase("initialise"):
                    if mode == "straight":
                        system.initialise(relaxation=0.5, max_iter=400)
                    else:
                        # segmented levels: line search, then relax to the
                        # steady state (the dynamic levels pin their states
                        # at t = 0; the 5 steps then start from equilibrium)
                        system.initialise(line_search=True, max_iter=400, steady=True)
                with b.phase("solve5"):
                    for _ in range(5):
                        system.solve_dae_step(0.05, raise_on_no_convergence=True)
                        system.next_step()
            for k, v in _state_fingerprint(system).items():
                b.put(k, v)
        except Exception as exc:  # noqa: BLE001 -- recorded for the report
            msg = f"{type(exc).__name__}: {exc}".splitlines()[0][:200]
            b.put("error", msg)
            print(f"[{mode} N={size['N']}] FAILED: {msg}", file=sys.stderr)


def main(argv=None):
    from tutorials.pipe_tree import DYNAMIC_MODES
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sizes", type=int, nargs="+", default=list(range(len(SIZES))),
                    help="indices into SIZES")
    ap.add_argument("--modes", nargs="+", default=list(DYNAMIC_MODES),
                    choices=list(DYNAMIC_MODES),
                    help="pipe models: the straight engine and the segmented "
                         "dynamic levels (default: all)")
    add_pass_args(ap)
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["child"]:
        run_child(dict(N=int(argv[1]), K=int(argv[2]), M=int(argv[3])), argv[4])
        return
    args = ap.parse_args(argv)

    from benchmarks._report import Report, results_dir
    history = results_dir() / "bench_pipe_tree.jsonl"      # raw per-pass rows
    prof_dir = results_dir() / "bench_pipe_tree_prof" if args.cprofile else None
    passes = passes_from(args)
    rep = Report("bench_pipe_tree", "Pipe tree: every pipe model, instantiate / initialise / solve",
                 purpose="Binary trees of air pipes (N levels, K branches, M segments per "
                         "pipe) from `tutorials/pipe_tree.py`, built with each pipe model: "
                         "the legacy straight engine and the segmented engine at every "
                         "dynamic level (static, advective, compressible, acoustic).  Each "
                         "size and model runs in fresh processes: a timing pass (median of "
                         "uninstrumented runs), optionally a cold-cache pass, and a profile "
                         "pass (tracemalloc, peak RSS) reported separately.  The straight "
                         "and segmented-static engines must agree; the transient levels start "
                         "from the steady state.",
                 config={"sizes": [SIZES[k] for k in args.sizes], "modes": args.modes,
                         "repeats": args.repeats, "passes": list(passes)})
    rows = []
    print(f"{'mode':>12} {'pipes':>5} {'n_v':>5} | {'inst':>7} {'init':>6} {'5 steps':>8} | "
          f"{'prof inst':>9} {'RSS':>6} | leaf m_dot [g/s] / error")
    for mode in args.modes:
        for k in args.sizes:
            size = SIZES[k]
            res = run_passes(python_cmd(__file__, "child", size["N"], size["K"], size["M"], mode),
                             config={**size, "mode": mode}, passes=passes,
                             repeats=args.repeats, history=history, cprofile_dir=prof_dir)
            t = res["timing"]
            pr = res.get("profile", {})
            c = res.get("cold", {})
            err = t.get("error")

            def f(row, key, fmt="{:.2f}"):
                v = row.get(key)
                return fmt.format(v) if isinstance(v, (int, float)) else "-"
            print(f"{mode:>12} {t.get('n_pipes', '-'):>5} {t.get('n_vars_active', '-'):>5} | "
                  f"{f(t, 't_instantiate'):>7} {f(t, 't_initialise'):>6} "
                  f"{f(t, 't_solve5', '{:.3f}'):>8} | {f(pr, 't_instantiate'):>9} "
                  f"{f(pr, 'peak_rss_mb', '{:.0f}'):>6} | "
                  f"{err or t.get('leaf_m_dot_min_g_s')}", flush=True)
            rows.append({"case": f"{mode} / {t.get('n_pipes')} pipes", "mode": mode,
                         "pipes": t.get("n_pipes"), "n_v": t.get("n_vars_active"),
                         "inst": t.get("t_instantiate"), "init": t.get("t_initialise"),
                         "solve": t.get("t_solve5"), "cold": c.get("t_instantiate"),
                         "rss": pr.get("peak_rss_mb"), "heap": pr.get("py_heap_peak_mb"),
                         "leaf": t.get("leaf_m_dot_min_g_s"), "hash": t.get("leaf_m_dot_hash"),
                         "hash_ok": len({r.get("leaf_m_dot_hash") for r in res.values()}) == 1,
                         "error": err or ""})
    print(f"\ntimes in s: timing pass = median of {args.repeats} uninstrumented runs; "
          f"'prof' = profile pass (tracemalloc on); rows appended to {history}")
    with rep:
        rep.table("Per pipe model and tree size", rows, columns=[
            ("case", "Case", None), ("n_v", "Unknowns", None),
            ("inst", "Instantiate [s]", "{:.2f}"), ("init", "Initialise [s]", "{:.2f}"),
            ("solve", "5 steps [s]", "{:.3f}"), ("cold", "Cold instantiate [s]", "{:.2f}"),
            ("rss", "Peak RSS [MB] (profile)", "{:.0f}"),
            ("heap", "Python heap [MB] (profile)", "{:.1f}"),
            ("leaf", "Leaf outflow [g/s]", "{:.4f}"), ("error", "Error", None)],
            note=f"Timing pass: median of {args.repeats} run(s). Raw rows: `{history}`.")
        for mode in args.modes:
            mr = [r for r in rows if r["mode"] == mode]
            bad = [f"{r['pipes']} pipes: {r['error']}" for r in mr if r["error"]]
            rep.check(f"{mode}: solves at every size", not bad, "; ".join(bad) or
                      f"{len(mr)} size(s)")
        by = {(r["mode"], r["pipes"]): r for r in rows if not r["error"]}
        for (mode, pipes), r in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
            if mode == "static" and ("straight", pipes) in by:
                a, b = by[("straight", pipes)]["leaf"], r["leaf"]
                rep.check(f"segmented static matches the straight engine ({pipes} pipes)",
                          abs(a - b) <= 1e-6 * abs(a), f"{b:.6f} vs {a:.6f} g/s")
        rep.check("same answer in every pass (leaf-flow hash)",
                  all(r["hash_ok"] for r in rows if not r["error"]),
                  f"{sum(not r['error'] for r in rows)} run(s)")
        ok = [r for r in rows if not r["error"]]
        if ok:
            big = max(ok, key=lambda r: (r["pipes"] or 0, r["mode"] == "straight"))
            rep.metric(f"instantiate, {big['pipes']} pipes ({big['mode']})", big["inst"], "s", "{:.2f}")
            rep.metric(f"5 steps, {big['pipes']} pipes ({big['mode']})", big["solve"], "s", "{:.3f}")


if __name__ == "__main__":
    main()
