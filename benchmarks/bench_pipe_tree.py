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
    """A small set of robust steady-state numbers + a hash of every leaf m_dot_out."""
    record = system.record
    state = np.asarray(record["state"])
    names = list(record["vars_names"])

    def trace_last(suffix):
        idx = next(i for i, n in enumerate(names) if n.endswith(suffix))
        return float(state[-1, idx])

    leaf_m_dot = sorted(
        float(state[-1, i])
        for i, n in enumerate(names)
        if n.endswith(".pipe.m_dot_out") and ".child_" in n and (n.count(".child_") == system.N)
    )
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


def run_child(size: dict) -> None:
    """One size, one pass (called in a fresh process by the parent)."""
    import contextlib
    import io

    from hydrogen import CoolPropMedium
    from tutorials.pipe_tree import TreeSystem, _bernoulli_warm_start

    with child() as b:
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink):
            medium = CoolPropMedium("Air", disable_warnings=True)
            system = TreeSystem(medium, **size)
            n_pipes, n_splitters, n_outlets = system.topology()
            with b.phase("instantiate"):
                system.instantiate(aditional_modules=system.medium.modules,
                                   max_remove_trival_passes=4)
            warm_m_dot = _bernoulli_warm_start(system)
            for var in system.active_vars_references:
                full = getattr(var, "full_name", "")
                if (full.endswith(".m_dot_in") or full.endswith(".m_dot_out")
                        or ".m_dot_out_" in full):
                    depth = full.count(".child_")
                    var.value = warm_m_dot / (system.K ** depth)
            with b.phase("initialise"):
                system.initialise(relaxation=0.5, max_iter=400)
            with b.phase("solve5"):
                for _ in range(5):
                    system.solve_dae_step(0.05)
                    system.next_step()
        b.put("n_pipes", n_pipes)
        b.put("n_splitters", n_splitters)
        b.put("n_outlets", n_outlets)
        for k, v in _state_fingerprint(system).items():
            b.put(k, v)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sizes", type=int, nargs="+", default=list(range(len(SIZES))),
                    help="indices into SIZES")
    add_pass_args(ap)
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["child"]:
        run_child(dict(N=int(argv[1]), K=int(argv[2]), M=int(argv[3])))
        return
    args = ap.parse_args(argv)

    from benchmarks._report import results_dir
    history = results_dir() / "bench_pipe_tree.jsonl"      # raw per-pass rows
    prof_dir = results_dir() / "bench_pipe_tree_prof" if args.cprofile else None
    passes = passes_from(args)

    from benchmarks._report import Report
    rep = Report("bench_pipe_tree", "Pipe tree: instantiate, initialise and solve cost",
                 purpose="Binary trees of air pipes (N levels, K branches, M segments "
                         "per pipe) from `tutorials/pipe_tree.py`.  Each size runs in "
                         "fresh processes: a timing pass (median of uninstrumented "
                         "runs), optionally a cold-cache pass, and a profile pass "
                         "(tracemalloc, peak RSS) reported separately.  The leaf-flow "
                         "hash checks the answer does not change between runs.",
                 config={"sizes": [SIZES[k] for k in args.sizes], "repeats": args.repeats,
                         "passes": list(passes)})
    rows = []
    print(f"{'pipes':>5} {'n_v':>5} | {'inst':>7} {'init':>6} {'5 steps':>8} | "
          f"{'cold inst':>9} | {'prof inst':>9} {'RSS':>6} {'py heap':>7} | hash")
    for k in args.sizes:
        size = SIZES[k]
        res = run_passes(python_cmd(__file__, "child", size["N"], size["K"], size["M"]),
                         config=dict(size), passes=passes, repeats=args.repeats,
                         history=history, cprofile_dir=prof_dir)
        t = res["timing"]
        c = res.get("cold", {})
        pr = res.get("profile", {})

        def f(row, key, fmt="{:.2f}"):
            v = row.get(key)
            return fmt.format(v) if isinstance(v, (int, float)) else "-"
        print(f"{t['n_pipes']:>5} {t['n_vars_active']:>5} | {f(t, 't_instantiate'):>7} "
              f"{f(t, 't_initialise'):>6} {f(t, 't_solve5', '{:.3f}'):>8} | "
              f"{f(c, 't_instantiate'):>9} | {f(pr, 't_instantiate'):>9} "
              f"{f(pr, 'peak_rss_mb', '{:.0f}'):>6} {f(pr, 'py_heap_peak_mb', '{:.1f}'):>7} | "
              f"{t['leaf_m_dot_hash']}", flush=True)
        rows.append({"pipes": t["n_pipes"], "n_v": t["n_vars_active"],
                     "inst": t.get("t_instantiate"), "init": t.get("t_initialise"),
                     "solve": t.get("t_solve5"), "cold": c.get("t_instantiate"),
                     "rss": pr.get("peak_rss_mb"), "heap": pr.get("py_heap_peak_mb"),
                     "hash": t["leaf_m_dot_hash"],
                     "hash_ok": all(r.get("leaf_m_dot_hash") == t["leaf_m_dot_hash"]
                                    for r in res.values())})
    print(f"\ntimes in s: timing pass = median of {args.repeats} uninstrumented runs; "
          f"'prof' = profile pass (tracemalloc on); rows appended to {history}")
    with rep:
        rep.table("Per tree size", rows, columns=[
            ("pipes", "Pipes", None), ("n_v", "Unknowns", None),
            ("inst", "Instantiate [s]", "{:.2f}"), ("init", "Initialise [s]", "{:.2f}"),
            ("solve", "5 steps [s]", "{:.3f}"), ("cold", "Cold instantiate [s]", "{:.2f}"),
            ("rss", "Peak RSS [MB] (profile)", "{:.0f}"),
            ("heap", "Python heap [MB] (profile)", "{:.1f}"), ("hash", "Leaf-flow hash", None)],
            note=f"Timing pass: median of {args.repeats} run(s). Raw rows: `{history}`.")
        rep.check("same answer in every pass (leaf-flow hash)",
                  all(r["hash_ok"] for r in rows), f"{len(rows)} size(s)")
        if rows:
            rep.metric(f"instantiate, {rows[-1]['pipes']} pipes", rows[-1]["inst"], "s", "{:.2f}")
            rep.metric(f"5 steps, {rows[-1]['pipes']} pipes", rows[-1]["solve"], "s", "{:.3f}")


if __name__ == "__main__":
    main()
