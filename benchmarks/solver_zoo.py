"""Solver zoo: stiff ODE / DAE problems from other domains, each in its own
process under a guard (`benchmarks/zoo/`).

The pipe benchmarks all share one numerical character; these problems
(chemical kinetics, atmospheric chemistry, plant physiology, oscillators,
an electrical circuit with a singular mass matrix) have published reference
solutions, so every solver change can be judged on accuracy AND cost --
steps, rejections, Newton iterations, wall time -- outside the pipe world.

    python -m benchmarks.solver_zoo                       # quick tier, all problems
    python -m benchmarks.solver_zoo --tier full --jobs 7  # full intervals, parallel
    python -m benchmarks.solver_zoo --only rober hires --strategy richardson

Each problem runs in a child process killed after `zoo.core.KILL_S` (a stuck
native call cannot hang the run); inside, `hydrogen.guard` stops a run that
goes wrong with the reason.  `--jobs` is capped at 30 (shared cluster).
Exit code 1 when a problem regresses against `zoo.core.EXPECT`.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:               # run as `python benchmarks/solver_zoo.py`
    sys.path.insert(0, str(ROOT))
MAX_JOBS = 30                      # never more on the shared cluster
TAG = "ZOO_RESULT "


def _child(name, tier, strategy):
    from benchmarks.zoo.core import run_problem
    res = run_problem(name, tier, strategy)
    print(TAG + json.dumps(res), flush=True)


def _launch(name, tier, strategy, kill_s):
    cmd = [sys.executable, "-W", "ignore", "-m", "benchmarks.solver_zoo",
           "--child", name, "--tier", tier, "--strategy", strategy]
    env = dict(os.environ, HYDROGEN_THREADS=os.environ.get("HYDROGEN_THREADS", "1"))
    t0 = time.perf_counter()
    try:
        cp = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True,
                            text=True, timeout=kill_s)
    except subprocess.TimeoutExpired:
        return {"problem": name, "tier": tier, "strategy": strategy,
                "status": "tripped", "reason": f"killed after {kill_s:.0f} s "
                "(hard timeout: stuck outside the guarded loop)",
                "total_s": round(time.perf_counter() - t0, 3)}
    for line in cp.stdout.splitlines():
        if line.startswith(TAG):
            return json.loads(line[len(TAG):])
    tail = (cp.stderr or cp.stdout).strip().splitlines()[-5:]
    return {"problem": name, "tier": tier, "strategy": strategy,
            "status": "error", "reason": f"child exit {cp.returncode}: "
            + " | ".join(tail), "total_s": round(time.perf_counter() - t0, 3)}


def run_all(names, tier, strategy, jobs):
    from benchmarks.zoo.core import KILL_S, judge
    jobs = max(1, min(int(jobs), MAX_JOBS, len(names)))
    results = {}
    with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = {ex.submit(_launch, n, tier, strategy, KILL_S[tier]): n for n in names}
        for fut in cf.as_completed(futs):
            r = fut.result()
            ok, verdict = judge(r)
            r["ok"], r["verdict"] = ok, verdict
            results[r["problem"]] = r
            dig = r.get("digits")
            print(f"{r['problem']:9s} {verdict:20s} {r.get('total_s', 0):6.2f} s  "
                  f"steps {r.get('steps', '-')!s:>5}  rej {r.get('rejections', '-')!s:>4}  "
                  f"newton {r.get('newton_iters', '-')!s:>6}  "
                  f"digits {'-' if dig is None else f'{dig:.2f}'}"
                  + (f"  [{r['reason']}]" if r.get("reason") else ""), flush=True)
    return [results[n] for n in names]


def main(argv=None):
    from benchmarks.zoo.problems import PROBLEMS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", choices=("quick", "full"), default="quick")
    ap.add_argument("--only", nargs="*", default=None, choices=sorted(PROBLEMS))
    ap.add_argument("--strategy", default="tr_bdf2")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1,
                    help=f"parallel processes (capped at {MAX_JOBS})")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child:
        _child(a.child, a.tier, a.strategy)
        return 0
    names = a.only or list(PROBLEMS)
    from benchmarks._report import Report
    with Report("solver_zoo", f"Solver zoo: stiff test-set problems ({a.tier} tier)",
                purpose="Stiff ODE / DAE problems from the Bari IVP test set "
                        "(chemistry, biology, oscillators, an electrical circuit), "
                        "each under a run guard, against published / SciPy "
                        "Radau references: accuracy and cost outside the pipe "
                        "benchmarks.",
                config={"tier": a.tier, "strategy": a.strategy, "jobs": a.jobs,
                        "problems": names}) as rep:
        t0 = time.perf_counter()
        rows = run_all(names, a.tier, a.strategy, a.jobs)
        rep.table("Problems", [{**r, "title": PROBLEMS[r["problem"]].title,
                                "domain": PROBLEMS[r["problem"]].domain} for r in rows],
                  columns=[("problem", "Problem", None), ("domain", "Domain", None),
                           ("verdict", "Verdict", None), ("digits", "Digits", "{:.2f}"),
                           ("steps", "Steps", None), ("rejection_rate", "Rejected", "{:.0%}"),
                           ("iters_per_step", "Newton/step", "{:.1f}"),
                           ("newton_iters", "Newton", None),
                           ("total_s", "Wall [s]", "{:.2f}"), ("reason", "Note", None)])
        for r in rows:
            name = r["problem"]
            rep.check(f"{name}: {r['verdict']}", r["ok"], r.get("reason", ""))
            if r.get("digits") is not None:
                rep.metric(f"{name}: correct digits", r["digits"], "", "{:.2f}")
            for key, label in (("steps", "steps"), ("rejections", "rejected steps"),
                               ("newton_iters", "Newton iterations")):
                if r.get(key) is not None:
                    rep.metric(f"{name}: {label}", r[key])
        rep.text(f"Wall time {time.perf_counter() - t0:.1f} s with "
                 f"{min(a.jobs, MAX_JOBS, len(names))} parallel processes.")
        bad = [r["problem"] for r in rows if not r["ok"]]
        if bad:
            print("REGRESSIONS:", ", ".join(bad), flush=True)
        return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
