"""Ad-hoc benchmark: damped Newton vs. backtracking line search.

Compares the solver with `line_search=False` (fixed `relaxation` damping) against
`line_search=True` (feasibility-guarded backtracking) on the two_phase_boiler in
two regimes:

  * pure single-phase liquid (no dome)  -> measures the *overhead* of the line
    search when the full step is always feasible (it should be ~free in iters,
    paying only for extra residual evals).
  * crossing the boiling dome to steam  -> measures *robustness* (does it cross
    at all?) and the cost to do so.

Not committed / not a pytest: run directly.
"""
import sys
import time
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import tutorials.two_phase_boiler as B  # noqa: E402
from hydrogen import CoolPropMedium
import CoolProp.CoolProp as CP

B.WATER = CoolPropMedium(B.FLUID, disable_warnings=True, backend="BICUBIC&HEOS")
B.N = 4
WATER, P_OP, T_IN, N, M_FLOW = B.WATER, B.P_OP, B.T_IN, B.N, B.M_FLOW

HF = CP.PropsSI("H", "P", P_OP, "Q", 0, "Water")
HG = CP.PropsSI("H", "P", P_OP, "Q", 1, "Water")
H_IN = WATER.eval_h_pT(P_OP, T_IN)
Q_DRY = M_FLOW * (HG - H_IN)  # wall heat needed to reach saturated vapour


def _instrument(system):
    """Wrap eval_residuals to count residual evaluations."""
    counter = {"resid": 0}
    orig = system.eval_residuals

    def counting(vars):
        counter["resid"] += 1
        return orig(vars)

    system.eval_residuals = counting
    return counter


def run(name, *, multiphase, relaxation, n_ramp, line_search, q_factor,
        ls_grow=2.0):
    system = B.Boiler(multiphase=multiphase)
    # Silence the instantiation chatter for a clean table.
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        system.instantiate(aditional_modules=WATER.modules,
                           max_remove_trival_passes=5)
        system.initialise(n=1, tol=1e-3, max_iter=400, line_search=line_search)

    counter = _instrument(system)
    names = list(system.record["vars_names"])
    i_h = next(i for i, n in enumerate(names)
               if n.endswith(f".pipe_segment_{N - 1}.h_out"))

    q_max = q_factor * Q_DRY
    total_iters = 0
    x_max = -1.0
    ok = 0
    fail = None
    t0 = time.perf_counter()
    for k in range(1, n_ramp + 1):
        q = q_max * k / n_ramp
        for i in range(N):
            system[f"heat_{i}"]["Q_flow"].set_value(q / N)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                # Drive custom_solve directly so we can sweep `ls_grow`
                # (solve_dae_step keeps the shipped default).
                system.set_dt(1.0)
                system.set_t(system.get_t_value() + 1.0)
                system.custom_solve(tol=1e-3, max_iter=400,
                                    relaxation=relaxation,
                                    line_search=line_search, ls_grow=ls_grow,
                                    raise_on_no_convergence=True)
                system.next_step()
            ok = k
            total_iters += int(system._last_solve_iters)
            h = float(np.asarray(system.record["state"][-1])[i_h])
            x_max = max(x_max, (h - HF) / (HG - HF))
        except Exception as e:  # noqa: BLE001
            fail = type(e).__name__
            break
    wall = time.perf_counter() - t0

    status = "STEAM" if x_max > 1.0 else ("dome" if x_max > 0 else "liquid")
    if fail:
        status = f"BROKE@x={x_max:.2f}"
    grow = "inf" if ls_grow == np.inf else f"{ls_grow:g}"
    print(f"{name:34} | LS={str(line_search):5} relax={relaxation:<4} "
          f"grow={grow:<3} ramp={n_ramp:<4} | steps {ok:>3}/{n_ramp:<3} | "
          f"iters {total_iters:>5} | resid {counter['resid']:>6} | "
          f"{wall:6.2f}s | x_max {x_max:6.3f} | {status}")
    return dict(ok=ok, iters=total_iters, resid=counter["resid"], wall=wall,
                x_max=x_max, fail=fail)


CASES = [
    ("liquid", "liquid: damped Newton",          dict(relaxation=1.0, n_ramp=20, line_search=False, q_factor=0.18)),
    ("liquid", "liquid: line search grow=2",     dict(relaxation=1.0, n_ramp=20, line_search=True,  q_factor=0.18, ls_grow=2.0)),
    ("liquid", "liquid: line search grow=inf",   dict(relaxation=1.0, n_ramp=20, line_search=True,  q_factor=0.18, ls_grow=np.inf)),
    ("dome", "dome: full step, NO globalization", dict(relaxation=1.0, n_ramp=60, line_search=False, q_factor=1.3)),
    ("dome", "dome: manual damping (coarse ramp)", dict(relaxation=0.2, n_ramp=60, line_search=False, q_factor=1.3)),
    ("dome", "dome: manual damping (fine ramp)",   dict(relaxation=0.2, n_ramp=150, line_search=False, q_factor=1.3)),
    ("dome", "dome: line search grow=2  (coarse)", dict(relaxation=1.0, n_ramp=60, line_search=True, q_factor=1.3, ls_grow=2.0)),
    ("dome", "dome: line search grow=inf(coarse)", dict(relaxation=1.0, n_ramp=60, line_search=True, q_factor=1.3, ls_grow=np.inf)),
    ("dome", "dome: line search grow=2  (fine)",   dict(relaxation=1.0, n_ramp=150, line_search=True, q_factor=1.3, ls_grow=2.0)),
]


def main():
    from benchmarks._report import Report
    with Report("bench_line_search", "Newton globalisation: line search vs damping",
                purpose="A boiler pipe heated in a quasi-steady ramp.  Regime 1 "
                        "stays subcooled (the overhead of the line search when "
                        "every full step is feasible); regime 2 boils through the "
                        "dome to superheated steam (robustness: full Newton steps "
                        "overshoot the density cliff).") as rep:
        rows = []
        for regime, name, kw in CASES:
            if name == CASES[0][1] or (regime == "dome" and rows and rows[-1]["regime"] == "liquid"):
                print("=" * 132)
                print("REGIME 1 -- strictly subcooled liquid" if regime == "liquid"
                      else "REGIME 2 -- cross the boiling dome to superheated steam")
                print("-" * 132)
            r = run(name, multiphase="HEM", **kw)
            g = kw.get("ls_grow", 2.0)
            rows.append({"regime": regime, "name": name,
                         "ls": "yes" if kw["line_search"] else "no",
                         "relax": kw["relaxation"],
                         "grow": "inf" if g == np.inf else g,
                         "done": f"{r['ok']}/{kw['n_ramp']}", "iters": r["iters"],
                         "resid": r["resid"], "wall": r["wall"], "x_max": r["x_max"],
                         "result": ("broke (" + r["fail"] + ")") if r["fail"] else
                                   ("steam" if r["x_max"] > 1 else
                                    "two-phase" if r["x_max"] > 0 else "liquid")})
        print("=" * 132)
        cols = [("name", "Case", None), ("ls", "Line search", None),
                ("relax", "Relaxation", None), ("grow", "ls_grow", None),
                ("done", "Ramp steps done", None), ("iters", "Newton its", None),
                ("resid", "Residual evals", None), ("wall", "Wall [s]", "{:.2f}"),
                ("x_max", "Max quality", "{:.3f}"), ("result", "Result", None)]
        rep.table("Regime 1: subcooled liquid (overhead)",
                  [r for r in rows if r["regime"] == "liquid"], cols)
        rep.table("Regime 2: through the dome to steam (robustness)",
                  [r for r in rows if r["regime"] == "dome"], cols)
        ls_dome = [r for r in rows if r["regime"] == "dome" and r["ls"] == "yes"]
        rep.check("every line-search run reaches superheated steam",
                  all(r["result"] == "steam" for r in ls_dome),
                  ", ".join(f"{r['name']}: {r['result']}" for r in ls_dome))
        liq = [r for r in rows if r["regime"] == "liquid"]
        rep.metric("line-search overhead in the liquid regime (wall, grow=2 vs damped)",
                   liq[1]["wall"] / liq[0]["wall"] if liq[0]["wall"] else float("nan"),
                   "x", "{:.2f}")


if __name__ == "__main__":
    main()
