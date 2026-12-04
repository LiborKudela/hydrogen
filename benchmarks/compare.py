"""Compare the latest benchmark reports with a committed baseline.

    python benchmarks/compare.py                 # compare, write COMPARE.md, exit 1 on regressions
    python benchmarks/compare.py --threshold 0.4 # slowdown tolerance (default 0.25 = 25 %)
    python benchmarks/compare.py --update        # make the latest reports the new baseline
    python benchmarks/compare.py --only bench_pipe_tree fem_scaling

Reads ``local_results/benchmarks/<name>/latest.json`` (written by
`benchmarks/_report.py`) and ``benchmarks/baseline.json``.  Flags:

* **regression**: status got worse (pass -> fail / error), a check that passed
  now fails, or a time got slower than the threshold -- key results with a
  time unit (s, ms, us) and table columns whose header names a time unit,
  matched by the table title and the row's first column;
* **changed**: other numbers that moved by more than ``--rtol`` (iteration
  counts, errors, sizes) -- reported, not failing;
* **new / missing**: benchmarks, results or rows present on one side only.

Timings are machine dependent: keep one baseline per machine (``--baseline``)
and compare runs of the same kind (pytest smoke sizes vs full sizes).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks._report import results_dir  # noqa: E402

_TIME = re.compile(r"\[(s|ms|us|µs)(/[^\]]*)?\]|\b(s|ms)/step\b")
_ORDER = {"pass": 0, "ran": 0, "skipped": 0, "fail": 1, "error": 2}


def _latest():
    out = {}
    for p in sorted(results_dir().glob("*/latest.json")):
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        out[d["name"]] = d
    return out


def _slim(d):
    """What the baseline keeps of a report."""
    return {
        "status": d.get("status"), "commit": d.get("commit"), "time": d.get("time"),
        "source": d.get("source"), "cpu": d.get("cpu"),
        "metrics": {m["label"]: {"value": m["value"], "unit": m.get("unit", "")}
                    for m in d.get("metrics", []) if isinstance(m.get("value"), (int, float))},
        "checks": {c["label"]: c["ok"] for c in d.get("checks", [])},
        "tables": {t["title"]: t["rows"] for t in d.get("tables", [])},
    }


def _is_time(label_or_unit):
    return bool(_TIME.search(label_or_unit)) or label_or_unit.strip() in ("s", "ms", "us", "µs")


_TIME_KEYS = {"wall", "inst", "init", "solve", "run", "step", "ramp", "cold", "ms",
              "inst_off", "inst_on", "collect"}


def _is_time_key(col):
    return (col in _TIME_KEYS or col.startswith("t_") or col.endswith("_ms")
            or col.endswith("_s") or _is_time(col))


def _row_key(rows):
    """First column whose values identify the rows (None: match by position)."""
    for col in rows[0]:
        vals = [str(r.get(col)) for r in rows]
        if len(set(vals)) == len(vals):
            return col
    return None


def _rel(new, old):
    if old == 0:
        return float("inf") if new != 0 else 0.0
    return (new - old) / abs(old)


def compare_one(name, new, old, threshold, rtol):
    reg, chg = [], []
    if _ORDER.get(new["status"], 0) > _ORDER.get(old.get("status"), 0):
        reg.append(f"status {old.get('status')} -> {new['status']}")
    for label, ok in new["checks"].items():
        was = old.get("checks", {}).get(label)
        if was is True and not ok:
            reg.append(f"check now fails: {label}")
        elif was is None and not ok:
            reg.append(f"new check fails: {label}")
    for label, m in new["metrics"].items():
        o = old.get("metrics", {}).get(label)
        if o is None:
            chg.append(f"new result: {label} = {m['value']:.4g} {m['unit']}")
            continue
        r = _rel(m["value"], o["value"])
        if _is_time(m["unit"]):
            if r > threshold:
                reg.append(f"{label}: {o['value']:.4g} -> {m['value']:.4g} {m['unit']} "
                           f"({100 * r:+.0f} %)")
        elif abs(r) > rtol:
            chg.append(f"{label}: {o['value']:.4g} -> {m['value']:.4g} {m['unit']} "
                       f"({100 * r:+.1f} %)")
    for title, rows in new["tables"].items():
        orows = old.get("tables", {}).get(title)
        if orows is None:
            continue
        if not rows:
            continue
        key = _row_key(rows)
        omap = {str(r.get(key)) if key else str(i): r for i, r in enumerate(orows)}
        for i, row in enumerate(rows):
            o = omap.get(str(row.get(key)) if key else str(i))
            if o is None:
                chg.append(f"{title}: new row {key}={row.get(key)}")
                continue
            for col, v in row.items():
                ov = o.get(col)
                if not (isinstance(v, (int, float)) and isinstance(ov, (int, float))) \
                        or isinstance(v, bool):
                    continue
                r = _rel(v, ov)
                where = f"{title} [{key}={row.get(key)}] {col}"
                if _is_time_key(col):
                    if r > threshold and abs(v - ov) > 1e-3:
                        reg.append(f"{where}: {ov:.4g} -> {v:.4g} ({100 * r:+.0f} %)")
                elif abs(r) > rtol:
                    chg.append(f"{where}: {ov:.4g} -> {v:.4g} ({100 * r:+.1f} %)")
    return reg, chg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--baseline", default=str(ROOT / "benchmarks" / "baseline.json"))
    ap.add_argument("--threshold", type=float, default=0.25,
                    help="relative slowdown counted as a regression (default 0.25)")
    ap.add_argument("--rtol", type=float, default=1e-6,
                    help="relative change of non-time numbers reported as changed")
    ap.add_argument("--update", action="store_true", help="write the latest reports as baseline")
    ap.add_argument("--only", nargs="*", help="benchmark names to consider")
    args = ap.parse_args(argv)

    latest = {k: v for k, v in _latest().items() if not args.only or k in args.only}
    base_path = Path(args.baseline)
    if args.update:
        base = json.loads(base_path.read_text()) if base_path.exists() else {}
        base.update({k: _slim(v) for k, v in latest.items()})
        base_path.write_text(json.dumps(base, indent=1, sort_keys=True, default=float) + "\n")
        print(f"baseline updated for {len(latest)} benchmark(s): {base_path}")
        return 0
    if not base_path.exists():
        print(f"no baseline at {base_path}; create one with --update")
        return 2
    base = json.loads(base_path.read_text())
    if args.only:
        base = {k: v for k, v in base.items() if k in args.only}

    lines = ["# Benchmark comparison", "",
             f"Baseline `{base_path.name}`, slowdown threshold {100 * args.threshold:.0f} %.",
             "", "| Benchmark | Result | Details |", "|---|---|---|"]
    n_reg = 0
    for name in sorted(set(latest) | set(base)):
        if name not in latest:
            lines.append(f"| {name} | missing | in the baseline, no latest report |")
            continue
        new = _slim(latest[name])
        if name not in base:
            lines.append(f"| {name} | new | not in the baseline |")
            continue
        reg, chg = compare_one(name, new, base[name], args.threshold, args.rtol)
        n_reg += bool(reg)
        res = "**REGRESSION**" if reg else ("changed" if chg else "same")
        det = "<br>".join(reg + chg) or "–"
        lines.append(f"| {name} | {res} | {det} |")
    text = "\n".join(lines) + "\n"
    out = results_dir() / "COMPARE.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"written: {out}")
    return 1 if n_reg else 0


if __name__ == "__main__":
    sys.exit(main())
