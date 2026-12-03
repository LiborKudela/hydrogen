"""Benchmark results: a human-readable Markdown report plus machine-readable
history, kept for every run (also under pytest).

Each benchmark script fills a `Report` and saves it:

    with Report("bench_blt", "BLT on/off", purpose="...", config={...}) as rep:
        rep.table("Solve time", rows, columns=[("workload", "Workload", "{}"),
                                               ("t_off", "BLT off [s]", "{:.3f}")])
        rep.metric("pipe tree speed-up", 2.3, "x")
        rep.check("same answer with BLT on and off", ok, "fingerprint ...")

On exit (also on an exception, recorded as an error) it writes, under
``local_results/benchmarks/`` (``HYDROGEN_BENCH_RESULTS`` overrides):

* ``<name>/latest.md``             -- the report of the latest run;
* ``<name>/runs/<time>.md``        -- every run's report;
* ``<name>/latest.json``           -- the same content as data;
* ``<name>/reports.jsonl``         -- one line per run (metrics, checks,
  tables, machine, commit) for trends;
* ``README.md``                    -- one summary table over all benchmarks
  (latest run of each: status, headline numbers, link to the report).

Results live outside the per-test ``HYDROGEN_LOCAL_RESULTS`` sandbox, so a
``pytest -m benchmarks`` run keeps them; such runs are marked ``pytest`` in
the source column.
"""

from __future__ import annotations

import json
import math
import os
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def results_dir() -> Path:
    return Path(os.environ.get("HYDROGEN_BENCH_RESULTS",
                               ROOT / "local_results" / "benchmarks"))


def _fmt(v, fmt=None):
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float) and not math.isfinite(v):
        return "–" if math.isnan(v) else ("∞" if v > 0 else "-∞")
    if fmt:
        try:
            return fmt.format(v)
        except (ValueError, TypeError):
            return str(v)
    if isinstance(v, float):
        a = abs(v)
        if a == 0:
            return "0"
        if a >= 1e5 or a < 1e-3:
            return f"{v:.3e}"
        return f"{v:.4g}"
    return str(v)


def _md_cell(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


class Report:
    def __init__(self, name, title, purpose="", config=None):
        self.name = name
        self.title = title
        self.purpose = purpose
        self.config = dict(config or {})
        self.sections = []          # ("table"|"text"|"figure", payload)
        self.metrics = []           # dicts: label, value, unit, text, note
        self.checks = []            # dicts: label, ok, detail
        self.error = None
        self.skipped = None
        self._t0 = time.time()
        self.saved_to = None

    # -- content -------------------------------------------------------------
    def table(self, title, rows, columns=None, note=""):
        """``rows``: list of dicts.  ``columns``: list of ``(key, header,
        fmt)`` (fmt may be None); default: every key of the first row."""
        rows = [dict(r) for r in rows]
        if columns is None:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            columns = [(k, k, None) for k in keys]
        columns = [(c + (None,) * (3 - len(c)))[:3] if isinstance(c, tuple) else (c, c, None)
                   for c in columns]
        self.sections.append(("table", {"title": title, "rows": rows,
                                        "columns": columns, "note": note}))

    def metric(self, label, value, unit="", fmt=None, note=""):
        self.metrics.append({"label": label, "value": value, "unit": unit,
                             "text": _fmt(value, fmt), "note": note})

    def check(self, label, ok, detail=""):
        self.checks.append({"label": label, "ok": bool(ok), "detail": detail})
        return bool(ok)

    def skip(self, reason):
        """Mark the run as skipped (e.g. an optional dependency is missing)."""
        self.skipped = reason

    def text(self, md):
        self.sections.append(("text", md))

    def figure(self, path, caption=""):
        """Copy the image next to the report (so the report folder is
        self-contained) and show it in the report."""
        import shutil
        src = Path(path)
        dst = results_dir() / self.name / "figures" / src.name
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        except OSError:
            dst = src
        self.sections.append(("figure", {"path": str(dst), "caption": caption}))

    # -- status ----------------------------------------------------------------
    @property
    def status(self):
        if self.error:
            return "error"
        if self.skipped:
            return "skipped"
        if not self.checks:
            return "ran"
        return "pass" if all(c["ok"] for c in self.checks) else "fail"

    # -- context manager ---------------------------------------------------------
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is not None and not isinstance(exc, KeyboardInterrupt):
            self.error = "".join(traceback.format_exception_only(exc_type, exc)).strip()
        self.save()
        return False

    # -- output ------------------------------------------------------------------
    def _markdown(self, info, stamp, duration):
        mark = {"pass": "PASS", "fail": "FAIL", "error": "ERROR", "ran": "ran",
                "skipped": "SKIPPED"}[self.status]
        L = [f"# {self.title}", ""]
        L.append(f"**Status: {mark}** · {stamp} · {duration:.0f} s · commit "
                 f"`{info.get('commit') or '?'}`{' (uncommitted changes)' if info.get('dirty') else ''}"
                 f" · {os.environ.get('HYDROGEN_BENCH_SOURCE', 'manual')} run")
        L.append("")
        if self.purpose:
            L += [self.purpose.strip(), ""]
        if self.error:
            L += ["## Error", "", "```", self.error, "```", ""]
        if self.skipped:
            L += [f"**Skipped:** {self.skipped}", ""]
        if self.config:
            L.append("**Configuration:** " + ", ".join(
                f"{k} = `{_fmt(v)}`" for k, v in self.config.items()))
            L.append("")
        if self.metrics:
            L += ["## Key results", "", "| Result | Value | Note |", "|---|---:|---|"]
            for m in self.metrics:
                val = m["text"] + (f" {m['unit']}" if m["unit"] else "")
                L.append(f"| {_md_cell(m['label'])} | {_md_cell(val)} | {_md_cell(m['note'])} |")
            L.append("")
        if self.checks:
            L += ["## Checks", "", "| Check | Result | Detail |", "|---|---|---|"]
            for c in self.checks:
                L.append(f"| {_md_cell(c['label'])} | {'pass' if c['ok'] else '**FAIL**'} "
                         f"| {_md_cell(c['detail'])} |")
            L.append("")
        for kind, p in self.sections:
            if kind == "text":
                L += [p.strip(), ""]
            elif kind == "figure":
                rel = os.path.relpath(p["path"], results_dir() / self.name)
                L += [f"![{_md_cell(p['caption'])}]({rel})", "",
                      f"*{p['caption']}*" if p["caption"] else "", ""]
            else:
                L += [f"## {p['title']}", ""]
                cols = p["columns"]
                L.append("| " + " | ".join(_md_cell(h) for _, h, _ in cols) + " |")
                L.append("|" + "|".join("---" if i == 0 else "---:" for i in range(len(cols))) + "|")
                for r in p["rows"]:
                    L.append("| " + " | ".join(_md_cell(_fmt(r.get(k), f)) for k, _, f in cols)
                             + " |")
                if p["note"]:
                    L += ["", p["note"]]
                L.append("")
        L += ["---", "", f"Machine: {info.get('cpu', '?')} ({info.get('n_cpu', '?')} CPUs), "
              f"governor `{info.get('governor') or '?'}`, power profile "
              f"`{info.get('power_profile') or '?'}`, Python {info.get('python', '?')}."]
        return "\n".join(L) + "\n"

    def save(self):
        try:
            from _bench import machine_info
        except ImportError:
            from benchmarks._bench import machine_info
        info = machine_info()
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        duration = time.time() - self._t0
        out = results_dir() / self.name
        (out / "runs").mkdir(parents=True, exist_ok=True)
        md = self._markdown(info, stamp, duration)
        (out / "latest.md").write_text(md)
        (out / "runs" / f"{time.strftime('%Y%m%d_%H%M%S')}.md").write_text(md)
        data = {
            "name": self.name, "title": self.title, "status": self.status,
            "time": stamp, "duration_s": duration,
            "source": os.environ.get("HYDROGEN_BENCH_SOURCE", "manual"),
            "config": self.config, "metrics": self.metrics, "checks": self.checks,
            "tables": [{"title": p["title"], "rows": p["rows"]}
                       for k, p in self.sections if k == "table"],
            "error": self.error, **info,
        }
        (out / "latest.json").write_text(json.dumps(data, indent=1, default=float))
        with (out / "reports.jsonl").open("a") as fh:
            fh.write(json.dumps(data, default=float) + "\n")
        write_summary()
        self.saved_to = out / "latest.md"
        print(f"\nreport: {self.saved_to}", flush=True)
        return self.saved_to


def write_summary():
    """``README.md`` over the latest run of every benchmark."""
    root = results_dir()
    rows = []
    for p in sorted(root.glob("*/latest.json")):
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        rows.append(d)
    L = ["# Benchmark results", "",
         "Latest run of each benchmark (generated; see each report for details, "
         "`reports.jsonl` for trends).", "",
         "| Benchmark | Status | Checks | Headline results | Run | Commit |",
         "|---|---|---|---|---|---|"]
    for d in rows:
        n_ok = sum(c["ok"] for c in d.get("checks", []))
        n = len(d.get("checks", []))
        heads = "; ".join(f"{m['label']}: {m['text']}{(' ' + m['unit']) if m['unit'] else ''}"
                          for m in d.get("metrics", [])[:3])
        status = {"pass": "pass", "fail": "**FAIL**", "error": "**ERROR**",
                  "ran": "ran", "skipped": "skipped"}.get(d.get("status"), "?")
        commit = (d.get("commit") or "?") + ("*" if d.get("dirty") else "")
        L.append(f"| [{_md_cell(d['title'])}]({d['name']}/latest.md) | {status} | "
                 f"{n_ok}/{n} | {_md_cell(heads)} | {d['time']} ({d.get('source', '')}, "
                 f"{d.get('duration_s', 0):.0f} s) | `{commit}` |")
    L += ["", "`*` = run with uncommitted changes."]
    (root / "README.md").write_text("\n".join(L) + "\n")
