"""Lines of code over the git history, drawn per area of the repository.

Reads the committed history of one branch straight from the git objects
(`git log`, `git ls-tree`, `git cat-file --batch`).  Nothing is checked out and
the working tree is never looked at, so UNCOMMITTED WORK IS NOT COUNTED.

    pixi run loc-history               # HEAD
    pixi run loc-history --rev main

Writes `docs/plots/loc_history.png` and, beside it, `loc_history.csv` with one
row per commit and area.

How lines are counted
  - Python: every physical line falls in exactly one class, so the classes add
    up to the file length (`wc -l`):
      blank      only whitespace, also inside a string
      comment    only a comment
      docstring  part of a statement that is nothing but a string literal;
                 docstrings are therefore NOT code
      code       everything else, including lines with a trailing comment and
                 multi-line strings used as values
  - Markdown: non-blank lines, reported on their own and never added to code.
  - Every other file type is left out: JSON, CSV, PNG, SVG, lock and config
    files, and shell scripts.

How history is followed
  - First parent only: a merged branch counts once, at its merge commit.
  - Each commit is classified by the paths it had at that time.  A move inside
    one area changes nothing; a move between areas shifts lines from one to the
    other and leaves the total alone.  `examples/` is the former name of
    `tutorials/`, and `solver.py` that of the package, so both are mapped.
"""

from __future__ import annotations

import argparse
import csv
import io
import subprocess
import tokenize
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLASSES = ("code", "docstring", "comment", "blank")
DOCS = "Docs (Markdown)"
OTHER = "Other Python"

# Area -> colour, in stacking order from the bottom.  The order of the hues is
# what keeps neighbours apart for colour-blind readers; do not shuffle it.
AREAS = {
    "Solver core": "#257de0",
    "Components": "#f47230",
    "FEM": "#00b894",
    "UI": "#f2a600",
    "Service, serialization": "#ee7fac",
    "Tests": "#008a17",
    "Benchmarks": "#6a4ce2",
    "Tutorials": "#ec4647",
    OTHER: "#9c9c9c",
}

# First matching prefix wins; what is left of hydrogen/ is the solver core.
PREFIXES = (
    ("hydrogen/components", "Components"),  # also the early components.py
    ("hydrogen/fem/", "FEM"),
    ("hydrogen/ui/", "UI"),
    ("hydrogen/service/", "Service, serialization"),
    ("hydrogen/serialization/", "Service, serialization"),
    ("hydrogen/", "Solver core"),
    ("solver.py", "Solver core"),
    ("tests/", "Tests"),
    ("benchmarks/", "Benchmarks"),
    ("tutorials/", "Tutorials"),
    ("examples/", "Tutorials"),
)

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
N_JUMPS = 5


def area_of(path):
    """Area of a file, or None when its type is not counted."""
    if path.endswith(".md"):
        return DOCS
    if not path.endswith(".py"):
        return None
    for prefix, area in PREFIXES:
        if path.startswith(prefix):
            return area
    return OTHER


def count_python(text):
    """Counter over CLASSES for one Python source."""
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    kind = {}  # line number -> class; a missing line number is blank
    skip = (tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER)
    statement = []

    def close():
        only_string = all(t.type == tokenize.STRING for t in statement)
        for tok in statement:
            for n in range(tok.start[0], tok.end[0] + 1):
                kind[n] = "docstring" if only_string else "code"
        statement.clear()

    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            kind.setdefault(tok.start[0], "comment")
        elif tok.type == tokenize.NEWLINE:
            close()
        elif tok.type not in skip:
            statement.append(tok)
    close()

    counts = Counter()
    for n, line in enumerate(lines, 1):
        # a non-blank line without a token is a lone backslash continuation
        counts[kind.get(n, "code") if line.strip() else "blank"] += 1
    return counts


def count_markdown(text):
    """Non-blank lines are booked as "code"; the area keeps them apart."""
    lines = text.splitlines()
    blank = sum(not line.strip() for line in lines)
    return Counter(code=len(lines) - blank, blank=blank)


class History:
    """Read-only access to the git objects, with counts cached per blob."""

    def __init__(self, root):
        self.root = root
        self.cache = {}
        self.unparsed = set()
        self._cat = subprocess.Popen(
            ["git", "-C", str(root), "cat-file", "--batch"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def close(self):
        self._cat.stdin.close()
        self._cat.stdout.close()
        self._cat.wait()

    def _git(self, *args):
        return subprocess.run(["git", "-C", str(self.root), *args], check=True,
                              stdout=subprocess.PIPE).stdout.decode("utf-8", "replace")

    def commits(self, rev):
        """(hash, date, subject) along the first parents, oldest first."""
        out = self._git("log", "--first-parent", "--reverse",
                        "--format=%H%x09%cI%x09%s", rev, "--")
        for line in out.splitlines():
            sha, date, subject = line.split("\t", 2)
            yield sha, datetime.fromisoformat(date).replace(tzinfo=None), subject

    def files(self, commit):
        """(path, blob hash) of every file of a commit; submodules are skipped."""
        for entry in self._git("ls-tree", "-r", "-z", commit).split("\0"):
            if entry:
                meta, path = entry.split("\t", 1)
                _, kind, blob = meta.split()
                if kind == "blob":
                    yield path, blob

    def _read(self, blob):
        self._cat.stdin.write(blob.encode() + b"\n")
        self._cat.stdin.flush()
        size = int(self._cat.stdout.readline().split()[2])
        data = self._cat.stdout.read(size)
        self._cat.stdout.read(1)  # newline after each object
        text = data.decode("utf-8-sig", "replace")
        return text.replace("\r\n", "\n")

    def count(self, path, blob):
        key = blob, path.endswith(".py")
        if key not in self.cache:
            text = self._read(blob)
            if not key[1]:
                self.cache[key] = count_markdown(text)
            else:
                try:
                    self.cache[key] = count_python(text)
                except (tokenize.TokenError, SyntaxError):
                    # broken source: no docstring detection, all text is code
                    self.unparsed.add(path)
                    self.cache[key] = count_markdown(text)
        return self.cache[key]


def measure(root, rev):
    """Count every commit.  Returns (commits, counts, left out, unparsed).

    `counts[i][area]` is a Counter over CLASSES plus "files"; `left out` counts
    the files of the last commit that are not measured, per extension.
    """
    history = History(root)
    try:
        commits = list(history.commits(rev))
        counts = []
        for sha, _, _ in commits:
            areas = {area: Counter() for area in (*AREAS, DOCS)}
            left_out = Counter()
            for path, blob in history.files(sha):
                area = area_of(path)
                if area is None:
                    left_out[Path(path).suffix or Path(path).name] += 1
                    continue
                areas[area].update(history.count(path, blob))
                areas[area]["files"] += 1
            counts.append(areas)
    finally:
        history.close()
    return commits, counts, left_out, history.unparsed


def write_csv(path, commits, counts):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        # for Markdown, "code" holds the non-blank text lines
        writer.writerow(["commit", "date", "area", "files", *CLASSES])
        for (sha, date, _), areas in zip(commits, counts):
            for area, c in areas.items():
                if c["files"]:
                    writer.writerow([sha[:10], date.isoformat(), area, c["files"],
                                     *(c[k] for k in CLASSES)])


def biggest_jumps(commits, total):
    """Indices of the commits that changed the code total most, oldest first.

    The first commit is the starting point, not a change."""
    delta = np.diff(total, prepend=0)
    return sorted(np.argsort(-np.abs(delta[1:]), kind="stable")[:N_JUMPS] + 1), delta


def _shorten(text, width):
    return text if len(text) <= width else text[:width - 3].rstrip(" ,;:") + "..."


def _style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b5b5b5")
    ax.tick_params(length=0, colors=MUTED, labelsize=10)
    ax.set_axisbelow(True)


def draw(path, commits, counts):
    dates = [date for _, date, _ in commits]
    areas = [a for a in AREAS if any(c[a]["code"] for c in counts)]
    code = np.array([[c[a]["code"] for c in counts] for a in areas])
    docs = np.array([c[DOCS]["code"] for c in counts])
    total = code.sum(axis=0)
    jumps, delta = biggest_jumps(commits, total)

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig = plt.figure(figsize=(13, 8.6), facecolor="white")
    grid = fig.add_gridspec(2, 2, width_ratios=(2.25, 1), height_ratios=(4.2, 1),
                            left=0.065, right=0.95, top=0.855, bottom=0.215,
                            hspace=0.27, wspace=0.42)
    ax = fig.add_subplot(grid[0, 0])
    ax_docs = fig.add_subplot(grid[1, 0], sharex=ax)
    ax_now = fig.add_subplot(grid[:, 1])

    last = {k: sum(counts[-1][a][k] for a in areas) for k in CLASSES}
    fig.text(0.02, 0.955, f"hydrogen: {total[-1]:,} lines of Python code",
             fontsize=18, fontweight="bold")
    fig.text(0.02, 0.92, f"Committed history up to {commits[-1][0][:7]} "
             f"({dates[-1]:%Y-%m-%d}), {len(commits)} commits; uncommitted work is not "
             f"included.  Not counted as code: {last['docstring']:,} docstring, "
             f"{last['comment']:,} comment and {last['blank']:,} blank lines.",
             fontsize=10, color=MUTED)

    # size over time: constant between commits, hence steps; the last value is
    # held a little past its commit, or the final step would have no width
    end = dates[-1] + max((dates[-1] - dates[0]) * 0.015, timedelta(hours=1))
    held = [*dates, end]
    ax.stackplot(held, np.column_stack([code, code[:, -1]]), colors=[AREAS[a] for a in areas], step="post",
                 edgecolor="white", linewidth=0.4)
    ax.set_title("Code lines by area", loc="left", fontsize=12, color=INK)
    ax.set_ylim(0, total.max() * 1.1)
    ax.set_xlim(dates[0], end)
    for number, i in enumerate(jumps, 1):
        ax.annotate(str(number), (dates[i], total[i]), xytext=(-11, 7),
                    textcoords="offset points", ha="center", va="center",
                    fontsize=9, color="white", fontweight="bold", annotation_clip=False,
                    bbox={"boxstyle": "circle,pad=0.25", "fc": INK, "ec": "white"})

    ax_docs.fill_between(held, np.append(docs, docs[-1]), step="post", color="#9c9c9c", linewidth=0)
    ax_docs.set_title(f"Markdown docs, non-blank lines ({docs[-1]:,} now)",
                      loc="left", fontsize=12, color=INK)
    ax_docs.set_ylim(0, max(docs.max(), 1) * 1.1)
    ax_docs.yaxis.set_major_locator(plt.MaxNLocator(3, integer=True))
    locator = mdates.AutoDateLocator(minticks=4, maxticks=9)
    ax_docs.xaxis.set_major_locator(locator)
    ax_docs.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    for axis in (ax, ax_docs):
        _style(axis)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.tick_params(labelbottom=False)

    # current state, in the order of the stack; doubles as the legend
    now = code[:, -1]
    ax_now.barh(areas, now, height=0.55, color=[AREAS[a] for a in areas])
    for y, value in enumerate(now):
        ax_now.annotate(f"{value:,}", (value, y), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=10.5)
    ax_now.set_title("Now, code lines", loc="left", fontsize=12, color=INK)
    _style(ax_now)
    ax_now.spines["bottom"].set_visible(False)
    ax_now.set_xticks([])
    ax_now.set_xlim(0, now.max() * 1.12)
    ax_now.tick_params(axis="y", labelsize=10.5, labelcolor=INK)

    fig.text(0.02, 0.153, "Largest changes in one commit", fontsize=10.5, fontweight="bold")
    for number, i in enumerate(jumps, 1):
        y = 0.153 - 0.0245 * number
        sha, date, subject = commits[i]
        for x, text in ((0.02, str(number)), (0.04, f"{date:%Y-%m-%d}"),
                        (0.125, f"{delta[i]:+,}"), (0.185, sha[:7]),
                        (0.25, _shorten(subject, 100))):
            fig.text(x, y, text, fontsize=10, color=INK if x < 0.18 else MUTED)

    fig.savefig(path, dpi=130)
    plt.close(fig)


def report(commits, counts, left_out, unparsed):
    now = counts[-1]
    print(f"{len(commits)} commits, {commits[0][1]:%Y-%m-%d} to {commits[-1][1]:%Y-%m-%d}, "
          f"last {commits[-1][0][:7]} (uncommitted work is not counted)")
    header = ("files", *CLASSES)
    print(f"{'area':<24}" + "".join(f"{h:>11}" for h in header))
    total = Counter()
    for area in AREAS:
        if now[area]["files"]:
            print(f"{area:<24}" + "".join(f"{now[area][h]:>11,}" for h in header))
            total.update(now[area])
    print(f"{'Python total':<24}" + "".join(f"{total[h]:>11,}" for h in header))
    docs = now[DOCS]
    print(f"{DOCS}: {docs['files']} files, {docs['code']:,} text and {docs['blank']:,} blank lines")
    print("files left out: " + ", ".join(f"{n} {ext}" for ext, n in left_out.most_common()))
    if unparsed:
        print("could not be tokenized, docstrings counted as code: " + ", ".join(sorted(unparsed)))
    totals = np.array([sum(c[a]["code"] for a in AREAS) for c in counts])
    jumps, delta = biggest_jumps(commits, totals)
    print("largest changes in one commit (code lines):")
    for i in jumps:
        sha, date, subject = commits[i]
        print(f"  {date:%Y-%m-%d} {sha[:7]} {delta[i]:+7,}  {subject}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rev", default="HEAD", help="branch or commit to follow (default: HEAD)")
    parser.add_argument("--out", type=Path, default=_PROJECT_ROOT / "docs/plots/loc_history.png",
                        help="picture to write; the CSV goes beside it (default: %(default)s)")
    args = parser.parse_args()

    commits, counts, left_out, unparsed = measure(_PROJECT_ROOT, args.rev)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out.with_suffix(".csv"), commits, counts)
    draw(args.out, commits, counts)
    report(commits, counts, left_out, unparsed)
    print(f"wrote {args.out} and {args.out.with_suffix('.csv').name}")


if __name__ == "__main__":
    main()
