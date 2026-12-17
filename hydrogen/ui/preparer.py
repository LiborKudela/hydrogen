"""Slow work of components done in the background while the user edits.

Some components need something before they can run that takes a while and is
kept: a mesh, or data from an online service.  `Preparer` keeps one
`PrepareJob` per such component.  Changed parameters start a new job at once and
kill one for the old ones.  The result is in the cache when the model is run."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
from pathlib import Path

from ..service.prepare_job import FAILED
from .qt import QtCore, Signal

__all__ = ["Preparer", "PrepareJob", "result_file"]

#: meshes kept for showing
MESHES_KEPT = 12

#: what a message means: (pattern, text to show, progress from, to).  The
#: shares are typical; only gmsh's own percentages move within them.
_STAGES = [(re.compile(p), text, a, b) for p, text, a, b in (
    (r"Downloading from", "Downloading", 0.2, 1.0),
    (r"Loading the FEM", "Loading", 0.0, 0.03),
    (r"Waiting for", "Waiting for another mesher", 0.03, 0.03),
    (r"Making the geometry", "Geometry", 0.03, 0.08),
    (r"Meshing 1D", "Meshing edges", 0.08, 0.2),
    (r"Meshing 2D", "Meshing surfaces", 0.2, 0.4),
    (r"Meshing 3D", "Meshing volumes", 0.4, 0.75),
    (r"Optimizing mesh", "Improving elements", 0.75, 0.8),
    (r"Saving the mesh", "Saving", 0.8, 0.88),
    (r"Reading the mesh", "Reading", 0.88, 0.97),
    (r"Writing the preview", "Reading", 0.97, 1.0))]
_PERCENT = re.compile(r"\[\s*(\d+)%\]")
_NODES = re.compile(r"It\. (\d+) -")


def result_file(spec):
    """Where the result for the one component in ``spec`` is kept.  The name is
    made from what it depends on, so other parameters have another file."""
    from ..plotting import local_results_path
    from .introspect import _build
    (component,) = spec["components"].values()
    built = _build(component["type"], component.get("medium"), component.get("params"))
    if hasattr(built, "prepared_file"):
        return built.prepared_file()
    depends = getattr(built, "mesh_kwargs", None)
    # a component that does not say gets a new mesh for any changed parameter
    depends = depends() if depends is not None else component
    version = getattr(built, "MESH_VERSION", 1)
    # ("copies": what a stored mesh holds changed once)
    text = json.dumps([component["type"], version, depends, "copies"], sort_keys=True, default=repr)
    name = hashlib.sha1(text.encode()).hexdigest()[:16] + ".npz"
    return Path(local_results_path("fem_meshes/previews", name))


class PrepareJob:
    """One mesh or download: ``status`` is "running", "done", "failed" or "stopped"."""

    #: the program that does it: gets the spec on stdin and the file's name
    MODULE = "hydrogen.service.prepare_job"

    def __init__(self, file, spec):
        self.file, self.spec = file, spec
        self.status = "done" if file.exists() else "running"
        self.stage, self.progress, self.error = "Starting", 0.0, ""
        self.log: list[str] = []
        self._share = (0.0, 0.0)
        self._proc = None

    def _take(self, line):
        """Learn from one line of the mesher."""
        self.log.append(line)
        if line.startswith(FAILED):
            self.error = line[len(FAILED):].strip()
            return
        for pattern, text, a, b in _STAGES:
            if pattern.search(line):
                self.stage, self._share = text, (a, b)
                self.progress = max(self.progress, a)
                return
        a, b = self._share
        if got := _PERCENT.search(line):
            part = int(got[1]) / 100.0
        elif got := _NODES.search(line):     # how many there will be is not known
            part = 1.0 - math.exp(-int(got[1]) / 20000.0)
        else:
            return
        self.progress = max(self.progress, a + part * (b - a))

    def _start(self, on_line, on_end):
        self._proc = subprocess.Popen(
            [sys.executable, "-u", "-m", self.MODULE, str(self.file)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=True)          # its own group, to be killed as one

        def follow(proc):
            try:
                proc.stdin.write(json.dumps(self.spec).encode())
                proc.stdin.close()
            except OSError:
                pass
            # (text mode would also end lines at \r, but only in whole blocks)
            for raw in proc.stdout:
                for text in re.split(r"[\r\n]+", raw.decode(errors="replace")):
                    if text.strip():
                        on_line(self, re.sub(r"^Info\s+:\s*", "", text.rstrip()))
            on_end(self, proc.wait())

        threading.Thread(target=follow, args=(self._proc,), daemon=True,
                         name="hydrogen-mesh-job").start()

    def stop(self):
        if self.status == "running":
            self.status = "stopped"
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (AttributeError, OSError):     # no process groups here, or gone
                proc.kill()


class Preparer(QtCore.QObject):
    """The jobs of the components on the canvas."""

    #: a component's job is new, went on or ended
    changed = Signal(object)
    _line = Signal(object, str)
    _end = Signal(object, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._jobs: dict = {}
        self._line.connect(self._on_line)
        self._end.connect(self._on_end)

    def job(self, node) -> PrepareJob | None:
        return self._jobs.get(node)

    def update(self, node, spec) -> PrepareJob:
        """See to it that there is, or soon will be, what ``node`` needs, as
        ``spec`` describes it."""
        file, old = result_file(spec), self._jobs.get(node)
        if old is not None and old.file == file and (
                old.status == "running" or old.status == "done" and file.exists()):
            return old
        if old is not None:
            old.stop()
        job = self._jobs[node] = PrepareJob(file, spec)
        if job.status == "running":
            job._start(self._send_line, self._send_end)
        self.changed.emit(node)
        return job

    def keep_only(self, nodes):
        """Stop the jobs of components that are gone."""
        for node in [n for n in self._jobs if n not in nodes]:
            self._jobs.pop(node).stop()

    def shutdown(self):
        self.keep_only(())

    # (called on a job's thread)
    def _send_line(self, job, text):
        try:
            self._line.emit(job, text)
        except RuntimeError:                 # the window is gone
            job.stop()

    def _send_end(self, job, code):
        try:
            self._end.emit(job, code)
        except RuntimeError:
            pass

    def _node_of(self, job):
        """The component a job is still wanted for."""
        return next((n for n, j in self._jobs.items() if j is job), None)

    def _on_line(self, job, text):
        node = self._node_of(job)
        if node is not None:
            job._take(text)
            self.changed.emit(node)

    def _on_end(self, job, code):
        node = self._node_of(job)
        if node is None or job.status != "running":
            return
        if code == 0 and job.file.exists():
            job.status, job.progress = "done", 1.0
            if job.file.suffix == ".npz":    # (downloads are small, and kept)
                kept = sorted(job.file.parent.glob("*.npz"),
                              key=lambda p: -p.stat().st_mtime)
                for old in kept[MESHES_KEPT:]:
                    old.unlink(missing_ok=True)
        else:
            job.status = "failed"
            job.error = job.error or "\n".join(job.log[-3:]) or f"exit code {code}"
        self.changed.emit(node)
