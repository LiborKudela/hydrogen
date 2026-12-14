"""Run a script in a subprocess for the tutorial / benchmark smoke tests.

With ``HYDROGEN_LIVE=1`` the child's output is streamed to the terminal as it
comes (indented under a header with the script name, pytest's capture
bypassed), so a minutes-long benchmark shows its progress instead of
silence; otherwise it is captured.  Either way the full output is returned
for the failure message, and the child is killed after `timeout`.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time

LIVE = os.environ.get("HYDROGEN_LIVE", "") not in ("", "0")
_NOISE = ("nanobind: leaked", " - leaked ", " - ... skipped remainder",
          "nanobind: this is likely", "See https://nanobind",
          "[lambda-cache HIT")         # hidden in the live view, kept in the output


def run_script(cmd, *, cwd, env, timeout, label, capsys=None):
    """Returns ``(returncode, output, timed_out)``; returncode is None on a
    timeout."""
    if not (LIVE and capsys is not None):
        try:
            p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True,
                               text=True, timeout=timeout)
            return p.returncode, p.stdout + p.stderr, False
        except subprocess.TimeoutExpired as exc:
            out = (exc.stdout or "") + (exc.stderr or "")
            if isinstance(out, bytes):
                out = out.decode(errors="replace")
            return None, out, True

    lines = []
    with capsys.disabled():
        print(f"\n\033[1m  ▶ {label}\033[0m", flush=True)
        t0 = time.perf_counter()
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)

        def pump():
            for line in p.stdout:
                lines.append(line)
                if not any(n in line for n in _NOISE):
                    print(f"  \033[2m│ {time.perf_counter() - t0:7.1f}s\033[0m  "
                          f"{line.rstrip()}", flush=True)

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        timed_out = False
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            p.kill()
            p.wait()
        reader.join(timeout=5)
    return (None if timed_out else p.returncode), "".join(lines), timed_out
