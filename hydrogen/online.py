"""Data from online services, downloaded once and kept.

`fetch_json` keeps every answer in ``local_results/online`` under a name made
from the request, so a model that was run once runs again without a network.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

__all__ = ["cached_file", "fetch_json"]


def cached_file(service: str, url: str, params: dict) -> Path:
    """Where the answer to this request is, or would be, kept."""
    from .plotting import local_results_path
    key = hashlib.sha1((url + json.dumps(params, sort_keys=True)).encode()).hexdigest()[:16]
    return Path(local_results_path("online", f"{service}-{key}.json"))


#: service -> (variable of the environment with the user's key, name of the
#: parameter for it, prefix of the server for paying customers).  A key is
#: neither a parameter of a component nor part of a file name: projects get shared.
_KEYS = {"Open-Meteo": ("HYDROGEN_OPEN_METEO_KEY", "apikey", "customer-")}


def _address(service, url, params):
    variable, name, prefix = _KEYS.get(service, (None, None, None))
    if variable and os.environ.get(variable):
        url = url.replace("://", f"://{prefix}", 1)
        params = {**params, name: os.environ[variable]}
    return f"{url}?{urllib.parse.urlencode(params)}"


def fetch_json(service: str, url: str, params: dict, say=lambda text: None,
               timeout: float = 120.0) -> dict:
    """The JSON answer to ``url?params``, from the cache if it is there.

    Processes that want the same answer (MPI ranks, the UI preparing a run)
    ask for it once: the others wait.  ``say(text)`` hears of a download."""
    file = cached_file(service, url, params)
    if not file.exists():
        with _lock(file.with_suffix(".lock")):
            if not file.exists():            # another process got it meanwhile?
                say(f"Downloading from {service}")
                answer = _download(service, _address(service, url, params), timeout)
                part = file.with_suffix(f".{os.getpid()}.part")
                part.write_bytes(answer)
                part.replace(file)
    return json.loads(file.read_bytes())


def _download(service, address, timeout) -> bytes:
    try:
        with urllib.request.urlopen(address, timeout=timeout) as r:
            answer = r.read()
        json.loads(answer)                   # never keep half an answer
        return answer
    except urllib.error.HTTPError as exc:    # the service says what is wrong
        body = exc.read().decode(errors="replace")
        try:
            d = json.loads(body)
            body = (d.get("message") or d.get("reason")
                    or " ".join(map(str, d.get("messages") or ())) or body)
        except (ValueError, AttributeError):
            pass
        raise RuntimeError(f"{service} refused the request: {body[:300]}") from exc
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"No data from {service} ({exc}). Data that was downloaded "
                           "before is used without a network; this is new.") from exc


class _lock:
    """Held by one process at a time; the system releases it when that dies."""

    def __init__(self, path):
        self._path = path

    def __enter__(self):
        self._file = open(self._path, "w")
        try:
            import fcntl
            fcntl.flock(self._file, fcntl.LOCK_EX)
        except ImportError:                  # Windows: at worst downloaded twice
            pass

    def __exit__(self, *_):
        self._file.close()
