"""Undo history of the editor: reversible differences between project states.

A state is the JSON data a project is saved as, plus an ``id`` for each plot
object (the file has none, and a title can change).  After an edit the editor
hands over the new state; what differs from the last one becomes an entry, so a
new kind of edit needs no code here.  Entries are plain JSON data too.

No Qt here; :mod:`hydrogen.ui.app` says when to record and puts states back.

A difference is one of::

    {"old": x, "new": y}                  another value
    {"new": y, "at": 3}                   added to its list or dict at place 3
    {"old": x, "at": 3}                   removed from place 3
    {"keys": {key: difference, ...}}      inside a dict, or a list of things
                                          with a name (nodes, wires, objects)

the last with ``"order": [old keys, new keys]`` if what stayed changed places.
"""

from __future__ import annotations

import json

__all__ = ["History", "apply_diff", "describe", "diff", "plain", "wire_name"]


def wire_name(wire: dict) -> str:
    return f"{wire.get('from')} - {wire.get('to')}"


#: Lists of things with a name: they are compared by it, not by position.
_NAMED = {
    ("canvas", "nodes"): lambda node: node.get("comp_id"),
    ("canvas", "connections"): wire_name,
    ("canvas", "objects"): lambda obj: obj.get("id"),
}


def _view_only(path: tuple) -> bool:
    """Saved, but how one looks at the project and not an edit of it: the
    camera of a 3-D view."""
    return (len(path) == 5 and path[:2] == ("canvas", "objects")
            and path[3:] == ("content", "camera"))


def plain(data):
    """``data`` as reading the saved file would give it, sharing nothing."""
    return json.loads(json.dumps(data))


def _by_name(items: list, path: tuple) -> dict:
    out: dict = {}
    for item in items:
        name = key = str(_NAMED[path](item))
        n = 1
        while key in out:                    # (a file written by hand may repeat one)
            n += 1
            key = f"{name} #{n}"
        out[key] = item
    return out


def diff(old, new, path: tuple = ()) -> dict | None:
    """What makes ``new`` out of ``old``, or None.  ``path`` is where both are
    in a project state."""
    if old == new or _view_only(path):
        return None
    if path in _NAMED and isinstance(old, list) and isinstance(new, list):
        old, new = _by_name(old, path), _by_name(new, path)
    elif not (isinstance(old, dict) and isinstance(new, dict)):
        # (as text once more: a NaN is never equal to another)
        return None if json.dumps(old) == json.dumps(new) else {"old": old, "new": new}
    keys = {}
    for at, (key, value) in enumerate(old.items()):
        if key not in new:
            keys[key] = {"old": value, "at": at}
        elif (inner := diff(value, new[key], (*path, key))) is not None:
            keys[key] = inner
    for at, (key, value) in enumerate(new.items()):
        if key not in old:
            keys[key] = {"new": value, "at": at}
    out = {"keys": keys}
    stayed = [k for k in old if k in new], [k for k in new if k in old]
    if stayed[0] != stayed[1]:
        out["order"] = [list(old), list(new)]
    return out if keys or "order" in out else None


def apply_diff(delta: dict, state, back: bool = False, path: tuple = ()):
    """``state`` after the difference, or before it if ``back``.  The state given
    is not changed, but the result shares data with it and with ``delta``."""
    had, has = ("new", "old") if back else ("old", "new")
    if "keys" not in delta:
        return delta[has]
    named = path in _NAMED
    out = _by_name(state or [], path) if named else dict(state or {})
    added = []
    for key, change in delta["keys"].items():
        if "keys" in change or (had in change and has in change):
            out[key] = apply_diff(change, out.get(key), back, (*path, key))
        elif has in change:
            added.append((change["at"], key, change[has]))
        else:
            out.pop(key, None)
    if added:
        items = [item for item in out.items() if item[0] not in {k for _, k, _ in added}]
        for at, key, value in sorted(added, key=lambda a: a[0]):
            items.insert(at, (key, value))
        out = dict(items)
    if "order" in delta:
        place = {key: i for i, key in enumerate(delta["order"][0 if back else 1])}
        out = dict(sorted(out.items(), key=lambda item: place.get(item[0], len(place))))
    return list(out.values()) if named else out


# --------------------------------------------------------------------------- #
# A few words on what an entry does, for the menu.
# --------------------------------------------------------------------------- #
def _node_edit(changed: dict) -> str:
    """What was done to a component, by the most telling of its changes (a
    resize moves ports, a rotation of several moves them all)."""
    if "params" in changed:
        one = list(changed["params"].get("keys", ()))
        return f"change {one[0]} of" if len(one) == 1 else "change parameters of"
    for keys, text in ((("medium",), "change medium of"),
                       (("derived_variables",), "edit derived variables of"),
                       (("w", "h"), "resize"), (("rot",), "rotate"),
                       (("mirror_x", "mirror_y"), "mirror"),
                       (("ports",), "move port of"), (("label_offsets",), "move label of"),
                       (("x", "y"), "move")):
        if any(k in changed for k in keys):
            return text
    if "lock_ports" in changed:
        return "lock ports of" if changed["lock_ports"].get("new") else "unlock ports of"
    return "change"


def _object_edit(changed: dict) -> str:
    if "content" in changed:
        return "rename" if "title" in changed["content"].get("keys", {}) else "change"
    return "resize" if "w" in changed or "h" in changed else "move"


def _title(obj: dict) -> str:
    return "'{}'".format((obj.get("content") or {}).get("title") or obj.get("kind"))


def describe(delta: dict, state: dict) -> str:
    """A short text for a difference that led to the project state ``state``."""
    parts = delta.get("keys", {})
    canvas = parts.get("canvas", {}).get("keys", {})

    def changes(name):
        return canvas.get(name, {}).get("keys", {})

    titles = {str(o.get("id")): _title(o) for o in state["canvas"].get("objects", [])}
    edits = []                               # (what was done, to what)
    for name, what_of in (("nodes", _node_edit), ("objects", _object_edit)):
        for key, change in changes(name).items():
            if "keys" in change:
                edits.append((what_of(change["keys"]), titles.get(key, key)))
            else:
                here = change.get("new") or change["old"]
                edits.append(("add" if "new" in change else "delete",
                              key if name == "nodes" else _title(here)))
    # what came or went says more than what changed along with it
    edits = [e for e in edits if e[0] in ("add", "delete")] or edits
    if edits:
        verbs = {verb for verb, _ in edits}
        verb = verbs.pop() if len(verbs) == 1 else "change"
        return f"{verb} {edits[0][1] if len(edits) == 1 else f'{len(edits)} items'}"
    wires = changes("connections")
    if wires:
        verb = "connect" if any("new" in w for w in wires.values()) else "disconnect"
        return f"{verb} {next(iter(wires)) if len(wires) == 1 else f'{len(wires)} wires'}"
    for where, key, text in ((canvas, "system_derived", "edit derived variables"),
                             (parts, "media", "edit media"),
                             (parts, "sim_options", "change simulation settings")):
        if key in where:
            return text
    return "edit"


class History:
    """The edits of a session, and the state they led to (``present``)."""

    def __init__(self, max_entries: int = 200, max_bytes: int = 20_000_000):
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.clear(None)

    def clear(self, state):
        """Forget all edits; ``state`` is where the next ones start."""
        self.present = state
        self._entries: list[dict] = []       # {"text", "size", "diff"}
        self._done = 0                       # how many of them are in effect

    def record(self, state) -> bool:
        """Add what differs from the present state, if anything does."""
        delta = diff(self.present, state)
        self.present = state                 # (also if only a camera moved)
        if delta is None:
            return False
        del self._entries[self._done:]
        self._entries.append({"text": describe(delta, state), "diff": delta,
                              "size": len(json.dumps(delta))})
        # the newest one stays, whatever its size
        while len(self._entries) > 1 and (
                len(self._entries) > self.max_entries
                or sum(e["size"] for e in self._entries) > self.max_bytes):
            del self._entries[0]
        self._done = len(self._entries)
        return True

    def entry(self, back: bool = True) -> dict | None:
        """What an undo (``back``) or a redo would take up, or None."""
        i = self._done - 1 if back else self._done
        return self._entries[i] if 0 <= i < len(self._entries) else None

    def step(self, back: bool = True) -> dict | None:
        """Undo (``back``) or redo one entry: the state to go to, or None."""
        entry = self.entry(back)
        if entry is None:
            return None
        self.present = apply_diff(entry["diff"], self.present, back)
        self._done += -1 if back else 1
        return self.present
