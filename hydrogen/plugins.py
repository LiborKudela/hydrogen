"""Registered code referenced from specs by name.

A spec never contains executable Python; where it needs code -- a material
class, a gmsh mesh script, a hand-written `FEMModel` subclass -- it names a
plugin: ``{"plugin": "mylab.materials.CeramicK", "params": {...}}``.

Plugins come from

* `register(name, obj, kind)` (or the `plugin` decorator) in imported code;
* installed libraries: an entry point in the ``hydrogen.plugins`` group whose
  value is a module (imported, so its `register` calls run) or a callable
  returning ``{name: (kind, obj)}``.

Kinds: ``material``, ``mesh``, ``fem_model``, ``component``.  A missing
plugin is a clear error naming what was asked for and what is registered.
"""

from __future__ import annotations

__all__ = ["register", "plugin", "lookup", "registered", "PluginError", "KINDS"]

KINDS = ("material", "mesh", "fem_model", "component")

_REGISTRY: dict[str, tuple[str, object]] = {}
_loaded_entry_points = False


class PluginError(LookupError):
    pass


def register(name: str, obj, kind: str):
    if kind not in KINDS:
        raise ValueError(f"plugin kind {kind!r} is not one of {KINDS}")
    old = _REGISTRY.get(name)
    if old is not None and old[1] is not obj:
        raise PluginError(f"plugin {name!r} is already registered ({old[0]})")
    _REGISTRY[name] = (kind, obj)
    return obj


def plugin(name: str, kind: str):
    """Decorator form of `register`."""
    def deco(obj):
        return register(name, obj, kind)
    return deco


def _load_entry_points():
    global _loaded_entry_points
    if _loaded_entry_points:
        return
    _loaded_entry_points = True
    try:
        from importlib.metadata import entry_points
        eps = entry_points(group="hydrogen.plugins")
    except Exception:  # noqa: BLE001
        return
    for ep in eps:
        try:
            obj = ep.load()
        except Exception as exc:  # noqa: BLE001
            import warnings
            warnings.warn(f"hydrogen plugin library {ep.name!r} failed to load: {exc}",
                          RuntimeWarning, stacklevel=2)
            continue
        if callable(obj) and not isinstance(obj, type):
            try:
                for n, (k, o) in (obj() or {}).items():
                    register(n, o, k)
            except TypeError:
                pass


def lookup(name: str, kind: str | None = None):
    entry = _REGISTRY.get(name)
    if entry is None:
        _load_entry_points()
        entry = _REGISTRY.get(name)
    if entry is None:
        known = sorted(n for n, (k, _) in _REGISTRY.items() if kind in (None, k))
        raise PluginError(f"no plugin {name!r}{f' of kind {kind!r}' if kind else ''} "
                          f"is registered (install the library that provides it; "
                          f"registered: {known})")
    k, obj = entry
    if kind is not None and k != kind:
        raise PluginError(f"plugin {name!r} is a {k}, not a {kind}")
    return obj


def registered(kind: str | None = None) -> dict:
    _load_entry_points()
    return {n: o for n, (k, o) in _REGISTRY.items() if kind in (None, k)}
