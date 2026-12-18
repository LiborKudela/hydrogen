"""Labels and nets: connecting ports by name instead of drawn wires.

In a composite spec (or a sheet), next to pairwise ``connections``::

    "nets": [
      {"label": "hot_side", "scope": "local",  "ports": ["hx.wall", "block.contact_0"]},
      {"label": "coolant",  "scope": "global", "ports": ["pump.outlet"]}
    ]

All ports carrying the same label in one scope form a net: ``local`` within
the composite, ``global`` across the whole design (collected by
`hydrogen.serialization.sheets.expand_sheets`).  Port paths are
``component.port`` or deeper (``loop_a.pipe.inlet``).

Resolution (`resolve_nets`, run by the composite once its children exist):

* 2 ports: connected directly;
* signal ports (``signal_real``, ``weather``): exactly one driver (an output, which may fan
  out), any number of readers;
* Kirchhoff connectors (``thermal_TQ``, ``permeation_pN``: one across value,
  one flow): 3+ ports meet at a visible `NetNode` component (common across
  value, flows sum to zero) named ``net_<label>``;
* fluid ports (``fluid_phm``): at most 2 -- a fluid net with 3+ ports needs a
  mixing model, so it is an error that suggests placing a junction;
* anything else with 3+ ports: an error.

Every problem is raised as `SystemSpecError` naming the net and the port.
"""

from __future__ import annotations

import re

from ..model import Model, Variable
from .errors import SystemSpecError

__all__ = ["NetNode", "resolve_nets", "validate_nets", "KIRCHHOFF_KINDS"]

KIRCHHOFF_KINDS = ("thermal_TQ", "permeation_pN")
SIGNAL_KINDS = ("signal_real", "weather")
FLUID_KINDS = ("fluid_phm",)


class NetNode(Model):
    """Kirchhoff node of a net: ``n`` ports of one kind sharing the across
    channels; the flows into the node sum to zero."""

    def __init__(self, port_cls, n, across, flows, init=None):
        self._port_cls = port_cls
        self._n = int(n)
        self._across = tuple(across)
        self._flows = tuple(flows)
        self._init = dict(init or {})
        super().__init__()

    def declare_components(self):
        for a in self._across:
            self.add_component(a, Variable(float(self._init.get(a, 0.0))))
        for i in range(self._n):
            ch = {a: self[a] for a in self._across}
            for f in self._flows:
                self.add_component(f"{f}_{i}", Variable(0.0))
                ch[f] = self[f"{f}_{i}"]
            self.add_port(f"p{i}", self._port_cls(self, channels=ch, flow_orientation="in"))

    def declare_equations(self):
        return [sum(self[f"{f}_{i}"].symbol for i in range(self._n)) for f in self._flows]


def validate_nets(nets, where, errors):
    if not isinstance(nets, list):
        errors.append(f"{where}.nets: must be a list")
        return
    for i, net in enumerate(nets):
        w = f"{where}.nets[{i}]"
        if not isinstance(net, dict):
            errors.append(f"{w}: must be an object")
            continue
        if not isinstance(net.get("label"), str) or not net["label"]:
            errors.append(f"{w}.label: a non-empty string is required")
        if net.get("scope", "local") not in ("local", "global"):
            errors.append(f"{w}.scope: 'local' or 'global'")
        ports = net.get("ports")
        if not isinstance(ports, list) or not all(isinstance(p, str) and "." in p
                                                  for p in ports):
            errors.append(f"{w}.ports: a list of 'component.port' paths")


def _port_at(model, path, label):
    *comps, port = path.split(".")
    node = model
    for c in comps:
        child = getattr(node, "components", {}).get(c)
        if child is None:
            raise SystemSpecError(f"net {label!r}: no component {c!r} on the way to "
                                  f"port {path!r}")
        node = child
    p = getattr(node, "ports", {}).get(port)
    if p is None:
        raise SystemSpecError(f"net {label!r}: {'.'.join(comps)!r} "
                              f"({type(node).__name__}) has no port {port!r}; ports: "
                              f"{sorted(getattr(node, 'ports', {}))}")
    return p


def _node_name(model, label):
    base = "net_" + re.sub(r"[^A-Za-z0-9_]", "_", label)
    name, i = base, 1
    while name in model.components:
        i += 1
        name = f"{base}_{i}"
    return name


def resolve_nets(model, nets) -> list:
    """Group ``nets`` by label, add the nodes they need to ``model`` (call
    during ``declare_components``, after the children) and return the port
    pairs to connect (in ``declare_equations``)."""
    groups = {}
    for net in nets:
        groups.setdefault(net["label"], []).extend(net["ports"])
    pairs = []
    for label, paths in groups.items():
        paths = list(dict.fromkeys(paths))
        if len(paths) < 2:
            raise SystemSpecError(
                f"net {label!r} has only one port ({paths[0]}); a label must appear "
                "on at least two ports (check the spelling, or remove the label)")
        ports = [_port_at(model, p, label) for p in paths]
        concrete = [p for p in ports if not getattr(p, "_adopt_kind", False)]
        kinds = {p.kind for p in concrete}
        if len(kinds) > 1:
            detail = ", ".join(f"{a} ({p.kind})" for a, p in zip(paths, ports))
            raise SystemSpecError(f"net {label!r} joins ports of different kinds: {detail}")
        kind = kinds.pop() if kinds else ports[0].kind
        if len(ports) == 2:
            pairs.append((ports[0], ports[1]))
            continue
        if kind in SIGNAL_KINDS:
            drivers = [(a, p) for a, p in zip(paths, ports) if p.allow_fanout]
            if len(drivers) != 1:
                raise SystemSpecError(
                    f"net {label!r} (signal) needs exactly one driver (an output "
                    f"port); found {len(drivers)}: {[a for a, _ in drivers]}")
            d = drivers[0][1]
            pairs += [(d, p) for p in ports if p is not d]
            continue
        if kind in KIRCHHOFF_KINDS:
            proto = concrete[0] if concrete else ports[0]
            flows = tuple(proto.flow_channels)
            across = tuple(c for c in proto.channels if c not in flows)
            init = {a: float(getattr(proto.channels[a], "value", 0.0) or 0.0) for a in across}
            node = NetNode(type(proto), len(ports), across, flows, init)
            name = _node_name(model, label)
            model.add_component(name, node)
            pairs += [(node.ports[f"p{i}"], p) for i, p in enumerate(ports)]
            continue
        if kind in FLUID_KINDS:
            raise SystemSpecError(
                f"net {label!r} joins {len(ports)} fluid ports ({', '.join(paths)}); a "
                "fluid net connects at most two ports -- place a junction component "
                "(e.g. MixingJunction or Splitter) and wire each branch to it")
        raise SystemSpecError(f"net {label!r}: ports of kind {kind!r} cannot be joined "
                              f"three or more at a time")
    return pairs
