"""Short names.  One match: exact, then a whole dotted part, then any ending.
All matches: the exact ones, else every ending."""
import pytest

from hydrogen.model import match_name_index, match_name_indices
from hydrogen.service.client import _match_all_names, _match_one_name

NAMES = ["M.tank.der_y", "M.tank.y", "M.pipe.der_y", "M.pipe.y", "y_total"]


@pytest.mark.parametrize("req, one, every", [
    ("y", "M.tank.y", NAMES[:4]),                  # one: not der_y, though it is first
    ("pipe.y", "M.pipe.y", ["M.pipe.y"]),
    ("der_y", "M.tank.der_y", ["M.tank.der_y", "M.pipe.der_y"]),
    ("y_total", "y_total", ["y_total"]),           # exact
    ("total", "y_total", ["y_total"]),             # nothing better: any ending
    ("z", None, []),
])
def test_model_and_client_resolve_alike(req, one, every):
    first = match_name_index(NAMES, req)
    assert (None if first is None else NAMES[first]) == one
    assert _match_one_name(NAMES, req) == one
    assert [NAMES[i] for i in match_name_indices(NAMES, req)] == every
    assert _match_all_names(NAMES, req) == every
