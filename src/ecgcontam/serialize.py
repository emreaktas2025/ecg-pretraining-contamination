"""JSON I/O that cannot smuggle a NaN into the paper.

Python's ``json`` module emits bare ``NaN`` / ``Infinity`` tokens by default and
parses them back without complaint. Those tokens are **not valid JSON** (RFC
8259 allows no such literals), so the file is unreadable by conforming parsers,
and -- worse for us -- a NaN that reaches ``results/e2/probes.json`` renders in
Figure 1 as a silently missing point rather than an error.

A dataset that is all-negative for every class is a real possibility here: spec
section 3.2 explicitly RETAINS all-negative records rather than dropping them.
Such a dataset yields a NaN macro AUROC, hence a NaN advantage, hence a NaN
``contamination_gap`` -- the paper's headline number. That must fail loudly.

``write_json`` therefore refuses non-finite values outright. ``read_json``
refuses to parse them back, so a hand-edited or legacy file cannot re-introduce
one downstream.
"""
import json
import math
import pathlib
from typing import Any


class NonFiniteValueError(ValueError):
    """A NaN or Infinity was found where a real number was required."""


def _reject(constant: str) -> Any:
    raise NonFiniteValueError(
        f"JSON contained the non-standard token {constant!r} (RFC 8259 has no "
        "such literal). A non-finite number here means an AUROC or an "
        "advantage was undefined and got serialized instead of raising."
    )


def _scrub(obj: Any, path: str, null_for_nan: bool) -> Any:
    """Recursively validate; optionally map NaN to JSON ``null``."""
    if isinstance(obj, dict):
        return {k: _scrub(v, f"{path}.{k}", null_for_nan) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub(v, f"{path}[{i}]", null_for_nan) for i, v in enumerate(obj)]
    if isinstance(obj, float) and not math.isfinite(obj):
        if null_for_nan:
            return None
        raise NonFiniteValueError(
            f"refusing to serialize a non-finite value ({obj}) at {path or '<root>'}. "
            "A NaN here means the quantity was undefined -- surface that as an "
            "error, do not write it to disk and plot it."
        )
    return obj


def dumps(obj: Any, *, indent: int = 2, null_for_nan: bool = False) -> str:
    """``json.dumps`` that raises on NaN/Infinity instead of emitting it.

    Pass ``null_for_nan=True`` only where an unscorable cell is a legitimate,
    reportable outcome rather than a broken headline -- the E4 appendix table,
    where one all-negative dataset should not sink the whole table. That path
    writes JSON ``null``, which is valid JSON and honestly says "not scorable",
    never a bare ``NaN`` token.
    """
    return json.dumps(_scrub(obj, "", null_for_nan), indent=indent, allow_nan=False)


def write_json(path: pathlib.Path, obj: Any, *, indent: int = 2,
               null_for_nan: bool = False) -> None:
    """Serialize ``obj`` to ``path``, refusing non-finite values (see ``dumps``)."""
    pathlib.Path(path).write_text(dumps(obj, indent=indent, null_for_nan=null_for_nan))


def loads(text: str) -> Any:
    """``json.loads`` that rejects the non-standard NaN/Infinity tokens."""
    return json.loads(text, parse_constant=_reject)


def read_json(path: pathlib.Path) -> Any:
    """Parse ``path``, rejecting non-standard NaN/Infinity tokens (see ``loads``)."""
    return loads(pathlib.Path(path).read_text())
