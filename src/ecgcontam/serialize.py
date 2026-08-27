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

``write_json`` therefore refuses non-finite values outright, always. Where a
non-finite value is a LEGITIMATE, reportable outcome rather than a broken
headline -- a per-class AUROC for a class no arm could score, an E4 control cell
for an all-negative dataset -- the caller says so explicitly by passing that
sub-tree through ``nullify_non_finite`` first, which turns it into JSON
``null``: valid JSON that honestly says "not scorable". Making that an explicit
choice at the call site, rather than a flag on the writer, keeps the writer a
hard backstop: anything that reaches it non-finite is a bug.

``read_json`` refuses to parse the non-standard tokens back, so a hand-edited or
legacy file cannot re-introduce one downstream.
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


def _check(obj: Any, path: str) -> None:
    """Recursively refuse non-finite floats, naming the path to the offender."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check(v, f"{path}[{i}]")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise NonFiniteValueError(
            f"refusing to serialize a non-finite value ({obj}) at {path or '<root>'}. "
            "A NaN here means the quantity was undefined -- surface that as an "
            "error, do not write it to disk and plot it. If this value is a "
            "legitimately unscorable cell rather than a broken result, pass "
            "that sub-tree through serialize.nullify_non_finite() at the call "
            "site so the intent is visible."
        )


def nullify_non_finite(obj: Any) -> Any:
    """Recursively map NaN/Infinity to ``None`` (JSON ``null``).

    For sub-trees where "not scorable" is a real, reportable answer: a per-class
    AUROC for a class that is degenerate in every arm, or an E4 control cell for
    an all-negative dataset. One such cell must not sink a whole table, and
    ``null`` says exactly what happened. Never apply this to a headline number
    -- a NaN contamination gap is a bug, and ``null`` would hide it just as
    effectively as ``NaN`` did.
    """
    if isinstance(obj, dict):
        return {k: nullify_non_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [nullify_non_finite(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def dumps(obj: Any, *, indent: int = 2) -> str:
    """``json.dumps`` that raises on NaN/Infinity instead of emitting it."""
    _check(obj, "")
    return json.dumps(obj, indent=indent, allow_nan=False)


def write_json(path: pathlib.Path, obj: Any, *, indent: int = 2) -> None:
    """Serialize ``obj`` to ``path``, refusing non-finite values (see ``dumps``)."""
    pathlib.Path(path).write_text(dumps(obj, indent=indent))


def loads(text: str) -> Any:
    """``json.loads`` that rejects the non-standard NaN/Infinity tokens."""
    return json.loads(text, parse_constant=_reject)


def read_json(path: pathlib.Path) -> Any:
    """Parse ``path``, rejecting non-standard NaN/Infinity tokens (see ``loads``)."""
    return loads(pathlib.Path(path).read_text())
