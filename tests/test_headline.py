"""Protects: the four rows of the README's headline table."""
import importlib.util
import pathlib

_SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "headline.py"


def _load():
    spec = importlib.util.spec_from_file_location("headline", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_headline_rows_match_the_readme():
    got = [(r["comparator"], round(r["delta"], 4), round(r["placebo"], 4))
           for r in _load().headline_rows()]
    assert got == [
        ("SmallResNet1d, original recipe, batch 32", 0.0737, 0.0716),
        ("SmallResNet1d, strong recipe, batch 32", 0.0095, 0.0067),
        ("SmallResNet1d, strong recipe, batch 128", 0.0148, 0.0113),
        ("xresnet1d101, strong recipe, batch 128", 0.0066, 0.0056),
    ]
