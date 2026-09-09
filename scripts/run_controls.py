"""Appendix table: real vs. permuted labels, pretrained vs. random-init
encoder, and record-level vs. patient-level aggregation (spec E4).

All aggregation logic lives in ``ecgcontam.probes.controls.run_all_controls``
(importable and unit-tested against synthetic arrays). This script only owns
the filesystem I/O: it supplies the loader that reads
``<results>/embeddings/<tag>/<dataset>/*.npy`` and writes the resulting table
(``<results>`` is ``ecgcontam.paths.results_root()``; see spec section 9).
"""
import argparse

import numpy as np

from ecgcontam.models.registry import MODELS
from ecgcontam.paths import embeddings_root, results_root
from ecgcontam.probes.controls import run_all_controls
from ecgcontam.serialize import nullify_non_finite, write_json

DATASETS = ["ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia", "code15"]


def _load(tag: str, dataset: str):
    d = embeddings_root() / tag / dataset
    return (np.load(d / "embeddings.npy"), np.load(d / "labels.npy"),
            np.load(d / "patient_ids.npy", allow_pickle=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    # Both flags only ever NARROW. The defaults are every registered model over
    # all seven datasets, which is what produced the committed controls.json;
    # they exist because a model added to the registry does not have embeddings
    # for every dataset. ST-MEM, for instance, is embedded on the five datasets
    # its own E1 partition needs and not on ptbxl or cpsc, so an unfiltered run
    # would fail on a missing file that is missing for a good reason.
    ap.add_argument("--only-model", action="append", default=None,
                    metavar="MODEL",
                    help="restrict to these models (repeatable); default all")
    ap.add_argument("--datasets", nargs="+", default=None, metavar="DS",
                    help="restrict to these datasets; default all seven")
    ap.add_argument("--out", default="controls.json",
                    help="filename under <results>/e4/")
    args = ap.parse_args()

    models = list(MODELS)
    if args.only_model:
        unknown = sorted(set(args.only_model) - set(models))
        if unknown:
            raise SystemExit(
                f"--only-model named {unknown}, which is not in "
                f"models.registry.MODELS (known: {sorted(models)}). Refusing "
                f"to run: an unrecognised name would produce an empty control "
                f"table, and an empty control table reads as 'the gate was "
                f"not reached' rather than 'the gate was mistyped'.")
        models = [m for m in models if m in set(args.only_model)]

    datasets = DATASETS
    if args.datasets:
        unknown = sorted(set(args.datasets) - set(DATASETS))
        if unknown:
            raise SystemExit(
                f"--datasets named {unknown}; known: {DATASETS}")
        datasets = [d for d in DATASETS if d in set(args.datasets)]

    result = run_all_controls(models=models, datasets=datasets, loader=_load)
    out = results_root() / "e4"; out.mkdir(parents=True, exist_ok=True)
    # An all-negative dataset makes a control cell unscorable. That is a
    # legitimate appendix outcome, so it is written as JSON `null` -- valid
    # JSON that says "not scorable" -- rather than a bare `NaN` token or a
    # crashed table. write_json itself stays strict.
    write_json(out / args.out, nullify_non_finite(result))
    for r in result["rows"]:
        print(f"{r['model']}/{r['dataset']}: real {r['real']:.3f} "
              f"perm {r['permuted']:.3f} randinit {r['random_init']:.3f} "
              f"patient-level {r['patient_level']:.3f}")


if __name__ == "__main__":
    main()
