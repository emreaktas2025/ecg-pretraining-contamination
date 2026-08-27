"""Appendix table: real vs. permuted labels, pretrained vs. random-init encoder.

All aggregation logic lives in ``ecgcontam.probes.controls.run_all_controls``
(importable and unit-tested against synthetic arrays). This script only owns
the filesystem I/O: it supplies the loader that reads
``<results>/embeddings/<tag>/<dataset>/*.npy`` and writes the resulting table
(``<results>`` is ``ecgcontam.paths.results_root()``; see spec section 9).
"""
import json
import pathlib

import numpy as np

from ecgcontam.models.registry import MODELS
from ecgcontam.paths import embeddings_root, results_root
from ecgcontam.probes.controls import run_all_controls

DATASETS = ["ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia", "code15"]


def _load(tag: str, dataset: str):
    d = embeddings_root() / tag / dataset
    return (np.load(d / "embeddings.npy"), np.load(d / "labels.npy"),
            np.load(d / "patient_ids.npy", allow_pickle=True))


def main() -> None:
    result = run_all_controls(models=list(MODELS), datasets=DATASETS, loader=_load)
    out = results_root() / "e4"; out.mkdir(parents=True, exist_ok=True)
    (out / "controls.json").write_text(json.dumps(result, indent=2))
    for r in result["rows"]:
        print(f"{r['model']}/{r['dataset']}: real {r['real']:.3f} "
              f"perm {r['permuted']:.3f} randinit {r['random_init']:.3f}")


if __name__ == "__main__":
    main()
