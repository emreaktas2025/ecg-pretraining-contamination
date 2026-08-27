"""For each model: dataset-identity AUROC vs. diagnosis AUROC on the SAME embeddings.

The headline comparison of E3. If identity decodes far better than diagnosis, the
embedding is carrying provenance, not physiology.
"""
import itertools

import numpy as np

from ecgcontam.models.registry import MODELS
from ecgcontam.paths import embeddings_root, results_root
from ecgcontam.probes.identity import identity_auroc
from ecgcontam.probes.linear import probe_auroc
from ecgcontam.serialize import write_json

DATASETS = ["ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia", "code15"]


def _load(model: str, dataset: str):
    d = embeddings_root() / model / dataset
    return (np.load(d / "embeddings.npy"),
            np.load(d / "labels.npy"),
            np.load(d / "patient_ids.npy", allow_pickle=True))


def main() -> None:
    rows = []
    for model in MODELS:
        for a, b in itertools.combinations(DATASETS, 2):
            ea, _, ga = _load(model, a)
            eb, _, gb = _load(model, b)
            rows.append({"model": model, "pair": f"{a}|{b}",
                         "identity_auroc": identity_auroc(ea, ga, eb, gb)})
        for ds in DATASETS:
            e, y, g = _load(model, ds)
            rows.append({"model": model, "dataset": ds,
                         "diagnosis_auroc": probe_auroc(e, y, g)["macro"]})
    out = results_root() / "e3"; out.mkdir(parents=True, exist_ok=True)
    write_json(out / "identity.json", rows, null_for_nan=True)
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
