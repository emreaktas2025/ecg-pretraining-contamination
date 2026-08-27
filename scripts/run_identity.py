"""For each model: dataset-identity AUROC vs. diagnosis AUROC on the SAME embeddings.

The headline comparison of E3. If identity decodes far better than diagnosis, the
embedding is carrying provenance, not physiology.

Both arms run the SAME pipeline -- StandardScaler -> PCA-50 -> LogisticRegression,
patient-grouped CV -- because spec E3 step 2 requires the clinical label be
decoded "under the *same* pipeline" as identity, and Figure 2 puts the two on
shared axes. Hence ``probe_auroc_pca`` here, not ``probe_auroc``.

**The diagnosis number in results/e3/identity.json is therefore NOT the probe
number in results/e2/probes.json, and it is not meant to be.** E2's probe is
deliberately un-projected: its estimand compares the foundation model against a
supervised baseline that sees the raw signal, so a 50-dimensional bottleneck
would bias the advantage. E3's comparison is internal to one embedding space and
only requires its two arms to match each other. On the reviewer's data the two
differ by 5.4 points (0.5947 un-projected vs. 0.5408 at PCA-50). Any paper text
quoting both must say which is which.
"""
import itertools

import numpy as np

from ecgcontam.models.registry import MODELS
from ecgcontam.paths import embeddings_root, results_root
from ecgcontam.probes.identity import identity_auroc
from ecgcontam.probes.linear import probe_auroc_pca
from ecgcontam.serialize import nullify_non_finite, write_json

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
                         "pipeline": "pca50",
                         "identity_auroc": identity_auroc(ea, ga, eb, gb)})
        for ds in DATASETS:
            e, y, g = _load(model, ds)
            rows.append({"model": model, "dataset": ds,
                         "pipeline": "pca50",
                         "diagnosis_auroc": probe_auroc_pca(e, y, g)["macro"]})
    out = results_root() / "e3"; out.mkdir(parents=True, exist_ok=True)
    # A dataset with no scorable class yields a null diagnosis cell rather
    # than sinking the whole E3 table; see run_controls for the same rule.
    write_json(out / "identity.json", nullify_non_finite(rows))
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
