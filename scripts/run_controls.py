"""Appendix table: real vs. permuted labels, pretrained vs. random-init encoder."""
import pathlib, json, numpy as np
from ecgcontam.models.registry import MODELS
from ecgcontam.probes.linear import probe_auroc
from ecgcontam.probes.controls import permutation_control

ROOT = pathlib.Path("results/embeddings")
DATASETS = ["ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia", "code15"]


def _load(tag: str, dataset: str):
    d = ROOT / tag / dataset
    return (np.load(d / "embeddings.npy"), np.load(d / "labels.npy"),
            np.load(d / "patient_ids.npy", allow_pickle=True))


def main() -> None:
    rows = []
    for model in MODELS:
        for ds in DATASETS:
            X, y, g = _load(model, ds)
            Xr, _, _ = _load(f"{model}_randinit", ds)
            rows.append({
                "model": model, "dataset": ds,
                "real": probe_auroc(X, y, g)["macro"],
                "permuted": permutation_control(X, y, g)["macro"],
                "random_init": probe_auroc(Xr, y, g)["macro"],
            })
    out = pathlib.Path("results/e4"); out.mkdir(parents=True, exist_ok=True)
    (out / "controls.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(f"{r['model']}/{r['dataset']}: real {r['real']:.3f} "
              f"perm {r['permuted']:.3f} randinit {r['random_init']:.3f}")


if __name__ == "__main__":
    main()
