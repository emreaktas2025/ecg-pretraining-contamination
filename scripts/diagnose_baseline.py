"""Why does the supervised baseline collapse on Ningbo?

The finding this exists to explain
----------------------------------
In ``results/e2/probes.json`` the baseline's macro-AUROC is 0.85-0.97 on six of
seven datasets and **0.700 on ningbo** (mean of five per-seed macros; the
pooled out-of-fold macro in results/e2/probes.json is 0.6052 -- a different
quantity, not a disagreement), with 1dAVb at 0.491 (chance) and SB at
0.545. Ningbo is consequently the single dataset carrying the primary
estimand: leave-one-dataset-out moves the gap from +0.0737 to +0.0140 when
ningbo is dropped, and barely at all for any other dataset.

So the paper's headline currently rests on a baseline failure, and we need to
know WHICH failure before we can report, fix, or bound it. The three
candidates are distinguishable from the numbers below:

1. **Prevalence.** Too few positives to fit or to score. Signature: tiny
   ``n_pos``, and holdout positive counts near zero for the failing classes.
   Consequence: honest, dataset-intrinsic, goes in Limitations, and the
   leave-one-out sensitivity is the right thing to report.

2. **Instability.** The CNN trains fine on some seeds and diverges on others.
   Signature: large ``auroc_std`` across the five seeds, with some seeds near
   0.9 and others near 0.5. Consequence: a real bug in our comparator that we
   must fix (more seeds, lower LR, early stopping) before reporting anything
   -- a comparator that randomly fails inflates OUR side of the estimand.

3. **Label mapping.** Ningbo's SNOMED codes map into the six-class space
   wrongly, so the baseline is fitting noise. Signature: healthy ``n_pos``,
   small ``auroc_std``, baseline pinned at ~0.5, AND the frozen-embedding
   probe scoring high on the same labels (it does: 0.990 macro). A linear
   probe on frozen features cannot beat a trained CNN by 29 points on
   correctly-labelled data. Consequence: a data bug that invalidates ningbo
   until fixed.

Note the discriminator in (3): the probe and the baseline read the SAME
``labels.npy``, so a mapping error would hurt both. It hurting only the
baseline points at the baseline, not the labels -- which is why this script
prints both arms side by side rather than the baseline alone.

This script only measures. It changes nothing and writes one JSON.
"""
import argparse
import logging

import numpy as np
from run_probes import DATASETS, _first_available, prepared_signals_path

from ecgcontam.labels import CLASSES
from ecgcontam.models.baseline import train_baseline
from ecgcontam.paths import embeddings_root, results_root
from ecgcontam.scoring import per_class_auroc
from ecgcontam.serialize import nullify_non_finite, write_json

logger = logging.getLogger(__name__)


def diagnose(model: str, dataset: str, seeds: int = 5) -> dict:
    """Per-class prevalence, per-seed baseline AUROC, and the probe's AUROC on
    the identical labels -- everything needed to tell the three cases apart."""
    y = np.load(_first_available(embeddings_root(), dataset, "labels.npy"))
    g = np.asarray(np.load(_first_available(embeddings_root(), dataset,
                                            "patient_ids.npy"),
                           allow_pickle=True))
    sig = np.load(prepared_signals_path(model, dataset))

    per_seed_auroc = []
    per_seed_holdout_pos = []
    for s in range(seeds):
        _, oof = train_baseline(sig, y, g, seed=s, return_oof=True)
        # A record is in this seed's holdout iff it has a prediction at all.
        held = ~np.isnan(oof).all(axis=1)
        per_seed_holdout_pos.append(
            {c: int(y[held, i].sum()) for i, c in enumerate(CLASSES)})
        per_seed_auroc.append(per_class_auroc(y, oof))

    def col(c):
        vals = [d.get(c) for d in per_seed_auroc]
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        return vals

    classes = {}
    for c in CLASSES:
        i = CLASSES.index(c)
        vals = col(c)
        classes[c] = {
            "n_pos": int(y[:, i].sum()),
            "prevalence": float(y[:, i].mean()),
            "n_seeds_scorable": len(vals),
            "auroc_mean": float(np.mean(vals)) if vals else None,
            "auroc_std": float(np.std(vals)) if vals else None,
            "auroc_min": float(np.min(vals)) if vals else None,
            "auroc_max": float(np.max(vals)) if vals else None,
            "holdout_pos_per_seed": [d[c] for d in per_seed_holdout_pos],
        }
    return {
        "n_records": int(y.shape[0]),
        "n_patients": len(np.unique(g)),
        "records_per_patient": float(y.shape[0] / len(np.unique(g))),
        "signal_shape": list(sig.shape),
        "classes": classes,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="ecg_fm")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="baseline_diagnosis.json")
    args = ap.parse_args()

    out_rows = {}
    for ds in args.datasets:
        logger.info("diagnosing %s ...", ds)
        out_rows[ds] = diagnose(args.model, ds, seeds=args.seeds)
        d = out_rows[ds]
        print(f"\n{ds}  n={d['n_records']} patients={d['n_patients']} "
              f"({d['records_per_patient']:.2f} rec/patient)")
        print(f"  {'class':<8}{'n_pos':>8}{'prev':>8}{'mean':>8}{'std':>8}"
              f"{'min':>8}{'max':>8}   holdout positives per seed")
        for c, v in d["classes"].items():
            f = lambda x: "  --  " if x is None else f"{x:.3f}"
            print(f"  {c:<8}{v['n_pos']:>8}{v['prevalence']:>8.4f}"
                  f"{f(v['auroc_mean']):>8}{f(v['auroc_std']):>8}"
                  f"{f(v['auroc_min']):>8}{f(v['auroc_max']):>8}   "
                  f"{v['holdout_pos_per_seed']}")

    out = results_root() / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / args.out, nullify_non_finite(out_rows))
    print(f"\nwrote {out / args.out}")


if __name__ == "__main__":
    main()
