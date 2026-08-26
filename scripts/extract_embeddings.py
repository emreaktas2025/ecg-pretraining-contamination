"""Extract frozen embeddings for one (model, dataset) pair. One array per pair.

Writes `embeddings.npy`, `labels.npy`, `patient_ids.npy` to
`results/embeddings/<tag>/`, where `<tag>` is `<model>[_randinit]/<dataset>`.

Pass --save-prepared to additionally write the PREPROCESSED signal array --
the `(n, 12, t)` batch handed to `extract_embeddings`, before any
model-specific flattening -- to the sibling path `results/prepared/<tag>/
signals.npy`. Task 5's downstream supervised-baseline task needs raw signals
and nothing else in this pipeline writes them out, so this flag is the only
place they get persisted.

PTB-XL is the one dataset with `patient_ids_available=True` (Controller
Ruling R9): `load_challenge` refuses to run for it without a `patient_id_map`,
so this driver builds one from PTB-XL's own `ptbxl_database.csv` via
`ptbxl_meta.build_ptbxl_patient_id_map` before loading. Every other Challenge
dataset (and CODE-15%, which carries its own real patient ids) needs no map.
"""
import argparse, pathlib, numpy as np
from ecgcontam.datasets.registry import DATASETS, DatasetSpec
from ecgcontam.datasets.challenge import load_challenge
from ecgcontam.datasets.code15 import load_code15
from ecgcontam.datasets.ptbxl_meta import build_ptbxl_patient_id_map
from ecgcontam.models.registry import ModelSpec, MODELS, load_model
from ecgcontam.models.embed import extract_embeddings


def _load_batch(dspec: DatasetSpec, spec: ModelSpec, limit: int | None):
    if dspec.name == "code15":
        return load_code15(dspec, fs_out=spec.native_fs, seconds=spec.seconds, limit=limit)
    patient_id_map = None
    if dspec.patient_ids_available:
        patient_id_map = build_ptbxl_patient_id_map(dspec.root / "ptbxl_database.csv")
    return load_challenge(dspec, fs_out=spec.native_fs, seconds=spec.seconds,
                          limit=limit, patient_id_map=patient_id_map)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save-prepared", action="store_true",
                    help="Also write the preprocessed (n, 12, t) signal array, "
                         "before any model-specific flattening, to "
                         "results/prepared/<tag>/signals.npy.")
    args = ap.parse_args()

    spec, dspec = MODELS[args.model], DATASETS[args.dataset]
    batch = _load_batch(dspec, spec, args.limit)
    model = load_model(spec, random_init=args.random_init)
    emb = extract_embeddings(model, spec, batch.signals,
                             batch_size=args.batch_size, device=args.device)

    tag = f"{args.model}{'_randinit' if args.random_init else ''}/{args.dataset}"
    out = pathlib.Path("results/embeddings") / tag
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", emb)
    np.save(out / "labels.npy", batch.labels)
    np.save(out / "patient_ids.npy", batch.patient_ids)
    print(f"{tag}: {emb.shape}")

    if args.save_prepared:
        prepared_out = pathlib.Path("results/prepared") / tag
        prepared_out.mkdir(parents=True, exist_ok=True)
        np.save(prepared_out / "signals.npy", batch.signals)
        print(f"{tag}: prepared signals {batch.signals.shape} -> "
              f"{prepared_out / 'signals.npy'}")


if __name__ == "__main__":
    main()
