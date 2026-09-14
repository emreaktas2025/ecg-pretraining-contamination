"""Extract frozen embeddings for one (model, dataset) pair. One array per pair.

Writes `embeddings.npy`, `labels.npy`, `patient_ids.npy` to
`<results>/embeddings/<tag>/`, where `<tag>` is `<model>[_randinit]/<dataset>`
and `<results>` is `ecgcontam.paths.results_root()` -- i.e. `$ECGCONTAM_RESULTS`
if set, else a relative `results/`. Spec section 9 requires cluster runs to keep
every byte under `/scratch`, so `scripts/slurm/embed.sbatch` exports that
variable; see `ecgcontam.paths`.

Pass --save-prepared to additionally write the PREPROCESSED signal array --
the `(n, 12, t)` batch handed to `extract_embeddings`, before any
model-specific flattening -- to the sibling path `<results>/prepared/<tag>/
signals.npy`. The downstream supervised baseline needs raw signals and nothing
else in this pipeline writes them out, so this flag is the only place they get
persisted. They are NOT model-independent: the batch is resampled to this
model's `native_fs`/`seconds`, so every model needs its own --save-prepared run
(scripts/run_probes.py reads them per model, never "first available").

PTB-XL is the one dataset with `patient_ids_available=True` (Controller
Ruling R9): `load_challenge` refuses to run for it without a `patient_id_map`,
so this driver builds one from PTB-XL's own `ptbxl_database.csv` via
`ptbxl_meta.build_ptbxl_patient_id_map` before loading. Every other Challenge
dataset (and CODE-15%, which carries its own real patient ids) needs no map.
"""
import argparse

import numpy as np

from ecgcontam.datasets.challenge import load_challenge
from ecgcontam.datasets.code15 import load_code15
from ecgcontam.datasets.sph import load_sph
from ecgcontam.datasets.ptbxl_meta import build_ptbxl_patient_id_map
from ecgcontam.datasets.registry import DATASETS, DatasetSpec
from ecgcontam.models.embed import extract_embeddings
from ecgcontam.models.registry import MODELS, ModelSpec, load_model
from ecgcontam.paths import embeddings_root, prepared_root


# Which loader each dataset needs. A TABLE, not a chain of special cases,
# because a chain has a fallthrough and a fallthrough is silent.
#
# SPH spent two weeks unextractable through this script for exactly that
# reason. The SPH merge brought datasets/sph.py, the corpora row, the registry
# entry and 52 tests -- and not this dispatch. `sph` fell past the `code15`
# special case into load_challenge, which looks for WFDB `.hea` files that do
# not exist and, because SPH is marked patient_ids_available, first tried to
# read PTB-XL's `ptbxl_database.csv` out of the SPH directory. Nothing caught
# it: the embeddings on /scratch were produced by the fork this work was
# merged from, so nothing here ever needed to re-extract them until E7 ran.
#
# `patient_ids_available` means "this dataset has real patient identifiers",
# which is a property of the DATA. It was being read as "this dataset is
# PTB-XL", which is a property of one dataset. Only the Challenge loader needs
# the ecg_id map, so only it asks for one.
_LOADERS = {
    "code15": lambda d, s, lim: load_code15(
        d, fs_out=s.native_fs, seconds=s.seconds, limit=lim),
    "sph": lambda d, s, lim: load_sph(
        d, fs_out=s.native_fs, seconds=s.seconds, limit=lim),
}


def _load_challenge_batch(dspec: DatasetSpec, spec: ModelSpec,
                          limit: int | None):
    patient_id_map = None
    if dspec.patient_ids_available:
        patient_id_map = build_ptbxl_patient_id_map(
            dspec.root / "ptbxl_database.csv")
    return load_challenge(dspec, fs_out=spec.native_fs, seconds=spec.seconds,
                          limit=limit, patient_id_map=patient_id_map)


# The six PhysioNet/CinC 2021 sources, named explicitly. Anything registered
# and absent from both tables is an error rather than a guess.
CHALLENGE_DATASETS = frozenset(
    {"ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia"})


def _load_batch(dspec: DatasetSpec, spec: ModelSpec, limit: int | None):
    if dspec.name in _LOADERS:
        return _LOADERS[dspec.name](dspec, spec, limit)
    if dspec.name in CHALLENGE_DATASETS:
        return _load_challenge_batch(dspec, spec, limit)
    raise SystemExit(
        f"dataset {dspec.name!r} is registered in datasets.registry but no "
        f"loader is mapped for it in extract_embeddings.py. Add it to "
        f"_LOADERS (its own loader) or to CHALLENGE_DATASETS (a PhysioNet/CinC "
        f"2021 WFDB source). Refusing to guess: the previous version fell "
        f"through to load_challenge, which is how SPH became unextractable "
        f"without anything failing until an experiment needed it.")


def _rewrite_labels(out, tag: str, batch) -> None:
    """Replace an existing extraction's labels in place, or refuse.

    The embeddings on disk are the authority for row order: they were written
    by one pass of the loader, and every downstream artifact pairs row i of
    embeddings.npy with row i of labels.npy. A reload that yields a different
    number of records means the loader no longer reproduces that pass -- and
    since the mismatch is silent (the probes would happily fit whatever they
    are handed), the only safe response is to write nothing and say so.
    """
    emb_path = out / "embeddings.npy"
    if not emb_path.exists():
        raise SystemExit(
            f"{tag}: no {emb_path} to realign against. --labels-only corrects an "
            f"extraction that already ran; run the full extraction first.")

    n_emb = len(np.load(emb_path, mmap_mode="r"))
    if len(batch.labels) != n_emb:
        raise SystemExit(
            f"{tag}: reloaded {len(batch.labels)} records but embeddings.npy has "
            f"{n_emb} rows. Nothing written -- rewriting labels here would "
            f"re-pair every record with another record's diagnosis. The loader "
            f"is no longer reproducing the extraction pass; re-extract instead.")

    np.save(out / "labels.npy", batch.labels)
    np.save(out / "patient_ids.npy", batch.patient_ids)
    print(f"{tag}: labels rewritten for {n_emb} records (embeddings untouched)")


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
                         "<results>/prepared/<tag>/signals.npy.")
    ap.add_argument("--labels-only", action="store_true",
                    help="Re-derive labels.npy and patient_ids.npy for an "
                         "extraction that already ran, without loading the "
                         "checkpoint or recomputing embeddings. For label-"
                         "mapping corrections, which change no embedding.")
    args = ap.parse_args()

    if args.labels_only and args.save_prepared:
        ap.error("--labels-only rewrites labels; --save-prepared rewrites signals. "
                 "Run them separately so it is clear which artifact moved.")

    spec, dspec = MODELS[args.model], DATASETS[args.dataset]
    tag = f"{args.model}{'_randinit' if args.random_init else ''}/{args.dataset}"
    out = embeddings_root() / tag

    if args.labels_only:
        _rewrite_labels(out, tag, _load_batch(dspec, spec, args.limit))
        return

    batch = _load_batch(dspec, spec, args.limit)
    model = load_model(spec, random_init=args.random_init)
    emb = extract_embeddings(model, spec, batch.signals, dataset=batch.dataset,
                             batch_size=args.batch_size, device=args.device)

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", emb)
    np.save(out / "labels.npy", batch.labels)
    np.save(out / "patient_ids.npy", batch.patient_ids)
    print(f"{tag}: {emb.shape}")

    if args.save_prepared:
        prepared_out = prepared_root() / tag
        prepared_out.mkdir(parents=True, exist_ok=True)
        np.save(prepared_out / "signals.npy", batch.signals)
        print(f"{tag}: prepared signals {batch.signals.shape} -> "
              f"{prepared_out / 'signals.npy'}")


if __name__ == "__main__":
    main()
