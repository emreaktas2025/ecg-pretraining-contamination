"""E2: foundation-model advantage over baseline, partitioned by the E1 map.

This is the paper's primary estimand: for each E2-eligible model, the mean
foundation-model advantage over the supervised baseline on IN-CORPUS datasets
minus the same on HELD-OUT datasets (``contamination_gap``, spec section 6).

Two deviations from a naive reading of the task-11 brief, both required by
controller ruling:

* Ruling R4 -- this driver never hardcodes a model name (``ecg_fm`` needs a
  cluster-side fairseq_signals build this machine cannot run, so nothing here
  can depend on its embeddings existing locally, even now that it is
  registered in ``models.registry.MODELS``). Labels and patient ids are
  model-independent by construction, so they are read from whichever model
  directory under ``<results>/embeddings`` happens to exist for a given
  dataset, discovered at runtime.

* Ruling R3 -- the supervised baseline needs raw ``(n, 12, t)`` signals. Those
  are written by ``scripts/extract_embeddings.py --save-prepared`` to
  ``results/prepared/<model>[_randinit]/<dataset>/signals.npy`` (see that
  script's docstring). This driver reads from exactly that layout, discovered
  the same way as labels above, instead of a ``/scratch`` path nothing writes.

Both arms are fit ONCE per dataset and their per-record predictions cached
(``load_dataset_predictions``). The per-class AUROCs, the like-for-like
advantage, the gap and its 2,000-replicate patient-level bootstrap CI are all
computed by re-scoring those cached arrays, so the interval is an interval on
exactly the number the paper reports -- and nothing is refitted 2,000 times.

Models are also filtered by ``is_e2_eligible`` (ruling: E2 eligibility) --
only models with both an in-corpus dataset and a held-out dataset have a
defined estimand; ineligible models are skipped with a logged reason rather
than silently producing an undefined gap.
"""
import argparse
import hashlib
import json
import logging
import os
import pathlib

import numpy as np

from ecgcontam.corpora import CORPORA, IN_CORPUS, is_e2_eligible, partition_side
from ecgcontam.models.baseline import ARCHITECTURES, train_baseline
from ecgcontam.models.registry import MODELS
from ecgcontam.paths import embeddings_root, prepared_root, results_root
from ecgcontam.probes.linear import probe_auroc
from ecgcontam.serialize import nullify_non_finite, write_json
from ecgcontam.stats.bootstrap import DatasetPredictions, contamination_gap_ci
from ecgcontam.stats.estimand import contamination_gap, like_for_like_advantage

DATASETS = ["ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia", "code15"]

logger = logging.getLogger(__name__)

# The comparator's seed count, named once. The cache key has to state it,
# and a key that disagreed with the fit would serve a 5-seed entry to a
# 10-seed run without anything downstream noticing.
BASELINE_SEEDS = 5


def _first_available(root: pathlib.Path, dataset: str, filename: str) -> pathlib.Path:
    """Find ``<root>/<model>/<dataset>/<filename>`` for the first model
    directory (sorted, for determinism) that has it.

    DEPRECATED FOR LABELS AND PATIENT IDS -- use ``_labels_and_groups``.

    This function's original contract said ``labels.npy`` and
    ``patient_ids.npy`` are "byte-identical across every model directory for a
    given dataset" (ruling R4). That held only while every registered model
    shared a crop window. It stopped being true when ST-MEM entered the
    registry at 250 Hz x 9 s against ECG-FM's 500 Hz x 5 s:
    ``drop_non_finite_records`` drops records whose PREPARED signal is
    non-finite, and a wider window sees corruption a narrower one crops away,
    so ningbo keeps 34,889 rows for ecg_fm and 34,826 for st_mem.

    Reading labels from an arbitrary model directory then pairs row i of one
    model's embeddings with row i of ANOTHER model's labels. Here it raised
    (34,826 vs 34,889 in job 1878116), which is the lucky case: had two models
    dropped an equal NUMBER of different records, the misalignment would have
    been silent and total.

    It is NOT valid for ``signals.npy`` under ``<results>/prepared``. Those are
    resampled to each model's ``native_fs``/``seconds`` and therefore differ in
    length -- and in content -- between models. ``compute_baselines`` opens them
    by explicit model name for exactly that reason; see this module's docstring.
    """
    if root.exists():
        for child in sorted(p for p in root.iterdir() if p.is_dir()):
            candidate = child / dataset / filename
            if candidate.exists():
                return candidate
    raise FileNotFoundError(
        f"no model directory under {root} has {filename!r} for dataset "
        f"{dataset!r}; has scripts/extract_embeddings.py been run for at "
        f"least one model on this dataset?"
    )


def prepared_signals_path(model: str, dataset: str) -> pathlib.Path:
    """``<results>/prepared/<model>/<dataset>/signals.npy`` -- this MODEL's own
    prepared signals, resampled to its ``native_fs``/``seconds``.

    Never ``_first_available``: see this module's docstring.
    """
    path = prepared_root() / model / dataset / "signals.npy"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: model {model!r} has no prepared signals for "
            f"dataset {dataset!r}. Run scripts/extract_embeddings.py --model "
            f"{model} --dataset {dataset} --save-prepared (the cluster path "
            "does this; see scripts/slurm/embed.sbatch). Do NOT substitute "
            "another model's prepared signals -- they are resampled to a "
            "different sampling rate and duration."
        )
    return path


def compute_baseline_predictions(model: str, dataset: str, y: np.ndarray,
                                 groups: np.ndarray,
                                 seeds: int = BASELINE_SEEDS,
                                 arch: str = "small",
                                 recipe: str = "original",
                                 epochs: int = 30,
                                 batch_size: int = 32,
                                 label_fraction: float = 1.0,
                                 label_patients: int | None = None,
                                 min_steps: int | None = None) -> np.ndarray:
    """Per-seed held-out baseline predictions for one dataset, trained on
    ``model``'s own prepared signals over seeds 0..seeds-1.

    Signals are per model (``prepared_signals_path``) -- unlike labels and
    patient ids they are NOT model-independent. The baseline is therefore a
    fair comparator for THIS model's probe: both see the same records at the
    same sampling rate.

    Returns ``(seeds, n_records, n_classes)``: each seed's own held-out
    predictions, NaN outside that seed's 20% ``GroupShuffleSplit`` holdout --
    NOT pooled into one prediction matrix. R19 ruling: an earlier version of
    this pipeline pooled the seeds' raw per-record logits (elementwise mean
    across whichever seeds covered a record) before scoring one AUROC. That
    was reverted -- averaging uncalibrated logits across independently
    trained CNNs is not scale-invariant, and pooling weights a record by how
    many of the five seeds happened to hold it out, which itself varies
    record to record and injects a holdout-membership artifact into the
    ranking. The reported baseline macro-AUROC is instead the MEAN over seeds
    of each seed's own macro-AUROC (``scoring.mean_over_seeds_auroc``, called
    via ``DatasetPredictions.scores("baseline")``), the behaviour that
    predates pooling. Keeping the seeds unpooled here is what makes that
    re-derivable inside the patient-level bootstrap without refitting: each
    replicate re-scores every seed's own cached predictions over its
    resampled rows.

    ``arch``/``recipe`` select the comparator. The defaults are the ORIGINAL
    small untuned CNN and the original training loop, which is what produced
    every number in ``results/e2/probes.json``; ``--arch xresnet1d101 --recipe
    strong`` is the second, stronger comparator added because the original
    collapses on ningbo (see models/baseline.py's docstring). The paper reports
    the estimand under both.
    """
    sig = np.load(prepared_signals_path(model, dataset))
    per_seed = [train_baseline(sig, y, groups, seed=s, return_oof=True,
                               arch=arch, recipe=recipe, epochs=epochs,
                               batch_size=batch_size,
                               label_fraction=label_fraction,
                               label_patients=label_patients,
                               min_steps=min_steps)[1]
                for s in range(seeds)]
    return np.stack(per_seed)


def _in_estimand(model: str, dataset: str) -> bool:
    """Can this (model, dataset) cell enter the primary estimand?

    ``partition_side`` is the single authority and it RAISES for EVALUATED and
    UNSTATED rather than guessing a side, so this asks it directly instead of
    re-deriving the rule. Re-deriving it is exactly how "unstated" would drift
    back into meaning "not in corpus".
    """
    try:
        partition_side(model, dataset)
    except (KeyError, ValueError):
        return False
    return True


def _labels_and_groups(model: str, dataset: str):
    """Labels and patient ids from THIS model's own embedding directory.

    Not ``_first_available``: the drop set is model-specific (see that
    function), so labels must come from the same directory as the embeddings
    they will be paired with. extract_embeddings.py writes all three files
    together per (model, dataset), so they are always consistent there.

    The length check is belt-and-braces against a partial write -- three files
    from the same loader pass cannot disagree unless something truncated one,
    and a truncated labels file would misalign every row after the truncation
    without any other symptom.
    """
    d = embeddings_root() / model / dataset
    own = d / "labels.npy"
    if own.exists():
        y = np.load(own)
        g = np.load(d / "patient_ids.npy", allow_pickle=True)
    else:
        # Fallback for trees where only one model's loader pass wrote them.
        # Kept because it is harmless ONCE THE LENGTH IS CHECKED -- and the
        # check below is the whole point: an unchecked fallback is what let a
        # 34,826-row embedding array meet a 34,889-row label array.
        y = np.load(_first_available(embeddings_root(), dataset, "labels.npy"))
        g = np.load(_first_available(embeddings_root(), dataset,
                                     "patient_ids.npy"), allow_pickle=True)

    x_path = d / "embeddings.npy"
    if x_path.exists():
        n = np.load(x_path, mmap_mode="r").shape[0]
        if not (len(y) == len(g) == n):
            raise ValueError(
                f"{model}/{dataset}: embeddings have {n} rows but labels have "
                f"{len(y)} and patient_ids {len(g)}. The non-finite drop set "
                f"is MODEL-SPECIFIC -- a wider crop window sees corruption a "
                f"narrower one crops away -- so labels borrowed from another "
                f"model's directory do not line up with these embeddings. "
                f"Re-extract this (model, dataset) pair so all three files "
                f"come from one loader pass; do NOT truncate to match.")
    return y, np.asarray(g)



# ---------------------------------------------------------------------------
# On-disk cache for per-dataset predictions.
#
# WHY. Nothing between "start fitting" and "write the JSON" was ever
# checkpointed, and three separate runs died after hours of H100 with nothing
# kept: 1874850 (72 min), 1878116 (23 min, labels borrowed from another
# model's directory) and 1880231 (4h28, the global dataset list at the
# assembly step). In every case the fits themselves were fine and were thrown
# away because the step after them raised. A fit that has already happened is
# not a thing worth buying twice.
#
# WHY A STALE ENTRY WOULD BE WORSE THAN NO CACHE. These arrays ARE the
# estimand -- everything downstream re-scores them and nothing refits -- so an
# entry returned for the wrong comparator would not fail, it would produce a
# plausible wrong number under a settings block claiming otherwise. The key is
# therefore every input that can change the arrays: the model tag on each arm,
# the dataset, every training setting, the seed count, and a signature of the
# two files the arrays are computed from. It is stored beside the data and
# re-checked on read; any mismatch is a miss, never a warning.
#
# THE FILE SIGNATURE IS SIZE + mtime_ns, not a content hash: code15's prepared
# signals are 14.4 GB and hashing them would cost more than the fit. That
# catches re-extraction and re-staging, which is what actually happens here,
# and misses an edit that preserves both -- which for a .npy written whole by
# extract_embeddings.py is not a thing that occurs. Said plainly rather than
# left as an assumption.
#
# NOTE ON REPRODUCIBILITY, since it cuts both ways. The comparator is NOT
# bit-reproducible on every dataset -- measured, job 1880300: two passes in one
# process over chapman differ in every one of 61,500 finite predictions, mean
# absolute difference 1.80, while ptbxl reproduces exactly. Caching therefore
# makes a re-run MORE reproducible than re-fitting would, by reusing one draw
# instead of taking another. That is a change in what a re-run means, so it is
# recorded in the artifact rather than left implicit.
# ---------------------------------------------------------------------------

CACHE_ENV = "ECGCONTAM_NO_PREDICTION_CACHE"


def _file_signature(path: pathlib.Path) -> list:
    """Size and mtime, or a marker if the file is not there.

    A MISSING FILE MUST NOT RAISE HERE. Building a key happens before the fit,
    so a stat() failure inside the cache would replace the builder's specific,
    actionable error -- "no embeddings for tag 'ecg_fm_randint' on dataset
    'ptbxl', they are written by extract_embeddings.py --random-init" -- with a
    bare stat error from a layer the caller never asked for. The cache has to
    be transparent to error behaviour, not a new source of it. The marker never
    equals a real signature, so this is also a correct miss.
    """
    try:
        st = path.stat()
    except OSError:
        return [str(path), None, None]
    return [str(path), int(st.st_size), int(st.st_mtime_ns)]


# THE TWO ARMS ARE CACHED SEPARATELY, AND THAT IS THE WHOLE POINT.
#
# A real arm and its matched placebo differ in exactly one thing: the directory
# the frozen embeddings are read from. Everything else is held identical BY
# DESIGN -- same comparator, same architecture, same recipe, same five seeds,
# same prepared signals, same labels, same patients. That is what makes the
# placebo a control.
#
# It follows that the comparator arm of a placebo is bit-for-bit the same
# computation as the comparator arm of its real partner:
# compute_baseline_predictions(baseline_tag, ds, y, g, ...) is called with
# identical arguments in both, because run_placebo.py holds baseline_tag at the
# pretrained tag and reads y/g from that same directory.
#
# The first version of this cache keyed one entry per DatasetPredictions, so
# that shared computation was done TWICE for every pair -- and it is the
# expensive half, five seeds of CNN training against a logistic regression on
# frozen embeddings. Splitting the key halves every paired job in the project,
# E8's fine-tuning arm included.
#
# The keys are disjoint on purpose. The fm entry names BOTH tags, because the
# probe is fitted against labels read from the baseline tag's directory; the
# baseline entry names only the baseline tag and every training setting. A real
# arm and its placebo therefore MISS on the fm entry, which is correct -- their
# embeddings differ -- and HIT on the baseline entry, which is the saving.
BASELINE_SEEDS_KEY = "seeds"


def baseline_cache_key(*, baseline_tag: str, dataset: str, arch: str,
                       recipe: str, epochs: int, batch_size: int,
                       label_fraction: float, label_patients: int | None,
                       min_steps: int | None, seeds: int) -> dict:
    """Everything the supervised comparator's predictions depend on.

    No fm_tag: the comparator never sees the foundation model. Including it
    would be the bug this split exists to remove.
    """
    return {"version": 2, "arm": "baseline",
            "baseline_tag": baseline_tag, "dataset": dataset,
            "arch": arch, "recipe": recipe, "epochs": epochs,
            "batch_size": batch_size, "label_fraction": label_fraction,
            "label_patients": label_patients, "min_steps": min_steps,
            "seeds": seeds,
            "signals": _file_signature(
                prepared_root() / baseline_tag / dataset / "signals.npy"),
            "labels": _file_signature(
                embeddings_root() / baseline_tag / dataset / "labels.npy")}


def fm_cache_key(*, fm_tag: str, baseline_tag: str, dataset: str,
                 label_fraction: float, label_patients: int | None) -> dict:
    """Everything the probe arm depends on.

    No arch/recipe/epochs/batch_size/min_steps: the probe is an
    l2-regularised logistic regression on frozen embeddings and none of the
    comparator's training settings reach it. baseline_tag IS here, because the
    labels and patient ids the probe is fitted and grouped against come from
    that directory.
    """
    return {"version": 2, "arm": "fm",
            "fm_tag": fm_tag, "baseline_tag": baseline_tag, "dataset": dataset,
            "label_fraction": label_fraction, "label_patients": label_patients,
            "embeddings": _file_signature(
                embeddings_root() / fm_tag / dataset / "embeddings.npy"),
            "labels": _file_signature(
                embeddings_root() / baseline_tag / dataset / "labels.npy")}


def finetune_cache_key(*, fm_tag: str, baseline_tag: str, dataset: str,
                       epochs: int, batch_size: int, lr: float,
                       n_splits: int, seed: int,
                       clip_grad_norm: float | None = None,
                       encoder_lr_divisor: float | None = None,
                       label_patients: int | None = None,
                       ft_min_steps: int | None = None) -> dict:
    """Everything the FINE-TUNED arm depends on (E8).

    ``arm`` is "finetune", not "fm", and that single field is what stops this
    arm from silently overwriting the probe arm's cached predictions. The two
    would otherwise collide exactly: same fm_tag, same baseline_tag, same
    dataset, and therefore the same digest and the same filename -- a
    fine-tuning run would return the probe's predictions, or worse, replace
    them, and results/e2 would quietly become a mixture of two regimes with
    nothing in the artifact saying so.

    The contents differ too, which is the deeper reason the keys must not be
    shared. The probe depends on a frozen EMBEDDING file and on no training
    settings; fine-tuning never reads that file, depends on the PREPARED
    SIGNALS instead, and depends on every one of its own training settings.
    A key that named the embeddings here would be describing an input this
    arm does not have.

    ``clip_grad_norm`` IS OMITTED FROM THE KEY WHEN None, and that is not a
    style choice. The digest is sha256 over this whole dict, so adding a field
    unconditionally would change every existing digest -- which would orphan
    the 70 fine-tuning runs behind results/e8/finetune.json, make that artifact
    unreproducible from cache, and silently re-spend ~14 GPU-hours to rebuild
    predictions that already exist. The amended recipe (docs/PREREGISTRATION.md, A1)
    must therefore be a NEW key, not a changed one, and the unamended key must
    hash exactly as it did before the amendment existed. Pinned in
    tests/test_finetune.py.
    """
    key = {"version": 1, "arm": "finetune",
           "fm_tag": fm_tag, "baseline_tag": baseline_tag, "dataset": dataset,
           "epochs": epochs, "batch_size": batch_size, "lr": lr,
           "n_splits": n_splits, "seed": seed,
           # baseline_tag: prepared signals do not depend on the encoder's
           # weights and are saved only under the pretrained tag, so this is
           # the file the fine-tuning arm actually opens for BOTH arms.
           "signals": _file_signature(
               prepared_signals_path(baseline_tag, dataset)),
           "labels": _file_signature(
               embeddings_root() / baseline_tag / dataset / "labels.npy")}
    # Both amendment fields are omitted when None, for the reason above:
    # every existing digest must keep hashing as it did before amendments
    # existed, or results/e8/finetune.json stops being reproducible.
    if clip_grad_norm is not None:
        key["clip_grad_norm"] = clip_grad_norm
    if encoder_lr_divisor is not None:
        key["encoder_lr_divisor"] = encoder_lr_divisor
    # E14's budget, same omit-when-absent rule. The FM arm's floor is its
    # own field: it is 870 where the comparator's is 1,000, and a key that
    # recorded only one of them would serve one arm's predictions for the
    # other's request.
    if label_patients is not None:
        key["label_patients"] = label_patients
    if ft_min_steps is not None:
        key["ft_min_steps"] = ft_min_steps
    return key


def _cache_path(key: dict) -> pathlib.Path:
    digest = hashlib.sha256(
        json.dumps(key, sort_keys=True).encode()).hexdigest()[:32]
    tag = key.get("fm_tag") or key["baseline_tag"]
    return (results_root() / "cache" / "predictions"
            / f"{key['arm']}__{tag}__{key['dataset']}__{digest}.npz")


def cached_arrays(key: dict, build) -> dict[str, np.ndarray]:
    """Return the cached arrays for `key`, or build and store them.

    `build` returns a dict of name -> array. A stale entry would be worse than
    no cache -- these arrays ARE the estimand, everything downstream re-scores
    them and nothing refits -- so the key is stored beside the data and
    re-checked on read; any mismatch is a miss, never a warning.
    """
    if os.environ.get(CACHE_ENV):
        return build()
    path = _cache_path(key)
    if path.exists():
        try:
            with np.load(path, allow_pickle=True) as z:
                if json.loads(str(z["key"])) == key:
                    logger.info("%s: %s arm from cache (%s)",
                                key["dataset"], key["arm"], path.name)
                    return {k: z[k] for k in z.files if k != "key"}
            logger.info("%s: %s cache key changed, refitting",
                        key["dataset"], key["arm"])
        except Exception as exc:      # noqa: BLE001 -- deliberate, see below
            # DELIBERATELY BROAD. Reading the cache is an optimisation, and
            # every way it can fail means the same thing: refit. The narrow
            # (OSError, ValueError, KeyError) this started as missed
            # zipfile.BadZipFile, which inherits from Exception and is exactly
            # what a file truncated by a killed job raises -- so the cache
            # added a new way for the run to die, which is the opposite of its
            # purpose. Exception and not BaseException, so a KeyboardInterrupt
            # or SystemExit still propagates.
            logger.info("%s: unreadable %s cache entry (%s), refitting",
                        key["dataset"], key["arm"], exc)
    arrays = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, key=json.dumps(key, sort_keys=True), **arrays)
    tmp.replace(path)
    logger.info("%s: %s arm cached -> %s", key["dataset"], key["arm"],
                path.name)
    return arrays


def cached_dataset_predictions(*, fm_tag: str, baseline_tag: str, dataset: str,
                               arch: str, recipe: str, epochs: int,
                               batch_size: int, label_fraction: float,
                               label_patients: int | None,
                               min_steps: int | None,
                               load_labels, build_fm, build_baseline,
                               fm_key: dict | None = None
                               ) -> DatasetPredictions:
    """One dataset's predictions, with the two arms cached independently.

    ``fm_key`` overrides the key the FM arm is cached under. It exists for E8:
    the fine-tuned arm depends on its training settings and on the prepared
    signals, where the probe arm depends on neither and on a frozen embeddings
    file instead, so the two cannot share a key without the fine-tuned run
    reading back -- or overwriting -- the probe's predictions. Defaulting to
    None keeps every existing caller on ``fm_cache_key`` untouched.
    """
    bkey = baseline_cache_key(
        baseline_tag=baseline_tag, dataset=dataset, arch=arch, recipe=recipe,
        epochs=epochs, batch_size=batch_size, label_fraction=label_fraction,
        label_patients=label_patients, min_steps=min_steps,
        seeds=BASELINE_SEEDS)
    fkey = fm_key if fm_key is not None else fm_cache_key(
        fm_tag=fm_tag, baseline_tag=baseline_tag, dataset=dataset,
        label_fraction=label_fraction, label_patients=label_patients)

    # Labels are loaded once and shared: both arms are scored against them and
    # the bootstrap resamples their patients.
    labels = cached_arrays(bkey | {"arm": "labels"},
                           lambda: dict(zip(("y", "groups"), load_labels())))
    y, groups = labels["y"], labels["groups"]

    baseline = cached_arrays(
        bkey, lambda: {"baseline": build_baseline(y, groups)})["baseline"]
    fm = cached_arrays(fkey, lambda: {"fm": build_fm(y, groups)})["fm"]
    return DatasetPredictions(y=y, groups=np.asarray(groups), fm=fm,
                              baseline=baseline)


def load_dataset_predictions(model: str,
                             datasets: list[str] = DATASETS,
                             arch: str = "small",
                             recipe: str = "original",
                             epochs: int = 30,
                             batch_size: int = 32,
                             label_fraction: float = 1.0,
                             label_patients: int | None = None,
                             min_steps: int | None = None
                             ) -> dict[str, DatasetPredictions]:
    """Fit each arm ONCE per dataset and cache its per-record predictions.

    Everything downstream -- the per-class AUROCs, the advantage, the primary
    estimand and its 2,000-replicate patient-level bootstrap -- is computed by
    re-scoring these arrays. Nothing refits.
    """
    cached = {}
    for ds in datasets:
        def _fm(y, g, ds=ds):
            d = embeddings_root() / model / ds
            return probe_auroc(np.load(d / "embeddings.npy"), y, g,
                               return_oof=True,
                               label_fraction=label_fraction,
                               label_patients=label_patients)[1]

        def _baseline(y, g, ds=ds):
            return compute_baseline_predictions(
                model, ds, y, g, arch=arch, recipe=recipe, epochs=epochs,
                batch_size=batch_size, label_fraction=label_fraction,
                label_patients=label_patients, min_steps=min_steps)

        cached[ds] = cached_dataset_predictions(
            fm_tag=model, baseline_tag=model, dataset=ds, arch=arch,
            recipe=recipe, epochs=epochs, batch_size=batch_size,
            label_fraction=label_fraction, label_patients=label_patients,
            min_steps=min_steps,
            load_labels=lambda ds=ds: _labels_and_groups(model, ds),
            build_fm=_fm, build_baseline=_baseline)
    return cached


def budget_audit(datasets: list[str] = DATASETS) -> dict[str, dict[str, int]]:
    """Per-dataset patient and record counts, written into every artifact.

    An equal-patient budget is only meaningful if a reader can check that it
    WAS equal and that every dataset could meet it. ``subsample_patients``
    raises rather than silently capping, so a written artifact already proves
    the budget was met -- but the counts also expose the thing the patient unit
    does not equalise: datasets differ slightly in records per patient, so an
    equal-patient budget is not an exactly equal-record budget. That residual
    is small (unlike the 30-fold size spread a fraction budget leaves) and is
    recorded here rather than argued away.

    Reads only labels and patient ids, which are model-independent, so this
    costs nothing next to the fits.
    """
    audit = {}
    for ds in datasets:
        # Descriptive provenance, not an input to any reported number, so a
        # dataset with no extracted embeddings is omitted rather than raising.
        # A run that actually FIT on a dataset cannot reach here with the file
        # missing -- load_dataset_predictions opens the same path first and
        # fails loudly -- so the only thing this tolerates is a run that did no
        # fitting at all (every model skipped as ineligible or unextracted).
        try:
            path = _first_available(embeddings_root(), ds, "patient_ids.npy")
        except FileNotFoundError:
            continue
        g = np.load(path, allow_pickle=True)
        audit[ds] = {"patients": int(len(np.unique(g))), "records": int(len(g))}
    return audit


def scores_from_predictions(cached: dict[str, DatasetPredictions],
                            arm: str) -> dict[str, dict[str, float]]:
    """Per-class + macro AUROC per dataset for one arm ("fm" or "baseline").

    Delegates to ``DatasetPredictions.scores``, which scores "baseline" as
    the mean over seeds of each seed's own AUROC (R19), never a single AUROC
    over predictions pooled across seeds.
    """
    return {ds: dp.scores(arm) for ds, dp in cached.items()}


def assemble_model_result(model: str, datasets: list[str],
                          fm_scores: dict[str, dict[str, float]],
                          baselines: dict[str, dict[str, float]]) -> dict:
    """Partition per-dataset (foundation-model - baseline) advantage into
    in-corpus vs. held-out using the E1 map (``partition_side``), then compute
    the pre-registered primary estimand (``contamination_gap``).

    ``partition_side`` requires each dataset be explicitly PRETRAINED/BOTH or
    NEITHER and raises on UNSTATED. The obvious ``is_in_corpus(...) else
    held_out`` reading would sweep an UNSTATED dataset into the held-out arm,
    inverting this project's central rule that "we could not verify" is never
    "not in corpus".

    ``fm_scores[ds]`` and ``baselines[ds]`` are PER-CLASS AUROC dicts (the
    shape ``probe_auroc`` and ``train_baseline`` both return), not scalars: the
    advantage is a per-class difference averaged over the classes scorable in
    both arms, never a difference of two macros built from different class
    sets. See ``ecgcontam.stats.estimand.like_for_like_advantage``.

    Pure function, no I/O -- this is deliberately the whole estimand-assembly
    logic in one importable place, so the in-corpus/held-out partition (the
    part a sign-flip or inverted-condition mutation would hit, silently
    flipping the paper's headline result) is unit-testable on synthetic
    inputs without any embeddings on disk. See tests/test_run_probes.py.
    """
    # `datasets` is a second statement of something `fm_scores` already knows,
    # and two sources of truth that must agree are the shape of a bug that
    # waits for the expensive part to finish first. Check them against each
    # other before touching anything, so a divergence costs a millisecond
    # rather than the hours of fitting that precede this call.
    missing = [ds for ds in datasets
               if ds not in fm_scores or ds not in baselines]
    if missing:
        raise KeyError(
            f"assemble_model_result was given {len(datasets)} dataset(s) for "
            f"model {model!r} but has no scores for {missing}. The caller is "
            f"passing a wider dataset list than it fitted -- most likely the "
            f"global DATASETS instead of the model's own in-estimand subset "
            f"(see run_probes.main's model_datasets). Scored: "
            f"{sorted(set(fm_scores) & set(baselines))}.")
    extra = sorted((set(fm_scores) & set(baselines)) - set(datasets))
    if extra:
        raise KeyError(
            f"assemble_model_result has scores for {extra} that are not in the "
            f"dataset list it was asked to assemble. Silently dropping a fitted "
            f"dataset would change the estimand without changing anything a "
            f"reader can see.")

    adv_in: dict[str, float] = {}
    adv_out: dict[str, float] = {}
    for ds in datasets:
        advantage = like_for_like_advantage(fm_scores[ds], baselines[ds])
        partition = adv_in if partition_side(model, ds) == IN_CORPUS else adv_out
        partition[ds] = advantage
    return {
        "in_corpus": adv_in,
        "held_out": adv_out,
        "gap": contamination_gap(adv_in, adv_out),
        "leave_one_out": leave_one_out_gaps(adv_in, adv_out),
    }


def leave_one_out_gaps(adv_in: dict[str, float],
                       adv_out: dict[str, float]) -> dict[str, float]:
    """The estimand recomputed with each in-corpus dataset dropped in turn.

    The gap is a mean over in-corpus datasets, so one dataset can carry it: in
    the reference run ningbo's +0.2903 advantage sat against +0.003..+0.072 for
    the other five, and dropping it moved the gap from +0.0737 to +0.0140. A
    headline that survives only with one dataset in the arm is a different
    claim from one that survives without any of them, and reporting only the
    full-set number invites the reading that it was the only one computed.

    ONLY in-corpus datasets are dropped. Dropping the held-out arm's single
    dataset does not leave a smaller estimand, it leaves no estimand at all --
    and ``contamination_gap`` over an empty held-out arm would return a plain
    mean of in-corpus advantages, which still reads like a gap. Returns an
    empty mapping when a single in-corpus dataset carries the arm: there is
    nothing to leave out, which is itself the honest answer.
    """
    if len(adv_in) < 2:
        return {}
    return {dropped: contamination_gap(
                {ds: v for ds, v in adv_in.items() if ds != dropped}, adv_out)
            for dropped in adv_in}


def estimand_ci(model: str, cached: dict[str, DatasetPredictions],
                b: int = 2000, seed: int = 0,
                keep_replicates: bool = True) -> dict:
    """Patient-level bootstrap CI on this model's contamination gap.

    The plan's publication-variables section requires the primary estimand be
    reported with a patient-level bootstrap CI at b = 2,000, and section 6
    pre-commits the null rule: if the CI covers zero, the paper reports that as
    the finding. Splitting the cached predictions by the same
    ``partition_side`` the point estimate uses keeps the two in lockstep --
    including its refusal to sweep an UNSTATED dataset into the held-out arm.

    The replicates are kept by DEFAULT here, and only here. They are what lets
    an arm and its placebo be differenced replicate-by-replicate into an
    interval on the comparator-free quantity (``paired_gap_ci``), which is
    otherwise reportable only as a bare point estimate. They cost ~40 KB per
    artifact. The leave-one-out intervals below do not keep them: that would
    multiply the cost by the number of in-corpus datasets to support a pairing
    nothing asks for.
    """
    sides = {ds: partition_side(model, ds) for ds in cached}
    return contamination_gap_ci(
        {ds: dp for ds, dp in cached.items() if sides[ds] == IN_CORPUS},
        {ds: dp for ds, dp in cached.items() if sides[ds] != IN_CORPUS},
        b=b, seed=seed, keep_replicates=keep_replicates)


def leave_one_out_ci(model: str, cached: dict[str, DatasetPredictions],
                     b: int = 2000, seed: int = 0) -> dict:
    """A patient-level bootstrap CI for each leave-one-dataset-out gap.

    Same b and same seed as ``estimand_ci``, over the same cached predictions,
    so the sensitivity intervals are comparable with the headline's rather than
    being a cheaper approximation of it. Nothing is refitted -- each replicate
    re-scores cached arrays -- so the cost is one extra bootstrap per in-corpus
    dataset, not one extra pipeline.

    Held-out datasets are never dropped, for the reason in
    ``leave_one_out_gaps``: the result would not be a smaller estimand.
    """
    sides = {ds: partition_side(model, ds) for ds in cached}
    in_corpus = {ds: dp for ds, dp in cached.items() if sides[ds] == IN_CORPUS}
    held_out = {ds: dp for ds, dp in cached.items() if sides[ds] != IN_CORPUS}
    if len(in_corpus) < 2:
        return {}
    return {
        dropped: contamination_gap_ci(
            {ds: dp for ds, dp in in_corpus.items() if ds != dropped},
            held_out, b=b, seed=seed)
        for dropped in in_corpus
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", default="small",
                    choices=sorted(ARCHITECTURES),
                    help="supervised comparator architecture (default: the "
                         "original small untuned CNN that produced probes.json)")
    ap.add_argument("--recipe", default="original",
                    choices=("original", "strong"),
                    help="training loop for the comparator (default: the "
                         "original unshuffled, unweighted loop)")
    ap.add_argument("--epochs", type=int, default=30)
    # 32 is the original loop's batch size and the default stays there so the
    # reference arm is untouched. A 101-layer net at batch 32 badly
    # under-occupies an H100, so the second comparator is run at 128.
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--label-patients", type=int, default=None,
                    help="NUMBER of training patients whose labels both arms "
                         "may use, identical for every dataset (holdout "
                         "untouched). This is the primary restricted-budget "
                         "design: the full-label estimand is ceiling-limited, "
                         "and an equal ABSOLUTE budget is what makes the "
                         "in-corpus/held-out difference interpretable at low "
                         "budgets. Applies to the probe AND the baseline "
                         "together.")
    ap.add_argument("--label-fraction", type=float, default=1.0,
                    help="SECONDARY: fraction of TRAINING patients both arms "
                         "may use. Datasets differ 30-fold in size, so a "
                         "fraction hands the held-out arm many times more "
                         "labels than the in-corpus arms and confounds the "
                         "gap with absolute label count -- read a fraction "
                         "result only against its own placebo, which is "
                         "subject to the same confound. Prefer "
                         "--label-patients.")
    ap.add_argument("--no-loo-ci", action="store_true",
                    help="skip the bootstrap CI on each leave-one-dataset-out "
                         "gap (the point estimates are always reported). Costs "
                         "one extra 2,000-replicate bootstrap per in-corpus "
                         "dataset; nothing is refitted.")
    ap.add_argument("--min-steps", type=int, default=None,
                    help="floor on the comparator's optimiser steps, raising "
                         "its epoch count when the label budget is small. "
                         "Without it a 101-layer net given 100 patients at "
                         "batch 128 trains for 30 steps and the probe wins on "
                         "optimisation, not pretraining. The sweep uses 1000, "
                         "the step count of the smallest full-label arm.")
    ap.add_argument("--only-model", action="append", default=None,
                    metavar="MODEL",
                    help="restrict the run to these models (repeatable). "
                         "Default: every mapped, E2-eligible, runnable model, "
                         "which is the behaviour that produced the paper's "
                         "reference arms -- this flag only ever NARROWS that "
                         "set. It exists so adding a model to the registry "
                         "does not force a re-run of the arms that already "
                         "exist: on this cluster ecg_fm's full-label arm is "
                         "hours of H100 that would be spent recomputing a "
                         "committed artifact. A name that is not in the E1 map "
                         "is an error rather than an empty run, because a typo "
                         "would otherwise look like a model that was silently "
                         "skipped.")
    ap.add_argument("--out", default="probes.json",
                    help="filename under <results>/e2/; use a distinct name "
                         "for a non-default comparator so the original result "
                         "is never overwritten")
    args = ap.parse_args()
    if args.label_patients is not None and args.label_fraction != 1.0:
        ap.error("--label-patients and --label-fraction are two different "
                 "budgets; pass one. They have no defined composition and the "
                 "artifact could not say which produced it.")
    if ((args.arch, args.recipe) != ("small", "original")
            or args.label_fraction != 1.0
            or args.label_patients is not None) and args.out == "probes.json":
        ap.error("refusing to overwrite probes.json with a non-default "
                 "comparator: pass --out (e.g. probes_xresnet1d101.json). "
                 "The original result is the paper's reference arm and is "
                 "cited in the ledger by that filename.")

    only = set(args.only_model or ())
    unknown = sorted(only - set(CORPORA))
    if unknown:
        raise SystemExit(
            f"--only-model named {unknown}, which is not in the E1 map "
            f"(known: {sorted(CORPORA)}). Refusing to run: an unrecognised "
            f"name would otherwise produce an empty result that looks like a "
            f"model having been legitimately skipped.")

    results = {}
    baselines = {}
    for model in sorted(CORPORA):
        if only and model not in only:
            continue
        # The E1 map is a literature survey and contains models we have no
        # checkpoint for (ECGFounder's corpus is private; ST-MEM and MERL were
        # surveyed, not run). Several of them ARE E2-eligible on paper -- they
        # have both an in-corpus and a held-out dataset -- so eligibility alone
        # would send this driver looking for embeddings that were never
        # extracted. E2 runs only over models that are both mapped and runnable.
        if model not in MODELS:
            logger.info(
                "%s: skipped -- in the E1 map but not in models.registry.MODELS, "
                "so no embeddings exist for it (surveyed, not run)", model)
            continue
        if not is_e2_eligible(model):
            logger.info(
                "%s: skipped -- not E2-eligible (no in-corpus/held-out "
                "partition; see corpora.is_e2_eligible)", model)
            continue

        # Fit ONLY the datasets that can enter this model's estimand.
        #
        # A cell is in the estimand iff partition_side accepts it -- PRETRAINED
        # and BOTH go in-corpus, NEITHER goes held-out, and EVALUATED and
        # UNSTATED are REFUSED by design (an unverified cell must never set the
        # headline). Fitting a probe and training a comparator on a refused cell
        # is pure waste, and for a model that has any it is also impossible:
        # ST-MEM's ptbxl and cpsc cells are EVALUATED, so no embeddings were
        # ever extracted for them, and the unfiltered default sent this driver
        # looking for a file whose absence is correct. For ecg_fm and
        # hubert_ecg every cell is already in the partition, so this changes
        # nothing about the arms the paper reports.
        model_datasets = [ds for ds in DATASETS
                          if _in_estimand(model, ds)]
        skipped = [ds for ds in DATASETS if ds not in model_datasets]
        if skipped:
            logger.info(
                "%s: %d dataset(s) not in this model's partition, so not "
                "fitted: %s (their map cells are EVALUATED or UNSTATED, "
                "neither of which may enter the estimand)",
                model, len(skipped), ", ".join(skipped))

        # One probe fit and one baseline fit per dataset, cached. The baseline
        # trains on THIS model's prepared signals, so both arms of the
        # advantage see identical inputs at identical fs.
        cached = load_dataset_predictions(model, datasets=model_datasets,
                                          arch=args.arch,
                                          recipe=args.recipe,
                                          epochs=args.epochs,
                                          batch_size=args.batch_size,
                                          label_fraction=args.label_fraction,
                                          label_patients=args.label_patients,
                                          min_steps=args.min_steps)
        fm_scores = scores_from_predictions(cached, "fm")
        baselines[model] = scores_from_predictions(cached, "baseline")

        # model_datasets, NOT the global DATASETS. Only the cells that can
        # enter THIS model's estimand were fitted, so those are the only ones
        # with scores. Passing the global list cost job 1880231 four and a half
        # hours of H100: it fitted ST-MEM's five datasets, then died with
        # KeyError: 'ptbxl' at the assembly step, ptbxl being EVALUATED for
        # ST-MEM and correctly never fitted. run_placebo.py already passed its
        # own model_datasets here; this call was the one that did not.
        results[model] = assemble_model_result(
            model, model_datasets, fm_scores, baselines[model])
        results[model]["ci"] = estimand_ci(model, cached)
        if not args.no_loo_ci:
            results[model]["leave_one_out_ci"] = leave_one_out_ci(model, cached)

        ci = results[model]["ci"]
        print(f"{model}: contamination gap = {results[model]['gap']:+.4f} "
              f"[95% CI {ci['lo']:+.4f}, {ci['hi']:+.4f}]"
              + ("  -- CI covers zero: pre-registered null (spec section 6)"
                 if ci["covers_zero"] else ""))
        for dropped, gap in sorted(results[model]["leave_one_out"].items(),
                                   key=lambda kv: kv[1]):
            loo_ci = results[model].get("leave_one_out_ci", {}).get(dropped)
            interval = (f" [95% CI {loo_ci['lo']:+.4f}, {loo_ci['hi']:+.4f}]"
                        + ("  -- covers zero" if loo_ci["covers_zero"] else "")
                        ) if loo_ci else ""
            print(f"  without {dropped}: {gap:+.4f}{interval}")

    out = results_root() / "e2"
    out.mkdir(parents=True, exist_ok=True)
    # `baselines` is a descriptive per-class table: a class that no arm could
    # score is honestly `null` there, and the like-for-like advantage already
    # excluded it. `models` -- the partitioned advantages, the gap and its CI --
    # is NOT nullified: contamination_gap already refused a non-finite gap, and
    # write_json stays a hard backstop, so a NaN reaching it is a bug, not a
    # result.
    write_json(out / args.out, {"baselines": nullify_non_finite(baselines),
                                "models": results,
                                "comparator": {"arch": args.arch,
                                               "recipe": args.recipe,
                                               "epochs": args.epochs,
                                               "batch_size": args.batch_size},
                                "budget": {"label_patients": args.label_patients,
                                           "label_fraction": args.label_fraction,
                                           "min_steps": args.min_steps,
                                           "per_dataset": budget_audit()}})
    budget = (f"{args.label_patients} patients/dataset"
              if args.label_patients is not None
              else f"{args.label_fraction:.0%} of patients")
    print(f"wrote {out / args.out}  (comparator: {args.arch}/{args.recipe}, "
          f"budget: {budget})")


if __name__ == "__main__":
    main()
