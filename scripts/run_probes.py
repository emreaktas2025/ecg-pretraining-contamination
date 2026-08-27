"""E2: foundation-model advantage over baseline, partitioned by the E1 map.

This is the paper's primary estimand: for each E2-eligible model, the mean
foundation-model advantage over the supervised baseline on IN-CORPUS datasets
minus the same on HELD-OUT datasets (``contamination_gap``, spec section 6).

Two deviations from a naive reading of the task-11 brief, both required by
controller ruling:

* Ruling R4 -- ``ecg_fm`` is not in ``models.registry.MODELS`` (it needs a
  cluster-side fairseq_signals build, out of scope here) and is therefore
  never hardcoded as a model name. Labels and patient ids are
  model-independent by construction, so they are read from whichever model
  directory under ``<results>/embeddings`` happens to exist for a given
  dataset, discovered at runtime.

* Ruling R3 -- the supervised baseline needs raw ``(n, 12, t)`` signals. Those
  are written by ``scripts/extract_embeddings.py --save-prepared`` to
  ``results/prepared/<model>[_randinit]/<dataset>/signals.npy`` (see that
  script's docstring). This driver reads from exactly that layout, discovered
  the same way as labels above, instead of a ``/scratch`` path nothing writes.

Models are also filtered by ``is_e2_eligible`` (ruling: E2 eligibility) --
only models with both an in-corpus dataset and a held-out dataset have a
defined estimand; ineligible models are skipped with a logged reason rather
than silently producing an undefined gap.
"""
import logging
import pathlib

import numpy as np

from ecgcontam.corpora import CORPORA, IN_CORPUS, is_e2_eligible, partition_side
from ecgcontam.labels import CLASSES
from ecgcontam.models.baseline import train_baseline
from ecgcontam.paths import embeddings_root, prepared_root, results_root
from ecgcontam.probes.linear import probe_auroc
from ecgcontam.serialize import write_json
from ecgcontam.stats.estimand import contamination_gap, like_for_like_advantage

DATASETS = ["ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia", "code15"]

logger = logging.getLogger(__name__)


def _first_available(root: pathlib.Path, dataset: str, filename: str) -> pathlib.Path:
    """Find ``<root>/<model>/<dataset>/<filename>`` for the first model
    directory (sorted, for determinism) that has it.

    ONLY for genuinely model-independent artifacts: ``labels.npy`` and
    ``patient_ids.npy`` under ``<results>/embeddings``. Those come from the
    dataset loader and are byte-identical across every model directory for a
    given dataset, so nothing in this pipeline needs to hardcode which model
    produced them (ruling R4).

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


def compute_baselines(model: str,
                      datasets: list[str] = DATASETS) -> dict[str, dict[str, float]]:
    """Per-dataset supervised baseline AUROC, PER CLASS, averaged over seeds 0-4,
    trained on ``model``'s own prepared signals.

    Returns the full per-class dict (not just ``macro``) because the advantage
    is computed per class over the classes scorable in both arms -- see
    ``ecgcontam.stats.estimand.like_for_like_advantage``. A class that is
    degenerate in every seed's holdout stays NaN and is excluded there.

    Signals are per model (``prepared_signals_path``); labels and patient ids
    genuinely are model-independent and use ``_first_available``. The baseline
    is therefore a fair comparator for THIS model's probe: both see the same
    records at the same sampling rate.
    """
    baselines = {}
    for ds in datasets:
        sig = np.load(prepared_signals_path(model, ds))
        y = np.load(_first_available(embeddings_root(), ds, "labels.npy"))
        g = np.load(_first_available(embeddings_root(), ds, "patient_ids.npy"),
                    allow_pickle=True)
        baselines[ds] = average_over_seeds(
            [train_baseline(sig, y, g, seed=s) for s in range(5)])
    return baselines


def average_over_seeds(runs: list[dict[str, float]]) -> dict[str, float]:
    """Mean per-class AUROC across seeds, ignoring seeds where a class was
    degenerate. All-NaN stays NaN; ``macro`` is recomputed from the averaged
    per-class values so it stays consistent with them."""
    out: dict[str, float] = {}
    for name in CLASSES:
        vals = [r[name] for r in runs if np.isfinite(r.get(name, np.nan))]
        out[name] = float(np.mean(vals)) if vals else float("nan")
    finite = [v for v in out.values() if np.isfinite(v)]
    out["macro"] = float(np.mean(finite)) if finite else float("nan")
    return out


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
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    results = {}
    baselines = {}
    for model in sorted(CORPORA):
        if not is_e2_eligible(model):
            logger.info(
                "%s: skipped -- not E2-eligible (no in-corpus/held-out "
                "partition; see corpora.is_e2_eligible)", model)
            continue

        # Per model: the baseline trains on THIS model's prepared signals, so
        # the two arms of the advantage see identical inputs at identical fs.
        baselines[model] = compute_baselines(model)

        fm_scores = {}
        for ds in DATASETS:
            d = embeddings_root() / model / ds
            fm_scores[ds] = probe_auroc(
                np.load(d / "embeddings.npy"),
                np.load(d / "labels.npy"),
                np.load(d / "patient_ids.npy", allow_pickle=True),
            )

        results[model] = assemble_model_result(
            model, DATASETS, fm_scores, baselines[model])
        print(f"{model}: contamination gap = {results[model]['gap']:+.4f}")

    out = results_root() / "e2"
    out.mkdir(parents=True, exist_ok=True)
    # write_json refuses non-finite values: a NaN that survived the guard in
    # contamination_gap must never become a bare `NaN` token on disk.
    write_json(out / "probes.json", {"baselines": baselines, "models": results})


if __name__ == "__main__":
    main()
