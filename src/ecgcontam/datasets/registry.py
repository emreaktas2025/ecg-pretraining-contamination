"""Where staged datasets live, and how the pipeline finds them (Controller
Ruling R24).

There is no cluster-wide directory that is correct for every user of this
pipeline -- it is per-account scratch space. The original default here,
`SCRATCH = Path("/scratch/<lab>/ecgcontam")`, does not exist and is
not writable by this project's account (verified live on the cluster: the
account is in group `<lab>`, not the group that owns the only
lab-adjacent directory, `/scratch/<lab>`, and a test write to it failed).
Rather than swap in a different guessed default that could be equally wrong
for the next person to run this, `ECGCONTAM_DATA` is now REQUIRED:
`data_root()` raises a clear, specific `RuntimeError` naming exactly what to
set if it is unset, instead of letting the pipeline silently resolve a path
that then fails three layers down inside `wfdb`/`h5py` with a bare
`FileNotFoundError`.

Resolution mirrors `ecgcontam.paths`'s handling of `ECGCONTAM_RESULTS`:
read from the environment at CALL time, never frozen at import, so setting
the variable (or `chdir`-ing) after import still takes effect --
`_DatasetRegistry` below exists specifically to make `DATASETS[name]` do
that resolution on every access rather than once at module load.
`ECGCONTAM_DATA` is deliberately a DIFFERENT variable from
`ECGCONTAM_RESULTS`: one names where staged datasets are READ from (inputs),
the other where this pipeline's own outputs (embeddings, probes) are
WRITTEN; conflating them would let one mistaken `export` corrupt or lose
track of either.

`scripts/slurm/stage_challenge2021.sh` and `scripts/slurm/stage_code15.sh`
read this SAME variable to decide where to write staged data, so staging
and loading cannot silently diverge the way the old hardcoded `SCRATCH`
constant (paired with each script's own, differently-defaulted override)
let them.
"""
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

DATA_ENV_VAR = "ECGCONTAM_DATA"


def data_root() -> Path:
    """Root under which every staged dataset lives. Raises `RuntimeError`,
    naming `DATA_ENV_VAR`, if it is unset -- see the module docstring for
    why this is required rather than defaulted."""
    value = os.environ.get(DATA_ENV_VAR)
    if not value:
        raise RuntimeError(
            f"{DATA_ENV_VAR} is not set. Every staged dataset lives under "
            f"this directory (scripts/slurm/stage_challenge2021.sh and "
            f"scripts/slurm/stage_code15.sh both write there, reading the "
            f"same variable) -- there is no safe cluster-wide default, "
            f"since it is per-account scratch space. Set it to your "
            f"writable scratch root before running anything that touches "
            f"ecgcontam.datasets.registry.DATASETS, e.g. "
            f"export {DATA_ENV_VAR}=/scratch/$USER/ecgcontam"
        )
    return Path(value)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    root: Path
    patient_ids_available: bool
    native_fs: int


@dataclass
class Batch:
    signals: np.ndarray        # (n, 12, t) float32
    labels: np.ndarray         # (n, 6)     float32
    patient_ids: np.ndarray    # (n,)       str
    dataset: str


# Controller Ruling R26a: a handful of raw source-signal samples being NaN
# (measured: 33/60000 samples in georgia/E04603, 60/60000 in ningbo/JS10765
# -- never a full lead, never a full record) propagates through resampling
# and poisons the ENTIRE prepared (12, t) signal for that record, which then
# poisons every dimension of that record's embedding regardless of model
# (verified: randomly-initialised encoders reproduce the identical NaN rows
# as trained ones, which rules out the models -- this is a raw-signal defect
# caught here, at load time, before it ever reaches a model). Same
# drop-then-log-then-threshold-guard shape as
# `challenge._drop_unmappable_ptbxl_records` (Controller Ruling R25): dropping
# rather than imputing is deliberate -- 0.02% measured across the whole
# corpus is immaterial, and imputation is a preprocessing choice a reviewer
# could challenge. Guarded by the SAME 1% threshold as the PTB-XL drop.
_NON_FINITE_DROP_THRESHOLD = 0.01
_NON_FINITE_LOG_SAMPLE = 20


def drop_non_finite_records(
    signals: list[np.ndarray],
    labels: list[np.ndarray],
    patient_ids: list[str],
    record_ids: list,
    dataset_name: str,
) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    """Drop any record whose PREPARED signal is not entirely finite
    (Controller Ruling R26a), shared by every loader (`load_challenge`,
    `load_code15`) so the guard cannot be skipped by adding a new one.

    `signals`, `labels`, `patient_ids`, and `record_ids` must already be
    index-aligned -- one entry per record, in the same order -- and the
    returned `signals`/`labels`/`patient_ids` lists stay aligned by position
    across the drop (callers must not re-sort or re-key them afterwards).
    `record_ids` exists only for logging (e.g. a WFDB record stem, or a
    CODE-15% exam_id) and is not itself returned.

    Checking the PREPARED signal (post reorder/resample/crop), not the raw
    per-lead source, is deliberate: a NaN confined to one or two leads of the
    raw signal is what is actually observed, but `resample_poly`'s FIR
    filtering spreads a NaN sample across every sample of the lead(s) it
    touches, and downstream models mix leads together -- checking anywhere
    upstream of the fully-prepared signal would miss records that still go
    on to poison every embedding dimension.

    Mirrors `challenge._drop_unmappable_ptbxl_records`'s structure exactly:
    a fraction of the batch being non-finite above
    `_NON_FINITE_DROP_THRESHOLD` is the signature of a wholesale failure
    (e.g. a broken staging run or preprocessing regression), not a handful
    of legitimately corrupted raw samples -- that raises loudly, naming the
    dataset and the fraction, instead of silently dropping and returning a
    near-empty (or empty) dataset. Below threshold, the drop is logged at
    INFO with a bounded sample of the affected record ids so it is visible
    and reproducible rather than invisible.
    """
    n = len(signals)
    dropped = [i for i, sig in enumerate(signals) if not np.isfinite(sig).all()]
    if not dropped:
        return signals, labels, patient_ids

    fraction = len(dropped) / n
    if fraction > _NON_FINITE_DROP_THRESHOLD:
        raise ValueError(
            f"dataset {dataset_name!r}: {len(dropped)}/{n} ({fraction:.1%}) "
            f"records have a non-finite (NaN/Inf) prepared signal -- exceeds "
            f"the {_NON_FINITE_DROP_THRESHOLD:.0%} drop threshold (Controller "
            f"Ruling R26). That ratio is the signature of a wholesale "
            f"corruption (e.g. a broken staging run), not a handful of "
            f"legitimately corrupted raw samples; refusing to silently drop "
            f"this many and yield a near-empty dataset. Fix the upstream data "
            f"rather than raising the threshold."
        )

    sample = [record_ids[i] for i in dropped[:_NON_FINITE_LOG_SAMPLE]]
    more = (f", plus {len(dropped) - len(sample)} more"
            if len(dropped) > len(sample) else "")
    logger.info(
        "dataset %r: dropping %d/%d (%.3f%%) record(s) with a non-finite "
        "(NaN/Inf) prepared signal; sample record id(s): %s%s",
        dataset_name, len(dropped), n, fraction * 100, sample, more,
    )
    dropped_set = set(dropped)
    kept = [i for i in range(n) if i not in dropped_set]
    return ([signals[i] for i in kept],
            [labels[i] for i in kept],
            [patient_ids[i] for i in kept])


# (path fragment under data_root(), patient_ids_available, native_fs) --
# everything about each dataset EXCEPT its resolved root, which
# `_DatasetRegistry.__getitem__` computes fresh on every access (below).
# These seven entries, their patient_ids_available flags, and their
# native_fs values are reviewed and unchanged by R24 -- only root
# resolution timing moved.
_DATASET_DEFS: dict[str, tuple[str, bool, int]] = {
    # In-corpus: all six are inside PhysioNet 2021 v1.0.3.
    "ptbxl":      ("challenge2021/ptbxl",      True,  500),
    "cpsc":       ("challenge2021/cpsc",       False, 500),
    "cpsc_extra": ("challenge2021/cpsc_extra", False, 500),
    "chapman":    ("challenge2021/chapman",    False, 500),
    "ningbo":     ("challenge2021/ningbo",     False, 500),
    "georgia":    ("challenge2021/georgia",    False, 500),
    # Held-out: not among PhysioNet 2021's eight databases (spec 3.1).
    "code15":     ("code15",                   True,  400),
    # POST-HOC. SPH (Shandong Provincial Hospital, Liu et al., Sci Data 9:272
    # 2022) is held out for ECG-FM at RECORD scope -- see corpora.py -- but it
    # was chosen AFTER the pre-registered primary estimand was observed, so it
    # is deliberately NOT in the pinned dataset list the E2/E3/E4 drivers walk.
    # It enters only through scripts/run_sph_replication.py, and
    # tests/test_sph.py pins that boundary. Registering it here makes it
    # LOADABLE, not part of the primary estimand; those are different things
    # and conflating them would retro-fit a dataset into a pre-registration.
    "sph":        ("sph",                      True,  500),
}


class _DatasetRegistry(Mapping):
    """dict-like view over `_DATASET_DEFS` that resolves each
    `DatasetSpec.root` against `data_root()` AT ACCESS TIME (Controller
    Ruling R24), not once at import time. `DATASETS[name]`,
    `for name in DATASETS`, `sorted(DATASETS)`, and `name in DATASETS` all
    behave exactly like a plain `dict[str, DatasetSpec]` -- only the
    *timing* of when `root` gets computed changes, which every existing
    caller (`load_challenge`, `load_code15`, `extract_embeddings.py`,
    `verify_staging.py`) is unaffected by, since they all just read
    `spec.root` off whatever `DatasetSpec` they were handed.

    Listing dataset NAMES (`__iter__`/`__len__`, and therefore
    `sorted(DATASETS)`/`set(DATASETS)`) never touches `data_root()` and so
    never requires `ECGCONTAM_DATA` to be set -- only actually resolving a
    spec via `DATASETS[name]` does. This lets e.g.
    `extract_embeddings.py`'s `argparse` `choices=sorted(DATASETS)` work at
    parse time regardless of whether the environment is configured yet, and
    lets `scripts/verify_staging.py` still enumerate all seven dataset
    names to report a specific failure for every one of them if
    `ECGCONTAM_DATA` turns out to be unset.
    """

    def __getitem__(self, name: str) -> DatasetSpec:
        fragment, patient_ids_available, native_fs = _DATASET_DEFS[name]
        return DatasetSpec(name, data_root() / fragment, patient_ids_available, native_fs)

    def __iter__(self):
        return iter(_DATASET_DEFS)

    def __len__(self) -> int:
        return len(_DATASET_DEFS)


DATASETS: Mapping[str, DatasetSpec] = _DatasetRegistry()
