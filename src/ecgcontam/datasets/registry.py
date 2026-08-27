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
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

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
    # Held-out: not among PhysioNet 2021's nine databases (spec 3.1).
    "code15":     ("code15",                   True,  400),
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
