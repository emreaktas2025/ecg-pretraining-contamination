from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCRATCH = Path("/scratch/<lab>/ecgcontam")   # never $HOME (Global Constraints)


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


DATASETS: dict[str, DatasetSpec] = {
    # In-corpus: all six are inside PhysioNet 2021 v1.0.3.
    "ptbxl":      DatasetSpec("ptbxl",      SCRATCH / "challenge2021/ptbxl",      True,  500),
    "cpsc":       DatasetSpec("cpsc",       SCRATCH / "challenge2021/cpsc",       False, 500),
    "cpsc_extra": DatasetSpec("cpsc_extra", SCRATCH / "challenge2021/cpsc_extra", False, 500),
    "chapman":    DatasetSpec("chapman",    SCRATCH / "challenge2021/chapman",    False, 500),
    "ningbo":     DatasetSpec("ningbo",     SCRATCH / "challenge2021/ningbo",     False, 500),
    "georgia":    DatasetSpec("georgia",    SCRATCH / "challenge2021/georgia",    False, 500),
    # Held-out: not among PhysioNet 2021's nine databases (spec 3.1).
    "code15":     DatasetSpec("code15",     SCRATCH / "code15",                   True,  400),
}
