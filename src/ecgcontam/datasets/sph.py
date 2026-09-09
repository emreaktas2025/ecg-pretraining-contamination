"""SPH (Shandong Provincial Hospital 12-lead ECG database) -- POST-HOC ONLY.

Liu et al., Scientific Data 9:272 (2022); Figshare collection 5779802. One
HDF5 file per record (``records/<ECG_ID>.h5``, dataset key ``ecg``, shape
``(12, L)``, leads already in standard I..V6 order, 500 Hz, 10-60 s), plus
``metadata.csv`` with columns ``ECG_ID, AHA_Code, Patient_ID, Age, Sex, N,
Date`` (real, de-identified patient ids -- 1,066 of 24,666 patients have more
than one record, so grouped splits matter).

SPH was selected AFTER the pre-registered primary E2 result was observed
(captain-approved post-hoc replication, 2026-08-30). It is loaded only by
``scripts/run_sph_replication.py``; the E2/E3/E4 drivers' pinned dataset
lists exclude it, and tests/test_sph.py pins that boundary.

Label mapping, frozen before any SPH result was seen (stop rule S2 of the
approving audit): the six CODE-15% classes map from AHA primary-statement
codes 82 (Prolonged PR interval -- the AHA lexicon's term for first-degree
AV block), 106 (complete RBBB), 104 (LBBB), 22 (sinus bradycardia), 50
(atrial fibrillation), 21 (sinus tachycardia). Code 105 (INCOMPLETE RBBB) is
deliberately unmapped -- CODE-15%'s RBBB class is complete RBBB. Statement
syntax follows the authors' own example code (figshare article 17914088):
statements separated by ``;``, modifiers joined with ``+``, and a token is a
primary statement iff ``int(code) < 200 or int(code) >= 500`` -- so a primary
code appearing after a ``+`` join still counts, and 300-range modifiers never
do. Records with none of the six classes are retained as all-negative
(spec section 3.2).
"""
import h5py
import numpy as np
import pandas as pd

from ..labels import CLASSES
from ..preprocess import STANDARD_LEADS, prepare
from .registry import Batch, DatasetSpec, drop_non_finite_records

AHA_TO_CLASS: dict[str, str] = {
    "82":  "1dAVb",
    "106": "RBBB",
    "104": "LBBB",
    "22":  "SB",
    "50":  "AF",
    "21":  "ST",
}

_INDEX = {c: i for i, c in enumerate(CLASSES)}


def parse_primary_codes(aha_code: str) -> set[str]:
    """Primary AHA statement codes in one ``AHA_Code`` cell.

    Implements the authors' ``remove_nonprimary_code`` rule verbatim: split
    statements on ``;``, split each statement's ``+``-joined tokens, and keep
    a token iff ``int(code) < 200 or int(code) >= 500`` (modifiers are the
    200..499 range). NOT "first token per statement": the authors' rule
    keeps a primary code even when it appears after a ``+`` join.
    """
    primaries = set()
    for statement in str(aha_code).split(";"):
        for token in statement.split("+"):
            token = token.strip()
            if token and (int(token) < 200 or int(token) >= 500):
                primaries.add(token)
    return primaries


def aha_to_vector(aha_code: str) -> np.ndarray:
    """Multi-hot over CLASSES. Unmapped codes are ignored; a record with no
    mapped code is all-negative (retained, never dropped)."""
    v = np.zeros(len(CLASSES), dtype=np.float32)
    for code in parse_primary_codes(aha_code):
        cls = AHA_TO_CLASS.get(code)
        if cls is not None:
            v[_INDEX[cls]] = 1.0
    return v


def load_sph(spec: DatasetSpec, fs_out: int, seconds: int,
             limit: int | None = None) -> Batch:
    """Load SPH from the staged Figshare layout.

    ``limit`` truncates by metadata.csv row order (deterministic, matching
    load_code15's row-order convention).
    """
    meta = pd.read_csv(spec.root / "metadata.csv", dtype={"AHA_Code": str})
    if limit is not None:
        meta = meta.iloc[:limit]

    dup_mask = meta["ECG_ID"].duplicated()
    if dup_mask.any():
        dupes = sorted(set(meta.loc[dup_mask, "ECG_ID"]))
        raise ValueError(f"duplicate ECG_ID(s) in metadata.csv: {dupes}")

    empty = np.zeros((0, 12, fs_out * seconds), np.float32)
    if not len(meta):
        return Batch(signals=empty, labels=np.zeros((0, 6), np.float32),
                     patient_ids=np.array([], dtype=object), dataset=spec.name)

    signal_list, label_list, pid_list, record_ids = [], [], [], []
    for row in meta.itertuples(index=False):
        path = spec.root / "records" / f"{row.ECG_ID}.h5"
        if not path.exists():
            raise FileNotFoundError(
                f"record file {path} listed in metadata.csv is missing from "
                f"the staged records/ directory")
        with h5py.File(path, "r") as fh:
            raw = np.asarray(fh["ecg"])          # (12, L), standard lead order
        signal_list.append(prepare(raw, fs_in=spec.native_fs,
                                   leads_in=STANDARD_LEADS,
                                   fs_out=fs_out, seconds=seconds))
        label_list.append(aha_to_vector(row.AHA_Code))
        pid_list.append(f"sph:{row.Patient_ID}")
        record_ids.append(row.ECG_ID)

    # Controller Ruling R26a, via the shared guard: drop (and log) records
    # whose PREPARED signal is non-finite; raise loudly above the 1% threshold.
    signal_list, label_list, pid_list = drop_non_finite_records(
        signal_list, label_list, pid_list, record_ids, spec.name)

    return Batch(
        signals=np.stack(signal_list) if signal_list else empty,
        labels=(np.stack(label_list) if label_list
                else np.zeros((0, 6), np.float32)),
        patient_ids=np.array(pid_list, dtype=object),
        dataset=spec.name,
    )
