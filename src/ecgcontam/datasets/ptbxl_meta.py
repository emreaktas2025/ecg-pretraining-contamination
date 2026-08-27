"""Build a record-stem -> patient_id mapping from PTB-XL's native metadata.

PTB-XL is the one PhysioNet 2021 Challenge source with real, repeated patient
identity (~21.8k records from ~18.9k patients) -- but that identity is not
encoded in the WFDB record headers `load_challenge` reads. It lives in PTB-XL's
own `ptbxl_database.csv`, alongside `filename_hr`/`filename_lr` paths that name
each record. This module derives the record stem from that filename column and
maps it to `patient_id`, producing the `patient_id_map` that
`challenge.load_challenge` requires whenever `spec.patient_ids_available` is
True (Controller Ruling R9).
"""
from pathlib import Path

import pandas as pd


def build_ptbxl_patient_id_map(csv_path: Path,
                               filename_column: str = "filename_hr") -> dict[str, str]:
    """Map WFDB record stem -> patient_id, read from PTB-XL's ptbxl_database.csv.

    `filename_column` selects which of PTB-XL's two record paths to key by --
    "filename_hr" (500 Hz, records500/...) by default, matching the registry's
    `native_fs=500` for ptbxl; pass "filename_lr" for the 100 Hz records instead.
    Either column's basename (with any path prefix and extension stripped) is
    exactly the stem `load_challenge` looks up via each record's .hea path.
    """
    df = pd.read_csv(csv_path)
    if filename_column not in df.columns:
        raise ValueError(
            f"{csv_path} is missing expected column {filename_column!r}"
        )
    if "patient_id" not in df.columns:
        raise ValueError(f"{csv_path} is missing expected column 'patient_id'")
    stems = df[filename_column].map(lambda f: Path(str(f)).stem)
    return {stem: str(pid) for stem, pid in zip(stems, df["patient_id"])}
