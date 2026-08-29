"""Build an ecg_id -> patient_id mapping from PTB-XL's native metadata, and
parse the PhysioNet 2021 Challenge redistribution's record stems into that
same ecg_id space (Controller Ruling R25).

PTB-XL is the one PhysioNet 2021 Challenge source with real, repeated patient
identity (~21.8k records from ~18.9k patients) -- but that identity is not
encoded in the WFDB record headers `load_challenge` reads. It lives in PTB-XL's
own `ptbxl_database.csv`, keyed by `ecg_id`, alongside `patient_id`.

Earlier code keyed this map by the record stem taken from `ptbxl_database.csv`'s
`filename_hr`/`filename_lr` columns (e.g. `00001_hr`), reasoning that this stem
was "exactly what `load_challenge` looks up via each record's .hea path". That
reasoning was wrong: the PhysioNet 2021 Challenge redistribution does NOT ship
PTB-XL's native filenames. It renames every record to `HR#####` (e.g.
`HR00001`), where the numeric suffix is `ecg_id` -- NOT any transformation of
`filename_hr`. Native filename stems and Challenge stems share zero overlap,
so a map built from `filename_hr`/`filename_lr` fails every single staged
record (Controller Ruling R25's motivating bug: 21837/21837 unmapped).

The correct rule, verified against real staged data: `HR#####` -> ecg_id is
`int(stem[2:])`, and `ecg_id` looks up `patient_id` directly in
`ptbxl_database.csv` -- no filename column involved at all. 38 of the 21,837
Challenge-redistributed ecg_ids (e.g. 137, 139, 140, ...) have no entry in
canonical PTB-XL v1.0.3's `ptbxl_database.csv`, because the Challenge
redistribution froze an earlier PTB-XL version that shipped those 38 records
before they were later removed; `challenge.load_challenge` drops those (see
its module docstring) rather than inventing synthetic ids for them.
"""
import re
from pathlib import Path

import pandas as pd

_CHALLENGE_STEM_RE = re.compile(r"^HR(\d+)$")


def parse_challenge_ptbxl_stem(stem: str) -> int:
    """Parse a PhysioNet 2021 Challenge PTB-XL record stem ('HR00001') into
    PTB-XL's native `ecg_id` (1).

    Raises `ValueError` -- never silently skips or returns a sentinel -- for
    any stem that does not match `HR` followed by one or more digits. A
    malformed stem is the signature of a wholesale key mismatch (exactly
    Controller Ruling R25's motivating bug), not a record to quietly ignore.
    """
    m = _CHALLENGE_STEM_RE.match(stem)
    if not m:
        raise ValueError(
            f"PTB-XL Challenge record stem {stem!r} does not match the "
            f"expected 'HR' + digits shape (e.g. 'HR00001'); refusing to "
            f"silently skip a malformed stem -- this is the same class of "
            f"bug as keying the whole map on the wrong field"
        )
    return int(m.group(1))


def build_ptbxl_patient_id_map(csv_path: Path) -> dict[int, str]:
    """Map PTB-XL `ecg_id` -> `patient_id`, read from PTB-XL's native
    `ptbxl_database.csv`.

    Keyed by `ecg_id` (int), NOT by any filename column -- the Challenge
    redistribution's `HR#####` record stems encode `ecg_id` directly (see
    `parse_challenge_ptbxl_stem`), and `filename_hr`/`filename_lr` play no
    role in mapping those stems to a real patient.
    """
    df = pd.read_csv(csv_path)
    if "ecg_id" not in df.columns:
        raise ValueError(f"{csv_path} is missing expected column 'ecg_id'")
    if "patient_id" not in df.columns:
        raise ValueError(f"{csv_path} is missing expected column 'patient_id'")
    return {int(ecg_id): str(pid) for ecg_id, pid in zip(df["ecg_id"], df["patient_id"])}
