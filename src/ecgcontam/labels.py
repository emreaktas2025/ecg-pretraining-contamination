"""Harmonize dataset-native diagnosis codes into the six-class common space."""
import numpy as np

CLASSES = ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]

# Expected SNOMED-CT codes. Verified against data/dx_mapping_scored.csv by
# tests/test_labels.py::test_codes_match_official_mapping — that file is the authority.
SNOMED_TO_CLASS: dict[str, str] = {
    "270492004": "1dAVb",   # first degree AV block
    "59118001":  "RBBB",    # right bundle branch block
    "713427006": "RBBB",    # complete RBBB (merged by the Challenge)
    "164909002": "LBBB",    # left bundle branch block
    "733534002": "LBBB",    # complete LBBB (merged by the Challenge)
    "426177001": "SB",      # sinus bradycardia
    "164889003": "AF",      # atrial fibrillation
    "427084000": "ST",      # sinus tachycardia
}

_INDEX = {c: i for i, c in enumerate(CLASSES)}


def snomed_to_vector(codes: list[str]) -> np.ndarray:
    """Multi-hot over CLASSES. Unknown codes are ignored; empty gives all-negative."""
    v = np.zeros(len(CLASSES), dtype=np.float32)
    for code in codes:
        cls = SNOMED_TO_CLASS.get(str(code).strip())
        if cls is not None:
            v[_INDEX[cls]] = 1.0
    return v
