"""Loader for PhysioNet 2021 WFDB records. Dx codes live in header comments."""
import numpy as np, wfdb
from ..labels import snomed_to_vector
from ..preprocess import prepare, STANDARD_LEADS
from .registry import DatasetSpec, Batch


def _dx_codes(header) -> list[str]:
    for comment in header.comments:
        if comment.strip().startswith("Dx:"):
            body = comment.split(":", 1)[1].strip()
            return [c.strip() for c in body.split(",") if c.strip()]
    return []


def load_challenge(spec: DatasetSpec, fs_out: int, seconds: int,
                   limit: int | None = None,
                   patient_id_map: dict[str, str] | None = None) -> Batch:
    """Load a PhysioNet 2021 WFDB dataset.

    `limit` truncates by sorted record-filename (.hea path stem) order.

    Patient identity (Controller Ruling R9): Challenge WFDB headers carry no
    patient identifier of their own. For `spec.patient_ids_available=False`
    sources (five of the six Challenge datasets) that's fine -- every record
    genuinely is its own patient, and we synthesize a per-record id. PTB-XL is
    the one Challenge source where that's false: it has ~21.8k records from
    ~18.9k real patients, so synthesizing per-record ids would silently leak
    patient identity into the probe cross-validation. For any dataset marked
    `patient_ids_available=True`, the caller MUST supply `patient_id_map`
    (record stem -> real patient id, e.g. built by
    `ptbxl_meta.build_ptbxl_patient_id_map`); we refuse to fall back to
    synthetic ids in that case, because that fallback is exactly the silent
    leak this flag exists to prevent.
    """
    if spec.patient_ids_available and patient_id_map is None:
        raise ValueError(
            f"dataset '{spec.name}' is marked patient_ids_available=True but "
            "no patient_id_map was supplied to load_challenge; refusing to "
            "silently synthesize per-record patient ids, which would leak "
            "patient identity across records that share a real patient"
        )
    paths = sorted(spec.root.rglob("*.hea"))
    if limit is not None:
        paths = paths[:limit]
    signals, labels, pids = [], [], []
    for path in paths:
        rec = wfdb.rdrecord(str(path.with_suffix("")))
        signals.append(prepare(rec.p_signal.T, fs_in=int(rec.fs),
                               leads_in=list(rec.sig_name),
                               fs_out=fs_out, seconds=seconds))
        labels.append(snomed_to_vector(_dx_codes(rec)))
        if spec.patient_ids_available:
            stem = path.stem
            if stem not in patient_id_map:
                raise KeyError(
                    f"record '{stem}' has no entry in patient_id_map for "
                    f"dataset '{spec.name}'"
                )
            pids.append(f"{spec.name}:{patient_id_map[stem]}")
        else:
            # No patient identifier in Challenge headers -> each record is its own patient.
            pids.append(f"{spec.name}:{path.stem}")
    empty = np.zeros((0, 12, fs_out * seconds), np.float32)
    return Batch(
        signals=np.stack(signals) if signals else empty,
        labels=np.stack(labels) if labels else np.zeros((0, 6), np.float32),
        patient_ids=np.array(pids, dtype=object),
        dataset=spec.name,
    )
