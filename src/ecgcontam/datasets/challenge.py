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
                   limit: int | None = None) -> Batch:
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
        # No patient identifier in Challenge headers -> each record is its own patient.
        pids.append(f"{spec.name}:{path.stem}")
    empty = np.zeros((0, 12, fs_out * seconds), np.float32)
    return Batch(
        signals=np.stack(signals) if signals else empty,
        labels=np.stack(labels) if labels else np.zeros((0, 6), np.float32),
        patient_ids=np.array(pids, dtype=object),
        dataset=spec.name,
    )
