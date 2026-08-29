"""Loader for PhysioNet 2021 WFDB records. Dx codes live in header comments."""
import logging

import numpy as np
import wfdb

from ..labels import snomed_to_vector
from ..preprocess import prepare
from .ptbxl_meta import parse_challenge_ptbxl_stem
from .registry import Batch, DatasetSpec, drop_non_finite_records

logger = logging.getLogger(__name__)

# Controller Ruling R25: more than this fraction of a loaded PTB-XL batch
# having no patient_id_map entry means the mapping itself is broken (e.g.
# keyed on the wrong field, as in the bug this ruling fixed) rather than a
# handful of legitimately orphaned records -- raise instead of dropping, so
# a silent near-total drop can never masquerade as "staged fine, just empty".
_UNMAPPABLE_DROP_THRESHOLD = 0.01
_UNMAPPABLE_LOG_SAMPLE = 20


def _dx_codes(header) -> list[str]:
    for comment in header.comments:
        if comment.strip().startswith("Dx:"):
            body = comment.split(":", 1)[1].strip()
            return [c.strip() for c in body.split(",") if c.strip()]
    return []


def _drop_unmappable_ptbxl_records(paths: list, patient_id_map: dict[int, str],
                                   dataset_name: str) -> list:
    """Partition WFDB record paths into mappable ones via each stem's ecg_id,
    guarded by `_UNMAPPABLE_DROP_THRESHOLD` (Controller Ruling R25).

    Every stem is parsed with `parse_challenge_ptbxl_stem`, which raises on
    anything not shaped like `HR#####` -- a malformed stem is an error here,
    never silently skipped.

    A record whose ecg_id has no entry in `patient_id_map` is DROPPED, not
    given a synthetic patient id: without canonical PTB-XL metadata its real
    patient is unknowable, and a synthetic per-record id would reintroduce
    exactly the patient-identity leak this mapping exists to prevent (e.g.
    the 38 Challenge-redistributed ecg_ids absent from canonical PTB-XL
    v1.0.3's ptbxl_database.csv -- see ptbxl_meta's module docstring).

    If the unmappable fraction exceeds the threshold, raises `ValueError`
    naming the dataset and the fraction instead of dropping -- that ratio is
    the signature of the mapping being broken again (this function's own
    motivating bug dropped 21837/21837, i.e. 100%).
    """
    mappable, unmappable_ecg_ids = [], []
    for path in paths:
        ecg_id = parse_challenge_ptbxl_stem(path.stem)   # raises on a malformed stem
        if ecg_id in patient_id_map:
            mappable.append(path)
        else:
            unmappable_ecg_ids.append(ecg_id)

    if unmappable_ecg_ids:
        fraction = len(unmappable_ecg_ids) / len(paths)
        if fraction > _UNMAPPABLE_DROP_THRESHOLD:
            raise ValueError(
                f"dataset {dataset_name!r}: {len(unmappable_ecg_ids)}/{len(paths)} "
                f"({fraction:.1%}) staged records have no entry in "
                f"patient_id_map -- exceeds the {_UNMAPPABLE_DROP_THRESHOLD:.0%} "
                f"drop threshold (Controller Ruling R25). That ratio is the "
                f"signature of a broken mapping (e.g. keyed on the wrong "
                f"field), not a handful of legitimately orphaned records; "
                f"refusing to silently drop this many. Fix the mapping "
                f"rather than raising the threshold."
            )
        sample = unmappable_ecg_ids[:_UNMAPPABLE_LOG_SAMPLE]
        more = f", plus {len(unmappable_ecg_ids) - len(sample)} more" \
            if len(unmappable_ecg_ids) > len(sample) else ""
        logger.info(
            "dataset %r: dropping %d/%d (%.3f%%) record(s) with no "
            "patient_id_map entry; sample ecg_id(s): %s%s",
            dataset_name, len(unmappable_ecg_ids), len(paths), fraction * 100,
            sample, more,
        )
    return mappable


def load_challenge(spec: DatasetSpec, fs_out: int, seconds: int,
                   limit: int | None = None,
                   patient_id_map: dict[int, str] | None = None) -> Batch:
    """Load a PhysioNet 2021 WFDB dataset.

    `limit` truncates by sorted record-filename (.hea path stem) order,
    BEFORE any PTB-XL unmappable-record drop below.

    Patient identity (Controller Ruling R9): Challenge WFDB headers carry no
    patient identifier of their own. For `spec.patient_ids_available=False`
    sources (five of the six Challenge datasets) that's fine -- every record
    genuinely is its own patient, and we synthesize a per-record id. PTB-XL is
    the one Challenge source where that's false: it has ~21.8k records from
    ~18.9k real patients, so synthesizing per-record ids would silently leak
    patient identity into the probe cross-validation. For any dataset marked
    `patient_ids_available=True`, the caller MUST supply `patient_id_map`
    (PTB-XL `ecg_id` -> real patient id, built by
    `ptbxl_meta.build_ptbxl_patient_id_map`); we refuse to fall back to
    synthetic ids in that case, because that fallback is exactly the silent
    leak this flag exists to prevent.

    Mapping records to `patient_id_map` (Controller Ruling R25): the
    PhysioNet 2021 Challenge redistribution renames every PTB-XL record to
    `HR#####`, where the digits are PTB-XL's own `ecg_id` -- NOT any
    transformation of PTB-XL's native filenames. Each record's stem is
    parsed via `ptbxl_meta.parse_challenge_ptbxl_stem` (raises on anything
    not shaped like `HR#####`) and looked up by that ecg_id. Records whose
    ecg_id has no `patient_id_map` entry are dropped from the returned
    `Batch` entirely -- signals, labels, and patient_ids stay index-aligned
    across the drop -- unless the dropped fraction exceeds a small threshold,
    in which case this raises instead (see `_drop_unmappable_ptbxl_records`).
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
    if spec.patient_ids_available:
        paths = _drop_unmappable_ptbxl_records(paths, patient_id_map, spec.name)
    signals, labels, pids = [], [], []
    for path in paths:
        rec = wfdb.rdrecord(str(path.with_suffix("")))
        signals.append(prepare(rec.p_signal.T, fs_in=int(rec.fs),
                               leads_in=list(rec.sig_name),
                               fs_out=fs_out, seconds=seconds))
        labels.append(snomed_to_vector(_dx_codes(rec)))
        if spec.patient_ids_available:
            ecg_id = parse_challenge_ptbxl_stem(path.stem)
            pids.append(f"{spec.name}:{patient_id_map[ecg_id]}")
        else:
            # No patient identifier in Challenge headers -> each record is its own patient.
            pids.append(f"{spec.name}:{path.stem}")

    # Controller Ruling R26a: drop any record whose prepared signal is not
    # entirely finite (see `registry.drop_non_finite_records`'s docstring --
    # a handful of NaN raw samples poisons the whole prepared signal, and
    # from there every dimension of every model's embedding). `paths` is
    # already index-aligned with `signals`/`labels`/`pids` at this point (one
    # entry per path, appended in the same loop), so record stems make a
    # faithful, reproducible log identifier.
    record_ids = [path.stem for path in paths]
    signals, labels, pids = drop_non_finite_records(signals, labels, pids, record_ids, spec.name)

    empty = np.zeros((0, 12, fs_out * seconds), np.float32)
    return Batch(
        signals=np.stack(signals) if signals else empty,
        labels=np.stack(labels) if labels else np.zeros((0, 6), np.float32),
        patient_ids=np.array(pids, dtype=object),
        dataset=spec.name,
    )
