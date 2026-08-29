"""CODE-15%: HDF5 signal shards plus exams.csv. 400 Hz, real patient ids."""
import h5py
import numpy as np
import pandas as pd

from ..labels import CLASSES
from ..preprocess import STANDARD_LEADS, prepare
from .registry import Batch, DatasetSpec, drop_non_finite_records

# exams.csv ships one boolean column per abnormality; these are its native names.
CODE15_COLUMNS = {"1dAVb": "1dAVb", "RBBB": "RBBB", "LBBB": "LBBB",
                  "SB": "SB", "AF": "AF", "ST": "ST"}


def load_code15(spec: DatasetSpec, fs_out: int, seconds: int,
                limit: int | None = None) -> Batch:
    """Load CODE-15%.

    `limit` truncates by exams.csv row order (unlike load_challenge, which
    truncates by sorted record-filename order) -- both are deterministic, just
    ordered by different keys native to each dataset's format.
    """
    exams = pd.read_csv(spec.root / "exams.csv")
    if limit is not None:
        exams = exams.iloc[:limit]

    dup_mask = exams["exam_id"].duplicated()
    if dup_mask.any():
        dupes = sorted({int(e) for e in exams.loc[dup_mask, "exam_id"]})
        raise ValueError(f"duplicate exam_id(s) in exams.csv: {dupes}")

    labels = (exams[[CODE15_COLUMNS[c] for c in CLASSES]].to_numpy(dtype=np.float32)
              if len(exams) else np.zeros((0, 6), np.float32))

    # Read signals into a dict keyed by exam_id, then materialise the final array
    # by indexing that dict in `exams` row order. pandas groupby("trace_file")
    # iterates shards in SORTED filename order, not the order rows appear in
    # exams.csv -- appending signals in groupby order while pairing them with
    # labels taken in exams row order silently mismatches signal <-> label
    # whenever shard filenames don't happen to sort like the rows. See
    # Controller Ruling R5 and tests/test_datasets.py::
    # test_code15_signal_label_alignment_survives_shard_sort_order.
    by_id: dict[int, np.ndarray] = {}
    for shard, group in exams.groupby("trace_file"):
        with h5py.File(spec.root / shard, "r") as fh:
            ids = np.asarray(fh["exam_id"])
            lookup = {int(v): i for i, v in enumerate(ids)}
            for exam_id in group["exam_id"]:
                exam_id = int(exam_id)
                if exam_id not in lookup:
                    raise KeyError(
                        f"exam_id {exam_id} listed in exams.csv for shard "
                        f"{shard!r} is missing from that shard's exam_id dataset"
                    )
                raw = np.asarray(fh["tracings"][lookup[exam_id]]).T  # -> (12, t)
                by_id[exam_id] = prepare(raw, fs_in=spec.native_fs,
                                         leads_in=STANDARD_LEADS,
                                         fs_out=fs_out, seconds=seconds)

    empty = np.zeros((0, 12, fs_out * seconds), np.float32)
    if len(exams):
        missing = [int(e) for e in exams["exam_id"] if int(e) not in by_id]
        if missing:
            raise KeyError(f"exam_id(s) {missing} in exams.csv were not found in any shard")

        # Controller Ruling R26a: drop any record whose prepared signal is
        # not entirely finite (see `registry.drop_non_finite_records`'s
        # docstring). Built as plain lists, all in `exams` ROW order (the
        # same order `labels`/patient ids below are keyed by), so the drop
        # keeps signals/labels/patient_ids index-aligned exactly the way
        # Controller Ruling R5's shard-order fix already requires.
        signal_list = [by_id[int(e)] for e in exams["exam_id"]]   # exams ROW order
        label_list = list(labels)
        pid_list = [f"code15:{p}" for p in exams["patient_id"]]
        record_ids = [int(e) for e in exams["exam_id"]]

        signal_list, label_list, pid_list = drop_non_finite_records(
            signal_list, label_list, pid_list, record_ids, spec.name)

        signals = np.stack(signal_list) if signal_list else empty
        labels = np.stack(label_list) if label_list else np.zeros((0, 6), np.float32)
        patient_ids = np.array(pid_list, dtype=object)
    else:
        signals = empty
        patient_ids = np.array([], dtype=object)

    return Batch(
        signals=signals,
        labels=labels,
        patient_ids=patient_ids,
        dataset=spec.name,
    )
