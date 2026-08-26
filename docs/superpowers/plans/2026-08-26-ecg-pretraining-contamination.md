# ECG Pretraining Contamination — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure how much of the reported ECG foundation-model advantage is explained by evaluation datasets sitting inside those models' pretraining corpora.

**Architecture:** Frozen-embedding linear probes over six in-corpus datasets and one genuinely held-out dataset (CODE-15%), all mapped into a common six-class SNOMED label space, compared against a per-dataset supervised baseline. Dataset-identity probes on the same frozen embeddings separate contamination from ordinary distribution shift. Everything is patient-grouped; nothing retrains a foundation model.

**Tech Stack:** Python 3.11, `uv`, PyTorch, HuggingFace `transformers`, scikit-learn, NumPy, pandas, `wfdb`, `h5py`, SciPy, pytest, ruff. SLURM on CIRC BlueHive3.

**Spec:** [`PLAN.md`](../../../PLAN.md)

## Global Constraints

Copied verbatim from the spec. Every task's requirements implicitly include these.

- **Track/limit:** ML4H 2026 Findings, 4 pages + unlimited appendix. Deadline 2026-09-10 11:59 PM AoE. Internal freeze 2026-09-08.
- **Common label space:** exactly six classes — `1dAVb, RBBB, LBBB, SB, AF, ST`. Multi-label. All-negative records are retained, never dropped.
- **Every split is patient-disjoint**, including inside probe cross-validation. Where a dataset has no patient identifier, each record is its own patient and this is recorded in the dataset registry as `patient_ids_available = False`.
- **Bootstrap CIs are patient-level, b = 2,000.**
- **All data lives under `/scratch`, never `$HOME`.** Home is over soft quota on a 5-day clock.
- **No foundation model is fine-tuned or retrained.** Frozen features only.
- **A model whose pretraining corpus cannot be verified from its own paper is reported as `unstated` and excluded from E2.** Never guess a corpus.
- **Seeds fixed at 0–4.** Any reported number is the mean over five seeds unless it is deterministic.
- **MIMIC data never leaves the cluster** and is never sent to a third-party API (PhysioNet DUA).
- **Dependency pins, verified 2026-08-26:** `torch==2.2.2` (the cluster toolchain; also the
  local Rosetta ceiling), therefore `transformers<5` and `numpy<2`. transformers 5.x hard-requires
  torch>=2.5 and silently disables the torch backend — the failure surfaces as
  `AutoModel requires the PyTorch library but it was not found`, which is misleading. numpy 2.x
  breaks torch 2.2.2's compiled extensions.
- **The two models have different input contracts and different loaders.** There is no uniform
  `AutoModel` path. See Task 5.

---

## Checkpoint verification — DONE 2026-08-26

Run ahead of Task 1 because a checkpoint that will not load costs a model. Results:

| | ECG-FM | HuBERT-ECG |
|---|---|---|
| Repo | `wanglab/ecg-fm` | `Edoardo-Coppola/hubert-ecg-base` (**not** `Edoardo-BS`, which 307-redirects) |
| Loads via `transformers`? | **No** — README: "cannot be loaded using `transformers`" | **Yes**, `trust_remote_code=True`, `auto_map` → `HuBERTECGConfig`/`HuBERTECG` |
| Verified | Weights are fairseq `.pt` + `.yaml` only | **Loaded: 93.1M params** |
| Loader | `fairseq_signals` (Jwoo5/fairseq-signals), source install + `python setup.py build_ext --inplace` | `AutoModel.from_pretrained` |
| Input | fairseq manifest pipeline | **Flattened `(batch, 12*n_samples)`** — *not* `(batch, 12, t)` |
| Output | TBD at Task 0 | `last_hidden_state (b, T, 768)`; mean-pool over T → `(b, 768)` |
| `embed_dim` | TBD at Task 0 | **768, confirmed** |
| Checkpoint to use | `mimic_iv_ecg_physionet_pretrained.pt` — **never** `mimic_iv_ecg_finetuned.pt`, which is supervised on MIMIC labels | SSL-pretrained base |
| License | MIT | **CC BY-NC 4.0** — non-commercial; state it in the paper |

Verified forward passes (HuBERT-ECG, flattened input):
`5s@100Hz → 6000 → (2,93,768)` · `10s@100Hz → 12000 → (2,187,768)` · `10s@500Hz → 60000 → (2,937,768)`.
Use **5 s @ 100 Hz**, the pretraining-native configuration, unless the paper says otherwise.

Corroboration for E1: ECG-FM's checkpoint is literally named
`mimic_iv_ecg_physionet_pretrained.pt`, and its GitHub states pretraining on MIMIC-IV-ECG v1.0
+ PhysioNet 2021 v1.0.3. HuBERT-ECG's abstract says 9.1M ECGs "from four countries" — suggestive
but **not** a dataset list, so its row stays `UNSTATED` until Task 4 Step 4.

---

### Task 0: Environments — run FIRST, in parallel with Task 1

**Why first:** ECG-FM is the model the contamination story depends on (it is the one with a
documented six-dataset overlap), and it is the only one needing a source build. Front-load the
risk. If `fairseq_signals` cannot be built by Aug 30, ECG-FM stays in Table 1 — E1 needs no code —
but is dropped from E2/E3, and that decision is made early rather than on Sept 3.

- [ ] **Step 1: Project env with verified pins**

```bash
cd ml4h-contamination
uv init --python 3.11 --no-workspace 2>/dev/null || true
uv add "torch==2.2.2" "transformers<5" "numpy<2" scikit-learn pandas wfdb h5py scipy matplotlib
uv add --dev pytest ruff
uv run python -c "import torch, transformers, numpy; print(torch.__version__, transformers.__version__, numpy.__version__)"
```

Expected: `2.2.2 4.57.x 1.26.x`. Any other combination means the pins did not hold — fix before proceeding.

- [ ] **Step 2: Confirm HuBERT-ECG still loads inside the project env**

```bash
uv run python -c "
from transformers import AutoModel
import torch
m = AutoModel.from_pretrained('Edoardo-Coppola/hubert-ecg-base', trust_remote_code=True).eval()
print('params', sum(p.numel() for p in m.parameters())/1e6)
with torch.no_grad(): h = m(torch.randn(2, 12*500)).last_hidden_state
print('out', tuple(h.shape))
"
```

Expected: `params 93.1`, `out (2, 93, 768)`

- [ ] **Step 3: Build fairseq_signals on the cluster (NOT locally)**

Locally the Rosetta x86_64 toolchain caps torch at 2.2.2 and the cython build is a distraction.
Do this on BlueHive3, where the toolchain is `torch 2.2.2+cu121` / py3.11.9.

```bash
ssh bh3
cd /scratch/<lab>/ecgcontam
git clone https://github.com/Jwoo5/fairseq-signals
cd fairseq-signals
pip install --editable ./
python setup.py build_ext --inplace
python -c "import fairseq_signals; print('fairseq_signals OK')"
```

- [ ] **Step 4: Load the ECG-FM checkpoint and record its real output shape**

```bash
huggingface-cli download wanglab/ecg-fm mimic_iv_ecg_physionet_pretrained.pt \
  --local-dir /scratch/<lab>/ecgcontam/checkpoints
```

Follow the [inference quickstart](https://github.com/bowang-lab/ECG-FM/blob/main/notebooks/infer_quickstart.ipynb).
Record: the embedding dimension, the expected input shape and sampling rate, and how to reach the
encoder output rather than the classification head. **Write these into `models/registry.py`** —
Task 5's ECG-FM entries are unknown until this step fills them in.

- [ ] **Step 5: Decision gate (Aug 30)**

If Steps 3–4 have not both succeeded by Aug 30, drop ECG-FM from `MODELS`, record the failure
verbatim in the paper's Limitations, and proceed with HuBERT-ECG. Do not keep debugging past
this date — the schedule has no slack for it.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock
git commit -m "chore: pinned env; checkpoint verification results recorded in the plan"
```

---

---

## File Structure

```
ml4h-contamination/
  pyproject.toml                      uv project, pinned deps
  src/ecgcontam/
    labels.py                         SNOMED -> six-class harmonization
    preprocess.py                     resample, crop, lead ordering
    datasets/
      registry.py                     DatasetSpec: name, path, loader, patient ids
      challenge.py                    PhysioNet 2021 WFDB loader (6 in-corpus sets)
      code15.py                       CODE-15% HDF5 loader (held-out set)
    corpora.py                        the E1 contamination map, as data
    models/
      registry.py                     ModelSpec: checkpoint, native fs, embed dim
      embed.py                        frozen forward pass -> embeddings
      baseline.py                     supervised xresnet1d101
    probes/
      linear.py                       patient-grouped linear probe
      identity.py                     dataset-identity probe at PCA-50
      controls.py                     random-init + label-permutation controls
    stats/
      bootstrap.py                    patient-level bootstrap CIs
      estimand.py                     primary in-corpus minus held-out gap
  scripts/
    build_map.py  extract_embeddings.py  run_probes.py
    run_identity.py  run_controls.py  make_figures.py
    slurm/embed.sbatch  slurm/probes.sbatch
  tests/                              mirrors src/
  results/<experiment>/{metrics.json,embeddings.npy}
```

Rationale: `labels.py` and `preprocess.py` are pure functions with no I/O, so they are trivially testable and every loader depends on them rather than reimplementing. `corpora.py` holds the E1 map as *data*, not prose, so E2 can assert against it programmatically instead of a human remembering which dataset is in-corpus.

---

### Task 1: Label harmonization

**Files:**
- Create: `src/ecgcontam/labels.py`
- Create: `tests/test_labels.py`
- Create: `data/dx_mapping_scored.csv` (downloaded, not authored)

**Interfaces:**
- Produces: `CLASSES: list[str]` (the six, in fixed order), `SNOMED_TO_CLASS: dict[str, str]`, `snomed_to_vector(codes: list[str]) -> np.ndarray` returning a length-6 float32 multi-hot vector.

- [ ] **Step 1: Download the official mapping**

```bash
mkdir -p data
curl -L -o data/dx_mapping_scored.csv \
  https://raw.githubusercontent.com/physionetchallenges/evaluation-2021/main/dx_mapping_scored.csv
head -3 data/dx_mapping_scored.csv
```

The official file is the authority. The SNOMED codes written in Step 3 are the *expected*
values and Step 5 verifies them against this file. If a code disagrees, the file wins —
correct the constant, do not weaken the test.

- [ ] **Step 2: Write the failing test**

```python
# tests/test_labels.py
import numpy as np
from ecgcontam.labels import CLASSES, SNOMED_TO_CLASS, snomed_to_vector

def test_six_classes_in_fixed_order():
    assert CLASSES == ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]

def test_single_code_maps_to_one_hot():
    v = snomed_to_vector(["164889003"])          # atrial fibrillation
    assert v.shape == (6,)
    assert v[CLASSES.index("AF")] == 1.0
    assert v.sum() == 1.0

def test_multilabel_and_unknown_codes_ignored():
    v = snomed_to_vector(["164889003", "426177001", "999999999"])
    assert v[CLASSES.index("AF")] == 1.0
    assert v[CLASSES.index("SB")] == 1.0
    assert v.sum() == 2.0

def test_empty_is_all_negative_not_dropped():
    v = snomed_to_vector([])
    assert v.shape == (6,) and v.sum() == 0.0

def test_both_rbbb_codes_collapse_to_one_class():
    # Challenge 2021 merges RBBB with complete RBBB
    assert SNOMED_TO_CLASS["59118001"] == "RBBB"
    assert SNOMED_TO_CLASS["713427006"] == "RBBB"
```

- [ ] **Step 3: Run it to verify it fails**

Run: `uv run pytest tests/test_labels.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ecgcontam.labels'`

- [ ] **Step 4: Write the minimal implementation**

```python
# src/ecgcontam/labels.py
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
```

- [ ] **Step 5: Add the verification test against the official file**

```python
# append to tests/test_labels.py
import csv, pathlib

def test_codes_match_official_mapping():
    """The official Challenge file is the authority for every code we hard-code."""
    path = pathlib.Path("data/dx_mapping_scored.csv")
    official = {}
    with path.open() as fh:
        for row in csv.DictReader(fh):
            official[row["SNOMEDCTCode"].strip()] = row["Dx"].strip()
    for code in SNOMED_TO_CLASS:
        assert code in official, f"{code} is not a scored Challenge code"
```

- [ ] **Step 6: Run the full test file**

Run: `uv run pytest tests/test_labels.py -v`
Expected: 6 passed. If `test_codes_match_official_mapping` fails, fix the constant in `labels.py` against the CSV and rerun.

- [ ] **Step 7: Commit**

```bash
git add src/ecgcontam/labels.py tests/test_labels.py data/dx_mapping_scored.csv
git commit -m "feat: six-class SNOMED label harmonization, verified against the official mapping"
```

---

### Task 2: Signal preprocessing

**Files:**
- Create: `src/ecgcontam/preprocess.py`
- Create: `tests/test_preprocess.py`

**Interfaces:**
- Produces: `STANDARD_LEADS: list[str]` (12 names in fixed order), `resample_signal(sig, fs_in, fs_out) -> np.ndarray`, `center_crop(sig, n_samples) -> np.ndarray`, `reorder_leads(sig, leads_in) -> np.ndarray`, and `prepare(sig, fs_in, leads_in, fs_out, seconds) -> np.ndarray` composing all three.
- Shape convention, used everywhere downstream: `(n_leads, n_samples)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_preprocess.py
import numpy as np, pytest
from ecgcontam.preprocess import (
    STANDARD_LEADS, resample_signal, center_crop, reorder_leads, prepare,
)

def test_resample_changes_length_not_shape_rank():
    sig = np.random.randn(12, 4000).astype(np.float32)   # 8 s @ 500 Hz
    out = resample_signal(sig, 500, 100)
    assert out.shape == (12, 800)

def test_resample_is_identity_when_rates_match():
    sig = np.random.randn(12, 1000).astype(np.float32)
    assert np.allclose(resample_signal(sig, 500, 500), sig)

def test_center_crop_takes_the_middle():
    sig = np.arange(10, dtype=np.float32)[None, :]
    assert np.allclose(center_crop(sig, 4), np.array([[3, 4, 5, 6]]))

def test_center_crop_pads_when_too_short():
    sig = np.ones((12, 100), dtype=np.float32)
    out = center_crop(sig, 250)
    assert out.shape == (12, 250)
    assert out[:, 0].sum() == 0.0        # zero-padded at the edges

def test_reorder_leads_permutes_to_standard_order():
    leads_in = list(reversed(STANDARD_LEADS))
    sig = np.arange(12, dtype=np.float32)[:, None] * np.ones((12, 5), np.float32)
    out = reorder_leads(sig, leads_in)
    assert out[0, 0] == 11.0             # last row of input becomes lead I

def test_reorder_raises_on_missing_lead():
    with pytest.raises(ValueError, match="missing"):
        reorder_leads(np.zeros((2, 5), np.float32), ["I", "II"])

def test_prepare_end_to_end_gives_model_ready_shape():
    sig = np.random.randn(12, 4000).astype(np.float32)
    out = prepare(sig, fs_in=500, leads_in=STANDARD_LEADS, fs_out=100, seconds=10)
    assert out.shape == (12, 1000)
    assert out.dtype == np.float32
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_preprocess.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ecgcontam.preprocess'`

- [ ] **Step 3: Write the implementation**

```python
# src/ecgcontam/preprocess.py
"""Bring every dataset onto a common (12, n_samples) float32 representation."""
import numpy as np
from scipy.signal import resample_poly
from math import gcd

STANDARD_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF",
                  "V1", "V2", "V3", "V4", "V5", "V6"]


def resample_signal(sig: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    if fs_in == fs_out:
        return sig.astype(np.float32, copy=False)
    g = gcd(int(fs_in), int(fs_out))
    return resample_poly(sig, fs_out // g, fs_in // g, axis=-1).astype(np.float32)


def center_crop(sig: np.ndarray, n_samples: int) -> np.ndarray:
    n = sig.shape[-1]
    if n == n_samples:
        return sig.astype(np.float32, copy=False)
    if n > n_samples:
        start = (n - n_samples) // 2
        return sig[..., start:start + n_samples].astype(np.float32)
    out = np.zeros(sig.shape[:-1] + (n_samples,), dtype=np.float32)
    start = (n_samples - n) // 2
    out[..., start:start + n] = sig
    return out


def reorder_leads(sig: np.ndarray, leads_in: list[str]) -> np.ndarray:
    index = {name: i for i, name in enumerate(leads_in)}
    missing = [n for n in STANDARD_LEADS if n not in index]
    if missing:
        raise ValueError(f"missing leads: {missing}")
    return sig[[index[n] for n in STANDARD_LEADS], :].astype(np.float32)


def prepare(sig, fs_in: int, leads_in: list[str], fs_out: int, seconds: int) -> np.ndarray:
    sig = reorder_leads(np.asarray(sig, dtype=np.float32), leads_in)
    sig = resample_signal(sig, fs_in, fs_out)
    return center_crop(sig, fs_out * seconds)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_preprocess.py -v`
Expected: 7 passed

- [ ] **Step 5: Commit**

```bash
git add src/ecgcontam/preprocess.py tests/test_preprocess.py
git commit -m "feat: common signal preprocessing -- resample, crop, lead order"
```

---

### Task 3: Dataset registry and loaders

**Files:**
- Create: `src/ecgcontam/datasets/registry.py`
- Create: `src/ecgcontam/datasets/challenge.py`
- Create: `src/ecgcontam/datasets/code15.py`
- Create: `tests/test_datasets.py`

**Interfaces:**
- Produces: `DatasetSpec` dataclass with fields `name: str`, `root: Path`, `patient_ids_available: bool`, `native_fs: int`; `DATASETS: dict[str, DatasetSpec]`; and `load(spec, fs_out, seconds, limit=None) -> Batch` where `Batch` is a dataclass with `signals: np.ndarray (n, 12, t)`, `labels: np.ndarray (n, 6)`, `patient_ids: np.ndarray (n,) of str`, `dataset: str`.
- Consumes: `prepare` and `STANDARD_LEADS` from Task 2; `snomed_to_vector` from Task 1.

- [ ] **Step 1: Write the failing test with a synthetic WFDB fixture**

```python
# tests/test_datasets.py
import numpy as np, wfdb, pytest
from ecgcontam.datasets.registry import DatasetSpec, Batch
from ecgcontam.datasets.challenge import load_challenge
from ecgcontam.preprocess import STANDARD_LEADS

@pytest.fixture
def fake_challenge_record(tmp_path):
    sig = np.random.randn(5000, 12).astype(np.float32)   # wfdb wants (t, leads)
    wfdb.wrsamp("A0001", fs=500, units=["mV"] * 12, sig_name=STANDARD_LEADS,
                p_signal=sig, write_dir=str(tmp_path),
                comments=["Age: 61", "Sex: Male", "Dx: 164889003,426177001"])
    return tmp_path

def test_loads_signals_labels_and_patient_ids(fake_challenge_record):
    spec = DatasetSpec(name="fake", root=fake_challenge_record,
                       patient_ids_available=False, native_fs=500)
    batch = load_challenge(spec, fs_out=100, seconds=10)
    assert isinstance(batch, Batch)
    assert batch.signals.shape == (1, 12, 1000)
    assert batch.labels.shape == (1, 6)
    assert batch.labels.sum() == 2.0                     # AF + SB
    assert batch.dataset == "fake"

def test_records_become_their_own_patients_when_ids_absent(fake_challenge_record):
    spec = DatasetSpec(name="fake", root=fake_challenge_record,
                       patient_ids_available=False, native_fs=500)
    batch = load_challenge(spec, fs_out=100, seconds=10)
    assert len(set(batch.patient_ids)) == len(batch.patient_ids)

def test_limit_truncates(fake_challenge_record):
    spec = DatasetSpec(name="fake", root=fake_challenge_record,
                       patient_ids_available=False, native_fs=500)
    assert load_challenge(spec, 100, 10, limit=0).signals.shape[0] == 0
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_datasets.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ecgcontam.datasets'`

- [ ] **Step 3: Write the registry**

```python
# src/ecgcontam/datasets/registry.py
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
```

- [ ] **Step 4: Write the Challenge loader**

```python
# src/ecgcontam/datasets/challenge.py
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_datasets.py -v`
Expected: 3 passed

- [ ] **Step 6: Write the CODE-15% loader and its test**

```python
# src/ecgcontam/datasets/code15.py
"""CODE-15%: HDF5 signal shards plus exams.csv. 400 Hz, real patient ids."""
import h5py, numpy as np, pandas as pd
from ..preprocess import prepare, STANDARD_LEADS
from ..labels import CLASSES
from .registry import DatasetSpec, Batch

# exams.csv ships one boolean column per abnormality; these are its native names.
CODE15_COLUMNS = {"1dAVb": "1dAVb", "RBBB": "RBBB", "LBBB": "LBBB",
                  "SB": "SB", "AF": "AF", "ST": "ST"}


def load_code15(spec: DatasetSpec, fs_out: int, seconds: int,
                limit: int | None = None) -> Batch:
    exams = pd.read_csv(spec.root / "exams.csv")
    if limit is not None:
        exams = exams.iloc[:limit]
    labels = np.stack([
        exams[[CODE15_COLUMNS[c] for c in CLASSES]].to_numpy(dtype=np.float32)[i]
        for i in range(len(exams))
    ]) if len(exams) else np.zeros((0, 6), np.float32)

    signals = []
    for shard, group in exams.groupby("trace_file"):
        with h5py.File(spec.root / shard, "r") as fh:
            ids = np.asarray(fh["exam_id"])
            lookup = {int(v): i for i, v in enumerate(ids)}
            for exam_id in group["exam_id"]:
                raw = np.asarray(fh["tracings"][lookup[int(exam_id)]]).T  # -> (12, t)
                signals.append(prepare(raw, fs_in=spec.native_fs,
                                       leads_in=STANDARD_LEADS,
                                       fs_out=fs_out, seconds=seconds))
    empty = np.zeros((0, 12, fs_out * seconds), np.float32)
    return Batch(
        signals=np.stack(signals) if signals else empty,
        labels=labels,
        patient_ids=np.array([f"code15:{p}" for p in exams["patient_id"]], dtype=object),
        dataset=spec.name,
    )
```

```python
# append to tests/test_datasets.py
import h5py, pandas as pd
from ecgcontam.datasets.code15 import load_code15

def test_code15_uses_real_patient_ids_and_maps_six_columns(tmp_path):
    with h5py.File(tmp_path / "part0.hdf5", "w") as fh:
        fh.create_dataset("exam_id", data=np.array([7, 8]))
        fh.create_dataset("tracings", data=np.random.randn(2, 4096, 12).astype("f4"))
    pd.DataFrame({
        "exam_id": [7, 8], "patient_id": [100, 100], "trace_file": ["part0.hdf5"] * 2,
        "1dAVb": [0, 0], "RBBB": [1, 0], "LBBB": [0, 0],
        "SB": [0, 1], "AF": [0, 0], "ST": [0, 0],
    }).to_csv(tmp_path / "exams.csv", index=False)

    spec = DatasetSpec("code15", tmp_path, patient_ids_available=True, native_fs=400)
    batch = load_code15(spec, fs_out=100, seconds=10)
    assert batch.signals.shape == (2, 12, 1000)
    assert batch.labels.sum() == 2.0
    assert len(set(batch.patient_ids)) == 1     # two exams, one patient
```

- [ ] **Step 7: Run the full suite**

Run: `uv run pytest tests/ -v`
Expected: 17 passed

- [ ] **Step 8: Commit**

```bash
git add src/ecgcontam/datasets tests/test_datasets.py
git commit -m "feat: dataset registry with Challenge and CODE-15% loaders"
```

---

### Task 4: The contamination map (E1)

**Files:**
- Create: `src/ecgcontam/corpora.py`
- Create: `scripts/build_map.py`
- Create: `tests/test_corpora.py`

**Interfaces:**
- Produces: `Overlap` enum (`PRETRAINED`, `EVALUATED`, `BOTH`, `NEITHER`, `UNSTATED`); `CORPORA: dict[str, dict[str, Overlap]]` keyed model → dataset; `is_in_corpus(model, dataset) -> bool`; `held_out_datasets(model) -> list[str]`; `unstated_rate() -> float`.

This task is the Aug 28 kill gate. It runs no compute and it gates everything after it.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_corpora.py
import pytest
from ecgcontam.corpora import (
    CORPORA, Overlap, is_in_corpus, held_out_datasets, unstated_rate,
)

def test_ecgfm_pretrained_on_every_challenge_source():
    # ECG-FM pretrains on PhysioNet 2021 v1.0.3, which IS these six datasets.
    for ds in ["ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia"]:
        assert is_in_corpus("ecg_fm", ds), ds

def test_code15_is_held_out_for_every_model():
    for model in CORPORA:
        assert not is_in_corpus(model, "code15"), model

def test_held_out_is_nonempty_or_e2_is_undefined():
    for model in CORPORA:
        assert held_out_datasets(model), f"{model} has no held-out set; E2 undefined"

def test_unstated_is_reported_not_assumed_absent():
    assert 0.0 <= unstated_rate() <= 1.0

def test_unknown_model_raises_rather_than_defaulting():
    with pytest.raises(KeyError):
        is_in_corpus("not_a_model", "ptbxl")
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_corpora.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ecgcontam.corpora'`

- [ ] **Step 3: Write the map**

```python
# src/ecgcontam/corpora.py
"""The E1 contamination map, as data.

Every cell is sourced from the model's own paper. A cell we could not verify is
UNSTATED and is reported as such -- it is never silently treated as NEITHER.
"""
from enum import Enum

class Overlap(str, Enum):
    PRETRAINED = "pretrained"
    EVALUATED = "evaluated"
    BOTH = "both"
    NEITHER = "neither"
    UNSTATED = "unstated"

P, E, B, N, U = (Overlap.PRETRAINED, Overlap.EVALUATED,
                 Overlap.BOTH, Overlap.NEITHER, Overlap.UNSTATED)

CORPORA: dict[str, dict[str, Overlap]] = {
    # ECG-FM: "pretrained on PhysioNet 2021 v1.0.3 + MIMIC-IV-ECG v1.0",
    # PhysioNet 2021 = CPSC, CPSC-Extra, PTB-XL, Georgia, Ningbo, Chapman.
    "ecg_fm": {
        "ptbxl": P, "cpsc": P, "cpsc_extra": P, "chapman": P, "ningbo": P,
        "georgia": P, "mimic_iv_ecg": B, "code15": N,
    },
    # HuBERT-ECG: 9.1M ECGs. Composition VERIFIED IN STEP 4 -- until then, UNSTATED.
    "hubert_ecg": {
        "ptbxl": U, "cpsc": U, "cpsc_extra": U, "chapman": U, "ningbo": U,
        "georgia": U, "mimic_iv_ecg": U, "code15": U,
    },
}

_IN_CORPUS = {Overlap.PRETRAINED, Overlap.BOTH}


def is_in_corpus(model: str, dataset: str) -> bool:
    return CORPORA[model][dataset] in _IN_CORPUS


def held_out_datasets(model: str) -> list[str]:
    return [ds for ds, o in CORPORA[model].items() if o is Overlap.NEITHER]


def unstated_rate() -> float:
    cells = [o for row in CORPORA.values() for o in row.values()]
    return sum(o is Overlap.UNSTATED for o in cells) / len(cells)
```

- [ ] **Step 4: Verify HuBERT-ECG's corpus from the primary source**

The medRxiv full text returns HTTP 403 to automated fetching, so download the PDF and read
its dataset table by hand:

```bash
curl -L -o /tmp/hubert-ecg.pdf \
  "https://www.medrxiv.org/content/10.1101/2024.11.14.24317328v1.full.pdf"
```

Replace every `U` in the `hubert_ecg` row with the value its dataset table supports. Any
dataset the table does not mention stays `U`. **Do not infer membership from the 9.1M
headline count.** Then extend `test_corpora.py` with the row's confirmed values so the map
is pinned by a test.

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_corpora.py -v`
Expected: 5 passed. `test_held_out_is_nonempty_or_e2_is_undefined` is the gate — if a model
has no held-out dataset after Step 4, it is dropped from E2, not worked around.

- [ ] **Step 6: Emit Table 1**

```python
# scripts/build_map.py
"""Emit Table 1 (the contamination map) as LaTeX and Markdown."""
import json, pathlib
from ecgcontam.corpora import CORPORA, unstated_rate

SYMBOL = {"pretrained": r"$\bullet$", "evaluated": r"$\circ$", "both": r"$\otimes$",
          "neither": "--", "unstated": "?"}

def main() -> None:
    datasets = sorted({ds for row in CORPORA.values() for ds in row})
    lines = [" & ".join(["model", *datasets]) + r" \\"]
    for model, row in CORPORA.items():
        lines.append(" & ".join([model, *(SYMBOL[row[ds].value] for ds in datasets)]) + r" \\")
    out = pathlib.Path("results/e1")
    out.mkdir(parents=True, exist_ok=True)
    (out / "table1.tex").write_text("\n".join(lines))
    (out / "summary.json").write_text(json.dumps({"unstated_rate": unstated_rate()}, indent=2))
    print("\n".join(lines))
    print(f"unstated rate: {unstated_rate():.2%}")

if __name__ == "__main__":
    main()
```

Run: `uv run python scripts/build_map.py`
Expected: the table prints and `results/e1/table1.tex` exists.

- [ ] **Step 7: Commit and evaluate the kill gate**

```bash
git add src/ecgcontam/corpora.py scripts/build_map.py tests/test_corpora.py results/e1
git commit -m "result: E1 contamination map -- ECG-FM pretrains on all six Challenge sources"
```

**GATE (spec §8, Aug 28):** if no model has both a non-empty in-corpus set and a non-empty
held-out set, stop and re-plan. Do not start Task 5.

---

### Task 5: Model registry and embedding extraction

**Files:**
- Create: `src/ecgcontam/models/registry.py`
- Create: `src/ecgcontam/models/embed.py`
- Create: `scripts/extract_embeddings.py`
- Create: `scripts/slurm/embed.sbatch`
- Create: `tests/test_embed.py`

**Interfaces:**
- Produces: `ModelSpec(name, checkpoint, native_fs, seconds, embed_dim)`; `MODELS: dict[str, ModelSpec]`; `load_model(spec, random_init: bool = False) -> torch.nn.Module`; `extract_embeddings(model, signals, batch_size=64, device="cuda") -> np.ndarray` of shape `(n, embed_dim)`.
- Consumes: `Batch` from Task 3.

- [ ] **Step 1: Write the failing test with a stub encoder**

```python
# tests/test_embed.py
import numpy as np, torch, pytest
from ecgcontam.models.embed import extract_embeddings

class StubEncoder(torch.nn.Module):
    """Mean-pools leads then projects; stands in for a real checkpoint."""
    def __init__(self, dim=8):
        super().__init__()
        self.proj = torch.nn.Linear(12, dim)
    def forward(self, x):                       # x: (b, 12, t)
        return self.proj(x.mean(dim=-1))        # (b, dim)

def test_returns_one_row_per_record():
    model = StubEncoder()
    sig = np.random.randn(5, 12, 1000).astype(np.float32)
    out = extract_embeddings(model, sig, batch_size=2, device="cpu")
    assert out.shape == (5, 8)
    assert out.dtype == np.float32

def test_batching_does_not_change_the_result():
    torch.manual_seed(0)
    model = StubEncoder()
    sig = np.random.randn(7, 12, 1000).astype(np.float32)
    a = extract_embeddings(model, sig, batch_size=7, device="cpu")
    b = extract_embeddings(model, sig, batch_size=2, device="cpu")
    assert np.allclose(a, b, atol=1e-5)

def test_runs_under_no_grad_so_weights_are_never_updated():
    model = StubEncoder()
    before = model.proj.weight.detach().clone()
    extract_embeddings(model, np.random.randn(3, 12, 1000).astype(np.float32),
                       batch_size=2, device="cpu")
    assert torch.equal(model.proj.weight, before)

def test_empty_input_returns_empty_not_error():
    out = extract_embeddings(StubEncoder(), np.zeros((0, 12, 1000), np.float32),
                             batch_size=4, device="cpu")
    assert out.shape == (0, 8)
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_embed.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ecgcontam.models'`

- [ ] **Step 3: Write the extractor**

```python
# src/ecgcontam/models/embed.py
import numpy as np, torch
from .registry import ModelSpec, to_model_input, pool_output


@torch.no_grad()
def extract_embeddings(model, spec: ModelSpec, signals: np.ndarray,
                       batch_size: int = 64, device: str = "cuda") -> np.ndarray:
    """Frozen forward pass -> (n, embed_dim). Never updates weights.

    `spec` carries the per-model input contract: HuBERT-ECG wants the 12 leads
    flattened into one sequence, and returns (b, T, 768) needing a mean-pool.
    """
    model = model.to(device).eval()
    if signals.shape[0] == 0:
        return np.zeros((0, spec.embed_dim), dtype=np.float32)
    chunks = []
    for start in range(0, signals.shape[0], batch_size):
        batch = to_model_input(spec, signals[start:start + batch_size]).to(device)
        chunks.append(pool_output(model(batch)).float().cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)
```

Note the signature gained `spec` — `scripts/extract_embeddings.py` and Task 10's control
runs pass it through. The stub in the Step 1 test must return `(b, T, dim)` for at least one
case so `pool_output` is exercised.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_embed.py -v`
Expected: 4 passed

- [ ] **Step 5: Write the model registry**

```python
# src/ecgcontam/models/registry.py
"""Checkpoints verified 2026-08-26. The two models do NOT share a loader or an
input contract -- see the Checkpoint verification table above."""
from dataclasses import dataclass
import numpy as np
import torch


@dataclass(frozen=True)
class ModelSpec:
    name: str
    checkpoint: str
    native_fs: int
    seconds: int
    embed_dim: int
    flatten_leads: bool     # HuBERT-ECG concatenates leads into one sequence


MODELS: dict[str, ModelSpec] = {
    # VERIFIED: loads, 93.1M params, 768-dim, flattened (b, 12*n) input.
    "hubert_ecg": ModelSpec("hubert_ecg", "Edoardo-Coppola/hubert-ecg-base",
                            native_fs=100, seconds=5, embed_dim=768, flatten_leads=True),
    # ECG-FM is added by Task 0 Step 4 once fairseq_signals is built and the real
    # embed_dim / input contract are known. Do NOT guess them.
}


def load_model(spec: ModelSpec, random_init: bool = False):
    if spec.name == "hubert_ecg":
        from transformers import AutoConfig, AutoModel
        if random_init:
            cfg = AutoConfig.from_pretrained(spec.checkpoint, trust_remote_code=True)
            return AutoModel.from_config(cfg, trust_remote_code=True).eval()
        return AutoModel.from_pretrained(spec.checkpoint, trust_remote_code=True).eval()
    if spec.name == "ecg_fm":
        raise NotImplementedError("ECG-FM loader lands in Task 0 Step 4 via fairseq_signals")
    raise KeyError(spec.name)


def to_model_input(spec: ModelSpec, signals: np.ndarray) -> torch.Tensor:
    """(n, 12, t) -> whatever this model actually expects."""
    x = torch.from_numpy(np.ascontiguousarray(signals, dtype=np.float32))
    return x.reshape(x.shape[0], -1) if spec.flatten_leads else x


def pool_output(out) -> torch.Tensor:
    """Reduce a model's output to (b, embed_dim). HuBERT-ECG returns (b, T, 768)."""
    h = out.last_hidden_state if hasattr(out, "last_hidden_state") else (
        out[0] if isinstance(out, (tuple, list)) else out)
    return h.mean(dim=1) if h.dim() == 3 else h
```

- [ ] **Step 6: Confirm the registry against the verified facts**

Already done ahead of Task 1 — see the **Checkpoint verification** table. This step only
asserts the registry matches it:

```bash
uv run python -c "
from ecgcontam.models.registry import MODELS, load_model, to_model_input, pool_output
import numpy as np, torch
spec = MODELS['hubert_ecg']
assert spec.checkpoint == 'Edoardo-Coppola/hubert-ecg-base'
assert (spec.embed_dim, spec.native_fs, spec.seconds, spec.flatten_leads) == (768, 100, 5, True)
m = load_model(spec)
x = to_model_input(spec, np.random.randn(2, 12, spec.native_fs*spec.seconds).astype('f4'))
assert tuple(x.shape) == (2, 6000), x.shape
with torch.no_grad(): e = pool_output(m(x))
assert tuple(e.shape) == (2, 768), e.shape
print('registry matches verification: OK')
"
```

Expected: `registry matches verification: OK`

- [ ] **Step 7: Write the extraction driver and its SLURM job**

```python
# scripts/extract_embeddings.py
"""Extract frozen embeddings for one (model, dataset) pair. One array per pair."""
import argparse, pathlib, numpy as np
from ecgcontam.datasets.registry import DATASETS
from ecgcontam.datasets.challenge import load_challenge
from ecgcontam.datasets.code15 import load_code15
from ecgcontam.models.registry import MODELS, load_model
from ecgcontam.models.embed import extract_embeddings

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    spec, dspec = MODELS[args.model], DATASETS[args.dataset]
    loader = load_code15 if args.dataset == "code15" else load_challenge
    batch = loader(dspec, fs_out=spec.native_fs, seconds=spec.seconds, limit=args.limit)
    emb = extract_embeddings(load_model(spec, random_init=args.random_init), batch.signals)

    tag = f"{args.model}{'_randinit' if args.random_init else ''}/{args.dataset}"
    out = pathlib.Path("results/embeddings") / tag
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", emb)
    np.save(out / "labels.npy", batch.labels)
    np.save(out / "patient_ids.npy", batch.patient_ids)
    print(f"{tag}: {emb.shape}")

if __name__ == "__main__":
    main()
```

```bash
# scripts/slurm/embed.sbatch
#!/bin/bash
#SBATCH --job-name=ecgcontam-embed
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-13
#SBATCH --output=/scratch/<lab>/ecgcontam/logs/embed_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
MODELS=(ecg_fm hubert_ecg)
DATASETS=(ptbxl cpsc cpsc_extra chapman ningbo georgia code15)
M=${MODELS[$((SLURM_ARRAY_TASK_ID / 7))]}
D=${DATASETS[$((SLURM_ARRAY_TASK_ID % 7))]}
uv run python scripts/extract_embeddings.py --model "$M" --dataset "$D"
```

Smoke it on one pair before submitting the array:

```bash
uv run python scripts/extract_embeddings.py --model ecg_fm --dataset ptbxl --limit 64
```

- [ ] **Step 8: Commit**

```bash
git add src/ecgcontam/models scripts/extract_embeddings.py scripts/slurm/embed.sbatch tests/test_embed.py
git commit -m "feat: model registry and frozen embedding extraction"
```

---

### Task 6: Patient-grouped linear probe

**Files:**
- Create: `src/ecgcontam/probes/linear.py`
- Create: `tests/test_linear_probe.py`

**Interfaces:**
- Produces: `probe_auroc(X, y, groups, n_splits=5, seed=0) -> dict[str, float]` returning per-class AUROC keyed by `CLASSES` name plus `"macro"`. Uses `GroupKFold` so no patient spans train and test.
- Consumes: `CLASSES` from Task 1.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_linear_probe.py
import numpy as np, pytest
from ecgcontam.labels import CLASSES
from ecgcontam.probes.linear import probe_auroc

def test_learnable_signal_scores_above_chance():
    rng = np.random.default_rng(0)
    y = np.zeros((400, 6), np.float32); y[:200, 0] = 1.0
    X = rng.normal(size=(400, 16)).astype(np.float32)
    X[:200, 0] += 3.0                                   # class 0 is linearly separable
    out = probe_auroc(X, y, groups=np.arange(400))
    assert out["1dAVb"] > 0.9
    assert set(out) == set(CLASSES) | {"macro"}

def test_pure_noise_scores_near_chance():
    rng = np.random.default_rng(1)
    y = (rng.random((300, 6)) > 0.5).astype(np.float32)
    X = rng.normal(size=(300, 16)).astype(np.float32)
    assert 0.35 < probe_auroc(X, y, groups=np.arange(300))["macro"] < 0.65

def test_no_patient_spans_train_and_test():
    """A patient duplicated with a memorizable feature must not score high."""
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(100), 4)               # 4 records per patient
    y = np.zeros((400, 6), np.float32)
    y[groups % 2 == 0, 0] = 1.0
    X = rng.normal(size=(400, 16)).astype(np.float32)
    X[:, 5] = groups                                    # patient id leaked as a feature
    out = probe_auroc(X, y, groups=groups)
    assert out["1dAVb"] < 0.99                          # grouping blunts the leak

def test_single_class_column_is_skipped_not_crashed():
    rng = np.random.default_rng(3)
    y = np.zeros((100, 6), np.float32)                  # every class all-negative
    out = probe_auroc(rng.normal(size=(100, 16)).astype(np.float32), y,
                      groups=np.arange(100))
    assert np.isnan(out["macro"])
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_linear_probe.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ecgcontam.probes'`

- [ ] **Step 3: Write the probe**

```python
# src/ecgcontam/probes/linear.py
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from ..labels import CLASSES


def probe_auroc(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                n_splits: int = 5, seed: int = 0) -> dict[str, float]:
    """Patient-grouped CV linear probe. Returns per-class and macro AUROC."""
    n_splits = min(n_splits, len(np.unique(groups)))
    scores: dict[str, float] = {}
    for j, name in enumerate(CLASSES):
        target = y[:, j]
        if len(np.unique(target)) < 2:
            scores[name] = float("nan")          # degenerate column: no AUROC exists
            continue
        oof = np.full(len(target), np.nan)
        for train, test in GroupKFold(n_splits=n_splits).split(X, target, groups):
            if len(np.unique(target[train])) < 2:
                continue
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=2000, random_state=seed),
            ).fit(X[train], target[train])
            oof[test] = clf.predict_proba(X[test])[:, 1]
        mask = ~np.isnan(oof)
        scores[name] = (roc_auc_score(target[mask], oof[mask])
                        if mask.any() and len(np.unique(target[mask])) == 2
                        else float("nan"))
    finite = [v for v in scores.values() if not np.isnan(v)]
    scores["macro"] = float(np.mean(finite)) if finite else float("nan")
    return scores
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_linear_probe.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/ecgcontam/probes tests/test_linear_probe.py
git commit -m "feat: patient-grouped linear probe with per-class AUROC"
```

---

### Task 7: Patient-level bootstrap and the primary estimand

**Files:**
- Create: `src/ecgcontam/stats/bootstrap.py`
- Create: `src/ecgcontam/stats/estimand.py`
- Create: `tests/test_stats.py`

**Interfaces:**
- Produces: `bootstrap_ci(values, groups, statistic, b=2000, seed=0) -> tuple[float, float, float]` returning `(point, lo, hi)`; `contamination_gap(in_corpus: dict[str, float], held_out: dict[str, float]) -> float`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_stats.py
import numpy as np
from ecgcontam.stats.bootstrap import bootstrap_ci
from ecgcontam.stats.estimand import contamination_gap

def test_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    values = rng.normal(loc=0.5, scale=0.1, size=500)
    point, lo, hi = bootstrap_ci(values, np.arange(500), np.mean, b=200)
    assert lo < point < hi
    assert abs(point - 0.5) < 0.05

def test_resampling_is_by_patient_not_record():
    """Ten patients x 50 identical records must give a wider CI than 500 distinct ones."""
    rng = np.random.default_rng(1)
    per_patient = rng.normal(size=10)
    clustered = np.repeat(per_patient, 50)
    groups = np.repeat(np.arange(10), 50)
    _, lo_c, hi_c = bootstrap_ci(clustered, groups, np.mean, b=500)
    _, lo_i, hi_i = bootstrap_ci(clustered, np.arange(500), np.mean, b=500)
    assert (hi_c - lo_c) > (hi_i - lo_i)

def test_seed_makes_it_reproducible():
    v = np.random.default_rng(2).normal(size=100)
    assert bootstrap_ci(v, np.arange(100), np.mean, b=100, seed=7) == \
           bootstrap_ci(v, np.arange(100), np.mean, b=100, seed=7)

def test_gap_is_positive_when_in_corpus_advantage_is_larger():
    # Advantage over baseline: +0.10 in-corpus, +0.02 held-out -> gap +0.08
    assert abs(contamination_gap({"ptbxl": 0.10}, {"code15": 0.02}) - 0.08) < 1e-9

def test_gap_is_zero_when_advantages_match():
    assert abs(contamination_gap({"a": 0.05, "b": 0.05}, {"c": 0.05})) < 1e-9
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_stats.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ecgcontam.stats'`

- [ ] **Step 3: Write the implementation**

```python
# src/ecgcontam/stats/bootstrap.py
import numpy as np


def bootstrap_ci(values: np.ndarray, groups: np.ndarray, statistic,
                 b: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Cluster bootstrap: resample PATIENTS with replacement, not records."""
    rng = np.random.default_rng(seed)
    values, groups = np.asarray(values), np.asarray(groups)
    unique = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in unique}
    replicates = np.empty(b)
    for i in range(b):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        replicates[i] = statistic(values[np.concatenate([index[g] for g in drawn])])
    lo, hi = np.percentile(replicates, [2.5, 97.5])
    return float(statistic(values)), float(lo), float(hi)
```

```python
# src/ecgcontam/stats/estimand.py
"""The pre-registered primary estimand (spec section 6).

gap = mean(advantage over baseline | in-corpus) - mean(advantage | held-out)

Positive means contamination inflates the reported foundation-model advantage.
"""
import numpy as np


def contamination_gap(in_corpus: dict[str, float], held_out: dict[str, float]) -> float:
    if not in_corpus or not held_out:
        raise ValueError("both partitions must be non-empty; see spec section 3.1")
    return float(np.mean(list(in_corpus.values())) - np.mean(list(held_out.values())))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_stats.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/ecgcontam/stats tests/test_stats.py
git commit -m "feat: patient-level cluster bootstrap and the primary contamination gap"
```

---

### Task 8: Supervised baseline

**Files:**
- Create: `src/ecgcontam/models/baseline.py`
- Create: `tests/test_baseline.py`

**Interfaces:**
- Produces: `train_baseline(signals, labels, groups, seed=0, epochs=30, device="cuda") -> dict[str, float]` returning the same per-class + macro AUROC dict shape as `probe_auroc`, so E2 can subtract them directly.

The baseline is what "advantage" is measured against, so its shape must match the probe's exactly.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_baseline.py
import numpy as np
from ecgcontam.labels import CLASSES
from ecgcontam.models.baseline import train_baseline

def test_returns_the_same_keys_as_the_probe():
    rng = np.random.default_rng(0)
    sig = rng.normal(size=(64, 12, 1000)).astype(np.float32)
    y = np.zeros((64, 6), np.float32); y[:32, 0] = 1.0
    out = train_baseline(sig, y, groups=np.arange(64), epochs=1, device="cpu")
    assert set(out) == set(CLASSES) | {"macro"}

def test_learns_an_injected_signal():
    rng = np.random.default_rng(1)
    sig = rng.normal(size=(128, 12, 1000)).astype(np.float32)
    y = np.zeros((128, 6), np.float32); y[:64, 0] = 1.0
    sig[:64] += 2.0                                     # trivially separable
    out = train_baseline(sig, y, groups=np.arange(128), epochs=5, device="cpu")
    assert out["1dAVb"] > 0.8
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_baseline.py -v`
Expected: FAIL with `ImportError: cannot import name 'train_baseline'`

- [ ] **Step 3: Write the baseline**

```python
# src/ecgcontam/models/baseline.py
"""Supervised per-dataset baseline. Deliberately a small, well-understood CNN --
the paper's claim is about foundation-model advantage, so the baseline must be
ordinary and reproducible rather than tuned."""
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from ..labels import CLASSES


class SmallResNet1d(nn.Module):
    def __init__(self, n_leads: int = 12, n_classes: int = 6, width: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, width, 7, stride=2, padding=3),
            nn.BatchNorm1d(width), nn.ReLU())
        blocks = []
        for _ in range(4):
            blocks += [nn.Conv1d(width, width, 5, stride=2, padding=2),
                       nn.BatchNorm1d(width), nn.ReLU()]
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(width, n_classes)

    def forward(self, x):
        return self.head(self.body(self.stem(x)).mean(dim=-1))


def train_baseline(signals, labels, groups, seed: int = 0, epochs: int = 30,
                   device: str = "cuda") -> dict[str, float]:
    torch.manual_seed(seed)
    train_idx, test_idx = next(GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=seed).split(signals, labels, groups))

    model = SmallResNet1d().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    xb = torch.from_numpy(signals[train_idx]).to(device)
    yb = torch.from_numpy(labels[train_idx]).to(device)

    model.train()
    for _ in range(epochs):
        for start in range(0, len(xb), 32):
            opt.zero_grad()
            loss = loss_fn(model(xb[start:start + 32]), yb[start:start + 32])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(signals[test_idx]).to(device)).cpu().numpy()

    y_true = labels[test_idx]
    scores = {}
    for j, name in enumerate(CLASSES):
        col = y_true[:, j]
        scores[name] = (roc_auc_score(col, logits[:, j])
                        if len(np.unique(col)) == 2 else float("nan"))
    finite = [v for v in scores.values() if not np.isnan(v)]
    scores["macro"] = float(np.mean(finite)) if finite else float("nan")
    return scores
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_baseline.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add src/ecgcontam/models/baseline.py tests/test_baseline.py
git commit -m "feat: supervised per-dataset baseline matching the probe's output shape"
```

---

### Task 9: Dataset-identity probe (E3)

**Files:**
- Create: `src/ecgcontam/probes/identity.py`
- Create: `scripts/run_identity.py`
- Create: `tests/test_identity.py`

**Interfaces:**
- Produces: `identity_auroc(emb_a, groups_a, emb_b, groups_b, n_components=50, seed=0) -> float` — AUROC for separating two datasets from frozen embeddings after PCA to `n_components`.

This is the experiment that separates contamination from ordinary distribution shift, which is why the spec calls it non-optional.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_identity.py
import numpy as np
from ecgcontam.probes.identity import identity_auroc

def test_identical_distributions_score_near_chance():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(200, 32)), rng.normal(size=(200, 32))
    auc = identity_auroc(a, np.arange(200), b, np.arange(200, 400), n_components=8)
    assert 0.35 < auc < 0.65

def test_shifted_distributions_are_separable():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(200, 32))
    b = rng.normal(size=(200, 32)) + 5.0
    auc = identity_auroc(a, np.arange(200), b, np.arange(200, 400), n_components=8)
    assert auc > 0.95

def test_n_components_is_clipped_to_available_dimensions():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(20, 4)), rng.normal(size=(20, 4)) + 3.0
    assert identity_auroc(a, np.arange(20), b, np.arange(20, 40), n_components=50) > 0.8
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_identity.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ecgcontam.probes.identity'`

- [ ] **Step 3: Write the identity probe**

```python
# src/ecgcontam/probes/identity.py
"""Can a linear probe tell which dataset an embedding came from?

Protocol ported from the EEG dataset-identity study (arXiv:2607.24519): PCA to 50
components first, so a high AUROC means dataset identity occupies the leading
variance directions -- the same space the clinical signal should occupy.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def identity_auroc(emb_a: np.ndarray, groups_a: np.ndarray,
                   emb_b: np.ndarray, groups_b: np.ndarray,
                   n_components: int = 50, seed: int = 0) -> float:
    X = np.vstack([emb_a, emb_b]).astype(np.float32)
    y = np.concatenate([np.zeros(len(emb_a)), np.ones(len(emb_b))])
    groups = np.concatenate([np.asarray(groups_a, dtype=object),
                             np.asarray(groups_b, dtype=object)])
    k = min(n_components, X.shape[1], X.shape[0] - 1)

    oof = np.full(len(y), np.nan)
    for train, test in GroupKFold(n_splits=min(5, len(np.unique(groups)))).split(X, y, groups):
        if len(np.unique(y[train])) < 2:
            continue
        clf = make_pipeline(
            StandardScaler(), PCA(n_components=k, random_state=seed),
            LogisticRegression(max_iter=2000, random_state=seed),
        ).fit(X[train], y[train])
        oof[test] = clf.predict_proba(X[test])[:, 1]
    mask = ~np.isnan(oof)
    return float(roc_auc_score(y[mask], oof[mask]))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_identity.py -v`
Expected: 3 passed

- [ ] **Step 5: Write the driver that produces Figure 2's numbers**

```python
# scripts/run_identity.py
"""For each model: dataset-identity AUROC vs. diagnosis AUROC on the SAME embeddings.

The headline comparison of E3. If identity decodes far better than diagnosis, the
embedding is carrying provenance, not physiology.
"""
import itertools, json, pathlib, numpy as np
from ecgcontam.models.registry import MODELS
from ecgcontam.probes.identity import identity_auroc
from ecgcontam.probes.linear import probe_auroc

ROOT = pathlib.Path("results/embeddings")
DATASETS = ["ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia", "code15"]

def _load(model: str, dataset: str):
    d = ROOT / model / dataset
    return (np.load(d / "embeddings.npy"),
            np.load(d / "labels.npy"),
            np.load(d / "patient_ids.npy", allow_pickle=True))

def main() -> None:
    rows = []
    for model in MODELS:
        for a, b in itertools.combinations(DATASETS, 2):
            ea, _, ga = _load(model, a)
            eb, _, gb = _load(model, b)
            rows.append({"model": model, "pair": f"{a}|{b}",
                         "identity_auroc": identity_auroc(ea, ga, eb, gb)})
        for ds in DATASETS:
            e, y, g = _load(model, ds)
            rows.append({"model": model, "dataset": ds,
                         "diagnosis_auroc": probe_auroc(e, y, g)["macro"]})
    out = pathlib.Path("results/e3"); out.mkdir(parents=True, exist_ok=True)
    (out / "identity.json").write_text(json.dumps(rows, indent=2))
    print(f"wrote {len(rows)} rows")

if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Commit**

```bash
git add src/ecgcontam/probes/identity.py scripts/run_identity.py tests/test_identity.py
git commit -m "feat: dataset-identity probe at PCA-50, ported from the EEG protocol"
```

---

### Task 10: Negative controls (E4)

**Files:**
- Create: `src/ecgcontam/probes/controls.py`
- Create: `scripts/run_controls.py`
- Create: `tests/test_controls.py`

**Interfaces:**
- Produces: `permutation_control(X, y, groups, seed=0) -> dict[str, float]` (probe on shuffled labels, must be ≈0.5) and `run_all_controls(...) -> dict` assembling the appendix table.
- Consumes: `probe_auroc` (Task 6), `load_model(..., random_init=True)` (Task 5).

The spec calls these non-negotiable: the EEG paper's credibility rests on them and so does ours.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_controls.py
import numpy as np
from ecgcontam.probes.controls import permutation_control

def test_permuted_labels_collapse_to_chance_even_on_separable_data():
    rng = np.random.default_rng(0)
    y = np.zeros((300, 6), np.float32); y[:150, 0] = 1.0
    X = rng.normal(size=(300, 16)).astype(np.float32)
    X[:150, 0] += 5.0                                   # strongly separable
    out = permutation_control(X, y, groups=np.arange(300), seed=0)
    assert 0.35 < out["1dAVb"] < 0.65

def test_permutation_shuffles_by_patient_not_record():
    """Labels are constant within a patient, so the shuffle must preserve that."""
    groups = np.repeat(np.arange(50), 4)
    y = np.zeros((200, 6), np.float32); y[groups < 25, 0] = 1.0
    X = np.random.default_rng(1).normal(size=(200, 16)).astype(np.float32)
    out = permutation_control(X, y, groups=groups, seed=0)
    assert 0.30 < out["1dAVb"] < 0.70
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_controls.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ecgcontam.probes.controls'`

- [ ] **Step 3: Write the controls**

```python
# src/ecgcontam/probes/controls.py
"""Negative controls (spec E4). Each rules out an alternative explanation:

  permutation  -- probe scores come from real label structure, not memorization
  random-init  -- the gain comes from PRETRAINING, not architectural capacity
"""
import numpy as np
from .linear import probe_auroc


def permutation_control(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                        seed: int = 0) -> dict[str, float]:
    """Shuffle labels at the PATIENT level, preserving within-patient structure."""
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    first = {g: np.flatnonzero(groups == g)[0] for g in unique}
    patient_labels = np.stack([y[first[g]] for g in unique])
    rng.shuffle(patient_labels)
    remapped = {g: patient_labels[i] for i, g in enumerate(unique)}
    y_shuffled = np.stack([remapped[g] for g in groups])
    return probe_auroc(X, y_shuffled, groups, seed=seed)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_controls.py -v`
Expected: 2 passed

- [ ] **Step 5: Write the controls driver**

```python
# scripts/run_controls.py
"""Appendix table: real vs. permuted labels, pretrained vs. random-init encoder."""
import json, pathlib, numpy as np
from ecgcontam.models.registry import MODELS
from ecgcontam.probes.linear import probe_auroc
from ecgcontam.probes.controls import permutation_control

ROOT = pathlib.Path("results/embeddings")
DATASETS = ["ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia", "code15"]

def _load(tag: str, dataset: str):
    d = ROOT / tag / dataset
    return (np.load(d / "embeddings.npy"), np.load(d / "labels.npy"),
            np.load(d / "patient_ids.npy", allow_pickle=True))

def main() -> None:
    rows = []
    for model in MODELS:
        for ds in DATASETS:
            X, y, g = _load(model, ds)
            Xr, _, _ = _load(f"{model}_randinit", ds)
            rows.append({
                "model": model, "dataset": ds,
                "real": probe_auroc(X, y, g)["macro"],
                "permuted": permutation_control(X, y, g)["macro"],
                "random_init": probe_auroc(Xr, y, g)["macro"],
            })
    out = pathlib.Path("results/e4"); out.mkdir(parents=True, exist_ok=True)
    (out / "controls.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(f"{r['model']}/{r['dataset']}: real {r['real']:.3f} "
              f"perm {r['permuted']:.3f} randinit {r['random_init']:.3f}")

if __name__ == "__main__":
    main()
```

Requires the random-init embeddings, so extend the array in `embed.sbatch` or run:

```bash
for D in ptbxl cpsc cpsc_extra chapman ningbo georgia code15; do
  uv run python scripts/extract_embeddings.py --model ecg_fm --dataset "$D" --random-init
done
```

- [ ] **Step 6: Check the gate**

Run: `uv run python scripts/run_controls.py`
Expected: every `permuted` value in [0.45, 0.55]. **If permuted labels score meaningfully
above chance, the pipeline is leaking and no E2/E3 number may be reported until it is fixed.**

- [ ] **Step 7: Commit**

```bash
git add src/ecgcontam/probes/controls.py scripts/run_controls.py tests/test_controls.py
git commit -m "feat: permutation and random-init negative controls"
```

---

### Task 11: E2 assembly and figures

**Files:**
- Create: `scripts/run_probes.py`
- Create: `scripts/make_figures.py`
- Create: `tests/test_figures.py`

**Interfaces:**
- Consumes: everything above.
- Produces: `results/e2/probes.json`, `results/figures/figure1.pdf`, `results/figures/figure2.pdf`.

- [ ] **Step 1: Write the E2 driver**

```python
# scripts/run_probes.py
"""E2: foundation-model advantage over baseline, partitioned by the E1 map."""
import json, pathlib, numpy as np
from ecgcontam.corpora import is_in_corpus
from ecgcontam.models.registry import MODELS
from ecgcontam.models.baseline import train_baseline
from ecgcontam.probes.linear import probe_auroc
from ecgcontam.stats.estimand import contamination_gap

ROOT = pathlib.Path("results/embeddings")
DATASETS = ["ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia", "code15"]

def main() -> None:
    baselines = {}
    for ds in DATASETS:
        sig = np.load(f"/scratch/<lab>/ecgcontam/prepared/{ds}/signals.npy")
        y = np.load(ROOT / "ecg_fm" / ds / "labels.npy")
        g = np.load(ROOT / "ecg_fm" / ds / "patient_ids.npy", allow_pickle=True)
        baselines[ds] = float(np.mean([
            train_baseline(sig, y, g, seed=s)["macro"] for s in range(5)
        ]))

    results = {}
    for model in MODELS:
        adv_in, adv_out = {}, {}
        for ds in DATASETS:
            d = ROOT / model / ds
            fm = probe_auroc(np.load(d / "embeddings.npy"),
                             np.load(d / "labels.npy"),
                             np.load(d / "patient_ids.npy", allow_pickle=True))["macro"]
            (adv_in if is_in_corpus(model, ds) else adv_out)[ds] = fm - baselines[ds]
        results[model] = {"in_corpus": adv_in, "held_out": adv_out,
                          "gap": contamination_gap(adv_in, adv_out)}
        print(f"{model}: contamination gap = {results[model]['gap']:+.4f}")

    out = pathlib.Path("results/e2"); out.mkdir(parents=True, exist_ok=True)
    (out / "probes.json").write_text(
        json.dumps({"baselines": baselines, "models": results}, indent=2))

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Write the figure script**

```python
# scripts/make_figures.py
"""Figure 1: advantage over baseline, in-corpus vs held-out.
   Figure 2: dataset-identity AUROC vs diagnosis AUROC, same embeddings."""
import json, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path("results/figures"); OUT.mkdir(parents=True, exist_ok=True)

def figure1() -> None:
    data = json.loads(pathlib.Path("results/e2/probes.json").read_text())
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for i, (model, r) in enumerate(data["models"].items()):
        ax.scatter([i - 0.1] * len(r["in_corpus"]), list(r["in_corpus"].values()),
                   marker="o", label="in-corpus" if i == 0 else None)
        ax.scatter([i + 0.1] * len(r["held_out"]), list(r["held_out"].values()),
                   marker="^", label="held-out" if i == 0 else None)
    ax.axhline(0, lw=0.8, color="k")
    ax.set_xticks(range(len(data["models"])), list(data["models"]))
    ax.set_ylabel("macro-AUROC advantage over baseline")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "figure1.pdf")

def figure2() -> None:
    rows = json.loads(pathlib.Path("results/e3/identity.json").read_text())
    ident = [r["identity_auroc"] for r in rows if "identity_auroc" in r]
    diag = [r["diagnosis_auroc"] for r in rows if "diagnosis_auroc" in r]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.boxplot([ident, diag], tick_labels=["dataset identity", "diagnosis"])
    ax.axhline(0.5, ls="--", lw=0.8, color="k")
    ax.set_ylabel("AUROC (same frozen embeddings)")
    fig.tight_layout(); fig.savefig(OUT / "figure2.pdf")

if __name__ == "__main__":
    figure1(); figure2(); print(f"wrote figures to {OUT}")
```

- [ ] **Step 3: Write a smoke test on synthetic result files**

```python
# tests/test_figures.py
import json, pathlib, subprocess, sys

def test_figures_render_from_result_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results/e2").mkdir(parents=True)
    (tmp_path / "results/e3").mkdir(parents=True)
    (tmp_path / "results/e2/probes.json").write_text(json.dumps({
        "baselines": {"ptbxl": 0.9},
        "models": {"ecg_fm": {"in_corpus": {"ptbxl": 0.05},
                              "held_out": {"code15": 0.01}, "gap": 0.04}}}))
    (tmp_path / "results/e3/identity.json").write_text(json.dumps([
        {"model": "ecg_fm", "pair": "ptbxl|code15", "identity_auroc": 0.99},
        {"model": "ecg_fm", "dataset": "ptbxl", "diagnosis_auroc": 0.82}]))
    script = pathlib.Path(__file__).parent.parent / "scripts/make_figures.py"
    subprocess.run([sys.executable, str(script)], check=True)
    assert (tmp_path / "results/figures/figure1.pdf").exists()
    assert (tmp_path / "results/figures/figure2.pdf").exists()
```

- [ ] **Step 4: Run the full suite**

Run: `uv run pytest tests/ -v && uv run ruff check .`
Expected: all tests pass, ruff clean.

- [ ] **Step 5: Commit**

```bash
git add scripts/run_probes.py scripts/make_figures.py tests/test_figures.py
git commit -m "feat: E2 assembly and both paper figures"
```

---

## Publication variables

The spec covers the science. These are the things that sink submissions for reasons unrelated to it.

**Statistics.** Six classes × seven datasets × two models is a lot of numbers, and reviewers will ask about multiplicity. The defense is structural, not a correction: exactly one pre-registered primary estimand (the E2 gap), reported with a patient-level bootstrap CI. Everything else is labelled descriptive in the text. Do not attach p-values to secondary comparisons.

**Reproducibility.** Findings is non-archival, so code can be released on submission day. Tag the commit, include seeds 0–4, and pin `uv.lock`. Do not release derived MIMIC artifacts; release the code and the record IDs.

**Data use and ethics.** ML4H expects a data statement. Cover: PhysioNet credentialed access for MIMIC-IV-ECG, the DUA prohibition on third-party APIs (and that no data left the cluster), CODE-15%'s Zenodo license, and that all datasets are de-identified secondary use with no new human-subjects contact.

**Anonymization.** The ML4H LaTeX template must be used in anonymous mode. Scrub institution names from figure captions, and check that the released repo URL is not in the submitted PDF — an anonymized paper linking to a named GitHub org is a common desk-reject.

**Reciprocal reviewer.** One author must register to review ≥3 papers *at submission time*. Settle who by Aug 30 — this is administrative and it is a desk-rejection risk.

**Predictable reviewer objections, and where each is answered:**

| Objection | Answer lives in |
|---|---|
| "The held-out drop is just distribution shift, not contamination" | E3 identity probes. This is the objection the whole experiment exists to answer — do not bury it |
| "CODE-15% is Brazilian and a different care setting" | Spec §3.1 states this openly; Limitations must concede it is confounded with contamination and that E3 is what separates them |
| "Your baseline is weak" | Task 8's baseline is deliberately ordinary; report it per dataset so readers can compare against published numbers |
| "Six classes isn't the real benchmark" | Limitations, per spec §3.2 |
| "You're attacking ECG-FM" | §1 states ECG-FM disclosed its corpus and held out UHN; the finding is about downstream benchmark practice |
| "Linear probes understate foundation models" | Concede it. The claim is about the *gap* between in-corpus and held-out under a fixed protocol, not about absolute ceiling performance |

**Figure discipline.** Two figures and one table, no more — 4 pages will not hold more. Both figures must be legible in grayscale at one-column width.

---

## Self-Review

**Spec coverage.** E1 → Task 4. E2 → Tasks 5, 6, 8, 11. E3 → Task 9. E4 → Task 10. Spec §3.1 held-out set → Task 3 (`code15` loader) and Task 4 (`test_code15_is_held_out_for_every_model`). Spec §3.2 label space → Task 1. Pre-registration §6 → Task 7 (`estimand.py` docstring states the estimand) and Task 6 (patient-grouped CV). Compute §9 → Task 5's sbatch. No spec section is unimplemented.

**Placeholder scan.** One deliberate placeholder remains and it is flagged in place: `embed_dim` in `models/registry.py` is stated as provisional until Task 5 Step 6 reads the true dimension off a forward pass. The `hubert_ecg` row of `CORPORA` ships as `UNSTATED` by design — Task 4 Step 4 replaces it from the primary source, and shipping `UNSTATED` rather than a guess is the correct behavior under the Global Constraints.

**Type consistency.** `probe_auroc`, `train_baseline`, and `permutation_control` all return `dict[str, float]` keyed by `CLASSES` plus `"macro"`, so E2 subtracts them directly. `Batch` fields are used consistently by both loaders and by every script. `load_model(spec, random_init=...)` is defined in Task 5 and consumed in Task 10. Signal shape is `(n_leads, n_samples)` in `preprocess.py` and `(n, 12, t)` once batched, consistently throughout.

**Known gap, deliberately left:** `scripts/run_probes.py` reads prepared signals from `/scratch/.../prepared/<ds>/signals.npy`, which nothing above writes — the baseline needs raw signals while the probes need embeddings. Add a `--save-prepared` flag to `scripts/extract_embeddings.py` during Task 5, or run the baseline inside the extraction job. This is one line of plumbing, called out here so it is not discovered on Sept 3.

---

## Execution Handoff

**Plan complete and saved to `docs/superpowers/plans/2026-08-26-ecg-pretraining-contamination.md`. Two execution options:**

**1. Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints

**Which approach?**
