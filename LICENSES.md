# Licensing

Three different things live in this repository and they are not all covered by
the same licence.

| What | Licence | Where |
|---|---|---|
| Code — `scripts/`, `src/`, `tests/` | MIT | `LICENSE` |
| Result files — `results/` | CC BY 4.0 | this file |
| Data | not ours to license | see below |

## Why permissive

The point of releasing this is that a reader can rerun the measurement with their own
datasets and their own baseline, and disagree in detail. MIT for the code, because that is
what reusers of research code expect. CC BY 4.0 for the result files, which matches the
licence the underlying datasets already carry.

## Data are not covered by either

No ECG data are redistributed here. The datasets keep their own terms, and all
of them are de-identified secondary data needing no credentialed access:

- PhysioNet/CinC Challenge 2021 v1.0.3, PTB-XL, CODE-15% — CC BY 4.0
- SPH (Shandong Provincial Hospital) — CC BY 4.0, figshare collection 5779802
- MIMIC-IV-ECG — enters only as a named pretraining corpus in the contamination
  map. It was never downloaded and none of it is reproduced here.

Model checkpoints (ECG-FM, HuBERT-ECG, ST-MEM) are obtained from their authors
under their own terms and are not redistributed.
