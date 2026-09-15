# Licensing

Three different things live in this repository and they are not all covered by
the same licence.

| What | Licence | Where |
|---|---|---|
| Code — `scripts/`, `src/`, `tests/` | MIT | `LICENSE` |
| Paper and result artifacts — `paper/`, `results/` | CC BY 4.0 | this file |
| Data | not ours to license | see below |

## Why permissive, on a paper about auditability

This study's argument is that a benchmark number cannot be trusted unless the
partition behind it, the comparator it was measured against, and the control
that says whether the effect survives can all be inspected. A restrictive
licence on the code implementing that argument would be self-defeating: the
point of releasing it is that a reader can rerun the estimand against their own
partition, their own comparator, and disagree with us in detail.

MIT rather than Apache-2.0 for the code, because there is no patent surface
here worth a grant clause and MIT is what reusers of research code expect.
CC BY 4.0 for the paper and artifacts, which matches TMLR's open access terms
and matches the licence the underlying datasets already carry.

## Data are not covered by either

No ECG data are redistributed here. The datasets keep their own terms, and all
of them are de-identified secondary data needing no credentialed access:

- PhysioNet/CinC Challenge 2021 v1.0.3, PTB-XL, CODE-15% — CC BY 4.0
- SPH (Shandong Provincial Hospital) — CC BY 4.0, figshare collection 5779802
- MIMIC-IV-ECG — enters only as a named pretraining corpus in the contamination
  map. It was never downloaded and none of it is reproduced here.

Model checkpoints (ECG-FM, HuBERT-ECG, ST-MEM) are obtained from their authors
under their own terms and are not redistributed.

## Anonymity, until acceptance

This repository is private and the submission is anonymous. This file names a
copyright holder, so **publishing the repository before the paper is accepted
would deanonymize the submission**. The paper's availability statement says
"code and artifacts follow on acceptance" for exactly this reason.
