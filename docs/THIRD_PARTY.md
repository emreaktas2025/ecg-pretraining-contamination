# Third-party models, data and licences

A project that audits other people's data disclosure should get its own provenance right.
This file records what this project uses, under what terms, and what that permits.

Verified 2026-09-08 against each source's own licence declaration.

## Model checkpoints

| Model | Source | Licence | Redistributed here? |
|---|---|---|---|
| ECG-FM | `wanglab/ecg-fm` (HuggingFace) | **MIT** | No — cluster-staged |
| HuBERT-ECG base | `Edoardo-Coppola/hubert-ecg-base` (HuggingFace) | **CC BY-NC 4.0** | No — fetched at run time |
| ST-MEM (`st_mem_vit_base`) | [bakqui/ST-MEM](https://github.com/bakqui/ST-MEM), VUNO Inc. | **CC BY-NC 4.0** | No — user-supplied clone + Google Drive checkpoint |

**Two of the three encoders are NonCommercial.** Academic research use is exactly what
CC BY-NC 4.0 permits, so the study itself is unencumbered. Two consequences follow, and both
are already enforced in code:

1. **ST-MEM's source is not vendored into this repository.** It is imported from a separate
   clone the user provides via `ECGCONTAM_STMEM_REPO`. Copying CC BY-NC code into a
   repository this project promises to release would encumber the entire release. The
   `ImportError` raised when that variable is unset says so, so the next person to hit it
   does not "helpfully" copy the source in.
2. **No model weights, and no embeddings derived from them, are committed.** `results/`
   contains metrics and provenance as JSON. Embeddings live on `/scratch` and stay there.

## Datasets

| Dataset | Source | Licence | Access |
|---|---|---|---|
| PhysioNet/CinC Challenge 2021 v1.0.3 | [10.13026/34va-7q14](https://doi.org/10.13026/34va-7q14) | CC BY 4.0 | Open |
| PTB-XL (canonical release) | [10.13026/kfzx-aw45](https://doi.org/10.13026/kfzx-aw45) | CC BY 4.0 | Open |
| CODE-15% | [10.5281/zenodo.4916206](https://doi.org/10.5281/zenodo.4916206) | CC BY 4.0 | Open |
| SPH (Shandong Provincial Hospital) | figshare collection 5779802; Liu et al., *Sci Data* 9:272 (2022) | CC BY 4.0 | Open |
| MIMIC-IV-ECG | [10.13026/4nqg-sb35](https://doi.org/10.13026/4nqg-sb35) | ODbL v1.0 | Open — **map only, never downloaded** |

`data/dx_mapping_scored.csv` is the scored-diagnosis table published with the PhysioNet/CinC
Challenge 2021 evaluation code. It is included unchanged and is used to check label codes.

**No credentialed access is required anywhere in this project.** Earlier drafts of the
write-up said MIMIC-IV-ECG was "accessed under PhysioNet terms" and described the data as
"credentialed-access". Both were wrong: MIMIC-IV-ECG is headed *Database Open Access* on its
landing page, and it was never downloaded — it appears only as a corpus that ECG-FM and MERL
pretrained on.

## This repository's own licence

Code is MIT and result files are CC BY 4.0; see [`LICENSES.md`](../LICENSES.md).

- The project's own code is independent of the NonCommercial models. It contains none of
  their source and redistributes none of their weights, so it can carry a permissive
  licence without conflict.
- What cannot be made permissive is the result of running it with those checkpoints. Anyone
  reproducing the ST-MEM or HuBERT-ECG arms is bound by CC BY-NC 4.0 for that use,
  regardless of what this repository says.

## Software

`fairseq_signals` (ECG-FM's loader) is a cluster-only build and is not vendored either; the
loader raises with install instructions rather than failing obscurely.
