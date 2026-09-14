# Pretraining contamination in ECG foundation models

Do ECG foundation-model benchmarks score models on datasets those models were pretrained
on — and if so, how much of the reported advantage is that overlap?

This repository contains the full measurement: a contamination map built from primary
sources, a pre-registered estimand for what the overlap costs, and the negative control that
turns out to matter more than either.

**Status:** two models, held-out arms of one and two datasets, plus a record-level duplication
audit of the benchmark itself. Preparing submission to [TMLR](https://jmlr.org/tmlr/). See [`PLAN.md`](PLAN.md) for the
plan of record and [`DONE_STATE.md`](DONE_STATE.md) for the system as it will exist when
finished.

---

## The headline

A naive reading of this pipeline reports a large contamination effect:

```
Δ = +0.0737   95% CI [+0.0681, +0.0799]   ← excludes zero
```

It is an artifact, and two pre-registered checks say so.

1. **It is one dataset.** The supervised comparator collapsed on Ningbo — macro-AUROC 0.6052,
   with sinus bradycardia scoring *below chance* at 36% prevalence. Leave-one-dataset-out
   takes the estimand from +0.0737 to **+0.0140** when Ningbo is dropped.
2. **A random-initialised encoder reproduces 97% of it.** An encoder that has never seen an
   ECG cannot have been contaminated by one. The estimand was measuring where the comparator
   failed; the contamination partition was incidental.

Under a comparator that does not collapse:

| | Δ | 95% CI |
|---|---|---|
| pretrained | **+0.0066** | [+0.0010, +0.0129] |
| random-init placebo | **+0.0056** | [−0.0015, +0.0128] |
| difference | **+0.0010** | |

And the reason that isn't just a story about picking a better comparator — each
step below changes exactly one thing, and every arm carries its own placebo:

| comparator | changed | Δ | placebo | difference |
|---|---|---|---|---|
| SmallResNet1d, original, 32 | — | +0.0737 | +0.0716 | **+0.0022** |
| SmallResNet1d, **strong**, 32 | recipe | +0.0095 | +0.0067 | **+0.0027** |
| SmallResNet1d, strong, **128** | batch | +0.0148 | +0.0113 | **+0.0034** |
| **xresnet1d101**, strong, 128 | architecture | +0.0066 | +0.0056 | **+0.0010** |

96% of the fall comes from the **training recipe**, at unchanged architecture.
The retracted headline wasn't produced by using a small network; it was produced
by training it badly — which is cheaper to do by accident and harder to see.

The estimand swings tenfold across those rows. The difference between an arm and
its own placebo does not move. That's a stronger claim than "no effect survives a
sound comparator", and it doesn't ask you to agree about which comparator is sound.

**We find no evidence that pretraining contamination inflates ECG-FM's measured advantage on
the datasets it was pretrained on** — and the reason that null is worth reporting is that the
same code, one comparator earlier, said the opposite with a confident interval.

A second model, ST-MEM, has a held-out arm of *two* datasets, so its bootstrap sees
between-dataset variation the first one structurally could not. It gives a second null — and
its placebo does something the first one didn't:

| comparator | Δ (pretrained) | Δ (random-init placebo) |
|---|---|---|
| SmallResNet1d, strong, 32 | +0.0043 — covers zero | **+0.0491** — excludes zero |
| SmallResNet1d, strong, 128 | +0.0013 — covers zero | **+0.0479** — excludes zero |
| xresnet1d101, strong, 128 | −0.0062 — covers zero | **+0.0389** — excludes zero |

An encoder that has never seen an ECG cannot have been contaminated by one. At all three
comparators the real arm reports nothing and the placebo reports a significant effect, with
the difference constant to within 0.002 — so this isn't an artifact of one preferred
comparator. One model's placebo explains away a large effect; the other's manufactures one out
of nothing. They fail in opposite directions and make the same point:

> **The placebo, not the estimand, is the load-bearing part of a contamination measurement.**

The null is not a ceiling effect: at equal per-dataset budgets of 100, 300 and 1,000 labelled
patients the pretrained encoder never exceeds its placebo, with non-overlapping intervals at
every budget.

## What is in here

| | |
|---|---|
| [`PLAN.md`](PLAN.md) | plan of record — claim, experiments, pre-registration, gates |
| [`DONE_STATE.md`](DONE_STATE.md) | the finished system: architecture, decisions, results, limits |
| `src/ecgcontam/` | the library: corpus map, datasets, encoders, probes, estimand, bootstrap |
| `scripts/`, `scripts/slurm/` | runnable experiments and their SLURM jobs |
| `tests/` | 652 tests |
| `paper/` | LaTeX source (TMLR style, vendored) and the compiled PDF |
| `results/` | every artifact behind every reported number |

## Design decisions worth knowing about

**The partition is fixed before any probe runs.** A dataset assigned to the in-corpus or
held-out column cannot move after results are seen, or the estimand would be unfalsifiable.

**Every real arm ships with a matched placebo**, at identical settings — enforced in the sweep
scripts and asserted in the test suite, not left to discipline.

**Label budgets are absolute patient counts, never fractions.** A fraction confounds the
estimand with dataset size in the direction that manufactures an effect: the held-out corpus
has 102,385 patients against the smallest in-corpus dataset's 3,453, so a 1% budget hands the
subtracted side up to 29× more supervision. `sampling.py` raises rather than silently capping
when a dataset cannot meet a budget.

**A restricted budget starves the comparator unless you stop it.** At 100 patients and batch
128, a fixed epoch count gives a 101-layer network ~30 optimiser steps while a logistic
regression on frozen embeddings converges regardless — which manufactures a "foundation-model
advantage" that is really an untrained baseline. A `min_steps` floor prevents it.

**Nothing is reported closer than the pipeline reproduces.** The supervised comparator is not
bit-reproducible — Chapman returns macro-AUROC 0.9659 / 0.9593 / 0.9637 across three refits in
one process while PTB-XL returns the same number three times, cuDNN picking a nondeterministic
kernel for one tensor shape and not the other. That gives the estimand a measured tolerance of
±0.0011, which is *larger* than ECG-FM's headline real-minus-placebo difference of +0.0010. The
paper says so rather than letting three digits imply a precision the pipeline does not have.

**A real arm is never readable without its placebo.** That was enforced in one script and
assumed everywhere else until a second model exposed the gap: a placebo that kept
`run_placebo.py`'s `--model ecg_fm` default would have written a file named for ST-MEM holding
ECG-FM's control, with no field anywhere downstream for the two artifacts to disagree on.
[`tests/test_arm_pairing.py`](tests/test_arm_pairing.py) now checks the whole SLURM corpus.

**Every retraction is a test.** Five claims in this project were retracted after being found
wrong, and each was later found still sitting somewhere the retraction had missed.
[`tests/test_retracted_claims.py`](tests/test_retracted_claims.py) makes each one permanent:
the failure message carries the claim, why it was wrong, and the commit that retracted it. It
also fails on an unfilled `\resultTODO` or a `TODO` in a printed bibliography field, because
a paper about other people's documentation practice cannot ship either.

## Running it

```bash
uv sync
uv run pytest -q                       # 652 tests, no GPU, no cluster
uv run python scripts/make_paper_figures.py
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
#   -> 13 pages: a 10-page body and a 3-page appendix. TMLR sets no page
#      limit; the style files are checked in, so this builds from a clean clone.
```

Experiments need staged data and a GPU. Cluster policy — what may run on a login node and
what must be wrapped in an allocation — is in [`CLAUDE.md`](CLAUDE.md) and is binding.

## Data

PhysioNet/CinC Challenge 2021 v1.0.3, PTB-XL, and CODE-15%, all CC BY 4.0. No credentialed
access is required and no data leaves the compute environment. MIMIC-IV-ECG appears only in
the corpus map, as a dataset the audited models pretrained on; it was never downloaded.

## History

The four-page ML4H 2026 Findings version is preserved at tag `ml4h-2026-findings`. It was
complete and submittable on 2026-09-08 and was not submitted; the work is being extended for
an archival venue instead.
