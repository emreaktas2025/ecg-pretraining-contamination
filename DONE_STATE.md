# DONE_STATE — ml4h-contamination

> **Done-state version:** 5 · **Last synchronized:** 2026-12-03
> **Plan of record:** `docs/superpowers/specs/2026-12-03-portfolio-finish-design.md`
> (superpowers - external, read-only) · `PLAN.md` (a short pointer to it)

<!-- done-state-sync
docs/superpowers/specs/2026-12-03-portfolio-finish-design.md 2e0df29f4317ec13
PLAN.md 3bbc537f616f56cc
-->

**Evidence tags.** `[observed]` = computed in this repository, source named. `[expected]` =
what the design should produce, not yet measured. `[hypothesis]` = an open question.
`[assumption]` = inferred while writing this; listed at the end. Version 4 of this document
(861 lines, written for a journal submission) is at `git show research-record:DONE_STATE.md`.

## 1. What this project is

A finished measurement study, kept as a portfolio project and ready to become an abstract
or journal paper through the CCRC. It asks whether ECG foundation models look better on
public datasets they were pretrained on ("contamination") than on datasets they never saw.
It finds no evidence that they do, and shows that the first analysis, which said they did,
was fully explained by a random-weights placebo.

## 2. What exists when it is done

| Path | Holds |
|---|---|
| `README.md` | the finding, the mistake, and what caught it, in about 500 words |
| `ABSTRACT.md` | a 300-word structured abstract |
| `RETRACTIONS.md` | twelve claims that were wrong, how each was caught, and the fixing commit |
| `docs/PREREGISTRATION.md` | what was committed to before each experiment, unedited |
| `src/ecgcontam/` | datasets, models, scoring, the gap, and its bootstrap interval |
| `scripts/` | one script per experiment; `scripts/slurm/` holds the cluster jobs that ran them |
| `results/` | the saved output behind every number quoted anywhere in the repo |
| `tests/` | tests that fail if a core calculation gives a wrong answer |

The branch is merged to `main` and tagged `v1.0`. Tag `research-record` holds everything
that was cut.

## 3. How the measurement works

1. **Map.** For 5 models and 8 public datasets, record from each model's own paper whether
   the dataset was in its pretraining data (`src/ecgcontam/corpora.py`, `results/e1/`).
2. **Embed.** Run each dataset through the frozen model and save one vector per recording.
3. **Score.** Train a logistic regression on those vectors, and train a from-scratch
   baseline network on the raw signals. Score both by macro-AUROC over six diagnoses, on
   patient-disjoint folds.
4. **Gap.** Advantage = model score minus baseline score. The gap, Δ, is the mean advantage
   on pretraining datasets minus the mean advantage on unseen datasets
   (`src/ecgcontam/stats/estimand.py`).
5. **Interval.** Resample patients, not recordings, 2,000 times within each dataset
   (`src/ecgcontam/stats/bootstrap.py`).
6. **Placebo.** Repeat steps 2 to 5 with the same network at random weights. Every real run
   has one at identical settings, which `tests/test_arm_pairing.py` checks across the
   cluster job scripts.

Embedding and baseline training ran on BlueHive GPUs. Everything from saved results onward
runs on a laptop.

## 4. Results

| Claim | Value | Source |
|---|---|---|
| First analysis, ECG-FM | Δ = +0.0737, 95% CI +0.0681 to +0.0799 `[observed]` | `results/e2/probes.json` |
| Its placebo | +0.0716 `[observed]` | `results/e4/placebo.json` |
| Well-trained baseline, ECG-FM | Δ = +0.0066, CI +0.0010 to +0.0129 `[observed]` | `results/e2/probes_xresnet1d101.json` |
| Its placebo | +0.0056, CI −0.0015 to +0.0128 `[observed]` | `results/e4/placebo_xresnet1d101.json` |
| Run-to-run tolerance of Δ | ±0.0011 `[observed]` | `results/e4/determinism_diag_strong.json` |
| ST-MEM | Δ = −0.0062, CI −0.0213 to +0.0089 `[observed]` | `results/e2/probes_st_mem_xresnet1d101.json` |
| Its placebo | +0.0389, CI +0.0185 to +0.0595 `[observed]` | `results/e4/placebo_st_mem_xresnet1d101.json` |
| Fine-tuned ECG-FM, real minus placebo, full data | +0.0142 `[observed]` | `results/e8/finetune_a2.json`, `finetune_a2_placebo.json` |
| Fine-tuning run-to-run tolerance (E13) | ±0.0012 real, ±0.0016 placebo `[observed]` | `results/diagnostics/finetune_determinism*.json` |
| Same difference at 100 / 300 / 1,000 patients per dataset (E14) | −0.0837 / −0.0839 / −0.0477 `[observed]` | `results/e8/finetune_a2_n*.json` |

`scripts/headline.py` rebuilds the four-row table in the README from these files, and
`tests/test_headline.py` fails if they stop matching.

**Fine-tuning.** The +0.0142 is larger than noise but does not survive equal dataset
sizes: at every equal budget the real model's gap is smaller than its placebo's. It is
reported as not being evidence of contamination, with the note that neither outcome
written down beforehand (shrink to about +0.001, or stay near +0.014) happened exactly.

## 5. Decisions that shaped it

- **The placebo is part of every measurement.** A real run is never read without it.
- **The partition is fixed before any scoring.** A dataset cannot change sides after results
  are seen.
- **Label budgets are patient counts, never fractions.** Fractions would give the largest
  dataset far more training data and create an effect by themselves.
- **Nothing is reported more precisely than the pipeline reproduces.** The baseline does not
  retrain to identical numbers, so ±0.0011 is stated next to a +0.0010 difference.
- **The science is frozen.** E13 and E14 run once; nothing new follows from them.
- **Mistakes stay visible.** `RETRACTIONS.md` is a page for people, not a test.

## 6. Testing

201 tests in about 35 seconds `[observed: uv run pytest -q, 2026-12-03, commit 03be01a]`,
down from 761 in 4 minutes 32 seconds. A test exists only if a wrong answer in a core
calculation would fail it, or it is the one smoke test of a loader or model. Each file
opens with a line naming what it protects. Three planted bugs were used to check the cut:
swapped gap operands and a silently capped budget were caught; record-level resampling was
not, by this suite or the original, and the test for it was tightened until it was.

## 7. Reproducing it

`uv sync`, `uv run pytest -q`, `uv run python scripts/headline.py`. No GPU. This works
from a clean clone `[expected]`, checked at milestone M4.

## 8. Limits

- Two models have a measured gap. The other three in the map were pretrained on private
  data or on data this project did not download.
- Unseen datasets come from different countries and hospitals than seen ones, so the gap
  mixes contamination with ordinary differences between datasets.
- ECG-FM has one unseen dataset in its primary analysis, so that analysis cannot see
  variation between unseen datasets.
- All primary results use frozen models. Fine-tuning is covered only by the E8 run and
  its two follow-ups.

## 9. Definition of done

The six checks in the design: a README and abstract; the author can explain every claim
in the README; a small fast test suite; one command that rebuilds the headline table and
figure; an honest retractions page and fine-tuning paragraph; merged, tagged, and stopped.

## Plan divergence

- E13 and E14 were not submitted by this plan. They had already run on 2026-09-30
  (jobs 2016254 to 2016260) and their results were never copied down. They were copied
  on 2026-12-03 and read by the rules in `docs/PREREGISTRATION.md`.
- The cluster wrote E14's results into `results/e8/` and E13's into
  `results/diagnostics/`, so there are no `results/e13/` or `results/e14/` folders.
- Scripts and job files still cite "PLAN.md section 6" in comments. That text now lives in
  `docs/PREREGISTRATION.md`. The comments were left as written because they describe runs
  that already happened.

## Assumptions

- `[assumption]` "CCRC" means the University of Rochester's Clinical Cardiovascular
  Research Center. The author did not correct this reading but did not confirm it either.
- `[assumption]` The repository keeps the name `ml4h-contamination`.
