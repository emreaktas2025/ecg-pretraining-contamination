# Does pretraining overlap inflate ECG foundation-model benchmarks?

## The question

An ECG foundation model is a large neural network trained on millions of unlabeled ECG
recordings and then reused for diagnosis. Papers compare these models with an ordinary
network trained from scratch, often on public datasets the foundation model was already
trained on. That overlap is called contamination. This project measures whether it makes
the models look better than they are.

## What happened

For each dataset I computed the foundation model's **advantage**: its score minus the
from-scratch baseline's score (macro-AUROC over six diagnoses). The main number, **Δ**, is
the average advantage on datasets the model was trained on, minus the average advantage on
datasets it never saw. A positive Δ means the model looks better on familiar data.

The original analysis, on the model ECG-FM, gave Δ = +0.0737 (95% CI +0.0681 to +0.0799).
That looked like a clear contamination effect.

Then I ran a **placebo**: the same network with random weights, never trained on any ECG,
put through the same pipeline. A network that has seen no data cannot be contaminated. It
gave +0.0716, which is 97% of the effect.

The cause was the baseline. The from-scratch network had been trained badly and failed on
one dataset (Ningbo), so anything compared against it there looked good. Each row below
changes one thing from the row above:

| Baseline | Real model | Placebo | Difference |
|---|---|---|---|
| SmallResNet1d, original recipe, batch 32 | +0.0737 | +0.0716 | +0.0022 |
| SmallResNet1d, strong recipe, batch 32 | +0.0095 | +0.0067 | +0.0027 |
| SmallResNet1d, strong recipe, batch 128 | +0.0148 | +0.0113 | +0.0034 |
| xresnet1d101, strong recipe, batch 128 | +0.0066 | +0.0056 | +0.0010 |

Fixing the training recipe, on the same small network, removes most of the effect: Δ
falls from +0.0737 to +0.0095. The Difference column barely moves, and that is by construction, not a
finding. The real model and its placebo are scored against the same baseline, so the
baseline cancels out of the subtraction. The small changes that remain come from
retraining the baseline, which does not give exactly the same numbers twice.

![Δ for the real model and its placebo, under the original and the strong baseline](results/figures/headline.png)

*Bars are 95% confidence intervals. "Original" is the first row of the table, "strong" the last.*

## The result

With a well-trained baseline, ECG-FM gives Δ = +0.0066 and its placebo +0.0056. Those two
numbers come from separate runs with separately trained baselines, so subtracting them
(+0.0010) mixes in retraining noise. Scored again through one shared baseline, the
real-minus-placebo difference is +0.0028 (95% CI −0.0021 to +0.0079). The interval
includes zero (`results/e12/corrected_ci.json`).

A second model, ST-MEM, was measured against two unseen datasets instead of one. Its Δ was
−0.0062, with a confidence interval that includes zero. Its placebo gave +0.0389, with an
interval that excludes zero, so a gap of this size can appear with no pretraining at all.
(ST-MEM's seen datasets here include CODE-15%, which the pre-registration did not list.)

One check points the other way. After the main result was known, I repeated the ECG-FM
measurement with a different unseen dataset, SPH. There the real model gave Δ = +0.0032
and its placebo −0.0344, a difference of +0.0376 (95% CI +0.0301 to +0.0449), which
excludes zero. With both unseen datasets together the difference is +0.0202 (95% CI
+0.0145 to +0.0254). This analysis was chosen after seeing the main result and rests on
one dataset, so I do not claim it as a contamination effect. It is the one result in this
project that is consistent with one, and it is unexplained.

The pre-registered analysis found no evidence that contamination inflates these
benchmarks. The practical lesson is that a contamination measurement should not be
trusted without a random-weights placebo. Here the placebo explained away one false
effect and exposed a second.

## Fine-tuning

Everything above uses frozen models, where only a small classifier is trained on top. I
also fine-tuned all of ECG-FM. The original training recipe diverged on the largest
dataset, and its numbers (Δ = +0.3346 for the real model, +0.4124 for the placebo) measure
that failure and nothing else. I then changed the recipe twice. Each change was written
down with a pass/fail check before it ran. The first failed its check. The second passed
and gave Δ = +0.0059 for the real model and −0.0083 for its placebo, a difference of
+0.0142. Because the recipe was changed after seeing a result, that number is post-hoc.

Two checks decide how to read it. Both were written down, and committed, before they
ran; the pre-registration text is in the git history at tag `research-record`.

**Is it noise?** No. Retraining three times moved Δ by at most ±0.0016, about a ninth of
the difference.

**Is it dataset size?** The unseen dataset has about 30 times as many patients as the
smallest seen one, and pretraining helps most where training data is scarce. With every
dataset cut to the same number of patients, the difference is no longer positive:

| Patients per dataset | Real model | Placebo | Difference |
|---|---|---|---|
| 100 | +0.0535 | +0.1372 | −0.0837 |
| 300 | +0.0576 | +0.1415 | −0.0840 |
| 1,000 | +0.0302 | +0.0779 | −0.0477 |
| all of them (unequal) | +0.0059 | −0.0083 | +0.0142 |

Neither outcome written down beforehand happened exactly. The difference did not shrink to
about +0.001, and it did not stay near +0.014. It reversed. The frozen models show the
same pattern at the same three sizes (−0.0913, −0.0876, −0.0814).

I read it this way: the positive difference appears only when dataset sizes are unequal,
so it is not evidence of contamination. Two limits on that reading. The difference moves
toward zero as the size grows, and the test stops at 1,000 patients although the smallest
dataset has 3,453, so larger equal sizes were not tested. And both checks ran on the
cluster from a copied source tree, so git cannot confirm they ran exactly the committed
scripts; they ran one day after those scripts were committed.

The numbers are in `results/e8/` and `results/diagnostics/finetune_determinism*.json`.

## Open questions

- At equal dataset sizes the placebo's Δ is larger than the real model's, for frozen and
  fine-tuned models alike. Why was not investigated.
- The SPH result above. A different unseen dataset gave a real-minus-placebo difference
  that excludes zero. Whether that is contamination or something about SPH was not
  investigated.
- Fine-tuning at equal dataset sizes above 1,000 patients was not tested.
- Only two of the five models could be measured. HuBERT-ECG was trained on every dataset
  here, which leaves no unseen dataset to compare against. MERL's pretraining data
  (MIMIC-IV-ECG) was not downloaded. ECGFounder was trained on private data.
- The unseen datasets come from different countries and hospitals than the seen ones, so
  some difference between them is expected for reasons unrelated to contamination.

## Reproduce

```bash
uv sync
uv run pytest -q
uv run python scripts/headline.py   # prints the table above and redraws the figure
```

None of these need a GPU. Training the models does; see `scripts/slurm/`.

## What is where

| | |
|---|---|
| `src/ecgcontam/` | the library: datasets, models, scoring, Δ, and its confidence interval |
| `scripts/` | the experiments, and the cluster jobs in `scripts/slurm/` that ran them |
| `results/` | the saved output behind every number here |
| `tests/` | the suite that pins the claims above to the code |

The project's own record — the pre-registration written before each experiment, and the
thirteen claims that turned out wrong with the commit that corrected each — is in the git
history at tag `research-record`.

## Data, models and licensing

This repository's code (`src/`, `scripts/`, `tests/`) is MIT, in [`LICENSE`](LICENSE). The
result files in `results/` are CC BY 4.0, matching the datasets they derive from.

No ECG data and no model weights are redistributed here. Both keep their own terms:

| | Source | Licence |
|---|---|---|
| PhysioNet/CinC Challenge 2021 v1.0.3 | [10.13026/34va-7q14](https://doi.org/10.13026/34va-7q14) | CC BY 4.0 |
| PTB-XL | [10.13026/kfzx-aw45](https://doi.org/10.13026/kfzx-aw45) | CC BY 4.0 |
| CODE-15% | [10.5281/zenodo.4916206](https://doi.org/10.5281/zenodo.4916206) | CC BY 4.0 |
| SPH | figshare collection 5779802 | CC BY 4.0 |
| MIMIC-IV-ECG | [10.13026/4nqg-sb35](https://doi.org/10.13026/4nqg-sb35) | ODbL v1.0 — named in the map only, never downloaded |
| ECG-FM checkpoint | `wanglab/ecg-fm` | MIT |
| HuBERT-ECG checkpoint | `Edoardo-Coppola/hubert-ecg-base` | **CC BY-NC 4.0** |
| ST-MEM checkpoint and source | [bakqui/ST-MEM](https://github.com/bakqui/ST-MEM) | **CC BY-NC 4.0** |

All datasets are open and de-identified; none needs credentialed access. Two of the three
checkpoints are NonCommercial, so anyone reproducing the ST-MEM or HuBERT-ECG arms is bound
by CC BY-NC 4.0 for that use regardless of this repository's own licence. ST-MEM's source is
not vendored for the same reason: it is imported from a clone supplied through
`ECGCONTAM_STMEM_REPO`, and the loader raises with instructions when that is unset.

`data/dx_mapping_scored.csv` is the scored-diagnosis table published with the
PhysioNet/CinC Challenge 2021 evaluation code, included unchanged to check label codes.
