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

The first run, on the model ECG-FM, gave Δ = +0.0737 (95% CI +0.0681 to +0.0799). That
looked like a clear contamination effect.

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
falls tenfold. The Difference column barely moves, and that is by construction, not a
finding. The real model and its placebo are scored against the same baseline, so the
baseline cancels out of the subtraction. The small changes that remain come from
retraining the baseline, which does not give exactly the same numbers twice.

![Δ for the real model and its placebo, under the original and the strong baseline](docs/headline.png)

*Bars are 95% confidence intervals. "Original" is the first row of the table, "strong" the last.*

## The result

With a well-trained baseline, ECG-FM gives Δ = +0.0066 and its placebo +0.0056. The
difference, +0.0010, is smaller than the pipeline's own run-to-run variation (±0.0011).

A second model, ST-MEM, was measured against two unseen datasets instead of one. Its Δ was
−0.0062, with a confidence interval that includes zero. Its placebo gave +0.0389, with an
interval that excludes zero, so a gap of this size can appear with no pretraining at all.

I found no evidence that contamination inflates these benchmarks, for frozen or fine-tuned
models. The practical lesson is
that a contamination measurement should not be trusted without a random-weights placebo.
Here the placebo explained away one false effect and exposed a second.

## Fine-tuning

Everything above uses frozen models, where only a small classifier is trained on top. I
also fine-tuned all of ECG-FM. The first training recipe diverged on the largest dataset.
A corrected one trained stably and gave Δ = +0.0059 for the real model and −0.0083 for
its placebo, a difference of +0.0142.

Two checks decide how to read that number. Both were written down before they ran
([docs/PREREGISTRATION.md](docs/PREREGISTRATION.md)).

**Is it noise?** No. Retraining three times moved Δ by at most ±0.0016, about a ninth of
the difference.

**Is it dataset size?** The unseen dataset is 35 times larger than the smallest seen one,
and pretraining helps most where training data is scarce. With every dataset cut to the
same number of patients, the difference is no longer positive:

| Patients per dataset | Real model | Placebo | Difference |
|---|---|---|---|
| 100 | +0.0535 | +0.1372 | −0.0837 |
| 300 | +0.0576 | +0.1415 | −0.0839 |
| 1,000 | +0.0302 | +0.0779 | −0.0477 |
| all of them (unequal) | +0.0059 | −0.0083 | +0.0142 |

Neither outcome written down beforehand happened exactly. The difference did not shrink to
about +0.001, and it did not stay near +0.014. It reversed. I read it this way: the
positive difference does not survive equal dataset sizes, so it is not evidence of
contamination. The frozen models show the same pattern at the same three sizes (−0.0913,
−0.0876, −0.0814).

The numbers are in `results/e8/` and `results/diagnostics/finetune_determinism*.json`.

## Open questions

- At equal dataset sizes the placebo's Δ is larger than the real model's, for frozen and
  fine-tuned models alike. Why was not investigated.
- Only two models could be measured. The others were trained on private data or on data
  this project did not download.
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
| `scripts/` | the experiments and the cluster jobs that ran them; [index](scripts/README.md) |
| `results/` | the saved output behind every number here |
| [`RETRACTIONS.md`](RETRACTIONS.md) | every claim in this project that turned out wrong, and how it was caught |
| [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) | what was committed to before each experiment ran |
| [`ABSTRACT.md`](ABSTRACT.md) | a 300-word summary |

Data: PhysioNet/CinC Challenge 2021, PTB-XL, CODE-15% and SPH, all public and CC BY 4.0.
Licenses are in [`LICENSES.md`](LICENSES.md).
