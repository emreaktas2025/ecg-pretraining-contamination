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

I found no evidence that contamination inflates these benchmarks. The practical lesson is
that a contamination measurement should not be trusted without a random-weights placebo.
Here the placebo explained away one false effect and exposed a second.

## Fine-tuning

Everything above uses frozen models, where only a small classifier is trained on top.
When all of ECG-FM is fine-tuned instead, the first training recipe diverged, and a
corrected one gave a real-minus-placebo difference of +0.0142. That number cannot be
interpreted yet. It tracks dataset size, and its run-to-run variation has not been
measured. The two runs that test those explanations are specified in
[docs/PREREGISTRATION.md](docs/PREREGISTRATION.md).

## Open questions

- Is the fine-tuning difference real, noise, or an effect of dataset size?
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
| `scripts/` | the experiments, and `scripts/slurm/` for the cluster jobs that ran them |
| `results/` | the saved output behind every number here |
| [`paper/main.pdf`](paper/main.pdf) | a longer write-up of the frozen-model results, not updated since September 2026 |
| [`RETRACTIONS.md`](RETRACTIONS.md) | every claim in this project that turned out wrong, and how it was caught |
| [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) | what was committed to before each experiment ran |
| [`ABSTRACT.md`](ABSTRACT.md) | a 300-word summary |

Data: PhysioNet/CinC Challenge 2021, PTB-XL, CODE-15% and SPH, all public and CC BY 4.0.
Licenses are in [`LICENSES.md`](LICENSES.md).
