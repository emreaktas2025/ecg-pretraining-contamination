# Abstract

**Background.** ECG foundation models are neural networks pretrained on large collections
of unlabeled recordings. They are usually benchmarked against a network trained from
scratch, often on public datasets that were part of their own pretraining data. Whether
this overlap, called contamination, inflates their reported advantage is rarely tested.

**Methods.** I mapped the pretraining data of five ECG foundation models against eight
public datasets using each model's primary sources. For two models, ECG-FM and ST-MEM, I
computed the advantage over a supervised baseline (macro-AUROC across six diagnoses) on
each dataset, and defined Δ as the mean advantage on pretraining datasets minus the mean
advantage on unseen datasets. Confidence intervals came from a patient-level bootstrap.
Every measurement was repeated with a placebo: the same network with random weights,
which has seen no data and so cannot be contaminated.

**Results.** The original analysis gave Δ = +0.0737 (95% CI +0.0681 to +0.0799) for
ECG-FM, an apparent contamination effect. The placebo gave +0.0716, reproducing 97% of
it. The effect came from a poorly trained baseline that failed on one dataset. With a
well-trained baseline, Δ was +0.0066 for ECG-FM and +0.0056 for its placebo. Scored
through one shared baseline, the real-minus-placebo difference was +0.0028 (95% CI
−0.0021 to +0.0079). For ST-MEM, measured against two unseen datasets, Δ was −0.0062
(95% CI −0.0213 to +0.0089), while its placebo gave +0.0389 (95% CI +0.0185 to +0.0595).
In a post-hoc repeat with a different unseen dataset (SPH), the ECG-FM difference was
+0.0376 (95% CI +0.0301 to +0.0449). When ECG-FM was fine-tuned, under a recipe amended
after the original one diverged, the difference was +0.0142, larger than run-to-run
variation (±0.0016). At equal budgets of 100, 300 and 1,000 patients per dataset it was
−0.0837, −0.0840 and −0.0477. Larger equal budgets were not tested.

**Conclusion.** The pre-registered analysis found no evidence that pretraining
contamination inflates the measured advantage of ECG foundation models. One post-hoc
result on a single dataset points the other way and is unexplained. A naive analysis
reported a confident effect that a random-weights placebo reproduced almost entirely. A
contamination measurement should not be interpreted without one.
