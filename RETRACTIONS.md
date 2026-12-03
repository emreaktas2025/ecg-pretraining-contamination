# Retractions (draft)

Copied from `tests/test_retracted_claims.py` at tag `research-record` before that file was deleted.

## 1

- **Claimed:** the placebo self-check is identical to the real arm by construction, so its output is the licence for reading the placebo
- **Wrong because:** It is not an identity and the two committed artifacts disagree: probes.json's gap is 0.07374205408489719 and placebo_selfcheck.json's is 0.07403278289526517. Six of seven datasets and both probe arms are bit-identical -- the whole 2.9e-04 is chapman's supervised comparator, which is NOT deterministic. Over three passes in one process (job 1887291) chapman's macro-AUROC came back 0.965889 / 0.959279 / 0.963701 while ptbxl returned the same number three times, cuDNN having chosen a nondeterministic convolution kernel for one shape and not the other. The check is now a derived tolerance of 0.0011016 ENFORCED by run_placebo.py --self-check-against, rather than a sentence asserting something that was never true.
- **Retracted in:** HEAD

## 2

- **Claimed:** that the real-minus-placebo difference staying flat across four comparators is an empirical robustness result, and a stronger statement than 'no effect survives a sound comparator'
- **Wrong because:** It is an ALGEBRAIC IDENTITY, not a finding. advantage = probe - comparator, and a real arm and its placebo share the comparator EXACTLY -- that is what makes it a control. So in gap_real - gap_placebo every comparator term cancels and only the two probe arms survive, and the probe is a logistic regression on frozen embeddings that no comparator setting reaches. Verified on the SPH arms, where the two comparators give 0.037600189786 and 0.037600189786 -- identical to sixteen significant figures, with identical per-dataset probe differences. The small wobble in the primary estimand's four values (+0.0022, +0.0027, +0.0034, +0.0010) is not comparator sensitivity either: it is like_for_like_advantage restricting to the class intersection scorable by BOTH arms, so a comparator that can score a different class set shifts which classes the mean runs over. Presenting an identity as a replication is the exact practice this paper is about. The comparator-invariance is still worth stating -- as a DERIVED property of the placebo-corrected estimator, which is a better argument than four accidental agreements -- but never as evidence gathered across comparators.
- **Retracted in:** HEAD

## 3

- **Claimed:** the EEG comparator's matched clinical task decoded at 0.528
- **Wrong because:** That figure appears nowhere in Zare (2026). The verified numbers are 0.527 (LaBraM) to 0.568 (REVE) against 0.734 for a classical comparator, and the model must be named. refs.bib has carried an explicit DO NOT QUOTE note on 0.528 since 2026-08-29.
- **Retracted in:** 9330f05

## 4

- **Claimed:** HuBERT-ECG's checkpoint is Edoardo-BS/hubert-ecg-base
- **Wrong because:** That id 307-redirects and was never loaded. The checkpoint this project actually probes is Edoardo-Coppola/hubert-ecg-base, which is what models/registry.py passes to from_pretrained. Reporting a checkpoint nobody loaded makes the run unreproducible.
- **Retracted in:** refs.bib note, 2026-08-29

## 5

- **Claimed:** half the cells in the contamination map are undisclosed
- **Wrong because:** Every one of the five mapped models states its pretraining corpus in a primary source. The non-disclosure rate is ZERO. The map marked HuBERT-ECG undisclosed because its preprint returns HTTP 403 to automated retrieval -- our error, not the authors'. In a paper about disclosure practice this is the worst possible claim to get wrong.
- **Retracted in:** 6da04ca

## 6

- **Claimed:** the contamination gap is +0.0581
- **Wrong because:** A superseded run on uncorrected Ningbo labels. The corrected original-comparator gap is +0.0737, and it is itself an artifact of comparator collapse rather than a finding: the random-init placebo reproduces 97% of it. The reportable result under a sound comparator is +0.0066 against a placebo of +0.0056.
- **Retracted in:** 370bec8

## 7

- **Claimed:** PhysioNet/CinC 2021 pools nine previously separate databases
- **Wrong because:** It pools EIGHT: CPSC, CPSC-Extra, StPetersburg, PTB, PTB-XL, Georgia, Chapman-Shaoxing, Ningbo. Measured from data/dx_mapping_scored.csv and the staged v1.0.3 tree, not quoted. 'Nine' also broke the paper's own arithmetic: nine minus the two ECG-FM excludes is seven, not the six we report.
- **Retracted in:** refs.bib note

## 8

- **Claimed:** PhysioNet 2021 totals 131,149 annotated recordings
- **Wrong because:** Taken from a CinC proceedings PDF for v1.0.2, not the v1.0.3 release this project staged, and that paper may tally databases differently from the training tree. Unverified against the primary source, so it is quoted nowhere.
- **Retracted in:** refs.bib note

## 9

- **Claimed:** a contamination map for the two ECG foundation models we can probe
- **Wrong because:** The map covers FIVE models: ECG-FM, HuBERT-ECG, ST-MEM, MERL and ECGFounder. Two is the number whose checkpoints load, which is a different claim and belongs in Methods, not in the contributions.
- **Retracted in:** 828ce57, and again in 7d0c127

## 10

- **Claimed:** a two-dataset held-out arm lets the patient-level bootstrap see between-dataset variability, so its interval is wider
- **Wrong because:** The bootstrap resamples patients WITHIN each dataset and never resamples the datasets themselves, so arm length buys no between-corpus variability at all. Averaging two dataset-level advantages is, if anything, LESS variable than taking one -- Var(mean) is (1/k^2) * sum(Var_i), which shrinks in k unless the added datasets are far noisier. ST-MEM's interval is wider because CPSC-Extra and Georgia are small and class-sparse, not because its arm is longer. The observation was right and the mechanism was invented; it mattered because it was offered as a partial cure for the study's most important limitation, and the limitation is in fact not addressed by arm length at any length.
- **Retracted in:** the commit adding this entry

## 11

- **Claimed:** the comparator's run-to-run nondeterminism IS cuDNN selecting a nondeterministic convolution kernel per tensor shape
- **Wrong because:** diagnose_determinism.py established THAT the comparator is bit-irreproducible on chapman and exact on ptbxl. It never varied cudnn.deterministic or use_deterministic_algorithms, so it tested nothing about the cause. The dataset-specific signature is consistent with the cuDNN hypothesis and does not discriminate it from any other source of nondeterminism. That script's own docstring called it a hypothesis and said the project does not report hypotheses as findings; the paper reported it as one. The +/-0.0011 tolerance is derived from the measured spread and does not depend on the explanation, so nothing numeric changed -- only the claim.
- **Retracted in:** the commit adding this entry

## 12

- **Claimed:** the residual variation in Delta - Delta_placebo across comparators is a class-intersection effect -- the advantage averages over classes scorable by both arms, and a different comparator scores a different class set
- **Wrong because:** Measured, and false. The classes scorable by both arms are IDENTICAL under the reference and strong comparators on every dataset, and the comparator term the difference of advantages leaves behind is exactly zero (results/diagnostics/cancellation_diag.json). The comparator's holdout is GroupShuffleSplit(random_state=seed), which does not depend on arch, recipe, epochs or batch size, so the class set could not have moved. The real cause is that the identity needs both arms scored against the same comparator FIT: recomputed from shared cached predictions the corrected advantages are identical to 8 d.p. across both comparators, while the separately-fitted committed artifacts deviate -- by exactly zero on five of six in-corpus datasets and by -0.0035 on Chapman, the one dataset whose comparator is not bit-reproducible. WHAT MAKES THIS THE WORST OF THE DAY'S FOUR: the paragraph said we had checked it. We had checked the SPH half, where the explanation holds, and asserted the primary half, where it does not.
- **Retracted in:** the commit adding this entry
