# Pretraining Contamination in ECG Foundation Models

**Target:** [TMLR](https://jmlr.org/tmlr/) — rolling submission, archival, no page limit.
**Deadline:** none. Submission is gated on the work in §6, not on a date.
**Plan v1 written:** 2026-08-26 (ML4H 2026 Findings, 4 pages, non-archival).
**Plan v2 written:** 2026-09-08, after the ML4H submission was abandoned.

---

## 0. Why this plan was rewritten

Plan v1 targeted ML4H 2026 Findings: four pages, non-archival, fifteen days. That
submission was abandoned on 2026-09-08, two days before its deadline. The work it
produced is complete and correct — a four-page body, zero unfilled markers, 481 passing
tests — and is preserved at tag `ml4h-2026-findings`.

Losing the deadline changes what the right paper is. The v1 paper reports a
**pre-registered null** on **one model** with a **held-out arm of size one**, in four
pages against a hard limit that pushed most of the method into an appendix. That is a
defensible Findings paper. It is not yet a defensible archival one, because the obvious
reviewer question — *how would you have detected an effect if there were one?* — has no
good answer when the held-out arm contains a single dataset.

TMLR is the right home for the paper this can become, and the reason is specific rather
than a matter of prestige. TMLR's acceptance criteria are *"are the claims made in the
submission supported by accurate, convincing and clear evidence"* and *"would some
individuals in TMLR's audience be interested"* — explicitly **not** novelty or
significance. A rigorously-controlled null is a first-class TMLR outcome and a hard sell
almost everywhere else. It is archival with a DOI, it has no page limit (so the method
returns to the body), and it is rolling (so the work sets the schedule).

The cost of that fit is that TMLR will hold the null to a standard of *power*, not just
correctness. §5 is what buys that.

---

## 1. The claim

> The 2026 wave of ECG foundation-model benchmarks evaluates models on datasets those
> models were pretrained on. We map the overlap from primary sources, measure how much
> of the reported advantage over a supervised baseline survives on genuinely held-out
> data, and show that the measurement is uninterpretable without a random-initialised
> placebo — which reproduces 97% of the effect the naive estimand reports.

Three contributions, in the order they should be read:

- **C1 (the map).** A verifiable audit of which public ECG datasets sit inside which
  foundation model's pretraining corpus. Every corpus is disclosed; the overlap is
  hidden by *pooled naming*, not by silence.
- **C2 (the measurement).** A pre-registered estimand for what the overlap costs,
  reported across models, held-out corpora, label budgets, and adaptation regimes.
- **C3 (the method, and the real contribution).** The random-init placebo. Without it
  this same pipeline reports Δ = +0.0737 with a CI excluding zero, and that number is an
  artifact of comparator collapse. **The placebo, not the estimand, is the load-bearing
  part of a contamination measurement.** C3 is what generalises past ECG.

## 2. Status as of 2026-09-08

Complete, verified, and in the repository:

| | Result |
|---|---|
| E1 contamination map | 5 models × 8 datasets, every cell read from a primary source. Non-disclosure rate **zero** |
| E2 primary estimand | Δ = **+0.0066** [+0.0010, +0.0129] under `xresnet1d101`/strong |
| E4 matched placebo | Δ_placebo = **+0.0056** [−0.0015, +0.0128]; difference **+0.0010** |
| E2 under the weak comparator | Δ = **+0.0737** [+0.0681, +0.0799] — an artifact; the placebo reproduces **97%** of it |
| E3 identity probes | Diagnosis decodes *better* than dataset identity (0.9747 vs 0.9361 for ECG-FM) — a **failed** replication of the EEG result, reported as such |
| E5 equal label budgets | 100/300/1000 patients/dataset; Δ − Δ_placebo flat at −0.091, −0.088, −0.081, never positive |
| Engineering | 481 tests; paper builds clean; retraction guard (`tests/test_retracted_claims.py`) |

**The pre-registered null held, and it held under stress.** What it does not yet have is
power: one model, one held-out dataset, one adaptation regime.

## 3. Established facts

Every row verified against a primary source. Corrected rows are marked; the errors are
kept visible rather than quietly overwritten.

| Fact | Source |
|---|---|
| ECG-FM pretrains on 1,405,625 samples from **PhysioNet 2021 v1.0.3 + MIMIC-IV-ECG v1.0** | [ECG-FM, JAMIA Open 8(5):ooaf122](https://doi.org/10.1093/jamiaopen/ooaf122) |
| PhysioNet 2021 v1.0.3 pools **eight** databases; ECG-FM excludes PTB and St Petersburg INCART for sampling rate, leaving six | [Challenge 2021 v1.0.3](https://doi.org/10.13026/34va-7q14); `data/dx_mapping_scored.csv` |
| ECG-FM evaluates on MIMIC-IV-ECG — **inside its own pretraining set** — split by patient only | ECG-FM paper |
| ECG-FM deliberately held out UHN-ECG, and says so | ECG-FM paper |
| HuBERT-ECG states its corpus outright; checkpoint is `Edoardo-Coppola/hubert-ecg-base` | [medRxiv 2024.11.14.24317328 v4](https://doi.org/10.1101/2024.11.14.24317328) |
| ST-MEM pretrains on Chapman + Ningbo + CODE-15 (188,480 ECGs); PTB-XL and CPSC2018 are **evaluation only** | [ST-MEM, ICLR 2024](https://arxiv.org/abs/2402.09450) |
| ST-MEM input contract: **250 Hz, 2250 samples (9 s), 12-lead, patch 75**; highpass 0.67, lowpass 40, standardize; eval over 3 crops | [`configs/{pretrain,downstream}/st_mem.yaml`](https://github.com/bakqui/ST-MEM) |
| MERL pretrains on MIMIC-IV-ECG waveform–report pairs and nothing else | [MERL, ICML 2024](https://arxiv.org/abs/2403.06659) |
| ECGFounder pretrains on the private Harvard-Emory database (10,771,552 recordings) | [arXiv 2410.04133](https://arxiv.org/abs/2410.04133) |
| CODE-15%: 345,779 exams / 233,770 patients, TNMG Brazil, 400 Hz, CC BY 4.0 | [Zenodo 4916206](https://doi.org/10.5281/zenodo.4916206) |
| EEG precedent: identity decodes at 1.000; matched clinical task **0.527 (LaBraM) to 0.568 (REVE)** against 0.734 for a classical comparator | [Zare 2026, arXiv 2607.24519 v3](https://arxiv.org/abs/2607.24519) |

**Corrections carried from v1.**
<!-- retracted-ok(5): the next five lines name the retracted claims on purpose; deleting them would hide the corrections rather than make them -->
v1 asserted PhysioNet 2021 pools *nine* databases totalling *131,149* recordings (v1.0.2
proceedings figure, never verified against the v1.0.3 tree we staged), gave HuBERT-ECG's
checkpoint as `Edoardo-BS/...` (a 307 redirect that was never loaded), and quoted the EEG
clinical figure as *0.528* (which appears nowhere in that paper). Each is now guarded by
`tests/test_retracted_claims.py`.

## 4. Research questions

- **RQ1.** For each (model, benchmark) pair in the recent ECG-FM benchmarking literature,
  is the benchmark inside the model's stated pretraining corpus? *(Answered: C1.)*
- **RQ2.** Does the advantage over a supervised baseline shrink on held-out datasets
  relative to in-corpus ones — **beyond what a random-initialised encoder shows**?
  *(Answered for ECG-FM: no. §5 asks it with power.)*
- **RQ3.** Do frozen embeddings linearly encode dataset identity more strongly than the
  clinical label? *(Answered: no, for both encoders. A failed replication, reported.)*
- **RQ4 (new).** Does the null survive when the held-out arm contains more than one
  dataset, when a second model is measured, and when the model is **fine-tuned** rather
  than probed — which is how the benchmarks under audit actually use these models?

RQ4 is the archival paper's centre of gravity. RQ1–RQ3 are done.

## 5. Experiments still to run

Ordered by (value to the null's credibility) ÷ (cost). Each carries its own
pre-registration, written and committed **before** the run — see §6.

### E6 — ST-MEM: a second model with a two-dataset held-out arm *(H100; ~2 days)*

The highest-leverage experiment in this plan, and it needs **no new data**.
`src/ecgcontam/corpora.py` already records ST-MEM as pretrained on Chapman + Ningbo (+
CODE-15) and **verified absent** from CPSC-Extra and Georgia. Both are staged.

So ST-MEM has a fully-formed estimand today: in-corpus = {Chapman, Ningbo}, **held-out =
{CPSC-Extra, Georgia}** — an arm of size two, which is what the bootstrap needs to
capture between-dataset variability at all. It simultaneously answers *"one model"* and
*"one held-out dataset"*, the two objections a reviewer reaches for first.

Work: vendor the ST-MEM encoder (`st_mem_vit_base`), fetch `encoder.pth` (Google Drive —
manual, one-time), add a `ModelSpec` with the §3 contract, extract embeddings, run probes
+ matched placebo. The existing `ModelSpec` already carries `native_fs`/`seconds`/
`forward_kwarg(s)` generically, so no pipeline special-casing is required.

*Risk:* the checkpoint is Google-Drive-hosted and may need interactive confirmation. If it
cannot be fetched, E6 is dropped and said so — not substituted with a guess.

### E7 — SPH as ECG-FM's second held-out corpus *(H100; ~1 day)*

**PTB and INCART are DROPPED.** The gate ran against `data/dx_mapping_scored.csv`, which is
the authority and is already in the repository, and both fail it decisively:

| | 1dAVb | RBBB | LBBB | SB | AF | ST | scorable |
|---|---|---|---|---|---|---|---|
| PTB | 0 | 0 | 0 | 0 | 15 | 1 | **2/6** |
| St Petersburg INCART | 0 | 2 | 0 | 0 | 2 | 11 | **3/6** |

16 and 15 positives respectively, across all six classes combined. AUROC on one or two
positives is noise, and the like-for-like rule would collapse the estimand to a two-class
intersection. The v2 claim that E7 takes the held-out arm from one dataset to three was
wrong; two minutes of local CSV reading replaced staging two datasets and a GPU run.

**SPH replaces them, and is better.** Shandong Provincial Hospital (Liu et al., *Sci Data*
9:272, 2022): 25,770 records, 24,666 patients, **all six classes scorable** (LBBB weakest at
84 positives, SB strongest at 2,711), 500 Hz, 10--60 s. Already staged at
`$ECGCONTAM_DATA/sph`.

Its `ecg_fm` = NEITHER cell is the **strongest absence claim in the map**: every other N cell
is verified at dataset-name scope, this one at RECORD scope, against the authors' own
pretraining split manifests (`bowang-lab/ecg-fm` @ `9f926f19`) which enumerate all 86,029
PhysioNet and 787,677 MIMIC records behind the exact checkpoint we load. Overlap is also
temporally impossible: SPH was acquired 2019-08..2020-08, after the Challenge sources froze.

It is a *different kind* of second held-out corpus from CODE-15% --- Chinese hospital rather
than Brazilian telehealth --- so a held-out drop appearing on both is much harder to
attribute to distributional distance. That is the distribution-shift limitation, attacked
directly.

**POST-HOC, and it stays that way.** SPH was selected after the pre-registered primary
estimand was observed. It is absent from `run_probes.py`'s and `run_controls.py`'s pinned
dataset lists and enters only `scripts/run_sph_replication.py`; `tests/test_sph.py` pins that
boundary. §6's rules apply in full: reported as a confirmatory extension, never promoted to
headline.

### E8 — Fine-tuning arm *(H100; ~4 days, the expensive one)*

The deepest open objection. We probe; the benchmarks under audit mostly **fine-tune**. A
contamination effect could live in the fine-tuning regime and be invisible to a frozen
probe, which would mean the estimand answers a question adjacent to the one the field
asks. Reality Check reports both regimes, so the comparison is legible to reviewers.

Run the primary estimand a second time with the encoder fine-tuned end-to-end, same
partition, same placebo (a fine-tuned random-init encoder is still a valid control), same
bootstrap. This is the arm that lets the paper claim the null is about *pretraining
contamination* rather than about *linear probes*.

### E9 — Recipe-only comparator *(H100; ~half a day)*

The strong comparator changes architecture **and** recipe together, and the paper admits
it. One run of `SmallResNet1d` under the strong recipe separates them. Cheap, and it
directly supports C3: it says *which half* of the comparator killed the +0.0737.

### E10 — Near-duplicate detection inside PhysioNet 2021 *(CPU, `preempt`; ~2 days)*

The map is at dataset granularity. Record-level near-duplication — the same patient or
tracing redistributed across pooled sources — is unmeasured, and would upgrade C1 from
*documented* overlap to *measured* overlap. CPU-heavy, resumable, checkpointed.

### E11 — Matched-shift control *(no new compute)*

Strengthens the distribution-shift limitation. Current evidence is 6 cross-arm pairs
against 15 within-arm. Reuse the existing identity embeddings to find in-corpus pairs
whose distributional distance matches the in-corpus↔CODE-15% distance, and show the
advantage gap does not appear there. Analysis-only.

## 6. Pre-registration

**v1 commitments, honoured, unchanged:** Δ is the single primary estimand; every other
comparison is descriptive with no p-values; the partition is fixed by the map before
probes run; all splits patient-disjoint; bootstrap at the patient level, b = 2,000; an
interval covering zero is reported as the finding and never re-cut.

**Amendments for v2, and the honesty problem they create.** E6–E11 are being specified
*after* v1's results were seen. That is not a pre-registration in the strict sense and the
paper must not pretend otherwise. The rules:

1. Each new arm gets its estimand, its placebo, and its exclusion rules written into this
   file **and committed** before the run that produces its numbers. Git history is the
   evidence, which is why they go here and not in a notebook.
2. The paper reports **v1's estimand as pre-registered** and **E6–E11 as confirmatory
   extensions specified after v1**, in those words. A reader must be able to tell which
   is which without asking.
3. No new arm may replace the primary estimand. If E6 or E8 contradicts v1, the paper
   reports the contradiction — it does not promote the new arm to headline.
4. Every real arm ships with a matched placebo at identical settings. A real arm read
   without its own control is the exact error C3 exists to name.

**Pre-committed for E6:** ST-MEM's estimand is in-corpus {chapman, ningbo} minus held-out
{cpsc_extra, georgia}, over the classes scorable in all four. If ST-MEM's embeddings fail
the permutation control, no ST-MEM number is reported.

**Pre-committed for E8:** the fine-tuned arm's comparator is the same `xresnet1d101`/
strong recipe at the same budget. If fine-tuning changes the estimand's sign relative to
the probe arm, that is the finding and it leads.

### Amendment A1 — the fine-tuning recipe, after E8's first run diverged

*Committed 2026-09-28, before the amended run. E8's original artifacts
(`results/e8/finetune.json`, `finetune_placebo.json`) already exist and are not touched by
this amendment.*

**What the original recipe produced.** Δ = +0.3346 [+0.3268, +0.3425] with a placebo of
+0.4124 [+0.4040, +0.4207]. The estimand is entirely one cell: CODE-15%'s advantage is
−0.3517 because the fine-tuned encoder returns macro-AUROC 0.6388 there against the
comparator's 0.9905, uniformly across all six classes. This is the +0.0737 with the arms
swapped — a single dataset's failure carried the whole number, and this time there was no
mean over six in-corpus datasets to dilute it.

**Why, measured not guessed** (`results/diagnostics/finetune_collapse*.json`, one fold per
dataset, instrumented through the real training loop): training loss falls for two or three
epochs and then explodes and flatlines. CODE-15% goes 0.369 → 1.479 in both arms; Ningbo
goes 0.360 → 0.917 in the placebo. Onset is epoch 3 of 10 in all three divergent runs,
which is exactly `OneCycleLR`'s default `pct_start=0.3` peak. CPSC (1,720 steps) and
Chapman (2,570) descend cleanly; Ningbo (8,730) diverges only from random init; CODE-15%
(30,000) diverges from both. The defect scales with schedule length, not with anything
about the data.

**A1, in full:** gradient clipping at total norm **1.0**, applied after `backward` and
before `step`. Every other value — epochs 10, batch 32, head LR 1e-3, encoder LR divisor
10, 5 folds, seed 0 — is unchanged, and the comparator is unchanged.

**A step cap was considered and rejected.** It would also stop the divergence, but the
comparator is not step-capped (`xresnet1d101` trains ~19,200 steps on CODE-15%), so capping
only the FM arm would bias the advantage against it on precisely the largest datasets —
the same artifact direction this experiment exists to remove.

**The gate, pre-committed before the run.** One fold of CODE-15% under A1, both arms, must
show **no divergence**, by two criteria that are code (`gate_a1` in
`scripts/diag_finetune_collapse.py`) and not a judgement:

1. **No blow-up:** no epoch's mean loss exceeds **1.25 ×** the minimum of all epochs
   *preceding it* — the running minimum, not the global one.
2. **Settled:** the final epoch is within **1.10 ×** the run's minimum.

*The first criterion was initially written against the global minimum and was wrong: for a
healthy run the global minimum is the last epoch, so every earlier epoch reads as a
blow-up, and CPSC's known-healthy curve failed its own gate. Corrected before any amended
run was submitted, and validated against all eight unamended curves — the five healthy ones
pass, the three divergent ones fail, and the margin is wide (healthy runs rise at most
1.07 ×, divergent ones at least 2.54 ×), so 1.25 is not a threshold tuned to a knife-edge.*

The gate is on *training stability only*. It is deliberately **not** a gate on AUROC or on
the estimand's value, because a recipe that trains stably and still scores below the probe
arm is a legitimate result, and a gate that demanded a good answer would be a filter for
the answer we want.

**Escalation, also pre-committed.** If A1 fails the gate: **A2** lowers the peak learning
rates (head 5e-4, encoder LR divisor 20) with clipping retained, and faces the same gate.
If A2 fails, **no amended arm is reported at all** — E8 stands as the original artifact plus
the documented divergence, and the paper says the fine-tuning regime could not be measured
with a recipe this project was willing to defend.

### A1's gate result — FAILED, 2026-09-28

Recorded here because a pre-registration that only records its successes is a marketing
document. Job `2008549`, one fold, both arms, clipping at 1.0:

| | rise ratio (gate: ≤ 1.25) | final / min (≤ 1.10) | verdict |
|---|---|---|---|
| Ningbo, real | 1.07 @ epoch 3 | 1.00 | pass |
| Ningbo, placebo | 0.92 @ epoch 5 | 1.00 | **pass** — was diverging, 0.360 → 0.873 |
| CODE-15%, real | **2.63** @ epoch 3 | 2.44 | fail |
| CODE-15%, placebo | **2.40** @ epoch 5 | 2.38 | fail |

Clipping rescued Ningbo's 8,730-step schedule completely — its placebo now settles at
0.0654 — and did not rescue CODE-15%'s 30,000. Unclipped, code15's rise ratios were 4.01
and 2.54; clipped they are 2.63 and 2.40, so **clipping bounded the blow-up without
preventing it**, which is consistent with a peak that is simply too high for a schedule
this long rather than with an occasional exploding batch.

The evaluator exited non-zero and all eight amended fleet jobs ended as
`DependencyNeverSatisfied`. **Nothing trained at scale under a recipe that fails its own
gate**, which is what the gate was for; ~14 GPU-hours were not spent.

### Amendment A2 — the peak itself, after A1 bounded the blow-up but did not stop it

*Committed 2026-09-28, before the A2 gate run. A1's artifacts are the gate result above; it
produced no estimand, so there is nothing of A1's to preserve beyond that record.*

**A2, in full:** head LR **5e-4** (from 1e-3), encoder LR divisor **20** (from 10), so the
encoder's peak goes 1e-4 → **2.5e-5**. Clipping at 1.0 is **retained** — it demonstrably
fixed Ningbo and the gate is not a place to remove a working control. Epochs 10, batch 32,
5 folds, seed 0 and the comparator are all unchanged.

*A correction to this document, made before the A2 run and not after it:* the escalation
above originally read "halves the peak learning rates (head 5e-4, encoder LR divisor 20)".
Those clauses disagree — head 1e-3 → 5e-4 is a halving, but encoder 1e-4 → 2.5e-5 is a
quartering. The numbers are the specification and the prose was the loose part, so the word
"halves" is gone and the parameters stand as written. Recorded rather than silently fixed,
because "pick the reading you prefer once you have seen the gate fail" is the exact freedom
a pre-registration is supposed to remove.

**A2 faces the identical gate**, on CODE-15%, both arms, by the same two coded criteria. If
A2 fails, no amended arm is reported, per the escalation rule above — there is no A3.

### A2's gate result — PASSED, 2026-09-29

Job `2009808`, one fold, both arms, A2's recipe:

| | rise ratio (≤ 1.25) | final / min (≤ 1.10) | min → final | verdict |
|---|---|---|---|---|
| Ningbo, real | 0.94 | 1.00 | 0.0112 → 0.0112 | pass |
| Ningbo, placebo | 0.91 | 1.00 | 0.0316 → 0.0316 | pass |
| CODE-15%, real | 0.96 | 1.00 | 0.1160 → 0.1160 | **pass** — was 0.5582 → 1.3642 |
| CODE-15%, placebo | 0.86 | 1.00 | 0.1189 → 0.1189 | **pass** — was 0.5727 → 1.3627 |

Every run descends monotonically and ends *at* its minimum. Lowering the peak fixed what
clipping alone could only bound, which is what the A1 result predicted it would.

The amended fleet was cleared and ran: jobs `2009810`–`2009817`, then assembly `2009818`
writing `results/e8/finetune_a2.json` and `finetune_a2_placebo.json`.

**What the gate does not license.** It says the recipe trains. It says nothing about AUROC or
about Δ, deliberately, and no reading of A2's estimand may cite the gate as support for it.
The amended arm remains post-hoc and is reported alongside the original — whose divergence is
part of E8's finding, not a defect that the amendment erases.

*One recording error, for the record: the evaluator's pass message printed "trains stably
under A1" for this A2 run, because the amendment name was hardcoded while the artifact stem
was parameterised. The verdict and every number above are A2's — the run read `a2_gate.json`
— and the string is now derived from the stem. Noted rather than quietly fixed, because the
log it appears in is evidence.*

### A2's estimand, and the two things that must happen before it is read

*Committed 2026-09-29, before E13 and E14 run.*

A2's amended arm reports **Δ = +0.0059 [+0.0003, +0.0116]** against a placebo of **−0.0083
[−0.0143, −0.0020]**, a difference of **+0.0142**. Nothing collapsed: CODE-15%'s fine-tuned
macro-AUROC is 0.9837 against the comparator's 0.9905, where the pre-committed recipe gave
0.6388. The real arm is also strikingly close to the probe arm's +0.0066 — it is the
*placebo* that moved, from +0.0056 to −0.0083.

**+0.0142 is 14× the probe arm's +0.0010, and it must not be reported as a contamination
effect on that basis.** Two objections come first, and each gets an arm.

**E13 — the fine-tuned arm's own tolerance.** ±0.0011 was measured on the *comparator* under
the *probe* pipeline. The fine-tuned arm is five folds of end-to-end training of an
85M-parameter encoder, and its nondeterminism is unmeasured. Citing +0.0142 against ±0.0011
would repeat `884a2d0` — "the tolerance was measured on the wrong comparator" — so it is
measured: three refits at identical settings and identical seed, one fold, of CODE-15% and
CPSC-Extra. **The divisor differs by arm and that is the whole point:** a move in an
in-corpus dataset moves Δ by spread/6, but the held-out arm is CODE-15% *alone*, so a move
there moves Δ by the entire spread. The implied tolerance is the larger of the two. One fold
is used because five is ~12 GPU-hours; pooling five independently trained models should
*reduce* spread, so a one-fold figure is expected to be an upper bound — an expectation about
variance, not a proof, and cited that way.

*Pre-committed reading:* if +0.0142 does not exceed the measured tolerance, it is reported as
within nondeterminism and **no contamination claim is made from it**. If it does exceed it,
that licenses only the statement that the difference is larger than noise — not that its
cause is contamination, which is E14's question.

**E14 — the size confound, at equal budgets.** The per-dataset differences track dataset
**size**, not corpus membership: Spearman ρ = **−0.786** (p = 0.036), and **60% of the whole
+0.0142 comes from CPSC-Extra alone** (3,453 records, difference +0.0515). Excluding it, the
in-corpus mean difference falls from +0.0135 to +0.0059 and ρ is still −0.66. The mechanism
needs no contamination: pretraining helps most where labels are scarcest, random-init
fine-tuning of an 85M encoder on 3,453 records fails badly (−0.0368), and Δ's in-corpus arm
holds the small datasets while its held-out arm is the largest by 35×. **Δ is confounding
"in-corpus vs held-out" with "small vs large"** — the confound the absolute-budget rule
exists to prevent, reappearing at full labels because the datasets differ in size by 35×.

So the estimand is recomputed at equal absolute budgets of **100, 300 and 1,000 patients**,
the same three E2's probe sweep used, each with its matched placebo. The comparator is
unchanged (`xresnet1d101`/strong/batch 128/`--min-steps 1000`), which is both the
pre-committed comparator and exactly what E2's sweep ran, so its predictions come from cache
rather than being retrained.

*The FM arm needs its own step floor, and it is not the comparator's 1,000.* At 100 patients
and batch 32 a fixed 10 epochs is ~40 optimiser steps, which would starve the FM arm and
manufacture a comparator advantage — the +0.0737 artifact pointing the other way.
`FT_MIN_STEPS = 870` is derived by the same rule `baseline.py`'s 1,000 was: the step count of
the smallest full-label arm under *this* recipe (CPSC-Extra, 87 steps/epoch × 10). Borrowing
the comparator's 1,000 would be borrowing a number from a model trained at batch 128 for 30
epochs. The floor raises epochs, so it pushes away from A2's divergence, not toward it: 870
steps is an eighth of the 8,730 the unamended recipe survived.

*Pre-committed reading, written before the numbers exist:* if the real-minus-placebo
difference **collapses toward the probe arm's ~+0.001** at equal budgets, the +0.0142 was a
dataset-size effect and the fine-tuning regime carries no contamination signal. If it
**persists at ~+0.014 across all three budgets**, size does not explain it and the
regime-dependence finding stands — which `PLAN.md` §10 already calls a result rather than a
failure. The evidence is the **trend across three budgets**, never a single budget, and a
non-monotone result is reported as non-monotone rather than resolved by picking a point.

Neither arm may promote itself to headline: the primary estimand remains v1's pre-registered
probe-arm null, and both of these are confirmatory extensions specified after it.

**Reporting rules, unchanged from the four above and binding here.** The amended arm carries
its own matched placebo at identical settings. It is reported **as post-hoc**, alongside the
original run and never in place of it; the original's failure is part of the finding, since a
pre-registered recipe diverging on the largest corpus is itself evidence about fine-tuning
benchmarks. The amended arm may not become the headline, and if A1's estimand contradicts
the probe arm's null, the contradiction is reported rather than resolved in the amendment's
favour.

## 7. Paper shape (TMLR — no page limit)

The four-page ML4H body was 38% shorter than the material warranted; the cut is recorded
in commit `9330f05` and reverses cleanly.

| | |
|---|---|
| §1 Intro | The benchmark wave and the question it skipped |
| §2 The map | Table 1, the pooling mechanism, per-cell sourcing **back in the body** |
| §3 Method | Probes, comparators, the placebo, controls — **restored from the appendix** |
| §4 Results | Primary estimand, the comparator artifact, budgets, ST-MEM, fine-tuning |
| §5 The placebo as method | C3 promoted to its own section. This is what generalises |
| §6 Limitations | All of them, at full length |
| §7 What to do | The reporting standard |

Figures return to the body: `gaps.pdf`, `label_budget.pdf`, `ceiling.pdf`, `identity`.

## 8. Milestones

No dates — TMLR is rolling. Gates, in order:

| Gate | Meaning |
|---|---|
| **G1a** ST-MEM encoder loads and embeds | **passed 2026-09-08** — 85.2M params, (4,12,2250)->(4,768), deterministic, placebo seeded and distinct |
| **G1b** ST-MEM passes the permutation control | E6 is real; if it fails, E6 is dropped and said so |
| **G2** E6 + E7 land with matched placebos | The held-out arm is ≥ 2 datasets for ≥ 2 models. **This is the minimum bar for submission** |
| **G3** E9 lands | The comparator claim is de-confounded |
| **G4** E8 lands | The null covers the regime the field actually uses |
| **G5** Paper restructured, all figures in body, appendix trimmed to true supplement | Draft complete |
| **G6** arXiv preprint | Priority established — do this at G2, not G5 |

**G2 is the submission bar.** G3–G4 strengthen it; G1 may remove E6 entirely. Submitting
at G2 with E8 named as future work is acceptable; submitting before G2 is not, because
the null would have no more power than the version already abandoned.

## 9. Compute

Unchanged envelope, unchanged rules — see `CLAUDE.md`, which is binding.

- **Embeddings + baselines + fine-tuning:** `h100` QOS, `node=1` cap, 5-day wall. E8 is
  the only arm that approaches the wall; check its projected time against
  `label_budget_sweep.sh`'s lesson — that sweep was priced at 5× under because only the
  *training* set shrinks while inference and bootstraps do not.
- **Probes, PCA, bootstrap:** `interactive`, ≤ 24 cores (32 parks as `QOSMaxCpuPerUserLimit`).
- **E10 near-duplicate scan:** `preempt`, checkpointed and resumable.
- **Stage to `/scratch`, never `$HOME`.**
- **Every arm writes a small status file** so monitoring is one `cat`, not a `grep` across
  growing logs.

## 10. Risks

| Risk | Mitigation |
|---|---|
| ST-MEM checkpoint unfetchable (Google Drive) | G1 is a gate, checked first. Drop E6 and say so rather than substitute |
| PTB/INCART too small or too few scorable classes | E7's gate runs before staging. A small arm is reported as small |
| E8 shows contamination where the probe arm showed none | **This is a result, not a failure.** It would mean the estimand is regime-dependent, which is publishable and is why E8 is run |
| Reviewers read the null as uninformative | Power is the answer: ≥2 models, ≥2 held-out datasets, 4 label budgets, 2 regimes. That is what G2–G4 buy |
| Post-hoc specification of E6–E11 read as p-hacking | §6's rules, and git history as the evidence. Report v1 as pre-registered and v2 as confirmatory, explicitly |
| Scooped during a rolling review | G6: preprint at G2, not at submission |
| Reviewers read it as an attack on ECG-FM | It is not. ECG-FM disclosed its corpus and held out UHN. Say so in §1, as v1 did |

## 11. Out of scope

- Pretraining any model from scratch.
- Proposing a new architecture or a decontaminated foundation model.
- A new benchmark suite.
- Anything requiring URMC or institutional data.
- Any claim about a model whose pretraining corpus we could not verify from its paper.
- **MERL and ECGFounder estimands.** MERL's only in-corpus dataset is MIMIC-IV-ECG (90 GB,
  never downloaded); ECGFounder has no in-corpus column at all. Both stay in the map as
  Table 1 rows; neither gets an estimand. Named here so it does not creep in.

## 12. Logistics

- **TMLR:** submit via OpenReview. No anonymity requirement conflict with arXiv — TMLR
  is single-blind for the author and permits preprints, so G6 costs nothing.
- **Action editor** is assigned; expect a first decision in ~2 months of rolling review.
- The ML4H four-page version is preserved at tag `ml4h-2026-findings`. It is not deleted;
  it is the record of what was submittable on 2026-09-08.
- **Reciprocal reviewing** no longer applies (that was an ML4H requirement).
