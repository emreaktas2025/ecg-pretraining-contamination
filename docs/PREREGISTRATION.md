# Pre-registration record

This is section 6 of the project plan, copied without edits from `PLAN.md` at tag `research-record`.
The one commit hash it cites was updated when the history was cleaned for publication
(see the note at the top of `RETRACTIONS.md`); nothing else differs.
It records what was committed to before each experiment ran, and what happened when a commitment failed.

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
would repeat `4754756` — "the tolerance was measured on the wrong comparator" — so it is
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

