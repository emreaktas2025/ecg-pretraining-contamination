# DONE_STATE — ml4h-contamination

> **Done-state version:** 1 · **Last synchronized:** 2026-08-30
> **Plan of record:** `PLAN.md` · `docs/superpowers/plans/2026-08-26-ecg-pretraining-contamination.md`
> — both external, read-only.

<!-- done-state-sync
PLAN.md c75d1293b1085b4d
docs/superpowers/plans/2026-08-26-ecg-pretraining-contamination.md 64d5abca41ac4d45
-->

**Evidence tags.** `[observed]` = computed in this repository, source named. `[expected]` =
a target not yet measured. `[hypothesis]` = an open question. `[assumption]` = inferred while
writing this document; all listed at the end. No number here is untagged.

---

## 1. Project summary

A four-page ML4H 2026 **Findings** paper, plus the codebase that produces every number in it,
answering a question the 2026 wave of ECG foundation-model benchmarks skipped: **those models
are frequently evaluated on datasets they were pretrained on.**

Two findings, one paper:

- **F1 — the contamination map.** A verifiable audit of which public ECG datasets sit inside
  which foundation model's pretraining corpus, and therefore which published benchmark
  numbers are in-corpus rather than held-out. Non-disclosure is reported as a rate, because
  *"unstated" is a finding, not a gap.*
- **F2 — it matters.** Downstream performance split by in-corpus versus held-out, plus
  dataset-identity probes on frozen embeddings, showing the gap is not cosmetic.

F1 alone is a short paper; F1 + F2 is the paper. The audience is the clinical-ML community
that builds and consumes these benchmarks, and the concrete deliverable is a reporting
standard: state your pretraining corpora, and report in-corpus and held-out performance
separately.

**This is explicitly not an attack on any one model.** ECG-FM disclosed its corpus and held
out UHN; the finding is about downstream benchmark practice, and the paper says so in §1.

## 2. Problem and motivation

A foundation model's advantage over a supervised baseline is the headline number in every
benchmark paper. That number is only meaningful if the evaluation data was not in the
pretraining corpus. In ECG specifically, three things collide:

- The public dataset pool is small and heavily pooled. PhysioNet 2021 alone aggregates
  several of the datasets that later appear as independent benchmarks.
- Pretraining corpora are inconsistently documented. **Half the model/benchmark pairs
  examined leave the relationship unstated** `[observed]` (`results/e1/summary.json`,
  `unstated_rate` = 0.5).
- Nobody re-partitions the results. A single pooled AUROC hides whether the gain came from
  data the encoder had already seen.

Simpler responses fail. Asking authors to hold out one dataset does not help when the corpora
overlap in undocumented ways. Reporting a single average across benchmarks is precisely the
operation that hides the effect. And a model whose corpus cannot be verified cannot be
corrected for at all — which is why this project reports such models as `unstated` and
excludes them from the quantitative arm rather than guessing.

## 3. Final system architecture

```
  ┌─────────────────────────────────────────────────────────────┐
  │ E1  CONTAMINATION MAP        (no compute — the paper's spine)│
  │ read every model paper + benchmark paper                     │
  │ cell ∈ {pretrained-on, evaluated-on, both, neither, unstated}│
  │ corpora.py                            → results/e1/table1.md │
  └───────────────────────────┬─────────────────────────────────┘
                              │  fixes the in-corpus / held-out
                              │  partition BEFORE any probe runs
                              ▼
  ┌─────────────────────────────────────────────────────────────┐
  │ DATA          registry.py → ptbxl · cpsc · cpsc_extra ·      │
  │               chapman · ningbo · georgia   [in-corpus]       │
  │                            code15          [held-out]        │
  │ preprocess.py → resample to each model's native fs           │
  │ labels.py     → the six-class space: 1dAVb RBBB LBBB SB AF ST│
  └───────────────────────────┬─────────────────────────────────┘
                              ▼
  ┌─────────────────────────────────────────────────────────────┐
  │ ENCODERS (frozen)          embed.py, extract_embeddings.py   │
  │  ECG-FM      90.9M, wav2vec2.0, 500 Hz                       │
  │  HuBERT-ECG  base,            100 Hz                         │
  │  random-init same architectures, untrained     [control]     │
  └───────────────────────────┬─────────────────────────────────┘
                              ▼
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
  ┌───────────┐      ┌────────────────┐    ┌────────────────┐
  │ E2 PROBES │      │ E3 IDENTITY    │    │ E4 CONTROLS    │
  │ linear on │      │ PCA-50, then   │    │ random-init    │
  │ frozen emb│      │ probe dataset  │    │ label permute  │
  │ vs Small  │      │ PAIRS; compare │    │ patient-level  │
  │ ResNet1d  │      │ against the    │    │ aggregation    │
  │ baseline  │      │ diagnosis probe│    │                │
  │           │      │ on the SAME    │    │ non-negotiable │
  │           │      │ pipeline       │    │                │
  └─────┬─────┘      └───────┬────────┘    └───────┬────────┘
        │                    │                     │
        ▼                    ▼                     ▼
   Figure 1             Figure 2              appendix table
   the estimand:        AUROC(identity)       "controls pass, or
   mean advantage       vs AUROC(diagnosis)   the result is withdrawn"
   in-corpus MINUS
   mean advantage       ── all with patient-disjoint splits and
   held-out                patient-level bootstrap CIs, b=2000 ──
```

The load-bearing structural property is that **E1 fixes the partition before E2 runs**. Once
a dataset is assigned to the in-corpus or held-out column, it cannot move after results are
seen. Without that ordering the primary estimand would be unfalsifiable.

## 4. Technical inventory

| Layer | Choice | Why |
|---|---|---|
| Language | Python, `uv`-managed | |
| DL | `torch==2.2.2` (exact pin), `transformers<5` | checkpoint loading reproducibility |
| Encoders | ECG-FM (`wanglab/ecg-fm`), HuBERT-ECG base (`Edoardo-BS/hubert-ecg-base`) | the two whose checkpoints load and whose corpora are documented enough to try |
| Baseline | `SmallResNet1d` — deliberately ordinary, untuned | its job is to be plain and reproducible, not strong |
| Probes | scikit-learn linear probes, PCA-50 for E3 | ports the EEG protocol directly |
| Signals | `wfdb`, `h5py`, `numpy<2`, `scipy`, `pandas` | |
| Stats | `stats/bootstrap.py`, `stats/estimand.py` — patient-level bootstrap, b=2000 | |
| Figures | `matplotlib` → `results/figures/figure{1,2}.pdf` | |
| Cluster | CIRC SLURM: `h100` QOS for extraction, `interactive` for probes, `preempt` for near-duplicate detection | |
| Paper | LaTeX, ML4H 2026 template, anonymized, OpenReview | |

Nothing is pretrained here, no new architecture is proposed, and no new benchmark is built —
all three are named out of scope in `PLAN.md` §11 so they cannot creep in.

## 5. Repository and code organization

```
src/ecgcontam/
  corpora.py              the E1 map: model × dataset → relationship
  datasets/registry.py    one adapter per dataset (ptbxl_meta, code15, challenge)
  labels.py               the six-class harmonized space
  preprocess.py           resampling to each encoder's native fs
  models/embed.py         frozen forward passes
  models/baseline.py      SmallResNet1d
  models/registry.py      checkpoint resolution
  probes/linear.py        E2
  probes/identity.py      E3
  probes/controls.py      E4
  scoring.py, serialize.py
  stats/estimand.py       the pre-registered primary estimand
  stats/bootstrap.py      patient-level bootstrap
scripts/  build_map · extract_embeddings · run_probes · run_identity ·
          run_controls · run_placebo · make_figures · verify_* · diagnose_baseline
scripts/slurm/  embed.sbatch · stage_{code15,challenge2021}.sh · submit_*.sh
results/  e1/{summary.json,table1.md,table1.tex} · e2/probes.json ·
          e3/identity.json · e4/controls.json · figures/figure{1,2}.pdf
paper/    main.tex, refs.bib
tests/    ~10 modules incl. verifiers for staged data integrity
```

The `verify_*` scripts are a category of their own: staged data is checked for integrity
before it is used, because a silently truncated shard would produce a plausible wrong number.

## 6. Development and runtime environment

Development is local; every compute-bearing step runs on CIRC.

| Workload | Partition | Notes |
|---|---|---|
| Embedding extraction + baselines | `h100` QOS, `node=1`, 5-day wall | frozen forward passes over ~200k ECGs — hours, not days; run as an array |
| Probes, PCA, bootstrap | `interactive`, 24 cores / 128 GB / 12 h | the binding constraint, though probes are cheap |
| Near-duplicate detection (if E1 warrants) | `preempt`, uncapped, 2-day wall | CPU-heavy and resumable, so checkpoint it |

Two operational facts are recorded because both cost real time to discover: **requesting 32
cores on `interactive` parks the job as `QOSMaxCpuPerUserLimit` with no error message**, and
**all data stages to `/scratch`, never `$HOME`** — home is over soft quota on a 5-day clock
while scratch has ~985 GB free.

## 7. Data sources

| Dataset | Arm | Role |
|---|---|---|
| PTB-XL | in-corpus | |
| CPSC, CPSC-Extra | in-corpus | |
| Chapman, Ningbo, Georgia | in-corpus | pooled into PhysioNet 2021, which is the mechanism the map exposes |
| **CODE-15%** | **held-out** | the comparison arm the whole estimand rests on |
| MIMIC-IV-ECG | in-corpus for ECG-FM, possibly held-out for HuBERT-ECG | a second contrast at no extra cost if E1 confirms the asymmetry |

Labels are harmonized into a six-class space — `1dAVb`, `RBBB`, `LBBB`, `SB`, `AF`, `ST` —
because it is the largest space all datasets share. Where a dataset does not carry a class,
the cell is `null` rather than zero: CPSC has no `SB` or `ST` `[observed]`
(`results/e2/probes.json`).

**All splits are patient-disjoint, including inside probe cross-validation.** Records per
patient inflate any record-level split; MIMIC-IV-ECG's median is 2 with a long tail.

## 8. Pipeline

```
stage to /scratch → verify shard integrity → resample to native fs
  → frozen forward pass (h100, array over models)  → embeddings
  → E2 linear probes vs SmallResNet1d baseline, grouped by patient
  → E3 PCA-50 → identity probes over dataset pairs + diagnosis probe, same pipeline
  → E4 random-init / label-permutation / patient-level aggregation
  → patient-level bootstrap, b=2000
  → results/e*/ → make_figures.py → paper/main.tex
```

## 9. Core logic — the estimand

**Primary, pre-registered:**

```
gap = mean advantage over baseline on IN-CORPUS datasets
    − mean advantage over baseline on HELD-OUT datasets
```

Positive means contamination inflates reported gains. "Advantage" is the encoder's probe
AUROC minus the per-dataset supervised baseline's, macro-averaged over the six classes.

Three design choices make it a real test:

- **The partition is frozen by E1 before E2 runs.** No dataset moves columns after results
  are seen.
- **The baseline is deliberately ordinary.** `SmallResNet1d`, untuned. Because the estimand
  is a *difference of advantages*, a uniformly weaker baseline largely cancels between the
  arms — but the paper reports it per dataset anyway, so readers can compare against
  published numbers.
- **A null result is pre-committed.** If the gap's CI covers zero, that is the finding and
  the paper leads with E1 + E3. It does not get re-cut into a different estimand.

E3 asks the complementary question: if dataset identity is linearly decodable from frozen
embeddings at roughly the accuracy the *diagnosis* is, the encoder has learned which corpus a
recording came from — which is what makes an in-corpus evaluation flattering.

## 10. Experiment and configuration management

Each experiment writes one self-describing JSON under `results/e*/`, with the bootstrap
configuration recorded alongside the point estimate (`b`, `valid_replicates`, `level`,
`covers_zero`). Figures regenerate from those files via `make_figures.py`; the paper cites
the files, not transcribed numbers. SLURM entrypoints are committed per workload. Amendments
to the plan are recorded inline with a date and a reason — the baseline change on 2026-08-29
(R27) is in `PLAN.md` §5 rather than silently applied.

## 11. Evaluation and validation

Validation is the negative controls, and the plan states the stakes plainly: *"Controls pass,
or the result is withdrawn."*

| Control | Question | Pass condition |
|---|---|---|
| **Random-init encoder** | is pretraining what is being measured? | pretrained must beat same-architecture untrained weights |
| **Label permutation** | is the probe learning anything real? | must collapse to chance |
| **Patient-level aggregation** | is the result a record-count artifact? | must survive aggregating per patient |
| **Placebo** (`run_placebo.py`) | additional falsification | — |
| **Staging verifiers** | is the data intact? | shard and CSV verifiers before use |

## 12. Technical decisions

| Decision | Chosen | Alternatives | Why |
|---|---|---|---|
| Estimand | difference of advantages, in-corpus minus held-out | raw AUROC comparison | a difference cancels most baseline weakness and dataset difficulty |
| Baseline | `SmallResNet1d`, untuned | `xresnet1d101` (an earlier draft said this) | the reference's job is to be ordinary and reproducible; amended 2026-08-29 R27 |
| Partition timing | fixed by E1 before E2 | assign after seeing results | otherwise the estimand is unfalsifiable |
| Unverifiable corpora | reported `unstated`, excluded from E2 | infer the corpus | *"Any claim about a model whose pretraining corpus we could not verify"* is out of scope |
| Splits | patient-disjoint everywhere, incl. probe CV | record-level | records-per-patient inflates record-level splits |
| Uncertainty | patient-level bootstrap, b=2000 | parametric CIs | matches the dependence structure |
| Null handling | pre-committed to reporting it | re-cut the estimand | the pre-registration is worth ~80 words and reviewers reward it |
| E3 pipeline | PCA-50, identity and diagnosis probes on the **same** pipeline | separate pipelines | otherwise the two AUROCs are not comparable |
| Scope | no pretraining, no new architecture, no new benchmark | any of them | named out of scope so they cannot creep in under deadline |

## 13. Trade-offs

- **Two encoders, not five.** Only models whose checkpoints load and whose corpora are
  documented. Costs generality; buys claims that survive review.
- **Frozen embeddings + linear probes, not fine-tuning.** Cheap, standard, and isolates
  representation quality; costs the headline numbers a fine-tuned model would post.
- **A deliberately weak baseline.** Reproducible and cancels in the difference; invites "your
  baseline was weak," which §7's objection table answers by reporting it per dataset.
- **One held-out dataset (CODE-15%).** The entire held-out arm rests on it — a real
  single-point-of-failure, accepted because it is the only large ECG corpus outside the
  pooled pool.
- **Four pages.** Three exhibits maximum; everything else to the unlimited appendix.
- **A 15-day schedule.** Forces the kill gate to be real and the scope to stay cut.

## 14. Testing and quality control

`pytest` across ~10 modules: dataset registry and adapters, label harmonization, embedding
and baseline paths, controls, corpora mapping, plus dedicated verifiers for staged CODE-15
shards and the challenge-2021 staging (`verify_code15_shard.py`,
`verify_code15_exams_csv.py`, `verify_staging.py`, `verify_ecgfm.py`) and a test that the
embedding sbatch environment is what it claims to be.

## 15. Outputs and artifacts

- **`paper/main.tex`** — the 4-page ML4H Findings submission, anonymized
- **Table 1** — the contamination map (`results/e1/table1.{md,tex}`)
- **Figure 1** — in-corpus vs held-out advantage, the primary estimand
- **Figure 2** — AUROC(dataset identity) vs AUROC(diagnosis) on the same axes
- **Appendix table** — the negative controls
- **`results/e{1,2,3,4}/*.json`** — every number the paper cites
- **`src/ecgcontam/`** — the reusable mapping and probing code

## 16. Results

### Observed

**E1 — contamination map** (`results/e1/summary.json`): non-disclosure rate **0.5**. E2
eligibility: `ecg_fm` **yes**, `hubert_ecg` **no** — HuBERT-ECG's 9.1M-ECG corpus could not
be verified from its paper, so per the pre-registered rule it is reported as `unstated` and
excluded from the quantitative arm. The exclusion is a finding, not a gap.

**E2 — primary estimand, ECG-FM** (`results/e2/probes.json`). Advantage over the
`SmallResNet1d` baseline, macro AUROC:

| in-corpus | ptbxl | cpsc | cpsc_extra | chapman | ningbo | georgia |
|---|---|---|---|---|---|---|
| advantage | +0.0196 | +0.0032 | +0.0720 | +0.0246 | **+0.2903** | +0.0368 |

| held-out | code15 |
|---|---|
| advantage | +0.0163 |

**gap = +0.0581, 95% patient-level bootstrap CI [0.0522, 0.0648]**, b = 2000, 2000 valid
replicates, **does not cover zero**. The pre-registered direction: positive means
contamination inflates reported gains.

Ningbo at +0.2903 is an order of magnitude above the other in-corpus datasets and carries a
large share of the mean `[observed]`. The gap's sign does not depend on it
`[assumption]` — I did not recompute the estimand with Ningbo excluded, and that leave-one-out
check is the obvious referee question.

**E3 — dataset identity vs diagnosis** (`results/e3/identity.json`), PCA-50, same pipeline
for both:

| model | identity AUROC (21 dataset pairs) | diagnosis AUROC (PTB-XL) |
|---|---|---|
| ECG-FM | median **0.9361**, range [0.5627, 0.9996] | 0.9813 |
| HuBERT-ECG | median 0.8617, range [0.5722, 0.9267] | 0.9253 |

Dataset identity is decodable from frozen embeddings at close to the accuracy the clinical
label is. That is the F2 headline.

**E4 — negative controls** (`results/e4/controls.json`), diagnosis probe AUROC:

| model | dataset | real | permuted | random-init | patient-level | real − random |
|---|---|---|---|---|---|---|
| ECG-FM | ptbxl | 0.9830 | 0.4942 | 0.9099 | 0.9828 | +0.0731 |
| ECG-FM | cpsc | 0.9779 | 0.4896 | 0.9110 | 0.9779 | +0.0669 |
| ECG-FM | cpsc_extra | 0.9207 | 0.4945 | 0.7991 | 0.9207 | +0.1217 |
| ECG-FM | chapman | 0.9854 | 0.5108 | 0.8950 | 0.9854 | +0.0904 |
| ECG-FM | ningbo | 0.9905 | 0.4717 | 0.9204 | 0.9905 | +0.0701 |
| ECG-FM | georgia | 0.9708 | 0.4883 | 0.8567 | 0.9708 | +0.1141 |
| ECG-FM | code15 | 0.9883 | 0.4990 | 0.9016 | 0.9884 | +0.0867 |
| HuBERT-ECG | ptbxl | 0.9494 | 0.4938 | 0.9297 | 0.9508 | +0.0197 |
| HuBERT-ECG | cpsc | 0.9440 | 0.4980 | 0.9075 | 0.9440 | +0.0365 |
| HuBERT-ECG | cpsc_extra | 0.8373 | 0.4748 | 0.7703 | 0.8373 | +0.0670 |
| HuBERT-ECG | chapman | 0.9389 | 0.4911 | 0.9028 | 0.9389 | +0.0362 |
| HuBERT-ECG | ningbo | 0.9520 | 0.4821 | **0.9457** | 0.9520 | **+0.0063** |
| HuBERT-ECG | georgia | 0.9175 | 0.4948 | 0.8903 | 0.9175 | +0.0272 |
| HuBERT-ECG | code15 | 0.9568 | 0.4955 | 0.9290 | 0.9582 | +0.0278 |

Reading the controls honestly:

- **Label permutation collapses to chance everywhere** (0.4717–0.5108). Passed.
- **Patient-level aggregation changes essentially nothing** (largest shift +0.0014). Passed —
  the result is not a records-per-patient artifact.
- **Random-init passes clearly for ECG-FM** (+0.067 to +0.122), the model the primary
  estimand is computed on.
- **Random-init is marginal for HuBERT-ECG**, and at Ningbo the untrained encoder is within
  **0.0063** of the pretrained one. Under the plan's own stated criterion — *"if it matches
  pretrained, pretraining is not what is being measured"* — HuBERT-ECG's diagnosis probes sit
  close to that line. It is already excluded from E2; but it **is** in E3, so the identity
  finding for that model rests on an encoder whose pretraining adds little over random
  weights on the clinical task. That an untrained 1-D encoder reaches ~0.90 AUROC at all is
  itself worth a sentence in the paper.

### Expected

- The paper is **expected to report the E2 gap as positive and CI-excluding-zero**
  `[expected]` — which the current run supports — with E1 and E3 as the supporting findings.
- The MIMIC-IV-ECG asymmetry (in-corpus for ECG-FM, possibly held-out for HuBERT-ECG) is
  **expected to yield a second contrast at no extra compute** `[expected]` if E1 confirms it.
- Near-duplicate detection between corpora is **conditional on E1 warranting it** and has not
  been run `[observed]` — no result exists under `results/`.
- Whether the identity signal reflects acquisition characteristics (device, sampling, filter)
  rather than anything clinical is **an open question** `[hypothesis]`; the random-init column
  is the evidence that bears on it.

## 17. Failure modes and limitations

- **One held-out dataset.** CODE-15% carries the entire held-out arm. Any idiosyncrasy of
  that corpus is indistinguishable from a contamination effect.
- **Ningbo dominates the in-corpus mean.** A leave-one-out estimand is the obvious robustness
  check and has not been run.
- **The baseline is deliberately weak.** Defensible for a difference-of-advantages estimand;
  still the most likely reviewer objection.
- **HuBERT-ECG's random-init margin is thin**, which limits how much weight its E3 row can
  carry.
- **Two encoders only.** Nothing generalizes to ECG foundation models as a class.
- **Corpus documentation is the ceiling.** The map is exactly as good as what model papers
  disclose; the 0.5 non-disclosure rate is both a finding and a hard limit.
- **Frozen linear probes are not fine-tuning.** Conclusions are about representations, not
  about best achievable downstream performance.
- **A 15-day clock.** Buffer is two days (Sep 9–10) against a Sep 8 internal freeze.

## 18. Reproducibility

Stage data to `/scratch`, run the verifiers, extract embeddings on `h100`, then run probes
and controls on `interactive`:

```
scripts/slurm/stage_{code15,challenge2021}.sh
scripts/verify_{code15_shard,code15_exams_csv,staging,ecgfm}.py
scripts/slurm/submit_embed.sh          # h100, array over models
scripts/run_probes.py                  # E2
scripts/run_identity.py                # E3
scripts/run_controls.py                # E4
scripts/make_figures.py
```

Every figure regenerates from `results/e*/*.json`, so the paper's numbers can be re-derived
without re-running the GPU stages. Checkpoints are public HuggingFace models; all datasets
are public. Torch is pinned exactly.

## 19. Operationalization

None, and none is planned. The output is a paper and a reporting recommendation. The
operational form of the finding is a norm rather than a system: **benchmark papers should
state their pretraining corpora and report in-corpus and held-out performance separately.**
`PLAN.md` §11 puts building a decontaminated model or a new benchmark suite explicitly out of
scope.

Submission logistics are part of done: ML4H 2026 Findings track, general area *Models and
Methods*, anonymized, via OpenReview, **deadline 2026-09-10 11:59 PM AoE with an internal
freeze on 2026-09-08**. One author must register as a reciprocal reviewer for ≥3 papers or
risk desk rejection. Findings is non-archival, so a preprint on submission day costs nothing
and a later archival venue is not burned.

## 20. Definition of done

- [x] **E1 map exists** and the non-disclosure rate is computed — *the Aug 28 kill gate,
      passed* `[observed]`
- [x] E2 probes and baselines run; primary estimand computed with patient-level bootstrap CI
      `[observed]`
- [x] E3 identity and diagnosis probes on the same pipeline `[observed]`
- [x] E4 negative controls run `[observed]`
- [ ] Controls **interpreted and reported**, including the HuBERT-ECG random-init margin
- [ ] Figures 1 and 2 final; Table 1 final
- [ ] Full 4-page draft — *complete pages, not a skeleton*
- [ ] Pre-registration paragraph written into the submission itself
- [ ] Anonymized, ML4H template, appendix assembled
- [ ] Reciprocal reviewer registered
- [ ] Submitted via OpenReview before 2026-09-10 AoE

Done is a submitted paper whose every number regenerates from `results/`. A null E2 would
also have been done — the pre-registration commits to reporting it and leading with E1 + E3.

## Assumptions

- `[assumption]` That the E2 gap's sign is robust to excluding Ningbo. I did not recompute
  the estimand without it; `results/e2/probes.json` contains the per-dataset advantages, so
  the check is cheap.
- `[assumption]` The four experiments appear to have run ahead of `PLAN.md` §8's schedule
  (which places E4 on Sep 2–3, and today is Aug 30). I read the result files, not the run
  logs, so I have not verified these are final rather than draft runs.
- `[assumption]` I did not read `paper/main.tex`, so this document does not describe how much
  of the draft is written.
