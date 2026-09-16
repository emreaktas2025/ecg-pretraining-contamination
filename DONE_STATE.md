# DONE_STATE — ml4h-contamination

> **Done-state version:** 4 · **Last synchronized:** 2026-09-16
> **Plan of record:** `PLAN.md` (v2) · `docs/superpowers/plans/2026-08-26-ecg-pretraining-contamination.md`
> — both external, read-only.

<!-- done-state-sync
PLAN.md 6d2bedfc0c0fc0db
docs/superpowers/plans/2026-08-26-ecg-pretraining-contamination.md 64d5abca41ac4d45
-->

**Evidence tags.** `[observed]` = computed in this repository, source named. `[expected]` =
a target not yet measured. `[hypothesis]` = an open question. `[assumption]` = inferred while
writing this document; all listed at the end. No number here is untagged.

**Repository name.** The directory is still `ml4h-contamination` after the venue changed to
TMLR. Renaming it would break every staged path on the cluster for no scientific gain; the
name is a historical artifact, not a claim about where this is going.

---

## 1. Project summary

An archival **TMLR** paper, plus the codebase that produces every number in it, answering a
question the 2026 wave of ECG foundation-model benchmarks skipped: **those models are
frequently evaluated on datasets they were pretrained on.**

Three contributions, in the order a reader should meet them:

- **C1 — the contamination map.** A verifiable audit of which public ECG datasets sit inside
  which foundation model's pretraining corpus. Every corpus in the map *is* disclosed in a
  primary source; the overlap is hidden by **pooled naming**, not by silence. One phrase —
  "PhysioNet/CinC 2021 v1.0.3" — consumes six benchmark datasets at once.
- **C2 — the measurement.** A pre-registered estimand for what that overlap costs, reported
  across models, held-out corpora, label budgets, and adaptation regimes.
- **C3 — the placebo, and the real contribution.** A random-initialised encoder run through
  the identical pipeline. Without it this same code reports Δ = +0.0737 with a CI excluding
  zero, and that number is an artifact of comparator collapse. **The placebo, not the
  estimand, is the load-bearing part of a contamination measurement.** C3 is what
  generalises past ECG, and it is why the paper is worth archiving rather than filing.

The deliverable is a reporting standard: state your pretraining corpora at version
granularity, expand pooled releases into the datasets they contain, and report in-corpus and
held-out performance in separate columns.

**This is explicitly not an attack on any one model.** ECG-FM disclosed its corpus and
deliberately held out UHN-ECG; the finding is about downstream benchmark practice, and the
paper says so in §1.

> **Superseded (2026-09-08):** version 1 of this document described a four-page, non-archival
> **ML4H 2026 Findings** submission due 2026-09-10. That submission was completed and then
> abandoned on 2026-09-08. It is preserved at tag `ml4h-2026-findings` and is not deleted:
> it is the record of what was submittable on that date. TMLR was chosen because its
> acceptance criteria are evidential rather than novelty-based, which is the right home for a
> rigorously-controlled null, and because its lack of a page limit returns the method to the
> body from the appendix the four-page limit had exiled it to.

## 2. Problem and motivation

Four ECG foundation-model benchmarks appeared in eighteen months. Two of them state in print
that their evaluation datasets overlap the pretraining corpora of the models they score, and
neither quantifies the cost. None of the four reports performance **partitioned** by whether
an evaluation dataset lies inside or outside a given model's corpus.

The mechanism is structural rather than anyone's fault. PhysioNet/CinC 2021 redistributes
eight previously separate databases under one banner. A model paper that names its corpus as
"PhysioNet 2021 v1.0.3" has disclosed everything and still leaves a benchmark author unable
to see that PTB-XL, CPSC, CPSC-Extra, Chapman, Ningbo and Georgia are all inside it.

The protocol is ported, not invented: Zare (2026) ran dataset-identity probes and targeted
negative controls on EEG foundation models. Porting a published, reviewer-legible protocol to
a modality where it was skipped is the paper's shield.

## 3. Final system architecture

```
  ┌──────────────────────────────────────────────────────────────┐
  │ E1  CONTAMINATION MAP        (no compute — the paper's spine) │
  │ five models x eight datasets, every cell from a primary source│
  │ cell in {pretrained-on, evaluated-on, both, neither, unstated}│
  │ corpora.py                            → results/e1/summary.json│
  └───────────────────────────┬──────────────────────────────────┘
                              │  fixes the in-corpus / held-out
                              │  partition BEFORE any probe runs
                              ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ DATA          registry.py → ptbxl · cpsc · cpsc_extra ·       │
  │               chapman · ningbo · georgia                      │
  │                            code15 · ptb · incart   [held-out] │
  │ preprocess.py → resample to each model's native contract      │
  │ labels.py     → six-class space: 1dAVb RBBB LBBB SB AF ST     │
  │ sampling.py   → equal ABSOLUTE patient budgets, nested by seed│
  └───────────────────────────┬──────────────────────────────────┘
                              ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ ENCODERS (frozen)          embed.py, extract_embeddings.py    │
  │  ECG-FM      90.9M, wav2vec2.0,  500 Hz / 5 s                 │
  │  HuBERT-ECG  base,               100 Hz / 5 s, leads flattened│
  │  ST-MEM      ViT-B/75,           250 Hz / 9 s, 3-crop eval    │
  │  random-init same architectures, untrained        [PLACEBO]   │
  └───────────────────────────┬──────────────────────────────────┘
                              ▼
        ┌─────────────────────┼──────────────────┬────────────────┐
        ▼                     ▼                  ▼                ▼
  ┌───────────┐      ┌────────────────┐  ┌──────────────┐ ┌─────────────┐
  │ E2 PROBES │      │ E3 IDENTITY    │  │ E4 CONTROLS  │ │ E5 BUDGETS  │
  │ linear on │      │ PCA-50, then   │  │ random-init  │ │ 100/300/1000│
  │ frozen emb│      │ probe dataset  │  │ label permute│ │ patients per│
  │ vs TWO    │      │ PAIRS; compare │  │ patient-level│ │ dataset, and│
  │comparators│      │ against the    │  │ aggregation  │ │ min_steps to│
  │ (see §9)  │      │ diagnosis probe│  │              │ │ stop starving│
  │           │      │ on the SAME    │  │non-negotiable│ │ the comparator│
  └─────┬─────┘      └───────┬────────┘  └──────┬───────┘ └──────┬──────┘
        │                    │                  │                │
        └────────────────────┴────────┬─────────┴────────────────┘
                                      ▼
                    EVERY REAL ARM HAS A MATCHED PLACEBO
                    at identical settings. A real arm read
                    without its own control is the error the
                    placebo exists to name.
                                      ▼
             gaps.pdf · label_budget.pdf · ceiling.pdf · identity
             ── patient-disjoint splits, patient-level bootstrap, b=2000 ──
```

Two load-bearing structural properties:

1. **E1 fixes the partition before E2 runs.** Once a dataset is assigned to the in-corpus or
   held-out column it cannot move after results are seen. Without that ordering the primary
   estimand would be unfalsifiable.
2. **Every real arm ships with a matched placebo.** This is enforced in the sweep scripts and
   asserted in `tests/test_label_budget.py`, not left to discipline.

## 4. Technical inventory

| Layer | Choice | Why |
|---|---|---|
| Language | Python, `uv`-managed | |
| DL | `torch==2.2.2` (exact pin), `transformers<5` | checkpoint-loading reproducibility |
| Encoders | ECG-FM (`wanglab/ecg-fm`), HuBERT-ECG base (`Edoardo-Coppola/hubert-ecg-base`), ST-MEM (`st_mem_vit_base`, encoder-only) | the models whose corpora are documented *and* whose checkpoints load |
| Comparators | `SmallResNet1d` (reference, deliberately untuned) **and** `xresnet1d101` under a tuned recipe | which comparator is used decides the answer — see §9 |
| Probes | scikit-learn linear probes; PCA-50 for E3 only | ports the EEG protocol directly |
| Signals | `wfdb`, `h5py`, `numpy<2`, `scipy`, `pandas` | |
| Stats | `stats/bootstrap.py`, `stats/estimand.py` — patient-level bootstrap, b=2000 | |
| Figures | `matplotlib` → `results/figures/*.pdf`, grayscale-native, Type-42 fonts | must survive monochrome printing |
| Cluster | CIRC SLURM: `h100` for extraction/fine-tuning, `interactive` (≤24 cores) for probes, `preempt` for near-duplicate detection | `CLAUDE.md` is binding |
| Paper | LaTeX, `jmlr` class, TMLR | |

Nothing is pretrained here, no new architecture is proposed, and no new benchmark is built —
all three are named out of scope in `PLAN.md` §11 so they cannot creep in.

<!-- retracted-ok(3): the Superseded note below names the wrong checkpoint id on purpose; deleting it would hide the correction -->
> **Superseded (2026-09-08):** the encoder row previously gave HuBERT-ECG's checkpoint as
> `Edoardo-BS/hubert-ecg-base`. That id 307-redirects and was never loaded; the id the
> registry actually passes to `from_pretrained` is `Edoardo-Coppola/hubert-ecg-base`.
> Guarded by `tests/test_retracted_claims.py`.

## 5. Repository and code organization

```
src/ecgcontam/
  corpora.py          the map: five models x eight datasets, cell-by-cell sourced
  sampling.py         patient-level subsampling; ABSOLUTE counts, nested by seed
  datasets/registry.py, labels.py, preprocess.py
  models/registry.py  ModelSpec: native_fs, seconds, embed_dim, flatten_leads,
                      forward_kwarg(s) — read generically, never special-cased
  models/baseline.py  both comparators, plus the min_steps optimiser-step floor
  probes/linear.py, probes/controls.py
  stats/bootstrap.py, stats/estimand.py
scripts/              run_probes · run_placebo · run_identity · run_controls ·
                      extract_embeddings · make_paper_figures · diagnose_baseline
scripts/slurm/        staging, embedding, sweeps; every job writes a small status
                      file so monitoring is one `cat`, per CLAUDE.md
tests/                723 tests, including tests/test_retracted_claims.py
paper/                main.tex (jmlr), refs.bib, main.pdf
results/              e1 map · e2 probes · e3 identity · e4 controls+placebos ·
                      diagnostics · figures
```

`tests/test_retracted_claims.py` is structural rather than incidental: it turns every
retracted claim into a standing assertion carrying the claim, why it was wrong, and the
commit that retracted it. Five claims were retracted in this project and each was later found
still sitting somewhere the retraction had missed. It is the reason a sixth cannot.

## 6. Development and runtime environment

`uv` for dependency resolution; `torch` pinned exactly. The Mac drives; the cluster computes.
**No analysis script, one-liner, or test suite ever runs on a CIRC login node** — `CLAUDE.md`
carries the tiering and it is binding. Real compute is always `sbatch`; medium work is wrapped
in `srun -p interactive`; monitoring polls at ≥10-minute intervals and prefers a status file
to a `grep` across growing logs.

`ECGCONTAM_DATA` (staged inputs, read) and `ECGCONTAM_RESULTS` (this pipeline's outputs,
written) are deliberately separate variables so one mistaken `export` cannot conflate them.
Neither carries through a non-interactive `ssh … sbatch`, so submissions pass
`--export=ALL,…` explicitly and the job refuses to start rather than write to the wrong tree.

## 7. Data sources

| Dataset | Role | Patients | Licence |
|---|---|---|---|
| PTB-XL, CPSC, CPSC-Extra, Chapman, Ningbo, Georgia | in-corpus for ECG-FM | 18,869 / 6,877 / 3,453 / 10,247 / 34,889 / 10,341 `[observed]` (`budget.per_dataset` in `results/e2/probes_xresnet1d101_n100.json`) | CC BY 4.0 |
| CODE-15% | held out for ECG-FM | 102,385 `[observed]` (same source) | CC BY 4.0 |
| PTB, St Petersburg INCART | held out for ECG-FM — **verified absent**, because ECG-FM's paper says it dropped them for inconsistent sampling rate | ~290 / ~32 `[expected]`, from the Challenge 2021 release notes | CC BY 4.0 |
| MIMIC-IV-ECG | **map only** — a corpus ECG-FM and MERL pretrained on. Never downloaded | — | ODbL v1.0, open access |

All openly licensed; **no credentialed access is required anywhere in this project**, and no
data leaves the compute environment.

## 8. Pipeline

Stage to `/scratch` → resample per encoder contract → map labels into the six-class space via
SNOMED-CT (Challenge sources) or native flags (CODE-15%) → extract frozen embeddings →
probe, with a matched comparator trained per dataset on a patient-disjoint 20% holdout over
five seeds → estimand + patient-level bootstrap → figures.

Records with no positive label are retained as all-negative rather than dropped. Nineteen
records (three Georgia, sixteen Ningbo; 0.02% of the in-corpus total `[observed]`) are
dropped for non-finite raw samples, which propagate through the convolutional stack.

## 9. Core logic — the estimand, and the two things that decide it

The pre-registered primary estimand:

```
Δ = mean(advantage | in-corpus) − mean(advantage | held-out)
```

with Δ > 0 meaning contamination inflates reported gains. Intervals are patient-level
cluster bootstraps (b = 2000) over cached out-of-fold predictions, with no refitting.

**The comparator decides the answer, and this is a finding rather than an implementation
detail.** Advantage is measured *against* a supervised comparator, so a comparator that fails
in an arm-specific way is inherited by the estimand. It happened here rather than remaining
hypothetical: `SmallResNet1d` collapses on Ningbo, and because Δ averages over in-corpus
datasets, that single collapse carried the entire headline.

**The placebo is what makes the estimand readable.** The same pipeline is run a second time
with the pretrained encoder replaced by a randomly initialised one of the same architecture —
same comparator, seeds, labels, partition, class intersection, bootstrap. Exactly one thing
changes: the directory the frozen embeddings are read from. An encoder that has never seen an
ECG cannot have been contaminated by one, so a placebo that reproduces Δ means Δ is measuring
the datasets or the comparator, whatever its interval says.

**Budgets are absolute patient counts, never fractions.** A *fraction* confounds the estimand
with dataset size in the direction that manufactures an effect: the held-out arm is CODE-15%
at 102,385 patients against CPSC-Extra's 3,453, so 1% hands the subtracted side up to 29×
more supervision. `sampling.py` raises rather than silently capping when a dataset cannot
meet a budget, because a silent cap restores the confound while the artifact still claims one
budget. Budgets are nested at a fixed seed so a change between points is not a change of
population.

**`min_steps` exists because `epochs` starves the comparator.** At 100 patients and batch 128
a fixed epoch count gives a 101-layer network ~30 optimiser steps while a logistic regression
on frozen embeddings converges regardless — which would manufacture a large "foundation-model
advantage" that is an untrained comparator. The floor is 1,000 steps, the step count of the
smallest full-label arm.

## 10. Experiment and configuration management

Every artifact carries a provenance block naming the comparator, the recipe, the budget
(`label_patients`, `label_fraction`, `min_steps`) and the realised per-dataset patient and
record counts. Artifacts are the record of what a run actually produced, including superseded
runs; they are never rewritten, because rewriting them would falsify the record.

## 11. Evaluation and validation

Three pre-committed negative controls, and one of them is a gate:

- **Label permutation gates the paper.** If permuted labels score above chance, no probe
  number may be reported.
- **Random-init encoder**, at every arm and every budget.
- **Patient-level aggregation** throughout.

Plus a **placebo self-check**: running the *pretrained* tag through both arms must reproduce
the real estimand, and its output is the licence for reading the real placebo. **This check
does not currently pass exactly — see Reconciliation candidates.**

## 12. Technical decisions

| Decision | Chosen | Alternatives | Why |
|---|---|---|---|
| Held-out corpus | CODE-15%, extending to PTB + INCART | a Challenge source | Only a corpus verifiably outside the model's stated pretraining set defines the estimand |
| Comparator | report **both** a weak and a strong one | pick one | Which is used changes the answer by an order of magnitude; reporting one would have shipped an artifact |
| Placebo | random-init encoder, identical pipeline | trust the CI | The CI excluded zero on a number that was 97% reproducible by an untrained encoder |
| Budget unit | absolute patient count | fraction | A fraction confounds Δ with dataset size, in the direction that manufactures an effect |
| Probe | un-projected for the estimand; PCA-50 for identity | PCA everywhere | The estimand's comparator sees the raw signal, so a bottleneck would bias the advantage |
| Unit of independence | patient | record | Records-per-patient inflates any record-level metric |
| Venue | TMLR | ML4H, CHIL, CinC | Evidential acceptance criteria; a controlled null is a first-class outcome there |

> **Superseded (2026-08-29):** the map originally reported a **0.5 non-disclosure rate** as a
> transparency finding, on the reasoning that HuBERT-ECG's corpus could not be verified. That
> was our error, not the authors': the preprint returns HTTP 403 to automated retrieval, and a
> reconstruction from the authors' repository correctly declined to treat fine-tuning splits
> as the pretraining corpus but recorded the resulting gap as though the authors had left it
> open. Retrieved by hand, the paper states the corpus outright. **The non-disclosure rate is
> zero**, and the finding became pooled naming rather than silence — a better paper, arrived
> at by being wrong first. The reasoning is kept because the conclusion is cheap and the
> reasoning is not.

> **Superseded (2026-09-08):** version 1 of this document reported the E3 identity result as
> *"dataset identity is decodable at close to the accuracy the clinical label is — that is the
> F2 headline."* That framing is retracted. Diagnosis decodes **better** than identity for
> both encoders, which is a **failed replication** of the EEG result the protocol was ported
> from, and the paper now says so and declines the provenance-over-physiology claim.

## 13. Trade-offs

- **Six classes, not native label sets.** Buys one number comparable across every dataset;
  costs visibility into contamination concentrated in labels outside that space.
- **Linear probes, not fine-tuning.** Buys cheapness and a clean frozen-representation
  claim; costs alignment with how the benchmarks under audit actually use these models. E8
  is the arm that pays this back.
- **One model in the primary estimand.** Buys a defensible partition; costs generality. E6
  is the fix, and it needs no new data.

## 14. Testing and quality control

723 tests `[observed]` (`uv run pytest -q`, 2026-09-16). The suite asserts properties, not
just outputs — that a count budget is equal across datasets of very different size, that a
budget a dataset cannot meet is an error rather than a silent cap, that a small budget starves
the comparator *without* `min_steps`, that the one-cycle schedule uses the realised step
count, that every real arm in a sweep script has a placebo at identical settings, and that no
retracted claim has reappeared anywhere in the repository.

Three of those are **standing guards** rather than unit tests — each was written after a
failure that every existing test passed through:

- `tests/test_arm_pairing.py` — every real arm in the whole SLURM corpus has a placebo at the
  same comparator, for **every model the call would actually fit**. The first version treated
  an unnarrowed `run_probes.py` as satisfied by any one placebo; E9 walked through that hole
  and produced two uncontrolled ST-MEM arms `[observed]`.
- `tests/test_artifacts_are_tracked.py` — every artifact the paper quotes is in `git ls-files`.
  `.gitignore` admits `results/e2` and `results/e4` by name, so four E6 artifacts were cited
  in the paper while ignored; a clean clone would have had a paper quoting numbers no file
  contained, with every guard on them *skipping* `[observed]`.
- the anti-pollution check in `tests/test_prediction_cache.py` — no test writes into
  `results/`. A fixture patching one module while the code resolved the name in another let
  the suite commit real cache files to the repository `[observed]`.

## 14a. Durability of the compute itself

Nothing between "start fitting" and "write the JSON" was checkpointed, and three runs died
after hours with their fits intact and discarded — 72 min, 23 min and 4h28 `[observed]`. The
finished system caches each dataset's `DatasetPredictions` to `results/cache/predictions/`,
keyed on **both** arm tags, the dataset, every training setting, the seed count, and
size+mtime signatures of the two input files. The key is stored beside the data and re-checked
on read; any mismatch is a miss.

A stale entry would be worse than no cache, because these arrays *are* the estimand —
everything downstream re-scores them and nothing refits — so an entry served for the wrong
comparator would not fail, it would produce a plausible wrong number under a settings block
claiming otherwise. `tests/test_prediction_cache.py` parametrises over every settings field,
so one added to the fit and forgotten in the key fails immediately.

The cache is **derived data, never an artifact**: it is gitignored, and a test asserts no
entry is ever tracked. One consequence is recorded rather than left implicit — because the
comparator is not bit-reproducible, caching makes a re-run *more* reproducible than refitting
would, by reusing one draw instead of taking another.

## 15. Outputs and artifacts

- **`paper/main.tex`** — the TMLR submission, vendored official `tmlr.sty`
- **`results/e1/summary.json`** — the map, with `unstated_rate` and E2 eligibility
- **`results/e2/`, `results/e4/`** — probes and matched placebos at every comparator and
  budget, for both models
- **`results/e10/`, `results/e11/`** — the near-duplicate audit and the matched-shift control
- **`results/cache/`** — derived prediction cache, gitignored and never an artifact
- **`results/figures/`** — `gaps`, `label_budget`, `ceiling`, `identity`, grayscale-native
- **tag `ml4h-2026-findings`** — the abandoned four-page submission, preserved

## 16. Results

### Observed

**E1 — contamination map** (`results/e1/summary.json`): non-disclosure rate **0.0**
`[observed]`. E2 eligibility: `ecg_fm` yes, `st_mem` yes, `merl` yes, `hubert_ecg` **no**
(pretrains on every column, CODE-15% included, so it has no held-out arm), `ecgfounder` **no**
(no in-corpus column at all — its corpus is a single private database).

**E2 — primary estimand, ECG-FM.** The two comparators, each with its matched placebo
`[observed]` (`results/e2/probes*.json`, `results/e4/placebo*.json`):

| comparator | Δ | 95% CI | Δ placebo | 95% CI | Δ − Δ_placebo |
|---|---|---|---|---|---|
| `SmallResNet1d` (reference) | **+0.0737** | [+0.0681, +0.0799] | **+0.0716** | [+0.0649, +0.0784] | +0.0021 |
| `xresnet1d101` / strong | **+0.0066** | [+0.0010, +0.0129] | **+0.0056** | [−0.0015, +0.0128] | **+0.0010** |

The first row is an artifact and is reported as one. The effect is a single dataset —
ECG-FM's advantage over that comparator is +0.3886 on Ningbo against +0.003 to +0.072
elsewhere `[observed]`, where the comparator had collapsed. Leave-one-dataset-out moves the
gap from **+0.0737 to +0.0140** when Ningbo is dropped `[observed]`. And the placebo, which
cannot have been contaminated by construction, reproduces **97%** of it.

Under the sound comparator the estimand is +0.0066, its matched placebo +0.0056, and dropping
CPSC-Extra — the only dataset where the comparator retains real headroom — takes it to
+0.0001 `[observed]`. **The pre-registered null is the finding.**

**E5 — equal per-dataset label budgets** `[observed]` (`*_n{100,300,1000}.json`):

| budget | Δ | Δ placebo | Δ − Δ_placebo |
|---|---|---|---|
| 100 | −0.0411 [−0.0539, −0.0284] | +0.0502 [+0.0363, +0.0639] | −0.0913 |
| 300 | −0.1534 [−0.1631, −0.1437] | −0.0658 [−0.0763, −0.0550] | −0.0876 |
| 1000 | −0.1893 [−0.1982, −0.1803] | −0.1079 [−0.1177, −0.0979] | −0.0814 |
| full | +0.0066 | +0.0056 | +0.0010 |

Both arms fall by the same ≈0.15 across the ladder — the placebo absorbs the budget-driven
trend, which is what it is for — leaving a near-constant offset with non-overlapping
intervals at every budget. The pretrained encoder never exceeds its placebo at any budget, so
the null is not a ceiling effect. The claim is stated **one-sided**: the negative sign is
pretraining helping most where the comparator is weakest, which here is the held-out arm.

**E3 — dataset identity vs diagnosis** `[observed]` (`results/e3/identity.json`), PCA-50,
same pipeline for both arms:

| model | identity AUROC (median, 21 pairs) | diagnosis AUROC (median) |
|---|---|---|
| ECG-FM | 0.9361 | **0.9747** |
| HuBERT-ECG | 0.8617 | **0.9119** |

**Diagnosis decodes better than dataset identity for both encoders** — the opposite of the
EEG result this protocol was ported from, where identity decoded at 1.000 against 0.527–0.568
on the matched clinical task. Reported as a failed replication.

**E4 — negative controls** `[observed]` (`results/e4/controls.json`). Label permutation
collapses to chance everywhere (0.4717–0.5108) — **passed**, and it is the gate. Patient-level
aggregation shifts no cell by more than +0.0014 — passed. Random-init passes clearly for
ECG-FM (+0.067 to +0.122) and is **marginal for HuBERT-ECG**, where at Ningbo the untrained
encoder is within **+0.0063** of the pretrained one. HuBERT-ECG is already excluded from the
estimand, but it is in E3, so that identity result rests on an encoder whose pretraining adds
little over random weights on the clinical task. The paper flags this rather than averaging
it away.

<!-- retracted-ok(4): the Superseded note below names the retracted +0.0581 headline on purpose -->
> **Superseded (2026-09-08):** version 1 reported the primary estimand as **+0.0581**
> [0.0522, 0.0648] with a per-dataset Ningbo advantage of +0.2903. Those were computed on
> uncorrected Ningbo labels. The corrected run gives +0.0737, and the number is in any case an
> artifact rather than a finding. Version 1 also carried `[assumption]` *"the gap's sign does
> not depend on Ningbo — I did not recompute the estimand with Ningbo excluded."*
> **That assumption was tested and is false**: dropping Ningbo takes the gap from +0.0737 to
> +0.0140. The leave-one-out check it named as "the obvious referee question" is now run for
> every arm and reported.

**E6 — ST-MEM, the second model, with a two-dataset held-out arm** `[observed]`
(`results/e2/probes_st_mem_xresnet1d101.json`, `results/e4/placebo_st_mem_*.json`, jobs
1887289 / 1898333 / 1898334). Partition {chapman, ningbo, code15} in corpus against
{cpsc_extra, georgia} held out. The permutation control passes on all five cells
(0.465–0.512) and pretraining adds +0.075 to +0.185 over a random encoder `[observed]`
(`results/e4/controls_st_mem.json`).

| comparator | Δ | Δ placebo | Δ − Δ_placebo |
|---|---|---|---|
| `SmallResNet1d` / strong / 32 | +0.0043 [−0.0076, +0.0170] | **+0.0491** [+0.0325, +0.0667] | −0.0448 |
| `SmallResNet1d` / strong / 128 | +0.0013 [−0.0097, +0.0127] | **+0.0479** [+0.0317, +0.0642] | −0.0466 |
| `xresnet1d101` / strong / 128 | −0.0062 [−0.0213, +0.0089] | **+0.0389** [+0.0185, +0.0595] | −0.0451 |

Every real interval covers zero; **every placebo interval excludes it**. An encoder that has
never seen an ECG cannot have been contaminated by one, so a placebo reporting an effect is
the partition and the comparator, not pretraining. ECG-FM's placebo *explains away* a large
effect; ST-MEM's *manufactures* one. Two models failing in opposite directions, one
conclusion.

<!-- retracted-ok(6): the withdrawn claim is named below on purpose -->
> **Superseded (2026-09-16):** this entry previously added *"the held-out arm of two gives a
> correspondingly wider interval than ECG-FM's one, which is what a structurally narrow
> interval looks like once the structure is relaxed."* The observation is right and the
> mechanism was invented. A patient-level bootstrap resamples patients **within** each dataset
> and never resamples the datasets, so arm length buys no between-corpus variability at any
> length; Var(mean over k) is (1/k²)·ΣVarᵢ, which *shrinks* in k. Measured directly (E12): the
> same corpus and comparator with one dataset added goes from width 0.0148 to **0.0109** —
> tighter, not wider `[observed]` (`results/e12/corrected_ci.json`). ST-MEM's interval is
> wider because CPSC-Extra and Georgia are small and class-sparse.

**E9 — which half of the comparator did it** `[observed]`
(`results/e2/probes_small_strong_b*.json` and matched placebos, jobs 1887290 / 1890416). One
variable per step:

| comparator | changed | Δ | Δ placebo | difference |
|---|---|---|---|---|
| `SmallResNet1d` / original / 32 | — | +0.0737 | +0.0716 | +0.0022 |
| `SmallResNet1d` / **strong** / 32 | recipe | +0.0095 | +0.0067 | +0.0027 |
| `SmallResNet1d` / strong / **128** | batch | +0.0148 | +0.0113 | +0.0034 |
| **`xresnet1d101`** / strong / 128 | architecture | +0.0066 | +0.0056 | +0.0010 |

**It was the recipe**: −0.0643 of the −0.0671 total fall (96%) at unchanged architecture. The
retracted headline was not produced by using a small network but by training it badly. And
the last column does not move across a tenfold change in Δ — the quantity that would have to
be nonzero for contamination to inflate anything is flat and small at *every* comparator,
including the one whose interval excludes zero.

**E10 — record-level duplication inside the benchmark** `[observed]`
(`results/e10/near_duplicates.json`, job 1880380). An exhaustive cross-dataset search over all
1.4×10¹⁰ record pairs finds **423 bit-identical pairs**: 352 between CPSC and CPSC-Extra (345
and 342 distinct records, 5.0% and 9.9%) and 71 between Chapman and Ningbo. Every one was
re-checked against the prepared arrays; maximum absolute difference across all 423 is **0.0**,
with no degenerate-fingerprint collisions. **CODE-15% contributes none** and reaches a maximum
similarity of 0.9293 — so the held-out arm's absence, established from primary sources at
dataset-*name* scope, now also holds at aligned-*tracing* scope.

The search's reach is measured, not assumed: inside PTB-XL, same-patient pairs are **not**
separable from different-patient pairs `[observed]`, because two recordings of one heart at
different times are not phase-aligned and a waveform correlation is phase-sensitive. 423 is
therefore a lower bound on *aligned* duplication and says nothing about patient-level
redistribution.

**E11 — matched-shift control** `[observed]` (`results/e11/matched_shift.json`, no new
compute). Taking pairwise identity AUROC as distributional distance and |Δadvantage| as the
effect, the rank correlation between them is **negative** under both comparators and both
placebos (−0.29, −0.41, −0.11, −0.25). Matched to the cross-arm distance range, within-arm
pairs differ *more*, not less. The extremes decide it: Chapman/Ningbo is the least separable
pair in the study (0.5627) and has the fourth-largest advantage difference (0.3683), while
Chapman/PTB-XL is among the most separable (0.9996) and has the smallest of all 21 (0.0007).
Distributional distance does not account for the gap; one dataset does.

**Per-encoder record drops** `[observed]` (`results/e4/dropped_records.json`, job 1880345).
103 records across all six Challenge sources carry a non-finite raw sample — 97 Ningbo, 6
Georgia, **none** in PTB-XL, CPSC, CPSC-Extra or Chapman. How many are *dropped* is a property
of the encoder's crop window: ECG-FM and HuBERT-ECG drop 19 each (byte-identical sets, both
5-second windows), ST-MEM drops 83 (9-second window), 4.4× as many from the same files. Three
of ST-MEM's are not the window at all — their corruption reaches it through the resampling
filter, which runs before the crop.

**E7 — SPH, a second held-out corpus** `[observed]` (`results/sph/replication*.json`, jobs
1911072 / 1912493, landed 2026-09-15). Post-hoc: selected 2026-08-30, *after* the primary
estimand was observed, and absent from every primary script's pinned dataset list. It is also
the best-verified absence in the map — every other NEITHER cell is verified at dataset-*name*
scope, this one at **record** scope against ECG-FM's own shipped split manifests (86,029
Challenge + 787,677 MIMIC-IV-ECG records, no SPH record), and overlap is impossible in time.
Six in-corpus datasets against SPH, both comparators, each with a matched placebo:

| comparator | arm | Δ | 95% CI |
|---|---|---|---|
| `SmallResNet1d` / original / 32 | real | +0.0692 | [+0.0626, +0.0763] |
| `SmallResNet1d` / original / 32 | placebo | +0.0316 | [+0.0228, +0.0404] |
| `xresnet1d101` / strong / 128 | real | +0.0032 | [−0.0027, +0.0094] covers zero |
| `xresnet1d101` / strong / 128 | placebo | −0.0344 | [−0.0429, −0.0256] |

**E11 extended to SPH** `[observed]` (`results/e11/matched_shift_sph.json`, no new compute —
the seven `sph|*` identity rows were already inside the replication artifact). On the
comparator-free arm the rank correlation between separability and |Δadvantage| is **−0.20**
over 21 pairs; PTB-XL/SPH is the most separable pair in the table (0.9998) and differs by
0.0213, while Ningbo/PTB-XL at 0.9996 differs by 0.0026, the least of all 21. **Distance does
not explain the SPH signal.** The control also *separates the two held-out corpora*: on
CODE-15% the cross-arm pairs are less different than the within-arm pairs matched to them
(0.0180 against 0.0348) and none reaches the top six; on SPH they are more different (0.0299
against 0.0238) and hold the top two ranks.

**E12 — an interval for the placebo-corrected estimand** `[observed]`
(`results/e12/corrected_ci.json`, jobs 1916901 / 1917764 / 1917765 / 1917766). Δ −
Δ_placebo was reported everywhere as a bare point estimate, which is the wrong gap to leave
in a paper arguing it is the quantity worth reporting. A real arm and its placebo bootstrap
the *same* patient draws — the draws depend on the seed, the replicate count and each
dataset's patient array, and on nothing about the encoder — so the two are differenced
**replicate by replicate**, not endpoint by endpoint. No new fits; the replicates simply had
to be stored.

| held-out corpus | comparator | Δ − Δ_placebo | 95% CI | |
|---|---|---|---|---|
| CODE-15% (pre-registered) | reference | +0.0028 | [−0.0021, +0.0079] | **covers zero** |
| CODE-15% (pre-registered) | strong | +0.0028 | [−0.0021, +0.0079] | **covers zero** |
| SPH (post-hoc) | reference | +0.0376 | [+0.0301, +0.0449] | excludes zero |
| SPH (post-hoc) | strong | +0.0376 | [+0.0301, +0.0449] | excludes zero |
| CPSC-Extra + Georgia (ST-MEM) | strong | −0.0447 | [−0.0603, −0.0303] | excludes zero |

**The two comparators now give one number, and that was predicted before it was computed.**
The residual spread in the tables above (+0.0010 to +0.0034) is comparator *refit*
nondeterminism, not comparator sensitivity: those artifacts were fitted in separate runs.
Rescored through one shared comparator fit, CODE-15% returns 0.002752915709489087 at the
reference comparator and 0.0027529157094890785 at the strong one — agreeing to the last unit
in the last place. A spread of 0.0024 became a spread of 10⁻¹⁷ `[observed]`.

**Secondary widened arm** `[observed]` (`results/sph/replication_widened*.json`). The full
held-out column as the map now stands — CODE-15% **and** SPH — gives +0.0202 [+0.0145,
+0.0254]. It is a secondary estimand in its own artifact and **never** the primary one:
widening a pre-registered arm with a corpus chosen after the primary result was seen would
move the headline toward a post-hoc finding. Its centre weights two corpora that disagree by
a factor of thirteen, equally, for no reason beyond convenience, and is not an estimate of
anything; its *width* is what it was run for.

**Comparator nondeterminism — cause identified** `[observed]`
(`results/e4/determinism_diag_{replication,forced,strong}.json`, jobs 1917288 / 1917673).
Both arms in one job on one GPU, changing only the flag: Chapman goes from 61,500 of 61,500
predictions differing to **bit-identical**. cuBLAS is excluded (it warned it stayed
nondeterministic and the run was exact anyway) and autotuning is excluded (`cudnn.benchmark`
was already off in both arms). Not separated: `cudnn.deterministic` from the non-cuDNN half of
`use_deterministic_algorithms`, changed together. Under the **strong** comparator two of two
datasets tested are irreproducible where the reference comparator had one of seven, so
nondeterminism is more widespread under the tuned recipe, not less.

### Expected

- **E8 (fine-tuning)** may show a contamination effect where the probe arm shows none
  `[hypothesis]`. That would mean the estimand is regime-dependent, which is a result and is
  why the arm is run. It is the last experiment outstanding.

## 17. Failure modes and limitations

- **No patient-level interval, at any arm length, speaks to the choice of held-out corpus.**
  ECG-FM's pre-registered arm is a single corpus and ST-MEM's is two, but arm length is not
  the axis that matters: the bootstrap resamples patients *within* each dataset and never
  resamples the datasets, so a longer arm buys no between-corpus variability and in fact
  *tightens* the interval `[observed]` (E12, 0.0148 → 0.0109). Only exchanging the corpus
  shows it, and when we did — SPH, E7 — the comparator-free quantity moved by a factor of
  thirteen. **The primary interval's width is therefore not a statement about how precisely
  this effect is known**, and the pre-registered null should be read as a result about
  CODE-15% specifically.
- **Distribution shift is a competing explanation**, now constrained much harder than it was.
  CODE-15% differs from the in-corpus datasets on continent, care setting and prevalence. E11
  takes this from a comparison of two medians to a statement about all 21 pairs: distance
  anti-predicts advantage difference under every arm, and the least separable pair in the
  study has the fourth-largest advantage gap while the most separable has the smallest of all
  `[observed]`. Still one held-out corpus and one similarity measure, and identity AUROC is
  representational separability rather than clinical distance.
- **The comparator was weak in an arm-specific way**, and the estimand inherited it. This is
  reported as a finding, not a residual risk.
- ~~**Architecture and recipe move together** in the strong comparator.~~ **Resolved by E9**:
  the recipe carries 96% of the fall, architecture −0.0082, batch size +0.0053 `[observed]`.
- **Linear probes understate foundation models** relative to fine-tuning, which is what the
  benchmarks under audit mostly do. E8 addresses it.
- **Six classes, not native label sets.** Contamination concentrated elsewhere is invisible.
- **The benchmark itself double-counts records.** 423 bit-identical pairs span nominally
  distinct PhysioNet/CinC 2021 sources `[observed]`, all of them inside the in-corpus arm. The
  search sees only *aligned* duplication and provably cannot see the same patient recorded
  twice, so that count is a lower bound.
- **Δ reproduces no closer than ±0.0011, and that bound does not apply to Δ − Δ_placebo.**
  The comparator is not bit-reproducible on every dataset, and the tolerance propagates one
  dataset's spread through the six-dataset mean. It bounds **Δ**, which contains the
  comparator. It does *not* bound the comparator-free quantity once both arms share a
  comparator **fit** — the comparator is then absent from it entirely, and its uncertainty is
  the paired interval of E12. The tolerance itself is an estimate from three refits and is
  unstable by a factor of two between two independent runs (±0.0011 and ±0.0005); we keep the
  larger `[observed]`.
- **The held-out corpus shares a collection pipeline with SaMi-Trop**, which is named in
  HuBERT-ECG's repository listing.

## 18. Reproducibility

Every reported number traces to a committed artifact under `results/`, and every artifact
carries its provenance block. The paper's numbers are read out of those files rather than
retyped. `torch` is pinned exactly; splits are patient-disjoint and seeded; budgets are nested
by a single seeded permutation so smaller budgets are prefixes of larger ones.

**The pipeline is not bit-reproducible, and the size of that is measured rather than assumed.**
Refitting the supervised comparator three times in one process on one GPU with identical
seeds, Chapman returns macro-AUROC 0.965889 / 0.959279 / 0.963701 while PTB-XL returns the
same number three times to every digit `[observed]` (`results/e4/determinism_diag.json`).
cuDNN selects a nondeterministic convolution kernel for some tensor shapes and not others.
The estimand averages six in-corpus datasets, so one dataset's spread moves it by s/6:
**±0.0011**, below which no difference in Δ is interpreted. ECG-FM's headline
real-minus-placebo difference of +0.0010 is *inside* that tolerance and the paper says so.

Mechanical guards make claims durable rather than merely correct on the day:
`tests/test_retracted_claims.py` (no retracted claim reappears; no unfilled `\resultTODO`,
`\needscite` or `\verifyTODO` survives; no `TODO` in a printed bibliography field), the
arm-pairing and artifact-tracking guards above, and `run_placebo.py --self-check-against`,
which exits non-zero if the placebo harness fails to reproduce the real arm within the
measured tolerance.

## 19. Operationalization

Submission to TMLR via OpenReview, rolling. An arXiv preprint at gate **G2** rather than at
submission, because a rolling review is a long window in which to be scooped and TMLR permits
preprints. The ML4H four-page version stays at tag `ml4h-2026-findings`.

## 20. Definition of done

- [x] E1 map exists; non-disclosure rate computed and **zero**
- [x] Permutation control passes — the gate
- [x] Primary estimand computed with a matched placebo at every arm
- [x] Ceiling objection answered by equal-budget sweeps, not conceded
- [x] Paper compiles clean against the real venue class, zero unfilled markers
- [x] Retraction guard in place
- [x] **G1a** — ST-MEM encoder loads and embeds `[observed]` 2026-09-08
- [x] **G1b** — ST-MEM passes the permutation control on real embeddings `[observed]`
      2026-09-10, all five cells in [0.465, 0.512] (`results/e4/controls_st_mem.json`)
- [x] **G2** — E6 + E7 land with matched placebos `[observed]`: **E6 2026-09-11**, **E7
      2026-09-15**, every arm with its own placebo. ST-MEM's held-out arm is
      {CPSC-Extra, Georgia}; ECG-FM now has CODE-15% *and* SPH, jointly in the secondary
      widened arm. **The gate's literal text is met and its stated rationale is not — see
      the plan-divergence note below.** Whether that is enough to submit on is a judgement
      for the author, not a box this document may tick on his behalf
- [x] **G3** — E9 lands; the comparator claim is de-confounded `[observed]` 2026-09-12: the
      recipe carries 96%, with all four arms matched-placeboed
- [ ] **G4** — E8 fine-tuning arm lands
- [x] **G5** — paper restructured for TMLR `[observed]` 2026-09-09: built against the vendored
      official `tmlr.sty`, single column, Methods and all four figures moved into the body,
      appendix trimmed to the full map and the full survey. 17 pages, clean build
- [ ] **G6** — arXiv preprint (at G2, not G5)
- [x] Placebo self-check tolerance stated, justified and **enforced** `[observed]` 2026-09-11:
      ±0.0011, derived from the comparator's measured nondeterminism, asserted by
      `run_placebo.py --self-check-against`. The observed 2.9×10⁻⁴ discrepancy passes; the
      harness was always sound, the "identical by construction" claim was not
- [x] E10 near-duplicate audit and E11 matched-shift control land `[observed]` 2026-09-09/12
- [x] A licence chosen `[observed]` 2026-09-15: **MIT** for `scripts/`, `src/`, `tests/`;
      **CC BY 4.0** for `paper/` and `results/`; no data redistributed, each dataset's own
      terms recorded per dataset in `LICENSES.md`. Permissive because a restrictive licence
      on code implementing an argument about auditability is self-defeating. `LICENSE` names
      a copyright holder, so publishing the repository before acceptance would deanonymize
      the submission; the repository is private and `LICENSES.md` records the constraint
- [ ] The CC BY-NC constraint on reproducing the ST-MEM and HuBERT-ECG arms stated in the
      paper's code-availability note

## Plan divergence — G2's rationale, flagged not fixed

`PLAN.md` is foreign to this skill and has **not** been modified.

`PLAN.md` §8 makes G2 the submission bar and §10 gives its rationale: *"Reviewers read the
null as uninformative → Power is the answer: ≥2 models, ≥2 held-out datasets."* The
literal requirement is now met. **The rationale behind it is measurably wrong.**

A patient-level bootstrap resamples patients within each dataset and never resamples the
datasets, so adding a dataset to the held-out arm buys no between-corpus variability —
Var(mean over k) is (1/k²)·ΣVarᵢ, which shrinks in k. Measured: the same corpus and
comparator with one dataset added goes from interval width 0.0148 to 0.0109 `[observed]`
(`results/e12/corrected_ci.json`). A longer arm makes the null look **more** precise, which
is the opposite of the power G2 was asking for.

What actually answers the reviewer G2 anticipates is *exchanging* the corpus, not
lengthening the arm — and doing so moved the comparator-free quantity by a factor of
thirteen (E7). That is a genuine statement about how far the null generalises, and it is
less flattering than the one the plan expected.

This is a `PLAN.md` change and belongs to its author. Recommended: restate G2's rationale
in terms of corpus *exchange*, and decide explicitly whether the submission bar is the
literal gate (met) or the power it was meant to buy (partly met, in a direction that weakens
the null). Recorded here meanwhile.

## Reconciliation candidates

**RESOLVED 2026-09-15 — E7 landed.** Four arms (both comparators, each with a matched
placebo) plus the secondary widened arm. The driver defects noted below were fixed before it
ran, and the arm produced the study's only non-null comparator-free quantity.

**RESOLVED 2026-09-13 — E7's two defects are fixed and the arm is running (job 1905932).**
The comparator is now selectable and BOTH are run, because the freeze was against *selecting*
one after seeing the data and there is no selection if nothing is discarded — the same
treatment the primary estimand already gets. Every arm has a matched placebo, computed through
`run_placebo.load_placebo_predictions`, which with equal tags is exactly the real arm, so the
two cannot drift. `--out` is refused for a non-default comparator or for the placebo, so no
arm can overwrite another's artifact. `tests/test_arm_pairing.py` now knows this driver
produces an arm, and matches on the **estimand** rather than on the comparator alone: its
first version accepted the primary estimand's placebo as a control for the SPH gap, which is
the wrong control and read as a pass. Original finding, preserved because the reasoning is the
expensive part:

> E7 as implemented hardcoded `{"arch": "small", "recipe": "original", "batch_size": 32}` —
> the comparator the paper retracted its headline from, which E9 shows carries 96% of the
> spurious effect — and had no random-init estimand arm at all, only E4-parity controls. It
> was invisible to the pairing guard, which scanned only `run_probes.py` and `run_placebo.py`.

**OPEN — the original statement of the above, for reference.** `scripts/run_sph_replication.py`
exists, SPH is staged, and both models' `sph` embeddings (pretrained and random-init) are
already extracted `[observed]`. But the driver as written:

1. **uses the ORIGINAL comparator** — `{"arch": "small", "recipe": "original", "batch_size":
   32}` is hardcoded in its provenance block — which is the comparator the paper has retracted
   its headline from and which E9 now shows carries 96% of the spurious effect; and
2. **has no matched placebo.** It computes an advantage against a supervised baseline and E4-
   parity controls, but there is no random-init *estimand* arm, so its gap would be a real arm
   read without its own control. That is the exact error this study exists to name.

It is also invisible to `tests/test_arm_pairing.py`, which scans `run_probes.py` and
`run_placebo.py` invocations and does not know this third driver produces an arm at all.

**Question for the owner:** should E7 be run at the strong comparator with a matched placebo
(the same treatment every other arm gets), and the pairing guard extended to cover this
driver? No other answer is consistent with the rest of the project, but the driver was written
before the strong comparator existed and changing what it computes is a design decision, not a
bug fix.

**Plan divergence (PLAN.md is foreign — reported, not edited).** `PLAN.md` §5 budgets E10 at
~2 CPU-days on the assumption of an approximate nearest-neighbour index; the implementation is
an exhaustive exact search and ran in 1:46 `[observed]`. E9 is specified as one run; two were
needed to decompose recipe from batch size cleanly. Neither changes intent, so neither is
material — but §5's E7 entry does not mention the comparator or the placebo, which is how the
defect above survived to now.


**RESOLVED 2026-09-08 — ST-MEM keeps fewer records because its window is wider, and the
corruption it sees is real.** `[observed]`, jobs 1874684 / 1874816.

The loader's own drop log: ningbo has 34,905 raw records; `ecg_fm` drops 16, `st_mem` drops
79. ST-MEM's drop set is a strict superset. Every dropped record is 5000 samples at 500 Hz
(10 s) and every one is **already non-finite in the raw signal** — resampling invents nothing.

Which arm sees the corruption is decided entirely by the centre crop:

| | window, in 500 Hz-equivalent samples |
|---|---|
| ECG-FM — centre 2500 of 5000 | `[1250, 3750)` |
| ST-MEM — 2250 of 2500 at 250 Hz | `[250, 4750)` |

| record | non-finite samples | ecg_fm | st_mem |
|---|---|---|---|
| JS10765 | 1310–1369 | drop | drop |
| JS23588 | 1453–1472 | drop | drop |
| JS25458 | 1483–1535 | drop | drop |
| JS10890 | 224–276 | keep | drop |
| JS10951 | 618–620 | keep | drop |
| JS20330 | 771–880 | keep | drop |
| JS21617 | 158–311 | keep | drop |

Every shared drop is corrupted in the middle; every ST-MEM-only drop is corrupted in the
first ~2.5 seconds. Benign, and the ST-MEM arm is correct — but it has a consequence worth a
sentence in Limitations: **the narrow centre crop performs quiet quality control that the
wider one cannot.** ECG-FM's arm silently excludes corrupt signal regions that ST-MEM is
obliged to look at, so the two arms analyse slightly different data for a reason that has
nothing to do with either model.

> **A correction to how this was investigated.** The first test of this hypothesis reported
> it REJECTED. That was wrong, and not because the hypothesis was subtle: the test scanned
> the first 4,000 sorted ningbo records while every affected id is `JS10765` or higher, so it
> examined none of them. It was vacuous rather than negative. Recorded because a test that
> can only pass is worse than no test — it retired a correct hypothesis and sent the
> investigation after resampling instead.

**Related defect, independent of the cause:** the drop is logged at INFO and the embedding job
does not configure logging, so it emitted **no drop line at all**. A silent record drop in a
study about measurement validity is its own problem, and the paper's "nineteen records
(three Georgia, sixteen Ningbo)" figure is per-encoder, not global — it will need restating
per arm.


**The placebo self-check does not reproduce the real run exactly.**
`scripts/slurm/placebo_diag.sh` states that `--fm-tag ecg_fm` makes `run_placebo.py`
*"identical to `run_probes.py` by construction"* and that its output *"is the licence for
reading the real placebo."* Comparing the artifacts `[observed]`:

| | `results/e2/probes.json` | `results/e4/placebo_selfcheck.json` |
|---|---|---|
| gap | 0.07374205408489719 | 0.07403278289526517 |
| chapman advantage | 0.020260399060078316 | 0.022004771922286264 |

Six of seven datasets match to the last digit; **chapman differs**, and that propagates to the
gap. The placebo *conclusion* is unaffected — 0.0003 against a 97% reproduction — but the
claim of identity is false as written. Either the comparator is non-deterministic on that one
dataset (in which case the gate needs a stated, justified tolerance) or the two paths diverge
somewhere. **This is not resolved here and must not be resolved by weakening the gate's
wording.** Question for the author: re-run the self-check and diff, or accept a tolerance?

## Assumptions

- **`[assumption]`** PTB and INCART patient counts (~290 / ~32) are taken from Challenge 2021
  release notes, not measured from the staged tree — they are not staged yet.
- ~~ST-MEM's `encoder.pth` is fetchable~~ — **resolved 2026-09-08**: fetched (341 MB) and
  the encoder loads. 85.2M parameters, `(4, 12, 2250) -> (4, 768)`, finite, deterministic on
  a repeated forward pass; the random-init control is reproducible by seed and distinct from
  the pretrained weights (mean |difference| 0.858). No encoder tensor was left unpopulated,
  so the loader's half-loaded-checkpoint guard did not fire. `[observed]`, job 1873071/1873073.
- ~~ST-MEM's embedding dimension is 768, inferred from the architecture name~~ —
  **resolved 2026-09-08**: read directly off the authors' `st_mem_vit_base` factory, which
  passes `width=768`. Now `[observed]` from source rather than inferred.
- **Licensing, `[observed]` 2026-09-08 and newly recorded:** ST-MEM **and** HuBERT-ECG are
  both **CC BY-NC 4.0**; ECG-FM is MIT. Research use is permitted, but neither NC model's
  source or weights may be vendored into a released repository, which is why the ST-MEM
  loader imports from a user-supplied clone. This repository has **no licence of its own
  yet** — an open decision for the author, recorded in `docs/THIRD_PARTY.md` rather than
  resolved here, because a licence grants rights to other people.
- **`[assumption]`** The repository name `ml4h-contamination` is kept deliberately; this was
  my inference from the cost of renaming staged cluster paths, not a stated decision.
