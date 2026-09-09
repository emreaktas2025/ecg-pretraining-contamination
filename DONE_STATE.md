# DONE_STATE — ml4h-contamination

> **Done-state version:** 2 · **Last synchronized:** 2026-09-08
> **Plan of record:** `PLAN.md` (v2) · `docs/superpowers/plans/2026-08-26-ecg-pretraining-contamination.md`
> — both external, read-only.

<!-- done-state-sync
PLAN.md 2ff16a298507dac5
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
tests/                512 tests, including tests/test_retracted_claims.py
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

512 tests `[observed]` (`uv run pytest -q`, 2026-09-08). The suite asserts properties, not
just outputs — that a count budget is equal across datasets of very different size, that a
budget a dataset cannot meet is an error rather than a silent cap, that a small budget starves
the comparator *without* `min_steps`, that the one-cycle schedule uses the realised step
count, that every real arm in a sweep script has a placebo at identical settings, and that no
retracted claim has reappeared anywhere in the repository.

## 15. Outputs and artifacts

- **`paper/main.tex`** — the TMLR submission, `jmlr` class
- **`results/e1/summary.json`** — the map, with `unstated_rate` and E2 eligibility
- **`results/e2/`, `results/e4/`** — probes and matched placebos at every comparator and budget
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

### Expected

- **E6 (ST-MEM)** is expected to yield a second model with a **two-dataset held-out arm**
  ({cpsc_extra, georgia} against {chapman, ningbo}) from data already staged `[expected]`,
  basis: `corpora.py` records those cells as verified-absent and `results/e1/summary.json`
  already reports `st_mem: true` for E2 eligibility.
- **E7 (PTB + INCART)** is expected to take ECG-FM's held-out arm from one dataset to three
  `[expected]`, basis: ECG-FM's paper states it excluded both for sampling rate, which is what
  "verified absent" means here. Whether their six-class overlap supports scoring is a gate,
  not an assumption.
- **E8 (fine-tuning)** may show a contamination effect where the probe arm shows none
  `[hypothesis]`. That would mean the estimand is regime-dependent, which is a result and is
  why the arm is run.
- Near-duplicate detection (E10) has **not** been run `[observed]` — no result exists under
  `results/`.

## 17. Failure modes and limitations

- **One held-out dataset, for now.** The held-out arm contains a single corpus, so the
  bootstrap captures within-dataset sampling error but no between-dataset variability, and a
  narrow interval here is partly structural. E6 and E7 are the fix and together they are the
  **submission bar** (`PLAN.md` §8, gate G2).
- **Distribution shift is a competing explanation.** CODE-15% differs from the in-corpus
  datasets on continent, care setting and prevalence. The identity probes constrain this
  without resolving it: identity decodes at 0.9361 within the in-corpus arm and 0.9461 across
  the held-out boundary, +0.0100 against a 5.8-point performance gap `[observed]` — on 6
  cross-arm pairs against 15, suggestive rather than conclusive.
- **The comparator was weak in an arm-specific way**, and the estimand inherited it. This is
  reported as a finding, not a residual risk.
- **Architecture and recipe move together** in the strong comparator. E9 separates them.
- **Linear probes understate foundation models** relative to fine-tuning, which is what the
  benchmarks under audit mostly do. E8 addresses it.
- **Six classes, not native label sets.** Contamination concentrated elsewhere is invisible.
- **The held-out corpus shares a collection pipeline with SaMi-Trop**, which is named in
  HuBERT-ECG's repository listing.

## 18. Reproducibility

Every reported number traces to a committed artifact under `results/`, and every artifact
carries its provenance block. The paper's numbers are read out of those files rather than
retyped. `torch` is pinned exactly; splits are patient-disjoint and seeded; budgets are nested
by a single seeded permutation so smaller budgets are prefixes of larger ones.

Two mechanical guards make claims durable rather than merely correct on the day:
`tests/test_retracted_claims.py` (no retracted claim reappears; no unfilled `\resultTODO`,
`\needscite` or `\verifyTODO` survives; no `TODO` in a printed bibliography field) and the
sweep-invariant tests (every real arm has a placebo at identical settings).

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
- [ ] **G1b** — ST-MEM passes the permutation control on real embeddings *(embedding array
      1873076 running: st_mem x {chapman, cpsc_extra, georgia, ningbo})*
- [ ] **G2** — E6 + E7 land with matched placebos: held-out arm ≥2 datasets for ≥2 models
      *(this is the submission bar)*
- [ ] **G3** — E9 recipe-only comparator lands; the comparator claim is de-confounded
- [ ] **G4** — E8 fine-tuning arm lands
- [ ] **G5** — paper restructured for TMLR: method back in the body, figures back in the body
- [ ] **G6** — arXiv preprint (at G2, not G5)
- [ ] Placebo self-check reproduces the real estimand exactly, or its tolerance is stated and
      justified — see Reconciliation candidates
- [ ] A licence chosen for this repository, and the CC BY-NC constraint on reproducing the
      ST-MEM and HuBERT-ECG arms stated in the paper's code-availability note

## Reconciliation candidates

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
