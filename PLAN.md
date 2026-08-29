# Pretraining Contamination in ECG Foundation Models

**Target:** ML4H 2026, **Findings track**, 4 pages + unlimited appendix, non-archival.
**Deadline:** 2026-09-10, 11:59 PM AoE. **Internal freeze: 2026-09-08.**
**Plan written:** 2026-08-26. **Days available: 15.**

---

## 1. The claim

> The 2026 wave of ECG foundation-model benchmarks evaluates models on datasets those
> models were pretrained on. We quantify how much of the reported advantage survives
> when evaluation is restricted to genuinely held-out data, and we show that frozen
> ECG-FM embeddings linearly encode dataset identity.

Two findings, one paper:

- **F1 (contamination map).** A verifiable audit of which public ECG datasets sit inside
  which foundation model's pretraining corpus, and therefore which published benchmark
  numbers are in-corpus rather than held-out.
- **F2 (it matters).** Performance split by in-corpus vs. held-out, plus dataset-identity
  probes on frozen embeddings, showing the gap is not cosmetic.

F1 alone is a short paper. F1 + F2 is the paper.

## 2. Why this is defensible and not out of the blue

**The sibling modality already did it.** [Stress-Testing EEG Foundation Models for Clinical
Decoding: Dataset Identity and Targeted Negative Controls](https://arxiv.org/html/2607.24519v1)
(2026-07) ran exactly this analysis for EEG and found dataset identity decodable at
AUROC 1.000 at PCA-50, while the actual clinical target decoded at 0.528. A randomly
initialized encoder *beat* the pretrained one by 9 pp on cross-population transfer.

We are porting a published, reviewer-legible protocol to a modality where nobody has run
it — and where the dataset ecosystem is *more* entangled than EEG's, because of PhysioNet
Challenge pooling. That framing is the paper's shield: it is not a novel method we are
asking reviewers to trust, it is a known method applied where it was needed and skipped.

**The benchmark wave skipped it.** Four ECG-FM benchmark papers in the last twelve months
— [OpenECG](https://arxiv.org/pdf/2503.00711), [Reality Check](https://arxiv.org/html/2509.25095v1),
[Holistic Benchmark](https://arxiv.org/html/2601.21830v1) (2026-01),
[FOUND-AF](https://arxiv.org/html/2608.03597v1) (2026-08) — and none audit
pretraining/evaluation overlap. The lane is crowded on *accuracy* and empty on *validity*.

## 3. Established facts

**Confirmed from primary sources (2026-08-26):**

| Fact | Source |
|---|---|
| ECG-FM pretrains on 1,405,625 samples from **PhysioNet 2021 v1.0.3 + MIMIC-IV-ECG v1.0** | [ECG-FM paper](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12530324/) |
| PhysioNet 2021 v1.0.3 **is** CPSC, CPSC-Extra, PTB-XL, Georgia, Ningbo, Chapman (PTB and INCART excluded for sampling rate) | ECG-FM paper, [Challenge 2021](https://physionet.org/content/challenge-2021/1.0.3/sources/) |
| ECG-FM evaluates on MIMIC-IV-ECG — **which is in its own pretraining set** — split by patient only | ECG-FM paper |
| ECG-FM excluded UHN-ECG from pretraining deliberately, and says so | ECG-FM paper |
| PhysioNet 2021 totals 131,149 annotated recordings across nine databases | [CinC2021-134](https://www.physionet.org/files/challenge-2021/1.0.2/papers/CinC2021-134.pdf) |

**The consequence, stated plainly:** PTB-XL, CPSC, Chapman, and Georgia are the standard
ECG-FM evaluation benchmarks. All four are inside ECG-FM's pretraining corpus. ECG-FM is
not being sloppy — its paper is transparent about this and it deliberately held out UHN.
The failure is downstream, in benchmark papers that compare models on PTB-XL without
accounting for who pretrained on PTB-XL.

**To verify in E1 (do not assert until checked):**

- HuBERT-ECG's pretraining composition. Reported as 9.1M ECGs / 164 conditions; the
  medRxiv full text 403s to automated fetch, so pull the PDF manually. Expect substantial
  public-pool overlap but **do not claim it before reading the dataset table.**
- ECGFounder, ST-MEM (188,480 ECGs), MERL (MIMIC-IV-ECG waveform+report) corpora.
- Which specific model/benchmark pairs in the four benchmark papers are in-corpus.

## 3.1 The held-out set — the design decision E2 depends on

E2 is undefined unless a genuinely held-out dataset exists. If every public ECG corpus is
inside PhysioNet 2021, there is no "out" column and the primary estimand cannot be formed.

**Resolution: CODE-15%.** 345,779 exams from 233,770 patients, collected by the Telehealth
Network of Minas Gerais across 800+ Brazilian municipalities, 2010–2016, 400 Hz, with
143,328 exams providing clean 10-second segments. Openly available on
[Zenodo](https://doi.org/10.5281/zenodo.4916206). It is **not** among PhysioNet 2021's nine
databases, whose sources are Chinese (CPSC, Ningbo, Chapman), German (PTB-XL), and American
(Georgia).

This also buys a second axis: CODE-15% is a different continent, a different care setting
(telehealth screening, not hospital), and a different decade mix. If the held-out drop is
large, distributional distance is a competing explanation for contamination and we must say
so. E3's identity probes are what separate the two, which is why E3 is not optional.

**Verification required in E1:** confirm CODE/CODE-15% appears in no surveyed model's
pretraining corpus. If any model pretrained on it, that model is excluded from E2 rather
than the design being changed.

## 3.2 Common label space

Datasets do not share a label vocabulary: Challenge sources are SNOMED-CT coded, PTB-XL
ships diagnostic superclasses, CODE-15% ships six abnormality flags.

**Resolution: the six CODE-15% classes**, since they are the binding constraint and all six
appear in the Challenge scored set — 1dAVb, RBBB, LBBB, SB, AF, ST. Every dataset is mapped
into this six-label multi-label space via SNOMED-CT. Records with no positive label are
retained as all-negative; they are not dropped.

Consequence to state in the paper: we measure contamination on six common rhythm and
conduction classes, not on each benchmark's full native label set. This narrows scope and
must appear in Limitations. It also makes every number comparable across six datasets,
which the full-label alternative does not.

## 4. Research questions

- **RQ1.** For each (model, benchmark) pair in the recent ECG-FM benchmarking literature,
  is the benchmark inside the model's stated pretraining corpus?
- **RQ2.** Does the reported advantage over a supervised baseline shrink on held-out
  datasets relative to in-corpus ones?
- **RQ3.** Do frozen embeddings linearly encode *dataset identity*, and does that
  decodability exceed decodability of the clinical label?

RQ1 is bookkeeping and cannot fail. RQ2 and RQ3 are the empirical risk.

## 5. Experiments

### E1 — Contamination map *(no compute; 2 days)*
Read the dataset section of every model paper and every benchmark paper. Build one table:
rows = models, columns = public ECG datasets, cells ∈ {pretrained-on, evaluated-on, both,
neither, unstated}. **"Unstated" is a finding, not a gap** — report the rate of
non-disclosure as a transparency result.

*Output:* Table 1. This is the paper's spine and it exists before any GPU runs.

### E2 — Held-out vs. in-corpus performance *(H100; 3 days)*
Frozen-embedding linear probes for each model on each dataset, in the §3.2 six-class space.
Compare against a supervised baseline trained per-dataset. Partition results
by the E1 map.

**Baseline (amended 2026-08-29, R27).** The baseline is `SmallResNet1d`, a small,
deliberately ordinary CNN — NOT `xresnet1d101` as an earlier draft of this section said.
Task 8 specified an ordinary, untuned reference on purpose: its job is to be plain and
reproducible, and section 7's objection table already committed to reporting it per
dataset so readers can compare against published numbers. The estimand is a DIFFERENCE
of advantages, so a uniformly weaker baseline largely cancels between the arms — but the
paper must describe what actually ran, and reviewers will ask.

**Models (checkpoints confirmed available 2026-08-26):**

| Model | Checkpoint | Pretraining corpus | Native fs |
|---|---|---|---|
| ECG-FM (90.9M, wav2vec2.0) | [`wanglab/ecg-fm`](https://huggingface.co/wanglab/ecg-fm) | PhysioNet 2021 v1.0.3 + MIMIC-IV-ECG v1.0 | 500 Hz |
| HuBERT-ECG base | [`Edoardo-BS/hubert-ecg-base`](https://huggingface.co/Edoardo-BS/hubert-ecg-base) | 9.1M ECGs — **composition to verify in E1** | 100 Hz |

Additional models are added only if their checkpoint loads and their corpus is documented.
A model whose corpus cannot be verified is reported in Table 1 as `unstated` and excluded
from E2 — it is never guessed at.

**Datasets:** in-corpus = PTB-XL, CPSC, CPSC-Extra, Chapman, Ningbo, Georgia.
Held-out = CODE-15%. MIMIC-IV-ECG is in-corpus for ECG-FM and *possibly* held-out for
HuBERT-ECG; if E1 confirms that asymmetry it becomes a second contrast at no extra cost.

*Primary estimand, pre-registered:* mean advantage over baseline on in-corpus datasets
minus mean advantage on held-out datasets. Positive = contamination inflates reported gains.

*Output:* Figure 1.

### E3 — Dataset-identity probes *(H100 + interactive; 2 days)*
Port the EEG protocol directly:
1. Linear probe to separate dataset pairs from frozen embeddings; **PCA-50** before probing.
2. Compare against decodability of the clinical label under the *same* pipeline.
3. Report both as AUROC on the same axes.

*Output:* Figure 2. The headline number is `AUROC(dataset identity)` vs.
`AUROC(diagnosis)` for the same embeddings.

### E4 — Negative controls *(cheap; 1 day)*
Non-negotiable; the EEG paper's credibility rests on these and so does ours:
- **Random-init encoder.** Same architecture, untrained weights. If it matches pretrained,
  pretraining is not what is being measured.
- **Label permutation.** Probes must collapse to chance.
- **Patient-level aggregation.** Aggregate predictions per patient, not per record.
  *(Records-per-patient inflates any record-level split; MIMIC-IV-ECG's median is 2 with a
  long tail. Split by patient everywhere, including inside probe cross-validation.)*

*Output:* Appendix table. One line in the main text.

## 6. Pre-registration

Committed before any E2/E3 number is looked at:

- Primary estimand is E2's in-corpus-minus-held-out advantage gap. Everything else is
  secondary or descriptive.
- Held-out set is fixed by the E1 map **before** running E2. No moving a dataset between
  columns after seeing results.
- All splits are patient-disjoint. Probe CV is grouped by patient.
- Bootstrap CIs at the patient level, b = 2,000.
- **Pre-committed null result:** if the E2 gap CI covers zero, the paper reports that as
  the finding and leads with E1 + E3. It does not get re-cut into a different estimand.

Write this section into the submission itself. Findings reviewers reward it and it costs
about 80 words.

## 7. Paper shape (4 pages)

| | |
|---|---|
| §1 Intro | The benchmark wave, and the question it skipped. ½ page |
| §2 The map | Table 1 + the PhysioNet-2021 pooling mechanism. ¾ page |
| §3 Method | Probes, controls, splits. Short — cite the EEG protocol. ½ page |
| §4 Results | Figure 1, Figure 2, controls in one line. 1½ pages |
| §5 Limitations & what to do | Reporting standard: state your pretraining corpora; report in/out-of-corpus separately. ¾ page |

Three exhibits maximum. Everything else goes to the appendix, which is unlimited.

## 8. Schedule

| Dates | Work | Gate |
|---|---|---|
| Aug 26–28 | E1 contamination map; pull all model papers | **Table 1 exists.** If overlap is negligible, stop and re-plan — this is the kill gate |
| Aug 28–29 | Data staging, env setup, model checkpoints | Embeddings extract for one model end-to-end |
| Aug 30–Sep 1 | E2 probes + baselines | Figure 1 draft |
| Sep 1–2 | E3 identity probes | Figure 2 draft |
| Sep 2–3 | E4 controls | Controls pass, or the result is withdrawn |
| Sep 3–6 | Write full draft | Complete 4 pages, not a skeleton |
| Sep 6–8 | Revise, appendix, anonymize, LaTeX template | **Internal freeze Sep 8** |
| Sep 9–10 | Buffer, OpenReview submission | Submitted with a day to spare |

**The Aug 28 gate is real.** If E1 shows the overlap is small or the corpora are too
under-documented to map, that is a two-day loss, not a fifteen-day one. Do not proceed to
E2 on the assumption the map will look how we expect.

## 9. Compute

Fits comfortably in the CIRC envelope; nothing here is close to the caps.

- **Embedding extraction + baselines:** `h100` QOS, `node=1` (the only cap), 5-day wall.
  Frozen forward passes over ~200k ECGs is hours, not days. Run models as an array.
- **Probes, PCA, bootstrap:** `interactive`, 24 cores / 128 GB / 12 h. This is the binding
  constraint but probes are cheap. **Do not request 32 cores on interactive** — it parks as
  `QOSMaxCpuPerUserLimit` with no error.
- **Near-duplicate detection**, if E1 warrants it: CPU-heavy and resumable, so `preempt`
  (uncapped, ~50 nodes, 2-day wall) rather than `standard`. Checkpoint it.
- **Stage all data to `/scratch`, never `$HOME`.** Home is over soft quota on a 5-day
  clock; scratch has ~985 GB free.

## 10. Risks

| Risk | Mitigation |
|---|---|
| E1 shows little overlap | Aug 28 kill gate. Fall back to the reproducibility study |
| Pretraining corpora under-documented | Non-disclosure rate becomes a reported transparency finding |
| E2 gap CI covers zero | Pre-committed: report the null, lead with E1 + E3 |
| Checkpoints unavailable or won't load | Check availability on **day 1**, before anything else. Drop models rather than slip |
| Scooped between now and Sep 10 | Findings is non-archival with no exclusivity, so a preprint on submission day costs nothing. Low risk over 15 days |
| Reviewers read it as an attack on ECG-FM | It is not — ECG-FM disclosed its corpus and held out UHN. Say so explicitly in §1. The finding is about downstream benchmark practice |

## 11. Out of scope

Named so they don't creep in:

- Pretraining any model.
- Proposing a new architecture or a decontaminated foundation model.
- A new benchmark suite.
- Anything requiring URMC or institutional data.
- Any claim about a model whose pretraining corpus we could not verify from its paper.

## 12. Logistics

- **Reciprocal reviewer:** one author must register to review ≥3 papers at submission, or
  risk desk rejection. Settle who, this week.
- ML4H 2026 LaTeX template ([Overleaf](https://www.overleaf.com/latex/templates/machine-learning-for-health-ml4h-2026-template/sqgwhtyswgcy)),
  anonymized. Submission via OpenReview.
- Declare track (Findings), general area — **Models and Methods** — and subject areas.
- Findings is non-archival: arXiv preprint is permitted after acceptance and concurrent
  submission is allowed, so this does not burn a later archival venue.
