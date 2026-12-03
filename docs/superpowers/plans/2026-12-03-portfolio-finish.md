# Portfolio Finish Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn this repo into a clean portfolio project that is also ready for a later CCRC abstract or journal paper, and then stop.

**Architecture:** Subtraction, not construction. Freeze the science, rewrite the README first so it defines which claims the repo makes, then cut tests and docs down to what supports those claims. The only new code is one small script that rebuilds the headline table and figure from saved results.

**Tech Stack:** Python 3.11, uv, pytest, matplotlib, LaTeX. SLURM on BlueHive for the two already-written jobs.

**Spec:** `docs/superpowers/specs/2026-12-03-portfolio-finish-design.md`. Read it first; its six "Done means" checks are the acceptance test for this plan.

> **Amended 2026-12-03:** the paper is out of scope, by the author's decision. No further
> work happens on `paper/`. Lines below about rebuilding or keeping it buildable no longer apply.

## Global Constraints

- **The science is frozen.** The only experiments allowed are E13 and E14, submitted once. A failed job gets one fix attempt, then is reported as unresolved.
- **Nothing new may follow from any result.** New questions go in the README's "Open questions" list and are not acted on.
- **No new guards, gates, or plan documents.** The only new test is `tests/test_headline.py`.
- **`CLAUDE.md` is binding on every cluster command.** Login node: `squeue`, `sacct`, `sbatch`, `ls`, `cat` of small files, small `scp`. Everything else goes through `srun` or `sbatch`. Poll no more often than every 10 minutes.
- **The cluster checkout is not updated while E13/E14 are queued or running.** They run the code at the commit they were submitted from.
- **Targets (2,500 test lines, 60 s, 500 words, 150 lines) are aims, not gates.**
- **Plain language** in everything the author must explain: define each term on first use, no number without a result file behind it.
- **Pushing, merging, deleting branches, and making the repo public need the author's OK each time.**
- Commit after each task. Commit messages end with the session's attribution line.

## Review Focus

Things the design implies but could go wrong unnoticed, most likely first. Each is pinned in the task named.

1. **`/scratch` was purged during nine idle weeks.** Expected: E13/E14 are dropped, nothing is restaged. (Task 0, Step 4)
2. **The test cut removes real protection.** Expected: three deliberate bugs in the core calculations each still fail the suite. (Task 2, Step 6)
3. **README numbers drift from the result files.** Expected: a test fails. (Task 1, Step 1)
4. **Preempted jobs never finish.** Expected: seven days after submission the result is reported as unresolved. (Task 4, Step 1)
5. **The pre-registration text changes in the move.** Expected: a diff against the tagged `PLAN.md` shows no changed lines. (Task 3, Step 2)

---

### Task 0: Freeze, check the cluster, submit E13 and E14 (M0)

**Files:**
- Create: `results/e8/*.json`, `results/diagnostics/finetune_collapse*.json` (copied from the cluster)
- Modify: `.gitignore` only if it blocks those files

**Produces:** tag `research-record`; job IDs for E13 and E14, written into the commit message.

- [ ] **Step 1: Tag.** `git tag research-record 87eeac1`. Everything deleted later is recoverable from this tag.
- [ ] **Step 2: Remove the seven extra worktrees.** For each path in `git worktree list` other than the main checkout: confirm `git -C <path> status --short` is empty, then `git worktree remove <path>`. If one is dirty, stop and ask. Do not delete the `fm/*` branches yet (Task 5).
- [ ] **Step 3: Reach the cluster.** `ssh bh3 hostname`. If it times out, ask the author to connect the VPN and continue with Task 1 meanwhile.
- [ ] **Step 4: Preflight, with `ls` only.** The project directory is `/scratch/<lab>/ecgcontam`. Find the repo checkout inside it and confirm four things exist: the checkout at commit `87eeac1` (`git log -1 --oneline`), the prepared datasets, the model checkpoints, and `results/e8/finetune_a2.json`.

  | Found | Do |
  |---|---|
  | All four | Steps 5 and 6 |
  | E8 files only | Step 5. Skip Step 6. E13/E14 are dropped; say so in the README's open questions. |
  | Nothing | Skip both. The E8 numbers are quoted from the tagged `PLAN.md`, labelled "result files lost". |

  Do not restage data or rebuild caches under any outcome.
- [ ] **Step 5: Copy the E8 results** with one `scp`: `finetune.json`, `finetune_placebo.json`, `finetune_a2.json`, `finetune_a2_placebo.json`, `a2_gate.json`, and `diagnostics/finetune_collapse*.json`. Check each is under 1 MB first.
- [ ] **Step 6: Submit, once.** Read the header of each script for its required environment variables. Submit `scripts/slurm/e13_determinism.sh`; submit `e14_budget_sweep.sh` three times with `ECGCONTAM_E14_BUDGET` set to 100, 300, 1000; submit `e14_assemble.sh` three times, each with `--dependency=afterok:<its sweep job>`. Record the seven job IDs.
- [ ] **Step 7: Commit** the E8 files and the job IDs.

### Task 1: README, abstract, and the headline script (M1)

**Files:**
- Create: `scripts/headline.py`, `tests/test_headline.py`, `ABSTRACT.md`, `docs/headline.png`
- Modify: `README.md` (full rewrite), `scripts/make_paper_figures.py` (`gaps` gains an output-path parameter)

**Produces:** `headline_rows() -> list[dict]`, each dict with keys `comparator`, `delta`, `placebo`, `difference`.

- [ ] **Step 1: Write the failing test.**

```python
# tests/test_headline.py
"""Protects: the four rows of the README's headline table."""
# Load scripts/headline.py the same way tests/test_figures.py loads its script.

def test_headline_rows_match_the_readme():
    headline_rows = _load("headline").headline_rows
    got = [(r["comparator"], round(r["delta"], 4), round(r["placebo"], 4))
           for r in headline_rows()]
    assert got == [
        ("SmallResNet1d, original recipe, batch 32", 0.0737, 0.0716),
        ("SmallResNet1d, strong recipe, batch 32",   0.0095, 0.0067),
        ("SmallResNet1d, strong recipe, batch 128",  0.0148, 0.0113),
        ("xresnet1d101, strong recipe, batch 128",   0.0066, 0.0056),
    ]
```

  If a value disagrees with the result file, the file is right: change the expected value and the README, not the file.
- [ ] **Step 2: Run it.** `uv run pytest tests/test_headline.py -q`. Expected: fails on import.
- [ ] **Step 3: Implement `scripts/headline.py`.** `headline_rows()` reads four pairs of files with the existing `_gap_ci(path, key)` from `make_paper_figures.py`: `e2/probes.json` + `e4/placebo.json`; `e2/probes_small_strong_b32.json` + `e4/placebo_small_strong_b32.json`; the `b128` pair; `e2/probes_xresnet1d101.json` + `e4/placebo_xresnet1d101.json`. `main()` prints the rows as a markdown table and writes `docs/headline.png` by calling `gaps(out=...)`. Change `gaps()` to accept `out: Path | None = None`, defaulting to today's behaviour.
- [ ] **Step 4: Run it.** Test passes; `uv run python scripts/headline.py` prints four rows and writes the PNG.
- [ ] **Step 5: Rewrite `README.md`,** about 500 words, with these sections in this order and nothing else:
  1. **The question** (three sentences: what a foundation model is, what contamination is, what was measured).
  2. **What happened** (the first result, the placebo, the table from Step 4, the figure).
  3. **The result** (the +0.0066 vs +0.0056 pair, the ±0.0011 noise floor, ST-MEM in two sentences).
  4. **Fine-tuning** (one paragraph, written as unresolved for now; Task 4 updates it).
  5. **Open questions** (a short list).
  6. **Reproduce** (`uv sync`, `uv run pytest -q`, `uv run python scripts/headline.py`).
  7. **What is where** (one line each: `src/`, `scripts/`, `results/`, `paper/`, `RETRACTIONS.md`, `docs/PREREGISTRATION.md`).

  State no test count. Use no number that `results/` cannot back.
- [ ] **Step 6: Write `ABSTRACT.md`,** 300 words, four labelled parts: Background, Methods, Results, Conclusion. Same numbers as the README.
- [ ] **Step 7: Interview test.** The author reads the README and explains each section back. Rewrite or cut any sentence they cannot explain. Repeat until none remain. This step needs the author; do not mark it done without them.
- [ ] **Step 8: Commit.**

### Task 2: Cut the tests (M2)

**Files:**
- Create: `RETRACTIONS.md` (draft)
- Delete: the 19 test files listed in Step 2
- Modify: every remaining file in `tests/`

- [ ] **Step 1: Save the retraction record first.** Copy the `what`, `why`, and `retracted_in` of all 12 `Retraction(...)` entries in `tests/test_retracted_claims.py` into a draft `RETRACTIONS.md`. Commit.
- [ ] **Step 2: Delete whole files,** in three commits, each message giving the reason:
  - *Cluster scripts that have run and will not run again:* `test_embed_sbatch_env`, `test_slurm`, `test_stage_scripts`, `test_stage_scripts_cwd`, `test_stage_challenge2021_parallel`, `test_verify_staging`, `test_finalize_challenge2021`, `test_extract_dispatch`, `test_extract_labels_only`, `test_code15_shards`, `test_code15_verifiers`, `test_lib_challenge2021`, `test_lib_code15`, `test_sph_lib`, `test_self_check`.
  - *Submission packaging and prose guards:* `test_paper_build`, `test_retracted_claims`, `test_artifacts_are_tracked`.
  - *A superseded experiment:* `test_label_fraction`.
- [ ] **Step 3: Trim the rest.** A test stays only if (a) a wrong answer in a core calculation would make it fail, or (b) it is the one smoke test of a loader or model. Remove tests of argument parsing, refusal to overwrite files, environment variables, error-message wording, and regressions pinned to a specific past bug in a script. Line aims:

  | File | Now | Aim | Keeps |
  |---|---|---|---|
  | `test_stats` | 527 | 350 | patient-level bootstrap, operand order, paired interval |
  | `test_arm_pairing` | 234 | 234 | every real arm has a matching placebo |
  | `test_scoring`, `test_linear_probe`, `test_corpora` | 467 | 467 | scoring, probe, the contamination map |
  | `test_controls` | 292 | 150 | permutation control |
  | `test_label_budget` | 373 | 120 | absolute budgets; raises when a dataset cannot meet one |
  | `test_baseline` | 242 | 120 | minimum-steps floor, forward shape |
  | `test_finetune` | 736 | 150 | recipe values, step floor, one training smoke test |
  | `test_datasets`, `test_dataset_registry` | 783 | 210 | one load per dataset, patient-disjoint splits |
  | `test_registry`, `test_embed`, `test_st_mem` | 1,112 | 240 | input contract per model, placebo differs from real |
  | `test_run_probes`, `test_run_placebo` | 859 | 100 | pinned dataset lists, placebo default model |
  | `test_sph` | 725 | 80 | SPH stays out of the primary dataset lists |
  | `test_near_duplicates`, `test_matched_shift`, `test_prediction_cache`, `test_figures` | 1,230 | 220 | one behaviour test each |
  | `test_identity`, `test_preprocess`, `test_labels`, `test_serialize` | 378 | 250 | as they are, lightly trimmed |

- [ ] **Step 4: Label.** Each remaining file's first line is a docstring starting `Protects:` and naming the calculation or claim.
- [ ] **Step 5: Speed.** `uv run pytest -q --durations=10`. Aim: under 60 s. Lower bootstrap replicate counts or data sizes inside slow tests where the assertion does not depend on them. Never loosen an assertion to gain speed.
- [ ] **Step 6: Prove the suite still bites.** Make each change below, run the suite, confirm at least one failure, then revert it:
  1. Swap the two operands of the gap in `src/ecgcontam/stats/estimand.py`.
  2. Make the bootstrap in `src/ecgcontam/stats/bootstrap.py` resample records instead of patients.
  3. Let `src/ecgcontam/sampling.py` silently cap a budget a dataset cannot meet instead of raising.

  If a change passes unnoticed, restore the test that caught it from the tag. Record the three results in the commit message.
- [ ] **Step 7: Commit.** `git diff --stat research-record -- tests | tail -1` goes in the message.

### Task 3: Cut the docs (M3)

**Files:**
- Create: `docs/PREREGISTRATION.md`
- Modify: `RETRACTIONS.md`, `PLAN.md`, `DONE_STATE.md`
- Delete: `docs/superpowers/plans/2026-08-26-ecg-pretraining-contamination.md`

- [ ] **Step 1: Finish `RETRACTIONS.md`.** One page. One short entry per retraction with four labelled lines: *Claimed*, *Wrong because*, *Caught by*, *Fixed in* (commit). If two of the 12 entries are the same claim, merge them and say how many distinct claims there were. The README links here.
- [ ] **Step 2: Move the pre-registration.** Copy section 6 of the tagged `PLAN.md` (from `## 6. Pre-registration` to the line before `## 7.`) into `docs/PREREGISTRATION.md` under a three-line header saying what it is and that it is unedited. Check: `diff <(git show research-record:PLAN.md | sed -n '/^## 6\. /,/^## 7\. /p' | sed '$d') <(sed -n '/^## 6\. /,$p' docs/PREREGISTRATION.md)` prints nothing.
- [ ] **Step 3: Replace `PLAN.md`** with at most 150 lines: two sentences on what the project is now, a link to the spec, and the six milestones as a checklist.
- [ ] **Step 4: Regenerate `DONE_STATE.md`** by invoking the `done-state` skill against the new `PLAN.md`, asking for at most 150 lines.
- [ ] **Step 5: Delete the August plan.** It remains at the tag.
- [ ] **Step 6: Commit.**

### Task 4: Results in, reproduction checked (M4)

**Files:**
- Create: `results/e13/*.json`, `results/e14/*.json`
- Modify: `README.md`, `ABSTRACT.md`, `paper/main.pdf`

- [ ] **Step 1: Check the jobs** with one `sacct` for the seven IDs. If any are still pending or running, stop and wait, checking no more than every 10 minutes. If a job failed, read its log, make one fix, resubmit once. Seven days after the Task 0 submission, or after a second failure, whatever is missing is reported as unresolved.
- [ ] **Step 2: Copy the result files** with one `scp` and commit them.
- [ ] **Step 3: Read them by the rules in `docs/PREREGISTRATION.md`** ("Pre-committed reading" under E13 and under E14) and replace the README's fine-tuning paragraph with one of:

  | Outcome | The paragraph says |
  |---|---|
  | +0.0142 is inside E13's measured tolerance | It is within run-to-run noise. No claim is made. |
  | Larger than noise, and shrinks toward +0.001 at equal budgets | It was a dataset-size effect. Fine-tuning shows no contamination signal. |
  | Larger than noise, and stays near +0.014 at all three budgets | The result depends on the training regime. Reported as a finding, not the headline. |
  | Mixed across budgets | Reported as mixed, with the three numbers. |
  | Jobs dropped or unfinished | Unresolved, with the reason. |

  Update `ABSTRACT.md` to match. Do not propose a follow-up experiment.
- [ ] **Step 4: Clean-clone check.** Clone the repo into the session scratchpad, then `uv sync && uv run pytest -q && uv run python scripts/headline.py`. Expected: tests pass, and the printed table equals the README's.
- [ ] **Step 5: Rebuild the paper once.** `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`. If LaTeX is not installed locally, say so and leave the PDF as it is.
- [ ] **Step 6: Commit.**

### Task 5: Ship (M5)

- [ ] **Step 1: Walk the six "Done means" checks** in the spec. For each, record the command run or the file shown and the result.
- [ ] **Step 2: Ask the author** for three decisions: merge `feat/contamination-pipeline` into `main`, delete the `fm/*` branches, and whether to make the repo public.
- [ ] **Step 3: Do what was approved.** Open the pull request, merge, `git tag v1.0`, push the tags.
- [ ] **Step 4: Stop.** The project is finished. Anything further is a new project, starting with the CCRC's answer about a venue.
