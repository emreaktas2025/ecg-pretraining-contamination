# Finishing this as a portfolio project — design

**Date:** 2026-12-03 · **Status:** awaiting approval · **Replaces:** the TMLR plan in `PLAN.md`

> **Amended 2026-12-03:** the paper is out of scope, by the author's decision. No further
> work happens on `paper/`. Lines below about rebuilding or keeping it buildable no longer apply.

## Why

This is no longer a TMLR submission. It is a portfolio piece first, and it may later
become an abstract or journal paper through the CCRC. So it has to be right for both:
clean enough to show anyone, and complete enough that a later submission starts from
this repo without redoing anything. A reader with five minutes should conclude three
things about its author:

1. They do rigorous ML research and catch their own mistakes.
2. They write efficient code, with no ceremony.
3. They make judgment calls like a senior research engineer.

And the author must be able to explain every claim in it without notes.

## The loop, and the rule that ends it

Every result so far created more work: the fine-tuning run (E8) diverged, which led to
fix A1, which failed, which led to fix A2, which led to two more experiments (E13, E14).
Each mistake also added a permanent guard, which is how 3,500 lines of research code
ended up under 13,700 lines of tests.

**The rule: the science is frozen, with one exception.** E13 and E14 are already written
and committed but were never submitted. They run once, in the background, because they
answer the one question the project left open (is the fine-tuning result real, noise, or
a dataset-size effect?). Their limits:

- Submitted once, at M0. Read using the rules written in `PLAN.md` before the run.
- A failed job gets one fix attempt. If it fails again, the result is reported as
  unresolved and work continues.
- Nothing new may follow from the result, whatever it is.

Beyond that: no new experiments, no new guards. The remaining work is cutting and
explaining. Anything interesting found along the way goes into an "Open questions" list
and is not acted on.

## Done means

All six are checkable. When all six are true, the project is finished.

1. **README and abstract:** a README of about 500 words, one figure, one table, stating
   the finding, the mistake that nearly got published, and what caught it. Plus a
   300-word structured abstract (Background, Methods, Results, Conclusion) in
   `ABSTRACT.md`, which is the thing to show the CCRC.
2. **Interview test:** the author reads the README and explains each claim back. Any
   sentence that fails is rewritten or cut.
3. **Tests:** about 2,500 lines (from 13,700), running in under 60 seconds (from 4.5
   minutes). Every remaining test file starts with one line saying what it protects.
4. **Reproduction:** one command rebuilds the headline table and figure from the saved
   result files. No GPU, no cluster.
5. **Honesty:** `RETRACTIONS.md`, one page, lists every claim that was wrong, how it was
   caught, and what it cost. The fine-tuning result is reported as whatever E13 and E14
   show, or as unresolved if they did not finish.
6. **Shipped:** merged to `main`, tagged `v1.0`, leftovers removed.

## Not doing

- Any submission work now. Choosing a venue and reshaping the paper for it is a separate,
  later project, started only once the CCRC says what it wants.
- Any experiment other than E13 and E14.
- Rewriting the paper. It is rebuilt once so the PDF matches its source, and it stays
  buildable so a later submission can start from it.
- Refactoring `src/` beyond deleting code that nothing uses.

## Must not happen

- Hiding mistakes. The retraction record stays, as a page a person can read.
- Overselling. The fine-tuning number (+0.0142) is not called a contamination effect
  unless E13 and E14 support that under the rules written before they ran.
- Losing what a journal would ask for. The result files, the scripts that produced
  them, and the text of every pre-registration stay in the repo.
- New process. No new plan documents, gates, or guards beyond this page.

## Approaches considered

| | What | Why not |
|---|---|---|
| **A. Prune in place** (chosen) | One repo. Cut tests and docs down to what supports the README. | — |
| B. Freeze and add a front door | Leave everything, add a new README on top. | `tests/` still shows 13,700 lines. The efficiency claim is never made. |
| C. Extract a clean core repo | New minimal repo linking back to this one. | Most work, and it reads as hiding the mess. |

A was chosen by Claude after the author asked to move to planning. The cut itself, with a
reason for each category, is the evidence of judgment.

## Milestones

One working session each. In order. Each has an exit check.

| | Work | Exit check |
|---|---|---|
| **M0 Freeze** | Tag the current state `research-record` so nothing cut is lost. Copy the E8 result files from the cluster and submit E13 and E14 (needs the VPN). Remove the seven stale worktrees. | Tag exists. E8 files are in the repo. Jobs are queued. |
| **M1 README** | Rewrite the README first, because it decides which claims the repo makes, and so which tests and results matter. Draft `ABSTRACT.md` from it. | Interview test passes (Done #2). |
| **M2 Tests** | Copy the 12 retraction entries into a draft `RETRACTIONS.md` first, since their only home is a test file about to be deleted. Keep tests that protect a README claim or a core calculation. Delete tests of cluster scripts, submission packaging, and prose. | Suite passes, about 2,500 lines, under 60 s. |
| **M3 Docs** | Finish `RETRACTIONS.md`. Move the pre-registration text out of `PLAN.md` into `docs/PREREGISTRATION.md` word for word, then replace `PLAN.md` with a short pointer to this page. Regenerate `DONE_STATE.md` short with `/done-state`. | `PLAN.md` and `DONE_STATE.md` are each under 150 lines (today: 519 and 861). |
| **M4 Reproduce** | Pull the E13 and E14 results and add their one paragraph to the README and abstract. Confirm the figure script works from a clean clone. Rebuild the paper PDF once. | Done #4 passes from a fresh clone. |
| **M5 Ship** | Merge, tag `v1.0`, walk the six Done checks. | All six true. Stop. |

## Calls made by Claude (correct any of these)

- **E13 and E14 run once, and nothing else does.** Changed after the author said GPU
  time is available; the scripts already existed.
- **The pre-registration text is moved, not rewritten.** A journal reviewer would want
  to see it exactly as it was committed.
- **README before cuts.** It defines what is load-bearing.
- **The paper stays as written.** It never included the fine-tuning arm; it names
  fine-tuning as a limitation, which is still true.
- **SLURM and staging scripts stay in the repo, untested.** They are the record of how
  the results were produced. Their tests go.
- **Old `fm/*` branches are deleted only with the author's OK** at M0.
- **Targets (2,500 lines, 60 s, 500 words) are aims, not gates.** Missing one by a
  little does not reopen the milestone.

## Left to the builder

Which individual tests survive within each kept category, the README's wording, and the
layout of `RETRACTIONS.md`.

## Facts this plan rests on (measured 2026-12-03)

- `src/`: 3,529 lines. `tests/`: 13,700 lines, 761 tests, all passing, 4 min 32 s.
- The README says 652 tests and five retractions; the repo has 761 and 12.
- `results/e8/` is not in this checkout. The cluster was unreachable (VPN).
- The paper's source was edited after its PDF was last built.
