# Plan

This project measured whether ECG foundation models look better on datasets they were
pretrained on. The science is finished and frozen; what remains is finishing it as a
clean portfolio project that could later become an abstract or journal paper through
the CCRC.

- **What "done" means, and why:** [the design](docs/superpowers/specs/2026-12-03-portfolio-finish-design.md)
- **The steps:** [the implementation plan](docs/superpowers/plans/2026-12-03-portfolio-finish.md)
- **What was committed to before each experiment:** [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md)
- **The earlier plan** (a journal submission to TMLR, 519 lines): `git show research-record:PLAN.md`

## The one rule

No new experiments, with one exception. E13 and E14 were written and committed before
this plan and never submitted. They run once. A failed job gets one fix attempt. Nothing
new may follow from their result.

## Milestones

- [ ] **M0 Freeze.** Tag `research-record` (done). Remove stale worktrees (done, one
      left with uncommitted files). Copy the E8 results from the cluster and submit E13
      and E14 (waiting on cluster access).
- [ ] **M1 README.** README, abstract and `scripts/headline.py` (done). The author
      explains each README section back; anything they cannot explain is rewritten or cut.
- [x] **M2 Tests.** 761 tests in 4 min 32 s became 201 tests in 33 s. Three planted bugs
      checked; one gap found and closed.
- [ ] **M3 Docs.** `RETRACTIONS.md`, `docs/PREREGISTRATION.md`, this file, `DONE_STATE.md`.
- [ ] **M4 Reproduce.** E13 and E14 results into the README; clean-clone check; rebuild
      the paper PDF once.
- [ ] **M5 Ship.** Walk the six "done" checks, merge to `main`, tag `v1.0`, stop.
