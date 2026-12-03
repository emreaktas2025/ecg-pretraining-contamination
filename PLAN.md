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

- [x] **M0 Freeze.** Tag `research-record`. Stale worktrees removed (one left with
      uncommitted files). E8 results copied. E13 and E14 turned out to have run already
      on 2026-09-30; their results were copied, not rerun.
- [ ] **M1 README.** README, abstract and `scripts/headline.py` (done). The author
      explains each README section back; anything they cannot explain is rewritten or cut.
- [x] **M2 Tests.** 761 tests in 4 min 32 s became 201 tests in 33 s. Three planted bugs
      checked; one gap found and closed.
- [x] **M3 Docs.** `RETRACTIONS.md`, `docs/PREREGISTRATION.md`, this file, `DONE_STATE.md`.
- [x] **M4 Reproduce.** E13 and E14 results are in the README; clean-clone check passes.
      The paper is out of scope.
- [ ] **M5 Ship.** Walk the six "done" checks, merge to `main`, tag `v1.0`, stop.
