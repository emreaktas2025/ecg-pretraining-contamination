#!/usr/bin/env bash
# An amendment's gate, as a SLURM exit code. GATE_STEM picks which one
# (a1_gate, a2_gate); the criterion itself is identical by design, since a
# gate that moved between amendments would not be a gate.
#
# The gate criterion is already code (gate_a1 in diag_finetune_collapse.py, pinned
# against all eight unamended curves). This turns its verdict into an exit status
# so the amended fleet can hang off it with --dependency=afterok: a FAILED gate
# leaves every downstream job as DependencyNeverSatisfied and nothing trains.
# The alternative -- afterok on the gate JOB -- would pass on any job that merely
# ran, including one whose loss diverged exactly as before.
#
# GATES ON CODE-15% ONLY, both arms, because that is the criterion committed in
# docs/PREREGISTRATION.md before any of this ran. Ningbo is reported and deliberately
# not gated on: its placebo diverged under the unamended recipe and its real arm
# did not, so it is evidence, not the pre-registered bar. Widening the gate here
# after the fact would be exactly the move the pre-registration exists to stop.
set -euo pipefail
cd /scratch/maktas2/ml4h-contamination
module load python3/3.11.0
export PATH="$HOME/.local/bin:$PATH"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"

uv run python - <<'PY'
import json
import os
import sys

root = os.environ["ECGCONTAM_RESULTS"] + "/diagnostics"
verdicts = {}
stem = os.environ.get("GATE_STEM", "a1_gate")
for arm, name in (("real", f"{stem}.json"),
                  ("placebo", f"{stem}_placebo.json")):
    try:
        payload = json.load(open(f"{root}/{name}"))
    except FileNotFoundError:
        print(f"GATE FAIL: {name} was never written -- the gate run did not "
              f"reach {arm}")
        sys.exit(2)
    for row in payload["datasets"]:
        g = row.get("gate_a1") or {}
        verdicts[(row["dataset"], arm)] = g
        print(f"{row['dataset']:8} {arm:8} passes={g.get('passes')!s:5} "
              f"rise={g.get('worst_rise_ratio', float('nan')):.2f}"
              f"@{g.get('worst_rise_epoch')} "
              f"final/min={g.get('final_over_min', float('nan')):.2f} "
              f"(min {g.get('min_loss', float('nan')):.4f} -> final "
              f"{g.get('final_loss', float('nan')):.4f})")

required = [("code15", "real"), ("code15", "placebo")]
missing = [k for k in required if k not in verdicts]
if missing:
    print(f"GATE FAIL: no verdict for {missing} -- code15 is the "
          f"pre-registered bar and it did not run")
    sys.exit(3)

failed = [k for k in required if not verdicts[k].get("passes")]
if failed:
    print(f"GATE FAIL: {failed} still diverge under {stem}. The "
          f"escalation rule in docs/PREREGISTRATION.md decides what follows -- this "
          f"script does not choose it. The amended fleet will NOT run.")
    sys.exit(1)

for ds, arm in sorted(verdicts):
    if (ds, arm) not in required and not verdicts[(ds, arm)].get("passes"):
        print(f"NOTE: {ds}/{arm} did not pass, and is not part of the "
              f"pre-registered gate. It must be reported, not gated on.")

print(f"GATE PASS: code15 trains stably under {stem} in both arms. The "
      f"amended "
      "fleet is cleared to run. This says nothing about AUROC or about the "
      "estimand, by design.")
PY
