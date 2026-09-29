#!/usr/bin/env bash
# Submit the A1 chain: evaluator (afterok gate) -> 8 fleet jobs -> assembly.
# Every link is afterok, so a failed gate leaves everything downstream as
# DependencyNeverSatisfied and nothing trains at scale.
set -euo pipefail
cd /scratch/maktas2/ml4h-contamination
GATE_JOB=2008549
EXP="ALL,ECGCONTAM_DATA=/scratch/maktas2/ecgcontam,ECGCONTAM_RESULTS=/scratch/maktas2/ecgcontam/results"
T=/scratch/maktas2/tmp

EVAL=$(sbatch --parsable --dependency=afterok:$GATE_JOB --export="$EXP" \
  -p interactive -c 1 --mem=4G -t 00:15:00 -J a1-gate-eval \
  -o $T/a1-eval-%j.out --wrap="bash $T/a1_evaluate_gate.sh")
echo "evaluator: $EVAL (afterok:$GATE_JOB)"

FLEET=""
for DS in ptbxl cpsc cpsc_extra chapman ningbo georgia; do
  J=$(sbatch --parsable --dependency=afterok:$EVAL \
    --export="$EXP,ECGCONTAM_E8_DATASET=$DS,ECGCONTAM_E8_CLIP=1.0" \
    -o /scratch/maktas2/ml4h-contamination/slurm-e8a1-$DS-%j.out \
    scripts/slurm/e8_finetune.sh)
  echo "  $DS: $J"
  FLEET="$FLEET:$J"
done

C_REAL=$(sbatch --parsable --dependency=afterok:$EVAL \
  --export="$EXP,ECGCONTAM_E8_DATASET=code15,ECGCONTAM_E8_ARM=real,ECGCONTAM_E8_CLIP=1.0" \
  -o /scratch/maktas2/ml4h-contamination/slurm-e8a1-code15-real-%j.out \
  scripts/slurm/e8_finetune.sh)
echo "  code15 real: $C_REAL"

C_PLAC=$(sbatch --parsable --dependency=afterok:$C_REAL \
  --export="$EXP,ECGCONTAM_E8_DATASET=code15,ECGCONTAM_E8_ARM=placebo,ECGCONTAM_E8_CLIP=1.0" \
  -o /scratch/maktas2/ml4h-contamination/slurm-e8a1-code15-placebo-%j.out \
  scripts/slurm/e8_finetune.sh)
echo "  code15 placebo: $C_PLAC (afterok:$C_REAL)"

FLEET="$FLEET:$C_REAL:$C_PLAC"

ASM=$(sbatch --parsable --dependency=afterok${FLEET} --export="$EXP" \
  -p interactive -c 16 --mem=32G -t 06:00:00 -J a1-assemble \
  -o $T/a1-assemble-%j.out --wrap="bash $T/a1_assemble.sh")
echo "assembly: $ASM (afterok${FLEET})"
