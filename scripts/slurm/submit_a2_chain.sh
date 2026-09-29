#!/usr/bin/env bash
# The A2 chain: gate -> evaluator (nonzero on fail) -> 8 fleet -> assembly.
# Identical structure to A1's, which is the point: the gate did not move.
set -euo pipefail
cd /scratch/maktas2/ml4h-contamination
EXP="ALL,ECGCONTAM_DATA=/scratch/maktas2/ecgcontam,ECGCONTAM_RESULTS=/scratch/maktas2/ecgcontam/results"
A2ENV="ECGCONTAM_E8_CLIP=1.0,ECGCONTAM_E8_LR=5e-4,ECGCONTAM_E8_ENCODER_DIV=20"
T=/scratch/maktas2/tmp

GATE=$(sbatch --parsable --export="$EXP" \
  -p preempt --qos=preempt --gres=gpu:H100:1 --requeue -c 8 --mem=96G \
  -t 06:00:00 -J a2-gate -o $T/a2-gate-%j.out --wrap="bash $T/a2_gate.sh")
echo "gate: $GATE"

EVAL=$(sbatch --parsable --dependency=afterok:$GATE \
  --export="$EXP,GATE_STEM=a2_gate" \
  -p interactive -c 1 --mem=4G -t 00:15:00 -J a2-gate-eval \
  -o $T/a2-eval-%j.out --wrap="bash $T/evaluate_gate.sh")
echo "evaluator: $EVAL (afterok:$GATE)"

FLEET=""
for DS in ptbxl cpsc cpsc_extra chapman ningbo georgia; do
  J=$(sbatch --parsable --dependency=afterok:$EVAL \
    --export="$EXP,$A2ENV,ECGCONTAM_E8_DATASET=$DS" \
    -o /scratch/maktas2/ml4h-contamination/slurm-e8a2-$DS-%j.out \
    scripts/slurm/e8_finetune.sh)
  echo "  $DS: $J"
  FLEET="$FLEET:$J"
done

C_REAL=$(sbatch --parsable --dependency=afterok:$EVAL \
  --export="$EXP,$A2ENV,ECGCONTAM_E8_DATASET=code15,ECGCONTAM_E8_ARM=real" \
  -o /scratch/maktas2/ml4h-contamination/slurm-e8a2-code15-real-%j.out \
  scripts/slurm/e8_finetune.sh)
echo "  code15 real: $C_REAL"

C_PLAC=$(sbatch --parsable --dependency=afterok:$C_REAL \
  --export="$EXP,$A2ENV,ECGCONTAM_E8_DATASET=code15,ECGCONTAM_E8_ARM=placebo" \
  -o /scratch/maktas2/ml4h-contamination/slurm-e8a2-code15-placebo-%j.out \
  scripts/slurm/e8_finetune.sh)
echo "  code15 placebo: $C_PLAC (afterok:$C_REAL)"

FLEET="$FLEET:$C_REAL:$C_PLAC"

ASM=$(sbatch --parsable --dependency=afterok${FLEET} --export="$EXP" \
  -p interactive -c 16 --mem=32G -t 06:00:00 -J a2-assemble \
  -o $T/a2-assemble-%j.out --wrap="bash $T/a2_assemble.sh")
echo "assembly: $ASM"
