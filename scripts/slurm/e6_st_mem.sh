#!/usr/bin/env bash
#SBATCH --job-name=e6-st-mem
# DO NOT write `--partition=h100,gpu` here. BlueHive rejects every
# multi-partition submission with "Invalid qos specification", with or
# without an explicit --qos, because h100 and gpu each carry their own
# partition QOS and the job cannot hold both. Verified 2026-09-09 with
# `sbatch --test-only`: `-p h100`, `-p gpu`, `-p h100 --qos=h100` and
# `-p gpu --qos=gpu` all validate; every `-p h100,gpu` form fails. To use
# the A100s instead, change this line to `--partition=gpu --qos=gpu` --
# nothing here is H100-specific, the comparator trains in plain fp32 with
# no autocast, bf16, flash-attention or torch.compile anywhere in src/ or
# scripts/, so an A100 costs wall-clock and nothing else. On 2026-09-09 it
# was not worth it: --test-only put a fresh h100 job at 2026-09-13T01:25
# and the same job on gpu at 2026-09-14T03:33.
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
# 96G, not the 200G this asked for until 2026-09-09. MEASURED, not guessed:
# the memory-dominant step in run_probes.py is compute_baseline_predictions
# doing `np.load(prepared_signals)` and then `signals[train_idx]`, a fancy-index
# copy of the 80% train split, one dataset at a time. On the largest dataset:
#
#   ecg_fm/code15   file 14.40 GB   peak RSS after the split copy  25.36 GB
#   st_mem/code15   file 12.96 GB   peak RSS after the split copy  22.83 GB
#
# Everything else is small -- the embeddings are 368 MB, the cached per-dataset
# predictions a few tens of MB -- so with torch, the CUDA host context and
# sklearn the realistic peak is ~32 GB and 96G is a 3x margin. The old 200G
# came from job 1824213 (f3-probe-b112, 158 GB), a differently shaped job with
# 56 CPUs; that number was never re-derived for this one.
#
# THIS IS NOT COSMETIC. `sbatch --test-only` on 2026-09-09, same partition,
# same GPU, same 8 CPUs:  200G -> starts 09-15T08:38;  128G -> 09-14T02:56;
# 96G -> 09-13T10:25, and below 96G nothing further is gained. Over-requesting
# memory bought a three-day queue and nothing else.
#SBATCH --mem=96G
# 20h, not the ~12h this needs on an H100 (controls are cached and skipped;
# the reference arm at this comparator took 6:15, its placebo 3:52). The
# margin is what makes a slower GPU survivable if the partition is ever
# switched, and a TIMEOUT here costs the whole run -- nothing in
# run_probes.py checkpoints, the per-dataset predictions live in memory
# until the single JSON is written at the end.
#SBATCH --time=20:00:00
# E6 -- the second model, and the first held-out arm with more than one dataset.
#
# WHY THIS EXPERIMENT EXISTS. The pre-registered null is currently reported on
# ONE model whose held-out arm contains ONE dataset. A patient-level bootstrap
# over an arm of size one captures within-dataset sampling error and no
# between-dataset variability at all, so a narrow interval there is partly
# structural. The reviewer question it cannot answer is "how would you have
# detected an effect if there were one?" (A second held-out dataset does not
# fix the bootstrap: it still never resamples datasets. The retraction record, 5.)
#
# ST-MEM answers it with no new data. corpora.py records it, from its own paper:
#
#     in-corpus  chapman, ningbo, code15      (pretrained on)
#     held-out   cpsc_extra, georgia          (verified absent)
#
# Two datasets on the held-out side, and a second model, from a checkpoint and
# five embedding runs. That is gate G2 in the original plan -- the submission bar.
#
# WHY --only-model st_mem. run_probes.py iterates every mapped, eligible,
# runnable model, so without this it would recompute ecg_fm's full-label arm:
# hours of H100 spent reproducing a committed artifact. The flag only narrows;
# the default is still every model, which is what produced the paper's
# reference arms.
#
# THE PLACEBO IS NOT OPTIONAL AND IS NOT AN AFTERTHOUGHT. It runs in the same
# job, immediately after, at identical settings. A real arm read without its own
# control is the exact error this study exists to name -- under the weak
# comparator the real arm reports +0.0737 with a CI excluding zero and the
# placebo reproduces 97% of it. Three flags matter and all three must be st_mem:
#   --fm-tag st_mem_randinit   the untrained encoder's embeddings
#   --baseline-tag st_mem      the comparator trains on ST-MEM's OWN prepared
#                              signals (250 Hz x 9 s), not ECG-FM's. Getting
#                              this wrong would compare arms that saw different
#                              inputs.
#   --model st_mem             the map row supplying the partition
#
# GATE G1b. The permutation control gates the paper: if permuted labels score
# above chance on ST-MEM embeddings, no ST-MEM number may be reported. It is
# part of run_controls.py, run first here so its output is the licence for
# everything after it.
#
# SUBMIT WITH:
#   sbatch --export=ALL,ECGCONTAM_DATA=/scratch/$USER/ecgcontam,\
#          ECGCONTAM_RESULTS=/scratch/$USER/ecgcontam/results \
#          -o /scratch/$USER/ecgcontam/results/logs/e6_%j.out \
#          scripts/slurm/e6_st_mem.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/scratch/maktas2/uv-cache
export HF_HOME=/scratch/maktas2/hf-cache
export TMPDIR=/scratch/maktas2/tmp
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"
echo "data=$ECGCONTAM_DATA results=$ECGCONTAM_RESULTS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

STATUS="$ECGCONTAM_RESULTS/e2/e6_st_mem.status"
mkdir -p "$(dirname "$STATUS")"
echo "started $(date -Is)" > "$STATUS"

echo "=========== G1b: negative controls on ST-MEM embeddings ==========="
echo "=========== permutation control GATES everything below ==========="
# Skip if the artifact already exists. The controls are ~72 min of pure CPU
# (measured, job 1874850) and re-running them after a downstream crash burns
# that hour again while an H100 sits idle. Deleting the file is the way to
# force a re-run -- the gate is the ARTIFACT, not the act of recomputing it.
CONTROLS="$ECGCONTAM_RESULTS/e4/controls_st_mem.json"
if [ -s "$CONTROLS" ]; then
    echo "G1b already passed: $CONTROLS exists. Delete it to force a re-run."
    echo "controls skipped (already passed) $(date -Is)" >> "$STATUS"
else
    uv run python scripts/run_controls.py --only-model st_mem \
        --datasets chapman ningbo code15 cpsc_extra georgia \
        --out controls_st_mem.json || {
            echo "controls FAILED -- no ST-MEM number may be reported" | tee -a "$STATUS"
            exit 1
        }
    echo "controls done $(date -Is)" >> "$STATUS"
fi

echo "=========== E6 REAL ARM: ST-MEM, strong comparator ==========="
uv run python scripts/run_probes.py \
    --only-model st_mem \
    --arch xresnet1d101 --recipe strong --batch-size 128 \
    --out probes_st_mem_xresnet1d101.json
echo "real done $(date -Is)" >> "$STATUS"

echo "=========== E6 PLACEBO: random-init ST-MEM, identical settings ==========="
uv run python scripts/run_placebo.py \
    --fm-tag st_mem_randinit \
    --baseline-tag st_mem \
    --model st_mem \
    --arch xresnet1d101 --recipe strong --batch-size 128 \
    --out placebo_st_mem_xresnet1d101.json
echo "placebo done $(date -Is)" >> "$STATUS"

echo "=========== DONE ==========="
echo "complete $(date -Is)" >> "$STATUS"
