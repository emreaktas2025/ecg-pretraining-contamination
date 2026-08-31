#!/usr/bin/env bash
# Build fairseq_signals and stage the ECG-FM checkpoint. Run ONCE, in an allocation.
#
# CIRC prohibits heavy work on the login node; this refuses to run there.
#   srun -p interactive -c 8 --mem=32G -t 02:00:00 bash scripts/slurm/setup_ecgfm.sh
#
# $HOME is at 21/25 GB hard limit (ecgtds/.venv is 5.4G, ~/.cache is 9.4G), so
# EVERY cache and artifact here is redirected to /scratch. Writing to $HOME would
# push the account over its hard limit and break the ecgtds work in flight.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "REFUSING: no SLURM_JOB_ID -- this looks like a login node." >&2
  echo "  srun -p interactive -c 8 --mem=32G -t 02:00:00 bash scripts/slurm/setup_ecgfm.sh" >&2
  exit 1
fi

REPO=/scratch/maktas2/ml4h-contamination
export UV_CACHE_DIR=/scratch/maktas2/uv-cache
export HF_HOME=/scratch/maktas2/hf-cache
export TMPDIR=/scratch/maktas2/tmp
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$TMPDIR"

module load python3/3.11.0
module load git/2.50.1
export PATH="$HOME/.local/bin:$PATH"
echo ">> uv $(uv --version)"

cd "$REPO"

echo ">> [1/6] uv sync (project venv, on /scratch)"
uv sync 2>&1 | tail -3

TORCH_BEFORE=$(uv run python -c "import torch;print(torch.__version__)")
echo ">> torch before fairseq install: $TORCH_BEFORE"
if [[ "$TORCH_BEFORE" != 2.2.2* ]]; then
  echo "ERROR: expected torch 2.2.2*, got $TORCH_BEFORE -- the pin did not hold" >&2
  exit 1
fi

echo ">> [2/6] clone fairseq-signals"
mkdir -p vendor
if [[ ! -d vendor/fairseq-signals/.git ]]; then
  git clone --depth 1 https://github.com/Jwoo5/fairseq-signals vendor/fairseq-signals
else
  echo "   already cloned"
fi

echo ">> [3/6] install fairseq_signals into the project venv"
# NOTE: fairseq-signals lists `torch` UNPINNED in install_requires. torch 2.2.2 is
# already installed and satisfies it, so this must not upgrade -- asserted below.
uv pip install --editable ./vendor/fairseq-signals 2>&1 | tail -5

echo ">> [4/6] build cython extensions"
(cd vendor/fairseq-signals && uv run python setup.py build_ext --inplace 2>&1 | tail -5)

echo ">> [5/6] assert the toolchain did not move"
TORCH_AFTER=$(uv run python -c "import torch;print(torch.__version__)")
echo "   torch after: $TORCH_AFTER"
if [[ "$TORCH_AFTER" != "$TORCH_BEFORE" ]]; then
  echo "ERROR: fairseq install moved torch $TORCH_BEFORE -> $TORCH_AFTER" >&2
  echo "  This is exactly what the pin exists to prevent. Not proceeding." >&2
  exit 1
fi
uv run python -c "import fairseq_signals; print('   fairseq_signals OK:', fairseq_signals.__file__)"

echo ">> [6/6] stage the ECG-FM checkpoint (pretrained, NOT the finetuned one)"
export CKPT_DIR=/scratch/maktas2/ecgcontam/checkpoints
mkdir -p "$CKPT_DIR"
if [[ ! -f "$CKPT_DIR/mimic_iv_ecg_physionet_pretrained.pt" ]]; then
  uv run python - <<'PY'
import os
from huggingface_hub import hf_hub_download
for f in ("mimic_iv_ecg_physionet_pretrained.pt", "mimic_iv_ecg_physionet_pretrained.yaml"):
    p = hf_hub_download("wanglab/ecg-fm", f, local_dir=os.environ["CKPT_DIR"])
    print("   downloaded", p, os.path.getsize(p), "bytes")
PY
else
  echo "   already staged"
fi
ls -la "$CKPT_DIR"

echo ">> DONE. Toolchain intact at $TORCH_AFTER."
