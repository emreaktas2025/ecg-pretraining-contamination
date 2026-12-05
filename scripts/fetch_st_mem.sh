#!/usr/bin/env bash
# Fetch what E6 (ST-MEM) needs: the authors' repository and the ENCODER-ONLY
# checkpoint. Run once, on the cluster, before submitting any ST-MEM job.
#
# WHY THIS IS A SCRIPT AND NOT A DEPENDENCY. ST-MEM is CC BY-NC 4.0
# (VUNO Inc.). Research use is permitted; vendoring the source into this
# repository is not, because this project releases its code and copying CC BY-NC
# source in would encumber the whole release. So the encoder is imported from a
# clone that lives OUTSIDE this repo, and ECGCONTAM_STMEM_REPO points at it.
# See the licence notes in README.md.
#
# WHICH CHECKPOINT. The authors publish two. Take the ENCODER-ONLY one. The
# other bundles the masked-autoencoder decoder, which is the reconstruction head
# and is not part of the representation this study probes. Loading it would put
# decoder tensors into `unexpected` and, worse, invites the assumption that a
# checkpoint which "loaded fine" loaded the right thing.
#
# CIRC POLICY. This is a single-file transfer plus a git clone -- tier 1, so it
# may run on the login node. If the download turns out to be large or slow,
# wrap it: ssh bh3 'srun -p interactive -c 2 --mem=4G -t 00:20:00 <this script>'.
# See CLAUDE.md.
set -euo pipefail

DEST="${1:-/scratch/$USER/ecgcontam}"
REPO_DIR="$DEST/third_party/ST-MEM"
CKPT_DIR="$DEST/checkpoints"
CKPT="$CKPT_DIR/st_mem_vit_base_encoder.pth"

# Google Drive ids, read off the repository README on 2026-09-08.
ENCODER_ID="1E7J-A1HqWa2f08T6Sfk5uWk-_CFJhOYQ"
# Deliberately recorded but NOT used, so nobody has to go looking for it and
# guess which is which:
# FULL_MODEL_ID="14nScwPk35sFi8wc-cuLJLqudVwynKS0n"   # encoder + decoder. NOT this one.

mkdir -p "$REPO_DIR" "$CKPT_DIR"

# CIRC compute nodes do not carry git on PATH; the login node does not either.
# It is a module (git/2.50.1 as of 2026-09-08). Load it if git is missing rather
# than assuming an environment, so this script works from a login shell, an
# srun step, and an sbatch job alike.
if ! command -v git >/dev/null 2>&1; then
    if command -v module >/dev/null 2>&1; then
        module load git 2>/dev/null || true
    fi
fi
command -v git >/dev/null 2>&1 || {
    echo "ERROR: git is not available and \`module load git\` did not provide it." >&2
    echo "Try: module avail git" >&2
    exit 127
}

echo "=== 1/2  ST-MEM source (CC BY-NC 4.0, kept outside this repository) ==="
if [ -d "$REPO_DIR/.git" ]; then
    echo "already cloned: $REPO_DIR"
else
    git clone --depth 1 https://github.com/bakqui/ST-MEM "$REPO_DIR"
fi
test -f "$REPO_DIR/models/encoder/st_mem_vit.py" \
    || { echo "ERROR: clone does not contain models/encoder/st_mem_vit.py" >&2; exit 1; }

echo
echo "=== 2/2  encoder-only checkpoint ==="
if [ -f "$CKPT" ]; then
    echo "already present: $CKPT"
elif command -v gdown >/dev/null 2>&1; then
    gdown --id "$ENCODER_ID" -O "$CKPT"
else
    cat >&2 <<EOF
gdown is not installed, and Google Drive files of this size usually require an
interactive confirmation that curl cannot complete on its own.

Either:
    uv pip install gdown && $0 $DEST
or download it by hand and place it at:
    $CKPT
from:
    https://drive.google.com/file/d/$ENCODER_ID/view

This is the ENCODER-ONLY file. Do not substitute the encoder+decoder one.
EOF
    exit 1
fi

echo
echo "=== done. Export these before running any ST-MEM job: ==="
echo "  export ECGCONTAM_STMEM_REPO=$REPO_DIR"
echo "  export ECGCONTAM_STMEM_CHECKPOINT=$CKPT"
echo
echo "Then run gate G1 of the original plan -- the encoder must load AND pass the"
echo "permutation control before any ST-MEM number may be reported."
