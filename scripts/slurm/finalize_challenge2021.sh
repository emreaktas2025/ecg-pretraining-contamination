#!/bin/bash
# STAGE 2 of the two-stage Challenge 2021 v1.0.3 staging pipeline (see
# submit_stage_challenge2021.sh, which submits this via
# `--dependency=afterok:<stage 1 array job id>` so it only runs once EVERY
# group task in stage 1 has succeeded). Stage 1 (stage_challenge2021.sh, an
# ~90-task SLURM array, one task per (source, group)) fetches and verifies
# each group individually; this single, non-array job then does the
# EXISTING per-source work that predates the per-group refactor:
#   - refuses to touch a source at all unless every one of that source's
#     group tasks actually succeeded (group_markers_present,
#     lib_challenge2021.sh) -- an aggregate whole-source .hea/.mat count
#     that merely LOOKS complete is not trusted on its own, because a
#     still-running sibling group task could make an in-progress count
#     look deceptively close to correct;
#   - re-verifies the WHOLE source directory (.hea/.mat counts match
#     one-to-one, no stray HTML mirror fragment survived) via
#     verify_hea_mat_pairing and verify_no_html_mirror -- the SAME two
#     functions stage_challenge2021.sh's verify_and_mark calls per group,
#     just scoped here to the whole source, so the two stages'
#     verification logic cannot drift apart from each other. They are
#     called directly (not via verify_and_mark's own touch) so PTB-XL's
#     metadata copy, below, can run BETWEEN the count check and the
#     html-mirror check -- see the ordering note at the loop's call site;
#   - writes the per-source `.staging_complete` marker ONLY after all of
#     the above (including, for ptbxl, the metadata copy) passes;
#   - copies in PTB-XL's native ptbxl_database.csv EXACTLY ONCE (this job
#     is not an array -- it runs a single time, so the ptbxl branch of its
#     per-source loop executes at most once per invocation, unlike the old
#     per-source array where each source ran in its own task) and BEFORE
#     the source marker is written -- a source is not "staging complete"
#     if this required copy failed, even with every .hea/.mat present.
#
# ECGCONTAM_CHALLENGE_SOURCES (lib_challenge2021.sh's filter_sources) still
# works exactly as before, now scoping which sources THIS job finalises
# (default: all six) -- e.g. for an ad hoc rerun of just one source's
# finalisation after fixing a group manually.
set -euo pipefail
# See stage_challenge2021.sh for why SLURM_SUBMIT_DIR (not `dirname "$0"`)
# is authoritative here: sbatch copies this script to a spool path before
# running it.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
# shellcheck source=scripts/slurm/lib_challenge2021.sh
source "scripts/slurm/lib_challenge2021.sh"

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "error: SLURM_JOB_ID is unset -- run this on a compute node via" \
         "sbatch/srun, not directly on a login node" >&2
    exit 1
fi

# Controller Ruling R24 (see stage_challenge2021.sh): ECGCONTAM_DATA is
# REQUIRED, not defaulted, and is the SAME variable
# ecgcontam.datasets.registry.data_root() and stage_challenge2021.sh both
# read -- staging and loading (and the two staging stages) must never
# silently diverge onto different directories.
if [ -z "${ECGCONTAM_DATA:-}" ]; then
    echo "error: ECGCONTAM_DATA is unset. This is where every staged" \
         "dataset lives -- ecgcontam.datasets.registry.DATASETS reads the" \
         "SAME variable when the real pipeline later loads what this" \
         "script finalises. There is no safe cluster-wide default; set" \
         "it before running this script, e.g." \
         "export ECGCONTAM_DATA=/scratch/\$USER/ecgcontam" >&2
    exit 1
fi

# Route everything off $HOME -- see stage_challenge2021.sh's identical
# comment; $HOME on this cluster is already at 21.17 GB of a 25 GB hard
# limit.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ECGCONTAM_DATA/.cache/uv}"
export HF_HOME="${HF_HOME:-$ECGCONTAM_DATA/.cache/huggingface}"
export TMPDIR="${TMPDIR:-$ECGCONTAM_DATA/.cache/tmp}"
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$TMPDIR"

DEST_ROOT="${CHALLENGE2021_ROOT:-$ECGCONTAM_DATA/challenge2021}"
case "$DEST_ROOT" in
    "$HOME"|"$HOME"/*)
        echo "error: CHALLENGE2021_ROOT=$DEST_ROOT is under \$HOME; all" \
             "staged data must live under /scratch, never \$HOME" >&2
        exit 1
        ;;
esac

# Same manifest stage 1 read from -- see stage_challenge2021.sh's identical
# comment on why both stages read the same file rather than each deriving
# their own group set.
MANIFEST="${CHALLENGE2021_GROUP_MANIFEST:-$ECGCONTAM_DATA/challenge2021/.manifest_groups.tsv}"
if [ ! -f "$MANIFEST" ]; then
    echo "error: group manifest not found at $MANIFEST -- stage 1" \
         "(stage_challenge2021.sh) must run first via" \
         "submit_stage_challenge2021.sh, which writes this file before" \
         "submitting either stage" >&2
    exit 1
fi
ENTRIES=()
while IFS= read -r line; do
    [ -n "$line" ] && ENTRIES+=("$line")
done < "$MANIFEST"
if [ "${#ENTRIES[@]}" -eq 0 ]; then
    echo "error: group manifest at $MANIFEST is empty -- nothing to" \
         "finalise; regenerate it via submit_stage_challenge2021.sh" >&2
    exit 1
fi

SOURCES=()
while IFS= read -r pair; do
    SOURCES+=("$pair")
done < <(challenge_source_pairs)

SOURCE_FILTER="${ECGCONTAM_CHALLENGE_SOURCES:-}"
if ! SELECTED_TEXT=$(filter_sources "$SOURCE_FILTER" "${SOURCES[@]}"); then
    exit 1
fi
SELECTED_SOURCES=()
while IFS= read -r pair; do
    [ -n "$pair" ] && SELECTED_SOURCES+=("$pair")
done <<< "$SELECTED_TEXT"

if [ "${#SELECTED_SOURCES[@]}" -eq 0 ]; then
    echo "error: no sources selected to finalise -- this should be" \
         "unreachable (filter_sources already validated the filter)" >&2
    exit 1
fi

# PTB-XL's native ptbxl_database.csv is NOT part of the Challenge
# redistribution -- extract_embeddings.py needs it (patient_id +
# filename_hr columns) to map PTB-XL records to REAL patient ids (Controller
# Ruling R9); without it, load_challenge refuses to run for ptbxl at all.
# Documented, overridable: a copy already exists on this cluster from
# another project's staging. This copy happens here, in stage 2, EXACTLY
# ONCE -- never in stage_challenge2021.sh's per-group tasks (this job is
# not an array; its per-source loop below runs a single time).
PTBXL_NATIVE_CSV="${PTBXL_NATIVE_CSV:-/scratch/maktas2/ecgtds/data/ptbxl/ptbxl_database.csv}"

echo "== Challenge 2021 v1.0.3 finalisation: ${#SELECTED_SOURCES[@]}/${#SOURCES[@]} sources -> $DEST_ROOT =="

SUMMARY=()
for pair in "${SELECTED_SOURCES[@]}"; do
    dst="${pair##*:}"
    dest_dir="$DEST_ROOT/$dst"
    marker="$dest_dir/.staging_complete"

    # Refuse to even attempt verification -- let alone write the marker --
    # unless every group task for this source succeeded. See
    # group_markers_present's own docstring for why this is checked
    # separately from (and before) the aggregate whole-source .hea/.mat
    # count below.
    if ! group_markers_present "$DEST_ROOT" "$dst" "${ENTRIES[@]}"; then
        echo "error: [$dst] not all group tasks succeeded -- refusing to" \
             "finalise this source" >&2
        exit 1
    fi

    # NOTE ordering: the .hea/.mat count check runs now, but the source
    # marker is NOT touched yet -- verify_and_mark's own touch is
    # deliberately NOT used here for the whole group. PTB-XL's metadata
    # copy (below) must happen, and must succeed, BEFORE the marker is
    # written, exactly like the pre-refactor script's original ordering
    # (hea/mat check -> ptbxl copy -> html-mirror check -> touch marker):
    # a source is not really "staging complete" if the copy it requires
    # failed, even if every .hea/.mat file is otherwise present.
    if ! verify_hea_mat_pairing "$dest_dir" "$dst"; then
        echo "error: [$dst] source failed whole-source verification --" \
             "not writing $marker" >&2
        exit 1
    fi

    if [ "$dst" = "ptbxl" ]; then
        if [ ! -f "$PTBXL_NATIVE_CSV" ]; then
            echo "error: PTB-XL native metadata not found at" \
                 "PTBXL_NATIVE_CSV=$PTBXL_NATIVE_CSV. extract_embeddings.py" \
                 "needs ptbxl_database.csv (patient_id + filename_hr" \
                 "columns) to map PTB-XL WFDB records to real patient ids" \
                 "(Controller Ruling R9) -- this file ships with PTB-XL" \
                 "proper, NOT the Challenge redistribution just fetched." \
                 "Point PTBXL_NATIVE_CSV at an existing copy on this" \
                 "cluster, or stage PTB-XL's ptbxl_database.csv yourself" \
                 "before rerunning. Not writing $marker." >&2
            exit 1
        fi
        cp -f "$PTBXL_NATIVE_CSV" "$dest_dir/ptbxl_database.csv"
        echo "[$dst] copied native metadata from $PTBXL_NATIVE_CSV"
    fi

    if ! verify_no_html_mirror "$dest_dir"; then
        echo "error: [$dst] staged source failed verification -- not" \
             "writing $marker" >&2
        exit 1
    fi
    touch "$marker"

    hea_count=$(find "$dest_dir" -name "*.hea" | wc -l | tr -d ' ')
    size=$(du -sh "$dest_dir" | cut -f1)
    echo "[$dst] OK: $hea_count records, $size"
    SUMMARY+=("$dst|$dest_dir|$hea_count records|$size")
done

echo
echo "== Challenge 2021 staging summary =="
printf "%-14s %-55s %14s %8s\n" "dataset" "path" "records" "size"
for row in "${SUMMARY[@]}"; do
    IFS='|' read -r dst path records size <<< "$row"
    printf "%-14s %-55s %14s %8s\n" "$dst" "$path" "$records" "$size"
done
echo "total: $DEST_ROOT ($(du -sh "$DEST_ROOT" | cut -f1))"
echo
echo "Next: ECGCONTAM_DATA=$ECGCONTAM_DATA uv run python scripts/verify_staging.py \\"
echo "        --dataset ptbxl --dataset cpsc --dataset cpsc_extra --dataset chapman \\"
echo "        --dataset ningbo --dataset georgia"
