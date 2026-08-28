# Sourceable helpers for scripts/slurm/stage_code15.sh, kept in their own
# file specifically so their exact control flow can be driven directly by
# pytest (see tests/test_lib_code15.py) instead of only inferred from the
# text of stage_code15.sh.
#
# Controller review Finding 2: a reviewer mutated stage_code15.sh so the
# h5py verification's exit code was silently swallowed (`... || true`), and
# every existing test still passed -- they were text assertions on token
# presence/ordering, not anything that actually executes the "verify, THEN
# mark" decision. That decision is now these two functions and nothing else;
# a test can source this file, hand a genuinely corrupt fixture to either
# function, and assert the marker was NOT written and the function's own
# exit status was non-zero. If either function is ever mutated to ignore its
# verifier's exit code, that same test fails immediately.
#
# Not meant to be executed directly -- `source` this from stage_code15.sh
# (or a test).
LIB_CODE15_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$LIB_CODE15_DIR/.." && pwd)"

# needs_fetch MARKER_PATH FORCE
#
# True (exit 0) iff the artifact MARKER_PATH stands for should be
# (re)fetched: the marker is missing, or FORCE="1". False (exit 1) iff the
# marker is present and FORCE!="1".
#
# This is the ONE decision Finding 1's bug lived in: the old gate around
# exams.csv was `[ ! -s "$FULL_CSV" ]` -- true only while the file is
# EMPTY, so a preemption-truncated download (non-empty: header intact, body
# cut short) was accepted forever and `wget -c` was never re-invoked to
# finish it. A marker written ONLY after verification passes (see
# verify_and_mark_shard / verify_and_mark_exams_csv below) and consulted
# here instead of a raw file-existence/size check is what makes a truncated
# download self-heal on the next run.
needs_fetch() {
    local marker="$1" force="$2"
    [ ! -f "$marker" ] || [ "$force" = "1" ]
}

# verify_and_mark_shard HDF5_PATH CSV_PATH SHARD_FILENAME MARKER_PATH
#
# Runs scripts/verify_code15_shard.py against HDF5_PATH, checking it against
# every exam_id CSV_PATH references for SHARD_FILENAME (its `trace_file`
# column) -- NOT an exact count match. Live staging (job 1778038) showed the
# real shards ship a handful of exam_id entries exams.csv never references
# (harmless -- load_code15 only ever looks up ids it finds in exams.csv), so
# the real invariant is subset-coverage plus internal shard sanity
# (exam_id/tracings length agreement, no duplicate exam_id), not equality.
# See scripts/verify_code15_shard.py's module docstring for the full
# rationale. Touches MARKER_PATH ONLY if that check exits 0, and returns the
# check's own exit status either way. Callers must check this function's
# return value themselves (a function's failure inside an `if`/`&&` test
# does NOT trigger `set -e`) -- see stage_code15.sh's explicit
# `if ! verify_and_mark_shard ...`.
verify_and_mark_shard() {
    local hdf5_path="$1" csv_path="$2" shard_name="$3" marker="$4"
    if uv run python "$SCRIPTS_DIR/verify_code15_shard.py" "$hdf5_path" "$csv_path" "$shard_name"; then
        touch "$marker"
        return 0
    fi
    return 1
}

# verify_and_mark_exams_csv CSV_PATH MARKER_PATH EXPECTED_TOTAL SHARD [SHARD ...]
#
# Runs scripts/verify_code15_exams_csv.py against CSV_PATH (header columns,
# exact row count, and coverage of every SHARD filename given). Touches
# MARKER_PATH ONLY if that check exits 0, and returns the check's own exit
# status either way -- the same verify-then-mark shape as
# verify_and_mark_shard, applied to the full upstream exams.csv download.
verify_and_mark_exams_csv() {
    local csv_path="$1" marker="$2" expected_total="$3"
    shift 3
    if uv run python "$SCRIPTS_DIR/verify_code15_exams_csv.py" "$csv_path" "$expected_total" "$@"; then
        touch "$marker"
        return 0
    fi
    return 1
}

# test_and_extract_shard_zip ZIP_PATH DEST_ROOT
#
# Replaces `unzip -tq` (integrity test) + `unzip -oj` (flat extraction).
# Job 1779485 (live staging) failed with "unzip: command not found" on a
# `preempt` node where an EARLIER run of this exact script had unzipped
# successfully on a DIFFERENT node -- `unzip` availability varies per-node
# on that partition, so the script cannot depend on it being there. This
# instead runs scripts/code15_zip_ops.py through `uv run python`, i.e. the
# SAME venv this script already requires elsewhere (h5py verification),
# so this removes an environmental assumption rather than adding one.
#
# code15_zip_ops.py itself keeps DATA problems (genuinely truncated/corrupt
# archive) and ENVIRONMENT problems (local path/permission/disk issues)
# in separate exception branches and prints a correctly labeled, correctly
# advised message for whichever one actually occurred -- see that file's
# module docstring. This function does not add any error text of its own
# on top: like verify_and_mark_shard/verify_and_mark_exams_csv, callers
# must check ITS exit status and let the already-correct message underneath
# stand, rather than re-guessing "corrupt, re-fetch" for every failure
# regardless of cause (that blanket guess is the exact bug job 1779485
# exposed).
test_and_extract_shard_zip() {
    local zip_path="$1" dest_root="$2"
    uv run python "$SCRIPTS_DIR/code15_zip_ops.py" "$zip_path" "$dest_root"
}
