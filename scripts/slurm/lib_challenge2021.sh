# Sourceable helper for scripts/slurm/stage_challenge2021.sh, kept in its
# own file for the same reason lib_code15.sh is: so its control flow can be
# driven directly by pytest (see tests/test_lib_challenge2021.py) instead of
# only inferred from the text of stage_challenge2021.sh.
#
# A sibling project on this cluster was bitten by a PTB-XL copy that turned
# out to be a wget directory-listing mirror rather than real data -- its
# setup script now hard-fails on exactly this signal:
#   "ERROR: records100/ contains .html files -- this is a web mirror, not a
#   dataset copy"
# PhysioNet serves an HTML directory-listing page at every directory level.
# `wget -r` without `-R "index.html*"` saves those pages as `index.html`
# files right alongside the real .hea/.mat records; even WITH that reject
# flag set (as stage_challenge2021.sh's wget call already is), a job
# preempted mid-fetch of a listing page can leave a partial
# `index.html.tmp` fragment behind, because the reject decision happens
# AFTER the page is downloaded, not before. Observed live:
#   /scratch/maktas2/ecgcontam/challenge2021/chapman/g10/index.html.tmp
#
# Not meant to be executed directly -- `source` this from
# stage_challenge2021.sh (or a test).

# verify_no_html_mirror DEST_DIR
#
# True (exit 0) iff no `*.html*` file exists anywhere under DEST_DIR. The
# `*.html*` glob (not `*.html`) deliberately also catches `index.html.tmp`
# style fragments, not just a bare `index.html`. False (exit 1), with the
# offending paths on stderr, otherwise.
#
# Callers must check this function's return value themselves (a function's
# failure inside an `if`/`&&` test does NOT trigger `set -e`) and must NOT
# touch their completion marker when it fails -- see
# stage_challenge2021.sh's `if ! verify_no_html_mirror ...` call site, which
# `exit 1`s before ever reaching `touch "$marker"`.
verify_no_html_mirror() {
    local dest_dir="$1"
    local html_files
    html_files=$(find "$dest_dir" -name "*.html*" 2>/dev/null)
    if [ -n "$html_files" ]; then
        echo "error: $dest_dir contains .html files -- this is a web" \
             "mirror, not a dataset copy" >&2
        echo "$html_files" >&2
        return 1
    fi
    return 0
}

# challenge_source_pairs
#
# Prints, one per line, "challenge_dir:registry_key" pairs -- the six
# Challenge 2021 v1.0.3 training/ subdirectories this study stages, mapped
# to ecgcontam.datasets.registry's DATASETS keys. This is the SINGLE SOURCE
# OF TRUTH for both stage_challenge2021.sh's default (sequential, all-six)
# SOURCES loop and submit_stage_challenge2021.sh's --array sizing, so the
# array a parallel run submits can never silently desynchronise from the
# source list it indexes -- the same failure mode Controller Ruling R2
# already guards against for embed.sbatch / submit_embed.sh (which sizes
# its own --array from ecgcontam.models.registry / ecgcontam.datasets.registry
# rather than a hardcoded index range).
#
# `ptb` and `st_petersburg_incart` are deliberately NOT in this list
# (measured facts, see the staging report): do not add them without first
# updating ecgcontam.datasets.registry.DATASETS and ecgcontam.corpora.
challenge_source_pairs() {
    cat <<'EOF'
chapman_shaoxing:chapman
cpsc_2018:cpsc
cpsc_2018_extra:cpsc_extra
georgia:georgia
ningbo:ningbo
ptb-xl:ptbxl
EOF
}

# filter_sources FILTER PAIR [PAIR ...]
#
# Prints, one per line, the subset of "challenge_dir:registry_key" PAIRs
# (in their original order) whose registry_key is named in FILTER -- a
# space- and/or comma-separated list of registry keys, e.g. "cpsc georgia"
# or "cpsc,georgia". Prints every given PAIR, unmodified, when FILTER is
# the empty string -- this is what preserves stage_challenge2021.sh's
# original "stage all six sequentially" behaviour when
# ECGCONTAM_CHALLENGE_SOURCES is left unset.
#
# Fails loudly (exit 1, the valid keys named on stderr) if FILTER names any
# key that is not a registry_key among the given PAIRs. A typo here must
# never silently stage zero sources -- that would exit 0 having staged
# nothing, and look like a successful, merely-empty run.
filter_sources() {
    local filter="$1"
    shift
    local -a pairs=("$@")

    if [ -z "$filter" ]; then
        printf '%s\n' "${pairs[@]}"
        return 0
    fi

    local -a valid_keys=()
    local pair
    for pair in "${pairs[@]}"; do
        valid_keys+=("${pair##*:}")
    done

    local normalized="${filter//,/ }"
    local -a requested=($normalized)
    local key found_key
    for key in "${requested[@]}"; do
        found_key=0
        for pair in "${pairs[@]}"; do
            if [ "${pair##*:}" = "$key" ]; then
                found_key=1
                break
            fi
        done
        if [ "$found_key" -eq 0 ]; then
            echo "error: unrecognised source key '$key' in" \
                 "ECGCONTAM_CHALLENGE_SOURCES -- valid keys are:" \
                 "${valid_keys[*]}" >&2
            return 1
        fi
    done

    for pair in "${pairs[@]}"; do
        for key in "${requested[@]}"; do
            if [ "${pair##*:}" = "$key" ]; then
                echo "$pair"
                break
            fi
        done
    done
}

# source_key_for_index INDEX PAIR [PAIR ...]
#
# Prints the registry_key of the PAIR at position INDEX (0-based, in the
# given PAIRs' order) -- this is how a SLURM array task turns its own
# SLURM_ARRAY_TASK_ID into exactly one source to stage. Fails loudly (exit
# 1, the valid range and keys named on stderr) if INDEX is out of range or
# not a plain non-negative integer, rather than silently staging nothing
# for a stale/oversized --array -- mirrors embed.sbatch's own
# SLURM_ARRAY_TASK_ID range guard.
source_key_for_index() {
    local index="$1"
    shift
    local -a pairs=("$@")
    local n=${#pairs[@]}

    if ! [[ "$index" =~ ^[0-9]+$ ]] || [ "$index" -ge "$n" ]; then
        local -a keys=()
        local pair
        for pair in "${pairs[@]}"; do
            keys+=("${pair##*:}")
        done
        echo "error: SLURM_ARRAY_TASK_ID=$index is out of range for $n" \
             "Challenge 2021 sources (valid range: 0-$((n - 1))). The" \
             "--array size passed at submission has desynchronised from" \
             "challenge_source_pairs -- resubmit via" \
             "submit_stage_challenge2021.sh, which recomputes it from" \
             "that same function, rather than reusing a stale --array" \
             "value. Valid keys: ${keys[*]}" >&2
        return 1
    fi

    echo "${pairs[$index]##*:}"
}
