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

# CHALLENGE2021_BASE_URL
#
# The SINGLE SOURCE OF TRUTH for the PhysioNet Challenge 2021 v1.0.3
# training/ base URL -- both stage_challenge2021.sh (the per-group fetch
# task) and submit_stage_challenge2021.sh (group discovery via HTTP
# directory listing, see discover_groups below) build their URLs from this
# one constant, so the two can never silently point at different versions
# of the dataset.
CHALLENGE2021_BASE_URL="https://physionet.org/files/challenge-2021/1.0.3/training"

# challenge_source_pairs
#
# Prints, one per line, "challenge_dir:registry_key" pairs -- the six
# Challenge 2021 v1.0.3 training/ subdirectories this study stages, mapped
# to ecgcontam.datasets.registry's DATASETS keys. This is the SINGLE SOURCE
# OF TRUTH for finalize_challenge2021.sh's default (all-six) source loop,
# for submit_stage_challenge2021.sh's group discovery (one HTTP directory
# listing per source), and for the ECGCONTAM_CHALLENGE_SOURCES filter
# (filter_sources, below) -- so none of the three can silently
# desynchronise from the source list. This mirrors Controller Ruling R2's
# guarantee for embed.sbatch / submit_embed.sh (which sizes its own
# --array from a registry rather than a hardcoded index range).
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
# given PAIRs' order). Historical note: before the per-GROUP refactor, this
# is how a SLURM array task turned its own SLURM_ARRAY_TASK_ID directly
# into exactly one SOURCE to stage (one array task per source, six tasks
# total) -- the array is now sized per (source, group) instead (see
# group_for_index below; ~90 tasks, one per group, so no single source's
# wget stream is ever the whole array's tail). Kept, still correct, and
# still fully tested: it remains useful for ad hoc "what source does index
# N mean" debugging against challenge_source_pairs' order, and per this
# task's own instructions this repo prefers updating/retaining coverage
# over deleting a still-correct, already-tested function. Fails loudly
# (exit 1, the valid range and keys named on stderr) if INDEX is out of
# range or not a plain non-negative integer, rather than silently staging
# nothing for a stale/oversized --array -- mirrors embed.sbatch's own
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

# ---------------------------------------------------------------------------
# Per-GROUP parallelism (added: refactor from per-SOURCE to per-GROUP array
# tasks). ningbo alone (~34,905 records, observed live) was a ~9h tail
# behind a single "one task per source" array while cpsc_extra (~3,453
# records) finished in under an hour -- see the staging report. Each
# source's training/ directory is itself organised into PhysioNet group
# subdirectories (g1/, g2/, ...), roughly 1,000 records apiece; staging one
# array task per (source, group) instead of per source spreads ningbo's
# ~35 groups across the SAME array as everyone else's groups, so no single
# source dominates the tail.
#
# DESIGN DECISION (required by this task): group counts are DERIVED, not
# hardcoded. discover_groups below does a cheap HTTP directory listing of
# each source at SUBMIT time (submit_stage_challenge2021.sh calls it once
# per source while building the manifest) rather than trusting a
# once-measured constant like "ningbo has 35 groups". A hardcoded count
# would silently drift the moment PhysioNet added or reorganised a group --
# a stale "35" would stage a PARTIAL ningbo that still passes every
# per-group .hea/.mat check (each of the 35 groups it does fetch would
# still verify cleanly; the 36th group would just never be scheduled at
# all, with no error anywhere). Deriving the list every submission makes
# that failure mode structurally impossible: the array is always sized to
# whatever PhysioNet actually serves today. The trade-off is that
# discover_groups fails LOUDLY (see its own docstring) rather than
# silently if PhysioNet's directory-listing HTML format ever changes in a
# way this simple `href="gN/"` parse can't follow -- that is the
# intentional, legible failure mode this design accepts in exchange for
# never silently drifting.

# discover_groups BASE_URL SRC_DIR
#
# Prints, one per line, the group subdirectory names (e.g. g1, g2, ...,
# g11) that exist under BASE_URL/SRC_DIR/ on PhysioNet, in natural numeric
# order (g2 before g10). This is a single lightweight HTTP GET of one
# directory-listing page -- NOT a dataset download -- so it is safe to run
# once per source at submission time.
#
# Fails loudly (exit 1) if the page can't be fetched at all, OR if it
# fetches fine but zero `href="gN/"` links are found in it -- the latter
# must NOT be treated as "this source has zero groups" (which would size a
# zero-task slice of the array and stage nothing for that source with no
# visible error at all). A changed HTML markup format or a mistyped
# SRC_DIR both surface as this same loud failure rather than an
# empty-but-successful discovery.
discover_groups() {
    local base_url="$1"
    local src_dir="$2"
    local listing

    if ! listing=$(wget -q -O - --no-hsts "$base_url/$src_dir/" 2>/dev/null); then
        echo "error: failed to fetch the directory listing for" \
             "$base_url/$src_dir/ -- check network connectivity to" \
             "physionet.org (discover_groups does a plain HTTP GET of the" \
             "listing page, not a dataset download)" >&2
        return 1
    fi

    local groups
    groups=$(printf '%s' "$listing" \
        | grep -oE 'href="g[0-9]+/"' \
        | sed -E 's/href="(g[0-9]+)\/"/\1/' \
        | sort -u -V)

    if [ -z "$groups" ]; then
        echo "error: discovered ZERO group subdirectories under" \
             "$base_url/$src_dir/ -- either PhysioNet's directory-listing" \
             "HTML changed format (this parses 'href=\"gN/\"' links)," \
             "SRC_DIR=$src_dir is wrong, or the source was reorganised;" \
             "this must not silently stage nothing for $src_dir. Fix the" \
             "cause and rerun submit_stage_challenge2021.sh rather than" \
             "hand-editing a manifest around it." >&2
        return 1
    fi

    echo "$groups"
}

# build_group_manifest BASE_URL PAIR [PAIR ...]
#
# Prints, one per line, "src_dir:registry_key:group" triples for EVERY
# group under every given "challenge_dir:registry_key" PAIR (typically
# challenge_source_pairs' own output) -- one discover_groups call, and
# therefore one live HTTP request, per source. This flat list is THE
# manifest: submit_stage_challenge2021.sh writes it to disk and sizes its
# --array from its line count; stage_challenge2021.sh (per-group fetch)
# and finalize_challenge2021.sh (per-source finalise) both read the SAME
# file back rather than re-deriving it, so a single submission's group set
# can never disagree with itself between the two stages.
#
# Sources are processed in the given PAIR order and each source's own
# groups stay in discover_groups' natural-numeric order, so array index 0
# is always the first group of the first source and the mapping is stable
# and human-predictable when reading the manifest file directly. Fails
# loudly (propagating discover_groups' own exit status and message) the
# instant any single source's discovery fails -- a partial manifest from
# only some sources must never be written or sized into an array.
build_group_manifest() {
    local base_url="$1"
    shift
    local pair src registry_key group groups

    for pair in "$@"; do
        src="${pair%%:*}"
        registry_key="${pair##*:}"
        if ! groups=$(discover_groups "$base_url" "$src"); then
            return 1
        fi
        while IFS= read -r group; do
            [ -n "$group" ] && echo "$src:$registry_key:$group"
        done <<< "$groups"
    done
}

# group_for_index INDEX ENTRY [ENTRY ...]
#
# Prints the ENTRY (a "src_dir:registry_key:group" manifest line) at
# position INDEX (0-based, in the given ENTRIES' order) -- how a SLURM
# array task turns its own SLURM_ARRAY_TASK_ID into exactly one (source,
# group) to stage. Behaves identically in spirit to source_key_for_index
# above (same fail-loudly-on-out-of-range contract; kept as a separate
# function rather than a shared generic helper so each keeps its own
# precise, tested error message) but is what stage_challenge2021.sh
# actually calls now that the array is per-group, not per-source.
group_for_index() {
    local index="$1"
    shift
    local -a entries=("$@")
    local n=${#entries[@]}

    if ! [[ "$index" =~ ^[0-9]+$ ]] || [ "$index" -ge "$n" ]; then
        echo "error: SLURM_ARRAY_TASK_ID=$index is out of range for $n" \
             "Challenge 2021 (source, group) tasks (valid range:" \
             "0-$((n - 1))). The --array size passed at submission has" \
             "desynchronised from the group manifest -- resubmit via" \
             "submit_stage_challenge2021.sh, which regenerates the" \
             "manifest from a fresh directory listing and sizes --array" \
             "from it, rather than reusing a stale --array value or a" \
             "hand-edited manifest file." >&2
        return 1
    fi

    echo "${entries[$index]}"
}

# ---------------------------------------------------------------------------
# Verification, shared between BOTH stages so neither can drift from the
# other (required by this task: "do not duplicate verification logic
# between the stages"). stage_challenge2021.sh (per-group fetch) calls
# these scoped to one group's own subdirectory; finalize_challenge2021.sh
# (per-source finalise) calls the SAME functions again scoped to the
# whole source directory, aggregating over every one of its groups.

# verify_hea_mat_pairing DIR LABEL
#
# True (exit 0) iff DIR contains at least one .hea file and the .hea count
# exactly equals the .mat count -- PhysioNet's one-header-one-signal-file
# invariant, checked recursively so it works identically whether DIR is a
# single group subdirectory or a whole source directory containing many
# group subdirectories. LABEL is only used to prefix error text (e.g.
# "ningbo/g14" for a group check, "ningbo" for the source-level check).
verify_hea_mat_pairing() {
    local dir="$1"
    local label="$2"
    local hea_count mat_count

    hea_count=$(find "$dir" -name "*.hea" | wc -l | tr -d ' ')
    mat_count=$(find "$dir" -name "*.mat" | wc -l | tr -d ' ')

    if [ "$hea_count" -eq 0 ]; then
        echo "error: [$label] 0 .hea files found under $dir -- fetch" \
             "failed or is still incomplete; rerun (wget -c -N will" \
             "resume rather than refetch what's already there)" >&2
        return 1
    fi
    if [ "$hea_count" -ne "$mat_count" ]; then
        echo "error: [$label] .hea count ($hea_count) != .mat count" \
             "($mat_count) under $dir -- a partial/interrupted transfer," \
             "not a complete set; rerun, wget -c -N will resume it" >&2
        return 1
    fi
    return 0
}

# verify_and_mark DIR MARKER LABEL
#
# Runs verify_hea_mat_pairing and verify_no_html_mirror against DIR;
# touches MARKER if, and only if, BOTH pass -- this is the one place that
# decides whether a marker (group-level .group_complete OR source-level
# .staging_complete) gets written, so stage_challenge2021.sh and
# finalize_challenge2021.sh can never independently drift on what counts
# as "verified". Callers must check this function's return value
# themselves (a function's failure inside `if`/`&&` does NOT trigger
# `set -e`) -- see both scripts' `if ! verify_and_mark ...; then exit 1;
# fi` call sites, which exit before MARKER is ever touched.
verify_and_mark() {
    local dir="$1"
    local marker="$2"
    local label="$3"

    if ! verify_hea_mat_pairing "$dir" "$label"; then
        return 1
    fi
    if ! verify_no_html_mirror "$dir"; then
        echo "error: [$label] staged data failed verification -- not" \
             "marking $marker complete" >&2
        return 1
    fi
    touch "$marker"
    return 0
}

# group_markers_present DEST_ROOT WANTED_KEY ENTRY [ENTRY ...]
#
# True (exit 0) iff, for every manifest ENTRY (src_dir:registry_key:group)
# whose registry_key equals WANTED_KEY, the per-group completion marker
# DEST_ROOT/registry_key/group/.group_complete exists on disk. This is the
# precondition finalize_challenge2021.sh checks BEFORE running
# verify_and_mark for a source at all -- a source's .staging_complete
# marker must never be written while even one of its group tasks hasn't
# succeeded yet, regardless of what the aggregate whole-source .hea/.mat
# count happens to look like (a still-running sibling group task could
# make an in-progress count look deceptively close to correct). Prints one
# "error: ... group marker missing" line per missing marker (not just the
# first) so a rerun-and-inspect cycle sees every gap at once, then returns
# non-zero if ANY were missing.
group_markers_present() {
    local dest_root="$1"
    local wanted_key="$2"
    shift 2
    local -a entries=("$@")
    local entry src rest key group marker
    local missing=0

    for entry in "${entries[@]}"; do
        src="${entry%%:*}"
        rest="${entry#*:}"
        key="${rest%%:*}"
        group="${rest##*:}"
        if [ "$key" != "$wanted_key" ]; then
            continue
        fi
        marker="$dest_root/$key/$group/.group_complete"
        if [ ! -f "$marker" ]; then
            echo "error: [$wanted_key] group marker missing: $marker --" \
                 "not every group task for $wanted_key has succeeded yet;" \
                 "rerun/wait for the group array before finalising --" \
                 "refusing to write $wanted_key's source-level marker" >&2
            missing=1
        fi
    done

    return "$missing"
}
