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
