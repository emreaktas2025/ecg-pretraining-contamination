# Sourceable helpers for scripts/slurm/stage_sph.sh, in their own file so
# their exact control flow is driven directly by pytest (tests/test_sph_lib.py)
# -- the same verify-then-mark discipline as lib_code15.sh, for the same
# reason (Controller review Finding 2: text assertions on a staging script
# cannot observe whether a shell `if` actually gates a `touch`).
#
# Not meant to be executed directly -- `source` this from stage_sph.sh (or a
# test).

# sph_needs_fetch MARKER_PATH FORCE
#
# True (exit 0) iff the artifact MARKER_PATH stands for should be (re)fetched:
# the marker is missing, or FORCE="1". Identical contract to lib_code15.sh's
# needs_fetch (see that file for the truncated-download rationale); defined
# under its own name so sourcing both libraries never silently shadows
# either.
sph_needs_fetch() {
    local marker="$1" force="$2"
    [ ! -f "$marker" ] || [ "$force" = "1" ]
}

# verify_and_mark_md5 FILE_PATH EXPECTED_MD5 MARKER_PATH
#
# Computes FILE_PATH's md5 and compares it to EXPECTED_MD5 (the value pinned
# from the Figshare API at selection time). Touches MARKER_PATH ONLY on a
# match and returns non-zero otherwise. An md5 mismatch is stop rule S1 of
# the approving audit: the staging run must STOP and report -- never
# re-fetch from a mirror, never relax the check -- because a changed
# upstream artifact invalidates the recorded provenance, not just the
# download. Callers must check this function's return value themselves (a
# failure inside `if`/`&&` does not trigger `set -e`).
verify_and_mark_md5() {
    local file="$1" expected="$2" marker="$3" actual
    if [ ! -f "$file" ]; then
        echo "verify_and_mark_md5: $file does not exist" >&2
        return 1
    fi
    actual=$(md5sum "$file" | awk '{print $1}')
    if [ "$actual" = "$expected" ]; then
        touch "$marker"
        return 0
    fi
    echo "verify_and_mark_md5: STOP (stop rule S1): $file has md5 $actual," \
         "expected $expected. The upstream artifact no longer matches the" \
         "provenance recorded at selection time -- do not re-fetch from a" \
         "mirror and do not relax this check; report the mismatch instead." >&2
    return 1
}

# extract_records ARCHIVE DEST_ROOT
#
# Extracts the SPH records archive into DEST_ROOT and normalises the result to
# the layout load_sph reads: DEST_ROOT/records/<ECG_ID>.h5.
#
# `tar -xf`, NOT `-xzf`: despite its name, the upstream `records.tar.gz` is an
# UNCOMPRESSED POSIX tar archive (verified live 2026-08-30 -- file(1) reports
# "POSIX tar archive (GNU)" for the byte stream whose md5 matches the
# Figshare-recorded 0beef976..., so the artifact is authentic and merely
# misnamed upstream; `tar -xzf` fails it with "stdin: not in gzip format",
# which is exactly how the first staging run died). `-xf` auto-detects, so
# this also keeps working if the artifact is ever replaced by a genuinely
# gzipped one -- though such a replacement would change the md5 and be
# stopped by verify_and_mark_md5 (stop rule S1) before reaching here.
#
# If the archive extracts its .h5 files under some other directory (a wrapper
# directory, or straight into DEST_ROOT), they are moved into records/ so the
# loader's expected layout holds either way.
extract_records() {
    local archive="$1" dest="$2" inner
    tar -xf "$archive" -C "$dest" || return 1
    if [ ! -d "$dest/records" ]; then
        inner=$(find "$dest" -name 'A*.h5' -print -quit | xargs -r dirname)
        if [ -z "$inner" ]; then
            echo "extract_records: no A*.h5 records found under $dest after" \
                 "extracting $archive" >&2
            return 1
        fi
        if [ "$inner" = "$dest" ]; then
            mkdir -p "$dest/records"
            find "$dest" -maxdepth 1 -name 'A*.h5' -exec mv {} "$dest/records/" \;
        else
            mv "$inner" "$dest/records"
        fi
    fi
    return 0
}

# verify_and_mark_sph_layout ROOT EXPECTED_COUNT MARKER_PATH
#
# Checks the extracted SPH layout: ROOT/metadata.csv has EXPECTED_COUNT data
# rows and ROOT/records holds EXPECTED_COUNT .h5 files. Touches MARKER_PATH
# only when both hold; returns non-zero (with a specific message) otherwise.
verify_and_mark_sph_layout() {
    local root="$1" expected="$2" marker="$3" rows files
    if [ ! -f "$root/metadata.csv" ]; then
        echo "verify_and_mark_sph_layout: $root/metadata.csv missing" >&2
        return 1
    fi
    rows=$(($(wc -l < "$root/metadata.csv") - 1))
    files=$(find "$root/records" -name '*.h5' 2>/dev/null | wc -l | tr -d ' ')
    if [ "$rows" = "$expected" ] && [ "$files" = "$expected" ]; then
        touch "$marker"
        return 0
    fi
    echo "verify_and_mark_sph_layout: expected $expected records but" \
         "metadata.csv has $rows row(s) and records/ has $files .h5" \
         "file(s) -- extraction is incomplete or the layout is wrong" >&2
    return 1
}
