"""Standalone zip-integrity-test and flat-extraction for one CODE-15% shard
archive, using only the stdlib `zipfile` module.

Job 1779485 (live staging, `preempt` partition) failed with

    /var/spool/slurm/job1779485/slurm_script: line 171: unzip: command not found

-- the shard zip was perfectly intact (an EARLIER run of the identical
script had successfully unzipped a shard on a DIFFERENT node in the same
partition), but the script's own catch-all error message reported it as
"truncated/corrupt" and told the operator to `wget -c` a fresh 2.67 GB
download. `unzip` availability varies per-node on `preempt`; the script
cannot depend on it. This module replaces both `unzip -tq` (integrity test)
and `unzip -oj` (flat extraction) with Python's own `zipfile`, which is
guaranteed present in the project's venv -- the same venv `stage_code15.sh`
already requires elsewhere (`uv run python .../verify_code15_shard.py`), so
this adds no new dependency and removes an environmental assumption instead
of adding one.

Just as important as removing the dependency: this module keeps DATA
problems (a genuinely truncated/corrupt archive -- CRC failure, or the file
isn't a valid zip at all) and ENVIRONMENT problems (can't even open/read/
write the path -- permissions, a full disk, a missing parent directory)
in separate exception classes, so `main()` can print a correctly labeled
diagnosis for each instead of one message that fits neither. Re-fetch
advice is attached ONLY to the DATA branch; the ENVIRONMENT branch says
what went wrong locally and never tells the operator to re-download
gigabytes to fix a local filesystem problem.

Pulled out into its own callable unit (mirroring verify_code15_shard.py and
verify_code15_exams_csv.py) so a test can drive `test_integrity` and
`extract_flat` directly against deliberately corrupt/malicious fixtures,
and so tests/test_lib_code15.py can assert the `unzip` binary is never
invoked by driving the real code path rather than grepping script text.
"""
import pathlib
import shutil
import sys
import zipfile


class UnsafeArchiveMember(Exception):
    """A zip member's ORIGINAL name is absolute or contains a `..` path
    component. Extracting every member by `os.path.basename()` alone into a
    fixed destination root cannot itself escape that root, but a `..`/
    absolute member is a sign of a malformed or malicious archive in its
    own right and is REJECTED outright rather than silently reduced to a
    harmless basename -- silently sanitizing it would hide exactly the
    kind of archive nobody should trust."""


def test_integrity(zip_path: str) -> None:
    """The stdlib equivalent of `unzip -tq`. Raises `zipfile.BadZipFile` if
    `zip_path` cannot even be parsed as a zip archive, `ValueError` if every
    member parses but at least one fails its CRC check (`ZipFile.testzip()`
    returns that member's name instead of `None`), or `OSError` if the path
    itself can't be opened (missing file, permission denied -- an
    ENVIRONMENT problem, not an archive-content problem). Returns `None` on
    success. Callers must distinguish `OSError` from the other two: only
    `BadZipFile`/`ValueError` mean the DOWNLOADED DATA is bad."""
    with zipfile.ZipFile(zip_path) as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ValueError(
                f"{zip_path}: member {bad_member!r} failed its CRC check -- "
                f"the archive is truncated or corrupt"
            )


def _safe_member_dest(member_name: str, dest_root: pathlib.Path) -> pathlib.Path:
    """Returns the flat extraction target for `member_name`:
    `dest_root / basename(member_name)`. Raises `UnsafeArchiveMember` if the
    ORIGINAL member name is absolute or contains a `..` component, and then
    -- even though joining a bare basename onto `dest_root` cannot itself
    climb outside it -- ASSERTS that the resolved destination is still a
    direct child of `dest_root` before returning, as defense in depth
    rather than relying on the basename reasoning alone."""
    p = pathlib.PurePosixPath(member_name)
    if p.is_absolute() or ".." in p.parts:
        raise UnsafeArchiveMember(
            f"member {member_name!r} has an absolute or '..' path component "
            f"-- refusing to extract it"
        )
    basename = p.name
    if not basename:
        raise UnsafeArchiveMember(
            f"member {member_name!r} has no basename (a directory entry?)"
        )
    resolved_root = dest_root.resolve()
    dest = (resolved_root / basename).resolve()
    if dest.parent != resolved_root:
        # Should be unreachable given the checks above; kept as an explicit
        # assertion per the staging report's instruction not to just rely
        # on "we only ever join a basename" being safe.
        raise UnsafeArchiveMember(
            f"member {member_name!r} would extract outside {dest_root}"
        )
    return dest


def extract_flat(zip_path: str, dest_root: str) -> list[str]:
    """The stdlib equivalent of `unzip -oj ZIP_PATH -d DEST_ROOT`: every
    regular-file member is written FLAT into `dest_root` at its own
    basename, discarding any internal directory structure the archive has
    (directory entries are skipped). This matters because
    `ecgcontam.datasets.code15.load_code15` resolves each shard as
    `spec.root / trace_file` for a bare name like `exams_part0.hdf5` --
    `zipfile.ZipFile.extractall()` preserves internal paths by default and
    would silently misplace a shard stored under a nested path. Returns the
    basenames written. Raises `UnsafeArchiveMember` (see
    `_safe_member_dest`) or `OSError` (destination not writable -- an
    ENVIRONMENT problem)."""
    root = pathlib.Path(dest_root)
    written: list[str] = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            dest = _safe_member_dest(info.filename, root)
            with zf.open(info) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
            written.append(dest.name)
    return written


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} ZIP_PATH DEST_ROOT")
    zip_path, dest_root = sys.argv[1], sys.argv[2]

    try:
        test_integrity(zip_path)
    except zipfile.BadZipFile as e:
        sys.exit(
            f"DATA problem: {zip_path} is not a valid zip archive ({e}) -- "
            f"truncated or corrupt; wget -c will resume/complete the download"
        )
    except ValueError as e:
        sys.exit(f"DATA problem: {e}; wget -c will resume/complete the download")
    except OSError as e:
        sys.exit(
            f"ENVIRONMENT problem: could not open {zip_path} ({e}) -- this "
            f"is a local filesystem issue (missing file, permissions), not "
            f"archive corruption; check the path and permissions, do NOT "
            f"re-download gigabytes to fix it"
        )

    try:
        written = extract_flat(zip_path, dest_root)
    except UnsafeArchiveMember as e:
        sys.exit(f"DATA problem: {zip_path} rejected: {e}")
    except OSError as e:
        sys.exit(
            f"ENVIRONMENT problem: could not extract into {dest_root} ({e}) "
            f"-- check disk space and permissions on that directory; this "
            f"is not an archive-corruption problem, do NOT re-download "
            f"gigabytes to fix it"
        )

    print(f"OK: extracted {len(written)} member(s) from {zip_path} into "
          f"{dest_root}: {sorted(written)}")


if __name__ == "__main__":
    main()
