"""Every registered dataset reaches a loader that can actually read it.

SPH was registered, loadable, mapped in corpora.py and covered by 52 tests --
and unextractable through scripts/extract_embeddings.py for two weeks, because
the merge that brought `datasets/sph.py` did not bring the dispatch. `sph` fell
past a `code15` special case into `load_challenge`, which looks for WFDB `.hea`
files that do not exist and first tried to read PTB-XL's `ptbxl_database.csv`
out of the SPH directory.

Nothing caught it. The embeddings on /scratch came from the fork the work was
merged from, so nothing needed to re-extract them until E7 ran -- at which
point the job died in nineteen seconds having already been queued for a day.

The failure mode is the fallthrough: a chain of special cases always has a last
branch, and the last branch is silent.
"""
from __future__ import annotations

import importlib
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
extract = importlib.import_module("extract_embeddings")

from ecgcontam.datasets.registry import DATASETS  # noqa: E402


def test_every_registered_dataset_is_mapped_to_a_loader():
    mapped = set(extract._LOADERS) | set(extract.CHALLENGE_DATASETS)
    unmapped = sorted(set(DATASETS) - mapped)
    assert not unmapped, (
        f"{unmapped} are registered in datasets.registry but reach no loader "
        f"in extract_embeddings.py. Registering a dataset and being able to "
        f"extract it are different things, and the gap between them is silent.")


def test_no_dataset_is_mapped_twice():
    both = sorted(set(extract._LOADERS) & set(extract.CHALLENGE_DATASETS))
    assert not both, f"{both} are in both dispatch tables"


def test_an_unmapped_dataset_refuses_rather_than_falling_through():
    """The property that actually failed. A new dataset must be an error, not
    a guess that it is a Challenge WFDB source."""
    from ecgcontam.datasets.registry import DatasetSpec
    spec = DatasetSpec("brand_new", pathlib.Path("/nonexistent"), False, 500)
    with pytest.raises(SystemExit, match="no loader is mapped"):
        extract._load_batch(spec, object(), None)


def test_sph_is_not_routed_through_the_challenge_loader():
    """The specific regression. SPH has real patient ids, which is a property
    of the DATA; the previous code read that flag as 'this dataset is PTB-XL'
    and went looking for PTB-XL's metadata CSV inside the SPH directory."""
    assert "sph" in extract._LOADERS
    assert "sph" not in extract.CHALLENGE_DATASETS
    # Resolving a spec needs ECGCONTAM_DATA; the flag itself is in the
    # registry's static table and needs no staged tree to read.
    from ecgcontam.datasets.registry import _DATASET_DEFS
    assert _DATASET_DEFS["sph"][1] is True, (
        "SPH does have real patient ids -- that was never the bug")
