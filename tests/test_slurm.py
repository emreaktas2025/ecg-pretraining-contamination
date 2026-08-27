"""The cluster submission path must produce exactly what the documented
pipeline order consumes.

These are text assertions on `scripts/slurm/embed.sbatch` rather than a real
SLURM run (there is no cluster here), but they pin the two properties whose
absence made E2 and E4 dead on arrival:

* the array task writes prepared signals (`--save-prepared`) AND a random-init
  embedding tree (`--random-init`), which are what `run_probes.compute_baselines`
  and `run_controls` respectively open;
* outputs are routed to /scratch, not `$SLURM_SUBMIT_DIR` (i.e. `$HOME`), per
  spec section 9.

They also pin the registry-derived `--array` range (Controller Ruling R2),
which must survive any edit to this file.
"""
import pathlib
import re

import pytest

from ecgcontam.paths import ENV_VAR, embeddings_root, prepared_root, results_root

SBATCH = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "slurm" / "embed.sbatch"
SUBMIT = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "slurm" / "submit_embed.sh"


@pytest.fixture(scope="module")
def sbatch_text() -> str:
    return SBATCH.read_text()


def _extract_calls(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines()
            if "extract_embeddings.py" in line and not line.strip().startswith("#")]


def test_submission_path_writes_prepared_signals(sbatch_text):
    """Without --save-prepared, <results>/prepared/ is never created and
    run_probes.compute_baselines raises FileNotFoundError on the cluster."""
    calls = _extract_calls(sbatch_text)
    assert any("--save-prepared" in c for c in calls), (
        "no extract_embeddings.py invocation passes --save-prepared; "
        f"prepared signals under {prepared_root()} would never be written")


def test_submission_path_writes_the_random_init_tree(sbatch_text):
    """Without --random-init, <results>/embeddings/<model>_randinit/ is never
    created and run_controls raises FileNotFoundError on the cluster."""
    calls = _extract_calls(sbatch_text)
    assert any("--random-init" in c for c in calls), (
        "no extract_embeddings.py invocation passes --random-init; the E4 "
        "random-init negative control has no embeddings to read")


def test_prepared_signals_come_from_the_pretrained_pass_not_the_randinit_one(sbatch_text):
    """The baseline reads <results>/prepared/<model>/, with no _randinit
    suffix, so --save-prepared must sit on the pretrained invocation."""
    calls = _extract_calls(sbatch_text)
    prepared = [c for c in calls if "--save-prepared" in c]
    assert prepared, "no --save-prepared invocation at all"
    assert all("--random-init" not in c for c in prepared), (
        "--save-prepared is attached to the --random-init pass, which writes "
        "to <results>/prepared/<model>_randinit/ -- not where run_probes looks")


def test_outputs_are_routed_off_home(sbatch_text):
    """Spec section 9: all data under /scratch, never $HOME."""
    assert f"export {ENV_VAR}=" in sbatch_text, (
        f"{ENV_VAR} is never exported, so drivers fall back to a relative "
        "results/ under $SLURM_SUBMIT_DIR, i.e. $HOME")
    assert "/scratch" in sbatch_text
    assert 'case "$ECGCONTAM_RESULTS" in' in sbatch_text, (
        "no guard rejecting a $HOME results root")


def test_array_range_still_derives_from_the_registry(sbatch_text):
    """Controller Ruling R2 must survive this edit."""
    assert "SLURM_ARRAY_TASK_ID" in sbatch_text
    assert "from ecgcontam.models.registry import MODELS" in sbatch_text
    assert "from ecgcontam.datasets.registry import DATASETS" in sbatch_text
    submit = SUBMIT.read_text()
    assert re.search(r'--array="0-\$\(\(N - 1\)\)"', submit)


def test_results_root_honours_the_environment_variable(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "scratchy"))
    assert results_root() == tmp_path / "scratchy"
    assert embeddings_root() == tmp_path / "scratchy" / "embeddings"
    assert prepared_root() == tmp_path / "scratchy" / "prepared"


def test_results_root_defaults_to_a_relative_results_dir(monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    assert results_root() == pathlib.Path("results")
