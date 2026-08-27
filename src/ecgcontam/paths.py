"""Where the pipeline's outputs live.

Spec section 9: **all data lives under `/scratch`, never `$HOME`.** On CIRC the
repository is checked out under `$HOME` and SLURM sets `$SLURM_SUBMIT_DIR` to
that checkout, so a driver that writes to a relative `results/` path from inside
a batch job silently fills `$HOME` -- prepared CODE-15% alone is ~3.4 GB at
100 Hz, on a home directory that is already over soft quota.

Every driver therefore resolves its output root through this module instead of
hardcoding `results/`. Set ``ECGCONTAM_RESULTS`` to a `/scratch` path (as
`scripts/slurm/embed.sbatch` does) and nothing lands in `$HOME`; leave it unset
and the default relative `results/` keeps local/laptop runs working exactly as
before.

Resolution is deliberately done per call, not at import time, so that setting
the environment variable (or ``chdir``-ing) after import still takes effect.
"""
import os
import pathlib

ENV_VAR = "ECGCONTAM_RESULTS"
DEFAULT_ROOT = "results"


def results_root() -> pathlib.Path:
    """Root for every generated artifact. ``$ECGCONTAM_RESULTS`` or ``results/``."""
    return pathlib.Path(os.environ.get(ENV_VAR) or DEFAULT_ROOT)


def embeddings_root() -> pathlib.Path:
    """``<results>/embeddings/<model>[_randinit]/<dataset>/{embeddings,labels,patient_ids}.npy``"""
    return results_root() / "embeddings"


def prepared_root() -> pathlib.Path:
    """``<results>/prepared/<model>/<dataset>/signals.npy`` -- the supervised
    baseline's raw `(n, 12, t)` input, written by
    ``scripts/extract_embeddings.py --save-prepared``.

    Note that prepared signals are **per model**: they are resampled to each
    model's ``native_fs``/``seconds``, so `hubert_ecg` (100 Hz x 5 s = 500
    samples) and `ecg_fm` (500 Hz x 5 s = 2500 samples) do NOT share this
    array. See ``scripts/run_probes.py``.
    """
    return results_root() / "prepared"
