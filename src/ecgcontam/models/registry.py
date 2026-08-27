"""Checkpoints verified 2026-08-26. The two models do NOT share a loader, an
input contract, or an output shape -- see each ModelSpec's comment and
`load_model`/`pool_output` below.

ECG-FM (Controller Ruling R21, resolved 2026-08-26 on the cluster): loads via
`fairseq_signals.models.build_model_from_checkpoint`, a Wav2Vec2CMSCModel,
90.9M params, encoder_embed_dim=768, encoder_layers=12, in_d=12,
conv_feature_layers=[(256,2,2)]*4 (total stride 16). Input is passed under the
`source` kwarg, x=(B, 12, T) -- NOT flattened, the OPPOSITE of HuBERT-ECG.
Native 500 Hz x 5 s = 2500 samples -> 156 frames (2500 / 16 stride == 156,
matches the measured frame count).

R22 -- Controller error, caught only against the real checkpoint (jobs
1772654/1772770/1772861 on 2026-08-26), NOT the local stub suite. The
original brief for this wiring said "call model(source=x), use
out['features'], never out['x']" -- BOTH halves were wrong:

1. THE DEFAULT FORWARD IS NON-DETERMINISTIC. wav2vec2-style models mask
   random spans even in `.eval()`. Two forward passes over IDENTICAL input
   measured a max abs difference of 68.6136 in `out["features"]`, and the
   masked-count dimension of `out["x"]` varied across runs (78, 72, 77, 65).
   Nothing raises -- the embeddings are silently noise. `mask=False` gives a
   measured difference of exactly 0, so it is MANDATORY on every call, not an
   optional perf knob -- do not "simplify" it away.
2. THE KEYS SWAP MEANING BY CALL MODE. Under `features_only=True`:
       out["x"]        = (2, 156, 768)  <- 768 == encoder_embed_dim
                                            => the TRANSFORMER (12-layer) output
       out["features"] = (2, 156, 256)  <- 256 == conv channel count
                                            => raw CONV (4-layer) output, pre-projection
   `features` is the output of the shallow CNN stem, not the foundation
   model -- probing it measures the wrong model entirely, and at 256 dims it
   does not even match this registry's declared `embed_dim=768`. `features_only`
   is likewise mandatory: it is what makes `x` mean "transformer output"
   rather than "quantizer/contrastive head" (a differently-shaped, unrelated
   tensor under the default forward path).

CORRECT, VERIFIED CONTRACT:

    out = model(source=x, mask=False, features_only=True)
    emb = out["x"].mean(dim=1)          # -> (B, 768)

`mask=False` and `features_only=True` are carried as `ModelSpec.forward_kwargs`
(see below) and merged into every ECG-FM forward call by
`ecgcontam.models.embed._call_model` -- generically, never by special-casing
"ecg_fm" in `extract_embeddings`. `pool_output` selects `out["x"]`, never
`out["features"]` (see `pool_output`'s docstring). This is the single most
consequential defect caught in this project: had it shipped, every ECG-FM
number in the paper would have been stochastic noise off the wrong layer,
with no error raised anywhere. See
`tests/test_embed.py::test_ecg_fm_extraction_is_deterministic_across_repeated_calls`
for the regression guard.
"""
import os
import pathlib
from dataclasses import dataclass

import numpy as np
import torch

# Cluster-only checkpoint; this machine has neither fairseq_signals nor the
# weights. The path is configurable because it is user/cluster-specific (see
# progress.md R21: staged under /scratch on BlueHive3 for this user).
ECGFM_CHECKPOINT_ENV = "ECGCONTAM_ECGFM_CHECKPOINT"
ECGFM_DEFAULT_CHECKPOINT = (
    "/scratch/maktas2/ecgcontam/checkpoints/mimic_iv_ecg_physionet_pretrained.pt"
)
# NEVER use mimic_iv_ecg_finetuned.pt here -- it is supervised on MIMIC labels
# and would contaminate the study differently than the pretrained checkpoint
# this pipeline requires.


@dataclass(frozen=True)
class ModelSpec:
    name: str
    checkpoint: str
    native_fs: int
    seconds: int
    embed_dim: int
    flatten_leads: bool     # HuBERT-ECG concatenates leads into one sequence
    # Names the forward() kwarg this model expects its input under (ECG-FM:
    # "source", i.e. model(source=x)). None means positional: model(x)
    # (HuBERT-ECG). Read generically by extract_embeddings -- never by
    # special-casing model names there.
    forward_kwarg: str | None = None
    # EXTRA fixed kwargs merged into every forward() call, beyond the input
    # itself -- e.g. ECG-FM's mandatory `mask=False, features_only=True`
    # (see the module docstring's R22 section for why: without them the
    # forward pass is measured non-deterministic, 68.6 max abs diff between
    # identical-input runs). HuBERT-ECG needs none, hence the empty default.
    # A tuple of (key, value) pairs, not a dict: ModelSpec is frozen, and a
    # mutable dict would be an unsafe/anti-pattern dataclass default even if
    # wrapped in field(default_factory=dict) -- callers could still mutate
    # the instance's dict in place despite frozen=True (frozen only blocks
    # attribute *rebinding*, not in-place mutation of a mutable attribute).
    # A tuple is immutable, so this dodges that risk entirely and needs no
    # default_factory. Read generically via `dict(spec.forward_kwargs)` at
    # the call site -- never by special-casing model names there.
    forward_kwargs: tuple[tuple[str, object], ...] = ()


MODELS: dict[str, ModelSpec] = {
    # VERIFIED: loads, 93.1M params, 768-dim, flattened (b, 12*n) input.
    "hubert_ecg": ModelSpec("hubert_ecg", "Edoardo-Coppola/hubert-ecg-base",
                            native_fs=100, seconds=5, embed_dim=768, flatten_leads=True),
    # VERIFIED on the real checkpoint on the cluster 2026-08-26 (progress.md
    # R21). `checkpoint` here is the documented cluster default; load_model
    # reads ECGCONTAM_ECGFM_CHECKPOINT at call time so this is overridable
    # per-machine without editing source, matching the ECGCONTAM_RESULTS
    # convention in ecgcontam.paths.
    "ecg_fm": ModelSpec("ecg_fm", ECGFM_DEFAULT_CHECKPOINT,
                        native_fs=500, seconds=5, embed_dim=768, flatten_leads=False,
                        forward_kwarg="source",
                        # MANDATORY, not optional -- see R22 in the module
                        # docstring. Dropping either one reintroduces either
                        # nondeterminism (mask) or the wrong-layer/wrong-dim
                        # output (features_only).
                        forward_kwargs=(("mask", False), ("features_only", True))),
}


def _reinit_ecg_fm_random_init(model: torch.nn.Module) -> torch.nn.Module:
    """Best-effort genuine reinit for ECG-FM's random-init negative control.

    fairseq_signals has no from-config constructor as clean as transformers'
    `AutoModel.from_config`: `Wav2Vec2CMSCModel.__init__` wants a full fairseq
    `cfg` + `task` object, not just the values recoverable from a checkpoint
    dict, so we cannot cheaply build an untrained model from scratch the way
    the hubert_ecg branch does. Instead: build the REAL pretrained model (so
    the module tree and shapes exactly match production), then call
    `reset_parameters()` on every submodule that defines it -- torch's own
    convention for "this module knows how to redraw its own weights from
    scratch" (nn.Linear, nn.Conv1d, nn.LayerNorm, nn.GroupNorm, nn.Embedding,
    ...). wav2vec2-style conv feature extractors and transformer encoders --
    i.e. exactly the path that produces `out["x"]` under the pipeline's
    mandatory `features_only=True` call mode (see the module docstring's R22
    section -- `out["x"]` is the TRANSFORMER output only under that mode, and
    it is the only tensor this pipeline ever reads, see `pool_output`) -- are
    built almost entirely out of these standard modules, so this sweep
    reinitialises the entire encoder path this study actually uses.

    HONEST GAP (stated explicitly, not hidden): any learnable tensor that is a
    raw `nn.Parameter` NOT owned by a `reset_parameters`-having module (for
    example a conv positional-embedding weight-norm parameter, or a
    Gumbel/product-quantizer's raw codebook tensor, both common in fairseq's
    wav2vec2 family) is left at its pretrained value by this sweep. As far as
    verified, those live only in the contrastive/quantizer head -- a
    DIFFERENT part of the model that only activates under the default
    `features_only=False` forward path (where, confusingly, it is also keyed
    `out["x"]` -- the same dict key means a different tensor depending on
    call mode, see R22). This pipeline always calls with
    `features_only=True` (`ModelSpec.forward_kwargs`), so that head's raw
    parameters are never exercised in anything this pipeline reads, reset or
    not. If a future change ever calls with `features_only=False` and reads
    anything from that head, this reinit is NOT sufficient for it and must
    be revisited -- do not assume this function makes the whole checkpoint
    object untrained, only the encoder path we consume.
    """
    reset_count = 0
    for module in model.modules():
        reset_parameters = getattr(module, "reset_parameters", None)
        if callable(reset_parameters):
            reset_parameters()
            reset_count += 1
    if reset_count == 0:
        raise RuntimeError(
            "ecg_fm random_init reinit swept zero submodules with "
            "reset_parameters -- the random-init negative control would "
            "silently BE the pretrained model. This is a bug in "
            "_reinit_ecg_fm_random_init (or an unexpected model structure), "
            "not something to suppress or fall back past."
        )
    return model


def load_model(spec: ModelSpec, random_init: bool = False):
    if spec.name == "hubert_ecg":
        from transformers import AutoConfig, AutoModel
        if random_init:
            cfg = AutoConfig.from_pretrained(spec.checkpoint, trust_remote_code=True)
            return AutoModel.from_config(cfg, trust_remote_code=True).eval()
        return AutoModel.from_pretrained(spec.checkpoint, trust_remote_code=True).eval()
    if spec.name == "ecg_fm":
        try:
            from fairseq_signals.models import build_model_from_checkpoint
        except ImportError as e:
            raise ImportError(
                "ECG-FM requires the `fairseq_signals` package, which is not "
                "installed in this environment. It is a cluster-only build "
                "(pip cannot install it): `git clone "
                "https://github.com/Jwoo5/fairseq-signals && cd fairseq-signals "
                "&& pip install --editable ./`. Do not attempt to install it "
                "on a machine without a CUDA toolchain matched to the "
                "cluster's; see progress.md R21."
            ) from e

        checkpoint_path = pathlib.Path(
            os.environ.get(ECGFM_CHECKPOINT_ENV, spec.checkpoint))
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"ECG-FM checkpoint not found at {checkpoint_path}. Set "
                f"{ECGFM_CHECKPOINT_ENV} to the PRETRAINED checkpoint's path "
                f"on this machine (mimic_iv_ecg_physionet_pretrained.pt). "
                f"NEVER point it at mimic_iv_ecg_finetuned.pt -- that "
                f"checkpoint is supervised on MIMIC labels and would "
                f"contaminate this study differently than the pretrained one."
            )

        model = build_model_from_checkpoint(str(checkpoint_path))
        if random_init:
            model = _reinit_ecg_fm_random_init(model)
        return model.eval()
    raise KeyError(spec.name)


def to_model_input(spec: ModelSpec, signals: np.ndarray) -> torch.Tensor:
    """(n, 12, t) -> whatever this model actually expects.

    HuBERT-ECG flattens leads into one sequence: (n, 12*t). ECG-FM keeps the
    12 leads on their own channel axis: (n, 12, t), unchanged.
    """
    x = torch.from_numpy(np.ascontiguousarray(signals, dtype=np.float32))
    return x.reshape(x.shape[0], -1) if spec.flatten_leads else x


def pool_output(out) -> torch.Tensor:
    """Reduce a model's output to (b, embed_dim).

    HuBERT-ECG (transformers) returns an object with `.last_hidden_state`,
    shape (b, T, 768). ECG-FM (fairseq_signals), called under this pipeline's
    mandatory `features_only=True` (see the module docstring's R22 section),
    returns a dict with several keys; the pooled encoder feature is ALWAYS
    `out["x"]`, shape (b, T', 768) -- the 12-layer TRANSFORMER output. Its
    `features` key, despite the name, is the shallow 4-layer CONV stem's
    output, pre-projection -- measured (b, T', 256), which does not even
    match this registry's declared `embed_dim=768` -- and using it would be a
    silent, plausible-looking corruption of every downstream embedding (it
    would measure the wrong model entirely). This is the INVERSE of what an
    earlier, WRONG version of this contract claimed; see
    `tests/test_registry.py::test_pool_output_selects_x_not_features_from_ecg_fm_shaped_dict`.
    A dict without a recognised key raises rather than guessing which key is
    safe to pool.
    """
    if hasattr(out, "last_hidden_state"):
        h = out.last_hidden_state
    elif isinstance(out, dict):
        if "x" not in out:
            raise KeyError(
                f"pool_output got a dict output with no recognised key "
                f"(looked for 'x'); keys present: {sorted(out.keys())}. "
                f"Refusing to guess which one is the pooled encoder feature."
            )
        h = out["x"]
    elif isinstance(out, (tuple, list)):
        h = out[0]
    else:
        h = out
    return h.mean(dim=1) if h.dim() == 3 else h
