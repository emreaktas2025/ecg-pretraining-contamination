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
import sys
import re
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


# ST-MEM (VUNO Inc., ICLR 2024). Two things about it are load-bearing and are
# recorded here rather than in a commit message.
#
# LICENCE. ST-MEM's code and weights are CC BY-NC 4.0 -- NonCommercial. Academic
# research use is exactly what that permits, so the science is fine. What is NOT
# fine is vendoring their source into this repository: this project promises a
# code release, and copying CC BY-NC code into it would encumber the whole
# bundle. So the encoder is imported from a SEPARATE clone the user provides via
# ECGCONTAM_STMEM_REPO, and this repository distributes none of their code.
# (HuBERT-ECG's checkpoint is CC BY-NC 4.0 too; ECG-FM's is MIT. See
# docs/THIRD_PARTY.md.)
#
# INPUT CONTRACT, read off the authors' own configs rather than guessed
# (configs/pretrain/st_mem.yaml and configs/downstream/st_mem.yaml):
# 250 Hz, seq_len 2250 (= 9 s), 12 leads, patch_size 75. Their eval transform is
# highpass 0.67 / lowpass 40 / standardize over the last two axes, applied to
# three crops per record.
STMEM_REPO_ENV = "ECGCONTAM_STMEM_REPO"
STMEM_CHECKPOINT_ENV = "ECGCONTAM_STMEM_CHECKPOINT"
STMEM_DEFAULT_CHECKPOINT = (
    "/scratch/maktas2/ecgcontam/checkpoints/st_mem_vit_base_encoder.pth"
)
STMEM_SEQ_LEN = 2250
STMEM_PATCH_SIZE = 75
STMEM_NUM_LEADS = 12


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
    # NOT YET VERIFIED against real weights -- the checkpoint is Google-Drive
    # hosted and was unavailable when this was written. Written to the authors'
    # published contract; PLAN.md gate G1 is what promotes it from written to
    # working, and until G1 passes no ST-MEM number may be reported.
    #
    # seconds=9 because 2250 samples / 250 Hz. embed_dim=768 is READ from their
    # st_mem_vit_base factory (width=768), not inferred from the name "ViT-B".
    # flatten_leads=False: forward_encoding indexes leads on their own axis and
    # would silently mis-embed a flattened input.
    #
    # No forward_kwarg and no forward_kwargs: built with num_classes=None, the
    # model's head is nn.Identity, so forward(series) already returns the
    # (b, 768) pooled embedding. pool_output passes a 2-D tensor through
    # unchanged, which is why that path needs no special case -- and
    # tests/test_registry.py pins it, because "else h" is a silent branch.
    "st_mem": ModelSpec("st_mem", STMEM_DEFAULT_CHECKPOINT,
                        native_fs=250, seconds=9, embed_dim=768,
                        flatten_leads=False),
}


_WEIGHT_NORM_PARAMETRIZATION_RE = re.compile(
    r"^(?P<group>(?:.*\.)?parametrizations\.[^.]+)\.(?P<part>original0|original1)$"
)


def _weight_norm_group_key(name: str) -> str | None:
    """If `name` is one half of a `torch.nn.utils.parametrize` weight-norm
    pair (`...parametrizations.<pname>.original0` is the magnitude `g`,
    `...parametrizations.<pname>.original1` is the direction `v`, decomposed
    as weight = g * v / ||v||), return the shared key identifying the pair.
    Otherwise return None. Structural (regex on the standard parametrize
    naming scheme), not a hardcoded list of module paths, so it matches
    conv_pos's tensors without naming them and would also match any other
    weight-norm-wrapped module fairseq_signals adds later.
    """
    m = _WEIGHT_NORM_PARAMETRIZATION_RE.match(name)
    return m.group("group") if m else None


def _reinit_weight_norm_pair(g: torch.nn.Parameter, v: torch.nn.Parameter) -> None:
    """Redraw one `weight = g * v / ||v||` decomposition from scratch.

    `v` has exactly the shape of the underlying (un-normalised) weight it
    decomposes -- for conv_pos, a Conv1d weight shaped (out_channels,
    in_channels/groups, kernel_size) -- so it is redrawn with
    `kaiming_uniform_(a=sqrt(5))`, which is PyTorch's OWN default inside
    `Conv1d.reset_parameters()`/`Linear.reset_parameters()`. This is what
    "respect fan-in" means for a weight-norm-wrapped weight: the exact same
    fan-in-aware scheme the un-wrapped layer would use for itself.

    `g` is then recomputed as the L2 norm of the fresh `v`, taken over every
    dim except the one weight_norm keeps -- found structurally from `g`'s
    own shape (the axis where `g` is not size-1) rather than assumed to be a
    particular index, since different weight_norm call sites can pick
    different `dim=`. This exactly reproduces what
    `torch.nn.utils.parametrizations.weight_norm` itself computes for `g`
    the first time it wraps a fresh, un-normalised weight, so the pair ends
    up in the same self-consistent state a brand-new module would have --
    not an arbitrary one.
    """
    with torch.no_grad():
        torch.nn.init.kaiming_uniform_(v, a=5 ** 0.5)
        kept_axes = [i for i, s in enumerate(g.shape) if s != 1]
        dim = next(
            (i for i in kept_axes if v.shape[i] == g.shape[i] and v.shape[i] != 1),
            None,
        )
        reduce_dims = [i for i in range(v.dim()) if i != dim] if dim is not None \
            else list(range(v.dim()))
        g.copy_(v.norm(p=2, dim=reduce_dims, keepdim=True))


def _reinit_single_parameter(name: str, p: torch.nn.Parameter) -> None:
    """Redraw one leftover parameter that is NOT part of a weight-norm pair
    and that `reset_parameters()` never reached (e.g. `quantizer.vars`,
    `mask_emb`). Dispatched by tensor shape/name convention, not by
    hardcoding these two specific names, so any other raw `nn.Parameter` a
    future fairseq_signals version adds outside a `reset_parameters`-having
    module is still covered by the same rule:

    - ndim >= 2 (a weight-like matrix or codebook, e.g. `quantizer.vars`'
      (1, 640, 128)): `kaiming_uniform_(a=sqrt(5))` -- the same fan-in-based
      default PyTorch's own `Linear`/`Conv*.reset_parameters()` use.
    - ndim == 1 and the name ends in `.bias`: `zeros_` -- the conventional,
      task-sanctioned choice for biases.
    - ndim == 1 otherwise (a free-standing embedding-style vector, e.g.
      `mask_emb`'s (768,), which is not a bias and has no fan-in/out):
      `normal_(mean=0, std=0.02)`, the small-scale init widely used for
      embedding/token vectors in the transformer literature (e.g. BERT's
      `initializer_range=0.02`).
    """
    with torch.no_grad():
        if p.dim() >= 2:
            torch.nn.init.kaiming_uniform_(p, a=5 ** 0.5)
        elif name.endswith(".bias"):
            torch.nn.init.zeros_(p)
        else:
            torch.nn.init.normal_(p, mean=0.0, std=0.02)


def _reinit_ecg_fm_random_init(model: torch.nn.Module, seed: int = 0) -> torch.nn.Module:
    """Genuine, seeded, FULL reinit for ECG-FM's random-init negative
    control -- every parameter, not just the ones owned by a
    `reset_parameters`-having module.

    fairseq_signals has no from-config constructor as clean as transformers'
    `AutoModel.from_config`: `Wav2Vec2CMSCModel.__init__` wants a full fairseq
    `cfg` + `task` object, not just the values recoverable from a checkpoint
    dict, so we cannot cheaply build an untrained model from scratch the way
    the hubert_ecg branch does. Instead: build the REAL pretrained model (so
    the module tree and shapes exactly match production), then re-randomise
    it in place in two passes.

    MEASURED GAP THIS CLOSES (2026-08-2x, real 90.9M-param checkpoint): a
    `reset_parameters()`-only sweep (pass 1 below) left 4,801,408 params
    (5.28%) at their PRETRAINED values, because `torch.nn.utils.parametrize`
    stores weight-norm's underlying tensors as raw `nn.Parameter`s
    (`...parametrizations.weight.original0/original1`) owned by a
    parametrization object, not by the wrapped module itself --
    `Conv1d.reset_parameters()` never touches them. The dominant one,
    conv_pos's positional convolution (4,718,720 params, 5.19% of the
    model), sits directly on this pipeline's forward path (see the module
    docstring's R22 section: it is used in every call under the mandatory
    `features_only=True` contract). `quantizer.vars` and `mask_emb` are the
    other two -- inert under this pipeline's forward contract (quantizer is
    bypassed by `features_only=True`, `mask_emb` by `mask=False`) but still
    part of the measured "how clean is the negative control" number, so
    pass 2 below reinitialises them too rather than leaving an asterisk on
    the 94.72% figure.

    APPROACH CHOSEN, of the two the task considered viable: pass 2 finds
    what pass 1 missed STRUCTURALLY -- by parameter OWNERSHIP, not by
    comparing values before/after. Concretely: before sweeping, record the
    `id()` of every `nn.Parameter` that is a DIRECT parameter (`module.
    _parameters`, non-recursive) of some module with a callable
    `reset_parameters`; after the sweep, any `named_parameters()` entry
    whose `id()` is not in that set was never reachable by pass 1 at all
    (its owning module -- e.g. `torch.nn.utils.parametrize`'s internal
    `ParametrizationList`, which owns `original0`/`original1` -- has no
    `reset_parameters` of its own) and pass 2 hand-reinitialises it.

    This was chosen over the value-comparison variant ("re-init whatever is
    still bit-identical to a pre-sweep snapshot") because value comparison
    has a real false-positive: a module's `reset_parameters()` can
    legitimately reproduce a value a parameter already held (e.g.
    `LayerNorm.reset_parameters()` deterministically sets `bias = 0`, which
    coincidentally equals a zero-initialised parameter in a test stub, or
    -- vanishingly rarely but not impossibly -- a checkpoint value that
    happens to be exactly zero), which would make ownership-based pass 2
    reinitialise a parameter pass 1 already handled correctly. Ownership is
    exact regardless of what values happen to land where: it answers "did
    ANY reset_parameters() call touch this parameter's owning module" via
    the module tree, never via numeric coincidence. It still generalises
    the same way -- catching `quantizer.vars`, `mask_emb`, and anything
    else a future fairseq_signals version adds outside a
    `reset_parameters`-having module -- without this function enumerating
    fairseq_signals's internal attribute names, matching the "detect
    structurally, don't special-case names" preference already used for
    `pool_output`'s dict-key handling above. The one structural exception
    is weight-norm pairs, which ARE grouped by name pattern
    (`_weight_norm_group_key`) because `g` and `v` are coupled (g = ||v||)
    and must be redrawn together, not element-independently, to land in a
    self-consistent state (see `_reinit_weight_norm_pair`).

    SEEDING: `torch.manual_seed(seed)` is set for the duration of this
    function only -- the caller's global RNG state is snapshotted first and
    restored in a `finally`, so calling this (or `load_model(...,
    random_init=True)`) never perturbs unrelated code's RNG stream. The same
    `seed` always produces the same random-init weights (repeatable
    control); different seeds produce different weights (see
    `tests/test_registry.py`).
    """
    all_names_by_id = {id(p): name for name, p in model.named_parameters()}

    rng_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)

        # Pass 1: torch's own convention -- every module that knows how to
        # redraw its own weights from scratch. Record which parameters are
        # DIRECTLY owned by such a module (structural reach), then call
        # reset_parameters() itself.
        reached_ids: set[int] = set()
        reset_count = 0
        for module in model.modules():
            reset_parameters = getattr(module, "reset_parameters", None)
            if callable(reset_parameters):
                reached_ids.update(
                    id(p) for p in module._parameters.values() if p is not None
                )
                reset_parameters()
                reset_count += 1
        if reset_count == 0:
            raise RuntimeError(
                "ecg_fm random_init reinit swept zero submodules with "
                "reset_parameters -- the random-init negative control would "
                "silently BE the pretrained model. This is a bug in "
                "_reinit_ecg_fm_random_init (or an unexpected model "
                "structure), not something to suppress or fall back past."
            )

        # Pass 2: catch every parameter pass 1's modules never owned --
        # e.g. weight-norm's original0/original1, owned by a
        # ParametrizationList, which has no reset_parameters of its own.
        unreached = [
            (name, p) for name, p in model.named_parameters()
            if id(p) not in reached_ids
        ]

        weight_norm_groups: dict[str, dict[str, torch.nn.Parameter]] = {}
        singles: list[tuple[str, torch.nn.Parameter]] = []
        for name, p in unreached:
            key = _weight_norm_group_key(name)
            if key is None:
                singles.append((name, p))
            else:
                part = "original0" if name.endswith("original0") else "original1"
                weight_norm_groups.setdefault(key, {})[part] = p

        for key, parts in weight_norm_groups.items():
            if "original0" not in parts or "original1" not in parts:
                raise RuntimeError(
                    f"weight-norm pair at {key!r} is only partially "
                    f"present (found {sorted(parts)}); cannot "
                    f"reinitialise g without v or vice versa -- this "
                    f"indicates an unexpected module structure, not "
                    f"something to guess past."
                )
            _reinit_weight_norm_pair(parts["original0"], parts["original1"])

        for name, p in singles:
            _reinit_single_parameter(name, p)

        # Final check: every parameter in the model must have been reached
        # by pass 1 OR handled by pass 2. If names_by_id was built before
        # any reinitialisation and some name is in neither set, this
        # function has a real gap and must raise rather than silently ship
        # a negative control that is not fully clean.
        handled_ids = reached_ids | {id(p) for _, p in unreached}
        missed = [
            name for pid, name in all_names_by_id.items() if pid not in handled_ids
        ]
        if missed:
            raise RuntimeError(
                "ecg_fm random_init reinit left "
                f"{len(missed)} parameter(s) neither reset by a "
                f"reset_parameters()-having module nor handled by the "
                f"leftover pass: {missed}. This is a bug in "
                f"_reinit_ecg_fm_random_init, not something to ship as a "
                f"clean negative control."
            )
    finally:
        torch.random.set_rng_state(rng_state)

    return model


def random_init_coverage(
    pretrained: torch.nn.Module, other: torch.nn.Module
) -> tuple[float, list[str]]:
    """Verification helper for the random-init negative control.

    Returns `(fraction_differing, unchanged_names)`:
      - `fraction_differing`: the fraction of total parameter ELEMENTS
        (summed `numel()`, matching how the "94.72% clean" / "5.28% still
        pretrained" figures were originally measured) whose values differ
        between `pretrained` and `other`.
      - `unchanged_names`: sorted `named_parameters()` keys of any tensor
        that is still bit-identical between the two models -- empty means
        fully clean.

    Call this on the cluster as
    `random_init_coverage(load_model(spec), load_model(spec,
    random_init=True))` to check the negative control: `fraction_differing
    == 1.0` and `unchanged_names == []` is the "no gap left" claim this
    reinit closes. `pretrained` and `other` must be two instances of the
    SAME architecture (same `named_parameters()` keys/shapes) -- anything
    else raises rather than silently comparing a subset.
    """
    pretrained_params = dict(pretrained.named_parameters())
    other_params = dict(other.named_parameters())
    if set(pretrained_params) != set(other_params):
        only_pretrained = sorted(set(pretrained_params) - set(other_params))
        only_other = sorted(set(other_params) - set(pretrained_params))
        raise ValueError(
            "random_init_coverage compares two instances of the SAME "
            "architecture, but the parameter names differ -- a mismatch "
            "here means these are not comparable, and any coverage number "
            "computed anyway would be meaningless.\n"
            f"only in pretrained: {only_pretrained}\nonly in other: {only_other}"
        )

    total = 0
    unchanged_elements = 0
    unchanged_names: list[str] = []
    for name, p_pre in pretrained_params.items():
        p_other = other_params[name]
        if p_pre.shape != p_other.shape:
            raise ValueError(
                f"shape mismatch for parameter {name!r}: "
                f"{tuple(p_pre.shape)} vs {tuple(p_other.shape)}"
            )
        n = p_pre.numel()
        total += n
        if torch.equal(p_pre.detach(), p_other.detach()):
            unchanged_elements += n
            unchanged_names.append(name)

    if total == 0:
        raise RuntimeError(
            "pretrained model has zero parameters -- nothing to compare"
        )

    fraction_differing = 1.0 - (unchanged_elements / total)
    return fraction_differing, sorted(unchanged_names)


def load_model(spec: ModelSpec, random_init: bool = False, seed: int = 0):
    """`seed` only affects ecg_fm's `random_init=True` path (forwarded to
    `_reinit_ecg_fm_random_init` for a seeded, reproducible negative
    control -- same seed -> same weights, different seed -> different
    weights). It is accepted but unused for hubert_ecg (whose random-init
    already goes through `AutoModel.from_config`, untouched by this change)
    and for every pretrained (`random_init=False`) path, both of which are
    otherwise byte-identical to before this parameter was added.
    """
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
            model = _reinit_ecg_fm_random_init(model, seed=seed)
        return model.eval()
    if spec.name == "st_mem":
        return _load_st_mem(spec, random_init=random_init, seed=seed)
    raise KeyError(spec.name)


def _import_st_mem_factory():
    """Import `st_mem_vit_base` from a SEPARATE ST-MEM clone.

    Not vendored, deliberately: ST-MEM is CC BY-NC 4.0 and this repository is
    released. See the licence note above STMEM_REPO_ENV.

    The import is awkward for a reason worth stating. ST-MEM's package is a
    TOP-LEVEL `models`, and `st_mem_vit.py` does `from models.encoder.vit
    import TransformerBlock`, so the clone root must be on `sys.path` -- there
    is no way to load it by file path alone. `models` is about as collision-
    prone a name as exists, so this checks for an already-imported top-level
    `models` that is NOT theirs and refuses rather than silently binding to
    whatever got there first. A wrong `TransformerBlock` would load, run, and
    produce embeddings of the right shape from the wrong model.
    """
    repo = os.environ.get(STMEM_REPO_ENV)
    if not repo:
        raise ImportError(
            f"ST-MEM requires a clone of the authors' repository, and "
            f"{STMEM_REPO_ENV} is not set. It is NOT vendored here on purpose: "
            f"ST-MEM is CC BY-NC 4.0 and this repository is released, so "
            f"copying it in would encumber the whole release. Run: "
            f"`git clone https://github.com/bakqui/ST-MEM && export "
            f"{STMEM_REPO_ENV}=$PWD/ST-MEM`."
        )
    repo_path = pathlib.Path(repo).expanduser()
    if not (repo_path / "models" / "encoder" / "st_mem_vit.py").is_file():
        raise FileNotFoundError(
            f"{STMEM_REPO_ENV}={repo_path} does not look like an ST-MEM "
            f"checkout: models/encoder/st_mem_vit.py is missing."
        )

    existing = sys.modules.get("models")
    if existing is not None:
        origin = getattr(existing, "__file__", "") or ""
        if str(repo_path) not in origin:
            raise ImportError(
                f"A different top-level `models` package is already imported "
                f"from {origin!r}. Importing ST-MEM now would either shadow it "
                f"or bind to it, and binding to it would build a "
                f"structurally-valid encoder out of the wrong TransformerBlock "
                f"-- right shape, wrong model, no error. Refusing."
            )

    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))
    from models.encoder.st_mem_vit import st_mem_vit_base  # noqa: E402
    return st_mem_vit_base


def _st_mem_state_dict(blob):
    """Pull a state dict out of whatever the released checkpoint wraps it in.

    The authors distribute `encoder.pth` via Google Drive and the archive's
    internal shape is not documented, so this accepts the three conventional
    layouts and REFUSES anything else rather than guessing. Guessing wrong here
    would load a partial state dict, leave most of the encoder at its random
    initialisation, and produce a "pretrained" arm that is mostly placebo --
    the single most damaging failure available to this study.
    """
    if not isinstance(blob, dict):
        raise TypeError(f"unexpected checkpoint object: {type(blob).__name__}")
    for key in ("model", "state_dict", "encoder"):
        inner = blob.get(key)
        if isinstance(inner, dict):
            return inner
    if any(isinstance(v, torch.Tensor) for v in blob.values()):
        return blob
    raise KeyError(
        f"could not find a state dict in the ST-MEM checkpoint; top-level "
        f"keys were {sorted(blob)[:12]}. Refusing to guess."
    )


def _load_st_mem(spec: ModelSpec, *, random_init: bool, seed: int):
    # Resolve and validate the checkpoint BEFORE constructing anything. Building
    # a ViT-B and then discovering the weights are missing wastes the
    # allocation and reports the real problem late, which on a cluster means
    # hours into a job rather than at submission.
    checkpoint_path = None
    if not random_init:
        checkpoint_path = pathlib.Path(
            os.environ.get(STMEM_CHECKPOINT_ENV, spec.checkpoint))
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"ST-MEM checkpoint not found at {checkpoint_path}. Set "
                f"{STMEM_CHECKPOINT_ENV}. Use the ENCODER-ONLY checkpoint, not "
                f"the full encoder+decoder one: the decoder is the "
                f"masked-autoencoder reconstruction head and is not part of "
                f"the representation this study probes."
            )

    factory = _import_st_mem_factory()
    if random_init:
        # Seed BEFORE construction: every parameter here is created by
        # torch.randn inside __init__, so the seed must be set first for the
        # control to be reproducible.
        torch.manual_seed(seed)
    model = factory(num_leads=STMEM_NUM_LEADS, num_classes=None,
                    seq_len=STMEM_SEQ_LEN, patch_size=STMEM_PATCH_SIZE)
    if random_init:
        return model.eval()

    state = _st_mem_state_dict(
        torch.load(checkpoint_path, map_location="cpu"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    # strict=False so a released checkpoint carrying decoder or head tensors
    # loads at all -- but a real MISS means encoder weights stayed random, so
    # that is an error, not a warning. This is the check that would have caught
    # a silently-half-loaded encoder.
    real_missing = [k for k in missing if not k.startswith("head.")]
    if real_missing:
        raise RuntimeError(
            f"ST-MEM checkpoint did not populate {len(real_missing)} encoder "
            f"tensors, e.g. {real_missing[:5]}. Those parameters would stay at "
            f"their random initialisation, making the 'pretrained' arm partly "
            f"a placebo. Check that {checkpoint_path} is the encoder-only "
            f"release for st_mem_vit_base."
        )
    return model.eval()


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
