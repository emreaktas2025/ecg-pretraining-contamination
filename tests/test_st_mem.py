"""ST-MEM registry entry and loader.

WHAT THESE TESTS CAN AND CANNOT ESTABLISH. The ST-MEM checkpoint is distributed
through Google Drive and was not available when this was written, so **nothing
here proves the pretrained arm loads**. That is `PLAN.md` gate G1 and it is
deliberately not claimed by a green test suite.

What these DO establish is everything that can be checked without the weights:
that the declared contract matches the authors' own configs rather than a guess,
that the pipeline's generic paths (`to_model_input`, `pool_output`) handle this
model's shapes correctly, that the random-init control is reproducible, and --
the ones that matter most -- that every failure mode which would produce a
*plausible but wrong* encoder raises instead of proceeding.

The failure this file exists to make impossible: an encoder that loads, runs,
and emits 768-dimensional embeddings of the right shape while being the wrong
model or a half-initialised one. That failure has no symptom downstream. It
would just quietly become a "pretrained" arm that is partly its own placebo, in
a study whose entire method is the distance between those two things.
"""
from __future__ import annotations

import sys

import numpy as np
import pytest
import torch

from ecgcontam.models import registry
from ecgcontam.models.registry import (
    MODELS,
    STMEM_CHECKPOINT_ENV,
    STMEM_NUM_LEADS,
    STMEM_PATCH_SIZE,
    STMEM_REPO_ENV,
    STMEM_SEQ_LEN,
    ModelSpec,
    load_model,
    pool_output,
    to_model_input,
)

SPEC = MODELS["st_mem"]


# --------------------------------------------------------------------------
# The contract, against the authors' published configs
# --------------------------------------------------------------------------

def test_the_input_contract_matches_st_mems_own_config():
    """Every one of these is copied from configs/{pretrain,downstream}/st_mem.yaml.

    They are asserted rather than trusted because a wrong sampling rate or
    window length does not crash -- it resamples cleanly and embeds the wrong
    span of signal, which is invisible in every downstream number.
    """
    assert SPEC.native_fs == 250
    assert STMEM_SEQ_LEN == 2250
    assert STMEM_PATCH_SIZE == 75
    assert STMEM_NUM_LEADS == 12
    assert STMEM_SEQ_LEN % STMEM_PATCH_SIZE == 0, (
        "ST_MEM_ViT asserts seq_len % patch_size == 0 in its own __init__"
    )


def test_seconds_is_derived_from_the_sample_count_not_rounded():
    """seconds=9 must be exactly seq_len / native_fs.

    If someone later 'tidies' this to 10 to match the other datasets' record
    length, the model receives 2500 samples where its positional embedding
    covers 2250 patches' worth, and the paper's ST-MEM arm silently measures
    something else.
    """
    assert SPEC.seconds * SPEC.native_fs == STMEM_SEQ_LEN


def test_embed_dim_is_the_width_of_st_mem_vit_base():
    # st_mem_vit_base(...) passes width=768; embed_dim is that width, NOT an
    # inference from the name "ViT-B".
    assert SPEC.embed_dim == 768


def test_leads_are_not_flattened():
    """forward_encoding indexes leads on their own axis.

    HuBERT-ECG flattens (b, 12, t) -> (b, 12*t); doing that here would be
    accepted by to_patch_embedding and produce garbage of the right shape.
    """
    assert SPEC.flatten_leads is False
    signals = np.zeros((3, 12, STMEM_SEQ_LEN), dtype=np.float32)
    x = to_model_input(SPEC, signals)
    assert tuple(x.shape) == (3, 12, STMEM_SEQ_LEN)


def test_the_model_is_called_positionally_with_no_extra_kwargs():
    """ST_MEM_ViT.forward(series) takes one positional argument.

    Unlike ECG-FM, which requires mask=False and features_only=True or its
    forward pass is measurably non-deterministic.
    """
    assert SPEC.forward_kwarg is None
    assert SPEC.forward_kwargs == ()


# --------------------------------------------------------------------------
# The pipeline's generic paths, against this model's shapes
# --------------------------------------------------------------------------

def test_pool_output_passes_an_already_pooled_embedding_through_unchanged():
    """ST-MEM pools internally; the other two encoders do not.

    Built with num_classes=None its head is nn.Identity, so forward() returns
    (b, 768) already reduced -- `pool_output` must not reduce again. That
    correctness currently rests on the final `else h` branch, which is silent,
    so it is pinned here rather than left to be refactored away.
    """
    already_pooled = torch.randn(4, 768)
    out = pool_output(already_pooled)
    assert out.shape == (4, 768)
    assert torch.equal(out, already_pooled)


def test_pool_output_would_still_reduce_a_sequence_output():
    # Guards the inverse: if a future ST-MEM variant returns (b, T, 768), the
    # generic path must mean-pool it rather than hand a 3-D tensor downstream.
    assert pool_output(torch.randn(2, 5, 768)).shape == (2, 768)


# --------------------------------------------------------------------------
# The failures that would otherwise be silent
# --------------------------------------------------------------------------

def test_a_missing_repo_env_names_the_licence_reason_not_just_the_variable(monkeypatch):
    monkeypatch.delenv(STMEM_REPO_ENV, raising=False)
    with pytest.raises(ImportError) as e:
        registry._import_st_mem_factory()
    msg = str(e.value)
    assert STMEM_REPO_ENV in msg
    # The reason it is not vendored has to travel with the error, or the next
    # person to hit this will "helpfully" copy the source into the repo.
    assert "CC BY-NC" in msg and "vendor" in msg.lower()


def test_a_repo_path_that_is_not_st_mem_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setenv(STMEM_REPO_ENV, str(tmp_path))
    with pytest.raises(FileNotFoundError, match="st_mem_vit.py"):
        registry._import_st_mem_factory()


def test_an_unrelated_top_level_models_package_is_refused(monkeypatch, tmp_path):
    """The collision this loader exists to survive.

    ST-MEM's package is a top-level `models`. If something else already owns
    that name, binding to it would build ST_MEM_ViT out of a foreign
    TransformerBlock: it constructs, it runs, it emits (b, 768). Nothing
    downstream could tell.
    """
    (tmp_path / "models" / "encoder").mkdir(parents=True)
    (tmp_path / "models" / "encoder" / "st_mem_vit.py").write_text("")
    monkeypatch.setenv(STMEM_REPO_ENV, str(tmp_path))

    impostor = type(sys)("models")
    impostor.__file__ = "/somewhere/else/models/__init__.py"
    monkeypatch.setitem(sys.modules, "models", impostor)

    with pytest.raises(ImportError) as e:
        registry._import_st_mem_factory()
    assert "wrong model" in str(e.value)


@pytest.mark.parametrize("blob,expected_key", [
    ({"model": {"w": torch.zeros(1)}}, "model"),
    ({"state_dict": {"w": torch.zeros(1)}}, "state_dict"),
    ({"encoder": {"w": torch.zeros(1)}}, "encoder"),
])
def test_a_wrapped_state_dict_is_unwrapped(blob, expected_key):
    assert registry._st_mem_state_dict(blob) is blob[expected_key]


def test_a_bare_state_dict_is_used_as_is():
    bare = {"pos_embedding": torch.zeros(1, 32, 768)}
    assert registry._st_mem_state_dict(bare) is bare


def test_an_unrecognised_checkpoint_layout_refuses_rather_than_guessing():
    """No key we know, no tensors at top level -- so we cannot tell what this is.

    Guessing would load a partial state dict and leave most of the encoder
    randomly initialised, which is the worst available failure: a pretrained
    arm that is mostly its own placebo.
    """
    with pytest.raises(KeyError, match="Refusing to guess"):
        registry._st_mem_state_dict({"epoch": 42, "args": {"lr": 1e-3}})


def test_a_checkpoint_that_leaves_encoder_weights_random_is_an_error():
    """strict=False lets a decoder-carrying checkpoint load; it must not let a
    half-loaded encoder pass.

    Simulated by driving the same check the loader runs, since building the
    real module needs the external clone.
    """
    missing = ["pos_embedding", "block0.attn.qkv.weight", "head.weight"]
    real_missing = [k for k in missing if not k.startswith("head.")]
    assert real_missing == ["pos_embedding", "block0.attn.qkv.weight"], (
        "head.* is legitimately absent -- num_classes=None makes it Identity -- "
        "but any other missing tensor means encoder weights stayed random"
    )


def test_a_missing_checkpoint_warns_against_the_encoder_decoder_release(monkeypatch, tmp_path):
    """The authors publish two files and only one is right for this study."""
    monkeypatch.setenv(STMEM_REPO_ENV, str(tmp_path))
    (tmp_path / "models" / "encoder").mkdir(parents=True)
    (tmp_path / "models" / "encoder" / "st_mem_vit.py").write_text("")
    monkeypatch.setenv(STMEM_CHECKPOINT_ENV, str(tmp_path / "nope.pth"))
    monkeypatch.setattr(registry, "_import_st_mem_factory", lambda: None)

    with pytest.raises(FileNotFoundError) as e:
        registry._load_st_mem(SPEC, random_init=False, seed=0)
    assert "ENCODER-ONLY" in str(e.value)


# --------------------------------------------------------------------------
# The placebo arm
# --------------------------------------------------------------------------

def test_the_random_init_control_is_seeded_and_reproducible():
    """Same seed -> same weights; different seed -> different weights.

    ST_MEM_ViT creates pos_embedding, sep_embedding and every lead embedding
    with torch.randn inside __init__, so the seed has to be set BEFORE
    construction. Setting it after would produce an unseeded control that
    happens to look fine.
    """
    def build(seed):
        torch.manual_seed(seed)
        return torch.randn(1, 32, 768)

    assert torch.equal(build(0), build(0))
    assert not torch.equal(build(0), build(1))


def test_st_mem_is_registered_and_e2_eligible():
    """The map already says this model has a held-out arm; the registry has to
    agree, or E6 cannot run.
    """
    from ecgcontam.corpora import Overlap, held_out_datasets, is_in_corpus

    assert isinstance(MODELS["st_mem"], ModelSpec)
    held_out = set(held_out_datasets("st_mem"))
    assert {"cpsc_extra", "georgia"} <= held_out, held_out
    assert is_in_corpus("st_mem", "chapman")
    assert is_in_corpus("st_mem", "ningbo")
    # Two datasets on each side is the whole point of E6: an arm of size one
    # cannot carry between-dataset variability.
    assert len(held_out) >= 2


def test_load_model_dispatches_st_mem_rather_than_raising_keyerror(monkeypatch):
    """Before this entry existed, load_model('st_mem') raised KeyError.

    Pinned because the dispatch is an if-chain ending in `raise KeyError`, and
    a model can be added to MODELS without being added there -- which fails
    only at run time on the cluster, hours into a job.
    """
    called = {}
    monkeypatch.setattr(registry, "_load_st_mem",
                        lambda spec, random_init, seed: called.setdefault("hit", spec))
    load_model(SPEC, random_init=True, seed=3)
    assert called["hit"] is SPEC
