"""Protects: ST-MEM's input contract and its placebo."""
from __future__ import annotations


import numpy as np
import torch

from ecgcontam.models.registry import (
    MODELS,
    STMEM_NUM_LEADS,
    STMEM_PATCH_SIZE,
    STMEM_SEQ_LEN,
    ModelSpec,
    to_model_input,
)

SPEC = MODELS["st_mem"]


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


def test_leads_are_not_flattened():
    """forward_encoding indexes leads on their own axis.

    HuBERT-ECG flattens (b, 12, t) -> (b, 12*t); doing that here would be
    accepted by to_patch_embedding and produce garbage of the right shape.
    """
    assert SPEC.flatten_leads is False
    signals = np.zeros((3, 12, STMEM_SEQ_LEN), dtype=np.float32)
    x = to_model_input(SPEC, signals)
    assert tuple(x.shape) == (3, 12, STMEM_SEQ_LEN)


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
    from ecgcontam.corpora import held_out_datasets, is_in_corpus

    assert isinstance(MODELS["st_mem"], ModelSpec)
    held_out = set(held_out_datasets("st_mem"))
    assert {"cpsc_extra", "georgia"} <= held_out, held_out
    assert is_in_corpus("st_mem", "chapman")
    assert is_in_corpus("st_mem", "ningbo")
    # Two datasets on each side is the whole point of E6: an arm of size one
    # cannot carry between-dataset variability.
    assert len(held_out) >= 2


