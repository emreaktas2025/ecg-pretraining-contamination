"""Unit tests for ecgcontam.models.registry, focused on the parts a real
ECG-FM checkpoint cannot exercise on this machine: `pool_output`'s dict
branch, `to_model_input`'s unflattened path, `load_model("ecg_fm", ...)`'s
error handling, and the random-init reinit helper. fairseq_signals is not
installed here (cluster-only, see Task 0), so every ecg_fm path below is
exercised via stubs/monkeypatching rather than the real loader or weights.
"""
import sys
import types

import numpy as np
import pytest
import torch

from ecgcontam.models.registry import (
    ECGFM_CHECKPOINT_ENV,
    MODELS,
    ModelSpec,
    _reinit_ecg_fm_random_init,
    load_model,
    pool_output,
    to_model_input,
)

ECG_FM_SPEC = MODELS["ecg_fm"]
HUBERT_SPEC = MODELS["hubert_ecg"]


# --- pool_output: features vs. x -------------------------------------------

def test_pool_output_selects_x_not_features_from_ecg_fm_shaped_dict():
    """Mutation guard (Critical, per task brief). R22 INVERTS this test's
    previous version, which encoded the Controller's original (wrong)
    contract -- it must not simply be deleted, since that would silently
    remove the mutation guard rather than fix its direction.

    Under the CORRECT, measured contract
    (`model(source=x, mask=False, features_only=True)`), a real ECG-FM
    forward pass at 5s@500Hz/batch 2 returns
        {'x': (2, 156, 768), 'features': (2, 156, 256), ...}
    `x` -- 768 == encoder_embed_dim -- is the 12-layer TRANSFORMER output and
    must be pooled. `features` -- 256 == conv channel count, and not even
    equal to the registry's declared embed_dim=768 -- is the shallow 4-layer
    CNN stem's output and must never be pooled. The two keys here are given
    distinct shapes AND distinct fill values (matching the real measured
    shapes) so that a `pool_output` mutated to read `out["features"]`
    instead of `out["x"]` fails this test both by shape (mean over dim=1 of
    a (2, 156, 256) tensor is (2, 256), not (2, 768)) and, if it somehow
    lined up in shape by coincidence, by value.
    """
    out = {
        "x": torch.full((2, 156, 768), 1.0),                # correct: transformer output
        "features": torch.full((2, 156, 256), 9.0),         # WRONG head -- must be ignored
        "features_pen": torch.tensor(0.0),
        "prob_perplexity": torch.tensor(0.0),
        "code_perplexity": torch.tensor(0.0),
    }
    pooled = pool_output(out)
    assert pooled.shape == (2, 768), (
        f"got shape {tuple(pooled.shape)}; picking out['features'] instead of "
        f"out['x'] would give (2, 256)"
    )
    assert torch.allclose(pooled, torch.full((2, 768), 1.0)), (
        "pooled values do not match out['x']'s fill value -- "
        "pool_output did not select the right dict key"
    )


def test_pool_output_dict_without_x_key_raises():
    """No recognised key -> raise, never guess (task brief constraint)."""
    with pytest.raises(KeyError):
        pool_output({"features": torch.zeros(3, 2, 4), "prob_perplexity": torch.tensor(0.0)})


def test_pool_output_still_handles_hubert_ecg_last_hidden_state():
    class FakeOutput:
        last_hidden_state = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    pooled = pool_output(FakeOutput())
    assert pooled.shape == (2, 4)


def test_pool_output_passes_through_a_2d_tensor_unchanged():
    h = torch.randn(5, 8)
    assert torch.equal(pool_output(h), h)


# --- to_model_input: the unflattened (ECG-FM) path -------------------------

def test_to_model_input_leaves_b12t_unflattened_when_flatten_leads_false():
    sig = np.random.randn(3, 12, 40).astype(np.float32)
    x = to_model_input(ECG_FM_SPEC, sig)
    assert x.shape == (3, 12, 40)
    assert torch.equal(x, torch.from_numpy(sig))


def test_to_model_input_flattens_when_flatten_leads_true():
    sig = np.random.randn(3, 12, 40).astype(np.float32)
    x = to_model_input(HUBERT_SPEC, sig)
    assert x.shape == (3, 12 * 40)


# --- MODELS registry entry --------------------------------------------------

def test_ecg_fm_is_registered_with_the_verified_values():
    spec = ECG_FM_SPEC
    assert spec.native_fs == 500
    assert spec.seconds == 5
    assert spec.embed_dim == 768
    assert spec.flatten_leads is False
    assert spec.forward_kwarg == "source"
    assert spec.checkpoint.endswith("mimic_iv_ecg_physionet_pretrained.pt")
    assert "finetuned" not in spec.checkpoint, (
        "ecg_fm must never default to the supervised finetuned checkpoint"
    )


def test_ecg_fm_forward_kwargs_carry_the_mandatory_mask_and_features_only():
    """R22 mutation guard: mask=False and features_only=True are NOT optional
    perf knobs -- dropping mask=False makes the forward pass measured
    non-deterministic (68.6 max abs diff between identical-input runs), and
    dropping features_only=True flips 'x'/'features' back to the wrong-layer
    meaning (see registry.py's module docstring, R22). If a future edit
    drops either from MODELS["ecg_fm"], this must fail.
    """
    assert dict(ECG_FM_SPEC.forward_kwargs) == {"mask": False, "features_only": True}


def test_hubert_ecg_forward_kwarg_is_none_ie_positional():
    assert HUBERT_SPEC.forward_kwarg is None


def test_hubert_ecg_has_no_extra_forward_kwargs():
    """Constraint: HuBERT-ECG's behaviour must not change. It needs no extra
    fixed forward kwargs, unlike ecg_fm's mandatory mask=False/features_only=True."""
    assert HUBERT_SPEC.forward_kwargs == ()


# --- load_model("ecg_fm", ...) error handling ------------------------------

def test_load_model_ecg_fm_raises_actionable_error_without_fairseq_signals():
    """fairseq_signals is genuinely not installed on this machine (cluster-only
    dependency) -- this exercises the real import-failure path, no mocking."""
    assert "fairseq_signals" not in sys.modules or not hasattr(
        sys.modules.get("fairseq_signals"), "models")
    with pytest.raises(ImportError, match="fairseq_signals"):
        load_model(ECG_FM_SPEC)


def _install_fake_fairseq_signals(monkeypatch, build_fn):
    fake_pkg = types.ModuleType("fairseq_signals")
    fake_models = types.ModuleType("fairseq_signals.models")
    fake_models.build_model_from_checkpoint = build_fn
    fake_pkg.models = fake_models
    monkeypatch.setitem(sys.modules, "fairseq_signals", fake_pkg)
    monkeypatch.setitem(sys.modules, "fairseq_signals.models", fake_models)


def test_load_model_ecg_fm_raises_actionable_error_when_checkpoint_missing(
        monkeypatch, tmp_path):
    calls = []
    _install_fake_fairseq_signals(
        monkeypatch, lambda path: calls.append(path) or torch.nn.Linear(1, 1))
    missing = tmp_path / "does_not_exist.pt"
    monkeypatch.setenv(ECGFM_CHECKPOINT_ENV, str(missing))

    with pytest.raises(FileNotFoundError, match=str(missing)):
        load_model(ECG_FM_SPEC)
    assert calls == [], "must not attempt to build from a checkpoint that doesn't exist"


def test_load_model_ecg_fm_honours_the_env_var_override(monkeypatch, tmp_path):
    checkpoint = tmp_path / "custom.pt"
    checkpoint.write_bytes(b"not a real checkpoint, just needs to exist")
    calls = []

    def fake_build(path):
        calls.append(path)
        return torch.nn.Linear(4, 4)

    _install_fake_fairseq_signals(monkeypatch, fake_build)
    monkeypatch.setenv(ECGFM_CHECKPOINT_ENV, str(checkpoint))

    model = load_model(ECG_FM_SPEC)
    assert calls == [str(checkpoint)], (
        "load_model must read ECGCONTAM_ECGFM_CHECKPOINT at call time, not "
        "the hardcoded cluster default"
    )
    assert not model.training, "load_model must return the model in eval mode"


def test_load_model_ecg_fm_random_init_false_keeps_checkpoint_weights(
        monkeypatch, tmp_path):
    checkpoint = tmp_path / "custom.pt"
    checkpoint.write_bytes(b"stub")

    def fake_build(path):
        m = torch.nn.Linear(4, 4)
        torch.nn.init.zeros_(m.weight)   # stand-in for "trained" checkpoint values
        torch.nn.init.zeros_(m.bias)
        return m

    _install_fake_fairseq_signals(monkeypatch, fake_build)
    monkeypatch.setenv(ECGFM_CHECKPOINT_ENV, str(checkpoint))

    model = load_model(ECG_FM_SPEC, random_init=False)
    assert torch.all(model.weight == 0.0), (
        "random_init=False must not touch the loaded checkpoint's weights"
    )


def test_load_model_ecg_fm_random_init_true_actually_reinitialises_weights(
        monkeypatch, tmp_path):
    """The negative control depends on genuinely untrained weights. Set the
    'checkpoint' weights to all-zero (impossible for a real trained model,
    but a clean way to detect whether reinit happened at all), then confirm
    random_init=True moves them away from zero via reset_parameters (default
    nn.Linear init is kaiming-uniform, essentially never exactly zero)."""
    checkpoint = tmp_path / "custom.pt"
    checkpoint.write_bytes(b"stub")

    def fake_build(path):
        m = torch.nn.Linear(32, 32)
        torch.nn.init.zeros_(m.weight)
        torch.nn.init.zeros_(m.bias)
        return m

    _install_fake_fairseq_signals(monkeypatch, fake_build)
    monkeypatch.setenv(ECGFM_CHECKPOINT_ENV, str(checkpoint))

    model = load_model(ECG_FM_SPEC, random_init=True)
    assert not torch.all(model.weight == 0.0), (
        "random_init=True must actually reinitialise parameters, not just "
        "load the checkpoint and return it unchanged"
    )


def test_reinit_helper_raises_if_it_sweeps_zero_modules():
    """If handed a model with no reset_parameters-having submodules, the
    reinit helper must raise rather than silently returning the (still
    fully-trained) model, since that would make the negative control a
    no-op that looks like it worked."""
    class NoResettableParams(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.ones(4))   # raw Parameter, no reset_parameters

    with pytest.raises(RuntimeError, match="zero submodules"):
        _reinit_ecg_fm_random_init(NoResettableParams())


def test_reinit_helper_reinitialises_every_resettable_submodule():
    model = torch.nn.Sequential(
        torch.nn.Linear(8, 8), torch.nn.LayerNorm(8), torch.nn.Linear(8, 4))
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    _reinit_ecg_fm_random_init(model)
    assert not all(torch.all(p == 0.0) for p in model.parameters()), (
        "expected at least one parameter to move away from its zeroed value"
    )
    # LayerNorm's default reset sets weight=1, bias=0 -- deterministic, so
    # pin it exactly rather than only checking "something changed".
    assert torch.all(model[1].weight == 1.0)
    assert torch.all(model[1].bias == 0.0)


# --- kwarg dispatch (extract_embeddings <-> ModelSpec.forward_kwarg) -------

def test_extract_embeddings_calls_ecg_fm_with_source_kwarg_and_hubert_positionally():
    from ecgcontam.models.embed import extract_embeddings

    calls = []

    class RecordingModel(torch.nn.Module):
        def forward(self, *args, **kwargs):
            calls.append((args, kwargs))
            b = (args[0] if args else kwargs["source"]).shape[0]
            return torch.zeros(b, 8)

    sig = np.random.randn(2, 12, 10).astype(np.float32)

    extract_embeddings(RecordingModel(), ECG_FM_SPEC, sig, dataset="stub", batch_size=2, device="cpu")
    args, kwargs = calls[-1]
    assert args == (), "ecg_fm must be called with source=, not positionally"
    assert set(kwargs) == {"source", "mask", "features_only"}, (
        "ecg_fm must be called with source= AND the mandatory extra kwargs "
        "from spec.forward_kwargs (mask=False, features_only=True) -- "
        "dropping either reintroduces R22's nondeterminism/wrong-layer bug"
    )
    assert kwargs["mask"] is False
    assert kwargs["features_only"] is True

    calls.clear()
    hubert_flat_spec = ModelSpec("hubert_ecg", "x", native_fs=100, seconds=5,
                                 embed_dim=8, flatten_leads=True, forward_kwarg=None)
    extract_embeddings(RecordingModel(), hubert_flat_spec, sig, dataset="stub", batch_size=2, device="cpu")
    args, kwargs = calls[-1]
    assert kwargs == {}, "hubert_ecg must be called positionally, not with a kwarg"
    assert len(args) == 1
