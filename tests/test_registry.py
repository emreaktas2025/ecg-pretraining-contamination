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
    random_init_coverage,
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


# --- weight-norm gap regression (the measured 94.72%-clean bug) -----------

def _weight_norm_conv_stub() -> torch.nn.Module:
    """A stub reproducing the real ECG-FM bug's shape: a Conv1d wrapped in
    `torch.nn.utils.parametrizations.weight_norm`, exactly the mechanism
    that left `conv_pos.pos_conv.0.parametrizations.weight.original0/1`
    (4,718,720 params, 5.19% of the real checkpoint) at their PRETRAINED
    values under a `reset_parameters()`-only sweep -- because
    `Conv1d.reset_parameters()` never touches the parametrization's own
    `original0`/`original1` tensors. `dim=2` mirrors fairseq's own
    `pos_conv` weight_norm call (kernel-dim-preserving), but the fix does
    not depend on that specific dim -- see the dim=0-default variant in
    `test_reinit_reconstructs_weight_norm_pair_with_dim0_default` below.
    """
    class WeightNormConv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            conv = torch.nn.Conv1d(16, 16, kernel_size=8, groups=4)
            self.pos_conv = torch.nn.utils.parametrizations.weight_norm(
                conv, name="weight", dim=2)

        def forward(self, x):
            return self.pos_conv(x)

    return WeightNormConv()


def test_reinit_changes_weight_norm_original0_and_original1_tensors():
    """Regression test for the measured bug (Controller measurement,
    conv_pos: 94.72% clean, 5.28% still pretrained). MUST FAIL against a
    `reset_parameters()`-only sweep -- verified by temporarily reverting
    `_reinit_ecg_fm_random_init` to that old body and re-running this test,
    see the task report for the failure transcript.
    """
    model = _weight_norm_conv_stub()
    pretrained = {
        name: p.detach().clone() for name, p in model.named_parameters()
    }

    _reinit_ecg_fm_random_init(model, seed=0)

    g_name = "pos_conv.parametrizations.weight.original0"
    v_name = "pos_conv.parametrizations.weight.original1"
    params = dict(model.named_parameters())
    assert g_name in params and v_name in params, (
        "stub's weight_norm parameter names changed unexpectedly -- "
        "update this test's names to match torch's actual naming scheme"
    )
    assert not torch.equal(params[g_name].detach(), pretrained[g_name]), (
        "original0 (g, the weight-norm magnitude) was left at its "
        "pretrained value -- this is the exact bug being fixed"
    )
    assert not torch.equal(params[v_name].detach(), pretrained[v_name]), (
        "original1 (v, the weight-norm direction) was left at its "
        "pretrained value -- this is the exact bug being fixed"
    )


def test_reinit_reconstructs_weight_norm_pair_with_dim0_default():
    """Same regression, but with weight_norm's own DEFAULT dim (dim=0,
    per-output-channel magnitude) rather than conv_pos's dim=2, to confirm
    the fix's dim-detection is structural and not hardcoded to dim=2."""
    conv = torch.nn.Conv1d(6, 6, kernel_size=3)
    module = torch.nn.utils.parametrizations.weight_norm(conv, name="weight")
    pretrained = {name: p.detach().clone() for name, p in module.named_parameters()}

    _reinit_ecg_fm_random_init(module, seed=0)

    params = dict(module.named_parameters())
    g_name = "parametrizations.weight.original0"
    v_name = "parametrizations.weight.original1"
    assert not torch.equal(params[g_name].detach(), pretrained[g_name])
    assert not torch.equal(params[v_name].detach(), pretrained[v_name])
    # self-consistency: g should equal ||v|| along the kept (dim=0) axis,
    # matching what a freshly-applied weight_norm would compute for g.
    expected_g = params[v_name].detach().norm(
        p=2, dim=[1, 2], keepdim=True)
    assert torch.allclose(params[g_name].detach(), expected_g, atol=1e-5)


def test_reinit_still_re_randomises_plain_reset_parameters_modules():
    """No-regression guard: modules with a normal `reset_parameters()` (no
    weight_norm involved) must still be swept, same as before this fix."""
    model = torch.nn.Sequential(
        torch.nn.Linear(8, 8), torch.nn.LayerNorm(8), torch.nn.Linear(8, 4))
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    _reinit_ecg_fm_random_init(model, seed=0)
    assert not all(torch.all(p == 0.0) for p in model.parameters())
    assert torch.all(model[1].weight == 1.0)
    assert torch.all(model[1].bias == 0.0)


def test_reinit_leftover_non_weight_norm_parameter_is_also_reinitialised():
    """A raw nn.Parameter that is neither owned by a reset_parameters()
    module NOR part of a weight-norm pair (standing in for mask_emb /
    quantizer.vars) must still be reinitialised by the structural
    "still equal to pretrained snapshot" sweep."""
    class HasStrayParameter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)
            self.mask_emb = torch.nn.Parameter(torch.full((6,), 3.0))

    model = HasStrayParameter()
    pretrained_mask_emb = model.mask_emb.detach().clone()

    _reinit_ecg_fm_random_init(model, seed=0)

    assert not torch.equal(model.mask_emb.detach(), pretrained_mask_emb), (
        "a stray raw nn.Parameter (standing in for mask_emb) was left at "
        "its pretrained value"
    )


# --- seeded reproducibility -------------------------------------------------

def test_reinit_is_reproducible_under_a_fixed_seed():
    def fresh():
        return _weight_norm_conv_stub()

    m1, m2 = fresh(), fresh()
    _reinit_ecg_fm_random_init(m1, seed=42)
    _reinit_ecg_fm_random_init(m2, seed=42)
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2), (
            "same seed must give bit-identical random-init weights -- the "
            "negative control must be repeatable"
        )


def test_reinit_differs_across_seeds():
    def fresh():
        return _weight_norm_conv_stub()

    m1, m2 = fresh(), fresh()
    _reinit_ecg_fm_random_init(m1, seed=1)
    _reinit_ecg_fm_random_init(m2, seed=2)
    assert any(
        not torch.equal(p1, p2) for p1, p2 in zip(m1.parameters(), m2.parameters())
    ), "different seeds must give different random-init weights"


def test_reinit_does_not_leak_global_rng_state():
    """The seeding must be local to the reinit call -- it must not perturb
    the caller's global torch RNG stream for unrelated code."""
    model = _weight_norm_conv_stub()
    torch.manual_seed(777)
    before = torch.random.get_rng_state()
    _reinit_ecg_fm_random_init(model, seed=0)
    after = torch.random.get_rng_state()
    assert torch.equal(before, after)


# --- random_init_coverage verification helper -------------------------------

def test_random_init_coverage_returns_1_0_for_fully_re_randomised_stub():
    model = _weight_norm_conv_stub()
    pretrained = _weight_norm_conv_stub()
    pretrained.load_state_dict(model.state_dict())  # start identical

    _reinit_ecg_fm_random_init(model, seed=0)

    frac, unchanged = random_init_coverage(pretrained, model)
    assert frac == 1.0
    assert unchanged == []


def test_random_init_coverage_names_the_unchanged_tensors_when_partial():
    """Simulates exactly the measured bug: a partially re-randomised model
    where the weight-norm pair was (hypothetically) never touched."""
    model = _weight_norm_conv_stub()
    pretrained = _weight_norm_conv_stub()
    pretrained.load_state_dict(model.state_dict())

    # Only reset the plain-reset_parameters()-having submodule, leaving the
    # weight-norm pair untouched -- reproduces the old, buggy behaviour
    # without going through the (now-fixed) helper.
    model.pos_conv.reset_parameters()

    frac, unchanged = random_init_coverage(pretrained, model)
    assert 0.0 < frac < 1.0
    assert unchanged == sorted([
        "pos_conv.parametrizations.weight.original0",
        "pos_conv.parametrizations.weight.original1",
    ])


def test_random_init_coverage_weighted_by_parameter_element_count():
    """Coverage must be weighted by numel (matching how 94.72% was
    originally measured), not by tensor count -- a huge unchanged tensor
    should dominate a tiny changed one."""
    pretrained = torch.nn.Module()
    pretrained.big = torch.nn.Parameter(torch.zeros(100))
    pretrained.small = torch.nn.Parameter(torch.zeros(4))

    other = torch.nn.Module()
    other.big = torch.nn.Parameter(torch.zeros(100))       # left unchanged
    other.small = torch.nn.Parameter(torch.ones(4))        # changed

    frac, unchanged = random_init_coverage(pretrained, other)
    assert frac == pytest.approx(4 / 104)
    assert unchanged == ["big"]


def test_random_init_coverage_raises_on_mismatched_parameter_names():
    a = torch.nn.Module()
    a.p = torch.nn.Parameter(torch.zeros(2))
    b = torch.nn.Module()
    b.q = torch.nn.Parameter(torch.zeros(2))
    with pytest.raises(ValueError, match="parameter names differ"):
        random_init_coverage(a, b)


# --- load_model(..., random_init=True) is seeded/reproducible end-to-end ---

def test_load_model_ecg_fm_random_init_is_reproducible_and_seed_sensitive(
        monkeypatch, tmp_path):
    checkpoint = tmp_path / "custom.pt"
    checkpoint.write_bytes(b"stub")

    def fake_build(path):
        conv = torch.nn.Conv1d(8, 8, kernel_size=4, groups=2)
        wrapped = torch.nn.utils.parametrizations.weight_norm(
            conv, name="weight", dim=2)
        torch.nn.init.zeros_(wrapped.bias)
        return wrapped

    _install_fake_fairseq_signals(monkeypatch, fake_build)
    monkeypatch.setenv(ECGFM_CHECKPOINT_ENV, str(checkpoint))

    m1 = load_model(ECG_FM_SPEC, random_init=True, seed=5)
    m2 = load_model(ECG_FM_SPEC, random_init=True, seed=5)
    m3 = load_model(ECG_FM_SPEC, random_init=True, seed=6)

    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2), "same seed must reproduce identical weights"
    assert any(
        not torch.equal(p1, p3) for p1, p3 in zip(m1.parameters(), m3.parameters())
    ), "different seed must give different weights"


# --- pretrained path is untouched by this change ----------------------------

def test_load_model_ecg_fm_pretrained_path_is_reproducible_across_loads(
        monkeypatch, tmp_path):
    """load_model(spec) (no random_init) must give identical parameters
    every time -- it always loads the same checkpoint bytes, and this
    change must not have perturbed that path at all."""
    checkpoint = tmp_path / "custom.pt"
    checkpoint.write_bytes(b"stub")

    def fake_build(path):
        # Fixed (non-random) values -- stands in for "reading the same
        # checkpoint bytes off disk every time", which is what the real
        # `build_model_from_checkpoint` does. Using `torch.nn.init.normal_`
        # here would be testing the wrong thing (RNG-draw equality, not
        # checkpoint-load determinism) and would fail spuriously.
        m = torch.nn.Linear(6, 6)
        with torch.no_grad():
            m.weight.copy_(torch.arange(36, dtype=torch.float32).reshape(6, 6))
            m.bias.copy_(torch.arange(6, dtype=torch.float32))
        return m

    _install_fake_fairseq_signals(monkeypatch, fake_build)
    monkeypatch.setenv(ECGFM_CHECKPOINT_ENV, str(checkpoint))

    m1 = load_model(ECG_FM_SPEC)
    m2 = load_model(ECG_FM_SPEC)
    assert torch.equal(m1.weight, m2.weight)
    assert torch.equal(m1.bias, m2.bias)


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
