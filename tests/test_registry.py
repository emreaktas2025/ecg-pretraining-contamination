"""Protects: model loading: the right output is pooled, and the placebo's weights are truly re-randomised."""
import sys
import types

import torch

from ecgcontam.models.registry import (
    ECGFM_CHECKPOINT_ENV,
    MODELS,
    _reinit_ecg_fm_random_init,
    load_model,
    pool_output,
    random_init_coverage,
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


# --- to_model_input: the unflattened (ECG-FM) path -------------------------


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


# --- load_model("ecg_fm", ...) error handling ------------------------------


def _install_fake_fairseq_signals(monkeypatch, build_fn):
    fake_pkg = types.ModuleType("fairseq_signals")
    fake_models = types.ModuleType("fairseq_signals.models")
    fake_models.build_model_from_checkpoint = build_fn
    fake_pkg.models = fake_models
    monkeypatch.setitem(sys.modules, "fairseq_signals", fake_pkg)
    monkeypatch.setitem(sys.modules, "fairseq_signals.models", fake_models)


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


# --- load_model(..., random_init=True) is seeded/reproducible end-to-end ---


# --- pretrained path is untouched by this change ----------------------------


# --- kwarg dispatch (extract_embeddings <-> ModelSpec.forward_kwarg) -------

