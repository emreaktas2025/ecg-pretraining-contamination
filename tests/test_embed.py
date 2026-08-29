import numpy as np
import pytest
import torch

from ecgcontam.models.embed import extract_embeddings
from ecgcontam.models.registry import MODELS, ModelSpec

# A stand-in spec for these unit tests: leads are NOT flattened (flatten_leads
# =False), matching the stub encoders below, which expect (b, 12, t) input.
SPEC = ModelSpec(name="stub", checkpoint="stub", native_fs=100, seconds=10,
                 embed_dim=8, flatten_leads=False)


class StubEncoder(torch.nn.Module):
    """Mean-pools leads then projects; stands in for a real checkpoint.

    Returns an already-pooled (b, dim) output, exercising pool_output's
    passthrough path (h.dim() == 2).
    """
    def __init__(self, dim=8):
        super().__init__()
        self.proj = torch.nn.Linear(12, dim)
    def forward(self, x):                       # x: (b, 12, t)
        return self.proj(x.mean(dim=-1))        # (b, dim)


class StubSequenceEncoder(torch.nn.Module):
    """Returns (b, T, dim) -- the same shape HuBERT-ECG's last_hidden_state
    has -- so pool_output's mean-over-time path is actually exercised rather
    than assumed (Controller Ruling R1). Output does not depend on the input
    values, only on T, so the expected mean is known exactly: mean(0..T-1).
    """
    def __init__(self, dim=8, t_out=4):
        super().__init__()
        self.dim = dim
        self.t_out = t_out
    def forward(self, x):                       # x: (b, 12, t)
        b = x.shape[0]
        seq = torch.arange(self.t_out, dtype=torch.float32).view(1, self.t_out, 1)
        return seq.expand(b, self.t_out, self.dim).contiguous()


def test_returns_one_row_per_record():
    model = StubEncoder()
    sig = np.random.randn(5, 12, 1000).astype(np.float32)
    out = extract_embeddings(model, SPEC, sig, dataset="stub", batch_size=2, device="cpu")
    assert out.shape == (5, 8)
    assert out.dtype == np.float32


def test_batching_does_not_change_the_result():
    torch.manual_seed(0)
    model = StubEncoder()
    sig = np.random.randn(7, 12, 1000).astype(np.float32)
    a = extract_embeddings(model, SPEC, sig, dataset="stub", batch_size=7, device="cpu")
    b = extract_embeddings(model, SPEC, sig, dataset="stub", batch_size=2, device="cpu")
    assert np.allclose(a, b, atol=1e-5)


def test_runs_under_no_grad_so_weights_are_never_updated():
    model = StubEncoder()
    before = model.proj.weight.detach().clone()
    extract_embeddings(model, SPEC, np.random.randn(3, 12, 1000).astype(np.float32),
                       dataset="stub", batch_size=2, device="cpu")
    assert torch.equal(model.proj.weight, before)


def test_empty_input_returns_empty_not_error():
    out = extract_embeddings(StubEncoder(), SPEC, np.zeros((0, 12, 1000), np.float32),
                             dataset="stub", batch_size=4, device="cpu")
    assert out.shape == (0, 8)


def test_sequence_output_is_mean_pooled_over_time():
    """R1: a (b, T, dim) model output must come back mean-pooled over T, with
    the pooled value equal to the known mean for a known input -- not merely
    the right shape."""
    model = StubSequenceEncoder(dim=8, t_out=4)
    sig = np.random.randn(3, 12, 1000).astype(np.float32)
    out = extract_embeddings(model, SPEC, sig, dataset="stub", batch_size=3, device="cpu")
    assert out.shape == (3, 8)
    assert out.dtype == np.float32
    # arange(4).mean() == 1.5, identical across every batch row and dim.
    assert np.allclose(out, 1.5, atol=1e-5)


def test_flatten_is_lead_major_not_time_major():
    """Mutation-testing finding (Critical): `to_model_input` must flatten
    (12, t) into (12*t,) LEAD-MAJOR -- all t samples of lead 0, then all t
    samples of lead 1, etc. -- not time-major. A transpose regression
    (`x.transpose(1, 2).reshape(...)`) produces the exact right shape and
    dtype with no exception anywhere, so every order-agnostic stub above
    (mean/sum-based, or ignoring the input) is blind to it. This stub returns
    raw, un-pooled elements of the flattened input, so it is sensitive to
    their ORDER, not just their multiset.
    """
    class PositionalStub(torch.nn.Module):
        """Returns the first `dim` raw elements of the flattened (b, 12*t)
        input verbatim -- observes element order directly."""
        def __init__(self, dim=8):
            super().__init__()
            self.dim = dim
        def forward(self, x):           # x: (b, 12*t), flattened by to_model_input
            return x[:, :self.dim]

    flat_spec = ModelSpec(name="stub_flat", checkpoint="stub", native_fs=100,
                          seconds=10, embed_dim=8, flatten_leads=True)
    dim, t = 8, 1000   # dim << t, so "first `dim` samples" stays inside lead 0
    sig = np.zeros((2, 12, t), dtype=np.float32)
    for lead in range(12):
        sig[:, lead, :] = lead        # lead k is the constant value k, always

    out = extract_embeddings(PositionalStub(dim=dim), flat_spec, sig,
                             dataset="stub", batch_size=2, device="cpu")

    # Lead-major: the first `dim` (< t) flattened elements are ALL lead 0,
    # whose constant value is 0. Time-major would instead interleave leads
    # 0..dim-1 at time step 0, giving [0, 1, 2, ..., dim-1] -- not all zero.
    assert out.shape == (2, dim)
    assert np.allclose(out, 0.0), out


def test_eval_mode_is_enforced_even_if_caller_left_model_in_train_mode():
    """Mutation-testing finding (Important): `extract_embeddings` must call
    `.eval()` on the model itself -- even if the caller forgot and handed it
    a model still in `.train()` mode -- so dropout/batchnorm are
    deterministic. No stub above uses either, so train-vs-eval mode was
    unobservable; `nn.Dropout(p=1.0)` makes it directly observable: it zeros
    everything in train mode and is the identity in eval mode.
    """
    class DropoutStub(torch.nn.Module):
        def __init__(self, dim=8):
            super().__init__()
            self.proj = torch.nn.Linear(12, dim)
            self.drop = torch.nn.Dropout(p=1.0)
        def forward(self, x):                      # x: (b, 12, t)
            return self.drop(self.proj(x.mean(dim=-1)))

    model = DropoutStub(dim=8)
    model.train()   # caller forgot to switch to eval mode before calling us
    sig = np.random.randn(3, 12, 1000).astype(np.float32)

    out = extract_embeddings(model, SPEC, sig, dataset="stub", batch_size=3, device="cpu")

    # p=1.0 dropout zeros everything in TRAIN mode; only EVAL mode (identity)
    # can produce a non-zero output here, so this proves extract_embeddings
    # forces eval mode itself rather than trusting the caller.
    assert not np.allclose(out, 0.0)


# --- R22 determinism regression -------------------------------------------

class NoiseUnlessMaskedFalseStub(torch.nn.Module):
    """Stands in for the real ECG-FM checkpoint's measured behaviour
    (progress.md R22, probe jobs 1772654/1772770/1772861): wav2vec2-style
    masking makes the default forward NON-deterministic even in `.eval()`
    (measured max abs diff 68.6136 across two identical-input passes), and
    `mask=False` is what removes it (measured diff exactly 0). This stub
    reproduces that shape of bug directly: it injects large random noise
    into its output UNLESS called with `mask=False`, and it requires
    `features_only=True` (the other half of the mandatory contract -- under
    `features_only=True`, `x` means the 768-dim transformer output, per R22
    point 2). It does NOT ignore its kwargs, so this test exercises the real
    kwarg plumbing (`ModelSpec.forward_kwargs` -> `_call_model`) rather than
    trivially passing on a deterministic stub.
    """
    def forward(self, source, mask=True, features_only=False):
        assert features_only is True, (
            "ECG-FM must always be called with features_only=True -- "
            "without it, 'x'/'features' swap meaning (R22)"
        )
        b = source.shape[0]
        base = torch.arange(4 * 768, dtype=torch.float32).reshape(1, 4, 768)
        base = base.expand(b, 4, 768).clone()
        if mask is not False:
            # Mirrors the real checkpoint's measured 68.6136 max abs diff
            # between two identical-input passes when mask=False is dropped.
            base = base + torch.randn(b, 4, 768) * 100.0
        return {"x": base, "features": torch.zeros(b, 4, 256)}


def test_ecg_fm_extraction_is_deterministic_across_repeated_calls():
    """R22 regression: this is the guard that would have caught the
    Controller's original (wrong) forward contract before it ever reached
    the cluster. It uses the REAL `MODELS["ecg_fm"]` ModelSpec straight from
    the registry (not a hand-rolled spec), so it fails if a future edit
    drops `mask=False`/`features_only=True` from `forward_kwargs`: the stub
    above adds fresh random noise on every call unless it receives
    `mask=False`, so two extractions over identical input would stop being
    bit-identical the moment that kwarg is dropped.
    """
    spec = MODELS["ecg_fm"]
    model = NoiseUnlessMaskedFalseStub()
    sig = np.random.randn(3, 12, 2500).astype(np.float32)

    a = extract_embeddings(model, spec, sig, dataset="stub", batch_size=3, device="cpu")
    b = extract_embeddings(model, spec, sig, dataset="stub", batch_size=3, device="cpu")

    assert np.array_equal(a, b), (
        "extract_embeddings must be bit-identical across repeated calls on "
        "identical input for ecg_fm -- a mismatch means spec.forward_kwargs "
        "no longer carries mask=False (see R22 in registry.py's module "
        "docstring); the real checkpoint measured a 68.6136 max abs diff "
        "without it"
    )


# --- R26b: extract_embeddings must refuse to return non-finite embeddings --

class NonFiniteRowStub(torch.nn.Module):
    """Stands in for what actually happened on the cluster: a poisoned
    upstream (NaN) record produces an embedding row that is entirely
    non-finite, while every other row in the same batch is ordinary. Emits
    NaN in exactly one row (`bad_row`) of an otherwise all-zero output, so a
    guard that checks only a summary statistic (e.g. `.mean()`, which NaN
    would also corrupt) and one that actually checks every row are both
    exercised the same way here -- the point is that the OTHER rows being
    fine must not mask the one bad row.
    """
    def __init__(self, dim=8, bad_row=1):
        super().__init__()
        self.dim = dim
        self.bad_row = bad_row
    def forward(self, x):                      # x: (b, 12, t)
        b = x.shape[0]
        out = torch.zeros(b, self.dim)
        if self.bad_row < b:
            out[self.bad_row, 0] = float("nan")
        return out


def test_extract_embeddings_raises_on_non_finite_embedding_row_naming_model_and_dataset():
    """Controller Ruling R26b: this is the guard that should have caught the
    NaN embedding before it ever reached probe_auroc, three stages later.
    Must raise -- not return an array the caller could still np.save."""
    model = NonFiniteRowStub(dim=8, bad_row=1)
    sig = np.random.randn(3, 12, 1000).astype(np.float32)

    with pytest.raises(ValueError) as exc_info:
        extract_embeddings(model, SPEC, sig, dataset="georgia", batch_size=3, device="cpu")

    msg = str(exc_info.value)
    assert "stub" in msg       # model name (SPEC.name)
    assert "georgia" in msg    # dataset name
    assert "1/3" in msg        # how many rows are affected, out of how many


def test_extract_embeddings_raises_on_inf_embedding_row_too():
    """Do not check only for NaN -- Inf is just as unusable downstream."""
    class InfRowStub(torch.nn.Module):
        def forward(self, x):
            b = x.shape[0]
            out = torch.zeros(b, 8)
            out[0, 0] = float("inf")
            return out

    sig = np.random.randn(2, 12, 1000).astype(np.float32)
    with pytest.raises(ValueError, match="georgia"):
        extract_embeddings(InfRowStub(), SPEC, sig, dataset="georgia", batch_size=2, device="cpu")


def test_extract_embeddings_fully_finite_batch_is_returned_unaffected():
    """No non-finite rows -> extract_embeddings behaves exactly as before
    R26b: it returns normally, with no exception and no rows altered."""
    model = StubEncoder()
    sig = np.random.randn(4, 12, 1000).astype(np.float32)
    out = extract_embeddings(model, SPEC, sig, dataset="georgia", batch_size=4, device="cpu")
    assert out.shape == (4, 8)
    assert np.isfinite(out).all()
