import numpy as np, torch, pytest
from ecgcontam.models.embed import extract_embeddings
from ecgcontam.models.registry import ModelSpec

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
    out = extract_embeddings(model, SPEC, sig, batch_size=2, device="cpu")
    assert out.shape == (5, 8)
    assert out.dtype == np.float32


def test_batching_does_not_change_the_result():
    torch.manual_seed(0)
    model = StubEncoder()
    sig = np.random.randn(7, 12, 1000).astype(np.float32)
    a = extract_embeddings(model, SPEC, sig, batch_size=7, device="cpu")
    b = extract_embeddings(model, SPEC, sig, batch_size=2, device="cpu")
    assert np.allclose(a, b, atol=1e-5)


def test_runs_under_no_grad_so_weights_are_never_updated():
    model = StubEncoder()
    before = model.proj.weight.detach().clone()
    extract_embeddings(model, SPEC, np.random.randn(3, 12, 1000).astype(np.float32),
                       batch_size=2, device="cpu")
    assert torch.equal(model.proj.weight, before)


def test_empty_input_returns_empty_not_error():
    out = extract_embeddings(StubEncoder(), SPEC, np.zeros((0, 12, 1000), np.float32),
                             batch_size=4, device="cpu")
    assert out.shape == (0, 8)


def test_sequence_output_is_mean_pooled_over_time():
    """R1: a (b, T, dim) model output must come back mean-pooled over T, with
    the pooled value equal to the known mean for a known input -- not merely
    the right shape."""
    model = StubSequenceEncoder(dim=8, t_out=4)
    sig = np.random.randn(3, 12, 1000).astype(np.float32)
    out = extract_embeddings(model, SPEC, sig, batch_size=3, device="cpu")
    assert out.shape == (3, 8)
    assert out.dtype == np.float32
    # arange(4).mean() == 1.5, identical across every batch row and dim.
    assert np.allclose(out, 1.5, atol=1e-5)
