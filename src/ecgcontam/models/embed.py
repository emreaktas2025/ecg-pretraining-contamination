import numpy as np
import torch

from .registry import ModelSpec, pool_output, to_model_input


def _call_model(model, spec: ModelSpec, x: torch.Tensor):
    """Dispatch a forward pass per `spec.forward_kwarg`/`forward_kwargs`,
    never by model name.

    `forward_kwarg` (None means positional -- HuBERT-ECG's `model(x)`; a
    string names the kwarg the input must be passed under -- ECG-FM's
    `model(source=x)`) controls where the INPUT tensor goes. `forward_kwargs`
    is a separate, generic set of EXTRA fixed kwargs merged into every call
    regardless of the input's placement -- e.g. ECG-FM's mandatory
    `mask=False, features_only=True` (see registry.py's module docstring,
    R22, for why: without them the forward pass is measured
    non-deterministic and reads the wrong tensor). Both are read generically
    off `spec`; no model name is ever special-cased here.
    """
    extra = dict(spec.forward_kwargs)
    if spec.forward_kwarg is None:
        return model(x, **extra)
    return model(**{spec.forward_kwarg: x}, **extra)


@torch.no_grad()
def extract_embeddings(model, spec: ModelSpec, signals: np.ndarray,
                       batch_size: int = 64, device: str = "cuda") -> np.ndarray:
    """Frozen forward pass -> (n, embed_dim). Never updates weights.

    `spec` carries the per-model input contract: HuBERT-ECG wants the 12 leads
    flattened into one sequence, and returns (b, T, 768) needing a mean-pool.
    ECG-FM keeps leads unflattened and must be called as
    `model(source=x, mask=False, features_only=True)` -- the input placement
    via `spec.forward_kwarg` and the extra fixed kwargs via
    `spec.forward_kwargs`, both dispatched generically by `_call_model`.
    """
    model = model.to(device).eval()
    if signals.shape[0] == 0:
        return np.zeros((0, spec.embed_dim), dtype=np.float32)
    chunks = []
    for start in range(0, signals.shape[0], batch_size):
        batch = to_model_input(spec, signals[start:start + batch_size]).to(device)
        out = _call_model(model, spec, batch)
        chunks.append(pool_output(out).float().cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)
