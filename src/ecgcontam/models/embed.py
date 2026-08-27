import numpy as np
import torch

from .registry import ModelSpec, pool_output, to_model_input


@torch.no_grad()
def extract_embeddings(model, spec: ModelSpec, signals: np.ndarray,
                       batch_size: int = 64, device: str = "cuda") -> np.ndarray:
    """Frozen forward pass -> (n, embed_dim). Never updates weights.

    `spec` carries the per-model input contract: HuBERT-ECG wants the 12 leads
    flattened into one sequence, and returns (b, T, 768) needing a mean-pool.
    """
    model = model.to(device).eval()
    if signals.shape[0] == 0:
        return np.zeros((0, spec.embed_dim), dtype=np.float32)
    chunks = []
    for start in range(0, signals.shape[0], batch_size):
        batch = to_model_input(spec, signals[start:start + batch_size]).to(device)
        chunks.append(pool_output(model(batch)).float().cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)
