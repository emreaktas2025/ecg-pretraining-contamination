"""Checkpoints verified 2026-08-26. The two models do NOT share a loader or an
input contract -- see the Checkpoint verification table above."""
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class ModelSpec:
    name: str
    checkpoint: str
    native_fs: int
    seconds: int
    embed_dim: int
    flatten_leads: bool     # HuBERT-ECG concatenates leads into one sequence


MODELS: dict[str, ModelSpec] = {
    # VERIFIED: loads, 93.1M params, 768-dim, flattened (b, 12*n) input.
    "hubert_ecg": ModelSpec("hubert_ecg", "Edoardo-Coppola/hubert-ecg-base",
                            native_fs=100, seconds=5, embed_dim=768, flatten_leads=True),
    # ECG-FM (Controller Ruling R10): deliberately absent from MODELS. It ships
    # fairseq .pt weights and needs fairseq_signals built from source on the
    # HPC cluster -- a separate, out-of-scope step (see Task 0 Step 4). The
    # `load_model` branch below stays so callers get a clear NotImplementedError
    # rather than a silent KeyError once that step lands.
}


def load_model(spec: ModelSpec, random_init: bool = False):
    if spec.name == "hubert_ecg":
        from transformers import AutoConfig, AutoModel
        if random_init:
            cfg = AutoConfig.from_pretrained(spec.checkpoint, trust_remote_code=True)
            return AutoModel.from_config(cfg, trust_remote_code=True).eval()
        return AutoModel.from_pretrained(spec.checkpoint, trust_remote_code=True).eval()
    if spec.name == "ecg_fm":
        raise NotImplementedError("ECG-FM loader lands in Task 0 Step 4 via fairseq_signals")
    raise KeyError(spec.name)


def to_model_input(spec: ModelSpec, signals: np.ndarray) -> torch.Tensor:
    """(n, 12, t) -> whatever this model actually expects."""
    x = torch.from_numpy(np.ascontiguousarray(signals, dtype=np.float32))
    return x.reshape(x.shape[0], -1) if spec.flatten_leads else x


def pool_output(out) -> torch.Tensor:
    """Reduce a model's output to (b, embed_dim). HuBERT-ECG returns (b, T, 768)."""
    h = out.last_hidden_state if hasattr(out, "last_hidden_state") else (
        out[0] if isinstance(out, (tuple, list)) else out)
    return h.mean(dim=1) if h.dim() == 3 else h
