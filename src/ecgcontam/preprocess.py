"""Bring every dataset onto a common (12, n_samples) float32 representation."""
from math import gcd

import numpy as np
from scipy.signal import resample_poly

STANDARD_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF",
                  "V1", "V2", "V3", "V4", "V5", "V6"]


def resample_signal(sig: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    if fs_in == fs_out:
        return sig.astype(np.float32, copy=False)
    g = gcd(int(fs_in), int(fs_out))
    return resample_poly(sig, fs_out // g, fs_in // g, axis=-1).astype(np.float32)


def center_crop(sig: np.ndarray, n_samples: int) -> np.ndarray:
    n = sig.shape[-1]
    if n == n_samples:
        return sig.astype(np.float32, copy=False)
    if n > n_samples:
        start = (n - n_samples) // 2
        return sig[..., start:start + n_samples].astype(np.float32)
    out = np.zeros(sig.shape[:-1] + (n_samples,), dtype=np.float32)
    start = (n_samples - n) // 2
    out[..., start:start + n] = sig
    return out


def reorder_leads(sig: np.ndarray, leads_in: list[str]) -> np.ndarray:
    index = {name: i for i, name in enumerate(leads_in)}
    missing = [n for n in STANDARD_LEADS if n not in index]
    if missing:
        raise ValueError(f"missing leads: {missing}")
    return sig[[index[n] for n in STANDARD_LEADS], :].astype(np.float32)


def prepare(sig, fs_in: int, leads_in: list[str], fs_out: int, seconds: int) -> np.ndarray:
    sig = reorder_leads(np.asarray(sig, dtype=np.float32), leads_in)
    sig = resample_signal(sig, fs_in, fs_out)
    return center_crop(sig, fs_out * seconds)
