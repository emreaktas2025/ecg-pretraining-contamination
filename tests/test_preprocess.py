"""Protects: resampling and cropping."""
import numpy as np
import pytest

from ecgcontam.preprocess import (
    STANDARD_LEADS,
    center_crop,
    prepare,
    reorder_leads,
    resample_signal,
)


def test_resample_changes_length_not_shape_rank():
    sig = np.random.randn(12, 4000).astype(np.float32)   # 8 s @ 500 Hz
    out = resample_signal(sig, 500, 100)
    assert out.shape == (12, 800)

def test_resample_is_identity_when_rates_match():
    sig = np.random.randn(12, 1000).astype(np.float32)
    assert np.allclose(resample_signal(sig, 500, 500), sig)

def test_center_crop_takes_the_middle():
    sig = np.arange(10, dtype=np.float32)[None, :]
    assert np.allclose(center_crop(sig, 4), np.array([[3, 4, 5, 6]]))

def test_center_crop_pads_when_too_short():
    sig = np.ones((12, 100), dtype=np.float32)
    out = center_crop(sig, 250)
    assert out.shape == (12, 250)
    assert out[:, 0].sum() == 0.0        # zero-padded at the edges

def test_reorder_leads_permutes_to_standard_order():
    leads_in = list(reversed(STANDARD_LEADS))
    sig = np.arange(12, dtype=np.float32)[:, None] * np.ones((12, 5), np.float32)
    out = reorder_leads(sig, leads_in)
    assert out[0, 0] == 11.0             # last row of input becomes lead I

def test_reorder_raises_on_missing_lead():
    with pytest.raises(ValueError, match="missing"):
        reorder_leads(np.zeros((2, 5), np.float32), ["I", "II"])

def test_prepare_end_to_end_gives_model_ready_shape():
    sig = np.random.randn(12, 4000).astype(np.float32)
    out = prepare(sig, fs_in=500, leads_in=STANDARD_LEADS, fs_out=100, seconds=10)
    assert out.shape == (12, 1000)
    assert out.dtype == np.float32
