# ruff: noqa
# Adopted verbatim from /scratch, where it was written and run as a
# one-off diagnostic. Committed unmodified so the results it produced
# stay reproducible; not linted, because reformatting it would make the
# committed script differ from the one that actually ran.
"""Discover ECG-FM load path, embedding dim, and input contract from the real checkpoint.

Task 5 registry ships ecg_fm with unknown embed_dim / input shape because the
checkpoint cannot be loaded with transformers. This answers those from the real
weights. Prints findings; changes nothing.
"""
import inspect
import traceback
from pathlib import Path

import torch

CKPT = Path("/scratch/maktas2/ecgcontam/checkpoints/mimic_iv_ecg_physionet_pretrained.pt")

print("=" * 70)
print("1. loaders exposed by fairseq_signals")
import fairseq_signals
from fairseq_signals import models as fsm
print("   candidates:", [n for n in dir(fsm) if "checkpoint" in n.lower() or "build" in n.lower()])

print("=" * 70)
print("2. raw checkpoint structure")
raw = torch.load(CKPT, map_location="cpu")
print("   top-level keys:", list(raw.keys())[:10])
cfg = raw.get("cfg")
if cfg is not None and hasattr(cfg, "get"):
    for section in ("model", "task"):
        sec = cfg.get(section)
        if sec is None:
            continue
        for k in ("_name", "encoder_embed_dim", "encoder_layers", "conv_feature_layers",
                  "sample_rate", "normalize", "in_d", "max_sample_size"):
            try:
                if k in sec:
                    v = sec[k]
                    v = str(v)[:120]
                    print("   cfg." + section + "." + k + " = " + v)
            except Exception:
                pass

sd = raw.get("model", {})
print("   state_dict tensors:", len(sd))
if sd:
    print("   params: %.1fM" % (sum(v.numel() for v in sd.values()) / 1e6))

print("=" * 70)
print("3. build the model")
model = None
try:
    from fairseq_signals.models import build_model_from_checkpoint
    print("   sig:", inspect.signature(build_model_from_checkpoint))
    model = build_model_from_checkpoint(str(CKPT))
    print("   BUILT:", type(model).__name__)
except Exception:
    traceback.print_exc()

if model is None:
    raise SystemExit("could not build model")

model.eval()
print("   params: %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6))

print("=" * 70)
print("4. forward-pass contract, (B, leads, T)")
for secs, fs in ((5, 500), (10, 500), (5, 100), (10, 100)):
    x = torch.randn(2, 12, secs * fs)
    for kw in ("source", "x"):
        try:
            with torch.no_grad():
                out = model(**{kw: x})
            if isinstance(out, dict):
                shapes = {k: tuple(v.shape) for k, v in out.items() if torch.is_tensor(v)}
            else:
                shapes = {"out": tuple(out.shape)}
            print("   %ds@%dHz in %s kw=%s -> %s" % (secs, fs, tuple(x.shape), kw, shapes))
            break
        except Exception as e:
            print("   %ds@%dHz kw=%s -> %s: %s" % (secs, fs, kw, type(e).__name__, str(e)[:90]))
