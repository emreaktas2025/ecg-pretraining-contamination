# ruff: noqa
# Adopted verbatim from /scratch, where it was written and run as a
# one-off diagnostic. Committed unmodified so the results it produced
# stay reproducible; not linted, because reformatting it would make the
# committed script differ from the one that actually ran.
"""Is ECG-FM's forward deterministic? If not, every probe number is noise."""
import inspect
import numpy as np
import torch
from ecgcontam.models.registry import MODELS, load_model

spec = MODELS["ecg_fm"]
m = load_model(spec).eval()
x = torch.from_numpy(np.random.default_rng(0).normal(size=(2, 12, 2500)).astype("f4"))

print("forward signature:", inspect.signature(m.forward))

def feats(**kw):
    with torch.no_grad():
        o = m(source=x, **kw)
    return o["features"].mean(dim=1).numpy(), tuple(o["x"].shape)

print("\n=== default (mask unspecified) ===")
a, xa = feats(); b, xb = feats()
print("  run1 x", xa, " run2 x", xb)
print("  features identical across runs:", bool(np.allclose(a, b)))
print("  max abs diff: %.6g" % float(np.abs(a - b).max()))

for kw in ({"mask": False}, {"mask": False, "features_only": True}, {"features_only": True}):
    label = ",".join("%s=%s" % kv for kv in kw.items())
    try:
        a1, x1 = feats(**kw); a2, x2 = feats(**kw)
        print("\n=== %s ===" % label)
        print("  x", x1, x2)
        print("  features identical across runs:", bool(np.allclose(a1, a2)))
        print("  max abs diff: %.6g" % float(np.abs(a1 - a2).max()))
    except Exception as e:
        print("\n=== %s -> %s: %s" % (label, type(e).__name__, str(e)[:100]))
