# ruff: noqa
# Adopted verbatim from /scratch, where it was written and run as a
# one-off diagnostic. Committed unmodified so the results it produced
# stay reproducible; not linted, because reformatting it would make the
# committed script differ from the one that actually ran.
"""Which key is the TRANSFORMER output and which is the pre-transformer conv output?

Decisive because probing conv features means probing a 4-layer CNN, not the
12-layer foundation model the paper is about.
"""
import numpy as np, torch
from ecgcontam.models.registry import MODELS, load_model

spec = MODELS["ecg_fm"]
m = load_model(spec).eval()
x = torch.from_numpy(np.random.default_rng(0).normal(size=(2, 12, 2500)).astype("f4"))

with torch.no_grad():
    o = m(source=x, mask=False, features_only=True)
print("keys:", {k: (tuple(v.shape) if torch.is_tensor(v) else type(v).__name__) for k, v in o.items()})

X, F = o["x"], o["features"]
print("\nx        shape %s  mean %+.4f  std %.4f" % (tuple(X.shape), X.mean(), X.std()))
print("features shape %s  mean %+.4f  std %.4f" % (tuple(F.shape), F.mean(), F.std()))
print("x is features:", bool(torch.equal(X, F)))
print("max|x-features| = %.4f" % float((X - F).abs().max()))

# Decisive: run the conv extractor alone and see which key it reproduces.
with torch.no_grad():
    conv = m.feature_extractor(x).transpose(1, 2)      # (B, T, C)
    proj = m.post_extract_proj(conv) if getattr(m, "post_extract_proj", None) is not None else conv
print("\nconv extractor out:", tuple(conv.shape), " after post_extract_proj:", tuple(proj.shape))
print("proj == features :", bool(torch.allclose(proj, F, atol=1e-5)))
print("proj == x        :", bool(torch.allclose(proj, X, atol=1e-5)))
print("\n=> the key that does NOT equal the conv projection is the transformer output.")
