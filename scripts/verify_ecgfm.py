"""Cluster-only ground-truth check for ECG-FM's forward contract (Controller
Rulings R21/R22 -- see `ecgcontam.models.registry`'s module docstring for the
full story and the measured numbers this script's assertions encode).

Run ONLY on the cluster: it imports `fairseq_signals` and loads the real
90.9M-parameter checkpoint via `ecgcontam.models.registry.load_model`. This
machine has neither the package nor the checkpoint staged, by design (see
`load_model`'s own ImportError message) -- do not attempt to run this here.

Steps:
  [1] load the model, report basic structure.
  [2] one forward pass under the DEFAULT (uncorrected) call -- `model(source=x)`
      with masking left at its default -- reported for reference only; this
      is NOT what the pipeline calls.
  [3] two forward passes with masking left at its default over IDENTICAL
      input -- reports the max abs diff in `out["features"]`, reproducing
      the non-determinism R22 caught (measured 68.6136 on 2026-08-26 against
      the real checkpoint, jobs 1772654/1772770/1772861).
  [4] THE CORRECTED, PIPELINE-USED CONTRACT:
      `model(source=x, mask=False, features_only=True)`. Asserts
      `pool_output(out) == out["x"].mean(dim=1)` exactly, that `out["x"]`'s
      last dim equals `spec.embed_dim` (768, not the 256-dim conv-stem
      `out["features"]`), and that two such calls over identical input are
      bit-identical. [4b] repeats the determinism check through the
      pipeline's own `extract_embeddings`, end to end.

Any FAIL here means the real checkpoint's contract has drifted from what
`ecgcontam.models.registry.pool_output` / `ModelSpec.forward_kwargs` assume --
fix the registry before trusting any embeddings extracted with it.
"""
import argparse
import sys

import numpy as np
import torch

from ecgcontam.models.embed import extract_embeddings
from ecgcontam.models.registry import (
    MODELS,
    load_model,
    pool_output,
    random_init_coverage,
    to_model_input,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    spec = MODELS["ecg_fm"]
    print(f"[1] loading ecg_fm (native_fs={spec.native_fs}, seconds={spec.seconds}, "
          f"embed_dim={spec.embed_dim}, forward_kwarg={spec.forward_kwarg!r}, "
          f"forward_kwargs={dict(spec.forward_kwargs)}, device={args.device})")
    model = load_model(spec).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"    loaded. {n_params / 1e6:.1f}M params, eval={not model.training}")

    rng = np.random.default_rng(args.seed)
    t = spec.native_fs * spec.seconds
    signals = rng.standard_normal((2, 12, t)).astype(np.float32)
    x = to_model_input(spec, signals).to(args.device)

    print("[2] one forward pass under the DEFAULT (uncorrected) call -- "
          "model(source=x), masking at its default -- reference only, NOT "
          "what this pipeline calls:")
    with torch.no_grad():
        out_default = model(source=x)
    for k, v in out_default.items():
        shape = tuple(v.shape) if hasattr(v, "shape") else None
        print(f"      out[{k!r}] -> {shape}")

    print("[3] non-determinism check: two forward passes, IDENTICAL input, "
          "masking left at its default (the bug R22 caught). Measured on "
          "the real checkpoint on 2026-08-26: max abs diff 68.6136 in "
          "out['features'].")
    with torch.no_grad():
        run_a = model(source=x)
        run_b = model(source=x)
    key = "features" if "features" in run_a else next(iter(run_a))
    diff = (run_a[key] - run_b[key]).abs().max().item()
    print(f"      max abs diff in out[{key!r}] across two identical-input "
          f"passes: {diff:.4f}")
    if diff == 0.0:
        print("      NOTE: diff is exactly 0 here -- if this checkpoint "
              "build genuinely disables masking by default, re-verify R22's "
              "premise before trusting step [4] blindly (it should still "
              "pass regardless, since mask=False is explicit there).")

    print("[4] THE CORRECTED, PIPELINE-USED CONTRACT: "
          "model(source=x, mask=False, features_only=True); "
          "pool_output(out) must equal out['x'].mean(dim=1) exactly.")
    with torch.no_grad():
        out_a = model(source=x, mask=False, features_only=True)
        out_b = model(source=x, mask=False, features_only=True)

    for k, v in out_a.items():
        shape = tuple(v.shape) if hasattr(v, "shape") else None
        print(f"      out[{k!r}] -> {shape}")

    if "x" not in out_a:
        sys.exit(
            f"FAIL: out['x'] missing under features_only=True; keys present: "
            f"{sorted(out_a.keys())}. The checkpoint's contract has changed -- "
            f"registry.pool_output and ModelSpec.forward_kwargs need "
            f"re-verification against the real checkpoint (see R22)."
        )
    if out_a["x"].shape[-1] != spec.embed_dim:
        sys.exit(
            f"FAIL: out['x'] last dim is {out_a['x'].shape[-1]}, expected "
            f"{spec.embed_dim} (spec.embed_dim). If this is 256, 'x' has "
            f"reverted to the conv-stem meaning -- do not trust "
            f"pool_output's key choice without re-deriving the contract."
        )

    manual = out_a["x"].mean(dim=1)
    pooled = pool_output(out_a)
    if not torch.equal(pooled, manual):
        max_diff = (pooled - manual).abs().max().item()
        sys.exit(
            f"FAIL: pool_output(out) != out['x'].mean(dim=1), max abs diff "
            f"{max_diff:.6f}. pool_output has drifted from the contract "
            f"this script checks -- fix registry.pool_output first."
        )
    print(f"      OK: pool_output(out) == out['x'].mean(dim=1), shape "
          f"{tuple(pooled.shape)}")

    if not torch.equal(out_a["x"], out_b["x"]):
        max_diff = (out_a["x"] - out_b["x"]).abs().max().item()
        sys.exit(
            f"FAIL: two forward passes with mask=False, features_only=True "
            f"over IDENTICAL input produced different out['x'] (max abs "
            f"diff {max_diff:.6f}). mask=False is not actually eliminating "
            f"this checkpoint build's non-determinism -- do not trust any "
            f"embeddings extracted from it until this is understood."
        )
    print("      OK: two forward passes with mask=False, features_only=True "
          "are bit-identical (out['x']).")

    print("[4b] end-to-end determinism through the pipeline's own "
          "extract_embeddings, same signals, twice:")
    emb_a = extract_embeddings(model, spec, signals, dataset="verify_ecgfm_diagnostic",
                               batch_size=2, device=args.device)
    emb_b = extract_embeddings(model, spec, signals, dataset="verify_ecgfm_diagnostic",
                               batch_size=2, device=args.device)
    if not np.array_equal(emb_a, emb_b):
        sys.exit(
            "FAIL: extract_embeddings is not deterministic across repeated "
            "calls on identical input for ecg_fm -- see registry.py's R22 "
            "docstring."
        )
    print(f"      OK: extract_embeddings bit-identical, shape {emb_a.shape}")

    print("[5] random-init coverage on THIS checkpoint -- the number the "
          "paper's negative-control paragraph has to state:")
    frac, unchanged = random_init_coverage(
        load_model(spec), load_model(spec, random_init=True))
    print(f"      {frac * 100:.2f}% of parameter elements differ from pretrained")
    if unchanged:
        print(f"      {len(unchanged)} tensor(s) STILL AT PRETRAINED VALUES:")
        for name in unchanged:
            print(f"        {name}")
        sys.exit(
            f"FAIL: random-init coverage is {frac * 100:.2f}%, not 100%. The "
            f"random-init negative control is measuring a partly-pretrained "
            f"encoder, which weakens it in exactly the direction that flatters "
            f"the paper. Either fix _reinit_ecg_fm_random_init to reach the "
            f"tensors above, or state this measured percentage and name them "
            f"in the paper -- do not report the control as a clean one."
        )
    print("      OK: 100% coverage, no tensor left at its pretrained value.")

    print("\nALL CHECKS PASSED: ecg_fm's forward contract on this checkpoint "
          "matches registry.py's documented, corrected contract (R22), and its "
          "random-init control re-draws every parameter.")


if __name__ == "__main__":
    main()
