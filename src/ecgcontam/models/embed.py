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
def extract_embeddings(model, spec: ModelSpec, signals: np.ndarray, *, dataset: str,
                       batch_size: int = 64, device: str = "cuda") -> np.ndarray:
    """Frozen forward pass -> (n, embed_dim). Never updates weights.

    `spec` carries the per-model input contract: HuBERT-ECG wants the 12 leads
    flattened into one sequence, and returns (b, T, 768) needing a mean-pool.
    ECG-FM keeps leads unflattened and must be called as
    `model(source=x, mask=False, features_only=True)` -- the input placement
    via `spec.forward_kwarg` and the extra fixed kwargs via
    `spec.forward_kwargs`, both dispatched generically by `_call_model`.

    `dataset` (the dataset name being embedded, e.g. `spec.name` from
    `ecgcontam.datasets.registry.DatasetSpec`) is keyword-only and REQUIRED
    -- not because embedding math needs it, but because the non-finite guard
    below needs it to name what broke. Making it a required keyword forces
    every call site to supply a real dataset name, so the guard's error
    message can never come back saying only "some dataset".

    Controller Ruling R26b: after extraction, if ANY embedding row is
    non-finite (NaN or Inf in any of its dimensions), this raises instead of
    returning -- deliberately inside this function, not left to a caller to
    check after the fact. This is the single funnel every embedding
    extraction in this codebase goes through (`scripts/extract_embeddings.py`,
    `scripts/verify_ecgfm.py`, and every test); anything checked only in
    `scripts/extract_embeddings.py`'s `main()` could be silently bypassed by
    a future caller (a notebook, a new script) that calls this function
    directly and forgets the check, exactly reproducing the original bug --
    a non-finite embedding array being written to disk and only discovered
    three stages later, in `probe_auroc`. Raising here, before `main()` ever
    reaches `np.save`, makes that impossible: the artifact is never written
    because this function never returns an array containing a non-finite row.

    Root cause note: as measured on staged data (Controller Ruling R26), a
    non-finite EMBEDDING row is not a model bug -- it means a non-finite
    RAW SOURCE SIGNAL slipped past dataset loading (see
    `ecgcontam.datasets.registry.drop_non_finite_records`, which should have
    dropped the offending record before it ever reached here). This guard is
    the last line of defense, not the fix.
    """
    model = model.to(device).eval()
    if signals.shape[0] == 0:
        return np.zeros((0, spec.embed_dim), dtype=np.float32)
    chunks = []
    for start in range(0, signals.shape[0], batch_size):
        batch = to_model_input(spec, signals[start:start + batch_size]).to(device)
        out = _call_model(model, spec, batch)
        chunks.append(pool_output(out).float().cpu().numpy())
    result = np.concatenate(chunks).astype(np.float32)

    non_finite_rows = np.flatnonzero(~np.isfinite(result).all(axis=1))
    if non_finite_rows.size:
        raise ValueError(
            f"model {spec.name!r} produced {non_finite_rows.size}/{result.shape[0]} "
            f"non-finite (NaN/Inf) embedding row(s) for dataset {dataset!r} -- "
            f"refusing to return (and therefore refusing to let the caller "
            f"write) this embedding array. A non-finite embedding row here "
            f"means a non-finite record slipped past dataset loading (see "
            f"ecgcontam.datasets.registry.drop_non_finite_records); fix the "
            f"upstream data, do not impute or persist these embeddings."
        )
    return result
