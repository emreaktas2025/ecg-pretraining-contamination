"""Where does the comparator fail to cancel from Delta - Delta_placebo?

THE CLAIM UNDER TEST, which is the paper's own derivation. An advantage is
``like_for_like_advantage(probe, comparator)`` -- the mean over classes
scorable in BOTH arms of (probe - comparator). A real arm and its placebo
share the comparator exactly, so the paper derives

    Delta - Delta_placebo = mean(p | in) - mean(p | out)
                          - mean(p0 | in) - mean(p0 | out)

with the comparator appearing nowhere.

THE DERIVATION HAS AN UNSTATED CONDITION. The real arm averages over
S_real = scorable(probe) intersect scorable(comparator); the placebo averages
over S_plac = scorable(random-init probe) intersect scorable(comparator). The
comparator terms cancel only if S_real == S_plac. Otherwise what survives is

    mean over S_plac of (comparator) - mean over S_real of (comparator)

which is not zero and is not comparator-free.

WHY THIS SCRIPT EXISTS RATHER THAN AN ARGUMENT. On SPH the corrected quantity
is identical across two comparators to sixteen significant figures. On
CODE-15% it is not: +0.0010 to +0.0034 on the estimand, and up to 0.0094 on a
single dataset (cpsc_extra). The paper attributed that to the comparator
scoring a different class set -- but the comparator's unscorable classes are
IDENTICAL across comparators (checked in results/e2/probes*.json), and the
holdout is GroupShuffleSplit(random_state=seed), which does not depend on
arch, recipe, epochs or batch size. So that explanation cannot be right, and
the project has already retracted three explanations today that were adopted
because they fit rather than because they were tested.

This loads the cached predictions -- no refitting -- and reports, per dataset
and per comparator: which classes each arm can score, whether S_real and
S_plac agree, and the exact residual the difference leaves behind. It writes
to <results>/diagnostics/ and enters no estimand.
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from ecgcontam.paths import results_root  # noqa: E402
from ecgcontam.stats.estimand import like_for_like_advantage as like_for_like  # noqa: E402
from ecgcontam.serialize import write_json  # noqa: E402

logger = logging.getLogger("cancellation")


def _load(name):
    import importlib.util
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, pathlib.Path(__file__).resolve().parent / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


run_probes = _load("run_probes")
run_placebo = _load("run_placebo")


def scorable(scores: dict) -> set:
    """Classes with a real AUROC.

    IN MEMORY an unscorable class is NaN, not None -- None is what
    ``nullify_non_finite`` writes when the artifact is serialised. A first
    version of this script tested ``v is not None`` and therefore counted
    every NaN class as scorable, which made every set look identical and two
    datasets' residuals come back NaN. The NaN was the only thing that gave
    it away.
    """
    import math
    return {k for k, v in scores.items()
            if k != "macro" and v is not None and not math.isnan(float(v))}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="ecg_fm")
    ap.add_argument("--datasets", nargs="+", default=run_probes.DATASETS)
    ap.add_argument("--out", default="cancellation_diag.json")
    args = ap.parse_args()

    comparators = {
        "reference": dict(arch="small", recipe="original", epochs=30,
                          batch_size=32),
        "strong": dict(arch="xresnet1d101", recipe="strong", epochs=30,
                       batch_size=128),
    }

    report = {}
    for tag, spec in comparators.items():
        real = run_placebo.load_placebo_predictions(
            fm_tag=args.model, baseline_tag=args.model,
            datasets=args.datasets, **spec)
        plac = run_placebo.load_placebo_predictions(
            fm_tag=f"{args.model}_randinit", baseline_tag=args.model,
            datasets=args.datasets, **spec)

        fm_real = run_probes.scores_from_predictions(real, "fm")
        fm_plac = run_probes.scores_from_predictions(plac, "fm")
        base = run_probes.scores_from_predictions(real, "baseline")
        base_p = run_probes.scores_from_predictions(plac, "baseline")

        rows = {}
        for ds in args.datasets:
            b, bp = scorable(base[ds]), scorable(base_p[ds])
            s_real = scorable(fm_real[ds]) & b
            s_plac = scorable(fm_plac[ds]) & bp
            # The comparator residual the difference of advantages leaves.
            def mean_over(keys, d):
                vals = [d[k] for k in sorted(keys)]
                return sum(vals) / len(vals) if vals else None
            resid = None
            if s_real and s_plac:
                resid = (mean_over(s_plac, base_p[ds])
                         - mean_over(s_real, base[ds]))
            adv_real = like_for_like(fm_real[ds], base[ds])
            adv_plac = like_for_like(fm_plac[ds], base_p[ds])
            rows[ds] = {
                "advantage_real": adv_real,
                "advantage_placebo": adv_plac,
                "corrected_from_cache": adv_real - adv_plac,
                "comparator_scorable_real_arm": sorted(b),
                "comparator_scorable_placebo_arm": sorted(bp),
                "comparator_arms_identical": b == bp,
                "probe_scorable": sorted(scorable(fm_real[ds])),
                "randinit_probe_scorable": sorted(scorable(fm_plac[ds])),
                "S_real": sorted(s_real),
                "S_placebo": sorted(s_plac),
                "sets_agree": s_real == s_plac,
                "comparator_residual": resid,
            }
            logger.info("%-10s %-10s sets_agree=%-5s residual=%s "
                        "corrected_from_cache=%+.8f", tag, ds,
                        s_real == s_plac,
                        f"{resid:+.6f}" if resid is not None else "n/a",
                        adv_real - adv_plac)
        report[tag] = rows

    out = results_root() / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / args.out, {"model": args.model, "comparators": report})
    print(f"\nwrote {out / args.out}")


if __name__ == "__main__":
    main()
