"""The pre-registered primary estimand (spec section 6).

gap = mean(advantage over baseline | in-corpus) - mean(advantage | held-out)

Positive means contamination inflates the reported foundation-model advantage.
"""
import numpy as np


def contamination_gap(in_corpus: dict[str, float], held_out: dict[str, float]) -> float:
    if not in_corpus or not held_out:
        raise ValueError("both partitions must be non-empty; see spec section 3.1")
    return float(np.mean(list(in_corpus.values())) - np.mean(list(held_out.values())))
