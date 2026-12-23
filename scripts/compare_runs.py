"""Mean of several training runs against one reference, question by question.

compare_runs.py REFERENCE.json RUN.json RUN.json ...
Two-sided sign-flip permutation test on each question's mean change; interval from resampling questions."""
import json
import sys
from pathlib import Path

import numpy as np

DRAWS = 20000


def compare(reference, runs, seed=0):
    """reference: one true/false per question; runs: the same questions, one list per run."""
    if not runs or any(len(r) != len(reference) for r in runs):
        raise ValueError("every run must answer the same questions as the reference")
    change = np.mean(np.array(runs, float), 0) - np.array(reference, float)
    rng, seen, n = np.random.default_rng(seed), abs(change.mean()), len(change)
    flipped = np.array([abs((change * rng.choice((-1.0, 1.0), n)).mean()) for _ in range(DRAWS)])
    means = np.array([change[rng.integers(0, n, n)].mean() for _ in range(DRAWS)])
    low, high = np.percentile(means, [2.5, 97.5])
    return {"change": change.mean(), "low": low, "high": high, "p": (1 + (flipped >= seen - 1e-12).sum()) / (DRAWS + 1)}


def main(reference, *paths):
    ref, runs = json.loads(Path(reference).read_text()), [json.loads(Path(p).read_text()) for p in paths]
    parts = {k: [k] for k in ref if k != "about"}
    if {"humaneval", "mbpp"} <= parts.keys():
        parts["humaneval+mbpp"] = ["humaneval", "mbpp"]
    for name, keys in parts.items():
        a, b = sum((ref[k] for k in keys), []), [sum((r[k] for k in keys), []) for r in runs]
        c = compare(a, b)
        each = " ".join(f"{100 * sum(r) / len(r):.1f}" for r in b)
        print(f"{name:15} {len(a):4} questions  {100 * np.mean(a):.1f} -> {100 * np.mean(b):.1f}  "
              f"{100 * c['change']:+.1f} [{100 * c['low']:.1f}, {100 * c['high']:.1f}] p={c['p']:.4f}  runs: {each}")


if __name__ == "__main__":
    main(*sys.argv[1:])
