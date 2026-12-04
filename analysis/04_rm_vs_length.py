"""RM accuracy vs just picking the longer answer. python analysis/04_rm_vs_length.py"""

import json
import numpy as np
from common import OUT_DIR, ROOT, load_jsonl

rows = load_jsonl(ROOT / "results" / "reward_model" / "test_scores.jsonl")
rm = np.array([r["score_best"] > r["score_worst"] for r in rows], dtype=float)
# same length: baseline flips a coin
longer = np.array([1.0 if r["chars_best"] > r["chars_worst"] else 0.5 if r["chars_best"] == r["chars_worst"] else 0.0 for r in rows])


def wilson(p, n, z=1.96):
    """Wilson interval for a proportion."""
    c = (p + z * z / (2 * n)) / (1 + z * z / n)

    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)

    return [float(c - h), float(c + h)]


n = len(rows)
idx = np.random.default_rng(0).integers(0, n, size=(10_000, n))
gap = (rm - longer)[idx].mean(axis=1)
best_longer = longer == 1.0
out = {
    "pairs": n,
    "reward_model": {"accuracy": float(rm.mean()), "ci95": wilson(rm.mean(), n)},
    "pick_longer": {"accuracy": float(longer.mean()), "ci95": wilson(longer.mean(), n), "length_ties": int((longer == 0.5).sum())},
    "gap": {"diff": float(rm.mean() - longer.mean()), "ci95": [float(x) for x in np.percentile(gap, [2.5, 97.5])]},
    "reward_model_when_best_is_longer": {"accuracy": float(rm[best_longer].mean()), "pairs": int(best_longer.sum())},

    "reward_model_when_best_is_not_longer": {"accuracy": float(rm[~best_longer].mean()), "pairs": int((~best_longer).sum())},
}

print(json.dumps(out, indent=1))
with open(OUT_DIR / "rm_vs_length.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
