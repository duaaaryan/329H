"""Paired bootstrap on the 500 test tasks. python analysis/03_bootstrap.py"""

import json
from collections import defaultdict
import numpy as np
from common import OUT_DIR, SEEDS, load_jsonl

B = 10_000

rng = np.random.default_rng(0)

passed = defaultdict(dict)   # (name, column) -> {task_id: 0/1}
for r in load_jsonl(OUT_DIR / "function_only.jsonl"):
    for col in ("as_scored", "function_only"):
        passed[(r["name"], col)][r["task_id"]] = int(r[col])
task_ids = sorted(passed[("base", "as_scored")])


def matrix(arm, col):

    # base is one run, compared against every seed

    """One row per seed, one column per task, 1 if that run passed."""
    names = ["base"] * len(SEEDS) if arm == "base" else [f"{arm}_seed{s}" for s in SEEDS]
    return np.array([[passed[(n, col)][t] for t in task_ids] for n in names], dtype=float)


CONTRASTS = [  # (arm, against, column); the last two are extras beyond the four in the plan
    ("tests", "random", "as_scored"),
    ("votes", "random", "as_scored"),
    ("judge", "random", "as_scored"),
    ("judge", "base", "function_only"),

    ("judge_trunc", "random", "as_scored"),
    ("judge_trunc", "base", "function_only"),

]

out = []

for arm, other, col in CONTRASTS:
    d = matrix(arm, col) - matrix(other, col)          # seeds x tasks, paired by task

    idx = rng.integers(0, d.shape[1], size=(len(SEEDS), B, d.shape[1]))

    boot = np.mean([d[s][idx[s]].mean(axis=1) for s in range(len(SEEDS))], axis=0)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    row = {"arm": arm, "vs": other, "column": col, "diff": float(d.mean()), "ci95": [float(lo), float(hi)],
           "per_seed": [float(x) for x in d.mean(axis=1)], "share_of_boot_at_or_below_0": float(np.mean(boot <= 0)),
           "tasks": d.shape[1], "seeds": len(SEEDS), "resamples": B}
    out.append(row)

with open(OUT_DIR / "bootstrap.json", "w", encoding="utf-8") as f:

    json.dump(out, f, indent=2)
