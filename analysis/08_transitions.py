"""fail->pass and pass->fail vs the base model. python analysis/08_transitions.py"""
import json
from collections import defaultdict
import numpy as np
from common import ARMS, OUT_DIR, SEEDS, load_jsonl

passed = defaultdict(dict)

for r in load_jsonl(OUT_DIR / "function_only.jsonl"):
    passed[r["name"]][r["task_id"]] = (r["as_scored"], r["function_only"])

out = {}
for col, c in (("as_scored", 0), ("function_only", 1)):
    base = {t: v[c] for t, v in passed["base"].items()}
    out[col] = {}

    for arm in ARMS:
        runs = {}

        for seed in SEEDS:
            run = {t: v[c] for t, v in passed[f"{arm}_seed{seed}"].items()}
            runs[seed] = {"fail_to_pass": sum(not base[t] and run[t] for t in base),
                          "pass_to_fail": sum(base[t] and not run[t] for t in base),
                          "both_pass": sum(base[t] and run[t] for t in base)}
        out[col][arm] = {"per_seed": runs,
                         "mean_fail_to_pass": float(np.mean([r["fail_to_pass"] for r in runs.values()])),

                         "mean_pass_to_fail": float(np.mean([r["pass_to_fail"] for r in runs.values()]))}

with open(OUT_DIR / "transitions.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
