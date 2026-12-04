"""Does the vote RM just like longer / more commented replies? python analysis/09_style.py"""

import json
import numpy as np
from scipy.stats import spearmanr
from common import ARMS, OUT_DIR, comment_lines, extract_student_code, load_eval, load_jsonl, run_names

rm = {(r["name"], r["task_id"]): r["rm_score"] for r in load_jsonl(OUT_DIR / "rm_scores_eval.jsonl")}
FEATURES = ["explanation_words", "comment_lines", "code_lines"]

rows = []
for name in ["base"] + run_names():

    for r in load_eval(name):
        rows.append({"arm": name.rsplit("_seed", 1)[0], "explanation_words": r["explanation_words"],

                     "comment_lines": comment_lines(extract_student_code(r["reply"])), "code_lines": r["code_lines"],

                     "rm_score": rm[(name, r["task_id"])]})


def stats(group):
    """Mean of each feature, and its Spearman correlation with the reward-model score."""
    out = {f: float(np.mean([r[f] for r in group])) for f in FEATURES + ["rm_score"]}
    for f in FEATURES:
        rho, p = spearmanr([r[f] for r in group], [r["rm_score"] for r in group])
        out[f"spearman_rm_{f}"] = {"rho": float(rho), "p": float(p)}

    out["replies"] = len(group)

    return out


out = {arm: stats([r for r in rows if r["arm"] == arm]) for arm in ["base"] + ARMS}
out["all"] = stats(rows)
with open(OUT_DIR / "style.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
