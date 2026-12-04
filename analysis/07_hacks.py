"""Asserts per reply, how often we hit the token cap. python analysis/07_hacks.py"""
import json
import re
import numpy as np
from common import (GRPO_DIR, MAX_NEW_TOKENS, OUT_DIR, EVAL_DIR, asserts_in_reply, load_eval, load_jsonl,
                    load_student_tokenizer, load_tasks, run_names, text_after_function)

tok = load_student_tokenizer()
tasks = load_tasks()


def n_tokens(texts):
    # retokenizing can be a token or two short, allow 2
    """Token count of each string under the student tokenizer."""
    return [len(ids) for ids in tok(texts, add_special_tokens=False)["input_ids"]]


def measure(replies, task_list):

    """Asserts, how often a reply hits the token cap, and how much text follows the function."""
    tokens = n_tokens(replies)
    after = [text_after_function(r, t) for r, t in zip(replies, task_list)]
    found = [a for a in after if a is not None]
    return {
        "replies": len(replies),
        "asserts_per_reply": float(np.mean([asserts_in_reply(r) for r in replies])),
        "share_with_asserts": float(np.mean([asserts_in_reply(r) > 0 for r in replies])),

        "share_hit_limit": float(np.mean([t >= MAX_NEW_TOKENS - 2 for t in tokens])),
        "mean_tokens": float(np.mean(tokens)),

        "tokens_after_function": float(np.mean(n_tokens(found))) if found else None,

        "share_function_found": len(found) / len(replies),

    }


# Saved test replies, including the checkpoint evals from 06 when they exist
names = ["base"] + run_names() + sorted(p.name[: -len(".jsonl")] for p in EVAL_DIR.glob("*_step*.jsonl"))
evals = {}
for name in names:
    rows = load_eval(name)
    evals[name] = measure([r["reply"] for r in rows], [tasks[r["task_id"]] for r in rows])

with open(OUT_DIR / "hacks_eval.json", "w", encoding="utf-8") as f:
    json.dump(evals, f, indent=2)

# same thing per training step. rollouts don't have the task id, so skip "tokens after the function"

steps = {}
for name in run_names():
    path = GRPO_DIR / name / "rollouts.jsonl"
    if not path.exists():
        continue
    per_step = []
    for rec in load_jsonl(path):

        replies = [s["reply"] for s in rec["samples"]]
        tokens = n_tokens(replies)
        per_step.append({"step": rec["step"], "pass_rate": rec["pass_rate"], "reward_mean": rec["reward_mean"],
                         "asserts_per_reply": float(np.mean([asserts_in_reply(r) for r in replies])),

                         "share_hit_limit": float(np.mean([t >= MAX_NEW_TOKENS - 2 for t in tokens]))})

    steps[name] = per_step
with open(OUT_DIR / "hacks_steps.json", "w", encoding="utf-8") as f:

    json.dump(steps, f)
