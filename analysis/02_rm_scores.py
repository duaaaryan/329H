"""Rerun the vote RM on saved replies. python analysis/02_rm_scores.py [--set eval|so_test|so_val]"""
import argparse
import json
import numpy as np
import torch
from common import OUT_DIR, ROOT, SO_TEST_PATH, load_eval, load_jsonl, load_tasks, make_question, run_names
from models.reward_model.model import MAX_TOKENS, Reward_Model, rm_texts, device

RM_PATH = ROOT / "results" / "reward_model" / "reward_model_state.pth"

BATCH_SIZE = 16


def load_rm():

    """Load the vote-model checkpoint and return the model plus its tokenizer."""
    model = Reward_Model()
    ckpt = torch.load(RM_PATH, map_location="cpu")
    # old ckpt says language_model.layers, this transformers says model.layers

    trained = {n for n, p in model.named_parameters() if p.requires_grad}

    state = {k if k in trained else k.replace(".model.language_model.layers.", ".model.layers."): v for k, v in ckpt["model"].items()}

    assert trained == set(state), "checkpoint and model disagree on the trained weights"

    model.load_state_dict(state, strict=False)

    model.eval().requires_grad_(False)
    print("reward model loaded, val accuracy", ckpt["val_accuracy"], flush=True)
    return model, model._tokenizer()


@torch.no_grad()
def score(model, tok, questions, answers):

    """Score question-answer pairs. Similar lengths go in the same batch."""
    texts = rm_texts(tok, questions, answers)
    order = np.argsort([len(t) for t in texts])   # similar lengths together, less padding
    scores = [None] * len(texts)

    for b in range(0, len(texts), BATCH_SIZE):

        idx = order[b : b + BATCH_SIZE]

        batch = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt").to(device)

        # same bf16 autocast as training

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            out = model.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.squeeze(-1).float()
        for i, s in zip(idx, out.tolist()):

            scores[i] = s

    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--set", choices=["eval", "so_test", "so_val"], default="eval")

    parser.add_argument("--limit", type=int, default=None, help="only the first N items (a quick check)")
    args = parser.parse_args()
    model, tok = load_rm()

    if args.set == "eval":
        tasks = load_tasks()

        rows = [dict(r, name=name) for name in ["base"] + run_names() for r in load_eval(name)][: args.limit]
        scores = score(model, tok, [make_question(tasks[r["task_id"]]) for r in rows], [r["reply"] for r in rows])
        out = [{"name": r["name"], "task_id": r["task_id"], "rm_score": s} for r, s in zip(rows, scores)]
        by_name = {}
        for r in out:
            by_name.setdefault(r["name"], []).append(r["rm_score"])
        summary = {n: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)} for n, v in by_name.items()}

        arms = {}

        for n, v in summary.items():

            arms.setdefault(n.rsplit("_seed", 1)[0], []).append(v["mean"])
        summary["by_arm"] = {a: {"mean": float(np.mean(m)), "seed_means": m} for a, m in arms.items()}

    else:
        path = SO_TEST_PATH if args.set == "so_test" else ROOT / "datasets" / "stackoverflow" / "val.jsonl"
        pairs = load_jsonl(path)[: args.limit]
        q = [p["question"] for p in pairs]
        best, worst = score(model, tok, q, [p["best"] for p in pairs]), score(model, tok, q, [p["worst"] for p in pairs])
        out = [{"qid": p["qid"], "rm_best": b, "rm_worst": w} for p, b, w in zip(pairs, best, worst)]
        summary = {"accuracy": float(np.mean([b > w for b, w in zip(best, worst)])), "n": len(out)}
        print(summary)

    suffix = "" if args.limit is None else f"_limit{args.limit}"
    with open(OUT_DIR / f"rm_scores_{args.set}{suffix}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)

    with open(OUT_DIR / f"rm_scores_{args.set}{suffix}_summary.json", "w", encoding="utf-8") as f:

        json.dump(summary, f, indent=2)
