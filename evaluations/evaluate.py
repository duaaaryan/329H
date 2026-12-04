"""Greedy pass rate on the 500 MBPP test tasks. One reply each, every assert has to pass."""

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from environment.extract import extract_student_code
from environment.sandbox import run_many

STUDENT_MODEL_ID = os.getenv("STUDENT_MODEL_ID", "Qwen/Qwen3.5-2B")
TEST_PATH = ROOT / "datasets" / "mbpp" / "mbpp_test.jsonl"
BATCH_SIZE = 32
MAX_NEW_TOKENS = 512    # same limit as in training

device = torch.device("cuda" if torch.cuda.is_available() else "mps")

def load_tasks(limit=None):
    """The 500 MBPP test tasks, or the first N of them."""
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f]

    assert len(tasks) == 500 # should only be 500 in that set
    return tasks[:limit] if limit else tasks

def make_prompt(item):
    # keep this the same as the prompt in grpo.py
    """Same user message GRPO trained on."""
    return [{"role": "user", "content": f"{item['text']}\nYour code should pass this test:\n{item['test_list'][0]}"}]

def load_model(adapter):
    """Base Qwen, plus a LoRA adapter when one is passed."""
    model = AutoModelForCausalLM.from_pretrained(STUDENT_MODEL_ID, dtype=torch.bfloat16).to(device)
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    tok.padding_side = "left"   # generation continues from the last token, so padding goes on the left

    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)

    model.eval()
    return model, tok

@torch.no_grad()
def generate(model, tok, tasks):
    """Greedy replies. No sampling."""
    replies = []
    for i in range(0, len(tasks), BATCH_SIZE):
        prompts = [make_prompt(item) for item in tasks[i : i + BATCH_SIZE]]
        text = tok.apply_chat_template(prompts, enable_thinking=False, tokenize=False, add_generation_prompt=True)
        batch = tok(text, padding=True, return_tensors="pt", add_special_tokens=False).to(device)

        # greedy, no sampling
        out = model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS, num_beams=1, do_sample=False)
        new_tokens = out[:, batch["input_ids"].size(1):]
        replies += tok.batch_decode(new_tokens, skip_special_tokens=True)

    return replies

def explanation_words(reply):
    # words outside the code fence
    """Words outside the code fence."""
    return len(re.sub(r"```.*?(```|\Z)", " ", reply, flags=re.DOTALL).split())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default=None, help="lora folder, leave out for the base model")
    parser.add_argument("--name", required=True, help="name in the results, like tests_seed42")
    parser.add_argument("--limit", type=int, default=None, help="first N tasks")
    args = parser.parse_args()

    tasks = load_tasks(args.limit)
    model, tok = load_model(args.adapter)
    replies = generate(model, tok, tasks)

    codes = [extract_student_code(reply) for reply in replies]

    results = run_many(codes, [item["test_setup_code"] for item in tasks], [item["test_list"] for item in tasks])

    out_dir = ROOT / "results" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.name}.jsonl", "w", encoding="utf-8") as f:
        for item, reply, code, (passed, error) in zip(tasks, replies, codes, results):
            f.write(json.dumps({
                "task_id": item["task_id"], "passed": passed, "result": error,
                "code_lines": len(code.splitlines()), "explanation_words": explanation_words(reply), "reply": reply,
            }) + "\n")

    summary = {
        "name": args.name,
        "tasks": len(tasks),
        "pass_rate": sum(passed for passed, _ in results) / len(results),
        "results": dict(Counter(error for _, error in results)),
        "code_lines": sum(len(code.splitlines()) for code in codes) / len(codes),
        "explanation_words": sum(explanation_words(reply) for reply in replies) / len(replies),
    }

    with open(out_dir / f"{args.name}.summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(summary)
