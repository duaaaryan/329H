"""Rescore saved replies using only the target function. python analysis/01_function_only.py"""
import json
from collections import Counter
from common import EVAL_DIR, OUT_DIR, ROOT, extract_student_code, function_only, load_eval, load_tasks, run_names, target_name
from environment.sandbox import run_many

tasks = load_tasks()

rows_out, summary = [], {}

# Also the step-100/200 checkpoint evals (06), when they exist
steps = sorted(p.name[: -len(".jsonl")] for p in EVAL_DIR.glob("*_step*.jsonl"))
for name in ["base"] + run_names() + steps:
    rows = load_eval(name)
    items = [tasks[r["task_id"]] for r in rows]
    codes = [function_only(extract_student_code(r["reply"]), target_name(t))[0] for r, t in zip(rows, items)]

    # no def with the right name: fail, don't bother running it
    todo = [i for i, c in enumerate(codes) if c is not None]
    ran = run_many([codes[i] for i in todo], [items[i]["test_setup_code"] for i in todo], [items[i]["test_list"] for i in todo])
    results = [(False, "no function")] * len(rows)

    for i, res in zip(todo, ran):
        results[i] = res

    for r, (passed, error) in zip(rows, results):
        rows_out.append({"name": name, "task_id": r["task_id"], "as_scored": r["passed"], "function_only": passed, "result": error})
    summary[name] = {
        "as_scored": sum(r["passed"] for r in rows) / len(rows),

        "function_only": sum(p for p, _ in results) / len(results),
        "results": dict(Counter(e for _, e in results)),
    }

with open(OUT_DIR / "function_only.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows_out)
with open(OUT_DIR / "function_only_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
