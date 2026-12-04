"""Loaders and the 'just the function' extractor shared by the analysis scripts."""

import ast
import builtins
import json
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=SyntaxWarning)   # ast.parse on model code with bad escapes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from environment.extract import extract_student_code

EVAL_DIR = ROOT / "results" / "eval"

GRPO_DIR = ROOT / "results" / "grpo"
OUT_DIR = ROOT / "results" / "analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TEST_PATH = ROOT / "datasets" / "mbpp" / "mbpp_test.jsonl"
SO_TEST_PATH = ROOT / "datasets" / "stackoverflow" / "test.jsonl"

ARMS = ["tests", "votes", "judge", "judge_trunc", "random"]

SEEDS = [42, 43, 44]
MAX_NEW_TOKENS = 512   # same limit as in training and in evaluate.py


def run_names(arms=ARMS):
    """Every arm crossed with seeds 42, 43, and 44."""
    return [f"{arm}_seed{seed}" for arm in arms for seed in SEEDS]


def load_jsonl(path):
    """One json object per line."""
    with open(path, "r", encoding="utf-8") as f:

        return [json.loads(line) for line in f]


def load_tasks():
    """The 500 test tasks, keyed by task id."""
    tasks = load_jsonl(TEST_PATH)

    assert len(tasks) == 500

    return {t["task_id"]: t for t in tasks}


def load_eval(name):
    # one row per task, same order as the test file
    """Saved replies for one run, in test-file order."""
    rows = load_jsonl(EVAL_DIR / f"{name}.jsonl")
    assert len(rows) == 500, name
    return rows


def make_question(task):
    # same prompt as training
    """Same prompt the student saw in training."""
    return f"{task['text']}\nYour code should pass this test:\n{task['test_list'][0]}"


# target function

SKIP_NAMES = set(dir(builtins))

def target_name(task):
    # name the asserts actually call. skip builtins, so set(...) / math.isclose(...) don't win
    """The function the asserts actually call, skipping builtins."""
    for test in task["test_list"]:
        try:
            tree = ast.parse(test)

        except SyntaxError:
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id not in SKIP_NAMES:
                return node.func.id
    return None


def parse_prefix(code):
    # chopped replies don't parse. drop lines from the end until they do
    """Drop lines from the end until the reply parses."""
    lines = code.splitlines()
    for n in range(len(lines), 0, -1):
        src = "\n".join(lines[:n])

        try:
            return src, ast.parse(src)
        except (SyntaxError, ValueError):
            continue
    return "", None


def _names_used(node):

    """Every name mentioned under this node."""
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _assigned_names(node):
    """Names written by an assignment."""
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    return {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}


def function_only(code, target):
    # keep the def plus imports and helpers. drop the reply's own asserts
    # None if that def isn't there
    """Keep the target def, its helpers, and the imports. Drop the reply's own asserts."""
    src, tree = parse_prefix(code)
    if tree is None:

        return None, None

    defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    span = None
    for n in defs:

        if n.name == target:
            start = n.decorator_list[0].lineno if n.decorator_list else n.lineno
            span = (start, n.end_lineno)
    lambdas = [n for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign)) and target in _assigned_names(n)]
    if span is None and not lambdas:

        return None, None
    if span is None:
        span = (lambdas[-1].lineno, lambdas[-1].end_lineno)

    used = set().union(*(_names_used(n) for n in defs)) | {target}
    lines = src.splitlines()
    kept = []

    for n in tree.body:

        keep = isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        keep = keep or (isinstance(n, (ast.Assign, ast.AnnAssign)) and bool(_assigned_names(n) & used))

        if keep:

            start = n.decorator_list[0].lineno if getattr(n, "decorator_list", None) else n.lineno

            kept.append("\n".join(lines[start - 1 : n.end_lineno]))
    return "\n\n".join(kept), span


# used by 07 and 09

ASSERT_RE = re.compile(r"^\s*assert\b", re.MULTILINE)
COMMENT_RE = re.compile(r"^\s*#", re.MULTILINE)

def asserts_in_reply(reply):
    """How many assert lines the reply contains."""
    return len(ASSERT_RE.findall(reply))


def comment_lines(code):
    """How many comment lines are in the code."""
    return len(COMMENT_RE.findall(code))


def text_after_function(reply, task):

    # text after the target def, or None
    """Whatever in the reply comes after the target function. None if it isn't there."""
    code = extract_student_code(reply)
    _, span = function_only(code, target_name(task))
    at = reply.find(code)

    if span is None or at < 0:
        return None
    code_lines = code.splitlines()
    end = at + len("\n".join(code_lines[: span[1]]))

    return reply[end:]


def load_student_tokenizer():
    """Tokenizer for the student model, used when counting tokens."""
    import os
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(os.getenv("STUDENT_MODEL_ID", "Qwen/Qwen3.5-2B"))
