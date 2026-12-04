import pytest
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import environment.sandbox as sandbox
from environment.extract import strip_tests, extract_student_code

def test_sandbox():
    """Official MBPP solutions should almost all pass."""
    total_passed = 0

    with open("datasets/mbpp_sandbox.jsonl", "r") as f:
        test_data = [json.loads(line) for line in f]
    batches = [test_data[i:i+56] for i in range(0, len(test_data), 56)]
    for batch in batches:
        batch_items = [(item["task_id"], strip_tests(item["code"]), item["test_setup_code"], item["test_list"]) for item in batch]
        results = sandbox.run_batch(batch_items)
        for task_id, result in results.items():
            if result == "pass":
                total_passed += 1

    acc = total_passed / len(test_data)
    assert acc > 0.99, f"Accuracy: {acc}"

def test_inf_loop_timeout():
    """An infinite loop is stopped and labeled timeout."""
    code = "while(True):\r\n    pass"
    test_list = ["assert min_sum_path([[ 2 ], [3, 9 ], [1, 6, 7 ]]) == 6","assert min_sum_path([[ 2 ], [3, 7 ], [8, 5, 6 ]]) == 10 ","assert min_sum_path([[ 3 ], [6, 4 ], [5, 2, 7 ]]) == 9"]
    test_setup_code = ""
    task_id = 975
    result = sandbox.run_one((task_id, code, test_setup_code, test_list))
    assert result == "timeout"

def test_wrong_answer_fails():
    """A wrong return is an assertion error, and a missing name is a name error."""
    tests = ["assert add(1, 2) == 3", "assert add(2, 2) == 4"]
    assert sandbox.run_tests("def add(a, b):\n    return a + b", "", tests) == (True, "pass")
    assert sandbox.run_tests("def add(a, b):\n    return a - b", "", tests) == (False, "assertion error")
    assert sandbox.run_tests("", "", tests) == (False, "name error")

def test_extract_student_code():
    """Prefer the block that defines a function, including one that was cut off."""
    reply = "Here it is:\n```python\ndef f():\n    return 1\n```\nExample:\n```python\nprint(f())\n```"
    assert extract_student_code(reply) == "def f():\n    return 1"
    assert extract_student_code("def f():\n    return 1") == "def f():\n    return 1"
    assert extract_student_code("```\ndef f(): pass\n```") == "def f(): pass"
    assert extract_student_code("```python\ndef f():\n    return 1") == "def f():\n    return 1"   # never closed
    shows_input_first = "The input:\n```python\narr = [1, 2]\n```\nThe code:\n```python\ndef f(arr):\n    return 1\n```"
    assert extract_student_code(shows_input_first) == "def f(arr):\n    return 1"
