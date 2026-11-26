import pytest
from environment.extract import extract_code, python_score, is_valid_python, strip_tests
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import environment.sandbox as sandbox

def test_sandbox():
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
    code = "while(True):\r\n    pass"
    test_list = ["assert min_sum_path([[ 2 ], [3, 9 ], [1, 6, 7 ]]) == 6","assert min_sum_path([[ 2 ], [3, 7 ], [8, 5, 6 ]]) == 10 ","assert min_sum_path([[ 3 ], [6, 4 ], [5, 2, 7 ]]) == 9"]
    test_setup_code = ""
    task_id = 975
    result = sandbox.run_one((task_id, code, test_setup_code, test_list))
    assert result == "timeout"