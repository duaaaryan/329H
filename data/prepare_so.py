from datasets import load_dataset, concatenate_datasets
import json
import pyarrow
import pandas as pd
import os
from dotenv import load_dotenv
from huggingface_hub import list_repo_files
from collections import Counter
import ast
import sys
from pathlib import Path
import html
import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment.extract import extract_code, python_score, format_answer

load_dotenv()

def make_pairs(ds):
    """Keep questions whose best and worst Python answers are far enough apart."""
    valid_data = {}
    for row in tqdm.tqdm(ds):
        qid = row["qid"]
        answers = row["answers"]

        best_answer = max(answers, key=lambda x: x["pm_score"])
        worst_answer = min(answers, key=lambda x: x["pm_score"])
        # Only keep gap of atleast 2
        if best_answer["pm_score"] - worst_answer["pm_score"] < 2:
            continue

        parsed_best_answer = extract_code(best_answer["text"])
        parsed_worst_answer = extract_code(worst_answer["text"])
        if len(parsed_best_answer) < 15 or len(parsed_worst_answer) < 15:
            continue

        # Only keep if both have atleast 2 python keywords (minimum req.)
        if python_score(parsed_best_answer) >= 2 and python_score(parsed_worst_answer) >= 2:
            # The question is cleaned the same way as the answers, so the reward model sees one format
            valid_data[qid] = (format_answer(row["question"]), format_answer(best_answer["text"]), format_answer(worst_answer["text"]), best_answer["pm_score"], worst_answer["pm_score"])

    return list(valid_data.items())

def write_pairs(pairs, path):
    """Write those pairs as jsonl."""
    with open(path, "w") as f:
        for qid, (question, best, worst, reward_w, reward_l) in pairs:
            f.write(json.dumps({"qid": qid, "question": question, "best": best, "worst": worst, "reward_w": reward_w, "reward_l": reward_l}) + "\n")

# Have to make a pairwise dataset using best and worst answers for each question
def prepare_dataset():
    """Download the Stack Overflow files and split them into train, val, and test."""
    repo = "HuggingFaceH4/stack-exchange-preferences"
    all_files = list_repo_files(repo, repo_type="dataset")
    all_files = [f for f in all_files if "stackoverflow" in f.lower() and "of" in f] 
    print(len(all_files))   # should be 336

    train_ds = load_dataset(repo, data_files=all_files[0:100], split="train", token=os.getenv("HF_ACCESS_TOKEN")).shuffle(seed=42)
    test_ds = load_dataset(repo, data_files=all_files[100:130], split="train", token=os.getenv("HF_ACCESS_TOKEN")).shuffle(seed=42)

    # print(dataset[0].keys())
    # dict_keys(['qid', 'question', 'answers', 'date', 'metadata'])

    os.makedirs("datasets/stackoverflow", exist_ok=True)

    train_pairs = make_pairs(train_ds)
    test_pairs = make_pairs(test_ds)

    write_pairs(train_pairs[:-2000], "datasets/stackoverflow/train.jsonl")
    write_pairs(train_pairs[-2000:], "datasets/stackoverflow/val.jsonl")
    write_pairs(test_pairs, "datasets/stackoverflow/test.jsonl")

if __name__ == "__main__":
    prepare_dataset()