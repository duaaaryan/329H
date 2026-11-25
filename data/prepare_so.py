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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment.extract import extract_code, is_valid_python, python_score, format_answer

load_dotenv()



def prepare_dataset():
    repo = "HuggingFaceH4/stack-exchange-preferences"
    all_files = list_repo_files(repo, repo_type="dataset")
    all_files = [f for f in all_files if "stackoverflow" in f.lower() and "of" in f] 
    print(len(all_files))   # should be 336

    dataset = load_dataset(repo, data_files=all_files[0:12], split="train", token=os.getenv("HF_ACCESS_TOKEN"))

    # print(dataset[0].keys())
    # dict_keys(['qid', 'question', 'answers', 'date', 'metadata'])

    valid_data = {}
    print(len(dataset))
    
    for i in range(10000):
        answers = dataset[i]["answers"]
        
        for i, answer in enumerate(answers):
            parsed_code = extract_code(answer["text"])
            if(len(parsed_code) < 15):
                continue

            score = python_score(parsed_code)

            if score >= 2:
                valid_data[answer["answer_id"]] = format_answer(answer["text"])
                continue

            if len(parsed_code) > 0 and is_valid_python(parsed_code):
                valid_data[answer["answer_id"]] = format_answer(answer["text"])
    print(len(valid_data))

    with open("data/so_valid_data.jsonl", "w") as f:
        for answer_id, answer in valid_data.items():
            f.write(json.dumps({"answer_id": answer_id, "answer": answer}) + "\n")

if __name__ == "__main__":
    prepare_dataset()