from datasets import load_dataset, concatenate_datasets
import json
import pyarrow
import pandas as pd
import os
from dotenv import load_dotenv
from huggingface_hub import list_repo_files
from collections import Counter

load_dotenv()

def prepare_dataset():
    repo = "HuggingFaceH4/stack-exchange-preferences"
    all_files = list_repo_files(repo, repo_type="dataset")
    all_files = [f for f in all_files if "stackoverflow" in f.lower() and "of" in f] 
    print(len(all_files))   # should be 336

    dataset = load_dataset(repo, data_files=all_files[0:10], split="train", token=os.getenv("HF_ACCESS_TOKEN"))

    # print(dataset[0].keys())
    # dict_keys(['qid', 'question', 'answers', 'date', 'metadata'])

    for i in range(len(dataset)):
        answers = dataset[i]["answers"]
        


if __name__ == "__main__":
    prepare_dataset()