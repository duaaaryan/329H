from datasets import load_dataset, concatenate_datasets
import json
import pyarrow

def prepare_dataset():
    dataset = load_dataset("HuggingFaceH4/stack-exchange-preferences", split="train")
    


if __name__ == "__main__":
    prepare_dataset()