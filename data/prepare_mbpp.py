from datasets import load_dataset, concatenate_datasets
import json
import os
import dotenv

dotenv.load_dotenv()

COLS = ["task_id", "text", "test_list", "test_setup_code"]

def prepare_dataset():
    """Load the MBPP full split and sort each part by task id."""
    dataset = load_dataset("google-research-datasets/mbpp", "full")

    train_ds = dataset["train"].sort("task_id")
    print(len(train_ds))
    val_ds = dataset["validation"].sort("task_id")
    test_ds = dataset["test"].sort("task_id")

    return train_ds, val_ds, test_ds

def save_jsons(train_ds, val_ds, test_ds):
    """Write train, val, test, and a combined file under datasets/."""
    os.makedirs("datasets", exist_ok=True)

    train_ds.select_columns(COLS).to_json("datasets/mbpp/mbpp_train.jsonl")
    val_ds.select_columns(COLS).to_json("datasets/mbpp/mbpp_val.jsonl")
    test_ds.select_columns(COLS).to_json("datasets/mbpp/mbpp_test.jsonl")

    sandbox_ds = concatenate_datasets([train_ds, val_ds, test_ds]).select_columns(COLS + ["code"])
    sandbox_ds.to_json("datasets/mbpp_sandbox.jsonl")

if __name__ == "__main__":
    train_ds, val_ds, test_ds = prepare_dataset()
    save_jsons(train_ds, val_ds, test_ds)