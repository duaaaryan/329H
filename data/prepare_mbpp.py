from datasets import load_dataset, concatenate_datasets
import json
import os
import dotenv

dotenv.load_dotenv()

def prepare_dataset():
    dataset = load_dataset("claudios/google-research-datasets__mbpp", 'full', token=os.getenv("HF_ACCESS_TOKEN"))

    train_ds = dataset["train"].select_columns(["task_id", "text", "test_list", "test_setup_code"])
    test_ds = dataset["test"].select_columns(["task_id", "text", "test_list", "test_setup_code"])
    val_ds = dataset["validation"].select_columns(["task_id", "text", "test_list", "test_setup_code"])
    prompt_ds = dataset["prompt"].select_columns(["task_id", "text", "test_list", "test_setup_code"])
    sandbox_ds = dataset["train"].select_columns(["task_id", "code", "test_list", "test_setup_code"])
    # print(train_ds[0], sandbox_ds[0])

    return train_ds, test_ds, val_ds, prompt_ds, sandbox_ds

def save_jsons(train_ds, test_ds, val_ds, prompt_ds, sandbox_ds):
    cat_train = concatenate_datasets([train_ds, val_ds])
    cat_train = cat_train.map(lambda x: {"text": x["text"] + " Your code needs to pass the following test: " + x["test_list"][0]})
    json.dumps(cat_train.to_json("datasets/mbpp_train.jsonl")) # 464 tasks
    json.dumps(test_ds.to_json("datasets/mbpp_test.jsonl")) # 500 tasks
    json.dumps(sandbox_ds.to_json("datasets/mbpp_sandbox.jsonl")) # 464 tasks

if __name__ == "__main__":
    train_ds, test_ds, val_ds, prompt_ds, sandbox_ds = prepare_dataset()
    save_jsons(train_ds, test_ds, val_ds, prompt_ds, sandbox_ds)