from datasets import load_dataset, concatenate_datasets
import json

def prepare_dataset():
    dataset = load_dataset("claudios/google-research-datasets__mbpp", 'full').select_columns(["task_id", "text", "test_list", "test_setup_code"])

    train_ds = dataset["train"]
    test_ds = dataset["test"]
    val_ds = dataset["validation"]
    prompt_ds = dataset["prompt"]
    print(train_ds[0], prompt_ds[0])

    return train_ds, test_ds, val_ds, prompt_ds

def save_jsons(train_ds, test_ds, val_ds, prompt_ds):
    cat_train = concatenate_datasets([train_ds, val_ds])
    for row in cat_train:
        row["text"] = row["text"] + " Your code needs to pass the following test: " + row["test_list"][0]
        print(row["text"])
    
    json.dumps(cat_train.to_json("datasets/mbpp_train.json")) # 464 tasks
    json.dumps(test_ds.to_json("datasets/mbpp_test.json")) # 500 tasks


# if __name__ == "__main__":
#     train_ds, test_ds, val_ds, prompt_ds = prepare_dataset()
#     save_jsons(train_ds, test_ds, val_ds, prompt_ds)