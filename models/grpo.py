from peft import LoraConfig, get_peft_model
import torch
from trl import GRPOTrainer, GRPOConfig
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
from pathlib import Path
import json
import random

# import trackio as wandb

device = torch.device("cuda" if torch.cuda.is_available() else "mps")

JUDGE_MODEL_ID = "Qwen/Qwen3.5-9B"
STUDENT_MODEL_ID = "Qwen/Qwen3.5-2B"
OUTPUT_DIR = Path("/Users/duaaaryan07/Downloads/329H/models")
TRAIN_PATH = Path("/Users/duaaaryan07/Downloads/329H/datasets/mbpp/mbpp_train.jsonl")

def load_dataset():
    assert TRAIN_PATH.exists()

    with open(TRAIN_PATH,'r', encoding="utf-8", ) as f:
        train_ds = [json.loads(line) for line in f]

    assert len(train_ds) == 374

def format_chat_template(dataset):
    for item in dataset:
        first, second = ("A", "B") if random.random() < 0.5 else ("B", "A")

        item["ab_order"] = first

        item["messages"] = [
            {
                "role": "user",
                "content": (
                    f"Code A:\n{item[first]}\n\n"
                    f"Code B:\n{item[second]}\n\n"
                    "Which code is better, A or B? Respond with only A or B."
                )
            }
        ]

    return dataset


def get_lora_model():
    model = AutoModelForCausalLM.from_pretrained(STUDENT_MODEL_ID, dtype=torch.bfloat16, device=device)
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)

    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        bias="none"
    )

    lora_model = get_peft_model(model, lora_config)

    return lora_model

def config_grpo():

    config = GRPOConfig(
        output_dir=OUTPUT_DIR,
        learning_rate=1e-5,
        gradient_accumulation_steps=16,
        num_train_epochs=1,
        max_completion_length=512,  
        num_generations=8,
        temperature=0.7,
        report_to=["trackio"],
        project=OUTPUT_DIR,  # For trackio
        trackio_space_id=f"duaaryan07/{OUTPUT_DIR}",  # For trackio
        save_strategy="steps",
        save_steps=10,
        # Configure vLLM
        use_vllm=True,
        vllm_mode="colocate"
    )

    return config

def load_judge_model():
    model = AutoModelForCausalLM.from_pretrained(JUDGE_MODEL_ID, dtype=torch.bfloat16, device=device)
    tok = AutoTokenizer.from_pretrained(JUDGE_MODEL_ID)
    return model, tok

@torch.no_grad
def reward_func(judge_model, A_TOKEN, B_TOKEN, input_ids, attention_mask):
    # we want last tokens prob of A or  B
    logits = judge_model(input_ids=input_ids, attention_mask=attention_mask).logits
    ab_logits = logits[:, -1, [A_TOKEN, B_TOKEN]]  # shape: (B, 2)
    # return logits(A) - logits(B) as a scalar
    # TODO mean the 8 generations
    return (ab_logits[:, 0] - ab_logits[:, 1])

def train(grpo_model, reward_func):
    training_args = config_grpo()
    train_dataset = load_dataset()

    trainer = GRPOTrainer(
        model=grpo_model, reward_funcs=reward_func, args=training_args, train_dataset=train_dataset
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    # TODO finish this training loop
    return

if __name__ == "__main__":
    load_dataset()
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    A_TOKEN = tok.encode("A")[0]
    B_TOKEN = tok.encode("B")[0]