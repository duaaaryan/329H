from datasets import Dataset
from fsspec.utils import tokenize
from matplotlib.pyplot import step
from peft import LoraConfig, get_peft_model
import torch
from trl import GRPOTrainer, GRPOConfig
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
from pathlib import Path
import json
import random
import os
import dotenv
import itertools

dotenv.load_dotenv()
# import trackio as wandb

device = torch.device("cuda" if torch.cuda.is_available() else "mps")

JUDGE_MODEL_ID = "Qwen/Qwen3.5-9B"
STUDENT_MODEL_ID = "Qwen/Qwen3.5-2B"
OUTPUT_DIR = Path("/Users/duaaaryan07/Downloads/329H/models")
TRAIN_PATH = Path("/Users/duaaaryan07/Downloads/329H/datasets/mbpp/mbpp_train.jsonl")
NUM_GENERATIONS = 8

def load_dataset():
    assert TRAIN_PATH.exists()

    with open(TRAIN_PATH,'r', encoding="utf-8", ) as f:
        train_ds = [json.loads(line) for line in f]

    assert len(train_ds) == 374

    return train_ds

def format_chat_template(prompts, completions, tok):
    messages = []
    for prompt, pair in zip(prompts, completions):
        first, second = (0, 1) if random.random() < 0.5 else (1, 0)
        flips_idx = [first, second]

        msg = [
            {
                "role": "user",
                "content": (
                    f"{prompt}\n"
                    f"Code A:\n{pair[first]}\n\n"
                    f"Code B:\n{pair[second]}\n\n"
                    "Which code is better, A or B? Respond with only A or B."
                )
            }
        ]

        messages.append(msg)
    
    # Now apply tok chat template
    text = tok.apply_chat_template(messages, padding=True, truncation=True, tokenize=False, add_generation_prompt=True)

    batch = tok(text, padding=True, truncation=True, return_tensors="pt", add_special_tokens=False)

    return batch, flips_idx

def unflip_judge_responses(margins, flips_idx):
    scores = []
    for m, flip in zip(margins, flips_idx):
        if(flip[0] == 1):
            scores.append(-m)
        else:
            scores.append(m)

    return scores



def load_student_dataset(dataset):
    formatted_data = []
    for item in dataset:
        msg = [
            {
            "role": "user",
            "content": f"{item["text"]}.\nYour code should pass this test:\n{item["test_list"][0]}"
            }
        ]

        formatted_data.append({"messages": msg})
    # print(formatted_data[0:3])

    return Dataset.from_list(formatted_data)


def load_student_model():
    model = AutoModelForCausalLM.from_pretrained(STUDENT_MODEL_ID, dtype=torch.bfloat16, token=os.getenv("HF_ACESSS_TOKEN"))
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)

    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=r".*layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|out_proj))",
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
        num_generations=NUM_GENERATIONS,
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
    model = AutoModelForCausalLM.from_pretrained(JUDGE_MODEL_ID, dtype=torch.bfloat16, token=os.getenv("HF_ACESSS_TOKEN"))
    tok = AutoTokenizer.from_pretrained(JUDGE_MODEL_ID)
    return model, tok

def judge_reward(prompts, completions, **kwargs):
    # Make 8C2 = 28 pair prompts per group
    # Both prompts and completions are flattened listsof 8*8=64
    # Both are in raw text, not tokenized
    completion_pairs = [list(itertools.pairwise(completions[NUM_GENERATIONS*(j-1) : NUM_GENERATIONS*j][0]["content"])) for j in range(1, NUM_GENERATIONS+1)]

    # Now need to tokenize the completion pairs
    judge_model, judge_tok = load_judge_model
    batch, flips_idx = format_chat_template(prompts, completions, judge_tok)
    input_ids, attn_mask = batch["input_ids"], batch["attention_mask"]

    margins = reward_func(judge_model, A_TOKEN, B_TOKEN, input_ids, attn_mask) # margins is a tensor

    scores = unflip_judge_responses(margins.float().tolist(), flips_idx)
    assert len(scores) == NUM_GENERATIONS**2

    return scores # list


@torch.no_grad()
def reward_func(judge_model, A_TOKEN, B_TOKEN, input_ids, attention_mask):
    # we want last tokens prob of A or  B
    logits = judge_model(input_ids=input_ids, attention_mask=attention_mask).logits # (B, T, C)
    last_logits_idx = attention_mask.sum(-1) - 1 # attn_mask shape: (B, T) -> (B,)
    # Each batch has different last logit index because of padding
    # For each batch, we need the last token so we can use arange (we need diag.):

    last_logits = logits[torch.arange(last_logits_idx.size(0)), last_logits_idx, :] # (B, B, C)
    ab_logits = last_logits[:, [A_TOKEN, B_TOKEN]]  # (B, 2)
    # return logits(A) - logits(B)
    return (ab_logits[:, 0] - ab_logits[:, 1])

def train(grpo_model, student_dataset):
    training_args = config_grpo()

    trainer = GRPOTrainer(
        model=grpo_model, reward_funcs=judge_reward, args=training_args, train_dataset=student_dataset
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    # TODO finish this training loop
    return

if __name__ == "__main__":
    dataset = load_dataset()
    student_dataset = load_student_dataset(dataset)
    model, tok = load_judge_model()
    A_TOKEN = tok.encode("A")[0]
    B_TOKEN = tok.encode("B")[0]
    student_model = load_student_model()
    train(student_model, student_dataset)
    # dataset, messages = format_chat_template(dataset, tok)
    # batch = tok(
    #     **messages,
    #     return_tensors="pt",
    #     padding=True,
    #     truncation=True
    # )
    # print(batch["input_ids"], batch["attention_mask"])

    # reward_func = reward_func(model, A_TOKEN, B_TOKEN, batch["input_ids"], batch["attention_mask"])