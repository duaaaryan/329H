from datasets import Dataset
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
# import trackio as wandb

dotenv.load_dotenv()

device = torch.device("cuda" if torch.cuda.is_available() else "mps")

JUDGE_MODEL_ID = "Qwen/Qwen3.5-9B"
STUDENT_MODEL_ID = "Qwen/Qwen3.5-2B"
OUTPUT_DIR = Path("/Users/duaaaryan07/Downloads/329H/models")
TRAIN_PATH = Path("/Users/duaaaryan07/Downloads/329H/datasets/mbpp/mbpp_train.jsonl")
VAL_PATH = Path("/Users/duaaaryan07/Downloads/329H/datasets/mbpp/mbpp_val.jsonl")
NUM_GENERATIONS = 8
JUDGE_BATCH_SIZE = 64
SEED = 42

rng = random.Random(SEED)

def load_dataset():
    assert TRAIN_PATH.exists() and VAL_PATH.exists()

    train_ds = []
    for path in [TRAIN_PATH, VAL_PATH]:
        with open(path, 'r', encoding="utf-8") as f:
            train_ds += [json.loads(line) for line in f]

    assert len(train_ds) == 464

    return train_ds

def format_chat_template(prompts, completions, tok):
    messages = []
    flips_idx = []

    for prompt, pair in zip(prompts, completions):
        first, second = (0, 1) if rng.random() < 0.5 else (1, 0)
        
        flips_idx.append([first, second])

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
    text = tok.apply_chat_template(messages, enable_thinking=False, tokenize=False, add_generation_prompt=True)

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
            "content": f"{item['text']}\nYour code should pass this test:\n{item['test_list'][0]}"
            }
        ]

        formatted_data.append({"prompt": msg, "tests": item["test_list"], "setup": item["test_setup_code"]})

    return Dataset.from_list(formatted_data)


def load_student_model():
    model = AutoModelForCausalLM.from_pretrained(STUDENT_MODEL_ID, dtype=torch.bfloat16, token=os.getenv("HF_ACCESS_TOKEN"))
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)

    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=r".*layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|out_proj))",
        bias="none"
    )

    lora_model = get_peft_model(model, lora_config)

    return lora_model, tok

def config_grpo():

    config = GRPOConfig(
        output_dir=str(OUTPUT_DIR),
        learning_rate=2e-5,
        max_steps=300,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=8,
        num_generations=NUM_GENERATIONS,
        chat_template_kwargs={"enable_thinking": False},
        max_completion_length=512,
        temperature=0.7,
        loss_type="dapo",
        seed=SEED,
        report_to=["trackio"],
        project="upvotes-grpo",
        save_strategy="steps",
        save_steps=100,
        # Configure vLLM
        use_vllm=True,
        vllm_mode="server",
    )

    return config

def load_judge_model():
    model = AutoModelForCausalLM.from_pretrained(JUDGE_MODEL_ID, dtype=torch.bfloat16, token=os.getenv("HF_ACCESS_TOKEN")).to(device)
    tok = AutoTokenizer.from_pretrained(JUDGE_MODEL_ID)

    # We want left padding so that our logits_to_keep=1 defauts to a real token,
    # so pad tokens are now only on the left side
    tok.padding_side = "left"

    assert tok.padding_side == "left"
    model.eval()
    model.requires_grad_(False)

    return model, tok

def judge_reward(prompts, completions, **kwargs):
    assert len(prompts) == len(completions)
    assert len(completions) % NUM_GENERATIONS == 0

    completion_pairs = []
    pair_prompts = []
    pair_indices = []

    for i in range(0, len(completions), NUM_GENERATIONS):
        group = completions[i : i + NUM_GENERATIONS]
        prompt = prompts[i][0]["content"]

        # Make 8C2 = 28 pairs per group
        for j, k in itertools.combinations(range(NUM_GENERATIONS), 2):
            completion_pairs.append(
                (group[j][0]["content"], group[k][0]["content"])
            )
            pair_prompts.append(prompt)
            pair_indices.append((i + j, i + k))

    rewards = [0.0] * len(completions)

    # Run judge in batches
    for i in range(0, len(completion_pairs), JUDGE_BATCH_SIZE):
        end = i + JUDGE_BATCH_SIZE

        batch, flips_idx = format_chat_template(
            pair_prompts[i:end],
            completion_pairs[i:end],
            judge_tok
        )

        input_ids, attn_mask = batch["input_ids"], batch["attention_mask"]

        margins = reward_func(judge_model, A_TOKEN, B_TOKEN, input_ids, attn_mask)
        scores = unflip_judge_responses(margins.float().tolist(), flips_idx)

        # Assign rewards to the original completions
        for (j, k), score in zip(pair_indices[i:end], scores):
            rewards[j] += score
            rewards[k] -= score

    # Average across comparisons for each completion
    rewards = [r / (NUM_GENERATIONS - 1) for r in rewards]

    return rewards


@torch.no_grad()
def reward_func(judge_model, A_TOKEN, B_TOKEN, input_ids, attention_mask):

    input_ids = input_ids.to(judge_model.device)
    attention_mask = attention_mask.to(judge_model.device)

    # we want last tokens prob of A or  B
    logits = judge_model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=1).logits # (B, 1, C)
    assert logits.size(1) == 1

    ab_logits = logits[:, -1, [A_TOKEN, B_TOKEN]]  # (B, 2)

    # return logits(A) - logits(B)
    return (ab_logits[:, 0] - ab_logits[:, 1])

def train(grpo_model, tok, student_dataset):
    training_args = config_grpo()

    trainer = GRPOTrainer(
        model=grpo_model, processing_class=tok, reward_funcs=judge_reward, args=training_args, train_dataset=student_dataset
    )

    trainer.train()
    trainer.save_model(str(OUTPUT_DIR))

    return

if __name__ == "__main__":
    torch.manual_seed(SEED)

    dataset = load_dataset()
    student_dataset = load_student_dataset(dataset)

    judge_model, judge_tok = load_judge_model()

    a_ids = judge_tok.encode("A", add_special_tokens=False)
    b_ids = judge_tok.encode("B", add_special_tokens=False)

    assert len(a_ids) == 1
    assert len(b_ids) == 1

    A_TOKEN = a_ids[0]
    B_TOKEN = b_ids[0]

    student_model, student_tok = load_student_model()

    train(student_model, student_tok, student_dataset)