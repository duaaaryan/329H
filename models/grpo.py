from datasets import Dataset
from peft import LoraConfig, get_peft_model
import torch
import numpy as np
from trl import GRPOTrainer, GRPOConfig
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
from pathlib import Path
from collections import Counter
import argparse
import json
import random
import os
import sys
import dotenv
import itertools
# import trackio as wandb

ROOT = Path(__file__).resolve().parents[1]   # the repo, wherever it is checked out
sys.path.insert(0, str(ROOT))
from environment.extract import extract_student_code
from environment.sandbox import run_many

dotenv.load_dotenv()

device = torch.device("cuda" if torch.cuda.is_available() else "mps")

# On the cluster these two point at local copies of the models (no downloads there)
JUDGE_MODEL_ID = os.getenv("JUDGE_MODEL_ID", "Qwen/Qwen3.5-9B")
STUDENT_MODEL_ID = os.getenv("STUDENT_MODEL_ID", "Qwen/Qwen3.5-2B")
TRAIN_PATH = ROOT / "datasets" / "mbpp" / "mbpp_train.jsonl"
VAL_PATH = ROOT / "datasets" / "mbpp" / "mbpp_val.jsonl"
RM_PATH = ROOT / "results" / "reward_model" / "reward_model_state.pth"
NUM_GENERATIONS = 8
MAX_COMPLETION_TOKENS = 512   # a reply that reaches this many tokens is cut off there
JUDGE_BATCH_SIZE = 64
RM_BATCH_SIZE = 32

# Set in main() from the command line
SEED = 42
OUTPUT_DIR = ROOT / "results" / "grpo"
rng = random.Random(SEED)             # which code the judge sees first
noise_rng = np.random.default_rng(SEED)   # the random arm's rewards
step_count = 0

def load_dataset():
    """Train plus val MBPP. 464 tasks."""
    assert TRAIN_PATH.exists() and VAL_PATH.exists()

    train_ds = []
    for path in [TRAIN_PATH, VAL_PATH]:
        with open(path, 'r', encoding="utf-8") as f:
            train_ds += [json.loads(line) for line in f]

    assert len(train_ds) == 464

    return train_ds

def format_chat_template(prompts, completions, tok):
    """Show the judge two replies in a random order. Also returns which side was flipped."""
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
    """Put the margin back in the original left/right order."""
    scores = []
    for m, flip in zip(margins, flips_idx):
        if(flip[0] == 1):
            scores.append(-m)
        else:
            scores.append(m)

    return scores


def load_student_dataset(dataset):
    """Prompts, plus the tests the sandbox will run."""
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
    """Qwen 2B with a LoRA adapter."""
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

    for param in lora_model.parameters():
        if param.requires_grad:
            param.data = param.data.float()

    return lora_model, tok

def config_grpo(args):

    """The GRPOConfig shared by every arm."""
    config = GRPOConfig(
        output_dir=str(OUTPUT_DIR),
        run_name=OUTPUT_DIR.name,
        learning_rate=2e-5,
        max_steps=args.max_steps,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=8,
        num_generations=NUM_GENERATIONS,
        chat_template_kwargs={"enable_thinking": False},
        max_completion_length=MAX_COMPLETION_TOKENS,
        temperature=0.7,
        loss_type="dapo",
        seed=SEED,
        report_to=[] if args.report_to == "none" else [args.report_to],
        project="upvotes-grpo",
        logging_steps=1,
        save_strategy="steps",
        save_steps=100,
        use_vllm=args.vllm != "off",
        vllm_mode="colocate" if args.vllm == "off" else args.vllm,
        vllm_gpu_memory_utilization=0.3,   # share of the GPU that vLLM may take
        vllm_model_impl=args.vllm_impl,    # "vllm": vLLM's own model code; "transformers": the Hugging Face code inside vLLM
        vllm_max_model_length=2048,        # longest prompt + the 512 completion tokens should fit in this
    )

    return config

def load_judge_model():
    """The 9B judge, frozen, with left padding."""
    model = AutoModelForCausalLM.from_pretrained(JUDGE_MODEL_ID, dtype=torch.bfloat16, token=os.getenv("HF_ACCESS_TOKEN")).to(device)
    tok = AutoTokenizer.from_pretrained(JUDGE_MODEL_ID)

    # We want left padding so that our logits_to_keep=1 defauts to a real token,
    # so pad tokens are now only on the left side
    tok.padding_side = "left"

    assert tok.padding_side == "left"
    model.eval()
    model.requires_grad_(False)

    return model, tok

def judge_scores(prompts, completions, cut_off=None):
    """Pairwise margins inside each group of 8. A cut-off reply can be gated out."""
    assert len(prompts) == len(completions)
    assert len(completions) % NUM_GENERATIONS == 0

    completion_pairs = []
    pair_prompts = []
    pair_indices = []
    gated_pairs = []

    for i in range(0, len(completions), NUM_GENERATIONS):
        group = completions[i : i + NUM_GENERATIONS]
        prompt = prompts[i][0]["content"]

        # Make 8C2 = 28 pairs per group
        for j, k in itertools.combinations(range(NUM_GENERATIONS), 2):
            if cut_off is not None and (cut_off[i + j] or cut_off[i + k]):
                gated_pairs.append((i + j, i + k))
                continue

            completion_pairs.append(
                (group[j][0]["content"], group[k][0]["content"])
            )
            pair_prompts.append(prompt)
            pair_indices.append((i + j, i + k))

    rewards = [0.0] * len(completions)
    largest_margin = 0.0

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
            largest_margin = max(largest_margin, abs(score))

    # cut off reply loses to a finished one, by the biggest margin from this step
    gate_margin = largest_margin if largest_margin > 0 else 1.0
    for j, k in gated_pairs:
        if cut_off[j] and cut_off[k]:
            continue
        loser, winner = (j, k) if cut_off[j] else (k, j)
        rewards[loser] -= gate_margin
        rewards[winner] += gate_margin

    # Average across comparisons for each completion
    return [r / (NUM_GENERATIONS - 1) for r in rewards]

def judge_reward(prompts, completions, **kwargs):
    """Judge scores, then log the step."""
    rewards = judge_scores(prompts, completions)

    log_step(prompts, completions, rewards, **kwargs)
    return rewards

def is_cut_off(ids):
    # hit the token cap and the last token isn't eos
    """True when generation stopped on the token cap instead of EOS."""
    return len(ids) >= MAX_COMPLETION_TOKENS and ids[-1] not in (student_tok.eos_token_id, student_tok.pad_token_id)

def judge_trunc_reward(prompts, completions, completion_ids, **kwargs):
    # same judge, but a cut off reply can't win. 0 wouldn't work, these already average ~0
    """Same judge, but a cut-off reply loses to a finished one."""
    cut_off = [is_cut_off(ids) for ids in completion_ids]
    rewards = judge_scores(prompts, completions, cut_off)

    log_step(prompts, completions, rewards, cut_off=cut_off, **kwargs)
    return rewards

def check_with_tests(completions, tests, setup):
    # pull the code out, then run it with the setup and the asserts
    """Pull the code out of each completion and run the sandbox."""
    codes = [extract_student_code(c[0]["content"]) for c in completions]
    return codes, run_many(codes, setup, tests)

def log_step(prompts, completions, rewards, tests, setup, results=None, cut_off=None, **kwargs):
    """Append one json record for this step to rollouts.jsonl."""
    global step_count
    step_count += 1
    state = kwargs.get("trainer_state")
    step = state.global_step if state is not None else step_count

    codes = [extract_student_code(c[0]["content"]) for c in completions]
    if results is None:
        results = run_many(codes, setup, tests)

    record = {
        "step": step,
        "reward_mean": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "pass_rate": sum(passed for passed, _ in results) / len(results),
        "errors": dict(Counter(error for _, error in results)),
        "code_lines": float(np.mean([len(code.splitlines()) for code in codes])),
        "reply_chars": float(np.mean([len(c[0]["content"]) for c in completions])),
        "samples": [
            {"task": p[-1]["content"], "reply": c[0]["content"], "reward": float(r), "result": error}
            for p, c, r, (_, error) in zip(prompts, completions, rewards, results)
        ],
    }
    if cut_off is not None:
        # judge_trunc arm: which completions ran into the token limit
        record["cut_off"] = sum(cut_off) / len(cut_off)
        for sample, cut in zip(record["samples"], cut_off):
            sample["cut_off"] = bool(cut)

    with open(OUTPUT_DIR / "rollouts.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

def tests_reward(prompts, completions, tests, setup, **kwargs):
    # 1 if all the asserts pass, else 0
    """1 if the tests passed, otherwise 0."""
    assert len(completions) == len(tests) == len(setup)

    codes, results = check_with_tests(completions, tests, setup)
    rewards = [1.0 if passed else 0.0 for passed, _ in results]

    log_step(prompts, completions, rewards, tests, setup, results=results, **kwargs)
    return rewards

def random_reward(prompts, completions, **kwargs):
    # random reward, seeded once
    """Gaussian noise from the seeded generator."""
    rewards = noise_rng.normal(loc=0.0, scale=1.0, size=len(completions)).tolist()

    log_step(prompts, completions, rewards, **kwargs)
    return rewards

def load_reward_model():
    # load the class it was trained as, so the lora names match
    """Load the vote-model checkpoint."""
    from models.reward_model.model import Reward_Model

    model = Reward_Model()
    ckpt = torch.load(RM_PATH, map_location="cpu")

    # ckpt is just the lora weights and the score head
    trained = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trained == set(ckpt["model"]), "checkpoint and model disagree on the trained weights"
    model.load_state_dict(ckpt["model"], strict=False)

    model.eval()
    model.requires_grad_(False)
    print("reward model loaded, val accuracy", ckpt["val_accuracy"], flush=True)

    return model, model._tokenizer()

@torch.no_grad()
def votes_reward(prompts, completions, **kwargs):
    # one score per reply from the vote model. doesn't run the code
    """One score per reply from the vote model. Does not run the code."""
    from models.reward_model.model import rm_texts, MAX_TOKENS

    questions = [p[-1]["content"] for p in prompts]
    answers = [c[0]["content"] for c in completions]
    texts = rm_texts(rm_tok, questions, answers)

    rewards = []
    for i in range(0, len(texts), RM_BATCH_SIZE):
        batch = rm_tok(texts[i : i + RM_BATCH_SIZE], padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt").to(device)
        rewards += reward_model(batch["input_ids"], batch["attention_mask"]).tolist()

    log_step(prompts, completions, rewards, **kwargs)
    return rewards

@torch.no_grad()
def reward_func(judge_model, A_TOKEN, B_TOKEN, input_ids, attention_mask):

    """Judge margin, logit(A) minus logit(B)."""
    input_ids = input_ids.to(judge_model.device)
    attention_mask = attention_mask.to(judge_model.device)

    # we want last tokens prob of A or  B
    logits = judge_model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=1).logits # (B, 1, C)
    assert logits.size(1) == 1

    ab_logits = logits[:, -1, [A_TOKEN, B_TOKEN]]  # (B, 2)

    # return logits(A) - logits(B)
    return (ab_logits[:, 0] - ab_logits[:, 1])

REWARDS = {"tests": tests_reward, "votes": votes_reward, "judge": judge_reward, "random": random_reward,
           "judge_trunc": judge_trunc_reward}

def train(grpo_model, tok, student_dataset, args):
    """Train and save the final adapter."""
    training_args = config_grpo(args)

    trainer = GRPOTrainer(
        model=grpo_model, processing_class=tok, reward_funcs=REWARDS[args.reward], args=training_args, train_dataset=student_dataset
    )

    # if the run died, pick up the last checkpoint and don't write those steps twice
    saved_steps = [int(path.name.split("-")[1]) for path in OUTPUT_DIR.glob("checkpoint-*")]
    last_saved = max(saved_steps, default=0)
    log_path = OUTPUT_DIR / "rollouts.jsonl"
    if log_path.exists():
        kept = [line for line in open(log_path, encoding="utf-8") if json.loads(line)["step"] < last_saved]
        log_path.write_text("".join(kept), encoding="utf-8")

    trainer.train(resume_from_checkpoint=last_saved > 0)
    trainer.save_model(str(OUTPUT_DIR / "final"))

    return

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reward", choices=list(REWARDS), required=True, help="the arm: how completions are scored")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--vllm", choices=["off", "server", "colocate"], default="colocate")
    parser.add_argument("--vllm-impl", choices=["vllm", "transformers"], default="vllm")
    parser.add_argument("--report-to", default="trackio", help="trackio, or none")
    parser.add_argument("--output-dir", default=None, help="default: results/grpo/<reward>_seed<seed>")
    args = parser.parse_args()

    SEED = args.seed
    rng = random.Random(SEED)
    noise_rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    OUTPUT_DIR = Path(args.output_dir) if args.output_dir else ROOT / "results" / "grpo" / f"{args.reward}_seed{SEED}"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("arm", args.reward, "seed", SEED, "steps", args.max_steps, "->", OUTPUT_DIR, flush=True)

    dataset = load_dataset()
    student_dataset = load_student_dataset(dataset)

    # Only the arm that needs a second model loads one
    if args.reward in ("judge", "judge_trunc"):
        judge_model, judge_tok = load_judge_model()

        a_ids = judge_tok.encode("A", add_special_tokens=False)
        b_ids = judge_tok.encode("B", add_special_tokens=False)

        assert len(a_ids) == 1
        assert len(b_ids) == 1

        A_TOKEN = a_ids[0]
        B_TOKEN = b_ids[0]

    if args.reward == "votes":
        reward_model, rm_tok = load_reward_model()

    student_model, student_tok = load_student_model()

    train(student_model, student_tok, student_dataset, args)
