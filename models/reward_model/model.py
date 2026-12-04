import torch.utils.data.dataloader
from typing import Any
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
from peft import LoraConfig, get_peft_model
import tqdm
from pathlib import Path
import argparse
import json
import math
import os
import sys
import dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from environment.extract import format_rm_input

dotenv.load_dotenv()

MODEL_ID = os.getenv("STUDENT_MODEL_ID", "Qwen/Qwen3.5-2B")   # on the cluster: a local copy
LORA_RANK = 16
MAX_QUESTION_TOKENS = 256   
MAX_ANSWER_TOKENS = 512
MAX_TOKENS = MAX_QUESTION_TOKENS + MAX_ANSWER_TOKENS + 16   # + the template's own words
EPOCHS = 3
BATCH_SIZE = 8    
ACCUM_STEPS = 8    
LR = 1e-4
WARMUP_FRACTION = 0.05
ROOT = Path(__file__).resolve().parents[2] 
TRAIN_PATH = ROOT / "datasets" / "stackoverflow" /"train.jsonl"
VAL_PATH = ROOT /"datasets" / "stackoverflow" / "val.jsonl"
OUT_DIR = ROOT / "results" / "reward_model"
assert TRAIN_PATH.exists()

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

def make_lora_model(model):
    # Check names of modules first
    # print(set(n for n, p in model.named_modules()))

    """LoRA on the attention projections, scoring head left trainable."""
    config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=16,
        target_modules=r".*layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|out_proj))",
        lora_dropout=0.1,
        bias="none",
        task_type="SEQ_CLS",
    )

    model = get_peft_model(model, config)

    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()

    return model


class Reward_Model(nn.Module):
    """One score for a question-answer pair."""
    def __init__(self):
        """Load Qwen and attach a single-number head."""
        super().__init__()
        config = AutoConfig.from_pretrained(MODEL_ID)
        config.num_labels = 1
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=os.getenv("HF_ACCESS_TOKEN"))

        config.pad_token_id = self.tokenizer.pad_token_id
        if hasattr(config, "text_config"):
            config.text_config.num_labels = 1
            config.text_config.pad_token_id = self.tokenizer.pad_token_id

        self.model = make_lora_model(AutoModelForSequenceClassification.from_pretrained(MODEL_ID, config=config, dtype=torch.bfloat16).to(device))



    def forward(self, input_ids, attention_mask):
        # Have to return the last token's reward
        # last real token needs to be used
        """Score at the last real token."""
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
        return logits.squeeze(-1).float()
    
    def _tokenizer(self):
        """The tokenizer the rest of the code asks the model for."""
        return self.tokenizer


def rm_texts(tokenizer, questions, answers):
    """Truncate the question and the answer, then format them."""
    def cut(text, limit):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        return text if len(ids) <= limit else tokenizer.decode(ids[:limit])

    return [format_rm_input(cut(q, MAX_QUESTION_TOKENS), cut(a, MAX_ANSWER_TOKENS)) for q, a in zip(questions, answers)]


class RewardDataset(Dataset):
    """Pairs of a better answer and a worse one."""
    def __init__(self, data, tokenizer):
        """Keep the rows and the tokenizer."""
        self.data = data
        self.tokenizer = tokenizer

    def __len__(self):
        """How many pairs."""
        return len(self.data)

    def collate_fn(self, batch):
        # Tokenizes and pads the best and worst answers for a batch

        # Tokenization:
        """Tokenize and pad the better and worse answers in a batch."""
        assert self.tokenizer.pad_token_id is not None
        assert self.tokenizer.pad_token_id != self.tokenizer.eos_token_id
        if "question" not in batch[0]:
            raise KeyError("no question in pair")
        questions = [item["question"] for item in batch]
        best_ids = rm_texts(self.tokenizer, questions, [item["best"] for item in batch])
        worst_ids = rm_texts(self.tokenizer, questions, [item["worst"] for item in batch])
        winners = self.tokenizer(best_ids, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt").to(device)
        losers = self.tokenizer(worst_ids, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt").to(device)


        return {"winner_input_ids": winners["input_ids"], "winner_attention_mask": winners["attention_mask"], "loser_input_ids": losers["input_ids"], "loser_attention_mask": losers["attention_mask"]}


    def __getitem__(self, idx):
        """One raw pair."""
        return self.data[idx]


def load_data(path, model):
    """Read a jsonl file into a RewardDataset."""
    with open(path, 'r', encoding="utf-8") as f:
        data = [json.loads(line) for line in f]
    return RewardDataset(data, model._tokenizer())


@torch.no_grad()
def pairwise_accuracy(model, dataloader):
    # Share of pairs where the better answer gets the higher reward...
    """Share of pairs where the better answer scores higher, and the mean loss."""
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    for batch in tqdm.tqdm(dataloader, desc="Validating"):
        r_w = model(batch["winner_input_ids"], batch["winner_attention_mask"])
        r_l = model(batch["loser_input_ids"], batch["loser_attention_mask"])
        correct += (r_w > r_l).sum().item()
        total += r_w.numel()
        # print(r_w, r_l)
        loss_sum += F.softplus(-(r_w - r_l)).sum().item()
    model.train()

    return correct/total, loss_sum/total


def trainable_state(model):
    # Only what was trained (LoRA matrices and the scoring head) -> not the frozen base!
    """LoRA weights and the scoring head, which is all the checkpoint stores."""
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}

def loss_fn(r_w, r_l):
    """Bradley-Terry loss."""
    return F.softplus(-(r_w - r_l)).mean()


def train(model, train_dataloader, val_dataloader):
    """Three epochs, warmup then cosine. Saves the best validation accuracy."""
    model.train()
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)

    # Warmup then cos down to 0
    # Step once per optimizer step, not every batch.
    total_steps = math.ceil(len(train_dataloader) / ACCUM_STEPS) * EPOCHS
    warmup = max(1, int(WARMUP_FRACTION * total_steps))
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda step: (step + 1) / warmup if step < warmup
        else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup))))

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    best_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        for i, batch in enumerate(tqdm.tqdm(train_dataloader, desc=f"epoch {epoch}")):
            winner_ids = batch["winner_input_ids"]
            loser_ids = batch["loser_input_ids"]
            winner_attn_mask = batch["winner_attention_mask"]
            loser_attn_mask = batch["loser_attention_mask"]
            r_w = model(winner_ids, winner_attn_mask)
            r_l = model(loser_ids, loser_attn_mask)
            loss = loss_fn(r_w, r_l)
            (loss / ACCUM_STEPS).backward()
            if (i + 1) % ACCUM_STEPS == 0 or i + 1 == len(train_dataloader):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
                optim.step()
                lr_scheduler.step()
                optim.zero_grad()

        val_acc, val_loss = pairwise_accuracy(model, val_dataloader)
        print(epoch, val_acc, val_loss)
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "model": trainable_state(model),
                "optim": optim.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "epoch": epoch,
                "val_accuracy": val_acc,
                "model_id": MODEL_ID,
                "lora_rank": LORA_RANK,
            }, OUT_DIR / "reward_model_state.pth")
            
    print(best_acc)


if __name__ == "__main__":
    torch.manual_seed(42)
    model = Reward_Model().to(device)
    training_data = load_data(TRAIN_PATH, model)
    train_dataloader: torch.utils.data.dataloader.DataLoader[Any] = DataLoader(training_data, batch_size=BATCH_SIZE, shuffle=True, collate_fn=training_data.collate_fn)

    val_data = load_data(VAL_PATH, model)
    val_dataloader: torch.utils.data.dataloader.DataLoader[Any] = DataLoader(val_data, batch_size=BATCH_SIZE * 2, shuffle=False, collate_fn=val_data.collate_fn)
    train(model, train_dataloader, val_dataloader)
