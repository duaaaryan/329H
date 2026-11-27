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
import json
import os
import dotenv

dotenv.load_dotenv()

MODEL_ID = "Qwen/Qwen3.5-2B"
LORA_RANK = 16
MAX_TOKENS = 512
TRAIN_PATH = Path("/Users/duaaaryan07/Downloads/329H/datasets/stackoverflow/train.jsonl")
assert TRAIN_PATH.exists()

device = torch.device("cuda" if torch.cuda.is_available() else "mps")

def make_lora_model(model):
    # Check names of modules first
    # print(set(n for n, p in model.named_modules()))

    config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.1,
        bias="none",
        task_type="SEQ_CLS",
    )

    model = get_peft_model(model, config)

    return model


class Reward_Model(nn.Module):
    def __init__(self):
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
        logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
        return logits.squeeze(-1)
    
    def _tokenizer(self):
        return self.tokenizer


class RewardDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def collate_fn(self, batch):
        # Tokenizes and pads the best and worst answers for a batch

        # Tokenization:
        assert self.tokenizer.pad_token_id is not None
        assert self.tokenizer.pad_token_id != self.tokenizer.eos_token_id
        best_ids = [item["best"] for item in batch]
        worst_ids = [item["worst"] for item in batch]
        winners = self.tokenizer(best_ids, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt").to(device)
        losers = self.tokenizer(worst_ids, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt").to(device)


        return {"winner_input_ids": winners["input_ids"], "winner_attention_mask": winners["attention_mask"], "loser_input_ids": losers["input_ids"], "loser_attention_mask": losers["attention_mask"]}


    def __getitem__(self, idx):
        return self.data[idx]


def load_train_data():
    with open(TRAIN_PATH, 'r', encoding="utf-8") as f:
        data = [json.loads(line) for line in f]
    return RewardDataset(data, model._tokenizer())

def loss_fn(r_w, r_l):
    return F.softplus(-(r_w - r_l)).mean()


def train(model, train_dataloader):
    torch.manual_seed(42)
    model.train()
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=1, gamma=0.9)
    for batch in tqdm.tqdm(train_dataloader, desc="Training"):
        winner_ids = batch["winner_input_ids"]
        loser_ids = batch["loser_input_ids"]
        winner_attn_mask = batch["winner_attention_mask"]
        loser_attn_mask = batch["loser_attention_mask"]
        r_w, r_l = model(winner_ids, winner_attn_mask), model(loser_ids, loser_attn_mask) # These give the last token's reward using last-token pooling
        loss = loss_fn(r_w, r_l)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optim.step()
        lr_scheduler.step()
        optim.zero_grad()

        print(f"Loss: {loss.item()}")
    # save optim state along with model
    torch.save({
        "model": model.state_dict(),
        "optim": optim.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict()
    }, "reward_model_state.pth")

if __name__ == "__main__":
    model = Reward_Model().to(device)
    training_data = load_train_data()
    train_dataloader: torch.utils.data.dataloader.DataLoader[Any] = DataLoader(training_data, batch_size=4, shuffle=True, collate_fn=training_data.collate_fn)
    train(model, train_dataloader)
