import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Reward_Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, token=os.getenv("HF_ACCESS_TOKEN")).to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=os.getenv("HF_ACCESS_TOKEN"))
        hidden_size = self.model.config.hidden_size
        self.reward_head = nn.Linear(hidden_size, 1, dtype=torch.bfloat16, device=device)
        nn.init.kaiming_normal_(self.reward_head.weight, a=0, mode="fan_in", nonlinearity="relu")

        # Now must remove the lm_head
        # print(self.base_model.lm_head)
        self.model.lm_head = self.reward_head

    def forward(self, X):
        X = X.to(device)
        logits = self.model(X)
        return logits
    
    def _tokenizer(self):
        return self.tokenizer

model = Reward_Model().to(device)

class RewardDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def collate_fn(self, batch):
        # Tokenizes and pads the best and worst answers for a batch
        print(batch[0])

        # Tokenization:
        assert self.tokenizer.pad_token is not None
        assert self.tokenizer.pad_token != self.tokenizer.eos_token
        best_ids = [item["best"] for item in batch]
        worst_ids = [item["worst"] for item in batch]
        winners = self.tokenizer(best_ids, padding=True, truncation=True, return_tensors="pt").to(device)
        losers = self.tokenizer(worst_ids, padding=True, truncation=True, return_tensors="pt").to(device)
        print("shape:", winners["input_ids"].shape)
        
        # assert winners_attn_mask.sum(1) - 1 == 0
        # assert len(winners_ids) == len(losers_ids)


    
    def __getitem__(self, idx):
        return self.data[idx]




def load_train_data():
    with open(TRAIN_PATH, 'r', encoding="utf-8") as f:
        data = [json.loads(line) for line in f]
    print("dataset size:", len(data))
    return RewardDataset(data, model._tokenizer())

def loss_fn(r_w, r_l):
    return torch.log(1+torch.exp(-(r_w - r_l)))


def make_fused_model(model):
    # Check names of modules first
    # print(set(n for n, p in model.named_modules()))

    config = LoraConfig(
        r=16,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "up_proj"],
        lora_dropout=0.1,
        bias="none",
    )

    model = get_peft_model(model, config)

def train(model, tokenizer, dataset):
    torch.manual_seed(42)
    model.train()
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # We will use last-token pooling instead of mean-pooling - also easier for longer contexts:
    # for batch in tqdm.tqdm(dataset, desc="Training"):
    # TODO make training script    


    
    return

if __name__ == "__main__":
    training_data = load_train_data()
    reward_dataloader = DataLoader(training_data, batch_size=64, shuffle=True, collate_fn=training_data.collate_fn)
    print(next(iter(reward_dataloader)))

    # reward_model = Reward_Model().to(device)