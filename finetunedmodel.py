"""
Fine-tuned mBERT for Swahili / English / Code-Switched sentence classification.

Fine-tunes pre-trained multilingual BERT on the locally-built dataset so it
learns the code-switching patterns specific to Kenyan banking queries. Compared
against the zero-shot baseline in basemodel.py to show the uplift from local
adaptation.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import classification_report, confusion_matrix
from tqdm.auto import tqdm

# Reproducibility.
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Canonical label mapping (shared with basemodel.py). The two CSVs use different
# spellings ("Code-Switched" vs "code_switch"), so labels are normalised first.
LABEL_MAP = {"english": 0, "swahili": 1, "code-switched": 2}
ID2LABEL = {v: k for k, v in LABEL_MAP.items()}
TARGET_NAMES = ["English", "Swahili", "Code-Switched"]


def normalise_label(label: str) -> str:
    label = str(label).strip().lower()
    return "code-switched" if label in {"code_switch", "code-switched"} else label


def load_split(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["label_id"] = df["label"].map(normalise_label).map(LABEL_MAP)
    df = df.dropna(subset=["label_id"]).reset_index(drop=True)
    df["label_id"] = df["label_id"].astype(int)
    return df


# Paths are relative — place CSVs alongside this script.
# NOTE: the training file is named "traningd.csv" (as provided).
df_train = load_split("traningd.csv")
df_test = load_split("testingd.csv")
print("Train size:", len(df_train), "Test size:", len(df_test))

tokenizer = BertTokenizerFast.from_pretrained("bert-base-multilingual-cased")


class CodeSwitchDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=64):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]),
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(int(self.labels[idx]), dtype=torch.long),
        }


train_dataset = CodeSwitchDataset(df_train["sentence"], df_train["label_id"], tokenizer)
test_dataset = CodeSwitchDataset(df_test["sentence"], df_test["label_id"], tokenizer)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

model = BertForSequenceClassification.from_pretrained(
    "bert-base-multilingual-cased", num_labels=3
).to(device)

EPOCHS = 3
optimizer = AdamW(model.parameters(), lr=2e-5)
total_steps = EPOCHS * len(train_loader)
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.1 * total_steps),  # 10% warm-up
    num_training_steps=total_steps,
)


def train_one_epoch(model, loader, optimizer, scheduler):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="Training"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # stabilise updates
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)


for epoch in range(EPOCHS):
    avg_loss = train_one_epoch(model, train_loader, optimizer, scheduler)
    print(f"Epoch {epoch + 1}/{EPOCHS} - avg training loss: {avg_loss:.4f}")


def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            all_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return np.array(all_preds), np.array(all_labels)


preds, labels = evaluate(model, test_loader)
print("\nClassification report (fine-tuned):")
print(classification_report(labels, preds, target_names=TARGET_NAMES, digits=4))
print("Confusion matrix (rows = true, cols = predicted):")
print(confusion_matrix(labels, preds))
