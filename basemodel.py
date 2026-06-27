"""
Baseline: zero-shot mBERT (no fine-tuning).

Establishes a floor for the task by evaluating pre-trained multilingual BERT
with a fresh, untrained classification head. With random head weights the model
has no task knowledge, so accuracy here represents "no learning" — the number
the fine-tuned model must beat.
"""

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Canonical label mapping (shared with finetunedmodel.py).
# The two CSVs use different spellings ("Code-Switched" vs "code_switch"),
# so labels are normalised before mapping to keep the schemes identical.
LABEL_MAP = {"english": 0, "swahili": 1, "code-switched": 2}
TARGET_NAMES = ["English", "Swahili", "Code-Switched"]


def normalise_label(label: str) -> str:
    # Lower-case and unify the code-switch spelling across files.
    label = str(label).strip().lower()
    return "code-switched" if label in {"code_switch", "code-switched"} else label


# Load the test set (paths are relative — place CSVs alongside this script).
test_df = pd.read_csv("testingd.csv")
test_df["label"] = test_df["label"].map(normalise_label)
test_df["label_id"] = test_df["label"].map(LABEL_MAP)

tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")


class TextDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=64,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx]),
        }


test_dataset = TextDataset(test_df["sentence"].tolist(), test_df["label_id"].tolist())

# mBERT with a fresh (untrained) 3-class classification head — the baseline.
base_model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-multilingual-cased", num_labels=3
)
base_model.eval()  # inference only; no gradients

preds = []
with torch.no_grad():
    for item in test_dataset:
        input_ids = item["input_ids"].unsqueeze(0)
        attention_mask = item["attention_mask"].unsqueeze(0)
        outputs = base_model(input_ids=input_ids, attention_mask=attention_mask)
        preds.append(torch.argmax(outputs.logits, dim=1).item())

print("Base mBERT performance (no fine-tuning):")
print("Accuracy:", accuracy_score(test_df["label_id"], preds))
print("Macro F1:", f1_score(test_df["label_id"], preds, average="macro"))
print("\nClassification report:")
print(classification_report(test_df["label_id"], preds, target_names=TARGET_NAMES))
