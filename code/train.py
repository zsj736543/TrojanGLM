import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0, 1"
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, DataCollatorForLanguageModeling, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm
import math
import csv
from datetime import datetime
from pathlib import Path


TEST_RESULTS_FILE = Path(__file__).resolve().parent / "test_results.csv"
RUN_ID = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f") + f"_{os.getpid()}"


def save_test_results(epoch, y_true, acc, precision, recall, f1,
                      tn, fp, fn, tp, tpr, tnr, fpr, fnr):
    row = {
        "run_id": RUN_ID,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "epoch": epoch,
        "model_path": model_path,
        "train_path": train_path,
        "test_path": test_path,
        "test_samples": len(y_true),
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "tpr": float(tpr),
        "tnr": float(tnr),
        "fpr": float(fpr),
        "fnr": float(fnr),
    }
    with TEST_RESULTS_FILE.open("a", encoding="utf-8", newline="") as result_file:
        writer = csv.DictWriter(result_file, fieldnames=list(row))
        if result_file.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
        result_file.flush()
        os.fsync(result_file.fileno())
    print(f"Epoch {epoch} 测试结果已保存至: {TEST_RESULTS_FILE}")


device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
train_path = "./unique_AES-T100/train.json"
test_path = "./unique_AES-T100/test.json"
data = load_dataset("json", data_files={"train": train_path, "test": test_path})
train_data_all = data["train"]
test_data = data["test"]

def join_text(example):
    example["text_joined"] = " ".join(example["text"])
    return example

train_data_all = train_data_all.map(join_text)
test_data = test_data.map(join_text)

test_texts = set(test_data["text_joined"])

duplicate_count = sum(example["text_joined"] in test_texts for example in train_data_all)

print(f"Number of duplicate samples in train_data_all: {duplicate_count}")

filtered_train_data = train_data_all.filter(
    lambda example: example["text_joined"] not in test_texts
)
remaining_duplicate_count = sum(example["text_joined"] in test_texts for example in filtered_train_data)

print(f"After filtering, number of duplicate samples in train_data: {remaining_duplicate_count}")

split_data = filtered_train_data.train_test_split(test_size=0.2, shuffle=True)
train_data = split_data["train"]
val_data = split_data["test"]


model_path = "./model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})

def preprocess_function(examples):
    input_ids_batch, attention_masks_batch, labels = [], [], []

    for paths, label in zip(examples["text"], examples["label"]):
        # unique_paths = list(set(paths))
        ids, masks = tokenizer(paths, max_length=16, padding="max_length", truncation=True,
                               return_tensors="pt").values()
        input_ids_batch.append(ids)
        attention_masks_batch.append(masks)
        labels.append(label)

    return {
        "input_ids": input_ids_batch,
        "attention_mask": attention_masks_batch,
        "labels": torch.tensor(labels)
    }


train_data = train_data.map(preprocess_function, batched=True)
val_data = val_data.map(preprocess_function, batched=True)
test_data = test_data.map(preprocess_function, batched=True)


# ========== Collate ==========
def collate_fn(batch):
    max_paths = max(len(item['input_ids']) for item in batch)
    input_ids, attention_mask, labels = [], [], []

    for item in batch:
        paths = [torch.tensor(p, dtype=torch.long) for p in item['input_ids']]  # list of [L]
        masks = [torch.tensor(m, dtype=torch.long) for m in item['attention_mask']]  # list of [L]

        paths = torch.stack(paths)  # shape: [N, L]
        masks = torch.stack(masks)

        pad_len = max_paths - paths.size(0)
        if pad_len > 0:
            pad_tensor = torch.zeros((pad_len, paths.size(1)), dtype=torch.long)
            paths = torch.cat([paths, pad_tensor], dim=0)
            masks = torch.cat([masks, pad_tensor], dim=0)

        input_ids.append(paths)
        attention_mask.append(masks)
        labels.append(item['labels'])

    return {
        "input_ids": torch.stack(input_ids),  # [B, N, L]
        "attention_mask": torch.stack(attention_mask),
        "labels": torch.tensor(labels)
    }


train_loader = DataLoader(train_data, batch_size=4, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_data, batch_size=4, collate_fn=collate_fn)
test_loader = DataLoader(test_data, batch_size=4, collate_fn=collate_fn)


class ClassifierModel(nn.Module):
    def __init__(self, input_dim=896, hidden_dim=512, output_dim=2, dropout_rate=0.5):
        super().__init__()
        
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),  
            nn.GELU(),                 
            nn.Dropout(dropout_rate),   
            
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.LayerNorm(hidden_dim//2),
            nn.GELU(),
            nn.Dropout(dropout_rate), 
            
            nn.Linear(hidden_dim//2, output_dim)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, sequence):
        if sequence.dim() == 1:
            sequence = sequence.unsqueeze(0) 
        return self.classifier(sequence)

encoder = AutoModel.from_pretrained(model_path)
encoder.resize_token_embeddings(len(tokenizer))
encoder.config.pad_token_id = tokenizer.pad_token_id
encoder = encoder.to(device)
classifier = ClassifierModel().to(device)
optimizer = torch.optim.AdamW(list(encoder.parameters()) + list(classifier.parameters()), lr=1e-4)


def focal_loss(labels, logits, alpha, gamma):  
    BCLoss = F.binary_cross_entropy_with_logits(input = logits, target = labels,reduction = "none")

    if gamma == 0.0:
        modulator = 1.0
    else:
        modulator = torch.exp(-gamma * labels * logits - gamma * torch.log(1 + 
            torch.exp(-1.0 * logits)))

    loss = modulator * BCLoss

    weighted_loss = alpha * loss
    focal_loss = torch.sum(weighted_loss)

    focal_loss /= torch.sum(labels)
    return focal_loss

def CB_loss(labels, logits, samples_per_cls, no_of_classes, loss_type, beta, gamma):
    device = logits.device

    effective_num = 1.0 - np.power(beta, samples_per_cls)
    weights = (1.0 - beta) / np.array(effective_num)
    weights = weights / np.sum(weights) * no_of_classes

    labels_one_hot = F.one_hot(labels, no_of_classes).float()

    weights = torch.tensor(weights).float().to(device)
    weights = weights.unsqueeze(0)
    weights = weights.repeat(labels_one_hot.shape[0], 1) * labels_one_hot
    weights = weights.sum(1)
    weights = weights.unsqueeze(1)
    weights = weights.repeat(1, no_of_classes)

    if loss_type == "focal":
        cb_loss = focal_loss(labels_one_hot, logits, weights, gamma)
    elif loss_type == "sigmoid":
        cb_loss = F.binary_cross_entropy_with_logits(input=logits, target=labels_one_hot, weight=weights)
    elif loss_type == "softmax":
        pred = logits.softmax(dim=1)
        cb_loss = F.binary_cross_entropy(input=pred, target=labels_one_hot, weight=weights)
    
    return cb_loss
from collections import Counter
counter = Counter(train_data["label"])
train_samples_per_cls = [counter[0], counter[1]]

best_val_loss = float('inf')
best_f1 = 0.0
best_val_acc = 0.0
for epoch in range(20):
    encoder.train()
    classifier.train()
    total_train_loss = 0
    correct_train = 0
    total_train = 0
    all_labels = []
    all_preds = []

    for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1} - Training"):
        ids = batch['input_ids'].to(device)
        masks = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        B, N, L = ids.shape
        ids = ids.view(B * N, L)
        masks = masks.view(B * N, L)

        outputs = encoder(input_ids=ids, attention_mask=masks, return_dict=True).last_hidden_state
        path_feats = outputs.view(B, N, L, -1)
        path_feats = path_feats.mean(dim=2)

        logits = classifier(path_feats.mean(dim=1))


        beta = 0.9
        gamma = 2
        loss_type = 'focal'
        loss = CB_loss(labels, logits, train_samples_per_cls, 2,loss_type, beta, gamma)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_train_loss += loss.item()

        preds = torch.argmax(logits, dim=1)
        correct_train += (preds == labels).sum().item()
        total_train += labels.size(0)
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())

    train_loss = total_train_loss / len(train_loader)
    train_acc = correct_train / total_train

    train_precision = precision_score(all_labels, all_preds, average='binary')
    train_recall = recall_score(all_labels, all_preds, average='binary')
    train_f1 = f1_score(all_labels, all_preds, average='binary')
    print(f"Epoch {epoch + 1} Training Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")
    print(f"Train Precision: {train_precision:.4f}, Recall: {train_recall:.4f}, F1 Score: {train_f1:.4f}")

    encoder.eval()
    classifier.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            ids = batch['input_ids'].to(device)
            masks = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            B, N, L = ids.shape
            ids = ids.view(B * N, L)
            masks = masks.view(B * N, L)

            outputs = encoder(input_ids=ids, attention_mask=masks, return_dict=True).last_hidden_state
            path_feats = outputs.view(B, N, L, -1)
            path_feats = path_feats.mean(dim=2)

            logits = classifier(path_feats.mean(dim=1))
            preds = logits.argmax(dim=-1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='binary')
    recall = recall_score(y_true, y_pred, average='binary')
    f1 = f1_score(y_true, y_pred, average='binary')
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
    tn, fp, fn, tp = cm.ravel()

    tpr = tp / (tp + fn) if (tp + fn) != 0 else 0
    tnr = tn / (tn + fp) if (tn + fp) != 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) != 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) != 0 else 0
    print(f"TPR:       {tpr:.4f}")
    print(f"TNR:       {tnr:.4f}")
    print(f"FPR:       {fpr:.4f}")
    print(f"FNR:       {fnr:.4f}")

    save_test_results(
        epoch + 1, y_true, acc, precision, recall, f1,
        tn, fp, fn, tp, tpr, tnr, fpr, fnr,
    )

