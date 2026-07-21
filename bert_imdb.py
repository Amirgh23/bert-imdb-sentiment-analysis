"""Fine-tune a pre-trained BERT model for binary IMDB sentiment classification."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="prajjwal1/bert-tiny")
    p.add_argument("--train-size", type=int, default=512)
    p.add_argument("--test-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="outputs/results.json")
    return p.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    seed_everything(args.seed)
    started = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # IMDB has fixed, balanced train/test splits. Shuffle deterministically, then sample.
    ds = load_dataset("stanfordnlp/imdb")
    train = ds["train"].shuffle(seed=args.seed).select(range(min(args.train_size, len(ds["train"]))))
    test = ds["test"].shuffle(seed=args.seed).select(range(min(args.test_size, len(ds["test"]))))

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    train = train.map(tokenize, batched=True, remove_columns=["text"])
    test = test.map(tokenize, batched=True, remove_columns=["text"])
    train = train.rename_column("label", "labels")
    test = test.rename_column("label", "labels")
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collator, generator=generator)
    test_loader = DataLoader(test, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, id2label={0: "negative", 1: "positive"}, label2id={"negative": 0, "positive": 1}
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate)

    model.train()
    epoch_losses = []
    for epoch in range(args.epochs):
        total_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            output = model(**batch)
            output.loss.backward()
            optimizer.step()
            total_loss += output.loss.item()
        epoch_losses.append(total_loss / len(train_loader))
        print(f"epoch={epoch + 1} mean_train_loss={epoch_losses[-1]:.4f}")

    model.eval()
    y_true, y_pred = [], []
    with torch.inference_mode():
        for batch in test_loader:
            labels = batch.pop("labels")
            logits = model(**{k: v.to(device) for k, v in batch.items()}).logits.cpu()
            y_true.extend(labels.tolist())
            y_pred.extend(logits.argmax(dim=-1).tolist())

    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    results = {
        "model": args.model,
        "device": str(device),
        "train_size": len(train),
        "test_size": len(test),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "mean_train_loss_by_epoch": epoch_losses,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_positive": precision,
        "recall_positive": recall,
        "f1_positive": f1,
        "confusion_matrix_rows_true_cols_pred": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "runtime_seconds": time.perf_counter() - started,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
