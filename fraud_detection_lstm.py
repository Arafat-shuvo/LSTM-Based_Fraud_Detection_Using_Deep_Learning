"""
LSTM-based credit-card fraud detection.

Expected CSV: creditcard.csv (Kaggle Credit Card Fraud Detection dataset)
The script preserves row order, uses chronological train/validation/test splits,
fits the scaler on training data only, and labels each sequence by its final row.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset


class TransactionSequences(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray, seq_len: int):
        self.x = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.float32)
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.x) - self.seq_len + 1)

    def __getitem__(self, idx):
        end = idx + self.seq_len
        return self.x[idx:end], self.y[end - 1]


class FraudLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.25):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 32), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(32, 1),
        )

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.classifier(output[:, -1, :]).squeeze(1)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(x, y, seq_len, batch_size, shuffle=False):
    ds = TransactionSequences(x, y, seq_len)
    if len(ds) == 0:
        raise ValueError("Not enough rows for the selected sequence length.")
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=torch.cuda.is_available())


def evaluate(model, loader, device, criterion=None):
    model.eval()
    losses, probs, targets = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            if criterion:
                losses.append(criterion(logits, yb).item())
            probs.extend(torch.sigmoid(logits).cpu().numpy())
            targets.extend(yb.cpu().numpy())
    return (float(np.mean(losses)) if losses else None,
            np.asarray(targets, dtype=int), np.asarray(probs))


def main():
    parser = argparse.ArgumentParser(description="Train an LSTM fraud detector.")
    parser.add_argument("--data", default="creditcard.csv")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=10)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    df = pd.read_csv(args.data)
    if "Class" not in df.columns:
        raise ValueError("Dataset must contain a 'Class' target column.")
    if df.isnull().any().any():
        df = df.dropna().reset_index(drop=True)
    y = df["Class"].astype(int).to_numpy()
    X_df = df.drop(columns=["Class"]).select_dtypes(include=[np.number])
    if X_df.empty:
        raise ValueError("No numeric feature columns found.")
    X = X_df.to_numpy(dtype=np.float32)

    # Chronological split: no random mixing of future transactions into training.
    n = len(X)
    train_end, val_end = int(n * 0.70), int(n * 0.85)
    if train_end <= args.seq_len or val_end - train_end <= args.seq_len:
        raise ValueError("Dataset is too small for the selected sequence length.")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[:train_end]).astype(np.float32)
    X_val = scaler.transform(X[train_end:val_end]).astype(np.float32)
    X_test = scaler.transform(X[val_end:]).astype(np.float32)
    y_train, y_val, y_test = y[:train_end], y[train_end:val_end], y[val_end:]

    train_loader = make_loader(X_train, y_train, args.seq_len, args.batch_size, True)
    val_loader = make_loader(X_val, y_val, args.seq_len, args.batch_size)
    test_loader = make_loader(X_test, y_test, args.seq_len, args.batch_size)

    positives = max(int(y_train.sum()), 1)
    negatives = max(len(y_train) - positives, 1)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([negatives / positives], device=device)
    )
    model = FraudLSTM(X.shape[1], args.hidden_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    best_val = float("inf")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "lstm_fraud_detector.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running.append(loss.item())

        val_loss, _, _ = evaluate(model, val_loader, device, criterion)
        train_loss = float(np.mean(running))
        print(f"Epoch {epoch:02d}/{args.epochs} | "
              f"train_loss={train_loss:.5f} | val_loss={val_loss:.5f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "input_size": X.shape[1],
                "hidden_size": args.hidden_size,
                "seq_len": args.seq_len,
                "feature_columns": X_df.columns.tolist(),
            }, best_path)

    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    _, y_true, y_prob = evaluate(model, test_loader, device)
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "threshold": 0.5,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    print("\nTest metrics")
    print(json.dumps(metrics, indent=2))
    print("\nClassification report")
    print(classification_report(y_true, y_pred, zero_division=0))
    joblib.dump(scaler, output_dir / "scaler.joblib")
    (output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved model and artifacts to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
