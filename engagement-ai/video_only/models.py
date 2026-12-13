"""Simple video-only models: logistic/MLP (static) and GRU (temporal)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


def build_static_models(seed: int = 42) -> Dict[str, object]:
    # Features are already z-scored from train-only stats; identity scaler is a no-op
    # safety net for sklearn solvers.
    logreg = Pipeline(
        [
            ("scale", StandardScaler(with_mean=False, with_std=False)),
            (
                "clf",
                LogisticRegression(
                    max_iter=400,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=seed,
                ),
            ),
        ]
    )
    mlp = Pipeline(
        [
            ("scale", StandardScaler(with_mean=False, with_std=False)),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    alpha=1e-3,
                    max_iter=400,
                    random_state=seed,
                    early_stopping=True,
                    validation_fraction=0.1,
                ),
            ),
        ]
    )
    return {"logreg": logreg, "mlp": mlp}


class ClipSequenceDataset(Dataset):
    def __init__(self, sequences: List[np.ndarray], labels: List[int]):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.sequences[idx].astype(np.float32))
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


class WindowGRU(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 32, n_classes: int = 4):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, batch_first=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, x, lengths=None):
        # x: (B, T, F)
        out, h = self.gru(x)
        feat = self.drop(h[-1])
        return self.fc(feat)


def collate_pad(batch):
    xs, ys = zip(*batch)
    lengths = [t.shape[0] for t in xs]
    max_t = max(lengths)
    feat = xs[0].shape[1]
    padded = torch.zeros(len(xs), max_t, feat)
    for i, t in enumerate(xs):
        padded[i, : t.shape[0]] = t
    y = torch.stack(ys)
    return padded, y, torch.tensor(lengths)


def train_gru(
    train_seq: List[np.ndarray],
    train_y: List[int],
    val_seq: List[np.ndarray],
    val_y: List[int],
    n_classes: int = 4,
    epochs: int = 25,
    seed: int = 42,
    device: str = "cpu",
) -> Tuple[WindowGRU, dict]:
    torch.manual_seed(seed)
    dim = train_seq[0].shape[1]
    model = WindowGRU(dim, hidden=32, n_classes=n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    counts = np.bincount(np.array(train_y), minlength=n_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (n_classes * counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))

    train_loader = DataLoader(
        ClipSequenceDataset(train_seq, train_y),
        batch_size=16,
        shuffle=True,
        collate_fn=collate_pad,
    )
    history = {"val_acc": []}
    best_state = None
    best_acc = -1.0

    for epoch in range(epochs):
        model.train()
        for xb, yb, _lens in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()
        acc = _eval_acc(model, val_seq, val_y, device)
        history["val_acc"].append(acc)
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"best_val_acc": best_acc, "history": history}


def _eval_acc(model, seqs, labels, device):
    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in zip(seqs, labels):
            xt = torch.from_numpy(x.astype(np.float32)).unsqueeze(0).to(device)
            pred = int(model(xt).argmax(dim=1).cpu().item())
            correct += int(pred == y)
    return correct / max(len(labels), 1)


def gru_predict_proba(model: WindowGRU, seqs: List[np.ndarray], device: str = "cpu") -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for x in seqs:
            xt = torch.from_numpy(x.astype(np.float32)).unsqueeze(0).to(device)
            p = torch.softmax(model(xt), dim=1).cpu().numpy()[0]
            probs.append(p)
    return np.vstack(probs) if probs else np.zeros((0, 4), dtype=np.float32)
