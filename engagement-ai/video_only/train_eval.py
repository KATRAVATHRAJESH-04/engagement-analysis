"""Train/evaluate static vs temporal video models + ablations. Test participants only."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import CLASS_NAMES, FEATURE_GROUPS, N_CLASSES, WINDOW_FEATURE_COLUMNS
from .models import build_static_models, gru_predict_proba, train_gru
from .normalize import TrainOnlyNormalizer


def _safe_auc(y_true: np.ndarray, proba: np.ndarray) -> object:
    present = np.unique(y_true)
    if present.size < 2:
        return None
    try:
        return float(
            roc_auc_score(y_true, proba, multi_class="ovr", average="weighted", labels=list(range(N_CLASSES)))
        )
    except ValueError:
        return None


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None = None) -> dict:
    labels = list(range(N_CLASSES))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "roc_auc_ovr_weighted": _safe_auc(y_true, proba) if proba is not None else None,
        "n_samples": int(len(y_true)),
        "class_names": CLASS_NAMES,
        "report": classification_report(
            y_true, y_pred, labels=labels, target_names=CLASS_NAMES, zero_division=0, output_dict=True
        ),
    }


def majority_baseline(y_train: np.ndarray, y_test: np.ndarray) -> dict:
    if len(y_train) == 0:
        return {"accuracy": None}
    maj = int(np.bincount(y_train).argmax())
    pred = np.full_like(y_test, maj)
    return {
        "majority_class": maj,
        **classification_metrics(y_test, pred, None),
    }


def fit_transform_splits(df: pd.DataFrame, columns: List[str]):
    train = df[df["split"] == "train"]
    val = df[df["split"] == "validation"]
    test = df[df["split"] == "test"]
    norm = TrainOnlyNormalizer(columns).fit(train)
    return {
        "train": (norm.transform(train), train["engagement_label"].to_numpy(dtype=int), train),
        "validation": (norm.transform(val), val["engagement_label"].to_numpy(dtype=int), val),
        "test": (norm.transform(test), test["engagement_label"].to_numpy(dtype=int), test),
        "normalizer": norm,
    }


def train_static(df: pd.DataFrame, columns: List[str], seed: int = 42) -> dict:
    packed = fit_transform_splits(df, columns)
    Xtr, ytr, _ = packed["train"]
    Xte, yte, test_df = packed["test"]
    models = build_static_models(seed)
    results = {}
    fitted = {}
    for name, model in models.items():
        if len(np.unique(ytr)) < 2:
            results[name] = {"error": "Need at least two classes in train"}
            continue
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        proba = model.predict_proba(Xte) if hasattr(model, "predict_proba") else None
        if proba is not None and proba.shape[1] < N_CLASSES:
            full = np.zeros((len(pred), N_CLASSES), dtype=np.float64)
            for i, cls in enumerate(model.classes_):
                full[:, int(cls)] = proba[:, i]
            proba = full
        results[name] = classification_metrics(yte, pred, proba)
        fitted[name] = model
    results["majority_baseline"] = majority_baseline(ytr, yte)
    return {
        "metrics": results,
        "models": fitted,
        "normalizer": packed["normalizer"],
        "test_df": test_df,
    }


def _clip_sequences(split_df: pd.DataFrame, X: np.ndarray) -> Tuple[List[np.ndarray], List[int], List[str]]:
    seqs, ys, ids = [], [], []
    split_df = split_df.reset_index(drop=True)
    for vid, grp in split_df.groupby("video_id", sort=False):
        order = np.argsort(grp["window_id"].to_numpy())
        idx = grp.index.to_numpy()[order]
        seq = X[idx]
        ys.append(int(grp["engagement_label"].iloc[0]))
        seqs.append(seq)
        ids.append(str(vid))
    return seqs, ys, ids


def train_temporal(df: pd.DataFrame, columns: List[str], seed: int = 42) -> dict:
    packed = fit_transform_splits(df, columns)
    Xtr, _, tr_df = packed["train"]
    Xva, _, va_df = packed["validation"]
    Xte, _, te_df = packed["test"]
    tr_seq, tr_y, _ = _clip_sequences(tr_df.reset_index(drop=True), Xtr)
    va_seq, va_y, _ = _clip_sequences(va_df.reset_index(drop=True), Xva)
    te_seq, te_y, te_ids = _clip_sequences(te_df.reset_index(drop=True), Xte)
    if not tr_seq or not te_seq:
        return {"error": "No sequences available", "metrics": {}}
    lengths = [s.shape[0] for s in tr_seq + va_seq + te_seq]
    model, hist = train_gru(tr_seq, tr_y, va_seq, va_y, n_classes=N_CLASSES, seed=seed)
    proba = gru_predict_proba(model, te_seq)
    pred = proba.argmax(axis=1)
    yte = np.array(te_y)
    metrics = classification_metrics(yte, pred, proba)
    metrics["n_clips"] = int(len(te_y))
    metrics["sequence_length_mean"] = float(np.mean(lengths))
    metrics["sequence_length_min"] = int(np.min(lengths))
    metrics["sequence_length_max"] = int(np.max(lengths))
    return {
        "metrics": {"gru": metrics, "majority_baseline": majority_baseline(np.array(tr_y), yte)},
        "model": model,
        "normalizer": packed["normalizer"],
        "history": hist,
        "test_video_ids": te_ids,
        "test_pred": pred.tolist(),
        "test_true": yte.tolist(),
    }


def clip_level_from_window_model(model, df: pd.DataFrame, columns: List[str], normalizer: TrainOnlyNormalizer) -> dict:
    """Average window probabilities per clip (static model, clip-level eval)."""
    test = df[df["split"] == "test"].copy()
    X = normalizer.transform(test)
    proba = model.predict_proba(X)
    if proba.shape[1] < N_CLASSES:
        full = np.zeros((len(test), N_CLASSES))
        for i, cls in enumerate(model.classes_):
            full[:, int(cls)] = proba[:, i]
        proba = full
    test = test.reset_index(drop=True)
    rows = []
    for vid, grp in test.groupby("video_id"):
        p = proba[grp.index.to_numpy()].mean(axis=0)
        rows.append((int(grp["engagement_label"].iloc[0]), int(p.argmax()), p))
    y = np.array([r[0] for r in rows])
    pred = np.array([r[1] for r in rows])
    P = np.vstack([r[2] for r in rows])
    return classification_metrics(y, pred, P)


def run_ablations(df: pd.DataFrame, seed: int = 42) -> dict:
    out = {}
    groups = dict(FEATURE_GROUPS)
    groups["all_visual"] = WINDOW_FEATURE_COLUMNS
    for name, cols in groups.items():
        res = train_static(df, cols, seed=seed)
        out[name] = res["metrics"].get("logreg", res["metrics"])
    return out
