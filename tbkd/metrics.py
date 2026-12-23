"""Macro-F1 (the OffensEval ranking metric), per-class F1, accuracy and calibration."""
from __future__ import annotations

import numpy as np
import torch


def f1_per_class(pred: np.ndarray, gold: np.ndarray, n_classes: int = 2) -> list[float]:
    out = []
    for c in range(n_classes):
        tp = np.sum((pred == c) & (gold == c))
        fp = np.sum((pred == c) & (gold != c))
        fn = np.sum((pred != c) & (gold == c))
        out.append(float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else 0.0)
    return out


def ece(probs: np.ndarray, gold: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error of the top-class confidence."""
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == gold[m]).mean() - conf[m].mean())
    return float(e)


def scores(logits, labels) -> dict:
    logits = torch.as_tensor(logits).float()
    gold = torch.as_tensor(labels).numpy()
    probs = torch.softmax(logits, -1).numpy()
    pred = probs.argmax(1)
    f1 = f1_per_class(pred, gold)
    return {"macro_f1": float(np.mean(f1)), "f1_not": f1[0], "f1_off": f1[1],
            "accuracy": float((pred == gold).mean()), "ece": ece(probs, gold)}
