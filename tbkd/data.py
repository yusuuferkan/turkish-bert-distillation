"""OffensEval-TR 2020: 31,756 training and 3,528 test tweets, labelled offensive (OFF) or not (NOT).

The official test split is kept untouched; 10 % of the training tweets (stratified, fixed seed)
are held out for model selection.
"""
from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

REPO = "coltekin/offenseval2020_tr"
LABELS = ["NOT", "OFF"]


def parquet_paths(cache_dir: str = "hf") -> dict[str, str]:
    """Download (once) the parquet export that the Hub builds for this dataset; no loading script runs."""
    from huggingface_hub import snapshot_download

    root = snapshot_download(REPO, repo_type="dataset", revision="refs/convert/parquet", cache_dir=cache_dir)
    return {s: glob.glob(str(Path(root) / "offenseval2020-turkish" / s / "*.parquet"))[0] for s in ("train", "test")}


def load_splits(cache_dir: str = "hf", val_frac: float = 0.1, seed: int = 0):
    import pyarrow.parquet as pq

    paths = parquet_paths(cache_dir)
    tr = pq.read_table(paths["train"]).to_pydict()
    te = pq.read_table(paths["test"]).to_pydict()
    texts, labels = np.array(tr["tweet"], dtype=object), np.array(tr["subtask_a"])
    val_idx = stratified_holdout(labels, val_frac, seed)
    mask = np.zeros(len(labels), bool)
    mask[val_idx] = True
    return {
        "train": (list(texts[~mask]), labels[~mask]),
        "val": (list(texts[mask]), labels[mask]),
        "test": (list(te["tweet"]), np.array(te["subtask_a"])),
    }


def stratified_holdout(labels: np.ndarray, frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        out.append(rng.choice(idx, int(round(frac * len(idx))), replace=False))
    return np.sort(np.concatenate(out))


@dataclass
class Encoded:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor

    def __len__(self):
        return len(self.labels)

    def batches(self, size: int, shuffle: bool = False, generator=None):
        order = torch.randperm(len(self), generator=generator) if shuffle else torch.arange(len(self))
        for i in range(0, len(self), size):
            j = order[i:i + size]
            m = self.attention_mask[j]
            n = int(m.sum(1).max())  # trim padding to the longest sequence in the batch
            yield self.input_ids[j, :n], m[:, :n], self.labels[j], j


def encode(tokenizer, texts, labels, max_len: int = 128) -> Encoded:
    enc = tokenizer(list(texts), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    return Encoded(enc["input_ids"], enc["attention_mask"], torch.as_tensor(np.asarray(labels), dtype=torch.long))
