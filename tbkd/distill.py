"""Losses.

ce          cross-entropy on the gold labels only (the student trained on its own)
kd          (1 - alpha) * CE + alpha * T^2 * KL(teacher_T || student_T)            (Hinton et al., 2015)
kd_hidden   kd + beta * mean over mapped layers of MSE(student hidden, teacher hidden) on real tokens
            (the intermediate-layer term of TinyBERT, Jiao et al., 2020; Patient KD, Sun et al., 2019)
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


def kd_logits(student, teacher, temperature: float) -> torch.Tensor:
    t = temperature
    return F.kl_div(F.log_softmax(student / t, -1), F.softmax(teacher / t, -1), reduction="batchmean") * t * t


def hidden_mse(student_h, teacher_h, layer_map, mask) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(student_h[0].dtype)
    denom = m.sum() * student_h[0].shape[-1]
    losses = [(((s - teacher_h[j]) ** 2) * m).sum() / denom for s, j in zip(student_h, layer_map)]
    return torch.stack(losses).mean()


def loss(mode, logits, labels, t_logits=None, s_hidden=None, t_hidden=None, layer_map=None, mask=None,
         alpha: float = 0.7, temperature: float = 2.0, beta: float = 1.0) -> tuple[torch.Tensor, dict]:
    ce = F.cross_entropy(logits, labels)
    if mode == "ce":
        return ce, {"ce": ce.item()}
    kd = kd_logits(logits, t_logits, temperature)
    total = (1 - alpha) * ce + alpha * kd
    parts = {"ce": ce.item(), "kd": kd.item()}
    if mode == "kd_hidden":
        h = hidden_mse(s_hidden, t_hidden, layer_map, mask)
        total = total + beta * h
        parts["hidden"] = h.item()
    elif mode != "kd":
        raise KeyError(mode)
    return total, parts
