"""Fine-tune the teacher, or train a student with or without distillation.

    python -m tbkd.train --model teacher --seed 0 --out runs/teacher_s0 --save
    python -m tbkd.train --model distilbert --mode kd_hidden --teacher runs/teacher_s0/model --seed 0 --out runs/...

The checkpoint with the best validation macro-F1 (checked every half epoch) is evaluated once on the
official test split.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import data, distill, models
from .metrics import scores

DEFAULTS = {  # lr, epochs
    "teacher": (2e-5, 3), "distilbert": (5e-5, 4), "bert4": (5e-5, 5), "bilstm": (1e-3, 8),
}


@torch.no_grad()
def predict(model, enc: data.Encoded, device, batch=256, amp=True):
    model.eval()
    out = []
    for ids, mask, _, _ in enc.batches(batch):
        with torch.autocast("cuda", torch.float16, enabled=amp and device == "cuda"):
            logits, _ = model(ids.to(device), mask.to(device))
        out.append(logits.float().cpu())
    return torch.cat(out)


def run(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = a.device
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = models.tokenizer(a.cache)
    splits = data.load_splits(a.cache)
    if a.limit:  # smoke tests only
        splits = {k: (t[:a.limit], y[:a.limit]) for k, (t, y) in splits.items()}
    enc = {k: data.encode(tok, *v, max_len=a.max_len) for k, v in splits.items()}

    model = models.build(a.model, a.cache).to(dev)
    teacher = None
    if a.mode != "ce":
        teacher = models.build("teacher", a.cache, teacher_path=a.teacher).to(dev).eval().half()
        for p in teacher.parameters():
            p.requires_grad_(False)
    layer_map = models.LAYER_MAP.get(a.model)
    if a.mode == "kd_hidden" and layer_map is None:
        raise ValueError(f"{a.model} has no hidden-state mapping")

    lr, epochs = DEFAULTS[a.model]
    lr, epochs = a.lr or lr, a.epochs or epochs
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(enc["train"]) / a.batch)
    warm = int(0.1 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(warm, 1), max(0.0, (steps - s) / max(steps - warm, 1))))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    g = torch.Generator().manual_seed(a.seed)
    eval_every = math.ceil(len(enc["train"]) / a.batch / 2)
    best, best_state, hist, step = -1.0, None, [], 0
    t0 = time.time()
    for ep in range(epochs):
        for ids, mask, y, _ in enc["train"].batches(a.batch, shuffle=True, generator=g):
            model.train()
            ids, mask, y = ids.to(dev), mask.to(dev), y.to(dev)
            with torch.autocast("cuda", torch.float16, enabled=dev == "cuda"):
                logits, hs = model(ids, mask)
                tl = th = None
                if teacher is not None:
                    with torch.no_grad():
                        tl, th = teacher(ids, mask)
                loss, parts = distill.loss(a.mode, logits.float(), y, None if tl is None else tl.float(),
                                           None if hs is None else [h.float() for h in hs],
                                           None if th is None else [h.float() for h in th],
                                           layer_map, mask, a.alpha, a.temperature, a.beta)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % eval_every == 0 or step == steps:
                v = scores(predict(model, enc["val"], dev), enc["val"].labels)
                hist.append({"step": step, "epoch": step / (2 * eval_every), **parts, **{f"val_{k}": x for k, x in v.items()}})
                print(f"step {step}/{steps} {parts} val macro-F1 {v['macro_f1']:.4f}", flush=True)
                if v["macro_f1"] > best:
                    best = v["macro_f1"]
                    best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    train_sec = time.time() - t0
    test_logits = predict(model, enc["test"], dev)
    res = {"model": a.model, "mode": a.mode, "seed": a.seed, "params": models.n_params(model),
           "lr": lr, "epochs": epochs, "alpha": a.alpha, "temperature": a.temperature, "beta": a.beta,
           "best_val_macro_f1": best, "test": scores(test_logits, enc["test"].labels),
           "train_seconds": train_sec, "history": hist,
           "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
           "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else None}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    np.save(out / "test_logits.npy", test_logits.numpy())
    if a.save:
        if a.model == "bilstm":
            torch.save(model.state_dict(), out / "model.pt")
        else:
            model.model.save_pretrained(out / "model")
            tok.save_pretrained(out / "model")
    print(json.dumps({k: res[k] for k in ("model", "mode", "seed", "params", "best_val_macro_f1", "test")}), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=sorted(DEFAULTS))
    p.add_argument("--mode", default="ce", choices=["ce", "kd", "kd_hidden"])
    p.add_argument("--teacher", default=None, help="fine-tuned teacher directory (for kd modes)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--alpha", type=float, default=0.7)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--cache", default="hf")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="use only the first N examples of each split (smoke test)")
    p.add_argument("--out", required=True)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
