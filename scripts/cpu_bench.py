"""CPU inference cost of the seed-0 models, before and after dynamic int8 quantisation.

Latency: one tweet at a time (as a moderation API would see them), on real test tweets. The models take turns on
every tweet, so background load on the machine hits all of them alike. On a hybrid CPU, pin the script to the
fast cores (e.g. taskset -c 0,2,4,6), or the numbers mostly show which core type a run landed on.

Accuracy: the full test split, also one tweet at a time. Dynamic quantisation picks its activation range per
forward pass, so an int8 score measured on large batches is not the score a one-by-one service would get.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from tbkd import data, models
from tbkd.metrics import scores


def load_trained(name: str, run_dir: Path, cache: str):
    if name == "bilstm":
        m = models.build("bilstm", cache)
        m.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True))
        return m
    from transformers import AutoModelForSequenceClassification as Auto

    return models.HFClassifier(Auto.from_pretrained(run_dir / "model"))


def size_mb(model) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 2 ** 20


def quantise(model):
    return torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear, torch.nn.LSTM}, dtype=torch.qint8)


def one(enc: data.Encoded, j: int):
    m = enc.attention_mask[j:j + 1]
    k = int(m.sum())
    return enc.input_ids[j:j + 1, :k], m[:, :k]


@torch.no_grad()
def latencies(nets: dict, enc: data.Encoded, n: int, warmup: int = 20) -> dict:
    times = {k: [] for k in nets}
    for i in range(n + warmup):
        x = one(enc, i % len(enc))
        for k, net in nets.items():
            t = time.perf_counter()
            net(*x)
            if i >= warmup:
                times[k].append(1000 * (time.perf_counter() - t))
    return {k: {"p50": float(np.percentile(v, 50)), "p90": float(np.percentile(v, 90))} for k, v in times.items()}


def score_job(name, run_dir, cache, prec, threads, cores):
    if cores:
        os.sched_setaffinity(0, cores)
    torch.set_num_threads(threads)
    test = data.encode(models.tokenizer(cache), *data.load_splits(cache)["test"])
    net = load_trained(name, Path(run_dir), cache).eval()
    net = quantise(net) if prec == "int8" else net
    with torch.no_grad():
        logits = torch.cat([net(*one(test, j))[0] for j in range(len(test))])
    return scores(logits, test.labels)


def pick_modes(runs: Path) -> dict:
    """For each student, the recipe with the best mean validation macro-F1 (never the test score)."""
    out = {}
    for name in ("distilbert", "bert4", "bilstm"):
        val = {}
        for mode in ("ce", "kd", "kd_hidden"):
            f = [json.loads(p.read_text())["best_val_macro_f1"] for p in runs.glob(f"{name}_{mode}_s*/result.json")]
            if f:
                val[mode] = np.mean(f)
        out[name] = max(val, key=val.get)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--cache", default="hf")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, default=500, help="tweets in the latency test")
    ap.add_argument("--workers", type=int, default=6, help="parallel processes for scoring, after the latency test")
    ap.add_argument("--out", default="results/cpu_bench.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    runs = Path(a.runs)
    kd = json.loads((runs / "kd_setting.json").read_text())
    test = data.encode(models.tokenizer(a.cache), *data.load_splits(a.cache)["test"])
    picks = {"teacher": f"teacher_s{kd['teacher_seed']}", **{m: f"{m}_{mode}_s0" for m, mode in pick_modes(runs).items()}}
    nets, res = {}, {"threads": a.threads, "cpu": _cpu_name(), "latency_tweets": a.n, "models": {}}
    for name, run in picks.items():
        nets[name, "fp32"] = load_trained(name, runs / run, a.cache).eval()
        nets[name, "int8"] = quantise(nets[name, "fp32"])
        res["models"][name] = {"run": run, "params": models.n_params(nets[name, "fp32"])}
    lat = latencies(nets, test, a.n)
    print(json.dumps({" ".join(k): v for k, v in lat.items()}, indent=1), flush=True)

    # int8 accuracy of every student recipe at seed 0, to see whether a drop belongs to one checkpoint
    extra = [(m, f"{m}_{mode}_s0") for m in ("distilbert", "bert4") for mode in ("ce", "kd", "kd_hidden")]
    jobs = [(n, r, p) for n, r in picks.items() for p in ("fp32", "int8")]
    jobs += [(n, r, "int8") for n, r in extra if (n, r, "int8") not in jobs]
    cores = set(range(os.cpu_count())) if hasattr(os, "sched_setaffinity") else None
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        fut = {(r, p): ex.submit(score_job, n, str(runs / r), a.cache, p, a.threads, cores) for n, r, p in jobs}
        done = {k: f.result() for k, f in fut.items()}
    for name, run in picks.items():
        for p in ("fp32", "int8"):
            res["models"][name][p] = {"size_mb": size_mb(nets[name, p]), "latency_ms": lat[name, p], "test": done[run, p]}
    res["int8_by_recipe"] = {r: {"fp32": json.loads((runs / r / "result.json").read_text())["test"], "int8": done[r, "int8"]}
                             for _, r in extra}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("BENCH_OK", flush=True)


def _cpu_name() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor()


if __name__ == "__main__":
    main()
