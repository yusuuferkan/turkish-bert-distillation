"""CPU inference cost of the seed-0 models, before and after dynamic int8 quantisation.

Latency is measured one tweet at a time (as a moderation API would see them), on real test tweets,
with a fixed number of threads. Int8 models are re-scored on the full test split.
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import torch

from tbkd import data, models
from tbkd.metrics import scores
from tbkd.train import predict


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


@torch.no_grad()
def latency_ms(model, enc: data.Encoded, n: int = 300) -> dict:
    model.eval()
    times = []
    for i in range(n + 20):
        j = i % len(enc)
        m = enc.attention_mask[j:j + 1]
        k = int(m.sum())
        t = time.perf_counter()
        model(enc.input_ids[j:j + 1, :k], m[:, :k])
        if i >= 20:  # warm-up
            times.append(1000 * (time.perf_counter() - t))
    return {"p50": float(np.percentile(times, 50)), "p90": float(np.percentile(times, 90))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--cache", default="hf")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results/cpu_bench.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    kd = json.loads((Path(a.runs) / "kd_setting.json").read_text())
    tok = models.tokenizer(a.cache)
    test = data.encode(tok, *data.load_splits(a.cache)["test"])
    picks = {"teacher": f"teacher_s{kd['teacher_seed']}", "distilbert": "distilbert_kd_hidden_s0",
             "bert4": "bert4_kd_hidden_s0", "bilstm": "bilstm_kd_s0"}
    res = {"threads": a.threads, "cpu": _cpu_name(), "models": {}}
    for name, run in picks.items():
        m = load_trained(name, Path(a.runs) / run, a.cache).eval()
        q = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear, torch.nn.LSTM}, dtype=torch.qint8)
        res["models"][name] = {
            "run": run, "params": models.n_params(m),
            "fp32": {"size_mb": size_mb(m), "latency_ms": latency_ms(m, test),
                     "test": scores(predict(m, test, "cpu", amp=False), test.labels)},
            "int8": {"size_mb": size_mb(q), "latency_ms": latency_ms(q, test),
                     "test": scores(predict(q, test, "cpu", amp=False), test.labels)},
        }
        print(name, json.dumps(res["models"][name]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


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
