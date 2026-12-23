"""The whole experiment, in order, one GPU job at a time. Finished runs are skipped, so it can resume.

1. Teacher: BERT-base fine-tuned with 3 seeds; the one with the best validation macro-F1 teaches.
2. KD settings: temperature and alpha chosen on the validation split (bert4 student, logit KD, seed 0).
3. Grid: {distilbert, bert4} x {ce, kd, kd_hidden} and bilstm x {ce, kd}, 3 seeds each.
"""
from __future__ import annotations

import itertools
import json
import subprocess
import sys
from pathlib import Path

RUNS = Path("runs")
PY = sys.executable


def train(name, *args, save=False):
    out = RUNS / name
    if (out / "result.json").exists():
        return json.loads((out / "result.json").read_text())
    cmd = [PY, "-m", "tbkd.train", *map(str, args), "--out", str(out)] + (["--save"] if save else [])
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return json.loads((out / "result.json").read_text())


def main():
    seeds = [0, 1, 2]
    teachers = {s: train(f"teacher_s{s}", "--model", "teacher", "--seed", s, save=True) for s in seeds}
    best_t = max(teachers, key=lambda s: teachers[s]["best_val_macro_f1"])
    tpath = RUNS / f"teacher_s{best_t}" / "model"
    print(f"teacher: seed {best_t}", flush=True)

    sweep = {}
    for t, al in itertools.product([1.0, 2.0, 4.0], [0.5, 0.9]):
        r = train(f"sweep_bert4_kd_T{t:g}_a{al:g}", "--model", "bert4", "--mode", "kd", "--teacher", tpath,
                  "--temperature", t, "--alpha", al, "--seed", 0)
        sweep[(t, al)] = r["best_val_macro_f1"]
    T, alpha = max(sweep, key=sweep.get)
    (RUNS / "kd_setting.json").write_text(json.dumps({"teacher_seed": best_t, "temperature": T, "alpha": alpha,
                                                       "sweep_val_macro_f1": {f"T{k[0]:g}_a{k[1]:g}": v for k, v in sweep.items()}}, indent=1))
    print(f"KD setting: T={T} alpha={alpha}", flush=True)

    grid = [("distilbert", m) for m in ("ce", "kd", "kd_hidden")] + [("bert4", m) for m in ("ce", "kd", "kd_hidden")] \
        + [("bilstm", m) for m in ("ce", "kd")]
    for (model, mode), s in itertools.product(grid, seeds):
        args = ["--model", model, "--mode", mode, "--seed", s]
        if mode != "ce":
            args += ["--teacher", tpath, "--temperature", T, "--alpha", alpha]
        train(f"{model}_{mode}_s{s}", *args, save=s == 0)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
