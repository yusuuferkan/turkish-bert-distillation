"""Summarise runs/ into results/metrics.json, results/table.md and two figures.

Every number is a mean over the three seeds with the sample standard deviation. "Gap closed" is how much of the
distance between the student trained alone (ce) and the teacher a distillation loss recovers, per seed pair.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LABELS = {"teacher": "BERT-base (teacher)", "distilbert": "DistilBERT-tr", "bert4": "BERT, 4 layers",
          "bilstm": "BiLSTM"}
MODES = {"ce": "alone (CE)", "kd": "+ logit KD", "kd_hidden": "+ logit & hidden KD"}


def mean_std(xs):
    xs = np.asarray(xs, float)
    return float(xs.mean()), float(xs.std(ddof=1)) if len(xs) > 1 else 0.0


def collect(runs: Path):
    groups = defaultdict(dict)
    for f in sorted(runs.glob("*/result.json")):
        if f.parent.name.startswith("sweep_"):
            continue
        r = json.loads(f.read_text())
        mode = "ce" if r["model"] == "teacher" else r["mode"]
        groups[(r["model"], mode)][r["seed"]] = r
    return groups


def summarise(groups):
    t = groups[("teacher", "ce")]
    t_f1 = mean_std([r["test"]["macro_f1"] for r in t.values()])
    rows = []
    for (model, mode), by_seed in groups.items():
        f1 = [r["test"]["macro_f1"] for r in by_seed.values()]
        row = {"model": model, "mode": mode, "seeds": sorted(by_seed), "params_m": by_seed[min(by_seed)]["params"] / 1e6,
               "macro_f1": mean_std(f1), "macro_f1_per_seed": f1,
               "f1_off": mean_std([r["test"]["f1_off"] for r in by_seed.values()]),
               "accuracy": mean_std([r["test"]["accuracy"] for r in by_seed.values()]),
               "ece": mean_std([r["test"]["ece"] for r in by_seed.values()]),
               "val_macro_f1": mean_std([r["best_val_macro_f1"] for r in by_seed.values()]),
               "train_minutes": mean_std([r["train_seconds"] / 60 for r in by_seed.values()]),
               "peak_gpu_gib": max((r["peak_gpu_gib"] or 0) for r in by_seed.values())}
        base = groups.get((model, "ce"))
        if mode != "ce" and base:
            common = sorted(set(base) & set(by_seed))
            d = [by_seed[s]["test"]["macro_f1"] - base[s]["test"]["macro_f1"] for s in common]
            gap = [(by_seed[s]["test"]["macro_f1"] - base[s]["test"]["macro_f1"])
                   / (t_f1[0] - base[s]["test"]["macro_f1"]) for s in common]
            row["delta_vs_ce"] = mean_std(d)
            row["delta_vs_ce_per_seed"] = d
            row["gap_closed"] = mean_std(gap)
        rows.append(row)
    order = {m: i for i, m in enumerate(LABELS)}
    rows.sort(key=lambda r: (order[r["model"]], list(MODES).index(r["mode"])))
    return rows


def pm(ms, scale=100, nd=1):
    return f"{ms[0] * scale:.{nd}f} ± {ms[1] * scale:.{nd}f}"


def table(rows, kd):
    out = ["| Model | Training | Params | Macro-F1 (%) | F1 offensive (%) | Δ vs alone (pp) | Gap closed | ECE (%) | Train time |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        mode = "fine-tuned" if r["model"] == "teacher" else MODES[r["mode"]]
        d = pm(r["delta_vs_ce"], nd=2) if "delta_vs_ce" in r else "–"
        g = f"{r['gap_closed'][0] * 100:.0f} %" if "gap_closed" in r else "–"
        out.append(f"| {LABELS[r['model']]} | {mode} | {r['params_m']:.0f} M | {pm(r['macro_f1'])} | {pm(r['f1_off'])} "
                   f"| {d} | {g} | {pm(r['ece'])} | {r['train_minutes'][0]:.1f} min |")
    out.append("")
    out.append(f"KD setting (chosen on validation): T = {kd['temperature']:g}, α = {kd['alpha']:g}. Mean ± std over seeds 0–2.")
    return "\n".join(out)


def cpu_table(bench):
    out = [f"CPU: {bench['cpu']}, {bench['threads']} threads, one tweet at a time, real test tweets.", "",
           "| Model | Precision | Size (MB) | p50 latency (ms) | p90 (ms) | Macro-F1 (%) |",
           "|---|---|---:|---:|---:|---:|"]
    for name, m in bench["models"].items():
        for prec in ("fp32", "int8"):
            v = m[prec]
            out.append(f"| {LABELS[name]} | {prec} | {v['size_mb']:.0f} | {v['latency_ms']['p50']:.1f} "
                       f"| {v['latency_ms']['p90']:.1f} | {v['test']['macro_f1'] * 100:.1f} |")
    return "\n".join(out)


def figures(rows, bench, outdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = {"ce": "#257de0", "kd": "#f47230", "kd_hidden": "#00b894"}
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    outdir.mkdir(parents=True, exist_ok=True)

    # 1. macro-F1 per student and training recipe, with every seed shown
    students = [m for m in ("distilbert", "bert4", "bilstm") if any(r["model"] == m for r in rows)]
    fig, ax = plt.subplots(figsize=(8.2, 3.8), dpi=110)
    teacher = next(r for r in rows if r["model"] == "teacher")
    ax.axhspan((teacher["macro_f1"][0] - teacher["macro_f1"][1]) * 100, (teacher["macro_f1"][0] + teacher["macro_f1"][1]) * 100,
               color=GRID, zorder=0)
    ax.axhline(teacher["macro_f1"][0] * 100, color=INK2, lw=1.2, ls="--", zorder=1)
    ax.text(len(students) - 0.55, teacher["macro_f1"][0] * 100 + 0.3, "teacher (BERT-base)", va="bottom", ha="right",
            color=INK2, fontsize=9)
    w = 0.29
    for i, s in enumerate(students):
        for j, mode in enumerate(MODES):
            r = next((r for r in rows if r["model"] == s and r["mode"] == mode), None)
            if r is None:
                continue
            x = i + (j - 1) * w
            seeds = [100 * v for v in r["macro_f1_per_seed"]]
            ax.plot(x + np.linspace(-0.05, 0.05, len(seeds)), seeds, "o", color=S[mode], alpha=0.45, ms=5, mew=0, zorder=2)
            ax.plot([x - 0.07, x + 0.07], [r["macro_f1"][0] * 100] * 2, color=S[mode], lw=3, zorder=3,
                    label=MODES[mode] if i == 0 else None)
            ax.annotate(f"{r['macro_f1'][0] * 100:.1f}", (x + 0.07, r["macro_f1"][0] * 100), textcoords="offset points",
                        xytext=(3, 0), va="center", fontsize=8.5, color=INK)
    lo = min(min(r["macro_f1_per_seed"]) for r in rows) * 100
    ax.set_ylim(lo - 0.8, teacher["macro_f1"][0] * 100 + 1.2)
    ax.set_xlim(-0.5, len(students) - 0.5)
    ax.set_xticks(range(len(students)), [f"{LABELS[s]}\n{next(r for r in rows if r['model'] == s)['params_m']:.0f} M params"
                                         for s in students])
    ax.set_ylabel("Test macro-F1 (%)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.set_title("OffensEval-TR 2020: what distillation adds to each student (line: mean, dots: 3 seeds)", loc="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(outdir / "students.png")
    plt.close(fig)

    # 2. accuracy vs CPU latency (int8 and fp32)
    if bench:
        fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=110)
        for k, (name, m) in enumerate(bench["models"].items()):
            pts = [(m[p]["latency_ms"]["p50"], m[p]["test"]["macro_f1"] * 100) for p in ("fp32", "int8")]
            ax.annotate("", xy=pts[1], xytext=pts[0], arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
            ax.plot(*pts[0], "o", color="#257de0", ms=8, mec="white", mew=1.5, zorder=3, label="fp32" if k == 0 else None)
            ax.plot(*pts[1], "s", color="#f47230", ms=8, mec="white", mew=1.5, zorder=3, label="dynamic int8" if k == 0 else None)
            ax.annotate(f"{LABELS[name]}\n{m['fp32']['size_mb']:.0f} → {m['int8']['size_mb']:.0f} MB", pts[0],
                        textcoords="offset points", xytext=(9, -7 if name == "distilbert" else 4), fontsize=8.5,
                        va="top" if name == "distilbert" else "bottom" if name == "bert4" else "center", color=INK)
        ax.set_xscale("log")
        ax.set_xlim(1.3, 60)
        from matplotlib.ticker import FuncFormatter, LogLocator
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_minor_locator(LogLocator(subs=()))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("p50 latency per tweet on CPU (ms, log scale)")
        ax.set_ylabel("Test macro-F1 (%)")
        ax.grid(color=GRID, lw=0.8)
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(outdir / "cpu_latency.png")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    kd = json.loads((runs / "kd_setting.json").read_text())
    rows = summarise(collect(runs))
    bench_f = out / "cpu_bench.json"
    bench = json.loads(bench_f.read_text()) if bench_f.exists() else None
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"kd_setting": kd, "rows": rows}, indent=1))
    md = table(rows, kd) + ("\n\n" + cpu_table(bench) if bench else "")
    (out / "table.md").write_text(md + "\n")
    print(md)
    figures(rows, bench, out / "figures")


if __name__ == "__main__":
    main()
