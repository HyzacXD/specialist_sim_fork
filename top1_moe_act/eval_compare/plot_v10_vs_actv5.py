"""Standard MoE vs ACT v5 comparison graphs: full v10_v1cos curve vs ACT v5 curve.

ACT v5 (10k-100k) rows come from sweep.py shards in results/; MoE
twohandedsortv10_v1cos rows (10k-100k, @90k under id moe_v10_v1cos_90k) come
from results_overall/ (overall_sweep.py curve_only entries). Same seed sets
and protocol as sweep.py (temporal ensemble 0.01; MoE switch-after 5).

Writes graphs_v10_vs_actv5/{success_vs_steps_v10,progress_vs_steps_v10,
head_to_head_v10,seed_heatmap_v10}.png. Works on partial data.

  .venv-lerobot/bin/python top1_moe_act/eval_compare/plot_v10_vs_actv5.py
"""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

HERE = Path(__file__).resolve().parent
GRAPHS = HERE / "graphs_v10_vs_actv5"
SEED_SETS = ("fixed_0_19", "random20")
SET_LABEL = {"fixed_0_19": "seeds 0-19", "random20": "random 20 seeds"}
ACT_COLOR = "#0072B2"
MOE_COLOR = "#D55E00"
STEPS_K = list(range(10, 101, 10))


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    z = 1.96
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def act_entry(step_k: int) -> str:
    return f"act_v5_{step_k * 1000}"


def moe_entry(step_k: int) -> str:
    return "moe_v10_v1cos_90k" if step_k == 90 else f"moe_v10_v1cos_{step_k}k"


def load() -> dict:
    manifest = json.loads((HERE / "overall_manifest.json").read_text())
    data: dict[tuple, dict] = {}
    for shard in sorted((HERE / "results").glob("worker_*.jsonl")):
        for line in shard.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "error" in row:
                continue
            if row["model"] == "act_v5" and row["step"] <= 100000:
                data.setdefault((act_entry(row["step"] // 1000), row["seed_set"], row["seed"]), row)
    for shard in sorted((HERE / "results_overall").glob("worker_*.jsonl")):
        for line in shard.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "error" in row or not row["model"].startswith("moe_v10_v1cos"):
                continue
            data.setdefault((row["model"], row["seed_set"], row["seed"]), row)
    return {"rows": data, "sets": manifest["seed_sets"]}


def stats(data: dict, entry: str, seed_set: str) -> dict:
    eps = [r for (m, s, _), r in data["rows"].items() if m == entry and s == seed_set]
    n = len(eps)
    if n == 0:
        return {"n": 0, "k": 0}
    k = sum(e["success"] for e in eps)
    prog = np.array([e["progress"] for e in eps])
    return {
        "n": n, "k": k, "rate": k / n, "wilson": wilson(k, n),
        "progress": float(prog.mean()),
        "progress_sem": float(prog.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
    }


def series(data: dict, entry_fn, field: str, seed_set: str):
    steps, vals, lo, hi = [], [], [], []
    for step_k in STEPS_K:
        st = stats(data, entry_fn(step_k), seed_set)
        if st["n"] == 0:
            continue
        steps.append(step_k)
        vals.append(st[field])
        if field == "rate":
            lo.append(st["rate"] - st["wilson"][0]); hi.append(st["wilson"][1] - st["rate"])
        else:
            lo.append(st["progress_sem"]); hi.append(st["progress_sem"])
    return np.array(steps), np.array(vals), np.array(lo), np.array(hi)


def curve_graphs(data: dict) -> None:
    for field, fname, ylabel, title in (
        ("rate", "success_vs_steps_v10.png", "success rate", "Success vs training steps"),
        ("progress", "progress_vs_steps_v10.png", "mean progress", "Mean progress vs training steps"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, seed_set in zip(axes, SEED_SETS):
            for entry_fn, color, marker, label in (
                (act_entry, ACT_COLOR, "o", "ACT v5 (LeRobot)"),
                (moe_entry, MOE_COLOR, "s", "MoE v10_v1cos"),
            ):
                steps, vals, lo, hi = series(data, entry_fn, field, seed_set)
                if len(steps):
                    ax.errorbar(steps, vals, yerr=[lo, hi], color=color, marker=marker, ms=5, lw=1.8,
                                capsize=3, label=label)
            ax.axvline(90, color="grey", ls=":", lw=1)
            ax.text(90.7, 0.05, "selected @90k", rotation=90, fontsize=8, color="grey", va="bottom")
            ax.set_title(f"{SET_LABEL[seed_set]} (n=20/checkpoint)")
            ax.set_xlabel("training steps (k)")
            ax.set_xlim(5, 105)
            ax.set_xticks(range(10, 101, 10))
            ax.grid(alpha=0.3)
            ax.legend(fontsize=9)
        axes[0].set_ylabel(ylabel)
        if field == "progress":
            for ax in axes:
                ax.set_ylim(-0.05, 1.08)
        fig.suptitle(f"{title} — ACT v5 vs MoE v10_v1cos (temporal ensemble 0.01; MoE switch-after 5)")
        fig.tight_layout()
        GRAPHS.mkdir(parents=True, exist_ok=True)
        fig.savefig(GRAPHS / fname, dpi=200)
        plt.close(fig)


def head_to_head(data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), sharey=True)
    for ax, step_k in zip(axes, (50, 90, 100)):
        labels, vals, los, his, colors = [], [], [], [], []
        for prefix, entry_fn, color in (("ACT", act_entry, ACT_COLOR), ("MoE v10", moe_entry, MOE_COLOR)):
            for seed_set, alpha in (("fixed_0_19", 1.0), ("random20", 0.55)):
                st = stats(data, entry_fn(step_k), seed_set)
                labels.append(f"{prefix}\n{SET_LABEL[seed_set].split()[0]}")
                vals.append(st["rate"] if st["n"] else 0)
                los.append(st["rate"] - st["wilson"][0] if st["n"] else 0)
                his.append(st["wilson"][1] - st["rate"] if st["n"] else 0)
                colors.append((color, alpha))
        bars = ax.bar(labels, vals, color=[c for c, _ in colors],
                      yerr=[los, his], capsize=4, error_kw={"lw": 1.2})
        for bar, (_, alpha) in zip(bars, colors):
            bar.set_alpha(alpha)
        for bar, v in zip(bars, vals):
            ax.annotate(f"{v:.0%}", (bar.get_x() + bar.get_width() / 2, v), ha="center", va="bottom", fontsize=10)
        ax.set_title(f"@{step_k}k steps (matched)")
        ax.set_ylim(0, 1.18)
        ax.grid(alpha=0.3, axis="y")
        ax.tick_params(axis="x", labelsize=8.5)
    axes[0].set_ylabel("success rate (Wilson 95% bars)")
    fig.suptitle("Standard head-to-head at matched steps: ACT v5 vs MoE v10_v1cos (solid = seeds 0-19, faded = random 20)")
    fig.tight_layout()
    fig.savefig(GRAPHS / "head_to_head_v10.png", dpi=200)
    plt.close(fig)


def heatmap(data: dict) -> None:
    row_ids = [(f"ACT v5 {s}k", act_entry(s)) for s in STEPS_K] + \
              [(f"MoE v10 {s}k", moe_entry(s)) for s in STEPS_K]
    seeds_all = [(s, "fixed_0_19") for s in data["sets"]["fixed_0_19"]] + \
                [(s, "random20") for s in data["sets"]["random20"]]
    mat = np.full((len(row_ids), len(seeds_all)), np.nan)
    for i, (_, entry) in enumerate(row_ids):
        for j, (seed, seed_set) in enumerate(seeds_all):
            row = data["rows"].get((entry, seed_set, seed))
            if row is not None:
                mat[i, j] = 1.0 if row["success"] else 0.0
    cmap = ListedColormap(["#c0392b", "#27ae60"])
    cmap.set_bad(color="#cccccc")
    fig, ax = plt.subplots(figsize=(13, 6.0))
    ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(row_ids)), [r[0] for r in row_ids], fontsize=9.5)
    ax.set_xticks(range(len(seeds_all)), [str(s) for s, _ in seeds_all], fontsize=7, rotation=90)
    ax.axvline(19.5, color="black", lw=1.5)
    ax.axhline(9.5, color="black", lw=1.5)
    ax.annotate("seeds 0-19", xy=(9.5, -1.2), ha="center", fontsize=9)
    ax.annotate("random 20 seeds", xy=(29.5, -1.2), ha="center", fontsize=9)
    ax.set_title("Per-seed success: ACT v5 curve vs MoE v10_v1cos curve (green=success, red=fail, grey=not run)")
    fig.tight_layout()
    fig.savefig(GRAPHS / "seed_heatmap_v10.png", dpi=200)
    plt.close(fig)


def main() -> None:
    data = load()
    curve_graphs(data)
    head_to_head(data)
    heatmap(data)
    print("step  ACT fixed/random  MoE fixed/random  (combined ACT vs MoE)")
    for step_k in STEPS_K:
        a = sum(stats(data, act_entry(step_k), s)["k"] for s in SEED_SETS)
        m = sum(stats(data, moe_entry(step_k), s)["k"] for s in SEED_SETS)
        af = stats(data, act_entry(step_k), "fixed_0_19")["k"]
        ar = stats(data, act_entry(step_k), "random20")["k"]
        mf = stats(data, moe_entry(step_k), "fixed_0_19")["k"]
        mr = stats(data, moe_entry(step_k), "random20")["k"]
        print(f"{step_k:>4}k  ACT {af:>2}/{ar:<2}  MoE {mf:>2}/{mr:<2}  ({a}/40 vs {m}/40)")
    print(f"-> {GRAPHS}")


if __name__ == "__main__":
    main()
