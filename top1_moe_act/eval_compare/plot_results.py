"""Turn sweep.py shards into results.md tables and comparison graphs.

Reads manifest.json + results/worker_*.jsonl (deduplicated by
(model, step, seed-set, seed), error rows excluded), writes:
  results.md                        tables + paired per-seed counts, embeds graphs
  graphs/success_vs_steps.png       success rate vs training steps, Wilson 95% bars
  graphs/progress_vs_steps.png      mean progress vs steps, +-1 SEM bars
  graphs/head_to_head.png           ACT vs MoE bars at matched steps (50k, 100k)
  graphs/seed_heatmap.png           per-seed success matrix (20 checkpoints x 40 seeds)

Works on partial data: every point is annotated with its n.

  .venv-lerobot/bin/python top1_moe_act/eval_compare/plot_results.py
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
RESULTS = HERE / "results"
GRAPHS = HERE / "graphs"
SEED_SETS = ("fixed_0_19", "random20")
SET_LABEL = {"fixed_0_19": "seeds 0-19", "random20": "random 20 seeds"}
ACT_COLOR = "#0072B2"
MOE_COLOR = "#D55E00"


def load_rows() -> dict[tuple, dict]:
    rows = {}
    for shard in sorted(RESULTS.glob("worker_*.jsonl")):
        for line in shard.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in row:
                continue
            key = (row["model"], row["step"], row["seed_set"], row["seed"])
            rows.setdefault(key, row)
    return rows


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    z = 1.96
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


class Data:
    def __init__(self, rows: dict[tuple, dict], manifest: dict):
        self.rows = rows
        self.sets = manifest["seed_sets"]
        self.ckpts = manifest["checkpoints"]  # kind, model, step, path

    def by(self, model: str, step: int, seed_set: str) -> list[dict]:
        seeds = self.sets[seed_set]
        return [self.rows[(model, step, seed_set, s)] for s in seeds if (model, step, seed_set, s) in self.rows]

    def stats(self, model: str, step: int, seed_set: str) -> dict:
        eps = self.by(model, step, seed_set)
        n = len(eps)
        if n == 0:
            return {"n": 0}
        k = sum(e["success"] for e in eps)
        prog = np.array([e["progress"] for e in eps])
        wins = [e["sim_time_s"] for e in eps if e["success"]]
        oracle = [e["oracle_agreement"] for e in eps if e.get("oracle_agreement") is not None]
        return {
            "n": n,
            "k": k,
            "rate": k / n,
            "wilson": wilson(k, n),
            "progress": float(prog.mean()),
            "progress_sem": float(prog.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
            "tts": float(np.mean(wins)) if wins else math.nan,
            "unstable": sum(e["unstable"] for e in eps) / n,
            "tracking_mm": float(np.median([e["tracking_error_m"] for e in eps]) * 1000),
            "oracle": float(np.mean(oracle)) if oracle else math.nan,
        }

    def series(self, kind: str, seed_set: str):
        """(steps, rates, wilson lo/hi, progress, sem) for ACT v5 or combined MoE."""
        steps, rates, lo, hi, prog, sem = [], [], [], [], [], []
        for step in range(10_000, 100_001, 10_000):
            model = "act_v5" if kind == "act" else ("twohandedsortv7" if step <= 50_000 else "twohandedsortv7_final")
            st = self.stats(model, step, seed_set)
            if st["n"] == 0:
                continue
            steps.append(step / 1000)
            rates.append(st["rate"])
            lo.append(st["rate"] - st["wilson"][0])
            hi.append(st["wilson"][1] - st["rate"])
            prog.append(st["progress"])
            sem.append(st["progress_sem"])
        return map(np.array, (steps, rates, lo, hi, prog, sem))


def curves_png(data: Data) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, seed_set in zip(axes, SEED_SETS):
        for kind, color, marker, label in (
            ("act", ACT_COLOR, "o", "ACT v5 (LeRobot)"),
            ("moe", MOE_COLOR, "s", "MoE v7 / v7_final"),
        ):
            steps, rates, lo, hi, _, _ = data.series(kind, seed_set)
            if len(steps) == 0:
                continue
            kw = dict(color=color, marker=marker, ms=5, lw=1.8, label=label, capsize=3)
            if kind == "moe":
                early = steps <= 50
                ax.errorbar(steps[early], rates[early], yerr=[lo[early], hi[early]], **kw)
                if (~early).any():
                    late_kw = dict(kw, ls="--", marker="D")
                    ax.errorbar(steps[~early], rates[~early], yerr=[lo[~early], hi[~early]], **late_kw)
                    both = np.concatenate([steps[early][-1:], steps[~early][:1]])
                    both_r = np.concatenate([rates[early][-1:], rates[~early][:1]])
                    ax.plot(both, both_r, color=color, lw=1.8)
            else:
                ax.errorbar(steps, rates, yerr=[lo, hi], **kw)
        ax.axvline(50, color="grey", ls=":", lw=1)
        ax.annotate("v7_final\ncontinuation", xy=(52, 0.06), fontsize=7.5, color="grey")
        ax.set_title(f"Success rate — {SET_LABEL[seed_set]} (n=20/checkpoint)")
        ax.set_xlabel("training steps (k)")
        ax.set_xlim(5, 105)
        ax.set_xticks(range(10, 101, 10))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5)
    axes[0].set_ylabel("success rate")
    fig.suptitle("Two-handed sort (`sort_to_random`, floating) — ACT v5 vs Top1MoEACT, temporal ensemble 0.01")
    fig.tight_layout()
    GRAPHS.mkdir(parents=True, exist_ok=True)
    fig.savefig(GRAPHS / "success_vs_steps.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, seed_set in zip(axes, SEED_SETS):
        for kind, color, marker, label in (
            ("act", ACT_COLOR, "o", "ACT v5 (LeRobot)"),
            ("moe", MOE_COLOR, "s", "MoE v7 / v7_final"),
        ):
            steps, _, _, _, prog, sem = data.series(kind, seed_set)
            if len(steps) == 0:
                continue
            kw = dict(color=color, marker=marker, ms=5, lw=1.8, label=label, capsize=3)
            if kind == "moe":
                early = steps <= 50
                ax.errorbar(steps[early], prog[early], yerr=sem[early], **kw)
                if (~early).any():
                    ax.errorbar(steps[~early], prog[~early], yerr=sem[~early], **dict(kw, ls="--", marker="D"))
                    both = np.concatenate([steps[early][-1:], steps[~early][:1]])
                    both_p = np.concatenate([prog[early][-1:], prog[~early][:1]])
                    ax.plot(both, both_p, color=color, lw=1.8)
            else:
                ax.errorbar(steps, prog, yerr=sem, **kw)
        ax.axvline(50, color="grey", ls=":", lw=1)
        ax.set_title(f"Mean progress — {SET_LABEL[seed_set]}")
        ax.set_xlabel("training steps (k)")
        ax.set_xlim(5, 105)
        ax.set_xticks(range(10, 101, 10))
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5)
    axes[0].set_ylabel("progress (0-1)")
    fig.suptitle("Mean episode progress (bars = +/-1 SEM over 20 episodes)")
    fig.tight_layout()
    fig.savefig(GRAPHS / "progress_vs_steps.png", dpi=200)
    plt.close(fig)


def head_to_head_png(data: Data) -> None:
    steps = [50_000, 100_000]
    labels = ["ACT v5\nseeds 0-19", "ACT v5\nrandom", "MoE\nseeds 0-19", "MoE\nrandom"]
    colors = [ACT_COLOR, ACT_COLOR, MOE_COLOR, MOE_COLOR]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, step in zip(axes, steps):
        vals, los, his = [], [], []
        for kind, seed_set in (("act", "fixed_0_19"), ("act", "random20"), ("moe", "fixed_0_19"), ("moe", "random20")):
            model = "act_v5" if kind == "act" else ("twohandedsortv7" if step <= 50_000 else "twohandedsortv7_final")
            st = data.stats(model, step, seed_set)
            if st["n"] == 0:
                vals.append(np.nan); los.append(0); his.append(0)
            else:
                vals.append(st["rate"]); los.append(st["rate"] - st["wilson"][0]); his.append(st["wilson"][1] - st["rate"])
        bars = ax.bar(labels, vals, color=colors, alpha=0.85, yerr=[los, his], capsize=4, error_kw={"lw": 1.2})
        for bar, v in zip(bars, vals):
            if not math.isnan(v):
                ax.annotate(f"{v:.0%}", (bar.get_x() + bar.get_width() / 2, v), ha="center", va="bottom", fontsize=10)
        ax.set_title(f"@{step // 1000}k steps")
        ax.set_ylim(0, 1.15)
        ax.grid(alpha=0.3, axis="y")
        ax.tick_params(axis="x", labelsize=8.5)
    axes[0].set_ylabel("success rate (Wilson 95% bars)")
    fig.suptitle("Head-to-head at matched training steps")
    fig.tight_layout()
    fig.savefig(GRAPHS / "head_to_head.png", dpi=200)
    plt.close(fig)


def heatmap_png(data: Data) -> None:
    row_specs = []
    for step in range(10_000, 100_001, 10_000):
        row_specs.append((f"ACT v5 {step // 1000}k", "act_v5", step))
    for step in range(10_000, 100_001, 10_000):
        model = "twohandedsortv7" if step <= 50_000 else "twohandedsortv7_final"
        row_specs.append((f"MoE {step // 1000}k", model, step))
    seeds_all = [(s, "fixed_0_19") for s in data.sets["fixed_0_19"]] + [(s, "random20") for s in data.sets["random20"]]
    mat = np.full((len(row_specs), len(seeds_all)), np.nan)
    for i, (_, model, step) in enumerate(row_specs):
        for j, (seed, seed_set) in enumerate(seeds_all):
            row = data.rows.get((model, step, seed_set, seed))
            if row is not None:
                mat[i, j] = 1.0 if row["success"] else 0.0
    cmap = ListedColormap(["#c0392b", "#27ae60"])
    fig, ax = plt.subplots(figsize=(13, 6.2))
    masked = np.ma.masked_invalid(mat)
    cmap.set_bad(color="#cccccc")
    ax.imshow(masked, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(row_specs)), [r[0] for r in row_specs], fontsize=8.5)
    ax.set_xticks(range(len(seeds_all)), [str(s) for s, _ in seeds_all], fontsize=7, rotation=90)
    ax.axhline(9.5, color="black", lw=1.5)
    ax.axvline(19.5, color="black", lw=1.5)
    ax.axhline(4.5, color="grey", lw=1)
    ax.axhline(14.5, color="grey", lw=1)
    ax.annotate("seeds 0-19", xy=(9.5, -1.1), ha="center", fontsize=9)
    ax.annotate("random 20 seeds", xy=(29.5, -1.1), ha="center", fontsize=9)
    ax.set_title("Per-seed success (green=success, red=fail, grey=not run yet)")
    fig.tight_layout()
    fig.savefig(GRAPHS / "seed_heatmap.png", dpi=200)
    plt.close(fig)


def fmt(st: dict) -> dict[str, str]:
    if st["n"] == 0:
        return {"succ": "—", "prog": "—", "tts": "—", "unst": "—", "track": "—", "oracle": "—"}
    tts = f"{st['tts']:.1f}" if not math.isnan(st["tts"]) else "—"
    return {
        "succ": f"{st['k']}/{st['n']} ({st['rate']:.0%})",
        "prog": f"{st['progress']:.2f}",
        "tts": tts,
        "unst": f"{st['unstable']:.0%}",
        "track": f"{st['tracking_mm']:.1f}",
        "oracle": "—" if math.isnan(st["oracle"]) else f"{st['oracle']:.2f}",
    }


def table(data: Data, model: str, steps) -> list[str]:
    lines = [
        "| step | seed set | success | progress | time-to-success (s) | unstable | tracking (mm) | oracle agr. (MoE) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for step in steps:
        for seed_set in SEED_SETS:
            f = fmt(data.stats(model, step, seed_set))
            lines.append(
                f"| {step // 1000}k | {SET_LABEL[seed_set]} | {f['succ']} | {f['prog']} | {f['tts']} | {f['unst']} | {f['track']} | {f['oracle']} |"
            )
    return lines


def findings(data: Data) -> list[str]:
    def combined(model: str, step: int) -> int:
        return sum(data.stats(model, step, s).get("k", 0) for s in SEED_SETS)

    def best(kind: str):
        scored = []
        for step in range(10_000, 100_001, 10_000):
            model = "act_v5" if kind == "act" else ("twohandedsortv7" if step <= 50_000 else "twohandedsortv7_final")
            scored.append((combined(model, step), step))
        top = max(k for k, _ in scored)
        return top, [s // 1000 for k, s in scored if k == top]

    act_top, act_steps = best("act")
    moe_top, moe_steps = best("moe")
    return [
        "## Key findings (auto-generated)",
        "",
        f"- Best ACT v5 checkpoint: {act_top}/40 successes across both seed sets at "
        f"{', '.join(str(s) + 'k' for s in act_steps)} steps.",
        f"- Best MoE checkpoint: {moe_top}/40 successes across both seed sets at "
        f"{', '.join(str(s) + 'k' for s in moe_steps)} steps.",
        f"- MoE at matched budget: {combined('twohandedsortv7', 50_000)}/40 at 50k vs "
        f"{combined('twohandedsortv7_final', 100_000)}/40 at 100k (v7_final continuation).",
        f"- ACT at matched budget: {combined('act_v5', 50_000)}/40 at 50k vs "
        f"{combined('act_v5', 100_000)}/40 at 100k.",
        "",
    ]


def write_md(data: Data, manifest: dict) -> None:
    total_eps = len(data.rows)
    lines = [
        "# Checkpoint comparison: ACT v5 vs Top1MoEACT (two-handed sort)",
        "",
        f"Generated {__import__('datetime').datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')} "
        f"from {total_eps} completed episodes (800 planned: 20 checkpoints x 2 seed sets x 20 episodes).",
        "",
        "## Protocol (identical for every checkpoint)",
        "",
        "- Task `sort_to_random`, floating grippers (no UR5), both hands",
        "- Time limit 45s sim, 30 fps, temporal ensemble coeff 0.01 (both families)",
        "- MoE: router switch-after 5, flush on expert switch",
        "- Seed sets, identical for every checkpoint (paired comparisons):",
        f"  - `fixed_0_19`: {data.sets['fixed_0_19']}",
        f"  - `random20`: {data.sets['random20']} "
        f"(sampled from [1000, 100000) with `default_rng({manifest['random_seed_rng_seed']})`)",
        "",
        "Checkpoints: ACT v5 "
        "`/home/student/portable-train/outputs/train/act/twohandedsortv5/checkpoints/<step>/pretrained_model` "
        "(10k-100k); MoE `twohandedsortv7` (10k-50k) continued as `twohandedsortv7_final` (60k-100k; "
        "continuation changed router-state-dropout 0 -> 0.5 and state-noise 0 -> 0.1).",
        "",
        *findings(data),
        "## Graphs",
        "",
        "![Success vs steps](graphs/success_vs_steps.png)",
        "",
        "![Progress vs steps](graphs/progress_vs_steps.png)",
        "",
        "![Head-to-head](graphs/head_to_head.png)",
        "",
        "![Per-seed heatmap](graphs/seed_heatmap.png)",
        "",
        "## ACT v5 (LeRobot ACT, ResNet-18)",
        "",
        *table(data, "act_v5", range(10_000, 100_001, 10_000)),
        "",
        "## Top1MoEACT v7 (10k-50k)",
        "",
        *table(data, "twohandedsortv7", range(10_000, 50_001, 10_000)),
        "",
        "## Top1MoEACT v7_final (60k-100k, continuation of v7)",
        "",
        *table(data, "twohandedsortv7_final", range(60_000, 100_001, 10_000)),
        "",
        "## Paired per-seed outcomes at matched steps",
        "",
        "Counts over seeds where both policies ran: both succeed / ACT only / MoE only / both fail.",
        "",
        "| step | seed set | both ok | ACT only | MoE only | both fail |",
        "|---|---|---|---|---|---|",
    ]
    for step in range(10_000, 100_001, 10_000):
        moe_model = "twohandedsortv7" if step <= 50_000 else "twohandedsortv7_final"
        for seed_set in SEED_SETS:
            both = act_only = moe_only = neither = 0
            for seed in data.sets[seed_set]:
                a = data.rows.get(("act_v5", step, seed_set, seed))
                m = data.rows.get((moe_model, step, seed_set, seed))
                if a is None or m is None:
                    continue
                if a["success"] and m["success"]:
                    both += 1
                elif a["success"]:
                    act_only += 1
                elif m["success"]:
                    moe_only += 1
                else:
                    neither += 1
            if both + act_only + moe_only + neither == 0:
                continue
            lines.append(f"| {step // 1000}k | {SET_LABEL[seed_set]} | {both} | {act_only} | {moe_only} | {neither} |")
    lines += [
        "",
        "## Appendix: per-seed success",
        "",
        "`.` = success, `x` = fail, `-` = not run yet. Columns are the seed set's seeds in order.",
        "",
    ]
    for seed_set in SEED_SETS:
        lines.append(f"### {SET_LABEL[seed_set]}: {data.sets[seed_set]}")
        lines.append("")
        header = "| checkpoint | " + " | ".join(str(s) for s in data.sets[seed_set]) + " |"
        lines.append(header)
        lines.append("|---|" + "---|" * len(data.sets[seed_set]))
        for step in range(10_000, 100_001, 10_000):
            for model, label in (("act_v5", f"ACT {step // 1000}k"),):
                cells = []
                for seed in data.sets[seed_set]:
                    row = data.rows.get((model, step, seed_set, seed))
                    cells.append("-" if row is None else ("." if row["success"] else "x"))
                lines.append(f"| {label} | " + " | ".join(cells) + " |")
        for step in range(10_000, 100_001, 10_000):
            model = "twohandedsortv7" if step <= 50_000 else "twohandedsortv7_final"
            cells = []
            for seed in data.sets[seed_set]:
                row = data.rows.get((model, step, seed_set, seed))
                cells.append("-" if row is None else ("." if row["success"] else "x"))
            lines.append(f"| MoE {step // 1000}k | " + " | ".join(cells) + " |")
        lines.append("")
    (HERE / "results.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    manifest = json.loads((HERE / "manifest.json").read_text())
    data = Data(load_rows(), manifest)
    GRAPHS.mkdir(parents=True, exist_ok=True)
    curves_png(data)
    head_to_head_png(data)
    heatmap_png(data)
    write_md(data, manifest)
    print(f"episodes: {len(data.rows)}  ->  {HERE / 'results.md'} and {GRAPHS}")


if __name__ == "__main__":
    main()
