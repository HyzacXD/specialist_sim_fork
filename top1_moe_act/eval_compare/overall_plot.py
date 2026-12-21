"""Overall comparison: every two-handed-sort final checkpoint vs the sweep references.

New-episode rows come from results_overall/ (overall_sweep.py, final checkpoint
per model, 20x seeds 0-19 + 20x the sweep's random seeds). Reference rows
(ACT v5@100k, MoE v7@40k) and the already-swept MoE finals (v7@50k,
v7_final@100k) come from results/ (sweep.py) — same protocol and seed sets.

  ACT v2/v2_contd/v3: native 50-action chunks (best-known stepping, per user).
  Everything else: temporal ensemble 0.01 (MoE switch-after 5).
  MoE v10_v1cos is included at its selected 90k checkpoint (per user: best
  performer); its 100k final is ignored. Excluded: SmolVLA, MoE v6, v2_overview.

Writes overall.md + graphs_overall/{ranked_bars,lineage,seed_heatmap_overall}.png.
Works on partial data.

  .venv-lerobot/bin/python top1_moe_act/eval_compare/overall_plot.py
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
GRAPHS = HERE / "graphs_overall"
SEED_SETS = ("fixed_0_19", "random20")
SET_LABEL = {"fixed_0_19": "seeds 0-19", "random20": "random 20"}
ACT_COLOR = "#0072B2"
MOE_COLOR = "#D55E00"


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    z = 1.96
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def load_rows(manifest: dict) -> dict[tuple, dict]:
    """Unified rows keyed (entry_id, seed_set, seed). References mapped from sweep.py shards."""
    wanted = {m["id"] for m in manifest["models"]}
    rows: dict[tuple, dict] = {}
    for shard in sorted((HERE / "results_overall").glob("worker_*.jsonl")):
        for line in shard.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in row or row["model"] not in wanted:
                continue
            rows.setdefault((row["model"], row["seed_set"], row["seed"]), row)
    ref_map = {
        ("act_v5", 100000): "act_v5_100k",
        ("twohandedsortv7", 40000): "moe_v7_40k",
        ("twohandedsortv7", 50000): "moe_v7_50k",
        ("twohandedsortv7_final", 100000): "moe_v7final_100k",
    }
    for shard in sorted((HERE / "results").glob("worker_*.jsonl")):
        for line in shard.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            entry = ref_map.get((row["model"], row["step"]))
            if entry is None or "error" in row:
                continue
            rows.setdefault((entry, row["seed_set"], row["seed"]), row)
    return rows


def entries(manifest: dict, rows: dict) -> list[dict]:
    out = []
    for m in manifest["models"]:
        if m.get("curve_only"):
            continue  # full-curve checkpoints live in graphs_v10_vs_actv5, not the ranked overall table
        tag = "native50" if m.get("native_steps") else "ensemble0.01"
        out.append({**m, "protocol_tag": tag, "reference": False})
    refs = {
        "act_v5_100k": ("ACT twohandedsortv5 @100k", "act", 100000, "ensemble0.01"),
        "moe_v7_40k": ("MoE twohandedsortv7 @40k", "moe", 40000, "ensemble0.01"),
        "moe_v7_50k": ("MoE twohandedsortv7 @50k (final)", "moe", 50000, "ensemble0.01"),
        "moe_v7final_100k": ("MoE twohandedsortv7_final @100k (final)", "moe", 100000, "ensemble0.01"),
    }
    for ref in manifest["references_from_sweep_py"]:
        label, kind, step, tag = refs[ref["id"]]
        is_ref = ref["id"] in ("act_v5_100k", "moe_v7_40k")
        out.append({"id": ref["id"], "label": label, "kind": kind, "step": step,
                    "dataset": "twohandedsortv5" if kind == "act" else "twohandedsortv7",
                    "path": "(from sweep.py results/)", "note": "reference" if is_ref else "already swept",
                    "protocol_tag": tag, "reference": is_ref})
    return out


class Data:
    def __init__(self, rows: dict, manifest: dict):
        self.rows = rows
        self.sets = manifest["seed_sets"]
        self.entries = entries(manifest, rows)

    def stats(self, entry_id: str, seed_set: str) -> dict:
        eps = [r for (m, s, _), r in self.rows.items() if m == entry_id and s == seed_set]
        n = len(eps)
        if n == 0:
            return {"n": 0, "k": 0}
        k = sum(e["success"] for e in eps)
        prog = np.array([e["progress"] for e in eps])
        wins = [e["sim_time_s"] for e in eps if e["success"]]
        oracle = [e["oracle_agreement"] for e in eps if e.get("oracle_agreement") is not None]
        return {
            "n": n, "k": k, "rate": k / n, "wilson": wilson(k, n),
            "progress": float(prog.mean()),
            "tts": float(np.mean(wins)) if wins else math.nan,
            "unstable": sum(e["unstable"] for e in eps) / n,
            "oracle": float(np.mean(oracle)) if oracle else math.nan,
        }

    def combined(self, entry_id: str) -> tuple[int, int]:
        k = sum(self.stats(entry_id, s)["k"] for s in SEED_SETS)
        n = sum(self.stats(entry_id, s)["n"] for s in SEED_SETS)
        return k, n

    def ranked(self) -> list[dict]:
        scored = []
        for e in self.entries:
            k, n = self.combined(e["id"])
            scored.append((k / n if n else -1, e))
        return [e for _, e in sorted(scored, key=lambda t: -t[0])]


def ranked_png(data: Data) -> None:
    ranked = data.ranked()
    labels = [e["label"] + (" ★" if e["reference"] else "") for e in ranked]
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    y = np.arange(len(ranked))[::-1]
    h = 0.38
    for offset, seed_set, alpha in ((-h / 2, "fixed_0_19", 1.0), (h / 2, "random20", 0.65)):
        rates, los, his = [], [], []
        for e in ranked:
            st = data.stats(e["id"], seed_set)
            if st["n"] == 0:
                rates.append(0); los.append(0); his.append(0)
            else:
                rates.append(st["rate"]); los.append(st["rate"] - st["wilson"][0]); his.append(st["wilson"][1] - st["rate"])
        colors = [ACT_COLOR if e["kind"] == "act" else MOE_COLOR for e in ranked]
        ax.barh(y + offset, rates, height=h, color=colors, alpha=alpha, yerr=[los, his], capsize=3,
                error_kw={"lw": 0.9}, label="seeds 0-19" if offset < 0 else "random 20")
    for yi, e in zip(y, ranked):
        k, n = data.combined(e["id"])
        ax.annotate(f"{k}/{n}", (1.02, yi), va="center", fontsize=9)
    ax.set_yticks(y, labels, fontsize=9.5)
    ax.set_xlim(0, 1.22)
    ax.set_xticks(np.arange(0, 1.01, 0.2), ["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.grid(alpha=0.3, axis="x")
    ax.legend(fontsize=9, loc="lower right")
    ax.set_title("All two-handed-sort finals vs references (★ = reference), sorted by combined success\n"
                 "Wilson 95% bars; numbers at right = combined successes/episodes")
    fig.tight_layout()
    GRAPHS.mkdir(parents=True, exist_ok=True)
    fig.savefig(GRAPHS / "ranked_bars.png", dpi=200)
    plt.close(fig)


def lineage_png(data: Data) -> None:
    order = {
        "act": ["act_v2", "act_v2_contd", "act_v3", "act_v4", "act_v5_100k", "act_v5_200k"],
        "moe": ["moe_v7_40k", "moe_v7_50k", "moe_v7final_100k", "moe_v7_unfrozen", "moe_v8", "moe_v9", "moe_v9_long", "moe_v10_v1cos_90k"],
    }
    by_id = {e["id"]: e for e in data.entries}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, kind in zip(axes, ("act", "moe")):
        ids = [i for i in order[kind] if i in by_id]
        short = {
            "act_v2": "v2\n20k", "act_v2_contd": "v2_contd\n20k", "act_v3": "v3\n20k", "act_v4": "v4\n30k",
            "act_v5_100k": "v5 @100k★\n100k", "act_v5_200k": "v5 final\n200k",
            "moe_v7_40k": "v7 @40k★\n40k", "moe_v7_50k": "v7 final\n50k", "moe_v7final_100k": "v7_final\n100k",
            "moe_v7_unfrozen": "unfrozen\n200k", "moe_v8": "v8\n200k", "moe_v9": "v9\n180k", "moe_v9_long": "v9_long\n240k",
            "moe_v10_v1cos_90k": "v10_v1cos\n90k",
        }
        xlabels = [short.get(i, by_id[i]["label"]) for i in ids]
        x = np.arange(len(ids))
        for seed_set, marker, ls in (("fixed_0_19", "o", "-"), ("random20", "s", "--")):
            rates, los, his = [], [], []
            for i in ids:
                st = data.stats(i, seed_set)
                if st["n"] == 0:
                    rates.append(np.nan); los.append(0); his.append(0)
                else:
                    rates.append(st["rate"]); los.append(st["rate"] - st["wilson"][0]); his.append(st["wilson"][1] - st["rate"])
            ax.errorbar(x, rates, yerr=[los, his], marker=marker, ls=ls, capsize=3, lw=1.6,
                        label=SET_LABEL[seed_set],
                        color=ACT_COLOR if kind == "act" else MOE_COLOR)
        for xi, i in zip(x, ids):
            if by_id[i].get("reference"):
                ax.axvspan(xi - 0.4, xi + 0.4, color="grey", alpha=0.15)
        ax.set_xticks(x, xlabels, fontsize=8)
        ax.set_title(f"{'ACT lineage' if kind == 'act' else 'MoE lineage (branching, order shown)'}")
        ax.set_ylim(-0.03, 1.08)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5)
    axes[0].set_ylabel("success rate")
    fig.suptitle("Success by checkpoint within each family (grey band = reference checkpoint)")
    fig.tight_layout()
    fig.savefig(GRAPHS / "lineage.png", dpi=200)
    plt.close(fig)


def lineage_act_png(data: Data) -> None:
    """ACT-only lineage panel (same data/styles as lineage.png's left panel)."""
    short = {
        "act_v2": "v2\n20k", "act_v2_contd": "v2_contd\n20k", "act_v3": "v3\n20k", "act_v4": "v4\n30k",
        "act_v5_100k": "v5 @100k★\n100k", "act_v5_200k": "v5 final\n200k",
    }
    ids = [i for i in ("act_v2", "act_v2_contd", "act_v3", "act_v4", "act_v5_100k", "act_v5_200k")
           if any(e["id"] == i for e in data.entries)]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(ids))
    for seed_set, marker, ls in (("fixed_0_19", "o", "-"), ("random20", "s", "--")):
        rates, los, his = [], [], []
        for i in ids:
            st = data.stats(i, seed_set)
            if st["n"] == 0:
                rates.append(np.nan); los.append(0); his.append(0)
            else:
                rates.append(st["rate"]); los.append(st["rate"] - st["wilson"][0]); his.append(st["wilson"][1] - st["rate"])
        ax.errorbar(x, rates, yerr=[los, his], marker=marker, ls=ls, capsize=3, lw=1.8,
                    label=SET_LABEL[seed_set], color=ACT_COLOR)
    for xi, i in zip(x, ids):
        if i == "act_v5_100k":
            ax.axvspan(xi - 0.4, xi + 0.4, color="grey", alpha=0.15)
    ax.set_xticks(x, [short[i] for i in ids], fontsize=9.5)
    ax.set_ylabel("success rate")
    ax.set_ylim(-0.03, 1.08)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9.5)
    ax.set_title("ACT lineage — success by checkpoint (grey band = @100k reference)\n"
                 "v2-v3 native 50-action chunks; v4/v5 temporal ensemble 0.01")
    fig.tight_layout()
    GRAPHS.mkdir(parents=True, exist_ok=True)
    fig.savefig(GRAPHS / "lineage_act.png", dpi=200)
    plt.close(fig)


def heatmap_png(data: Data) -> None:
    ranked = data.ranked()
    seeds_all = [(s, "fixed_0_19") for s in data.sets["fixed_0_19"]] + [(s, "random20") for s in data.sets["random20"]]
    mat = np.full((len(ranked), len(seeds_all)), np.nan)
    for i, e in enumerate(ranked):
        for j, (seed, seed_set) in enumerate(seeds_all):
            row = data.rows.get((e["id"], seed_set, seed))
            if row is not None:
                mat[i, j] = 1.0 if row["success"] else 0.0
    cmap = ListedColormap(["#c0392b", "#27ae60"])
    cmap.set_bad(color="#cccccc")
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(ranked)), [e["label"] + (" ★" if e["reference"] else "") for e in ranked], fontsize=9)
    ax.set_xticks(range(len(seeds_all)), [str(s) for s, _ in seeds_all], fontsize=7, rotation=90)
    ax.axvline(19.5, color="black", lw=1.5)
    ax.annotate("seeds 0-19", xy=(9.5, -1.2), ha="center", fontsize=9)
    ax.annotate("random 20 seeds", xy=(29.5, -1.2), ha="center", fontsize=9)
    ax.set_title("Per-seed success, all models ranked by combined success (green=success, red=fail, grey=not run yet)")
    fig.tight_layout()
    fig.savefig(GRAPHS / "seed_heatmap_overall.png", dpi=200)
    plt.close(fig)


def fmt(st: dict) -> dict[str, str]:
    if st["n"] == 0:
        return {"succ": "—", "prog": "—", "tts": "—", "unst": "—", "oracle": "—"}
    return {
        "succ": f"{st['k']}/{st['n']} ({st['rate']:.0%})",
        "prog": f"{st['progress']:.2f}",
        "tts": f"{st['tts']:.1f}" if not math.isnan(st["tts"]) else "—",
        "unst": f"{st['unstable']:.0%}",
        "oracle": "—" if math.isnan(st["oracle"]) else f"{st['oracle']:.2f}",
    }


def write_md(data: Data, manifest: dict) -> None:
    ranked = data.ranked()
    total_new = sum(data.stats(m["id"], s)["n"] for m in manifest["models"] if not m.get("curve_only") for s in SEED_SETS)
    lines = [
        "# Overall: every two-handed-sort final checkpoint vs references",
        "",
        f"Generated {__import__('datetime').datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')}. "
        f"New episodes in this sweep: {total_new} ({len(manifest['models'])} models x 40 planned; references reused from sweep.py).",
        "",
        "## Protocol",
        "",
        "- Task `sort_to_random`, floating grippers, both hands, 45s limit, 30 fps (identical to sweep.py)",
        "- Seed sets identical for every model: seeds 0-19 and the random20 from `manifest.json` "
        f"({data.sets['random20']})",
        "- ACT twohandedsortv2 / v2_contd / v3: **native 50-action chunks, no ensemble** (best-known stepping for those checkpoints, per user)",
        "- All other models: temporal ensemble 0.01; MoE additionally switch-after 5 with flush on switch",
        "- MoE twohandedsortv10_v1cos is evaluated at its **selected 90k checkpoint only** (per user: best performer); "
        "its 100k final checkpoint is ignored",
        "- Excluded: SmolVLA (per request), MoE twohandedsortv6 (skipped per request), "
        "twohandedsortv2_overview (overview-camera variant)",
        "- Hub duplicates deduped by weight hash: twohandedsortv2_contd = hub v2_act, v3 = hub twohandedsortfine_act, "
        "v4 = hub v4_act, v5 final = hub v5_act. No v1 ACT checkpoint exists locally or in the HF cache.",
        "",
        "## Graphs",
        "",
        "![Ranked](graphs_overall/ranked_bars.png)",
        "",
        "![Lineage](graphs_overall/lineage.png)",
        "",
        "![Heatmap](graphs_overall/seed_heatmap_overall.png)",
        "",
        "## Ranked summary (★ = reference)",
        "",
        "| rank | model | final step | protocol | seeds 0-19 | random 20 | combined |",
        "|---|---|---|---|---|---|---|",
    ]
    for rank, e in enumerate(ranked, 1):
        f0 = fmt(data.stats(e["id"], "fixed_0_19"))["succ"]
        f1 = fmt(data.stats(e["id"], "random20"))["succ"]
        k, n = data.combined(e["id"])
        star = " ★" if e["reference"] else ""
        lines.append(f"| {rank} | {e['label']}{star} | {(e['step'] // 1000) if e['step'] else 'final'}k | {e['protocol_tag']} | {f0} | {f1} | {k}/{n} |")
    lines += [
        "",
        "## Model inventory",
        "",
        "| model | family | dataset | checkpoint | notes |",
        "|---|---|---|---|---|",
    ]
    for e in data.entries:
        lines.append(f"| {e['label']} | {e['kind']} | {e.get('dataset', '—')} | `{e.get('path', '—')}` | {e.get('note', '—')} |")
    lines += [
        "",
        "## Detail by seed set",
        "",
        "| model | seed set | success | progress | time-to-success (s) | unstable | oracle agr. (MoE) |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in ranked:
        for seed_set in SEED_SETS:
            f = fmt(data.stats(e["id"], seed_set))
            lines.append(
                f"| {e['label']} | {SET_LABEL[seed_set]} | {f['succ']} | {f['prog']} | {f['tts']} | {f['unst']} | {f['oracle']} |"
            )
    lines += [
        "",
        "## Appendix: per-seed success",
        "",
        "`.` = success, `x` = fail, `-` = not run yet.",
        "",
    ]
    for seed_set in SEED_SETS:
        lines.append(f"### {SET_LABEL[seed_set]}: {data.sets[seed_set]}")
        lines.append("")
        lines.append("| model | " + " | ".join(str(s) for s in data.sets[seed_set]) + " |")
        lines.append("|---|" + "---|" * len(data.sets[seed_set]))
        for e in ranked:
            cells = []
            for seed in data.sets[seed_set]:
                row = data.rows.get((e["id"], seed_set, seed))
                cells.append("-" if row is None else ("." if row["success"] else "x"))
            lines.append(f"| {e['label']} | " + " | ".join(cells) + " |")
        lines.append("")
    (HERE / "overall.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    manifest = json.loads((HERE / "overall_manifest.json").read_text())
    data = Data(load_rows(manifest), manifest)
    GRAPHS.mkdir(parents=True, exist_ok=True)
    ranked_png(data)
    lineage_png(data)
    lineage_act_png(data)
    heatmap_png(data)
    write_md(data, manifest)
    print(f"episodes loaded: {len(data.rows)}  ->  {HERE / 'overall.md'} and {GRAPHS}")


if __name__ == "__main__":
    main()
