# Overall: every two-handed-sort final checkpoint vs references

Generated 2026-12-21 11:34 +08. New episodes in this sweep: 400 (19 models x 40 planned; references reused from sweep.py).

## Protocol

- Task `sort_to_random`, floating grippers, both hands, 45s limit, 30 fps (identical to sweep.py)
- Seed sets identical for every model: seeds 0-19 and the random20 from `manifest.json` ([5344, 11077, 15066, 26906, 27258, 37777, 39266, 42594, 45762, 48857, 52669, 59246, 66264, 80317, 85887, 85927, 91198, 92729, 93070, 94870])
- ACT twohandedsortv2 / v2_contd / v3: **native 50-action chunks, no ensemble** (best-known stepping for those checkpoints, per user)
- All other models: temporal ensemble 0.01; MoE additionally switch-after 5 with flush on switch
- MoE twohandedsortv10_v1cos is evaluated at its **selected 90k checkpoint only** (per user: best performer); its 100k final checkpoint is ignored
- Excluded: SmolVLA (per request), MoE twohandedsortv6 (skipped per request), twohandedsortv2_overview (overview-camera variant)
- Hub duplicates deduped by weight hash: twohandedsortv2_contd = hub v2_act, v3 = hub twohandedsortfine_act, v4 = hub v4_act, v5 final = hub v5_act. No v1 ACT checkpoint exists locally or in the HF cache.

## Graphs

![Ranked](graphs_overall/ranked_bars.png)

![Lineage](graphs_overall/lineage.png)

![Heatmap](graphs_overall/seed_heatmap_overall.png)

## Ranked summary (★ = reference)

| rank | model | final step | protocol | seeds 0-19 | random 20 | combined |
|---|---|---|---|---|---|---|
| 1 | ACT twohandedsortv5 (final) | 200k | ensemble0.01 | 18/20 (90%) | 20/20 (100%) | 38/40 |
| 2 | MoE twohandedsortv7 @40k ★ | 40k | ensemble0.01 | 18/20 (90%) | 18/20 (90%) | 36/40 |
| 3 | MoE twohandedsortv7 @50k (final) | 50k | ensemble0.01 | 18/20 (90%) | 18/20 (90%) | 36/40 |
| 4 | MoE twohandedsortv8_final | 200k | ensemble0.01 | 16/20 (80%) | 19/20 (95%) | 35/40 |
| 5 | MoE twohandedsortv10_v1cos @90k | 90k | ensemble0.01 | 19/20 (95%) | 16/20 (80%) | 35/40 |
| 6 | ACT twohandedsortv5 @100k ★ | 100k | ensemble0.01 | 17/20 (85%) | 17/20 (85%) | 34/40 |
| 7 | MoE v7_final_unfrozen (phase 2) | 200k | ensemble0.01 | 13/20 (65%) | 15/20 (75%) | 28/40 |
| 8 | MoE twohandedsortv9_final_long | 240k | ensemble0.01 | 14/20 (70%) | 14/20 (70%) | 28/40 |
| 9 | MoE twohandedsortv9_final | 180k | ensemble0.01 | 13/20 (65%) | 13/20 (65%) | 26/40 |
| 10 | MoE twohandedsortv7_final @100k (final) | 100k | ensemble0.01 | 12/20 (60%) | 14/20 (70%) | 26/40 |
| 11 | ACT twohandedsortv4 | 30k | ensemble0.01 | 10/20 (50%) | 12/20 (60%) | 22/40 |
| 12 | ACT twohandedsortv3 | 20k | native50 | 6/20 (30%) | 5/20 (25%) | 11/40 |
| 13 | ACT twohandedsortv2_contd | 20k | native50 | 5/20 (25%) | 2/20 (10%) | 7/40 |
| 14 | ACT twohandedsortv2 | 20k | native50 | 4/20 (20%) | 2/20 (10%) | 6/40 |

## Model inventory

| model | family | dataset | checkpoint | notes |
|---|---|---|---|---|
| ACT twohandedsortv2 | act | twohandedsortv2 | `/home/student/portable-train/outputs/train/act/twohandedsortv2/020000/pretrained_model` |  |
| ACT twohandedsortv2_contd | act | twohandedsortv2 | `/home/student/portable-train/outputs/train/act/twohandedsortv2_contd/checkpoints/last/pretrained_model` | continued from v2; identical weights to hub kavin734/twohandedsortv2_act |
| MoE v7_final_unfrozen (phase 2) | moe | twohandedsortv7 | `/home/student/specialist_sim_fork/top1_moe_act/runs/twohandedsortv7_final_unfrozen/checkpoints/last` | from v7_final@100k, unfreeze-last-blocks 2, router-state-dropout 0 |
| ACT twohandedsortv3 | act | twohandedsortv3 | `/home/student/portable-train/outputs/train/act/twohandedsortv3/checkpoints/last/pretrained_model` | identical weights to hub kavin734/twohandedsortfine_act |
| MoE twohandedsortv8_final | moe | twohandedsortv8 | `/home/student/specialist_sim_fork/top1_moe_act/runs/twohandedsortv8_final/checkpoints/last` | from v7_final@100k on v8 data, router-state-dropout 0.5 + state-noise 0.1 |
| ACT twohandedsortv4 | act | twohandedsortv4 | `/home/student/portable-train/outputs/train/act/twohandedsortv4/checkpoints/last/pretrained_model` | cameras stored as camera1/camera2 (left/right) |
| MoE twohandedsortv9_final | moe | twohandedsortv9 | `/home/student/specialist_sim_fork/top1_moe_act/runs/twohandedsortv9_final/checkpoints/last` | from v8_final@140k on v9 data |
| ACT twohandedsortv5 (final) | act | twohandedsortv5 | `/home/student/portable-train/outputs/train/act/twohandedsortv5/checkpoints/last/pretrained_model` | identical weights to hub kavin734/twohandedsortv5_act |
| MoE twohandedsortv9_final_long | moe | twohandedsortv9 | `/home/student/specialist_sim_fork/top1_moe_act/runs/twohandedsortv9_final_long/checkpoints/last` | from v9_final@180k, longer continuation |
| MoE twohandedsortv10_v1cos @90k | moe | twohandedsortv10 | `/home/student/specialist_sim_fork/top1_moe_act/runs/twohandedsortv10_v1cos/checkpoints/090000` | selected 90k checkpoint per user (best performer); final 100k ignored; cosine LR, router-state-dropout 0 |
| ACT twohandedsortv5 @100k | act | twohandedsortv5 | `(from sweep.py results/)` | reference |
| MoE twohandedsortv7 @40k | moe | twohandedsortv7 | `(from sweep.py results/)` | reference |
| MoE twohandedsortv7 @50k (final) | moe | twohandedsortv7 | `(from sweep.py results/)` | already swept |
| MoE twohandedsortv7_final @100k (final) | moe | twohandedsortv7 | `(from sweep.py results/)` | already swept |

## Detail by seed set

| model | seed set | success | progress | time-to-success (s) | unstable | oracle agr. (MoE) |
|---|---|---|---|---|---|---|
| ACT twohandedsortv5 (final) | seeds 0-19 | 18/20 (90%) | 0.95 | 14.8 | 0% | — |
| ACT twohandedsortv5 (final) | random 20 | 20/20 (100%) | 1.00 | 15.0 | 0% | — |
| MoE twohandedsortv7 @40k | seeds 0-19 | 18/20 (90%) | 0.95 | 17.0 | 0% | 0.86 |
| MoE twohandedsortv7 @40k | random 20 | 18/20 (90%) | 0.90 | 16.9 | 0% | 0.94 |
| MoE twohandedsortv7 @50k (final) | seeds 0-19 | 18/20 (90%) | 0.93 | 16.6 | 0% | 0.87 |
| MoE twohandedsortv7 @50k (final) | random 20 | 18/20 (90%) | 0.93 | 16.4 | 0% | 0.91 |
| MoE twohandedsortv8_final | seeds 0-19 | 16/20 (80%) | 0.82 | 16.6 | 0% | 0.91 |
| MoE twohandedsortv8_final | random 20 | 19/20 (95%) | 0.95 | 17.4 | 0% | 0.96 |
| MoE twohandedsortv10_v1cos @90k | seeds 0-19 | 19/20 (95%) | 0.97 | 14.8 | 0% | 0.90 |
| MoE twohandedsortv10_v1cos @90k | random 20 | 16/20 (80%) | 0.88 | 15.1 | 0% | 0.79 |
| ACT twohandedsortv5 @100k | seeds 0-19 | 17/20 (85%) | 0.93 | 14.7 | 0% | — |
| ACT twohandedsortv5 @100k | random 20 | 17/20 (85%) | 0.90 | 14.9 | 0% | — |
| MoE v7_final_unfrozen (phase 2) | seeds 0-19 | 13/20 (65%) | 0.80 | 16.5 | 0% | 0.71 |
| MoE v7_final_unfrozen (phase 2) | random 20 | 15/20 (75%) | 0.75 | 16.8 | 0% | 0.84 |
| MoE twohandedsortv9_final_long | seeds 0-19 | 14/20 (70%) | 0.80 | 16.9 | 0% | 0.79 |
| MoE twohandedsortv9_final_long | random 20 | 14/20 (70%) | 0.82 | 16.1 | 0% | 0.87 |
| MoE twohandedsortv9_final | seeds 0-19 | 13/20 (65%) | 0.70 | 18.9 | 0% | 0.72 |
| MoE twohandedsortv9_final | random 20 | 13/20 (65%) | 0.70 | 20.1 | 0% | 0.72 |
| MoE twohandedsortv7_final @100k (final) | seeds 0-19 | 12/20 (60%) | 0.72 | 15.8 | 0% | 0.66 |
| MoE twohandedsortv7_final @100k (final) | random 20 | 14/20 (70%) | 0.78 | 15.6 | 0% | 0.77 |
| ACT twohandedsortv4 | seeds 0-19 | 10/20 (50%) | 0.55 | 15.2 | 0% | — |
| ACT twohandedsortv4 | random 20 | 12/20 (60%) | 0.62 | 15.4 | 0% | — |
| ACT twohandedsortv3 | seeds 0-19 | 6/20 (30%) | 0.33 | 7.8 | 0% | — |
| ACT twohandedsortv3 | random 20 | 5/20 (25%) | 0.42 | 7.7 | 0% | — |
| ACT twohandedsortv2_contd | seeds 0-19 | 5/20 (25%) | 0.38 | 23.0 | 0% | — |
| ACT twohandedsortv2_contd | random 20 | 2/20 (10%) | 0.33 | 20.0 | 0% | — |
| ACT twohandedsortv2 | seeds 0-19 | 4/20 (20%) | 0.25 | 27.5 | 0% | — |
| ACT twohandedsortv2 | random 20 | 2/20 (10%) | 0.12 | 38.3 | 0% | — |

## Appendix: per-seed success

`.` = success, `x` = fail, `-` = not run yet.

### seeds 0-19: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]

| model | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ACT twohandedsortv5 (final) | . | . | . | . | x | . | . | . | . | . | . | . | . | . | . | . | x | . | . | . |
| MoE twohandedsortv7 @40k | . | . | . | . | . | . | x | . | . | . | . | . | . | . | . | . | x | . | . | . |
| MoE twohandedsortv7 @50k (final) | x | . | . | . | . | . | . | . | x | . | . | . | . | . | . | . | . | . | . | . |
| MoE twohandedsortv8_final | . | . | x | . | . | . | . | . | x | x | . | x | . | . | . | . | . | . | . | . |
| MoE twohandedsortv10_v1cos @90k | . | . | . | . | . | . | . | . | . | . | . | x | . | . | . | . | . | . | . | . |
| ACT twohandedsortv5 @100k | . | . | . | . | x | . | . | . | . | . | . | . | . | . | . | . | x | x | . | . |
| MoE v7_final_unfrozen (phase 2) | x | . | x | . | . | x | . | . | x | . | . | . | . | x | . | . | x | . | . | x |
| MoE twohandedsortv9_final_long | x | . | x | . | . | x | x | . | . | . | . | . | . | . | . | . | x | x | . | . |
| MoE twohandedsortv9_final | . | . | . | . | . | x | . | x | x | . | x | x | . | x | . | . | . | x | . | . |
| MoE twohandedsortv7_final @100k (final) | . | . | x | . | . | x | x | . | . | . | . | x | . | x | . | . | x | . | x | x |
| ACT twohandedsortv4 | x | . | . | x | x | . | . | . | . | x | . | . | x | . | x | x | x | . | x | x |
| ACT twohandedsortv3 | . | x | . | x | x | x | x | . | x | . | x | . | x | x | . | x | x | x | x | x |
| ACT twohandedsortv2_contd | x | x | . | x | x | x | x | x | . | x | x | . | x | x | x | x | x | x | . | . |
| ACT twohandedsortv2 | x | x | . | x | x | x | . | . | x | x | x | x | x | x | x | x | x | x | . | x |

### random 20: [5344, 11077, 15066, 26906, 27258, 37777, 39266, 42594, 45762, 48857, 52669, 59246, 66264, 80317, 85887, 85927, 91198, 92729, 93070, 94870]

| model | 5344 | 11077 | 15066 | 26906 | 27258 | 37777 | 39266 | 42594 | 45762 | 48857 | 52669 | 59246 | 66264 | 80317 | 85887 | 85927 | 91198 | 92729 | 93070 | 94870 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ACT twohandedsortv5 (final) | . | . | . | . | . | . | . | . | . | . | . | . | . | . | . | . | . | . | . | . |
| MoE twohandedsortv7 @40k | . | . | . | . | . | x | . | . | . | . | . | . | . | x | . | . | . | . | . | . |
| MoE twohandedsortv7 @50k (final) | . | . | . | . | . | x | . | . | . | . | . | . | . | x | . | . | . | . | . | . |
| MoE twohandedsortv8_final | . | . | . | . | . | . | . | x | . | . | . | . | . | . | . | . | . | . | . | . |
| MoE twohandedsortv10_v1cos @90k | . | x | . | x | . | . | . | x | . | . | . | . | . | . | . | . | x | . | . | . |
| ACT twohandedsortv5 @100k | . | . | . | . | . | x | . | . | x | . | . | . | . | . | . | . | . | x | . | . |
| MoE v7_final_unfrozen (phase 2) | . | . | . | . | . | . | . | x | . | . | . | . | x | x | . | . | . | . | x | x |
| MoE twohandedsortv9_final_long | . | x | x | . | . | . | . | . | x | . | . | . | x | . | . | . | . | . | x | x |
| MoE twohandedsortv9_final | . | x | x | . | . | x | . | . | . | . | . | . | . | x | . | x | . | . | x | x |
| MoE twohandedsortv7_final @100k (final) | . | . | x | . | . | x | . | . | x | x | x | . | . | . | . | . | x | . | . | . |
| ACT twohandedsortv4 | . | x | . | . | x | . | . | . | . | x | x | x | . | . | x | x | x | . | . | . |
| ACT twohandedsortv3 | . | . | x | x | x | x | x | . | x | x | x | x | . | x | x | x | x | x | . | x |
| ACT twohandedsortv2_contd | x | x | x | x | x | x | x | x | x | . | x | x | x | x | x | x | . | x | x | x |
| ACT twohandedsortv2 | x | x | . | x | x | x | x | x | x | x | x | . | x | x | x | x | x | x | x | x |

