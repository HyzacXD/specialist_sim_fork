# Checkpoint comparison: ACT v5 vs Top1MoEACT (two-handed sort)

Generated 2026-12-17 12:35 +08 from 800 completed episodes (800 planned: 20 checkpoints x 2 seed sets x 20 episodes).

## Protocol (identical for every checkpoint)

- Task `sort_to_random`, floating grippers (no UR5), both hands
- Time limit 45s sim, 30 fps, temporal ensemble coeff 0.01 (both families)
- MoE: router switch-after 5, flush on expert switch
- Seed sets, identical for every checkpoint (paired comparisons):
  - `fixed_0_19`: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
  - `random20`: [5344, 11077, 15066, 26906, 27258, 37777, 39266, 42594, 45762, 48857, 52669, 59246, 66264, 80317, 85887, 85927, 91198, 92729, 93070, 94870] (sampled from [1000, 100000) with `default_rng(20261217)`)

Checkpoints: ACT v5 `/home/student/portable-train/outputs/train/act/twohandedsortv5/checkpoints/<step>/pretrained_model` (10k-100k); MoE `twohandedsortv7` (10k-50k) continued as `twohandedsortv7_final` (60k-100k; continuation changed router-state-dropout 0 -> 0.5 and state-noise 0 -> 0.1).

## Key findings (auto-generated)

- Best ACT v5 checkpoint: 38/40 successes across both seed sets at 80k steps.
- Best MoE checkpoint: 36/40 successes across both seed sets at 40k, 50k steps.
- MoE at matched budget: 36/40 at 50k vs 26/40 at 100k (v7_final continuation).
- ACT at matched budget: 30/40 at 50k vs 34/40 at 100k.

## Graphs

![Success vs steps](graphs/success_vs_steps.png)

![Progress vs steps](graphs/progress_vs_steps.png)

![Head-to-head](graphs/head_to_head.png)

![Per-seed heatmap](graphs/seed_heatmap.png)

## ACT v5 (LeRobot ACT, ResNet-18)

| step | seed set | success | progress | time-to-success (s) | unstable | tracking (mm) | oracle agr. (MoE) |
|---|---|---|---|---|---|---|---|
| 10k | seeds 0-19 | 5/20 (25%) | 0.45 | 14.4 | 0% | 0.1 | — |
| 10k | random 20 seeds | 3/20 (15%) | 0.33 | 14.3 | 0% | 0.0 | — |
| 20k | seeds 0-19 | 10/20 (50%) | 0.70 | 14.0 | 0% | 0.1 | — |
| 20k | random 20 seeds | 12/20 (60%) | 0.72 | 14.2 | 0% | 0.1 | — |
| 30k | seeds 0-19 | 12/20 (60%) | 0.78 | 14.5 | 0% | 0.1 | — |
| 30k | random 20 seeds | 15/20 (75%) | 0.85 | 14.8 | 0% | 0.1 | — |
| 40k | seeds 0-19 | 15/20 (75%) | 0.88 | 14.4 | 0% | 0.1 | — |
| 40k | random 20 seeds | 16/20 (80%) | 0.88 | 14.6 | 0% | 0.1 | — |
| 50k | seeds 0-19 | 17/20 (85%) | 0.93 | 14.4 | 0% | 0.1 | — |
| 50k | random 20 seeds | 13/20 (65%) | 0.80 | 14.7 | 0% | 0.1 | — |
| 60k | seeds 0-19 | 18/20 (90%) | 0.95 | 14.7 | 0% | 0.1 | — |
| 60k | random 20 seeds | 15/20 (75%) | 0.82 | 14.8 | 0% | 0.1 | — |
| 70k | seeds 0-19 | 18/20 (90%) | 0.95 | 14.7 | 0% | 0.1 | — |
| 70k | random 20 seeds | 19/20 (95%) | 0.97 | 14.8 | 0% | 0.1 | — |
| 80k | seeds 0-19 | 18/20 (90%) | 0.95 | 14.6 | 0% | 0.1 | — |
| 80k | random 20 seeds | 20/20 (100%) | 1.00 | 14.8 | 0% | 0.1 | — |
| 90k | seeds 0-19 | 18/20 (90%) | 0.95 | 14.6 | 0% | 0.1 | — |
| 90k | random 20 seeds | 17/20 (85%) | 0.88 | 14.8 | 0% | 0.1 | — |
| 100k | seeds 0-19 | 17/20 (85%) | 0.93 | 14.7 | 0% | 0.1 | — |
| 100k | random 20 seeds | 17/20 (85%) | 0.90 | 14.9 | 0% | 0.1 | — |

## Top1MoEACT v7 (10k-50k)

| step | seed set | success | progress | time-to-success (s) | unstable | tracking (mm) | oracle agr. (MoE) |
|---|---|---|---|---|---|---|---|
| 10k | seeds 0-19 | 7/20 (35%) | 0.40 | 18.4 | 0% | 0.1 | 0.79 |
| 10k | random 20 seeds | 11/20 (55%) | 0.62 | 19.1 | 0% | 0.1 | 0.77 |
| 20k | seeds 0-19 | 12/20 (60%) | 0.78 | 16.9 | 0% | 0.1 | 0.64 |
| 20k | random 20 seeds | 15/20 (75%) | 0.80 | 16.8 | 0% | 0.1 | 0.83 |
| 30k | seeds 0-19 | 14/20 (70%) | 0.82 | 15.7 | 0% | 0.1 | 0.74 |
| 30k | random 20 seeds | 12/20 (60%) | 0.68 | 15.9 | 0% | 0.1 | 0.78 |
| 40k | seeds 0-19 | 18/20 (90%) | 0.95 | 17.0 | 0% | 0.1 | 0.86 |
| 40k | random 20 seeds | 18/20 (90%) | 0.90 | 16.9 | 0% | 0.1 | 0.94 |
| 50k | seeds 0-19 | 18/20 (90%) | 0.93 | 16.6 | 0% | 0.1 | 0.87 |
| 50k | random 20 seeds | 18/20 (90%) | 0.93 | 16.4 | 0% | 0.1 | 0.91 |

## Top1MoEACT v7_final (60k-100k, continuation of v7)

| step | seed set | success | progress | time-to-success (s) | unstable | tracking (mm) | oracle agr. (MoE) |
|---|---|---|---|---|---|---|---|
| 60k | seeds 0-19 | 16/20 (80%) | 0.88 | 16.1 | 0% | 0.1 | 0.85 |
| 60k | random 20 seeds | 15/20 (75%) | 0.85 | 16.1 | 0% | 0.1 | 0.78 |
| 70k | seeds 0-19 | 17/20 (85%) | 0.93 | 16.1 | 0% | 0.1 | 0.82 |
| 70k | random 20 seeds | 14/20 (70%) | 0.80 | 16.0 | 0% | 0.1 | 0.76 |
| 80k | seeds 0-19 | 16/20 (80%) | 0.85 | 15.3 | 0% | 0.1 | 0.84 |
| 80k | random 20 seeds | 19/20 (95%) | 0.97 | 15.6 | 0% | 0.1 | 0.91 |
| 90k | seeds 0-19 | 11/20 (55%) | 0.72 | 15.9 | 0% | 0.1 | 0.59 |
| 90k | random 20 seeds | 14/20 (70%) | 0.82 | 15.3 | 0% | 0.1 | 0.70 |
| 100k | seeds 0-19 | 12/20 (60%) | 0.72 | 15.8 | 0% | 0.1 | 0.66 |
| 100k | random 20 seeds | 14/20 (70%) | 0.78 | 15.6 | 0% | 0.1 | 0.77 |

## Paired per-seed outcomes at matched steps

Counts over seeds where both policies ran: both succeed / ACT only / MoE only / both fail.

| step | seed set | both ok | ACT only | MoE only | both fail |
|---|---|---|---|---|---|
| 10k | seeds 0-19 | 2 | 3 | 5 | 10 |
| 10k | random 20 seeds | 2 | 1 | 9 | 8 |
| 20k | seeds 0-19 | 4 | 6 | 8 | 2 |
| 20k | random 20 seeds | 7 | 5 | 8 | 0 |
| 30k | seeds 0-19 | 11 | 1 | 3 | 5 |
| 30k | random 20 seeds | 9 | 6 | 3 | 2 |
| 40k | seeds 0-19 | 14 | 1 | 4 | 1 |
| 40k | random 20 seeds | 14 | 2 | 4 | 0 |
| 50k | seeds 0-19 | 16 | 1 | 2 | 1 |
| 50k | random 20 seeds | 12 | 1 | 6 | 1 |
| 60k | seeds 0-19 | 14 | 4 | 2 | 0 |
| 60k | random 20 seeds | 11 | 4 | 4 | 1 |
| 70k | seeds 0-19 | 15 | 3 | 2 | 0 |
| 70k | random 20 seeds | 14 | 5 | 0 | 1 |
| 80k | seeds 0-19 | 14 | 4 | 2 | 0 |
| 80k | random 20 seeds | 19 | 1 | 0 | 0 |
| 90k | seeds 0-19 | 10 | 8 | 1 | 1 |
| 90k | random 20 seeds | 12 | 5 | 2 | 1 |
| 100k | seeds 0-19 | 10 | 7 | 2 | 1 |
| 100k | random 20 seeds | 13 | 4 | 1 | 2 |

## Appendix: per-seed success

`.` = success, `x` = fail, `-` = not run yet. Columns are the seed set's seeds in order.

### seeds 0-19: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]

| checkpoint | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ACT 10k | . | x | x | x | . | x | x | x | x | x | x | . | x | x | . | x | . | x | x | x |
| ACT 20k | . | x | x | . | x | x | . | . | x | x | x | . | x | . | . | . | . | x | x | . |
| ACT 30k | . | . | . | . | x | x | . | . | x | x | x | . | . | x | . | . | x | . | . | x |
| ACT 40k | . | . | . | . | x | x | . | . | x | x | . | . | . | . | . | . | x | . | . | . |
| ACT 50k | . | . | . | . | x | . | . | . | x | . | . | . | . | . | . | . | x | . | . | . |
| ACT 60k | . | . | . | . | x | . | . | . | . | . | . | . | . | . | . | . | x | . | . | . |
| ACT 70k | . | . | . | . | x | . | . | . | . | . | . | . | . | . | . | . | x | . | . | . |
| ACT 80k | . | . | . | . | x | . | . | . | . | . | . | . | . | . | . | . | x | . | . | . |
| ACT 90k | . | . | . | . | x | . | . | . | . | . | . | . | . | . | . | . | x | . | . | . |
| ACT 100k | . | . | . | . | x | . | . | . | . | . | . | . | . | . | . | . | x | x | . | . |
| MoE 10k | . | . | x | x | x | x | x | . | . | . | x | x | x | x | . | x | x | x | . | x |
| MoE 20k | . | . | . | x | . | x | . | . | . | x | . | x | . | x | . | x | x | . | . | x |
| MoE 30k | . | . | x | . | . | x | . | . | . | . | x | . | . | x | . | . | x | . | . | x |
| MoE 40k | . | . | . | . | . | . | x | . | . | . | . | . | . | . | . | . | x | . | . | . |
| MoE 50k | x | . | . | . | . | . | . | . | x | . | . | . | . | . | . | . | . | . | . | . |
| MoE 60k | x | . | . | . | . | . | . | . | x | . | . | . | . | . | . | . | . | x | x | . |
| MoE 70k | . | . | . | x | . | . | . | . | . | . | . | x | x | . | . | . | . | . | . | . |
| MoE 80k | . | . | . | . | . | . | x | . | . | . | x | . | . | x | . | . | . | . | . | x |
| MoE 90k | x | . | . | . | . | x | x | . | . | . | x | . | x | . | x | x | x | . | . | x |
| MoE 100k | . | . | x | . | . | x | x | . | . | . | . | x | . | x | . | . | x | . | x | x |

### random 20 seeds: [5344, 11077, 15066, 26906, 27258, 37777, 39266, 42594, 45762, 48857, 52669, 59246, 66264, 80317, 85887, 85927, 91198, 92729, 93070, 94870]

| checkpoint | 5344 | 11077 | 15066 | 26906 | 27258 | 37777 | 39266 | 42594 | 45762 | 48857 | 52669 | 59246 | 66264 | 80317 | 85887 | 85927 | 91198 | 92729 | 93070 | 94870 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ACT 10k | . | x | x | x | x | x | x | x | x | x | x | . | x | x | x | . | x | x | x | x |
| ACT 20k | . | . | . | x | . | . | x | x | . | . | x | . | x | . | . | . | x | x | x | . |
| ACT 30k | . | . | . | x | . | . | . | . | x | . | x | . | x | . | . | . | . | x | . | . |
| ACT 40k | . | . | . | x | . | . | . | . | . | . | x | . | x | . | . | . | . | x | . | . |
| ACT 50k | x | x | . | . | . | x | . | . | . | . | x | . | x | . | x | . | . | x | . | . |
| ACT 60k | . | . | . | . | . | x | . | . | . | . | x | . | x | . | . | . | . | x | . | x |
| ACT 70k | . | . | . | . | . | x | . | . | . | . | . | . | . | . | . | . | . | . | . | . |
| ACT 80k | . | . | . | . | . | . | . | . | . | . | . | . | . | . | . | . | . | . | . | . |
| ACT 90k | . | . | . | x | . | . | . | . | . | . | x | . | . | . | . | . | . | x | . | . |
| ACT 100k | . | . | . | . | . | x | . | . | x | . | . | . | . | . | . | . | . | x | . | . |
| MoE 10k | . | . | x | . | x | x | . | . | x | x | x | x | . | . | x | . | x | . | . | . |
| MoE 20k | . | . | x | . | x | x | . | . | . | x | . | . | . | x | . | . | . | . | . | . |
| MoE 30k | . | . | . | . | x | . | . | x | x | x | x | . | . | x | . | . | x | . | . | x |
| MoE 40k | . | . | . | . | . | x | . | . | . | . | . | . | . | x | . | . | . | . | . | . |
| MoE 50k | . | . | . | . | . | x | . | . | . | . | . | . | . | x | . | . | . | . | . | . |
| MoE 60k | . | . | . | . | . | . | x | . | . | . | x | . | . | x | x | . | x | . | . | . |
| MoE 70k | x | . | . | . | x | x | x | . | . | . | . | . | . | x | . | x | . | . | . | . |
| MoE 80k | . | . | . | . | . | x | . | . | . | . | . | . | . | . | . | . | . | . | . | . |
| MoE 90k | x | . | . | . | . | x | x | . | x | . | x | x | . | . | . | . | . | . | . | . |
| MoE 100k | . | . | x | . | . | x | . | . | x | x | x | . | . | . | . | . | x | . | . | . |

