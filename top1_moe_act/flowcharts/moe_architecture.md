# MoE v1 and MoE v2 — architecture and data, simplified

> In the code both models are still called `Top1MoEACT`. This doc just calls
> them **MoE v1** (`top1_moe_act/`) and **MoE v2** (`top1_moe_act/modelv2/`).

## One-sentence version

Both models are ACT-style action-chunk policies with three specialist decoder
"towers" (pickup / sort-uncrossed / sort-crossed) behind **one hard Top-1
router**. v1's router looks at a single frame (MLP); v2's router is a GRU that
remembers recent frames. Everything else — vision backbone, shared encoder,
experts, losses, runner — is the same.

## Pictures

![MoE v1 detailed](moe_v1.png)

![MoE v2 simple](moe_v2.png)

Also in this folder: `moe_v1_simple.png` (the simple v1 chart) and
`moe_v2_detailed.png` (the full-detail v2 chart),
plus `.svg` and `.dot` sources for every chart.

---

## 1. The data contract (what goes in, what comes out)

### Inputs at every step

| Input | Shape | Notes |
|---|---|---|
| `observation.images.left` | image, resized to 364×364 | left wrist camera |
| `observation.images.right` | image, resized to 364×364 | right wrist camera |
| `observation.state` | 16 numbers | left hand then right hand, each: `x y z qw qx qy qz opening` |
| `action` (training only) | 100 × 16 | the ground-truth action chunk, same layout as state |
| `observation.expert_id` (training only) | int64, shape `(1,)` | the phase label, see §3. **Never fed into the encoder** |

Details that matter:

- The sim renders 360×360. Frames are resized (bilinear, **no crop** — a crop
  would clip the bins at the fisheye edge) to 364×364, the nearest size that
  is a whole number of DINOv2's 14px patches → a 26×26 patch grid per camera.
- State and actions are normalized with dataset mean/std buffers baked into
  the checkpoint (`model.pt`). Images are normalized with ImageNet mean/std
  inside the backbone.
- Output is always a **chunk of 100 actions × 16 numbers**. The runner
  executes the first 20, then replans (see §7).

### Where the training data comes from

Datasets live in `lerobotdata/twohandedsortv6 … v10` (LeRobot format). The
pipeline that produces them (`top1_moe_act/pipeline.md`, simplified):

1. `pathing.play` plays a tagged plan (e.g. `pathing/plans/sort_to_random.json`)
   in the sim and records a labelled episode (`.npz`).
2. `sim-state` renders it to state recordings, `rrd_export_threads` exports
   frames.
3. `lerobot_export_threads` converts to a LeRobot dataset, including the
   `observation.expert_id` column.
4. `top1_moe_act.audit` sanity-checks the dataset before training.
5. Train with `.venv-lerobot` (torch lives there; recording/sim tools use
   `.venv`):
   `PYTHONPATH=src .venv-lerobot/bin/python -m top1_moe_act.train DATASET --out RUN/`
   (add `--resume RUN0/ --unfreeze-last-blocks 2` for a phase-2 continuation).

---

## 2. The phase label: `expert_id` (0, 1, 2)

This is the supervision signal for the router and the teacher-forcing label
for the experts. It is generated during recording from the plan, per row:

- Each hand has a current mode from its plan stages: `pickup` or `sort`
  (holds until a later stage on that hand changes it; both start in `pickup`).
- The bin on each hand's side is read from the sim (which of the red/blue bins
  sits toward that hand), and the colour a hand carries is the last brick it
  locked. So swapped bins/bricks still label correctly.

| Label | Name | Meaning |
|---|---|---|
| 0 | `pickup` | either hand is still in pickup (hasn't lifted its brick) |
| 1 | `sort_uncrossed` | both hands sorting; each brick matches the bin on its own side (L→L, R→R) |
| 2 | `sort_crossed` | both hands sorting; each brick matches the bin on the other side (L→R, R→L) |

Storage rules (easy to break, so they're called out in the code):

- In episodes it's stored compactly in `meta["expert_id"]` as runs
  `[[row, id], …]`; in LeRobot it's the separate int64 feature
  `observation.expert_id`, shape `(1,)`.
- It is **never** concatenated into `observation.state` (that would leak the
  answer and get normalized like a float).
- It is training-only. At eval the model must run without it — the router
  predicts it.
- Train/eval asymmetry is deliberate: training uses the label to send each
  sample to its labelled expert; inference uses the router's argmax.

**v1-only extra:** `top1_moe_act/phase.py` also has `label_pile()` for the
one-brick-at-a-time `sort_pile` task, where 1 = "sorting to the left bin" and
2 = "to the right bin" (no fourth class is needed because pile cycles sort one
brick at a time). MoE v2's `phase.py` only has the two-handed labelling.

---

## 3. Shared architecture (identical in v1 and v2)

Stage by stage. `B` = batch, `d_model = 512` everywhere below the backbone.

| # | Stage | What it does | Shapes |
|---|---|---|---|
| 1 | **Vision backbone** | One shared `facebook/dinov2-with-registers-small` (ViT-S/14, 384-dim, frozen by default) for both cameras. Drops `[CLS]` + 4 register tokens, 1×1-conv projects 384→512, adds fixed 2D sine position + learned per-camera embedding | 2 × (B,3,364,364) → **1,352 tokens** (676/camera) × 512 |
| 2 | **CVAE latent** (train only) | ACT-style 4-layer encoder over `[cls, state, 100 actions]` → `mu, log_var` (32-dim), sample `z`. At eval `z = 0` | z: (B,32) → 1 token |
| 3 | **Shared encoder** | 4-layer TransformerEncoder (8 heads, FFN 2048, GELU, pre-LN, dropout 0.1) over `[3 router tokens, z, state, cam0 patches…, cam1 patches…]`. The 3 router tokens are learned readouts ("where am I in the task?") | 1,357 tokens × 512 |
| 4 | **Split** | First 3 output tokens = `h_router` (for the router); the remaining 1,354 = `enc_memory` (for the experts) | h_router: 3×512, enc_memory: 1354×512 |
| 5 | **Router summary** | Flatten `h_router` (1536) + the **pre-encoder** state token (512, a skip connection so gripper proprioception reaches the router directly) | (B, 2048) |
| 6 | **Router** | v1: MLP. v2: GRU. → 3 logits → argmax = `route_idx` (§4) | (B,3) |
| 7 | **Expert decoders** | 3 independent 4-layer TransformerDecoders, each with its own learned `(100,512)` action queries, cross-attending to `enc_memory`. **Only one expert runs per sample** (sparse dispatch by `route_idx`) | (B,100,512) |
| 8 | **Action head** | One `Linear(512→16)` **shared across all experts** — specialisation lives in the decoders, not the head | (B,100,16), unnormalized |

This is why the experts don't blur/mode-average: sorting uncrossed and
sorting crossed are different experts, picked discretely, so the model never
has to average "go left" with "go right" into a drop-between-the-boxes
trajectory.

### Loss (both versions)

```
total = L1(actions)  +  10.0 × KL(CVAE)  +  0.5 × CrossEntropy(router_logits, expert_id)
```

- L1 is masked past episode ends (`action_is_pad`).
- Per-expert L1 and per-class route accuracy are logged (gate: route_acc ≈ 0.98).

### Training basics (both)

- Teacher forcing: `route_idx = expert_id` during training, so each expert
  only ever sees its own phase; the router learns in parallel from CE.
- AdamW, `lr` 1e-4 (5e-5 in later v9 runs), weight decay 1e-4, grad-clip 10,
  bf16 autocast. The ViT is frozen in phase 1; optionally the last 2 ViT
  blocks + final norm can be unfrozen at `backbone_lr` 1e-5 (phase 2).
- Optional regularizers used by some runs: `router_state_dropout` (zero the
  state slice of the router summary for a share of samples, forcing the
  readouts to use the cameras) and `state_noise` (add Gaussian noise to the
  state in dataset-std units, forcing the policy to look at the cameras).

---

## 4. The only real difference: the router

Both routers consume the same 2,048-dim summary and emit 3 logits. That's it.

| | MoE v1 router | MoE v1 + temporal sidecar | MoE v2 router |
|---|---|---|---|
| Where | inside the model (`model.py`) | external head (`train_router.py`), bolted on at run time | inside the model (`modelv2/model.py`) |
| Type | `Linear 2048→256 → GELU → Dropout → Linear 256→3` | `Linear 2048→256 → 2-layer GRU(256) → Linear 256→128 → GELU → Linear 128→3` | same GRU shape as the sidecar |
| Memory | none — one frame, decided instantly | GRU hidden state carried across frames | GRU hidden state carried across frames |
| Trained how | end-to-end with the policy, shuffled independent frames | offline, on **cached frozen features** from a v1 checkpoint; base model untouched | end-to-end with the policy, on contiguous windows |
| Params | 0.53M | ~1.35M (external file) | 1.35M (in `model.pt`) |
| At run time | — | runner bypasses the MLP logits entirely (MLP weights stay in the checkpoint, unused); GRU runs in fp32 | runner carries hidden state inside `encode(..., router_hidden, n_windows)` |

### The sidecar (v1-only trick), in detail

1. `extract_router_features.py` runs a frozen v1 checkpoint over a dataset in
   episode order and caches per episode: `summary (T,2048)` float16 (exactly
   what the MLP ate), the old router's `old_probs`, `labels`, and transition
   weights `1 + 4·exp(−dist_to_flip / 30)` (frames near a phase flip count up
   to 5×). Split tags come from the checkpoint's `run.json` so the head never
   trains on validation episodes.
2. `train_router.py` trains the GRU head on random 384-frame windows with a
   64-frame burn-in prefix excluded from the loss (cold hidden state), plus
   state-slice dropout augmentation, and saves `router_head.pt` =
   `{arch, state_dict, metrics}`.
3. The v1 runner can load it (`--temporal-router-head`); encoder and experts
   are untouched, so you can improve switching behaviour without retraining
   the policy.

Existing artifact: `router_features/v9_from_twohandedsortv9_final_long/router_head.pt`
— val accuracy 0.968 vs old MLP 0.962; on transition frames 0.889 vs 0.875.

### v2 training differences (besides the GRU itself)

- **Windows, not shuffling:** each optimizer step is `windows_per_step ×
  window_frames` contiguous frames (default 2×32 = 64 frames; `--batch-size`
  is unused in v2). The batch is laid out window-major, which is the layout
  the GRU's `n_windows` argument expects.
- **Burn-in:** the first 8 frames of each window are excluded from the router
  CE (the GRU state is cold there) but still count for action L1.
- **LR schedule:** cosine-to-zero by default (v1 is constant).
- Validation has no "cameras-only blind" router metric (meaningless with
  recurrent state); windows start cold, like a rollout.
- The GRU runs in fp32 even under bf16 autocast, so the hidden state's dtype
  is stable from training to inference.

---

## 5. Parameter counts

Counted on the architecture as coded (`.venv-lerobot`, random-init backbone):

| Component | Params | Notes |
|---|---:|---|
| DINOv2 ViT | 22.06M | frozen (except phase-2 run) |
| Vision proj + camera embeddings | 0.20M | trainable |
| CVAE encoder | 12.66M | **train-only**, dropped at inference (z=0) |
| Shared encoder | 12.64M | trainable |
| Router | 0.53M (v1) / 1.35M (v2) | |
| 3 expert decoders | 50.61M total (16.87M each) | only one active per sample |
| Action head | 0.01M | shared |
| **Total in file** | **98.7M (v1) / 99.5M (v2)** | incl. frozen ViT + CVAE |
| **Active per step at inference** | ~52M (v1) / ~53M (v2) | one expert, no CVAE |

---

## 6. Which checkpoints exist, and how they differ

All runs share the §3 hyperparameters (364×364, chunk 100 / execute 20,
d=512, 4+4+4 layers, 3 experts, CVAE on, KL weight 10, route weight 0.5).
They differ only in data, resume chain, and the knobs listed. "Steps" is the
cumulative target in that run's `run.json` (checkpoints are numbered
cumulatively across resumes).

| Run folder | Arch | Data | Resumed from | Differences |
|---|---|---|---|---|
| `twohandedsortv6` | v1 | v6 | — (scratch) | batch 8; state-dropout off; 100k |
| `twohandedsortv7` | v1 | v7 | — (scratch) | batch 32; state-dropout 0; 50k |
| `twohandedsortv7_final` | v1 | v7 | v7 | state-dropout **0.5**, state-noise 0.1; to 100k |
| `twohandedsortv7_final_unfrozen` | v1 | v7 | v7_final | **last 2 DINO blocks unfrozen** (phase 2), state-dropout 0; to 200k |
| `twohandedsortv8_final` | v1 | v8 | v7_final@100k | state-dropout 0.5, state-noise 0.1; to 200k |
| `twohandedsortv9_final` | v1 | v9 | v8_final@140k | lr **5e-5**, state-dropout 0.5, state-noise 0.1; to 180k |
| `twohandedsortv9_final_long` | v1 | v9 | v9_final | same knobs, longer; to 240k |
| `twohandedsortv10_v2` | **v2** | v10 | — (scratch) | GRU router; windows 32×2, burn-in 8, cosine LR; 40k run |

So `moe_v7`, `moe_v8`, `moe_v9` in the eval sweeps are **one architecture**
fine-tuned down a data lineage (each version resumes the previous checkpoint
on newer data). `twohandedsortv10_v2` is the only checkpoint of the genuinely
different v2 architecture. The `act_*` entries in `eval_compare/` are external
vanilla-ACT LeRobot baselines, not MoE variants.

Checkpoint format: a folder with `config.json` (every knob, saved beside the
weights) and `model.pt` (`{"state_dict": …, }`, including the state/action
normalization buffers). Loaders set `backbone_pretrained=False` and read the
ViT weights from the file, never the hub. **Match the loader to the code
version**: a v2 checkpoint loaded through the v1 runner (or vice versa) fails
on router weights — v2 configs are recognisable by the extra keys
`router_hidden_dim`, `router_layers`, `router_readout_dim`.

---

## 7. Inference behaviour (the runner)

Both runners (`MoERunner`) do the same things; only the plumbing of the GRU
hidden state differs (v2-internal vs v1-sidecar-external):

- **Chunked execution:** decode a 100-action chunk, execute the first 20,
  then replan. (`n_action_steps` is in the config.)
- **Debounced switching:** the running expert only changes after the router's
  argmax names a challenger for `switch_after` consecutive calls (eval sweeps
  use 5). Refinements: `switch_after_to_pickup` (separate debounce for
  switching *to* pickup, since a false sort flushes a good grasp) and
  `switch_min_prob` (challenger frames below a softmax floor don't count).
- **Flush on switch:** when the expert changes, the queued actions (or
  temporal-ensemble buffer) of the old expert are discarded immediately.
- **Optional temporal ensembling** (`ensemble_coeff`, e.g. 0.01 in the eval
  sweeps): decode every call and blend in-flight chunks with weights
  `exp(−coeff·i)`. Only one expert's chunks are ever blended, because a
  switch empties the buffer.
- bf16 autocast on CUDA. Per-env state (queues, pending challenger, GRU
  hidden) is reset per env.

---

## 8. Code map

| File | Job |
|---|---|
| `config.py` (+ `modelv2/config.py`) | every knob; written to `config.json` beside weights. v2 adds the three GRU knobs |
| `backbone.py` | DINOv2 wrapper: resize, normalize, drop CLS/registers, 1×1 proj, 2D sine + camera embeddings; freeze/unfreeze logic |
| `model.py` (+ `modelv2/model.py`) | CVAE encoder, shared encoder (+router tokens), router (MLP vs GRU), expert decoders, `Top1MoEACT` (sic) with `encode/decode/route/forward/predict` |
| `loss.py` | masked L1 + KL + router CE + route-accuracy metrics; v2 adds burn-in `frame_weights` |
| `phase.py` | generates `expert_id` labels from plans/sim state (the §2 rules); v1 also has the pile variant |
| `train.py` | training loop; v2's adds window sampling, burn-in weighting, cosine schedule |
| `extract_router_features.py` | v1 only: cache router summaries for the sidecar head |
| `train_router.py` | v1 only: train the standalone GRU `TemporalRouterHead` on cached features |
| `runner.py` | `MoERunner`: chunk queueing, debounced switching, flush, ensembling; checkpoint save/load. v1's also loads the sidecar head |
| `lerobot_wrapper.py` | v1 only: same model as a LeRobot `PreTrainedPolicy` (identity normalization; not wired into LeRobot's factory, `top1_moe_act.train` is the real training loop) |
| `trace.py` / `eval.py` | route tracing/visualisation and closed-loop eval in the sim |
| `audit.py` | dataset sanity checks before training |

v1 and v2 are **parallel copies, not subclasses**: `backbone.py` is identical
except the import path, both packages define `Top1MoEACTConfig`/`Top1MoEACT`,
and v2 has no `lerobot_wrapper.py`, `audit.py`, or sidecar scripts (the GRU
router is built in instead).

---

## 9. Gotchas / things that have bitten before

- **`moe.txt` is the old plan, not the code.** It specifies 476×644 images,
  3,133 encoder tokens, and 14-dim state/action. The implemented models use
  364×364, 1,357 tokens, 16-dim (the sim renders 360×360 square). Trust the
  code and the checkpoint `config.json`s.
- **`expert_id` must never enter the encoder** or be concatenated into
  `observation.state` — leaks the label in training, collapses at eval.
- **Match loader to architecture version** (§6): v1 vs v2 checkpoints are
  format-identical folders distinguished only by config keys.
- **The sidecar head is opt-in**: `router_head.pt` is not part of a
  checkpoint's config. Without `--temporal-router-head`, the v1 runner uses
  the checkpoint's own MLP. A bad/missing sidecar path errors rather than
  silently falling back.
- **v2's `predict()`** calls `forward()` with no carried GRU hidden state (a
  single cold frame) — the runner is the correct way to drive v2 at eval.
- **`backbone_pretrained: false` in resumed-run configs** is an artifact of
  resume (weights are loaded from the checkpoint afterwards); it does not
  mean those runs trained a random backbone. Scratch runs (v6, v7, v10_v2)
  start from the pretrained hub weights.
- **Resumed runs keep the old label semantics**: all v1 checkpoints use
  pickup/uncrossed/crossed names (§2), even though v1's `phase.py` can also
  emit pile-style labels for `sort_pile` datasets.

## TL;DR for choosing

- **Default / most-trained:** `twohandedsortv9_final_long` (v1, 240k).
- **Want better switching without retraining:** same checkpoint + the
  sidecar `router_head.pt` (§4).
- **Experimental temporal router, trained end-to-end:** `twohandedsortv10_v2`
  (v2) — the only v2 checkpoint, trained on v10 data.
