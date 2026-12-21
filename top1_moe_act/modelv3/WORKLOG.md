# WORKLOG — sort_pile right-hand model (modelv3 workspace)

Append-only log. Newest entries at the bottom. The handoff prompt is in
`HANDOFF.md` (same folder). Deadline: **Mon 21 Dec 09:00 local**.

## State snapshot — Fri 18 Dec, ~15:05 (written by the pathing/eval agent)

### Running now — do not disturb
- **v10 training**: `top1_moe_act.modelv2.train` on `lerobotdata/twohandedsortv10`
  → `top1_moe_act/runs/twohandedsortv10_v2_long`, launched 15:00 today as a
  continuation to 100k steps (`--resume .../twohandedsortv10_v2/checkpoints/last
  --window-frames 32 --windows-per-step 2 --burn-in 8`). Log:
  `top1_moe_act/runs/twohandedsortv10_pipeline.log` (last line at snapshot:
  "V2 40k done verified, launching continuation to 100k"). A `modelv2.eval`
  gate run was also in flight at snapshot time.
- **GPU1** is another user's PPO training (26 GiB, 100% util) — not ours, never touch.
- GPU0 snapshot: ~2.5 GiB used (training between steps at capture). Disk: 403 GiB free.

### Pathing (done, trial-verified)
- Plan: `pathing/plans/sort_pile.json` — right-hand repeat cycles
  (pickup → lift/sort → bin by locked colour with drop spread → return labelled
  pickup → repeat), top-brick-first selection, face-aware seat (0.012 m over the
  top face), bounded grasp retries, contact-blocked stage watchdog.
  `sort_pile_left.json` is the mirror (not used; task is right-hand only).
- Trials (right plan, seat sweep, seeds 0–9): seat 0.002 → 6/10 full sorts;
  **seat 0.012 → 8/10** (failures 8/10 and 6/10 sorted, no missorts);
  seat 0.020 → 7/10. Episode ≈ 85–95 s sim, raw `.npz` ≈ 4.4 MB.
- Episode `meta["expert_id"]` verified in a saved file: runs alternate
  `0 pickup, 1/2 by destination bin, 0, …` (ids from `label_pile`,
  `top1_moe_act/phase.py`).
- Tests: `tests/test_pathing.py` pile tests + `tests/test_top1_moe_act_phase.py`
  pass; `tests/test_sort_pile.py` passes.

### Eval / labels (done in v1 only — modelv3 must mirror)
- `top1_moe_act/eval.py` has `--hands {both,right}` (default `both`):
  `right` requires an 8-dim checkpoint and drives only the right gripper;
  mismatched dims refuse with a clear message. Verified with synthetic random
  checkpoints in both modes (`.venv-lerobot`): 8-dim+right ran `sort_pile`
  end-to-end; 16-dim default ran `sort_to_random` with oracle agreement intact.
- `modelv2/eval.py` still hard-refuses non-16-dim — the modelv3 copy must port
  the flag. Pile destination oracle does not exist yet (v1 right-mode prints
  oracle agreement `nan`); routes/flips/flushes still record.
- Frozen label semantics: pile `0/1/2 = pickup / to-left-bin / to-right-bin`;
  old task `0/1/2 = pickup / sort_uncrossed / sort_crossed`. Never remap.

### Training facts
- Both trainers build dims/cameras from the dataset (`modelv2/train.py:136`),
  so an 8-dim right-only dataset trains an 8-dim model unchanged. Cameras =
  all `observation.images.*`, ranked left < right < overview.
- `sim-state` (in `.venv`) takes `--hands {left,right,both}` (default `right`),
  `--supersample` (pipeline: 2). Export chain per `top1_moe_act/pipeline.md`.
- Venvs (check before any Python): `.venv` = sim/pathing/export;
  `.venv-lerobot` = audit/train/eval (torch 2.15, CUDA available).

### Not yet done (the weekend job — see HANDOFF.md phases)
- [x] Phase 0: pathing heavily verified by predecessor (see entry below); re-run quick seeds 0–2 before bulk generation.
- [ ] Phase 1: generate recordings → `recordings/sortpile/` (≥150 successes).
- [ ] Phase 2: sim-state `--hands right` → rrd → `lerobotdata/sortpile_right/` (8-dim).
- [ ] Phase 3: audit dataset; log label balance.
- [ ] Phase 4: build `modelv3` (copy of modelv2) with `--hands` eval + pile oracle.
- [ ] Phase 5: wait for v10 to finish; train baseline + variants.
- [ ] Phase 6: evaluate (seeds 0–19, `--time-limit 180`), finalists on seeds 1000+.
- [ ] Phase 7: final results section here + `best/` checkpoint. Deadline Mon 21 Dec 09:00.

## Entries

<!-- append below this line -->

### Fri 18 Dec ~16:10 — heavy pathing verification (predecessor, before handoff)

Beyond the earlier smoke trials, specifically to make sure nothing slips into
the weekend dataset:

- **Structure**: plan stages/tags/seat/clear_of asserted programmatically.
  Clear radius geometry: farthest in-bin brick centre 0.206 m from a bin centre
  < 0.22 radius < 0.320 m nearest possible spawn centre — sorted bricks always
  excluded, tray bricks never excluded. Left mirror differs from right only in
  hand + return offset sign.
- **Face grasps in isolation** (flat / upside-down / side± × yaw
  0/30/90/−50/170°, shipped seat 0.012 over top face): **20/20** grasped the
  correct brick.
- **Full episodes, seeds 0–19** (right plan, manual player loop with per-cycle
  instrumentation): **17/20 full 10/10**, mean sorted 9.55; partials seed 3 (8),
  seed 4 (6), seed 11 (7). **Zero missorted, zero lost, zero stuck, zero
  lock-identity violations** in 20 episodes. 224 grasp attempts (retries
  included): close-hit by face at descend — flat 63/76, upside-down 34/40,
  side 94/108, end-standing (leaning on pile) 2/2. Failures are wedged-cluster
  neighbours; bounded retries recover most.
- **Extreme colour splits** (pinned colours, seeds 0–1): all-red 2/2 full,
  all-blue 1/2 (other 9/10), 9red1blue 2/2, 1red9blue 2/2. Zero missorts —
  colour→bin routing in the scripted demos was never wrong in 28 episodes.
- **Saved episode integrity** (seed 1 via real `_episode` save): arrays finite,
  timestamps monotonic, score 10/0, `expert_id` runs strictly alternate
  `0 → {1,2} → 0 …` (pickup 5678 rows, left-bin 1479, right-bin 1491 of 8648).
- **Editor preview**: all 9 cycle markers present, none missing; preview seat
  height for the descend stage 0.0314 m (flat brick: 19.3 mm top + 12 mm seat).
- **Left mirror**: seed 6 full success 10/10 (not used for this task; sanity only).
- **Regression**: `tests/test_pathing.py` + `test_top1_moe_act_phase.py` +
  `tests/test_sort_pile.py` — 66 passed.

Known residual risk for generation: ~15% of seeds end partial (6–9 sorted) due
to wedged floor clusters exhausting 3 grasp attempts. `--no-view` generation
discards these automatically; expect ~85% keep rate (17/20 observed), not 80%.

### Fri 18 Dec ~16:00 — RSI takeover: state re-verified + Phase 0 start
- Venvs confirmed: `.venv` (sim/pathing/export) and `.venv-lerobot` (torch/train/eval) both exist. All Python below uses them explicitly, `PYTHONPATH=.:src` (or `src` for lerobot export per pipeline.md).
- **v10 reality differs from snapshot**: the 15:00 continuation to 100k (`twohandedsortv10_v2_long`, resume win32_40k) was **Terminated at 15:25:18 (exit 143)** per `twohandedsortv10_pipeline.log`; pipeline immediately launched **V2LW**: `PID 2935247, .venv-lerobot/bin/python -m top1_moe_act.modelv2.train lerobotdata/twohandedsortv10 --out top1_moe_act/runs/twohandedsortv10_v2lw --steps 30000 --window-frames 128 --windows-per-step 1 --burn-in 32 --router-state-dropout 0 --state-noise 0 --num-workers 16`, started 15:25. At 15:52 step ~3800 (~140 steps/min) → ETA ~19:00 Fri for 30k, before any post-train pipeline stages. GPU0: 24.4/32.6 GiB used (23.4 GiB by 2935247), 96% util. GPU1: other user's PPO (26 GiB) — untouched. **Decision: do NOT train on GPU0 until V2LW exits; free mem ~8 GiB is too tight to risk starving it. Revisit if still running Sun 20 Dec 12:00 per handoff.**
- Phase 0 tests: `pytest tests/test_pathing.py -k pile -q` → 2 passed. `pytest tests/test_top1_moe_act_phase.py -q` → 9 passed. (`.venv`, PYTHONPATH=.:src)
- Disk: 402 GiB free. `recordings/sortpile/` and `lerobotdata/sortpile_right/` do not exist yet.

### Fri 18 Dec ~15:55 — Phase 0 verified (fixed seeds 0-4) + Phase 1 launched
- Fixed-seed headless runs (`pathing.play sort_pile.json --no-view --episodes 1 --seed N`, log `modelv3/logs/phase0_seeds.log`): **seed0 10/10 kept, seed1 10/10 kept, seed2 10/10 kept, seed3 8/10 idle-dropped, seed4 6/10 idle-dropped**. Zero missorted/lost in all 5. 3/5 kept on this subset — seeds 3/4 are exactly the predecessor's documented hard wedged-cluster seeds (their 0-19 run: 17/20 full, seed3=8, seed4=6, mean 9.55). Verdict: plan sound, do not tune seat for two hard seeds (seat sweep already picked 0.012 as overall best). Proceed.
- Kept seed0 npz inspected: 9580 rows, finite, timestamps monotonic; `expert_id` counts {0 pickup: 6445, 1 left-bin: 2820, 2 right-bin: 315}, 21 runs strictly alternating 0->{1,2}->0 as designed. (Per-seed bin imbalance can be extreme; aggregate balance is what matters — audit in Phase 3.)
- Wall time ~20-23 s/episode `--no-view` (no realtime pacing without the page). 
- **Phase 1**: 6 parallel workers × 45 attempts = 270 attempts into `recordings/sortpile/w0..w5/`, `nice -n 10`, logs `modelv3/logs/gen_w*.log`. Expect ~85% kept ≈ 230. v10 baseline rate before launch: 41.0 s/100 steps (window128); will re-check rate after launch to confirm no starvation.
- Camera decision (Phase 2): export BOTH variants from the same recordings — right-only (`sim-state --hands right`) and right+overview (`state_overview_right`). Handoff prefers right+overview if offered: overview shows carried-brick colour + bin colours/sides to the router, which right-wrist-only must infer from GRU memory. Note `rrd_export_threads` in pipeline.md does not exist as a module; the real chain is `rrd_export` (adds `expert_id` column from `--recordings`) — `rrd_export_right` has NO expert column, so use plain `rrd_export` for both variants.

### Fri 18 Dec ~16:05 — modelv3 built + smoke-tested (Phase 4 plumbing done early)
- Layout: modelv2 copied **directly into `top1_moe_act/modelv3/`** as package `top1_moe_act.modelv3.*` (matches Phase 6 eval command). Imports sed-rewritten modelv2->modelv3. Nothing outside modelv3 edited.
- Changes in the copy (all defaults reproduce modelv2 unless flagged):
  - `config.py`: `expert_names` default = pile names; new `route_class_weights` (None default).
  - `phase.py`: added `label_pile`/`PILE_NAMES` mirroring v1 exactly (ids 0/1/2 frozen); crossed/uncrossed untouched.
  - `loss.py`: router CE multiplied by `cfg.route_class_weights` when set (inverse-frequency, mean-normalized; burn-in mask preserved).
  - `runner.py`: optional `switch_after_to_bin` / `switch_after_between_bins` debounces (None = v2 behaviour).
  - `trace.py`: new `PileOracle` (right hand holding lifted brick -> expert by brick colour vs bin sides; else pickup; carrying recorded in HANDS order); `draw`/`status` take expert `names`.
  - `eval.py`: v1 `--hands {both,right}` port (dim validation vs flag, driven env, action reshape, force-drop guard); overview camera via `_Overview` renderer when checkpoint lists it (wrist slots indexed separately); pile oracle for `sort_pile`; `--switch-after-bin`/`--switch-after-between-bins` flags.
  - `train.py`: `--route-balance` computes inverse-frequency weights from dataset parquet, stores in cfg, prints counts.
- Smoke (`smoke_make_ckpt.py`, random 8-dim ckpts): refusal test `--hands both` (default) on 8-dim ckpt -> "--hands both drives 16 state/action numbers, and the checkpoint has state 8, action 8" ✓. Right-only ckpt `--task sort_pile --hands right --time-limit 5` ran end-to-end (success 0 expected, oracle agreement 1.00, trace png/npz written) ✓. Right+overview ckpt same ✓ (cameras "right, overview", random router expert 1, agreement 0.00 as expected). Logs: `modelv3/logs/smoke_*.log`, traces `modelv3/smoke/trace_*`.
- v10 rate unaffected by generation+smokes: still 41 s/100 steps.

### Fri 18 Dec ~16:20 — Phase 1 generation complete (215 kept) + top-up
- 6 workers × 45 attempts = 270: **215 kept (79.6%)**, 44 idle-partial dropped, 5 failed dropped. Per worker kept: w0 35, w1 37, w2 36, w3 40, w4 38, w5 29. No duplicate seeds or filenames across workers. Disk recordings/sortpile = 990 MB.
- w5 died at attempt ~40 on `RuntimeError: no stable spot for a spawned brick` (task spawn layout, seed-specific; not a plan failure). Topping up with worker w5b × 25 attempts.
- v10 V2LW at step ~5100/30000 (~16:00), rate still 41 s/100 steps → ETA ~18:50. Export (Phase 2, GPU rendering) waits for GPU0 to free; training after that.

### Fri 18 Dec ~16:30 — Phase 1 done: 233 clean episodes merged
- Top-up w5b: 20/25 kept. Total kept 235. Integrity scan of merged set: 2 episodes (seed1413298725, seed693057475) score 10/10 in meta but show only 9 sort runs (19 runs, min-length 7710 rows) — one cycle's sort segment carries no bin label (likely a brick counted sorted without a labelled sort cycle). Quarantined to `modelv3/quarantine/` (still in worker dirs). **233 episodes** in `recordings/sortpile/merged/`.
- Aggregate label balance over 233 eps (2.08M rows): pickup 65.7%, left-bin 17.1%, right-bin 17.3% — bins balanced in aggregate despite per-seed extremes (cf. seed0: 82% left). Episode lengths 7710-11759 rows (~77-118 s).
- Phase 2 export script ready: `modelv3/export_phase2.sh` (both camera variants, sharded rrd_export, verify asserts 8-dim + expert_id). Waiting on GPU0 watcher (`modelv3/watch_gpu.sh` -> `GPU_FREE.flag` when no modelv2 train/eval and GPU0 <2 GiB). v10 V2LW step ~7000/30000 at 16:15, ETA ~19:05.

### Fri 18 Dec ~16:55 — v10 switched again (V2LW killed at 10k -> v1cos); export timings measured; waiting for GPU0
- Other agent terminated V2LW at 10k (16:41, exit 143, renamed `twohandedsortv10_v2lw_win128_10k_partial`; log: "fallback after v2 gates failed") and launched **v1cos**: `top1_moe_act.train` (v1) scratch 100k cosine dropout0/noise0, PID 1604701, 16:41. GPU0 now 8.6 GiB used / ~81-93% util.
- v1cos rate 0.108 s/step → 100k ETA ~19:40-19:50. **Decision: wait for it to finish** (handoff: train only when v10 exited + GPU0 free; demo-gen exception is CPU-only and export rendering is GPU work). Watcher pattern fixed to also match v1 train/eval (`watch_gpu.sh` restarted).
- Export render timings (1 ep each, GPU contended with v1cos, nice 10): sim-state right-only **15 s/ep** → 233 eps ≈ 58 min; state_overview_right **22 s/ep** → ≈ 87 min. (v1cos 500-step rate briefly degraded 0.108->0.131 during these tests; no further GPU work until it exits.) Export script now takes a variant arg (`rov` default first; `right` later if time).

### Fri 18 Dec ~20:50-21:15 — v1cos finished; ROV export running
- v1cos completed 100k at 19:48 (exit 0; final val route_acc 0.969). Other agent ran short 1-episode eval probes (ckpts/seeds) ~19:49-20:50; no new training launched. GPU0 free flag fired ~20:57 (no v10 train/eval, GPU0 <2 GiB) after fixing watcher regex (image-viewer path false-matched `top1_moe_act.eval`).
- **Decision logged**: ROV export rendering started 19:50 (nice 10) while only light eval probes were active — v10 *training* had exited, GPU0 headroom ~24 GiB, renderer ~1.5-2 GiB. Training itself still gated on the GPU-free flag + dataset completion.
- Export progress: state_overview_right rendered 233 .rrd by ~20:50 (~15 s/ep); rrd_export shards done ~21:00; lerobot packing (CPU AV1) in progress (~46/233 by 21:18, ETA ~21:55). Dataset: `lerobotdata/sortpile_rightov`.

### Fri 18 Dec ~22:15 — Phase 2 export done + Phase 3 audit (incl. quaternion continuity fix)
- Export (`export_phase2.sh rov`): **233 episodes, 619,385 frames**, `observation.state [8]`, `action [8]`, `observation.expert_id` present, cameras = right + overview. Dataset: `lerobotdata/sortpile_rightov`. (Right-only variant not exported yet — ablation if time; render+pack took ~2.5 h for ROV.)
- v1 `top1_moe_act.audit` crashes on 8-dim data (assumes 2 hands x 8). Wrote equivalent single-hand `modelv3/audit_pile.py` (v1 file is outside allowlist). Initial audit: label balance pickup 406,462 (65.6%) / left-bin 106,397 (17.2%) / right-bin 106,526 (17.2%); episode lengths mean 2658 frames (88.6 s), range 2472-3525. **But 54/233 episodes had quaternion sign flips** (qw>=0 fold vs continuous motion; 12.8% of frames |qw|<0.05 — pile grasps match arbitrary brick yaw). Eval feeds raw continuous MuJoCo xquats, so folded training signs mismatch eval exactly in those segments.
- Fix (`modelv3/fix_quat_continuity.py`, parquet-only rewrite of the allowlisted dataset, backup in `modelv3/backup_parquet/sortpile_rightov/`): per-episode forward sign-continuity pass on state+action quats; 56,533 state frames (9.1%) flipped vs fold. Re-audit all 233: **0 failed** (no flips, alternation 0->{1,2}->0... holds, no flicker <5 frames, max turn <0.35 rad/frame). Reports: `modelv3/audit.json`, `modelv3/audit_all.json`, frames `modelv3/audit_frames/` (600 pngs, first 10 eps).
- Next: train R1 (below) on GPU0 (free flag set, no v10 train/eval).

### Sat 19 Dec ~00:45 — R1 trained; eval progress 0 — diagnosis in progress
- R1 (right+overview, window128x1, burn16, route-balance, 20k cosine, save/2000): val@20k route_acc 0.963 (pickup .973/left .943/right .946), val L1 0.175. Checkpoints 002000..020000. Placeholder copy of 020000 in `modelv3/best/r1_020000`.
- Protocol eval (ens0.01, switch5, seeds0-1, tl180): **progress 0.00 both**. Router/oracle agreement 0.90-0.93 but oracle bin-frames only ~68/2438 steps: hand almost never lifts a brick. Episodes end early (81s/20s sim) not by timeout.
- Quat continuity fix verified innocent (rotations preserved 100%, backup comparison clean).
- Visual diag (`modelv3/diag_rollout.py`, seed0): policy cycles with demo timing, descends to pile (z~0.88), toggles gripper, but grasps miss (closes on air / brick slips), router flips to bin expert on gripper-close even when empty. Mode probe 60s: ens0.01 progress 0.0, n10 progress 0.0, **ens0.1 progress 0.1 (1 brick)** — execution smoothing matters; grasp precision is the bottleneck (scripted seat tolerance ~1cm vs val action L1 ~0.2 normalized).
- Next: screen {ens0.1, ens0.01} x ckpts {12k,16k,20k} seeds0-4 progress; then decide train-2 lever (more steps / unfreeze / execution).

### Sat 19 Dec ~01:10 — replay test: plumbing correct (9/10), grasp precision is the bottleneck
- Open-loop replay (`modelv3/replay_check.py`, episode0 actions in eval env, seed1772266559): **progress 0.9** (9/10 sorted, no success latch within recorded length). Action semantics/env/reset/quat conventions are correct; the learned policy's grasp precision is the failure.
- Ens0.1 screen R1@20k seeds0-4: progress [0.1,0,0,0.1,0] mean 0.04 (seeds1/4 end early ~12-28s, bricks knocked off). Diag frames show descent to pile but close-on-air/slips.
- Insurance data: +6 workers x34 attempts into `recordings/sortpile/w6..w11` (CPU, nice10) in case a larger dataset is needed for train3.
- Plan: screen R1 12k/16k + execution modes; then train2 = fresh chunk_size 50 (finer action horizon) as the main precision lever; phase-2 unfreeze ViT as a follow-up candidate.

### Sat 19 Dec ~01:30 — top-up data ready (152 clean); train2 (chunk50) running; render2 deferred
- Top-up generation w6-w11: 157 kept of 204 attempts; 5 pattern-bad (19-run) quarantined → **152 clean** in `recordings/sortpile/merged2/`. Total clean pool 233+152=385 episodes.
- R1 screens (ens0.1, seeds0-4): 12k progress 0.000, 16k 0.000, 20k 0.040. Later R1 checkpoint is best-so-far but still ~zero grasp success.
- R2 launched 01:17: chunk_size 50, 25k steps, else = R1. Started rendering merged2 alongside (nice15) but step time inflated 0.38->0.60 s/step (+58%): killed render2 at 19/152 (`.rrd` partials kept in `state_rightov2_tmp/`, will resume/finish serially after R2 — state_overview_right re-renders all if re-run; partials for first 19 will simply be overwritten... actually script writes per-episode .rrd named by episode; re-running full list overwrites same names, harmless).

### Sat 19 Dec ~04:20 — R2 (chunk50) finished; screening before extra-data export
- R2 val@25k: route_acc 0.969 (pickup .979/left .942/right .957), val L1 0.099, pickup L1 0.105 (vs R1 final 0.204) — chunk50 substantially improves action precision in offline loss. Screening ckpt 25000 with ensemble coeff 0.1, seeds 0-4, tl180.
- Extra clean data ready on CPU side: 152 episodes in merged2 (render deferred until after screen to avoid GPU contention).

### Sat 19 Dec ~04:55 — R2 rollout also ~0 progress; right-only ablation launched (export)
- R2 screen (ens0.1, seeds0-4, tl180): progress 0.000 all seeds, oracle agreement 0.997 (router=oracle because neither carries). Diag seed0 70s: ens0.1 cycles like R1 but grasps miss; n5 execution diverges (hand dives to tray z~0.83 and stalls) — ensemble execution is required, chunk50 alone did not fix rollout grasp despite much better offline L1 (pickup 0.105 vs R1 0.204).
- Hypothesis for R3: overview tokens (676 of 1357) let the policy shortcut on coarse overview position and dilute wrist-camera fine servoing needed for seat/yaw grasp alignment. Test: right-only camera dataset, all 385 clean episodes (233+152), chunk50 (best offline recipe), 30k steps (`train3.sh`, after quat-continuity fix on the new parquet).
- Export launched: `export_rightonly.sh` (sim-state --hands right on merged_all 385 eps, rrd shards, lerobot pack --gpu -> lerobotdata/sortpile_rightall). Render ETA ~90 min.
- If R3 also fails to grasp: next levers are (a) unfreeze-last-2 ViT phase-2 from best checkpoint, (b) combined-data (385) overview train longer, (c) execution sweep (ens coeff / n-action-steps) on the best checkpoint.

### Sat 19 Dec ~07:00 — right-only dataset exported+audited; R3 launched
- `lerobotdata/sortpile_rightall`: 385 episodes, 1,023,935 frames, state/action [8], expert_id present, cameras=[right] only. Quat continuity fix applied (99,063 state frames flipped vs fold; backup in backup_parquet/sortpile_rightall). Audit all 385: 0 failed; balance pickup 672,130 (65.6%) / left 170,730 (16.7%) / right 181,075 (17.7%); lengths mean 2660, range 2455-3645.
- R3: right-only, chunk50, window128x1 burn16, route-balance, 30k cosine, save/2500 (`train3.sh`).

### Sat 19 Dec ~08:56 — R3 (right-only) finished; screening
- R3 val@30k: route_acc 0.974 (pickup .979/left .988/right .950) — routing without overview is comparable to ROV final (0.969), though train/val route CE gap is larger (0.002 train vs 0.29 val). Pickup val L1 0.106. Curious asymmetry: left-bin val L1 0.315 vs right-bin 0.080 (opposite of R2) — likely val-split difficulty, watch in rollout.
- Screening ckpt 30000 ens0.1 seeds0-4 tl180.

### Sat 19 Dec ~09:30 — R3 rollout 0 progress; soup 0; phase-2 unfreeze launched; more data generating
- R3 screen (ens0.1 seeds0-4): progress 0.000 all; router never leaves pickup on seeds0-2 (grasp never succeeds -> oracle stays pickup, agreement 0.999 misleading). Right-only is NOT better; overview hypothesis rejected as primary cause.
- Soup R1(16k+18k+20k) screen: progress 0.000 (worse than 20k alone 0.04). Discarded.
- Extra generation w12-w17 (6x40 attempts) running on CPU for a possible combined-data run (~190 expected kept -> pool ~575 clean).
- Phase-2 test launched: resume R2@25k, --unfreeze-last-blocks 2, lr5e-5/backbone1e-5, +8k steps (`phase2_r2.sh`). Frozen DINO features may be the precision bottleneck for fisheye close-up servoing.

### Sat 19 Dec ~12:15 — shadow evaluation: ensemble lag dominates; reactive execution far more accurate
- Teacher-forced shadow (`shadow_eval.py`, R1@20k, ep0-1): executed-action error vs recorded — ens0.1: pickup xyz p50 61mm (near-grasp 97-139mm), rot p50 32-69deg. **n=1 (no ensemble): pickup xyz p50 24.5mm, near-grasp ~30mm, rot p50 ~0deg p90 ~10deg.** ens0.01 even worse than ens0.1. The temporal ensemble's lag (~10-100 steps of blended stale chunks) destroys grasp timing; the underlying first-action predictions are ~3cm-accurate (still coarse vs ~1cm seat tolerance, but workable-ish).
- Testing R1 rollout with --n-action-steps 1 (seeds0-4) and R2 likewise. Note: prescribed Phase-6 protocol uses ens0.01; final reporting will show both protocol and best-execution numbers.
- Grasp-weighted continue (R1g@26k, ens0.1 screen): progress 0.000 — weighting alone (under laggy execution) did not fix rollout.

### Sat 19 Dec ~12:45 — execution sweep done (ens0.1 best); combined-data export launched
- Execution screens R1@20k seeds0-4 tl180: ens0.1 progress 0.040 (best), ens0.3 0.000, n10 0.000 (stalls in pickup), n1 0.000 (episodes die ~1s, tracking 14.8mm — jittery replanning). Shadow: n1 first-action pickup error p50 24.5mm/near-grasp ~30mm vs ens0.1 61mm — ensemble lag hurts precision but its smoothing is needed for stable cycling; ens0.1 is the empirical sweet spot.
- Train4 decision: fresh run on combined 553 clean episodes (233+152+168), ROV cameras, chunk100 (R1's cycling recipe), window128x1 burn16, route-balance, grasp-weight 2, 35k cosine, save/2500. Export: `export_rov_v2.sh` (render 320 new eps ROV, pack old+new shards --gpu -> lerobotdata/sortpile_rightov_v2), then quat fix + audit.

### Sat 19 Dec ~13:30 — interim status (for the final report)
- Best measured so far: R1@20k (ROV, chunk100, 233 eps) with ens0.1/switch5: seeds0-4 progress 0.04 (2/50 bricks), success 0. All other runs/modes screened at 0.000 progress (R2 chunk50, R2+unfreeze, R3 right-only, R1 soup, R1+grasp-weighted continue, ens0.01/0.3, n1/n10). Placeholder best/ = R1@20k.
- Diagnosis summary: plumbing/replay verified (9/10 open-loop); router is fine (val route_acc 0.96-0.97, oracle agreement ~0.95-1.0 in rollout); failure is grasp precision (teacher-forced first-action pickup error ~25mm median, near-grasp ~30mm; ensemble lag worsens executed error to ~60mm but stabilises cycling). Chunk50 improved offline L1 (pickup 0.105) but rollout stalls; right-only routing works (0.974 val) but rollout stalls in pickup; unfreeze ViT marginal offline, rollout 0.
- Remaining plan: combined 553-ep ROV dataset (export in progress) -> R4 (chunk100, grasp-weight2, 35k) -> screen late checkpoints ens0.1 -> finalists on protocol sets A (0-19) + B (1000-1019) at ens0.01 (protocol) and ens0.1 (best execution), copy winner to best/, final report by Mon 09:00.
- Other agent's v10 work finished Fri 19:48 (v1cos 100k); GPU0 has been ours since (watcher flag long fired). GPU1 (other user's PPO) untouched throughout.

### Sat 19 Dec ~19:30 — R4b screen 0.02; R4 (553 eps) launched
- Combined v2 dataset audited clean: 553 eps, 1,478,609 frames, pickup 65.8%/left 17.0%/right 17.2% (`lerobotdata/sortpile_rightov_v2`, quat fix applied).
- R4b (fresh 35k on 233, chunk100, gw2) screen ens0.1 seeds0-4: progress 0.020 (1 brick, seed1), success 0. Val pickup L1 0.163 — no better than R1.
- R4 launched: 553 eps, chunk100, window128, route-balance, grasp-weight 2, 35k cosine (`train4.sh`). ETA ~23:15 Sat.

### Sun 20 Dec ~00:20 — R4 screen tied best (0.04); final-set evals started; diag notes
- R4@35k screen ens0.1 seeds0-4: progress 0.040 (seed1: 0.20), success 0, oracle agreement 0.994. Val route 0.981 best yet, pickup L1 0.183.
- Diag R4 seed3 (ens0.1, 90s): cycles pile->bin repeatedly, gripper closes at pile each cycle but brick never secured (oracle never carrying); router mostly stays pickup in rollout (raw argmax pickup even after close — lift never happens because grasp fails first). Overview frames show plausible descend position; fine xy/yaw alignment is the gap.
- Final evals: A-set (seeds0-19) ens0.1 for R4@35k and R1@20k; winner also B-set (1000-1019) and protocol ens0.01 A-set. Grasp-window fine-tune test planned after.

### Sun 20 Dec ~01:20 — R4 A-set ens0.1: success 0/20, progress 0.030 (6/200 bricks)
- R4@35k A-set (seeds0-19, ens0.1, switch5, tl180): success_rate 0.000, progress 0.030, oracle agreement 0.990. Per-seed progress: seed1 0.20, seeds12/14/15/17 0.10, rest 0. Router starts at bin1 then pickup on most seeds; after failed grasps it rarely re-enters bin experts (gripper-close-on-brick cue absent) — cycles continue in pickup without securing bricks.
- Grasp-window sampler implemented+verified (`--grasp-window-prob`, switches match audit routes). Fine-tune launched from R4@35k: +6k steps, grasp-window-prob 0.5, grasp-weight 4, lr 3e-5 cosine.

### Sun 20 Dec ~02:45 — image-gap check negative (no train/eval mismatch); state-noise fine-tune launched
- Image gap test (`image_gap_check.py`): replay ep0 to frame1000; live hand pose matches dataset to 0.5mm; wrist image mean|diff| 2.4/255, overview 2.9/255, best shift (0,0) both. **No rendering/alignment gap.** Combined with replay (9/10) and shadow (first-action ~25mm median), the remaining failure is closed-loop grasp precision/robustness of the learned policy itself.
- R4gw (grasp-window) screen: progress 0.020 — no gain. Discarded.
- Last training lever: state-noise fine-tune from R4@35k (+6k steps, --state-noise 0.3, grasp-weight 2, lr3e-5) for closed-loop robustness to own proprioceptive drift.

### Sun 20 Dec ~03:35 — all training levers exhausted; final evals running
- State-noise fine-tune (R4n@41k) screen: progress 0.020 — no gain. Summary of rollout screens (ens0.1, seeds0-4 unless noted): R1@20k 0.040, R4@35k 0.040 (A-set 20 seeds: 0.030, success 0/20), R4b@35k 0.020, R4gw@41k 0.020, R4n@41k 0.020, R1g@26k 0.000, R2@25k 0.000, R2p2@33k 0.000, R3@30k 0.000, soupR1 0.000. Execution: ens0.1 >> ens0.01/0.3/n1/n10 (all ~0).
- Final evals queue: R1 A-set ens0.1 (~70m), winner B-set ens0.1, winner A-set protocol ens0.01. Then best/ copy + final report.

---

## FINAL RESULTS — Sun 20 Dec 2026 (~07:00, ahead of Mon 09:00 deadline)

### Headline
- **Best checkpoint: R4@35k** (`modelv3/best/r4_035000/`, config+weights; eval JSONs alongside in `best/`).
  - A-set (seeds 0-19, ens0.1, switch-after 5, tl180): **success 0/20 (0.000), progress 0.030** (6/200 bricks sorted correctly).
  - B-set (seeds 1000-1019, ens0.1): **success 0/20, progress 0.005** (1/200).
  - A-set prescribed protocol (ens0.01): **success 0/20, progress 0.015** (3/200).
- Runner-up R1@20k A-set ens0.1: success 0/20, progress 0.020. No candidate achieved any full-episode success. The honest result is near-zero measured success with progress 0.5-3% — grasping (not routing) is the bottleneck; see failure modes.

### Dataset (scripted pathing, `sort_pile.json` unmodified after Phase 0)
- Generation: 739 attempts total (270 + 25 top-up + 204 + 240, 6-8 parallel CPU workers, nice 10), **562 kept (76%)** at 10/10 sorted, 0 missorted in kept episodes. 9 episodes quarantined for a missing sort-run label (19-run pattern, `modelv3/quarantine/`). **553 clean episodes** used for final dataset.
- `lerobotdata/sortpile_rightov` (233 eps, 619,385 frames, right+overview) and `lerobotdata/sortpile_rightov_v2` (553 eps, 1,478,609 frames, right+overview) and `lerobotdata/sortpile_rightall` (385 eps, 1,023,935 frames, right-only). All: state/action **[8]** (right hand), `observation.expert_id` present, ids frozen **0=pickup, 1=sort_to_left_bin, 2=sort_to_right_bin**.
- Label balance (v2): pickup 973,210 (65.8%), left-bin 251,337 (17.0%), right-bin 254,062 (17.2%). Episode lengths mean 2674 frames (~89 s), range 2455-3645. Audit (modelv3 `audit_pile.py`; v1 audit assumes 16-dim and crashes on 8-dim): 0 failed on all datasets after quat-continuity fix (see below).
- **Quaternion continuity fix** (important, reusable): exports fold quats to qw>=0 row-wise, flipping sign mid-trajectory at yaw~180deg (23% of pile episodes; pile grasps match arbitrary yaw). Eval env feeds continuous MuJoCo xquats. Applied per-episode sign-continuity pass to state+action in parquet (`modelv3/fix_quat_continuity.py`, backups in `modelv3/backup_parquet/`); rotations preserved exactly, post-fix flips = 0. Audit frames in `modelv3/audit_frames/`.

### Model code (all inside `top1_moe_act/modelv3/`, package `top1_moe_act.modelv3.*`)
Copy of modelv2 with: pile `expert_names` default + `label_pile`/`PILE_NAMES` (frozen ids); eval `--hands {both,right}` port from v1 (dim validation, driven env) + overview rendering via `_Overview` + `PileOracle` trace oracle + `--switch-after-bin`/`--switch-after-between-bins` debounces (runner supports them; final evals used switch-after 5 only); `--route-balance` inverse-frequency router CE (weights in cfg); `--grasp-weight` per-frame action-L1 weighting and `--grasp-window-prob` grasp-centred window sampling (both implemented, tested, no rollout gain); `audit_pile.py`, `shadow_eval.py`, `diag_rollout.py`, `replay_check.py`, `image_gap_check.py`, `soup.py` diagnostics/utilities. Architecture unchanged from modelv2 (DINOv2-S/14 frozen, 4+4 transformer, GRU temporal router, 3 experts, CVAE). **Nothing outside `modelv3/` was edited** (allowlist writes only: recordings/sortpile/**, lerobotdata/sortpile_*/**). Venvs used throughout: `.venv` sim/export, `.venv-lerobot` torch.

### Training runs (all window128x1, burn16, route-balance, cosine, bf16, seed0 unless noted)
| run | data | chunk | steps | val route_acc | val pickup L1 | screen progress (ens0.1, seeds0-4) |
|---|---|---|---|---|---|---|
| R1 | rov233 | 100 | 20k | 0.963 | 0.204 | 0.040 |
| R2 | rov233 | 50 | 25k | 0.969 | 0.105 | 0.000 (stalls) |
| R2+unfreeze2 | rov233 | 50 | +8k | 0.969 | 0.099 | 0.000 |
| R3 | right385 | 50 | 30k | 0.974 | 0.106 | 0.000 (router stays pickup) |
| R4b | rov233 | 100 (+gw2) | 35k | 0.975 | 0.163 | 0.020 |
| R1+graspw4 cont. | rov233 | 100 | +6k | 0.975 | 0.182 | 0.000 |
| **R4** | **rov553** | **100 (+gw2)** | **35k** | **0.981** | **0.183** | **0.040; A-set 0.030** |
| R4+graspwin cont. | rov553 | 100 | +6k | 0.981 | 0.181 | 0.020 |
| R4+state-noise cont. | rov553 | 100 | +6k | 0.975 | 0.181 | 0.020 |
| soup R1 16/18/20k | — | 100 | — | — | — | 0.000 |
Execution sweep (R1): ens0.1 progress 0.040 > ens0.01 0.000 (2 seeds) ≈ ens0.3 0.000 ≈ n10 0.000 (stalls) > n1 (unstable, episodes die ~1s).

### Reproduce the best eval exactly
```
PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.eval \
  top1_moe_act/modelv3/best/r4_035000 --task sort_pile --hands right \
  --episodes 20 --seed 0 --time-limit 180 --temporal-ensemble-coeff 0.1 \
  --switch-after 5 --device cuda:0 \
  --out top1_moe_act/modelv3/runs/r4_035000_ens01_A.json
```
(B-set: `--seed 1000`; prescribed protocol: `--temporal-ensemble-coeff 0.01` -> progress 0.015.) Trace PNGs/NPZs: `modelv3/traces/r4_035000_ens01_s0-19/`, `..._B/`, `..._protocol_A/` and per-screen folders. Full logs in `modelv3/logs/`.

### Top failure modes observed (diagnosed, with evidence)
1. **Grasp precision (dominant)**: policy descends to the pile with plausible xy/yaw but fingers close on air or pinch-slip; lifted-brick frames ~0-3% of rollout steps (trace oracle counts). Teacher-forced first-action pickup error ~25mm median, ~30mm near grasp (shadow_eval, n=1) vs ~1cm seat tolerance. Recorded actions replay sorted 9/10 in the same env, and live-vs-dataset images match to 0.5mm pose / ~1% pixels (image_gap_check) — plumbing/rendering/alignment are all correct; this is a learning-precision limit of BC from 233-553 scripted demos with a frozen DINO backbone.
2. **Closed-loop stall after failed grasps**: once the pile is disturbed or a grasp slips, the policy often stops switching to bin experts (router stays pickup; oracle agreement ~0.99 is agreement on *pickup*, not success) and cycles approach->close-on-air without recovery. No candidate learned retries/recovery (demos contain only successful cycles + scripted retries from clean states).
3. **Execution lag vs stability tradeoff**: temporal ensemble coeff 0.01-0.3 lags grasp timing (shadow error 60-140mm near grasp at ens0.1, worse at 0.01); reactive n=1 is precise on paper (~30mm) but jittery-unstable in rollout (episodes die in ~1s, tracking 14.8mm); n=10 stalls. Ens0.1 is the empirical sweet spot.
4. Routing is **not** the bottleneck: val route_acc 0.96-0.98 (best R4 0.981), rollout oracle agreement 0.99. Right-only routing also works (0.974) thanks to GRU memory, but its rollout grasps were worse.
Factors that did **not** help despite better offline loss: chunk50 (pickup L1 0.105 vs 0.204, rollout stalls), unfreezing ViT blocks, grasp-frame loss weighting, grasp-centred windows, state-noise, checkpoint soup, 2.4x data.

### Single most promising next step not done
**DAgger-style recovery data**: roll the current policy, and from its own visited (disturbed-pile / failed-grasp) states, record scripted-expert recoveries (the pathing player can label/recover from arbitrary hand poses if episodes are re-planned per cycle with the pile left as-is). This directly attacks failure modes 1+2 (precision under own-state distribution + recovery), which no amount of clean-demo scaling fixed here. Second candidate: reactive execution with a learned smoothing filter (train-time chunk-1 action head + temporal filtering in the runner), since shadow n=1 precision (25mm) is 2-4x better than ensemble execution but unstable open-loop.

### Compliance / handoff notes
- v10 job: never touched/killed; waited for GPU0 (it was terminated/restarted by its owner Fri afternoon: V2LW killed at 10k -> v1cos 100k finished 19:48; our export rendering started after its training exited, training after GPU-free flag). GPU1 (other user's PPO) never used.
- Demo seeds were random (not 0-19/1000+), so overlap with eval sets A/B is possible but unlikely to be exact-seed matches for most; comparisons are paired on identical sets regardless.
- No training/eval jobs left running by modelv3 at finish. `best/` holds R4@35k (winner) + R1@20k (runner-up) checkpoints with eval JSONs.
- Postscript Mon 21 Dec: corrected the stale example command in `modelv3/eval.py` docstring (was v1 `top1_moe_act.eval`/`sort_to_random`); it now shows the exact best-checkpoint A-set command (`-m top1_moe_act.modelv3.eval ... best/r4_035000 --task sort_pile --hands right ... --temporal-ensemble-coeff 0.1 ...`).
