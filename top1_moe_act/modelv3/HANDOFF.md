# Handoff prompt — sort_pile (right-hand only), weekend run

Copy everything between `BEGIN PROMPT` and `END PROMPT` to a fresh agent.

---

BEGIN PROMPT

You are taking over a job with a hard deadline: **Monday 21 Dec, 09:00 local time**.
Today is Friday 18 Dec, ~15:00. Your mission: **train a model that sorts the
`sort_pile` task, right hand only, and maximize its measured success rate by the
deadline.** Scripted pathing demos already exist; your job is to verify them,
generate a dataset, build your own model code in your own folder, train, evaluate
honestly, iterate on what doesn't work, and leave a complete results log.

This is a recursive-improvement handoff: the previous agent (and the human) set
this up for you. Improve on their work, document everything, and leave the next
agent a better starting point than you found.

## Hard rules (non-negotiable)

1. **Workspace: `top1_moe_act/modelv3/` is yours.** All new code, configs, logs,
   runs, traces, and summaries go there (subfolders below). Do not edit existing
   files outside it, except the allowlist in rule 2. In particular do NOT modify:
   `top1_moe_act/model.py`, `config.py`, `phase.py`, `eval.py`, `train.py`,
   `runner.py`, anything in `modelv2/`, `src/specialist_sim/**`, `pathing/**`
   (except rule 2), `tests/**`, or existing `runs/`, `recordings/`, `datasets/`,
   `lerobotdata/` contents. Other people's work and a running training job depend
   on these files. If you think an outside file must change, stop, write why in
   WORKLOG, and work around it inside modelv3.
2. **Allowlist outside modelv3** (write-only, new artifacts only):
   `recordings/sortpile/**`, `lerobotdata/sortpile_right/**`, and — only if
   Phase 0 verification fails — tweaks to `pathing/plans/sort_pile.json`
   (document every tweak + before/after seed results in WORKLOG).
3. **A v10 training job is running right now. Never kill, pause, renice, or
   starve it.** It is `top1_moe_act.modelv2.train` (pid changes; find it with
   `ps aux | grep modelv2.train`), writing to
   `top1_moe_act/runs/twohandedsortv10_v2_long/`, log tail in
   `top1_moe_act/runs/twohandedsortv10_pipeline.log`. It uses GPU0 (`cuda:0`).
   GPU1 belongs to another user's PPO job (26 GiB, 100%) — never touch it.
   Your training waits until v10 finishes (see Phase 5). Demo generation
   (CPU sim) may run alongside it.
4. **Venv rule (user-set, always): before running any Python, check which venv
   exists and use it.** This repo has `.venv` (sim: mujoco/pathing/sim-state/
   exports) and `.venv-lerobot` (torch/lerobot: audit/train/eval). Never use
   system `python3`. Two-dot imports need `PYTHONPATH=.:src`.
5. **Expert label ids are frozen semantics.** `0=pickup, 1=sort_to_left_bin,
   2=sort_to_right_bin` for pile data (see `label_pile` in
   `top1_moe_act/phase.py`). Never remap these numbers anywhere. The old
   sort_to_random ids (`1=sort_uncrossed, 2=sort_crossed`) belong to a different
   task/dataset — don't mix the two label spaces in one training run.
6. **Log everything in `top1_moe_act/modelv3/WORKLOG.md`** (already created —
   append timestamped entries, never rewrite history). Every command you run
   that matters, every result, every decision and why. If it isn't in WORKLOG,
   it didn't happen. By the deadline WORKLOG must contain a final results
   section even if a training job is still running.
7. Long jobs run in background with output to `modelv3/logs/<name>.log`
   (`nohup ... > log 2>&1 &`), then poll. Keep the single best checkpoint safe:
   copy it to `modelv3/best/` plus its eval summary JSON as soon as it wins.

## State of the world (verified Fri 18 Dec ~15:00 — re-verify, don't trust blindly)

- Pathing for the pile exists and was trial-verified: `pathing/plans/sort_pile.json`
  (right hand cycles; top-brick-first; face-aware seat depth 0.012 m over the top
  face; drop-point spread over the bin; return-to-tray labelled `pickup`; bounded
  grasp retries). Seeds 0–9: **8/10 fully sorted 10/10**, failures 8/10 and 6/10
  sorted; ~85–95 s of sim per episode; raw episode ≈ 4.4 MB. A saved episode's
  `meta["expert_id"]` runs alternate `0,1/2,0,…` as designed. Tests:
  `tests/test_pathing.py` pile tests pass.
- `top1_moe_act/eval.py` (v1 only) already has `--hands {both,right}` (default
  `both`): `right` requires an 8-dim checkpoint and drives only the right gripper.
  `modelv2/eval.py` does NOT — if you base modelv3 on modelv2, port the flag
  into your copy (inside modelv3) with the same semantics: default `both`,
  dim validation against the flag, clear refusal messages.
- Training is dim-generic: `train.py` (v1) and `modelv2/train.py` both build
  `state_dim`/`action_dim`/`camera_keys` from dataset features. An 8-dim
  right-only dataset therefore trains an 8-dim model with no architecture edits.
  Cameras = all `observation.images.*` in the dataset, ranked left<right<overview.
- Pipeline shape (from `top1_moe_act/pipeline.md`):
  pathing.play → `.npz` recordings → `sim-state` (state layers) →
  `rrd_export_threads` → `lerobot_export_threads` → LeRobot dataset →
  `audit` → `train` → `eval`. `sim-state` takes `--hands {left,right,both}`
  (default `right`!) and `--supersample` (pipeline uses 2).
- Disk: 403 GiB free at last check (88% used) — check before bulk generation;
  delete only your own failed intermediates, never anyone else's folders.
- Eval time limit: pile demo episodes run ~85–95 s, so eval needs
  `--time-limit 180` (the 45 s default suits sort_to_random, not the pile).

## Phase 0 — verify the pathing (do this first, ~30 min)

1. `PYTHONPATH=.:src .venv/bin/python -m pytest tests/test_pathing.py -k pile -q`
   and `tests/test_top1_moe_act_phase.py -q` — must pass.
2. Re-run 5 fixed seeds headless through the plan, e.g. one episode per seed:
   `PYTHONPATH=.:src .venv/bin/python -m pathing.play pathing/plans/sort_pile.json
   --out /tmp/pile_check --seed <N> --episodes 1 --no-view` for N in 0..4.
   (--no-view keeps successes only; note kept/total per seed.)
   Expect ≥4/5 kept at 10/10 sorted. Inspect one kept `.npz`: counts
   `sorted=10`, `meta["expert_id"]` alternates 0/1/2, no `missorted`.
   If success < 3/5: stop, diagnose (which bricks/faces fail — flat vs upside-down
   vs on-side), tune only `sort_pile.json` knobs (seat, hover heights, bin drop
   spread), retest, log before/after. Do not proceed on a broken plan.
3. Log Phase 0 results (per-seed outcome) in WORKLOG.

## Phase 1 — generate recordings (`recordings/sortpile/`)

```
PYTHONPATH=.:src .venv/bin/python -m pathing.play pathing/plans/sort_pile.json \
  --out recordings/sortpile --episodes 250 --no-view
```
(~80% keep rate observed → target ≥150 kept successes. Run in background, log to
`modelv3/logs/gen1.log`. `--seed` omitted = random seeds, no repeats in batch.)
Monitor: kept count, disk (`df -h .`, `du -sh recordings/sortpile`), and that the
v10 job is unaffected. If wall-clock per episode is much worse than ~20 s, log it
and reconsider the episode target — a smaller clean dataset beats a rushed one.

## Phase 2 — export an 8-dim right-only dataset (`lerobotdata/sortpile_right/`)

Mirror `pipeline.md`, with `--hands right` at the sim-state step so the dataset
state/action are 8-dim (right hand only). Camera set is whatever the export
produces — record it; **right + overview is preferred** if the export offers it
(overview shows carried-brick colour to the router), right-only is acceptable.

```
.venv/bin/sim-state recordings/sortpile/*.npz --output-dir <state_out> --hands right --supersample 2
.venv/bin/python -m specialist_sim.scripts.rrd_export_threads <state_out>/*/*.rrd --out modelv3/export_tmp/ --recordings recordings/sortpile
PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.lerobot_export_threads \
  modelv3/export_tmp/ --out lerobotdata/sortpile_right --task "sort the pile into the matching bins"
```
Verify each flag with `--help` first (in the correct venv). Then verify the
dataset: `meta/info.json` shows `observation.state [8]`, `action [8]`,
`observation.expert_id` present, cameras as expected; episode count = kept count.
If dims come out 16 despite `--hands right`, stop and fix the export invocation —
do not paper over it by slicing tensors downstream.

## Phase 3 — audit

```
PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.audit lerobotdata/sortpile_right --frames modelv3/audit_frames
```
Record in WORKLOG: episodes/frames, expert-id distribution (pickup vs bin-left vs
bin-right balance), episode length range, any audit warnings. Imbalanced router
labels (e.g. one bin rarely chosen because seeds drew few of that colour) are
expected — note them; they inform sampling expectations, not a reason to stop.

## Phase 4 — build modelv3 (copy of modelv2, inside your folder only)

```
cp -r top1_moe_act/modelv2 top1_moe_act/modelv3/pkg   # or work directly in modelv3/ if cleaner
```
(Decide one layout, log it; keep imports working as `top1_moe_act.modelv3...`
or adjust inside your copy only — never edit `modelv2/` to suit yourself.)
Changes to make in YOUR copy:
- `eval.py`: port v1's `--hands {both,right}` (default `both`, dim validation,
  single-hand driven env + action reshape). Add a pile destination oracle for
  traces: right hand holding a lifted brick → expert by that brick's colour vs
  bin sides (port the logic of `label_pile` + `PhaseOracle`’s held-brick read;
  ids 0/1/2 only).
- `phase.py` (your copy): add `label_pile`/`PILE_NAMES` mirroring v1’s pile
  semantics exactly (ids above), used by your copy's oracle/trace naming.
  Change nothing about crossed/uncrossed in your copy either — frozen means frozen.
- `config.py` (your copy): default `expert_names` to the pile names.
- Smoke-test BEFORE any real training: build a random 8-dim checkpoint from your
  config, run your eval `--task sort_pile --hands right --episodes 1
  --time-limit 5` (success 0 is fine — plumbing is the test), and confirm the
  refusal when the flag/dims mismatch. Log outputs.

## Phase 5 — wait for v10, then train

Poll: `ps aux | grep modelv2.train`, `nvidia-smi`, tail of
`twohandedsortv10_pipeline.log`, newest checkpoint step in
`runs/twohandedsortv10_v2_long/checkpoints/`. Start pile training only when the
v10 train process has exited and GPU0 memory is free. If v10 is still running at
**Sun 20 Dec 12:00**, log a decision: either (a) run a reduced pile training
concurrently on GPU0 only if free memory clearly allows it without touching
v10's allocations, or (b) accept the shorter schedule and shrink steps/batch.
Never kill or suspend v10; never use GPU1.

Training attempts (each: own folder `modelv3/runs/<name>/`, log in
`modelv3/logs/`, entry in WORKLOG with exact command + seed):
1. **Baseline**: fresh train on `lerobotdata/sortpile_right`, frozen backbone,
   v10-style recipe (`--steps 100000 --window-frames 32 --windows-per-step 2
   --burn-in 8`, defaults otherwise). Adjust windows-per-step/batch to your
   dataset size if needed and log why.
2. **Router robustness**: `--router-state-dropout 0.5 --state-noise 0.1`
   (the recipe that helped the v7 continuation).
3. **Phase 2**: `--resume <best> --unfreeze-last-blocks 2`, fewer steps.
4. **Camera ablation** (if time): right-only vs right+overview dataset variants.
5. Anything else promising (chunk size, lr, route-weight) — one change at a time,
   always against the same eval protocol so comparisons mean something.

## Phase 6 — evaluate honestly, pick the best

Fixed protocol for every candidate (from `modelv3/` code, `.venv-lerobot`):
```
PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.eval <ckpt> \
  --task sort_pile --hands right --episodes 20 --seed 0 --time-limit 180 \
  --temporal-ensemble-coeff 0.01 --switch-after 5 --trace modelv3/traces/<name>_s0 \
  --out modelv3/runs/<name>/eval_s0.json
```
- Primary set A: seeds 0–19. Finalists also on set B: `--seed 1000` (20 eps).
  (Demo seeds were random, so overlap with A/B is possible — say so in WORKLOG;
  relative comparisons on identical sets still rank models correctly.)
- Rank by **success_rate**, tie-break **progress**. Copy the winner (config +
  weights + eval JSON) to `modelv3/best/` immediately.
- If everything scores ~0 success: don't just train longer. Diagnose from traces
  (wrong bin? grasp failures by face kind? router flip-flopping at lift? time
  limit?), try the targeted fix (more data, different camera set, router dropout,
  ensemble/switch-after at eval), and log the failure analysis. A well-diagnosed
  0 with progress numbers beats a lucky fluke.

## Phase 7 — final report (by Mon 21 Dec 09:00, hard deadline)

Complete the WORKLOG final section: dataset (episodes kept/generated, cameras,
dims, label balance), final model code location + what changed vs modelv2,
training runs table (name, steps, key hyperparams, eval A/B success+progress),
best checkpoint path + exact eval command to reproduce it, trace plots location,
top failure modes observed, and the single most promising next step you did NOT
get to. Also leave a short summary message for the human in chat. If a training
job is still running at the deadline, record its pid, log path, and the command
to resume/evaluate it — then stop cleanly.

Milestones: Phase 0–1 done by Sat morning; dataset exported+audit by Sat midday;
modelv3 smoke-tested by Sat evening; baseline training launched as soon as GPU0
is free; at least one full A-set eval by Sun evening; final report by Mon 09:00.

END PROMPT

---

## Maintainer notes (not part of the prompt)

- Prompt written Fri 18 Dec ~15:05, based on live checks: v10 = modelv2
  continuation to 100k launched 15:00 (pid/log in WORKLOG), GPU1 is another
  user's job, 403 GiB disk free.
- The prompt deliberately routes all code changes into `top1_moe_act/modelv3/`
  so the running v10 model and shared files cannot be affected.
- Current state snapshot lives in `WORKLOG.md` next to this file.
