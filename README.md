# specialist_sim

A simulated capture rig for collecting demonstrations and evaluating
manipulation policies: grippers on their embodiment, in whatever room a task
gives them. Two tasks come with it, LEGO sorting and pick-and-place, and
demonstrations are recorded with a Quest.

## Setup

You need Python 3.14 (uv fetches it if missing), MuJoCo 3.17 or later, and a
CUDA GPU for the lenses. An env without lenses runs on the CPU.

There are two envs, neither committed (both gitignored):

- `.venv` — the sim itself, pinned exactly by `uv.lock`.
- `.venv-lerobot` — LeRobot + torch for policy eval/export. LeRobot pins
  older numpy/av/torch than the sim, so it gets its own env, pinned exactly
  by `requirements-lerobot.txt` (a frozen `uv pip freeze`). The eval scripts
  borrow mujoco/warp from `.venv` through a path bridge, so `.venv` must
  exist first.

Create both, or just one:

```bash
./scripts/setup_envs.sh          # both envs
./scripts/setup_envs.sh sim      # .venv only
./scripts/setup_envs.sh lerobot  # .venv-lerobot only (creates .venv if needed)
uv run pytest                    # sim tests, via .venv
```

The manual equivalents are `uv sync --all-extras` for `.venv` and
`uv venv .venv-lerobot --python .venv/bin/python` plus
`uv pip install --python .venv-lerobot/bin/python -r requirements-lerobot.txt`
for `.venv-lerobot`. To rebuild from scratch: `rm -rf .venv .venv-lerobot`
and re-run the script. You need uv itself
(`https://docs.astral.sh/uv/getting-started/installation/`).

The `handheld` extra adds the Quest page's socket and `sim-record`'s command
line. The `dataset` extra adds the take replay, `sim-state` and PyAV, which
films an episode or a replay.

## Checkpoints

Weights are not in git (`*.pt` and `**/checkpoints/` are gitignored; run
`config.json`/`log.jsonl`/`run.json` are kept). Where they live:

- Two-handed-sort lineage (every final/reference checkpoint from the
  `overall.md` sweep: ACT v2–v5 and Top1-MoE-ACT v7–v10) is on Hugging Face
  under [`hyzac/`](https://huggingface.co/hyzac), public, named
  `twohandedsort<variant>_<act|moe>_<step>k` — e.g.
  `hyzac/twohandedsortv5_act_200k`, `hyzac/twohandedsortv7_moe_40k`,
  `hyzac/twohandedsortv10v1cos_moe_90k`. ACT repos load from the hub
  directly; MoE repos hold `model.pt` + `config.json`, so
  `snapshot_download` one and pass the folder to `top1_moe_act.eval`.
- The modelv3 right-hand sort checkpoints `best/r1_020000` and
  `best/r4_035000` are local-only under `top1_moe_act/modelv3/best/`
  (~1 GB each). Their configs are in git; retrain with
  `top1_moe_act/modelv3/train.py` (see `top1_moe_act/modelv3/WORKLOG.md`),
  or copy the folders off the training machine.
- Older ACT checkpoints also exist as `kavin734/twohandedsort*_act`.

## Watch a policy

This is the trained pickup: the right gripper on a UR5, over the red block on
the sorting desk. The checkpoint is
`kavin734/redblocksim_act_20261202_104519`. LeRobot lives in its own env,
because it pins older packages than the sim.

Once, from the repo root (see Setup):

```bash
./scripts/setup_envs.sh lerobot
```

Hugging Face has to be logged in as whoever can read the checkpoint
(`hf auth login`). Then:

```bash
PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.eval \
  kavin734/redblocksim_act_20261202_104519 \
  --task sort --view --episodes 3 --time-limit 30
```

`--task` is `sort`, `sort-lego`, `sort-lego2`, `sort_to_random`, or
`pick-place`. `sort-lego` takes `--mode drop|pile` and `--bricks`;
`sort-lego2` takes `--bricks`. `--floating` drops the arm and flies the
gripper by itself. Leave it off to keep the UR5.

Open `http://localhost:8013`. The right gripper starts with its fingers down
and its jaws open, `--gap` above object `--target` (8 cm above the red brick,
by default), and the arm tracks the policy from there. `--no-hover` starts
from the task's own hand pose instead. Drag to orbit the desk.

| Button | What it does |
| --- | --- |
| Pause / Play | freezes the clock, or lets it run |
| Reset | same seed, back to the start |
| Next | the next seed, at the start |
| Stop | closes the server |

Port 8012 is the Quest recorder. `--port` moves the playback if 8013 is taken.

Without `--view` the same command is headless and prints one line per seed.
On `sort`, success is both bricks in their bins, so a pickup policy stays at 0
there. The wrist image is what the policy sees; `--instruction` defaults to
`pick up the red block`. `sort_to_random` rebuilds the room for each seed, so
it runs one env at a time.

A local checkpoint directory works in place of the hub id.

## The lenses

A hand's camera is drawn through one of its two lenses. A `Lens` carries the
MEI intrinsics in units of the image width (`params`), the disc it keeps
(`mask_radius`) and its seat on the gripper base. `Lens()` is the rig's own, and
`Cfg(lenses={"right": measured})` swaps one in. Every lens fires at
`shutter.CAMERA_HZ` on its own clock and is traced `Cfg.image_size` pixels
across, black outside its disc. Each pixel averages `Cfg.supersample` by
`Cfg.supersample` rays; the default 2 is the robot's 720 px frame halved.

## The env

```python
from specialist_sim.env import Cfg, Env, hold
from specialist_sim.tasks.pick_place import PickPlace

env = Env(PickPlace(), Cfg(driven=("right",)), num_envs=8)
observation, info = env.reset(range(8))
observation, info = env.step(hold(observation.state[:, -1], 16))
```

A hand is eight numbers: its base tag's position in the room, a `wxyz`
quaternion, and its opening, the right finger's angle negated, as the servo
reads it. The fingers are coupled, so it differs negligibly from the dataset's
opening, `(left - right) / 2`. Every array has a leading `num_envs` axis.

| field | shape | meaning |
| --- | --- | --- |
| `observation.row` | `(num_envs, rows)` int64 | the rows this step spanned |
| `observation.state` | `(num_envs, rows, driven, 8)` | each driven hand at each row |
| `observation.image` | `(num_envs, lenses, size, size, 3)` uint8 | each lens's newest frame |
| `observation.body` | `(num_envs, lenses, size, size)` int32 | the highest-numbered body each pixel's rays struck, `-1` for none |
| `observation.capture_row` | `(num_envs, lenses)` int64 | the row each frame is filed under |
| `action` | `(num_envs, chunk_size, driven, 8)` | the action chunk the driven hands follow |

`observation.state` and `action` follow the `Cfg.driven` order of hands, and
the lens axes the `Cfg.image_hands` order; everything else is in `HANDS` order.

`Cfg` holds the `clock`, the `embodiment`, the `lenses`, the `image_size`, the
`supersample`, the `finger` servo's stiffness and damping, the `camera_latency`
(0.12 s, the sensor's own delay), the `driven` hands, the `image_hands` and
`autoreset`. A hand not driven holds where it was last sent.

A reset lays each env from its seed, or from a `Start`. A reset and every step
return the observation and an `info` dict of `(num_envs,)` arrays:

| key | meaning |
| --- | --- |
| `labels` | the task's labels by name, the latched ones held once true |
| `counts` | the task's counts by name |
| `progress` | how far the task has come, 0 to 1 |
| `success` | progress has held at 1 for `Task.dwell` seconds, latched |
| `unstable` | MuJoCo reset the env for want of a finite state, latched |
| `tracking_error` | the largest gap between a driven hand and its setpoint |
| `done` | `success`, `Verdict.failed`, or `unstable`; evaluation owns the time limit |
| `seed` | the seed of the layout actually laid |

`Cfg.autoreset` opens seed + 1 in an ended env as its next step starts, hands
where they stand. It is on by default; a reset before that step cancels it.

`env.rows(env_idx)` hands one env's rows of the last step to a recorder,
`env.trace(qpos)` draws every lens at recorded coordinates, and
`env.describe()` is the env as JSON, which `env.make(meta, **cfg)` stands again.

### Time

Time is counted in rows. A physics step is `PHYSICS_DT`, 1/1200 s, and `Clock`
fixes every other rate as a whole number of the next finer one:

| field | default | meaning |
| --- | --- | --- |
| `per_row` | 12 | physics steps in a row: 100 Hz rows |
| `per_action` | 2 | rows in one action of a chunk: 50 Hz actions |
| `per_step` | 10 | rows in a control step: 10 Hz steps |

A control step executes the first `n_action_steps` actions of a chunk, five by
default. `hold` builds a chunk that stays put, and `ROWWISE` is one row a step,
for a hand that follows a person live.

### The embodiment

`Cfg.embodiment` names the class that holds both hands up. The default,
`Floating`, flies each gripper on a massless free joint and pulls it toward its
setpoint with six impedance actuators. Another embodiment implements
`embodiment.Embodiment`; `tests/fixtures/gantry.py` is one.

### The task

A `Task` is a frozen dataclass whose fields an episode records. `spec` builds
its room, `draw` lays an episode from a seed, and `judge` turns the `Objects` of
every env into a `Verdict`: its progress, whether it failed, labels and counts.
The goal holds where progress is 1; `Task.dwell` is the seconds it must hold
before success latches. `Task.latched` names the labels held once true.
`Task.fails` names, by object, the geom name prefixes that `Objects.failed`
reports it touching. `Task()` is the lit empty room.

## Physics

One set of solver and contact settings applies to every room: `IMPRATIO`,
`SOLREF` and `SOLIMP`, in `env.py`.
`tests/test_physics_settings.py` holds them to what they are for.

## Evaluation

`eval.eval_policy(env, policy, seeds, time_limit)` runs one episode per seed on
a `Policy`, each for `time_limit` seconds counted in whole control steps, at
least one, keeping every env busy. `eval.summary` reports `success_rate`,
`progress`, `unstable_rate`, a rate for each label, `time_to_success` in seconds
and `tracking_error`, beside the `time_limit`, `n_episodes`, `env.describe()`
and a `revision` that hashes the compiled model, the description and the
source. A rollout is deterministic: the same seeds give the same outcomes.

## Recording demonstrations

```bash
uv run --extra handheld sim-record sort-lego --out ~/recordings/NAME
uv run --extra handheld sim-record pick-place --out ~/recordings/NAME

or in this case

uv run --extra handheld sim-record box-tray --out recordings/testing --cert recordings/certs/cert.pem --key recordings/certs/key.pem
```

Each task is a subcommand and its fields are its flags, `sim-record sort-lego --mode pile`.

1. Connect the headset over USB; the run keeps `adb reverse tcp:8012 tcp:8012`

   in place. Over Wi-Fi, serve with `--cert` and `--key`.
2. Open `http://localhost:8012` in the headset's browser. The same address on

   this machine shows the scene and the status.
3. Press **Enter VR** or **Enter AR**. Each gripper rides its controller, held

   by its handle.

The left controller starts and the right one ends.

| Action | Quest |
| --- | --- |
| Close the jaws | Trigger |
| Paused: record | X |
| Recenter the scene in front of the head | Y |
| Recording: keep the episode, lay a new layout, pause | A |
| Recording: drop the episode, record a new layout | B |

An episode that ends on its own is kept, less its last `--cut` seconds if it
failed, and the next layout follows. One without progress is never kept.

The fingers run on `xr.FINGER`, a servo critically damped at 25 Hz for a
demonstrator's grip.

### Episodes

`<name>.npz` (`episode.py`) holds, per row, the `timestamp`, the hands as they
stood (`state`), the setpoints they chased (`setpoint`) and `qpos`, and a JSON
`meta` that `env.make` stands the env again from. No image is
stored. `episode.joined` puts an episode's steps end to end.

```bash
MUJOCO_GL=egl uv run --extra dataset sim-render ~/recordings/NAME/EPISODE.npz --out video.mp4
```

films an episode: an overview of its scene beside each hand's wrist lens.

```bash
uv run --extra dataset sim-state ~/recordings/NAME/*.npz --output-dir ~/dataset_sim --hands both
```

writes each episode as the state layer specialist's `scripts/state.py` writes
for a capture, `<output-dir>/state_s<scale>_r<f_row>/<name>.rrd`. An image is
`--image-size` pixels across, 360 by default, and `scale` is 2880 over it.
`--hands` picks `left`, `right` or `both`, `right` by default. Each written hand
takes its rank in left, right order as its slot. Each lens fires at 29.97 Hz:
`cam00` from time 0, a later slot at an offset drawn from the episode's name.
`sim-state` traces each frame at the row nearest its shutter, its `capture_row`.
Each pixel averages `--supersample` by `--supersample` rays, 8 by default, and
each image is black outside the rig's disc.

```bash
uv run --extra dataset python -m specialist_sim.scripts.rrd_export \
  ~/dataset_sim/state_s8_r100/*.rrd --out ~/dataset_export
```

writes each `.rrd` as `<name>.<camera>.mp4` for every camera in it, and
`<name>.parquet`, one row a frame of `--hand`. A row holds `timestamp`,
`frame_index`, `capture_row`, and every gripper in the recording, each
`x y z qw qx qy qz opening`. One gripper keeps those names. Both are
`left_*` then `right_*`, so the hands are not folded into one action.
`action_*` is that same state at the next frame; the last frame holds still.
`--hand` is `right` by default and only chooses which camera's frames the
rows follow. A gripper film is `left` or `right`. The desktop camera from
`sim-state-overview` is `overview`. `sim-state` stores only the hands
`--hands` names, `right` by default, so a file from that run has the one
right-wrist film.

```bash
./scripts/setup_envs.sh lerobot  # once; freezes into .venv-lerobot from requirements-lerobot.txt
PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.lerobot_export \
  ~/dataset_export --out ~/dataset_lerobot --task "pick up the cube"
```

packs those episodes into one LeRobot dataset. `observation.state` and `action`
are one gripper's eight numbers, or both grippers' sixteen (`left` then
`right`), quaternion `wxyz`. Each film is `observation.images.<camera>`. A
lone `<name>.mp4` from an older export is `observation.images.right`. LeRobot pins an older numpy and av than this repo, so that install
stays in `.venv-lerobot`. `--task` is the sentence stored on every frame.
`--push` uploads the finished dataset to the hub. `--repo-id` is then
`namespace/name`, and `--private` makes the repository private. With no paths,
in a terminal, the script lists the export folders it finds. The folder you
pick is packed whole, every episode in it.

## The LEGO sorting task

```python
from specialist_sim.env import Cfg, Env
from specialist_sim.tasks.sort_lego import SortLego

env = Env(SortLego(bricks=1), Cfg(driven=("right",)), num_envs=32)
observation, info = env.reset(range(32))
```

A desk with a tray, a red and a blue AkroBin 30210, and twelve 2 x 4 bricks.
A layout, `drop` (the task) or `pile`, puts 1 to 8 bricks on the tray and parks
the rest in their bins. A brick is sorted once it rests in its color's bin, let
go of, missorted in the other, or lost below the desk. `info["counts"]` holds `started`, `sorted`,
`missorted`, `on_tray` and `lost`; success is every started brick sorted. A
missorted brick ends the episode, as does one touching the desk top, the floor
or the other color's bin.

## The pick-and-place task

```python
from specialist_sim.env import Env, Start
from specialist_sim.tasks.pick_place import PickPlace

env = Env(PickPlace())
observation, info = env.reset([0])
env.reset([0], start=Start(hands, cube))   # hands (2, 8); cube (1, 7)
```

A cube starts off a tape target on the desk and is won when it rests on the
tape, let go of, for half a second. It is lost once it falls off the desk.
`info["labels"]` carries `picked`, latched.

## Replaying a recorded take

With the `dataset` extra, `take.Take` reads a solved session and drives the
hands of an empty room from it. `sim-replay` films each simulated view over the
footage it came from and prints how closely the hands tracked the solve:

```bash
uv run --extra dataset sim-replay \
  --dataset ~/dataset_0903 --session 20260903_030121_IAQEB2601UVVAJ \
  --layer state_s12_r100 --out overlay.mp4
```
