# Pathing

Scripted demonstrations that record like `sim-record`. A plan is a list of stages in an object's own frame. The player sends those poses to the grippers, one row at a time, and writes an episode only when the task latches success (progress held at 1).

The clock, the finger servo, and the `.npz` are the ones `sim-record` writes (`state`, `setpoint`, `qpos`, `meta`), so `sim-state`, replay, and the LeRobot export read these runs unchanged. `meta.pathing` records which plan and seed produced the file. `env.make` ignores that key.

## Edit

```bash
uv run python -m pathing.editor
```

Open http://127.0.0.1:8770. Plans are the JSON files in `plans/`. The seed is drawn beside the stages. Each marker is labeled with the body it locks, so a grasp shows which brick it picked. Drag a marker to set `x` and `y`; shift-drag sets `z`. Arrow keys nudge 5 mm along the target's heading. Click a body in the list, then **Grasp** or **Release**, to insert a whole pick or place. The task's own knobs sit under the plan settings. A blank knob on `sort_to_random` means that seed draws it. **Play seed** saves the plan, runs that one seed, and plays the motion back in the room. The score is `sorted of started` (two bricks into two bins reads `0 of 2 sorted` until both rest in their own bins). A kept episode is written to the **Out** folder when the task succeeds. **Names in this seed** lists the bodies and geoms a `target` can name.

## Play

```bash
uv run python -m pathing.play pathing/plans/sort.json --out recordings/pathing --episodes 20
```

The desktop page opens on `--port` (8013). Each episode plays there. The status line names the body each hand is reaching for or holding, and the detail is the task score (`0 of 2 sorted` for two bricks), not how many episodes were kept. A success keeps recording until the hands are no longer being commanded, then saves itself. If the hands do not move for 5 seconds before a success, the episode fails and deletes itself after 1 second unless you press **Keep**. Other failures do the same. **Keep** writes the episode, including one the task did not pass. **Delete** writes nothing. `--speed 4` runs the sim four times faster than the wall clock, and `--speed 0` runs as fast as it will go. The saved rows stay on the real row clock, so replay and the export play them in real time. `--no-view` skips the page and keeps a seed on its own only when the task latches success.

Omit `--seed` and every episode draws its own seed. `--seed 4` plays seed 4 first, then random seeds, not 5, 6, 7. A seed is not repeated in the batch. A seed that times out, gets stuck, or fails prints `timeout`, `stuck`, `failed`, or `unstable`, plus the progress. With the page open, that line waits until you choose. The editor timeline draws each run from its start to when its stages finish.

## A stage

`z` is the fingertip height above the target's origin, in meters, world up. `x` and `y` are meters in the target's heading, `x` along that heading. The player measures how far the tag sits above the fingertips and adds it, so a stage does not name the gripper.

| field | meaning |
| --- | --- |
| `kind` | `object` is a free body the task judges (a brick, the cube, the box). `anchor` is a named body, or a geom such as `tape` when no body matches |
| `color` | `red`, `blue`, empty, or `same`. `same` is the color of the object this run already locked, so a later stage can aim at that color's bin |
| `target` | substring of the body or geom name. `brick` matches `brick_0`. An anchor needs a name |
| `select` | `nearest` to the hand, `first` in body order, `top` is the highest candidate (the top of a pile first), or `same` as the object the previous stage locked. A run cannot start on `same` |
| `x`, `y`, `z`, `yaw_offset` | a number, or a spread in the target's own axes. `(^0.02)` is ±2 cm. `0.01(^0.02)` is 1 cm ± 2 cm. Yaw is degrees. `(^slip)` adds the shared draw from `vary`, so the stages of one miss share it and a later plain `0` is the correction. The same seed draws the same miss |
| `yaw` | `match` turns the jaws with the target, then adds `yaw_offset` degrees. The jaws are the same turned halfway around, so the hand takes whichever of those two is closer. `fixed` uses only the offset. 0 keeps the fingers down and the lens toward +x |
| `seat` | meters the fingertips sit above the target's top face, with which face is up read from the target's pose (a brick on its side is taller over its middle than one lying flat). Replaces `z` on that stage; blank uses `z` |
| `opening` | `open`, `shut`, or an opening in radians |
| `frame` | `target` measures `x, y, z` in the body's frame. `absolute` is the fingertip in the world, in meters. `home` sends the hand back to the pose it had at the start of the episode |
| `freeze` | take the target's pose when the stage starts and hold that frame. Off, the stage keeps reading the live pose |
| `clear_of` | when choosing what to pick, skip a candidate this close, in the floor plane, to a named body. One line is `name radius`, in meters. `sort-lego` uses it so a pick ignores bricks already in a bin. It does not steer the hand |
| `expert` | `pickup`, `sort`, or empty. The hand is in that phase from this stage on, until a later stage names another. `pickup` counts as the stage starts. `sort` counts once the stage has finished (the lift done and its `hold` over) with the hand's brick still in its pads, at least 5 cm over where it was laid. So the way up, and a close on nothing, record pickup. A two-handed recording of a plan that names one stores `meta["expert_id"]`: 0 until both hands reach `sort`, then 1 if the bricks go to the bins on their own side and 2 if they cross. The pile plans record by destination instead (see `plans/sort_pile.json`): 0 pickup, 1 to the left bin, 2 to the right bin, because their cycles sort one brick at a time and need not carry opposite colors. `top1_moe_act` trains its router on it |
| `repeat` | on the run: after the last stage, mark that object tried and play the run again while another match remains. An object is only marked tried if the hand actually held it this cycle (or after three tries), so a close on a neighbor or on air is retried instead of skipping a brick that still lies there |

`speed` is how fast the setpoint moves, in m/s. `motion` `linear` holds that speed. `motion` `ease` takes the same time but starts and ends at rest, so the hand accelerates and decelerates. The hand is pulled toward the setpoint. A stage advances once the hand is within `arrive` meters and `arrive_yaw` radians, then stays there for `hold` seconds. A close counts as arrived once the hand is there: a brick between the pads stops the jaw short of shut. `grip_time` is how long the jaw takes to travel from open to shut. `seconds` is the limit for the whole episode. `fields` are the task's own knobs, such as `{"mode": "drop", "bricks": 2}`.

The pose is frozen at the start of each stage, so the descend does not chase a brick the fingers have started to move. Once a hand is gripping the locked object, a later stage also holds that snapshot: otherwise a lift follows the brick upward and never moves on.

A hand's path bows around the other gripper. The two tags stay 0.25 m apart, which keeps the grippers from meeting. A destination closer than that stays reachable, and the path still goes around instead of through.

`vary` is named spreads, one `name amount` pair. `slip 0.02` is ±2 cm. A stage uses it as `(^slip)`. Put that on the descend and the close, and write the retry's `x`, `y`, and `z` as plain numbers: the hand comes back to the target. On a brick about 5 cm across, a `y` spread inside roughly ±2 cm often still meets the pads, and one out past ±4 cm often misses. The gold dot in the editor is where this seed lands.

To take whichever brick is closest and carry it to the matching bin, leave the pick's color empty and set `target` to `brick` with `select` `nearest`. After the lift, aim at the bin with `kind` `anchor`, `target` `bin`, `color` `same`, and `select` `nearest`. `same` reads the color of the brick this run locked. The place stages after that use `select` `same` so they stay on that bin.

## Plans

| file | task |
| --- | --- |
| `plans/sort.json` | one red brick and one blue brick |
| `plans/sort-lego.json` | two bricks, repeating until each color on the tray is tried |
| `plans/sort_to_random.json` | the same grasp, on the seed's own bins |
| `plans/sort_to_random_whiff_left.json` | the left hand closes on air 6–8 cm over its brick, lifts empty, reopens and grasps again; the right holds its brick up until then |
| `plans/sort_to_random_whiff_right.json` | the same with the right hand whiffing |
| `plans/sort_pile.json` | ten dropped bricks (flat, upside down, on their sides) sorted one at a time: top brick first, fingertips seated over whichever face is up, by locked color to its bin with a spread of drop points, back above the tray under `pickup`, repeat until none remain. The left hand holds home. Drop points spread over the bin so later bricks do not land on one stack |
| `plans/sort_pile_left.json` | the same cycle on the left hand |
| `plans/pick-place.json` | the red cube onto the tape |
| `plans/box-tray.json` | the box by its right handle (`y` -0.122 m) into the tray |

Tasks the player can construct: `sort`, `sort-lego`, `sort-lego2`, `sort_to_random`, `sort_pile`, `pick-place`, `box-tray`. Each run names a hand and a `start`, in seconds. The same start on the left and the right begins both then. A later start begins at that time, whether or not another run has finished, and it can still aim at the object that hand is holding. An empty start begins when that hand is free. Both grippers are in the episode. A hand the plan never starts stays where the reset put it.

`sort` on seeds 0–4, and seed 0 of `pick-place` and `box-tray`, each kept an episode at progress 1 with these files. Other layouts are what the editor is for: change `z` or the yaw offset, save, and play that seed again.
