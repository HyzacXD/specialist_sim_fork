"""Record drop-recovery episodes: a held brick drops with the gripper shut.

    uv run python -m pathing.record_drop_recovery \
      pathing/plans/sort_to_random_droprecovery_right.json \
      --speed 0 --episodes 100 --out recordings/<folder>/

This is ``pathing.play`` with one intervention. The plans from
``pathing.make_drop_plans`` grasp and lift a brick for real (both hands in
sort), shift it at carry height, then return above the *fallen* brick,
reopen low, re-grasp, and sort. What the plan cannot do is make the held
brick let go: offset grasps, yaw twists, bumping the other brick, and
velocity impulses all hold firm against the pads in this sim (the natural
policy slip being mimicked was a defective grasp under closed-loop
control, which scripted playback does not reproduce).

So during the shift stage this recorder teleports the held brick a short
distance straight down, just clear of the pads, zeroes its velocity, and
lets physics drop it the rest of the way onto the tray. The recorded
gripper command/state stays shut from the grasp until the reopen stage
low above the fallen brick -- the drop is external, exactly as when a
brick slips out of a closed gripper, and there is no open-at-height action
for a policy to imitate.

Screen the recordings like the whiff-height ones: discard episodes whose
dropping-hand max z exceeds 1.10 (sky episodes). Episodes where the
teleported brick nevertheless ends up on the desk fail in the player and
are dropped automatically headless (with ``--view`` you keep/delete).
"""

import argparse
from pathlib import Path

import numpy as np

import pathing.play as play
from pathing.plan import load as load_plan
from pathing.play import run_seeds
from specialist_sim.gripper import HANDS


class _DropPlayer(play.Player):
  """Play a drop-recovery plan, teleporting the held brick down at the shift."""

  hand: str = "right"
  teleport_down: float = 0.08

  def __init__(self, *args, **kwargs) -> None:
    super().__init__(*args, **kwargs)
    self._fired = False

  def command(self, env, dt: float) -> np.ndarray:
    sent = super().command(env, dt)
    if self._fired or "shift with brick" not in self.stage_name:
      return sent
    hand = HANDS.index(self.hand)
    objects = env.objects()
    names = [env.model.body(int(body)).name for body in env._object_bodies]
    held = [
      i
      for i, name in enumerate(names)
      if name.startswith("brick_") and objects.held[0, i]
    ]
    if not held:
      return sent
    hand_pos = self.sent[hand, :3]
    brick = min(held, key=lambda i: float(((objects.poses[0, i, :3] - hand_pos) ** 2).sum()))
    if objects.poses[0, brick, 2] < objects.laid[0, brick, 2] + 0.05:
      return sent  # not aloft yet; try again next row
    body = int(env._object_bodies[brick])
    joint = int(env.model.body_jntadr[body])
    qpos = int(env.model.jnt_qposadr[joint])
    dof = int(env.model.jnt_dofadr[joint])
    env.sim.qpos[0, qpos + 2] -= self.teleport_down
    env.sim.qvel[0, dof : dof + 6] = 0
    self._fired = True
    print(
      f"  dropped {names[brick]}: teleported down {self.teleport_down:.2f} m "
      f"at {self.clock:.1f}s (gripper stays shut)",
      flush=True,
    )
    return sent


def _infer_hand(plan_path: Path) -> str:
  for run in load_plan(plan_path).runs:
    if run.name.endswith("drop recovery"):
      return run.hand
  raise SystemExit(f"{plan_path} has no 'drop recovery' run to drop a brick from")


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("plan", type=Path, help="a drop-recovery plan JSON file")
  parser.add_argument(
    "--out", type=Path, required=True, help="folder the kept episodes are written to"
  )
  parser.add_argument("--seed", type=int, default=None, help="play this seed first")
  parser.add_argument("--episodes", type=int, default=1)
  parser.add_argument(
    "--hand",
    choices=HANDS,
    default=None,
    help="hand whose brick drops; default: the plan's drop-recovery hand",
  )
  parser.add_argument(
    "--teleport-down",
    type=float,
    default=0.08,
    help="meters to teleport the held brick down, clear of the pads (default 0.08)",
  )
  parser.add_argument(
    "--view",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="open the desktop page and ask Keep or Delete after each episode",
  )
  parser.add_argument("--port", type=int, default=8013)
  parser.add_argument("--min-seconds", type=float, default=0.0)
  parser.add_argument(
    "--speed",
    type=float,
    default=1.0,
    help="simulation seconds per wall second with the page open; 0 as fast as possible",
  )
  args = parser.parse_args()
  if args.episodes < 1:
    raise SystemExit("--episodes is at least 1")
  if not args.teleport_down > 0:
    raise SystemExit("--teleport-down is positive")
  _DropPlayer.hand = args.hand or _infer_hand(args.plan)
  _DropPlayer.teleport_down = args.teleport_down
  play.Player = _DropPlayer
  run_seeds(
    args.plan,
    args.out,
    args.seed,
    args.episodes,
    view=args.view,
    port=args.port,
    min_seconds=args.min_seconds,
    speed=args.speed,
  )


if __name__ == "__main__":
  main()
