"""Generate true drop-recovery plans from the whiff-height plans.

Run from the repo root:

    .venv/bin/python -m pathing.make_drop_plans

Writes ``pathing/plans/sort_to_random_droprecovery_{left,right}.json``.

Why a new plan: in every v8 episode the global label sequence is
``pickup -> sort -> pickup`` (the final pickup is the return-home tail).
The whiff-height plans only *extend* the initial pickup: the whiffing hand
never holds a brick, so the label never regresses after sort was reached.
At rollout time a brick that slips mid-carry (and falls on the table)
therefore has no training analogue and the router stays in sort.

These plans fix that. The dropping hand really grasps and lifts its brick
(both hands in sort), carries it a short shift at carry height, and the
brick then drops *without the gripper opening* -- the drop is external, so
the policy never sees "open at carry height" as the cause. The hand stays
shut through the return and lowering, opens only low above the *fallen*
brick (``select=same``, so the target tracks where it landed), re-grasps,
and backs up. Per-hand expert tags walk ``pickup -> sort -> pickup ->
sort``, so the stored global labels are ``0 -> sort -> 0 -> sort -> 0``.

The external drop itself is not in the plan: play motions cannot make a
held brick slip (offset grasps, yaw twists, bumps and velocity impulses
all hold firm in this sim), so recording must go through
``pathing.record_drop_recovery``, which teleports the held brick just
below the pads during the shift stage and lets physics drop it the rest
of the way. The recorded gripper command/state stays shut throughout.

Record with e.g.::

    uv run python -m pathing.record_drop_recovery \
      pathing/plans/sort_to_random_droprecovery_right.json \
      --speed 0 --no-view --episodes 100 --out recordings/<folder>/

Then screen like the whiff-height recordings: drop episodes whose whiff
hand's max z exceeds 1.10 (the gripper pinched the brick on the way down
and the frame-target stages compound height; see ``pathing.play``).
"""

import copy
import json
from pathlib import Path

PLANS = Path(__file__).parent / "plans"

# (whiff source plan, output plan, dropping hand)
VARIANTS = (
  (
    "sort_to_random_whiffheight_right.json",
    "sort_to_random_droprecovery_right.json",
    "right",
  ),
  (
    "sort_to_random_whiffheight_left.json",
    "sort_to_random_droprecovery_left.json",
    "left",
  ),
)

# To-bin starts, dropping hand first. The drop sequence (real grasp, shift,
# fall, return, re-grasp) finishes its back-up at ~8s -- earlier than a
# whiff recovery (~11.5s) -- and both hands then hold still until the to-bin
# runs begin; past 5s still the player ends the episode idle, before the
# scheduled start. 9.5s lands just after back-up; if a slow seed is still
# backing up, the to-bin run simply takes the hand over (its first stage
# re-acquires the held brick). The other hand follows 7.45s later, as in
# the whiff plans, while the dropping hand bins its brick.
TO_BIN_STARTS = {"drop": 9.5, "other": 16.95}


def _stage(template: dict, **changes) -> dict:
  stage = copy.deepcopy(template)
  stage.update(changes)
  return stage


def _expert_walk(stages: list[dict]) -> list[str]:
  """Per-hand expert tags with inheritance, starting from pickup."""
  current = "pickup"
  walk = []
  for stage in stages:
    if stage.get("expert") is not None:
      current = stage["expert"]
    if not walk or walk[-1] != current:
      walk.append(current)
  return walk


def _drop_run_stages(run: dict, hand: str) -> list[dict]:
  """Rebuild the whiff run as grasp -> lift -> shift -> drop -> re-grasp."""
  stages = run["stages"]
  by_name = {}
  for stage in stages:
    by_name.setdefault(stage["name"], stage)

  def need(name: str) -> dict:
    if name not in by_name:
      raise ValueError(f"whiff run lacks a {name!r} stage to derive from")
    return by_name[name]

  along = f"(^{hand}_along)"
  across = f"(^{hand}_across)"
  return [
    stages[0],  # home, pickup
    stages[1],  # above the brick
    # A real grasp, not the whiff's short-of-the-brick stop.
    _stage(
      need("move down short of the brick"),
      name="move down onto brick",
      x=along,
      y=across,
      z=0.02,
    ),
    _stage(
      need("close on air"),
      name="close gripper",
      x=along,
      y=across,
      z=0.02,
    ),
    # Lift with the brick: tagged sort, so once the other hand is also up
    # the global label reaches sort *before* the drop.
    _stage(
      need("lift empty to carry height"),
      name="back up with brick",
      expert="sort",
    ),
    # Shift along the brick at carry height, still over the tray (a brick
    # touching desk_top fails the episode at once, before any recovery can
    # be recorded, so the fall must land on the tray). Fall-pose variety
    # comes from the seed's laid pose/yaw and the bounce. The recorder
    # teleports the brick down during this stage (see module docstring).
    # z=0.02, not the whiff's 0.22: frame=target anchors on the brick where
    # it is when the stage starts, and the brick is *held* now, so +0.22
    # would re-anchor a full carry-height above the hand on every stage
    # (the sky-episode compounding). +0.02 keeps the hand at carry height,
    # like the to-bin run's 'above the block' re-acquire stage. The +0.22
    # return stages below are correct again because by then the brick is
    # back on the tray.
    _stage(
      need("shift empty at carry height"),
      name="shift with brick at carry height",
      x=0.10,
      y="(^0.02)",
      z=0.02,
    ),
    # The drop happens externally during the shift (see the module
    # docstring: pathing.record_drop_recovery teleports the brick below
    # the pads). The gripper stays shut -- command and state -- through
    # the return and the lowering, exactly as in the whiff tail, and only
    # opens low above the fallen brick. Tagged pickup from the return on,
    # so the global label regresses after sort.
    _stage(
      need("return above brick at height"),
      name="return above fallen brick",
      opening="shut",
      expert="pickup",
      select="same",
    ),
    _stage(
      need("lower empty above brick"),
      name="lower above fallen brick",
      opening="shut",
      select="same",
    ),
    _stage(
      need("reopen above the brick"),
      name="reopen above fallen brick",
      opening="open",
      select="same",
    ),
    need("move down onto brick"),
    need("close gripper"),
    need("back up"),  # tagged sort
  ]


def make(source_name: str, hand: str) -> dict:
  plan = json.loads((PLANS / source_name).read_text())
  runs = plan["runs"]
  drop_runs = [r for r in runs if "whiff" in r["name"]]
  if len(drop_runs) != 1 or drop_runs[0]["hand"] != hand:
    raise ValueError(f"{source_name}: expected one whiff run for hand {hand!r}")
  drop_run = drop_runs[0]
  drop_run["name"] = f"{hand} drop recovery"
  drop_run["stages"] = _drop_run_stages(drop_run, hand)

  walk = _expert_walk(drop_run["stages"])
  if walk != ["pickup", "sort", "pickup", "sort"]:
    raise ValueError(f"{hand}: expert walk {walk}, expected pickup/sort/pickup/sort")

  for run in runs:
    if run is drop_run:
      continue
    if run["name"].endswith("to bin"):
      run["start"] = TO_BIN_STARTS["drop" if run["hand"] == hand else "other"]
  return plan


def main() -> None:
  from pathing.plan import load

  for source_name, out_name, hand in VARIANTS:
    plan = make(source_name, hand)
    out = PLANS / out_name
    out.write_text(json.dumps(plan, indent=1) + "\n")
    load(out)  # parse check with the player's own loader
    print(f"wrote {out}")
    for run in plan["runs"]:
      print(f"  run {run['name']!r} hand={run['hand']} start={run['start']}")
      for stage in run["stages"]:
        print(
          f"    {stage['name']!r:38s} expert={stage.get('expert')} "
          f"opening={stage.get('opening')} select={stage.get('select')}"
        )


if __name__ == "__main__":
  main()
