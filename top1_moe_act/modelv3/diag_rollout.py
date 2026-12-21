"""Visual rollout diagnostic for modelv3: run one eval episode and save
wrist+overview frames (as the policy sees them) every N steps, plus a log of
hand pose/opening/action-opening/oracle. Answers "what does the policy do?"
without the browser viewer.

Usage (repo root, lerobot venv):
  PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.diag_rollout \
    top1_moe_act/modelv3/runs/r1_rov_w128_bal/checkpoints/020000 --seed 0 --seconds 30
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from top1_moe_act import bridge

bridge()

from specialist_sim.embodiment import Floating
from specialist_sim.env import Cfg, Env
from specialist_sim.eval import eval_policy
from specialist_sim.scripts.eval import _build_task, _clock
from top1_moe_act.modelv3.eval import MoEPolicy
from top1_moe_act.modelv3.runner import MoERunner, load
from top1_moe_act.modelv3.trace import PileOracle

OUT = Path("top1_moe_act/modelv3/diag")


class DiagPolicy(MoEPolicy):
  def __init__(self, *args, every: int = 30, **kwargs) -> None:
    super().__init__(*args, **kwargs)
    self.every = every
    self.calls = 0
    self.log: list[str] = []

  def predict_action_chunk(self, observation):
    action = super().predict_action_chunk(observation)
    self.calls += 1
    if self.calls % self.every == 0:
      wrist = observation.image[0, 0]
      overview = self._overview.frame(self._env_ref)[0] if self._overview is not None else wrist
      canvas = Image.new("RGB", (720, 360), "black")
      canvas.paste(Image.fromarray(wrist).resize((360, 360)), (0, 0))
      canvas.paste(Image.fromarray(overview).resize((360, 360)), (360, 0))
      pen = ImageDraw.Draw(canvas)
      hand = observation.state[0, -1, 0]
      act_open = float(action.reshape(-1)[7])
      route = int(self.runner.last_route[0]) if self.runner.last_route is not None else -1
      raw = int(self.runner.last_raw[0]) if self.runner.last_raw is not None else -1
      oracle = self.traces[self.seeds[0]].oracle[-1] if self.seeds and self.traces.get(self.seeds[0]) else -1
      pen.text((4, 4), f"step {self.calls} t={self.calls/30:.1f}s route={route} raw={raw} oracle={oracle} act_open={act_open:.3f}", fill="yellow")
      canvas.save(OUT / f"f{self.calls:05d}.png")
      self.log.append(
        f"t={self.calls/30:6.1f} hand xyz={hand[:3].round(3)} opening={hand[7]:.3f} "
        f"act_open={act_open:.3f} route={route} raw={raw} oracle={oracle}"
      )
    return action


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--seconds", type=float, default=30.0)
  parser.add_argument("--hands", choices=("both", "right"), default="right")
  parser.add_argument("--mode", choices=("ens001", "ens01", "ens03", "n20", "n10", "n5"), default="ens001")
  parser.add_argument("--switch-after", type=int, default=5)
  args = parser.parse_args()
  OUT.mkdir(parents=True, exist_ok=True)
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  model = load(args.checkpoint, device)
  cfg = model.cfg
  driven = ("right",) if args.hands == "right" else ("left", "right")
  if args.mode.startswith("ens"):
    coeff = {"ens001": 0.01, "ens01": 0.1, "ens03": 0.3}[args.mode]
    runner = MoERunner(model, None, flush_on_switch=True, bf16=True, ensemble_coeff=coeff, switch_after=args.switch_after)
  else:
    runner = MoERunner(model, int(args.mode[1:]), flush_on_switch=True, bf16=True, ensemble_coeff=None, switch_after=args.switch_after)
  policy = DiagPolicy(runner, cfg.camera_keys, 360, driven=driven)
  task = _build_task(args.task if hasattr(args, "task") else "sort_pile", None, None)
  env = Env(task, Cfg(clock=_clock(30.0, 1), embodiment=Floating, driven=driven,
                        image_hands=policy.image_hands or ("right",), image_size=360,
                        supersample=2, camera_latency=0.0, autoreset=False))
  policy.attach_env(env, 2)
  policy.oracle = PileOracle(env, driven)
  outcomes = eval_policy(env, policy, [args.seed], args.seconds)
  (OUT / "diag.log").write_text("\n".join(policy.log) + "\n")
  print(outcomes)
  print(f"frames in {OUT}")


if __name__ == "__main__":
  main()
