from specialist_sim.env import Cfg, Env, hold
from specialist_sim.tasks.pick_place import PickPlace

env = Env(PickPlace(), Cfg(driven=("right",)), num_envs=4)
obs, info = env.reset(range(4))
print("Success! Observation keys:", obs.keys())

for i in range(5):
    obs, info = env.step(hold(obs["state"][:, -1], 16))
    print(f"Step {i} info:", info)
