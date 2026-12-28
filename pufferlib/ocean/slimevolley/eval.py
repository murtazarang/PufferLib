from pufferlib.ocean.slimevolley.slimevolley import SlimeVolley
from pufferlib.ocean.torch import Policy
import torch

if __name__ == "__main__":
    env = SlimeVolley(num_envs=1, num_agents=1)
    observations, _ = env.reset()
    env.render()
    policy = Policy(env)
    policy.load_state_dict(torch.load("checkpoint.pt", map_location="cpu"))
    with torch.no_grad():
        while True:
            actions = policy(torch.from_numpy(observations))
            actions = [float(torch.argmax(a)) for a in actions[0]]
            o, r, t, _, i = env.step([actions])
            env.render()
            if t[0]:
                break