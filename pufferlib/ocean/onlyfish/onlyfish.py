'''No hate. Onlyfins..'''

import gymnasium
import numpy as np

import pufferlib
from pufferlib.ocean.onlyfish import binding

class OnlyFish(pufferlib.PufferEnv):
    def __init__(self, num_envs=1, num_agents=8, render_mode=None, log_interval=128, buf=None, seed=0):
        self.single_observation_space = gymnasium.spaces.Box(low=-1, high=1,
            shape=(21,), dtype=np.float32)
        self.single_action_space = gymnasium.spaces.MultiDiscrete([9, 5])
        self.render_mode = render_mode
        self.num_agents = num_envs*num_agents
        self.log_interval = log_interval

        super().__init__(buf)
        c_envs = []
        for i in range(num_envs):
            c_env = binding.env_init(
                self.observations[i*num_agents:(i+1)*num_agents],
                self.actions[i*num_agents:(i+1)*num_agents],
                self.rewards[i*num_agents:(i+1)*num_agents],
                self.terminals[i*num_agents:(i+1)*num_agents],
                self.truncations[i*num_agents:(i+1)*num_agents],
                self.masks[i*num_agents:(i+1)*num_agents],
                None if self.final_observations is None else self.final_observations[i*num_agents:(i+1)*num_agents],
                1 + seed*num_envs + i, num_agents=num_agents)
            c_envs.append(c_env)

        self.c_envs = binding.vectorize(*c_envs)

    def reset(self, seed=None):
        binding.vec_reset(self.c_envs, seed)
        return self.observations, []

    def step(self, actions):
        self.actions[:] = actions
        binding.vec_step(self.c_envs)
        info = [binding.vec_log(self.c_envs)]
        return (self.observations, self.rewards,
            self.terminals, self.truncations, info)

    def render(self):
        binding.vec_render(self.c_envs, 0)

    def close(self):
        binding.vec_close(self.c_envs)

if __name__ == '__main__':
    N = 4096
    env = OnlyFish(num_envs=N)
    env.reset()
    steps = 0

    CACHE = 1024
    actions = np.random.randint(0, 5, (CACHE, N))

    import time
    start = time.time()
    while time.time() - start < 10:
        env.step(actions[steps % CACHE])
        steps += 1

    print('OnlyFish SPS:', int(env.num_agents*steps / (time.time() - start)))
