'''A simple sample environment. Use this as a template for your own envs.'''

import gymnasium
import numpy as np
import random
import pufferlib
from pufferlib.ocean.terraform import binding
import time
OBS_SIZE = 11

class Terraform(pufferlib.PufferEnv):
    def __init__(self, num_envs=1, num_agents=8, map_size=64,
            render_mode=None, log_interval=32, buf=None, seed=0, max_episode_steps=8192,
                 reward_scale=0.01):
        if map_size > 66:
            raise ValueError('map_size must be at most 66')
        self.single_observation_space = gymnasium.spaces.Box(low=-1, high=16,
            shape=(2*OBS_SIZE*OBS_SIZE + 5 + 36*2,), dtype=np.float32)
        self.single_action_space = gymnasium.spaces.MultiDiscrete([5, 5, 3], dtype=np.int32)
        self.render_mode = render_mode
        self.num_agents = num_envs*num_agents
        self.log_interval = log_interval
        self.max_episode_steps = max_episode_steps
        self.reward_scale = reward_scale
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
                1 + seed*num_envs + i,
                size=map_size,
                num_agents=num_agents,
                max_episode_steps=max_episode_steps or 0,
                reward_scale=reward_scale,
            )
            c_envs.append(c_env)

        self.c_envs = binding.vectorize(*c_envs)
 
    def reset(self, seed=None):
        binding.vec_reset(self.c_envs, seed)
        self.tick = 0
        return self.observations, []

    def step(self, actions):
        self.tick += 1
        self.actions[:] = actions
        binding.vec_step(self.c_envs)

        episode_returns = self.rewards[self.terminals]

        info = []
        if self.tick % self.log_interval == 0:
            info.append(binding.vec_log(self.c_envs))

        return (self.observations, self.rewards,
            self.terminals, self.truncations, info)

    def render(self):
        binding.vec_render(self.c_envs, 0)

    def close(self):
        binding.vec_close(self.c_envs)

if __name__ == '__main__':
    TIME = 10
    env = Terraform(num_envs=512, num_agents=1, render_mode='human', map_size=64, seed=0)
    actions = np.random.randint(0, 5, (512, 3))  # Changed from the stack approach


    import time
    steps = 0
    start = time.time()
    while time.time() - start < TIME:
        env.step(actions)
        steps += 2048

    print('SPS:', env.num_agents * steps / (time.time() - start))





