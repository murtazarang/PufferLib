import numpy as np
import gymnasium
import os
import pufferlib
from pufferlib.ocean.drive import binding

class Drive(pufferlib.PufferEnv):
    def __init__(self, render_mode=None, report_interval=1,
            width=1280, height=1024,
            human_agent_idx=0,
            reward_vehicle_collision=-0.1,
            reward_offroad_collision=-0.1,
            reward_goal_post_respawn=0.5,
            reward_vehicle_collision_post_respawn=-0.25,
            spawn_immunity_timer=30,
            max_episode_steps=90,
            resample_frequency=90,
            num_maps=100,
            num_agents=512,
            buf=None,
            seed=0):

        # env
        self.render_mode = render_mode
        self.report_interval = report_interval
        self.resample_frequency = resample_frequency
        self.num_agents = num_agents
        self.env_kwargs = dict(
            human_agent_idx=human_agent_idx,
            reward_vehicle_collision=reward_vehicle_collision,
            reward_offroad_collision=reward_offroad_collision,
            reward_goal_post_respawn=reward_goal_post_respawn,
            reward_vehicle_collision_post_respawn=reward_vehicle_collision_post_respawn,
            spawn_immunity_timer=spawn_immunity_timer,
            max_episode_steps=max_episode_steps,
            num_maps=num_maps,
        )
        self.num_obs = 7 + 63*7 + 200*7
        self.single_observation_space = gymnasium.spaces.Box(low=-np.inf, high=np.inf,
            shape=(self.num_obs,), dtype=np.float32)
        self.single_action_space = gymnasium.spaces.MultiDiscrete([7, 13])
        binary_path = f"resources/drive/binaries/map_{num_maps - 1:03d}.bin"
        if not os.path.exists(binary_path):
            raise FileNotFoundError(f"{binary_path} not found. Build num_maps={num_maps} maps with pufferlib/ocean/drive/dataset.py")
        super().__init__(buf=buf)
        self.make_envs(seed)

    def make_envs(self, seed=None):
        # One generator per agent slot. An env draws its map from that of its first slot
        if seed is not None:
            self.rng = (1 + seed*self.num_agents + np.arange(self.num_agents)).astype(np.uint32)

        c_envs = []
        cur = 0
        while cur < self.num_agents:
            c_env = binding.env_init(
                self.observations[cur:],
                self.actions[cur:],
                self.rewards[cur:],
                self.terminals[cur:],
                self.truncations[cur:],
                self.masks[cur:],
                None if self.final_observations is None else self.final_observations[cur:],
                int(self.rng[cur]),
                max_agents=self.num_agents - cur,
                **self.env_kwargs
            )
            c_envs.append(c_env)
            state = binding.env_get(c_env)
            self.rng[cur] = state['rng']
            cur += state['num_agents']

        self.c_envs = binding.vectorize(*c_envs)
        binding.vec_reset(self.c_envs, None)
        self.tick = 0

    def reset(self, seed=None):
        log = binding.vec_log(self.c_envs)
        binding.vec_close(self.c_envs)
        self.make_envs(seed)
        return self.observations, [log] if log else []

    def step(self, actions):
        self.actions[:] = actions
        binding.vec_step(self.c_envs)
        self.tick += 1
        resample = 0 < self.resample_frequency <= self.tick and self.truncations[0]
        info = []
        if resample or self.tick % self.report_interval == 0:
            log = binding.vec_log(self.c_envs)
            if log:
                info.append(log)
        if resample:
            binding.vec_close(self.c_envs)
            self.make_envs()
        return (self.observations, self.rewards,
            self.terminals, self.truncations, info)

    def render(self):
        binding.vec_render(self.c_envs, 0)

    def close(self):
        binding.vec_close(self.c_envs)

def test_performance(timeout=10, atn_cache=1024, num_agents=1024):
    import time

    env = Drive(num_agents=num_agents)
    env.reset()
    tick = 0
    actions = np.stack([
        np.random.randint(0, space.n, (atn_cache, num_agents))
        for space in env.single_action_space
    ], axis=-1)

    start = time.time()
    while time.time() - start < timeout:
        atn = actions[tick % atn_cache]
        env.step(atn)
        tick += 1

    print(f'SPS: {num_agents * tick / (time.time() - start)}')
    env.close()

if __name__ == '__main__':
    test_performance()
