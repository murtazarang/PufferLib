import functools
import numpy as np
from collections import defaultdict

import mani_skill.envs
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

import gymnasium as gym
import torch

import pufferlib

ALIASES = {
    'mani_pickcube': 'PickCube-v1',
    'mani_pushcube': 'PushCube-v1',
    'mani_stackcube': 'StackCube-v1',
    'mani_peginsertion': 'PegInsertionSide-v1',
}

def env_creator(name='PickCube-v1', **kwargs):
    return functools.partial(make, name)

def make(name, num_envs=1, render_mode='rgb_array', buf=None, seed=0, **kwargs):
    '''Create an environment by name'''

    if name in ALIASES:
        name = ALIASES[name]

    return ManiPufferEnv(name, num_envs=num_envs, render_mode=render_mode, buf=buf, seed=seed, **kwargs)

class ManiPufferEnv(pufferlib.PufferEnv):
    def __init__(self, name, num_envs=1, solver_position_iterations=15,
            sim_steps_per_control=5, control_freq=20, max_episode_steps=None,
            render_mode='rgb_array', log_interval=16, buf=None, seed=0):
        sim_freq = int(sim_steps_per_control * control_freq)
        sim_config = {
            'scene_config': {
                'solver_position_iterations': solver_position_iterations
            },
            'sim_freq': sim_freq,
            'control_freq': control_freq
        }
        if max_episode_steps is None:
            max_episode_steps = 100 if name == 'PegInsertionSide-v1' else 50

        self.env = gym.make(name, num_envs=num_envs, render_mode=render_mode,
            sim_config=sim_config, max_episode_steps=max_episode_steps)
        self.env = ManiSkillVectorEnv(self.env, auto_reset=False, ignore_terminations=False, record_metrics=True)
        self.agents_per_batch = num_envs

        self.single_observation_space = self.env.single_observation_space
        self.single_action_space = self.env.single_action_space

        self.render_mode = render_mode
        self.num_agents = num_envs
        self.log_interval = log_interval
        self.tick = 0

        self.env_id = np.arange(num_envs)

        self.rng = np.random.default_rng(seed)
        self.returns = torch.zeros(num_envs, device=self.env.device)
        self.logs = defaultdict(float)

        super().__init__(buf)

    def reset(self, seed=None):
        if seed is None:
            with torch.random.fork_rng():
                torch.manual_seed(int(self.rng.integers(2**31)))
                obs, _ = self.env.reset()
        else:
            self.rng = np.random.default_rng(seed)
            obs, _ = self.env.reset(seed=int(self.rng.integers(2**31)), options={'reconfigure': True})

        self.observations[:] = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0).cpu()
        self.returns[:] = 0
        self.logs = defaultdict(float)
        self.tick = 0
        return self.observations, []

    def step(self, actions):
        obs, reward, terminated, truncated, info = self.env.step(actions)
        bad = ~(torch.isfinite(obs).all(1) & torch.isfinite(reward))
        reward = torch.where(bad, 0.0, reward)
        terminated = terminated | bad
        truncated = truncated & ~terminated
        self.returns += reward

        obs = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        if self.final_observations is not None:
            self.final_observations[:] = obs.cpu()

        ended = torch.where(terminated | truncated)[0]
        if len(ended) > 0:
            episode = info['episode']
            episode['return'] = self.returns
            episode['reward'] = self.returns / episode['episode_len']
            for k, v in episode.items():
                self.logs[k] += v[ended].float().sum().item()

            self.logs['nan_end'] += bad.sum().item()
            self.logs['n'] += len(ended)
            self.returns[ended] = 0

            with torch.random.fork_rng():
                torch.manual_seed(int(self.rng.integers(2**31)))
                obs, _ = self.env.reset(options={'env_idx': ended})

            obs = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

        self.observations[:] = obs.cpu()
        self.rewards[:] = reward.cpu()
        self.terminals[:] = terminated.cpu()
        self.truncations[:] = truncated.cpu()

        infos = []
        self.tick += 1
        if self.tick % self.log_interval == 0 and self.logs['n'] > 0:
            n = self.logs['n']
            infos.append({k: v if k in ('n', 'nan_end') else v / n for k, v in self.logs.items()})
            self.logs = defaultdict(float)

        return self.observations, self.rewards, self.terminals, self.truncations, infos

    def render(self):
        return self.env.render()[0].cpu().numpy()

    def close(self):
        self.env.close()
