from pdb import set_trace as T
import numpy as np

import gymnasium
import functools

import pufferlib
import pufferlib.emulation
import pufferlib.environments

def env_creator(name='bigfish'):
    return functools.partial(make, name)

def make(name, num_envs=1, num_levels=0, start_level=0,
        distribution_mode='easy', render_mode=None, buf=None, seed=0):
    '''Atari creation function with default CleanRL preprocessing based on Stable Baselines3 wrappers'''
    assert int(num_envs) == float(num_envs), "num_envs must be an integer"
    num_envs = int(num_envs)

    procgen = pufferlib.environments.try_import('procgen_gym', 'procgen')
    envs = procgen.ProcgenEnv(
        env_name=name,
        num_levels=num_levels,
        start_level=start_level,
        distribution_mode=distribution_mode,
        render_mode=render_mode,
    )
    envs = gymnasium.wrappers.RecordEpisodeStatistics(envs)
    envs = gymnasium.wrappers.NormalizeReward(envs)
    envs = gymnasium.wrappers.TransformReward(envs, lambda reward: np.clip(reward, -10, 10))
    envs = pufferlib.EpisodeStats(envs)
    return pufferlib.emulation.GymnasiumPufferEnv(env=envs, buf=buf)
