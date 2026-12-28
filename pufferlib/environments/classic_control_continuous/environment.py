import gymnasium
import functools

import pufferlib
import pufferlib.emulation


def env_creator(name='MountainCarContinuous-v0'):
    return functools.partial(make, name)

def make(name, render_mode='rgb_array', max_episode_steps=999, buf=None, seed=0):
    '''Create an environment by name'''
    name = {'mountaincar-continuous': 'MountainCarContinuous-v0'}.get(name, name)
    env = gymnasium.make(name, render_mode=render_mode, max_episode_steps=max_episode_steps)
    env = pufferlib.ClipAction(env)
    env = pufferlib.EpisodeStats(env)
    return pufferlib.emulation.GymnasiumPufferEnv(env=env, buf=buf)
