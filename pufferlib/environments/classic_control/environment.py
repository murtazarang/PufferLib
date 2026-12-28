import gymnasium
from gymnasium.envs import classic_control
import functools

import pufferlib
import pufferlib.emulation

ALIASES = {
    'cartpole': 'CartPole-v0',
    'mountaincar': 'MountainCar-v0',
}

def env_creator(name='cartpole'):
    name = ALIASES.get(name, name)
    return functools.partial(make, name,
        max_episode_steps=gymnasium.spec(name).max_episode_steps)

def make(name, max_episode_steps, render_mode='rgb_array', buf=None, seed=0):
    '''Create an environment by name'''
    env = gymnasium.make(name, render_mode=render_mode, max_episode_steps=max_episode_steps)
    env = pufferlib.EpisodeStats(env)
    return pufferlib.emulation.GymnasiumPufferEnv(env=env, buf=buf)
