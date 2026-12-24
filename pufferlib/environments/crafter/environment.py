from pdb import set_trace as T

import gymnasium
import functools
import numpy as np

import pufferlib
import pufferlib.emulation
import pufferlib.environments


def env_creator(name='crafter'):
    return functools.partial(make, name)

def make(name, buf=None, seed=0):
    '''Crafter creation function'''
    if name == 'crafter':
        name = 'CrafterReward-v1'

    crafter = pufferlib.environments.try_import('crafter')
    env = crafter.Env(reward=name == 'CrafterReward-v1', seed=seed)
    # Without gym, crafter.Env has object as base class, so it has no close()
    env.close = lambda: None
    env = pufferlib.GymToGymnasium(env)
    # Without gym, crafter gives its spaces as namedtuples. Give Gymnasium spaces.
    env.observation_space = gymnasium.spaces.Box(0, 255, (64, 64, 3), np.uint8)
    env.action_space = gymnasium.spaces.Discrete(len(crafter.constants.actions))
    env.render_mode = 'rgb_array'
    env = pufferlib.EpisodeStats(env)
    return pufferlib.emulation.GymnasiumPufferEnv(env=env, buf=buf)
