from pdb import set_trace as T

import gym
import gymnasium
import numpy as np
import functools

import pufferlib
import pufferlib.emulation
import pufferlib.environments


def env_creator(name='seekavoid_arena_01'):
    '''Deepmind Lab binding creation function
    dm-lab requires extensive setup. Use PufferTank.'''
    return functools.partial(make, name=name)

class DmLab(gymnasium.Env):
    '''DM Lab level: integer controls as MultiDiscrete, end of episode as truncation'''
    def __init__(self, lab):
        self.lab = lab
        spec = lab.action_spec()
        self.low = np.array([s['min'] for s in spec], dtype=np.intc)
        self.action_space = gymnasium.spaces.MultiDiscrete(np.array([s['max'] for s in spec]) - self.low + 1)
        shape = next(o['shape'] for o in lab.observation_spec() if o['name'] == 'RGB_INTERLEAVED')
        self.observation_space = gymnasium.spaces.Box(0, 255, shape, np.uint8)

    def reset(self, seed=None, options=None):
        self.lab.reset(seed=seed)
        self.obs = self.lab.observations()['RGB_INTERLEAVED']
        return self.obs, {}

    def step(self, action):
        reward = self.lab.step(np.asarray(action, dtype=np.intc) + self.low)
        running = self.lab.is_running()
        if running:  # Lab has no frame once the episode ends: keep the last one
            self.obs = self.lab.observations()['RGB_INTERLEAVED']
        return self.obs, reward, False, not running, {}

def make(name, buf=None, seed=0):
    '''Deepmind Lab binding creation function
    dm-lab requires extensive setup. Currently dropped frop PufferTank.
    Let us know if you need this for your work.'''
    dm_lab = pufferlib.environments.try_import('deepmind_lab', 'dm-lab')
    env = DmLab(dm_lab.Lab(name, ['RGB_INTERLEAVED']))
    return pufferlib.emulation.GymnasiumPufferEnv(env=env, buf=buf)
