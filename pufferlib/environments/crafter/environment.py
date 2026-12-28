from pdb import set_trace as T

import gymnasium
import functools
import numpy as np

import pufferlib
import pufferlib.emulation
import pufferlib.environments


def env_creator(name='crafter'):
    return functools.partial(make, name)

def make(name, max_episode_steps=10000, buf=None, seed=0):
    '''Crafter creation function'''
    if name == 'crafter':
        name = 'CrafterReward-v1'

    crafter = pufferlib.environments.try_import('crafter')
    env = crafter.Env(reward=name == 'CrafterReward-v1', length=max_episode_steps, seed=seed)
    # Without gym, crafter.Env has object as base class, so it has no close()
    env.close = lambda: None
    balance = env._balance_chunk
    env._balance_chunk = lambda chunk, objs: balance(
        chunk, sorted(objs, key=lambda obj: tuple(obj.pos)))
    env = CrafterWrapper(env)
    # Without gym, crafter gives its spaces as namedtuples. Give Gymnasium spaces.
    env.observation_space = gymnasium.spaces.Box(0, 255, (64, 64, 3), np.uint8)
    env.action_space = gymnasium.spaces.Discrete(len(crafter.constants.actions))
    env.render_mode = 'rgb_array'
    env = pufferlib.EpisodeStats(env)
    return pufferlib.emulation.GymnasiumPufferEnv(env=env, buf=buf)

class CrafterWrapper(pufferlib.GymToGymnasium):
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.env._seed = seed
            self.env._episode = 0

        return self.env.reset(), {}

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        dead = self.env._player.health <= 0
        return obs, reward, dead, done and not dead, info
