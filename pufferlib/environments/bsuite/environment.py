from pdb import set_trace as T
import gymnasium
import functools
import numpy as np

import pufferlib.emulation
import pufferlib

from shimmy.utils.dm_env import dm_env_step2gym_step, dm_spec2gym_space

def env_creator(name='bandit/0'):
    return functools.partial(make, name)

def make(name='bandit/0', results_dir='experiments/bsuite', overwrite=True, buf=None, seed=0):
    '''BSuite environments'''
    bsuite = pufferlib.environments.try_import('bsuite')
    env = bsuite.load_and_record_to_csv(name, results_dir, overwrite=overwrite)
    env = BSuite(env)
    env = pufferlib.emulation.GymnasiumPufferEnv(env, buf=buf)
    return env

class BSuite(gymnasium.Env):
    '''dm_env to Gymnasium: bsuite ships only an old-gym wrapper and Shimmy's
    DmControlCompatibilityV0 accepts only dm_control environments'''
    def __init__(self, env):
        self.env = env
        self.observation_space = dm_spec2gym_space(env.observation_spec())
        self.action_space = dm_spec2gym_space(env.action_spec())

    def reset(self, seed=None, options=None):
        env = self.env
        while seed is not None and env is not None:
            env._rng = np.random.RandomState(seed)
            env = getattr(env, '_env', None)

        return dm_env_step2gym_step(self.env.reset())[0], {}

    def step(self, action):
        return *dm_env_step2gym_step(self.env.step(action))[:4], {}

    def close(self):
        self.env.close()
