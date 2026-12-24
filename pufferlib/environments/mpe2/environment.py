import functools
import importlib

import pufferlib.emulation


def env_creator(name='simple_spread_v4'):
    return functools.partial(make, name)

def make(name, buf=None, seed=0, **kwargs):
    '''Make the mpe2 env name. Pass kwargs to its parallel_env.'''
    env = importlib.import_module(f'mpe2.{name}').parallel_env(**kwargs)
    return pufferlib.emulation.PettingZooPufferEnv(env=env, buf=buf)
