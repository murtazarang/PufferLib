from pdb import set_trace as T
from pettingzoo.utils.conversions import aec_to_parallel_wrapper
import functools

import pufferlib.emulation
import pufferlib.environments


def env_creator(name='cooperative_pong_v6'):
    return functools.partial(make, name)

def make(name, buf=None, seed=0, max_episode_steps=900):
    pufferlib.environments.try_import('pettingzoo.butterfly', 'butterfly')
    kwargs = dict(max_cycles=max_episode_steps)
    if name == 'cooperative_pong_v6':
        from pettingzoo.butterfly import cooperative_pong_v6 as pong
        env_cls = pong.raw_env
        kwargs['render_mode'] = 'rgb_array'
    elif name == 'knights_archers_zombies_v11':
        from pettingzoo.butterfly import knights_archers_zombies_v11 as kaz
        env_cls = kaz.raw_env
    else:
        raise ValueError(f'Unknown environment: {name}')

    env = env_cls(**kwargs)
    if name == 'knights_archers_zombies_v11':
        clock, reinit = env.zombie_spawn_interval, env.reinit
        env.reinit = lambda: (clock.reset(), reinit())
    env = aec_to_parallel_wrapper(env)
    return pufferlib.emulation.PettingZooPufferEnv(env=env, buf=buf)
