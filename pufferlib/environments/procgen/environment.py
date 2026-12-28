from pdb import set_trace as T

import gymnasium
import functools

import pufferlib
import pufferlib.emulation
import pufferlib.environments

TIMEOUTS = {
    ('jumper', 'memory'): 2000,
    'bigfish': 6000,
    'bossfight': 4000,
    'plunder': 4000,
    'leaper': 500,
    'maze': 500,
}

def env_creator(name='bigfish'):
    return functools.partial(make, name)

def make(name, num_envs=1, num_levels=0, start_level=0,
        distribution_mode='easy', render_mode=None, max_episode_steps=None, buf=None, seed=0):
    '''Atari creation function with default CleanRL preprocessing based on Stable Baselines3 wrappers'''
    assert int(num_envs) == float(num_envs), "num_envs must be an integer"
    num_envs = int(num_envs)

    timeout = TIMEOUTS.get((name, distribution_mode), TIMEOUTS.get(name, 1000))
    if max_episode_steps not in (None, timeout):
        raise ValueError(f'The timeout of {name} is fixed: max_episode_steps must be {timeout}')

    procgen = pufferlib.environments.try_import('procgen_gym', 'procgen')
    kwargs = dict(
        env_name=name,
        num_levels=num_levels,
        start_level=start_level,
        distribution_mode=distribution_mode,
        render_mode=render_mode,
    )
    lib = procgen.ProcgenEnv(rand_seed=seed, **kwargs)
    lib.tick = 0
    env_reset, env_step = lib.reset, lib.step

    def reset(seed=None, options=None):
        if seed is not None:
            lib.close()
            lib.__init__(rand_seed=seed, **kwargs)
        elif lib.tick > 0:
            env_step(-1)

        lib.tick = 0
        return env_reset()

    def step(action):
        obs, reward, done, truncated, info = env_step(action)
        lib.tick += 1
        if done:
            truncated = lib.tick == timeout and not info['prev_level_complete']
            done = not truncated
            lib.tick = 0
        else:
            # EpisodeStats sums infos: keep only the seeds of the end step
            del info['level_seed'], info['prev_level_seed']

        return obs, reward, done, truncated, info

    lib.reset, lib.step = reset, step
    envs = gymnasium.wrappers.RecordEpisodeStatistics(lib)
    envs = pufferlib.EpisodeStats(envs)
    return pufferlib.emulation.GymnasiumPufferEnv(env=envs, buf=buf)
