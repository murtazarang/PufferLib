from pdb import set_trace as T

import gymnasium
import functools

import pufferlib
import pufferlib.emulation
import pufferlib.environments

# Steps after which the library itself ends a level. All other games: 1000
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
    make_env = functools.partial(procgen.ProcgenEnv,
        env_name=name,
        num_levels=num_levels,
        start_level=start_level,
        distribution_mode=distribution_mode,
        render_mode=render_mode,
    )
    envs = ProcgenWrapper(make_env, timeout, seed)
    envs = gymnasium.wrappers.RecordEpisodeStatistics(envs)
    envs = pufferlib.EpisodeStats(envs)
    return pufferlib.emulation.GymnasiumPufferEnv(env=envs, buf=buf)

class ProcgenWrapper(gymnasium.Wrapper):
    def __init__(self, make_env, timeout, seed):
        super().__init__(make_env(rand_seed=seed))
        self.make_env = make_env
        self.timeout = timeout
        self.tick = 0

    def reset(self, seed=None, options=None):
        if seed is not None:
            # The library takes a seed only when it is built
            self.env.close()
            self.env = self.make_env(rand_seed=seed)
        elif self.tick > 0:
            self.env.step(-1) # Start a new level

        self.tick = 0
        return self.env.reset()

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        self.tick += 1
        if done:
            # The library has already started the next level
            truncated = self.tick == self.timeout and not info['prev_level_complete']
            done = not truncated
            self.tick = 0

        return obs, reward, done, truncated, info
