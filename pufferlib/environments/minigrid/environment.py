from pdb import set_trace as T

import gymnasium
import functools

import pufferlib.emulation
import pufferlib.environments

ALIASES = {
    'minigrid': 'MiniGrid-LavaGapS7-v0',
}


def env_creator(name='minigrid'):
    return functools.partial(make, name=name)

def make(name, render_mode='rgb_array', max_episode_steps=None, buf=None, seed=0):
    if name in ALIASES:
        name = ALIASES[name]

    minigrid = pufferlib.environments.try_import('minigrid')
    # None keeps the limit of the env itself
    kwargs = {} if max_episode_steps is None else {'max_steps': max_episode_steps}
    env = gymnasium.make(name, render_mode=render_mode, **kwargs)
    env = MiniGridWrapper(env)
    env = pufferlib.EpisodeStats(env)
    return pufferlib.emulation.GymnasiumPufferEnv(env=env, buf=buf)

class MiniGridWrapper:
    def __init__(self, env):
        self.env = env
        self.observation_space = gymnasium.spaces.Dict({
            k: v for k, v in self.env.observation_space.items() if
            k != 'mission'
        })
        self.action_space = self.env.action_space
        self.close = self.env.close
        self.render = self.env.render
        self.close = self.env.close
        self.render_mode = 'rgb_array'

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed)
        del obs['mission']
        return obs, info

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        del obs['mission']
        return obs, reward, done, truncated, info
