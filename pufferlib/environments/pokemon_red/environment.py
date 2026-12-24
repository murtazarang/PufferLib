from pdb import set_trace as T

import contextlib
import gymnasium
import functools
import os

from pokegym import Environment

import pufferlib.emulation
import pufferlib


def env_creator(name='pokemon_red'):
    return functools.partial(make, name)

def make(name, headless: bool = True, state_path=None, rom_path='pokemon_red.gb', buf=None, seed=0):
    '''Pokemon Red'''
    # pokegym opens 'pokemon_red.gb' in the working directory whatever rom_path says
    # (pokegym/pyboy_binding.py:44), so build the env from the ROM's directory.
    with contextlib.chdir(os.path.dirname(os.path.abspath(rom_path))):
        env = Environment(rom_path=rom_path, headless=headless, state_path=state_path)
    env = RenderWrapper(env)
    env = pufferlib.EpisodeStats(env)
    return pufferlib.emulation.GymnasiumPufferEnv(env=env, buf=buf, seed=seed)

class RenderWrapper(gymnasium.Wrapper):
    def __init__(self, env):
        self.env = env
        self.observation_space = env.observation_space
        self.action_space = env.action_space

    @property
    def render_mode(self):
        return 'rgb_array'

    def render(self):
        return self.env.screen.screen_ndarray()
