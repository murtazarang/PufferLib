from pdb import set_trace as T

import contextlib
import gymnasium
import functools
import io
import os

from pokegym import Environment

import pufferlib.emulation
import pufferlib


def env_creator(name='pokemon_red'):
    return functools.partial(make, name)

def make(name, headless: bool = True, state_path=None, rom_path='pokemon_red.gb',
        max_episode_steps=20480, buf=None, seed=0):
    '''Pokemon Red'''
    # pokegym opens 'pokemon_red.gb' in the working directory whatever rom_path says
    # (pokegym/pyboy_binding.py:44), so build the env from the ROM's directory.
    with contextlib.chdir(os.path.dirname(os.path.abspath(rom_path))):
        env = Environment(rom_path=rom_path, headless=headless, state_path=state_path)
    # The state file predates PyBoy's save format, so loading it keeps parts of
    # the last episode. Load it once, then reset from a complete state. No state
    # restores the LCD mode, so play one step first: it is the same after each.
    env.reset()
    env.step(0)
    env.reset()
    env.initial_state = io.BytesIO()
    env.game.save_state(env.initial_state)
    env = RenderWrapper(env, max_episode_steps)
    env = pufferlib.EpisodeStats(env)
    return pufferlib.emulation.GymnasiumPufferEnv(env=env, buf=buf, seed=seed)

class RenderWrapper(gymnasium.Wrapper):
    def __init__(self, env, max_episode_steps):
        self.env = env
        self.max_episode_steps = max_episode_steps
        self.observation_space = env.observation_space
        self.action_space = env.action_space

    def reset(self, seed=None, options=None):
        return self.env.reset(max_episode_steps=self.max_episode_steps)

    def step(self, action):
        # pokegym ends only at its limit and sets both flags there
        obs, reward, done, truncated, info = self.env.step(action)
        return obs, reward, False, truncated, info

    @property
    def render_mode(self):
        return 'rgb_array'

    def render(self):
        return self.env.screen.screen_ndarray()
