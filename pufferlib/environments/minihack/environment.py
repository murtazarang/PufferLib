from pdb import set_trace as T

import gymnasium as gym
import functools
import numpy as np

import pufferlib
import pufferlib.emulation
import pufferlib.environments


EXTRA_OBS_KEYS = [
    'tty_chars',
    'tty_colors',
    'tty_cursor',
]

ALIASES = {
    'minihack': 'MiniHack-River-v0',
}

def env_creator(name='minihack'):
    return functools.partial(make, name)

def make(name, max_episode_steps=None, buf=None, seed=0):
    '''NetHack binding creation function'''
    if name in ALIASES:
        name = ALIASES[name]

    import minihack
    pufferlib.environments.try_import('minihack')
    obs_key = minihack.base.MH_DEFAULT_OBS_KEYS + EXTRA_OBS_KEYS
    env = gym.make(name, observation_keys=obs_key, fix_moon_phase=True)
    # None keeps the limit of the env itself
    if max_episode_steps is not None:
        env.unwrapped._max_episode_steps = max_episode_steps
    # The quit keys overwrite the final observation
    env.unwrapped._quit_game = lambda observation, done: None
    env = MinihackWrapper(env, seed)
    return pufferlib.emulation.GymnasiumPufferEnv(env=env, buf=buf)

class MinihackWrapper:
    def __init__(self, env, seed):
        self.env = env
        self.nle = env.unwrapped
        self.rng = np.random.default_rng(seed)
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self.close = self.env.close
        self.close = self.env.close
        self.render_mode = 'ansi'

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        core, disp = self.rng.integers(2**31, size=2).tolist()
        self.nle.seed(core, disp, reseed=False)
        obs, info = self.env.reset()
        self.obs = obs
        return obs, info

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        if info['end_status'] == self.nle.StepStatus.ABORTED:
            # At its limit NLE sets done and does not look at the task
            done = bool(self.nle._is_episode_end(self.nle.last_observation))
            truncated = not done
        self.obs = obs
        return obs, reward, done, truncated, info

    def render(self):
        import nle
        chars = nle.nethack.tty_render(
            self.obs['tty_chars'], self.obs['tty_colors'], self.obs['tty_cursor'])
        return chars

