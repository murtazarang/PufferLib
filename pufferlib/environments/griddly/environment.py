from pdb import set_trace as T

import gym
import shimmy
import functools

import pufferlib
import pufferlib.emulation
import pufferlib.environments

ALIASES = {
    'spiders': 'GDY-Spiders-v0',
}    

def env_creator(name='spiders'):
    return functools.partial(make, name)

# TODO: fix griddly
def make(name, buf=None, seed=0, max_episode_steps=None):
    '''Griddly creation function

    Note that Griddly environments do not have observation spaces until
    they are created and reset'''
    if name in ALIASES:
        name = ALIASES[name]

    pufferlib.environments.try_import('griddly')
    with pufferlib.Suppress():
        env = gym.make(name)
        env.reset() # Populate observation space

    env = shimmy.GymV21CompatibilityV0(env=env)
    if max_episode_steps is not None:
        env_step, get_state = env.step, env.get_state
        def step(action):
            obs, reward, done, _, info = env_step(action)
            truncated = not done and get_state()['GameTicks'] >= max_episode_steps
            return obs, reward, done, truncated, info
        env.step = step

    env = pufferlib.EpisodeStats(env)
    return pufferlib.emulation.GymnasiumPufferEnv(env, buf=buf)
