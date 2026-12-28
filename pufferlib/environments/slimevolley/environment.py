from pdb import set_trace as T
import numpy as np
import functools

import gym
import shimmy

import pufferlib
import pufferlib.emulation
import pufferlib.environments


def env_creator(name='SlimeVolley-v0'):
    return functools.partial(make, name)

def make(name, render_mode='rgb_array', max_episode_steps=600, buf=None, seed=0):
    if name == 'slimevolley':
        name = 'SlimeVolley-v0'

    from slimevolleygym import SlimeVolleyEnv
    SlimeVolleyEnv.atari_mode = True
    rng_state = np.random.get_state()
    env = SlimeVolleyEnv()
    env.t_limit = 5*max_episode_steps # SkipWrapper runs 5 frames per step
    env = SlimeVolleyMultiDiscrete(env)
    env = SkipWrapper(env, repeat_count=4)
    env = shimmy.GymV21CompatibilityV0(env=env)
    env = pufferlib.EpisodeStats(env)
    np.random.set_state(rng_state)
    return pufferlib.emulation.GymnasiumPufferEnv(env=env, buf=buf)

# Agent.getObservation() order (slimevolleygym slimevolley.py:347-349)
STATE_NAMES = ('x', 'y', 'vx', 'vy', 'bx', 'by', 'bvx', 'bvy', 'ox', 'oy', 'ovx', 'ovy')

class SlimeVolleyMultiDiscrete(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        #self.action_space = gym.spaces.MultiDiscrete(
        #    [2 for _ in range(env.action_space.n)])

    def reset(self, seed=None):
        self.env.policy.reset()
        return self.env.reset().astype(np.float32)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        info['TimeLimit.truncated'] = done and info['ale.lives'] > 0 and info['ale.otherLives'] > 0
        # Give each state entry its library name; reports flatten these to "state/x"
        for key in ('state', 'otherState'):
            info[key] = dict(zip(STATE_NAMES, info[key].tolist()))
        return obs.astype(np.float32), reward, done, info

class SkipWrapper(gym.Wrapper):
    """
        Generic common frame skipping wrapper
        Will perform action for `x` additional steps
    """
    def __init__(self, env, repeat_count):
        super(SkipWrapper, self).__init__(env)
        self.repeat_count = repeat_count
        self.stepcount = 0

    def step(self, action):
        done = False
        total_reward = 0
        current_step = 0
        while current_step < (self.repeat_count + 1) and not done:
            self.stepcount += 1
            obs, reward, done, info = self.env.step(action)
            total_reward += reward
            current_step += 1

        return obs, total_reward, done, info

    def reset(self):
        self.stepcount = 0
        return self.env.reset()

