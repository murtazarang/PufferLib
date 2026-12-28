from pdb import set_trace as T
import functools

import gymnasium
import numpy as np

from gym_microrts import microrts_ai
from gym_microrts.envs.vec_env import MicroRTSGridModeVecEnv

import pufferlib
import pufferlib.emulation


def env_creator(name='microrts'):
    return functools.partial(make, name)

def make(name, map_path='maps/16x16/basesWorkers16x16A.xml', opponent='workerRushAI',
        reward_weight=(10, 1, 1, 0.2, 1, 4), max_episode_steps=2000, buf=None, seed=0):
    '''Gym MicroRTS creation function'''
    env = MicroRTS(map_path, opponent, reward_weight, max_episode_steps)
    return pufferlib.emulation.GymnasiumPufferEnv(env=env, buf=buf)

class MicroRTS:
    def __init__(self, map_path, opponent, reward_weight, max_episode_steps):
        if opponent in ('coacAI', 'randomBiasedAI'):
            raise NotImplementedError(
                f'{opponent} draws from an unseeded Java generator, so its rows cannot repeat '
                'for one seed. Use workerRushAI, lightRushAI or passiveAI.')
        if opponent not in ('workerRushAI', 'lightRushAI', 'passiveAI'):
            raise NotImplementedError(
                f'{opponent} is not checked for repeatable rows. '
                'Use workerRushAI, lightRushAI or passiveAI.')

        self.v = MicroRTSGridModeVecEnv(num_selfplay_envs=0, num_bot_envs=1,
            ai2s=[getattr(microrts_ai, opponent)], map_paths=[map_path])
        # The vector client resets itself at an end and drops the final observation
        self.client = self.v.vec_client.clients[0]
        self.reward_weight = reward_weight
        self.max_episode_steps = max_episode_steps
        self.render_mode = 'rgb_array'

        h, w = self.v.height, self.v.width
        dims = self.v.action_space_dims
        self.observation_space = gymnasium.spaces.Dict({
            'action_mask': gymnasium.spaces.Box(0, 1, (h * w, sum(dims)), np.int8),
            'obs': gymnasium.spaces.Box(0, 1, (h, w, sum(self.v.num_planes)), np.int32),
        })
        self.action_space = gymnasium.spaces.MultiDiscrete(dims * h * w)

    def observation(self, response):
        return {
            'action_mask': self.v.get_action_mask()[0].astype(np.int8),
            'obs': self.v._encode_obs(np.array(response.observation)),
        }

    def reset(self, seed=None):
        return self.observation(self.client.reset(0)), {}

    def step(self, action):
        self.v.step_async(action)
        response = self.client.gameStep(self.v.actions[0], 0)
        reward = np.dot(response.reward, self.reward_weight)
        done = bool(response.done[0])
        truncated = not done and self.client.gs.getTime() >= self.max_episode_steps
        return self.observation(response), reward, done, truncated, {}

    def render(self):
        return self.v.render('rgb_array')

    def close(self):
        self.v.vec_client.close()
