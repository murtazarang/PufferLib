from pdb import set_trace as T
import multiprocessing
import numpy as np

import gymnasium as gym
import functools

import pufferlib
import pufferlib.emulation
import pufferlib.environments


def env_creator(name='Airstriker-Genesis-v0'):
    return functools.partial(make, name)

def make(name='Airstriker-Genesis-v0', framestack=4, buf=None, seed=0):
    '''Stable Retro creation function with Atari-style preprocessing'''
    pufferlib.environments.try_import('stable_retro', 'stable-retro')

    env = RetroSubprocessEnv(name)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = gym.wrappers.ResizeObservation(env, (84, 84))
    env = gym.wrappers.GrayscaleObservation(env)
    env = gym.wrappers.FrameStackObservation(env, framestack)
    return pufferlib.emulation.GymnasiumPufferEnv(env=env, buf=buf)

class RetroSubprocessEnv(gym.Env):
    '''Stable Retro allows one emulator per process'''
    render_mode = 'rgb_array'

    def __init__(self, name, frameskip=4):
        ctx = multiprocessing.get_context('spawn')
        self.pipe, child_pipe = ctx.Pipe()
        self.process = ctx.Process(target=_retro_process,
            args=(child_pipe, name, frameskip), daemon=True)
        self.process.start()
        child_pipe.close()
        self.observation_space, self.action_space = self.pipe.recv()

    def _call(self, name, arg=None):
        self.pipe.send((name, arg))
        return self.pipe.recv()

    def reset(self, seed=None, options=None):
        return self._call('reset', seed)

    def step(self, action):
        return self._call('step', action)

    def render(self):
        return self._call('render')

    def close(self):
        self.pipe.send(('close', None))
        self.process.join()

def _retro_process(pipe, name, frameskip):
    import stable_retro
    env = stable_retro.make(name, render_mode='rgb_array',
        use_restricted_actions=stable_retro.Actions.DISCRETE)
    pipe.send((env.observation_space, env.action_space))
    while True:
        call, arg = pipe.recv()
        if call == 'reset':
            pipe.send(env.reset(seed=arg))
        elif call == 'step':
            frames, total_reward = [], 0
            for _ in range(frameskip):
                ob, reward, done, truncated, info = env.step(arg)
                frames.append(ob)
                total_reward += reward
                if done:
                    break

            pipe.send((np.max(frames[-2:], axis=0), total_reward, done, truncated, info))
        elif call == 'render':
            pipe.send(env.render())
        else:
            env.close()
            break
