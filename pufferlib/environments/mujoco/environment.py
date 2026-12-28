
from pdb import set_trace as T

import functools

import numpy as np
import gymnasium

import pufferlib
import pufferlib.emulation
import pufferlib.environments


class TendonNames(gymnasium.Wrapper):
    '''Wrapper that names each entry of the tendon_length and
    tendon_velocity infos with the MuJoCo model tendon names'''
    def __init__(self, env):
        super().__init__(env)
        model = env.unwrapped.model
        self.tendon_names = [model.tendon(i).name for i in range(model.ntendon)]

    def name_tendons(self, info):
        for key in ('tendon_length', 'tendon_velocity'):
            if key in info:
                info[key] = dict(zip(self.tendon_names, info[key].tolist()))
        return info

    def reset(self, seed=None, options=None):
        observation, info = self.env.reset(seed=seed, options=options)
        return observation, self.name_tendons(info)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return observation, reward, terminated, truncated, self.name_tendons(info)


def single_env_creator(env_name, capture_video, max_episode_steps,
        run_name=None, idx=None, pufferl=False, render_mode='rgb_array', buf=None, seed=0):
    if capture_video and idx == 0:
        assert run_name is not None, "run_name must be specified when capturing videos"
        env = gymnasium.make(env_name, render_mode="rgb_array", max_episode_steps=max_episode_steps)
        env = gymnasium.wrappers.RecordVideo(env, f"videos/{run_name}")
    else:
        env = gymnasium.make(env_name, render_mode=render_mode, max_episode_steps=max_episode_steps)

    env = pufferlib.ClipAction(env)  # NOTE: this changed actions space
    env = TendonNames(env)
    env = pufferlib.EpisodeStats(env)
    env = gymnasium.wrappers.DtypeObservation(env, np.float32)

    if pufferl is True:
        env = pufferlib.emulation.GymnasiumPufferEnv(env=env, buf=buf)

    return env


def cleanrl_env_creator(env_name, run_name, capture_video, idx):
    kwargs = {
        "env_name": env_name,
        "run_name": run_name,
        "capture_video": capture_video,
        "max_episode_steps": gymnasium.spec(env_name).max_episode_steps,
        "idx": idx,
        "pufferl": False,
    }
    return functools.partial(single_env_creator, **kwargs)


# Keep it simple for pufferl demo, for now
def env_creator(env_name="HalfCheetah-v4"):
    default_kwargs = {
        "env_name": env_name,
        "capture_video": False,
        "max_episode_steps": gymnasium.spec(env_name).max_episode_steps,
        "pufferl": True,
    }
    return functools.partial(single_env_creator, **default_kwargs)
