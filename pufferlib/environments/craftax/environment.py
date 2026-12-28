import functools
import os

import pufferlib
import pufferlib.emulation

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

def env_creator(name='Craftax-Symbolic-v1'):
    return functools.partial(make, name,
        max_episode_steps=10000 if 'Classic' in name else 100000)

def make(name, max_episode_steps, num_envs=2048, buf=None, seed=0):
    from craftax.craftax_env import make_craftax_env_from_name
    env = make_craftax_env_from_name(name, auto_reset=False)
    env_params = env.default_params.replace(max_timesteps=max_episode_steps)

    env_step = env.step
    def step(key, state, action, params):
        obs, state, reward, _, info = env_step(key, state, action, env_params)
        return obs, state, reward, env.is_terminal(state, params), info
    env.step = step

    return pufferlib.emulation.GymnaxPufferEnv(env, env_params, num_envs=num_envs, buf=buf, seed=seed)
