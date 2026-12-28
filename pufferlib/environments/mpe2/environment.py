import functools
import importlib

from pettingzoo.utils.wrappers import BaseParallelWrapper

import pufferlib.emulation

# Field names of the value that scenario.benchmark_data(agent, world) returns in mpe2 1.2.0.
# - A tuple of names applies to every agent. A dict maps an agent role to its names.
# - The role is the agent name without its "_<index>" suffix, for example "collector_1" -> "collector".
# - One name holds the whole value. More names hold one tuple item each.
BENCHMARK_FIELDS = {
    'simple_spread_v4': ('rew', 'collisions', 'min_dists', 'occupied_landmarks'),
    'collect_treasure_v1': {
        'collector': ('holding', 'num_alive'),
        'deposit': ('carrying_matching', 'num_alive'),
    },
    'simple_adversary_v3': {
        'adversary': ('goal_distance_squared',),
        # One distance per landmark in world.landmarks order, then the goal distance
        'agent': {'landmark_dists': slice(None, -1), 'goal_dist': -1},
    },
    'simple_crypto_v3': ('communication', 'goal_color'),
    'simple_speaker_listener_v4': ('reward',),
    'simple_tag_v4': ('collisions',),
    'simple_world_comm_v3': ('collisions',),
    'simple_v3': (),
    'simple_push_v3': (),
    'simple_reference_v3': (),
    'simple_formation_v2': (),
    'simple_line_v2': (),
}


class BenchmarkFields(BaseParallelWrapper):
    '''Replace each agent's {'benchmark_data': value} info with one named key per field.

    A field tuple names the values in order. A field dict maps each name to an index or slice of value.
    '''

    def __init__(self, env, fields):
        super().__init__(env)
        self.fields = fields

    def step(self, actions):
        obs, rewards, terminals, truncations, infos = self.env.step(actions)
        for agent, info in infos.items():
            if 'benchmark_data' not in info:
                continue
            value = info.pop('benchmark_data')
            names = self.fields
            if isinstance(names, dict):
                names = names[agent.rsplit('_', 1)[0]]
            if isinstance(names, dict):
                info.update({key: value[index] for key, index in names.items()})
            elif len(names) == 1:
                info[names[0]] = value
            else:
                info.update(zip(names, value, strict=True))
        return obs, rewards, terminals, truncations, infos


def env_creator(name='simple_spread_v4'):
    return functools.partial(make, name)

def make(name, buf=None, seed=0, max_episode_steps=25, **kwargs):
    '''Make the mpe2 env name. Pass kwargs to its parallel_env.'''
    env = importlib.import_module(f'mpe2.{name}').parallel_env(max_cycles=max_episode_steps, **kwargs)
    if not kwargs.get('continuous_actions'):
        env_step, action_space = env.step, env.action_space
        env.step = lambda actions: env_step({
            agent: atn if action_space(agent).contains(atn) else 0
            for agent, atn in actions.items()})
    if kwargs.get('benchmark_data'):
        env = BenchmarkFields(env, BENCHMARK_FIELDS[name])
    return pufferlib.emulation.PettingZooPufferEnv(env=env, buf=buf)
