import functools

import pufferlib
import pufferlib.emulation
import pufferlib.environments


def env_creator(name='8m'):
    return functools.partial(make, name)

def make(name, max_episode_steps=None, buf=None, seed=0):
    '''Starcraft Multiagent Challenge creation function

    Support for SMAC is WIP because environments do not function without
    an action-masked baseline policy.'''
    pufferlib.environments.try_import('smac')
    from smac.env.pettingzoo.StarCraft2PZEnv import parallel_env

    env = parallel_env(max_episode_steps, map_name=name)
    env.env.episode_limit = env.max_cycles
    env.reset = functools.partial(reset, env, env.reset)
    env.step = functools.partial(step, env, env.step)
    env = pufferlib.PettingZooTruncatedWrapper(env)
    env = pufferlib.MultiagentEpisodeStats(env)
    return pufferlib.emulation.PettingZooPufferEnv(env, buf=buf)

def reset(env, smac_reset, seed=None):
    if seed is None:
        return smac_reset(), {}

    # The game takes a seed only at launch
    game = env.env
    game.close()
    game._seed = seed
    game._episode_count = 0
    max_reward = game.max_reward
    game.reset()
    game.max_reward = max_reward
    env.agents = env.possible_agents[:]
    env.frames = 0
    return env._observe_all(), {}

def step(env, smac_step, actions):
    game = env.env
    for agent, atn in actions.items():
        if not game.get_avail_agent_actions(env.agents_id[agent])[atn + 1]:
            actions[agent] = 0

    cuts = game.timeouts + game.force_restarts
    wins = game.battles_won
    obs, rewards, terminals, truncations, infos = smac_step(actions)
    for agent in infos:
        infos[agent]['battle_won'] = game.battles_won - wins

    # SMAC reports its limit and a crashed game as terminals
    if game.timeouts + game.force_restarts > cuts:
        for agent in terminals:
            truncations[agent] = game.agents[env.agents_id[agent]].health > 0
            terminals[agent] = not truncations[agent]

    return obs, rewards, terminals, truncations, infos
