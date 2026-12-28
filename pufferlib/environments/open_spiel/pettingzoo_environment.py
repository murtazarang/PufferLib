from pdb import set_trace as T

import pufferlib

from pufferlib.environments.open_spiel.utils import (
    new_game,
    act,
    get_obs,
    observation_space,
    action_space,
    init as base_init,
    render,
    close,
)

def init(state, **kwargs):
    base_init(state, **kwargs)
    state.num_actions += 1

def agents(state):
    return state.agents

def possible_agents(state):
    return list(range(state.env.num_players()))

def pz_observation_space(state, agent):
    return observation_space(state)

def pz_action_space(state, agent):
    return action_space(state)

def get_all_obs(state):
    obs = {a: get_obs(state, a) for a in state.possible_agents}
    for a in obs:
        obs[a]['action_mask'][-1] = a != state.state.current_player()

    return obs

def reset(state, seed = None, options = None):
    if seed is not None:
        state.rng.seed(seed)

    new_game(state)
    state.agents = state.possible_agents
    return get_all_obs(state), {a: {} for a in state.agents}

def step(state, actions):
    curr_player = state.state.current_player()
    last_returns = state.state.returns()

    if actions[curr_player] in state.state.legal_actions():
        act(state, actions[curr_player])

    rewards = {a: r - last for a, (r, last) in enumerate(
        zip(state.state.returns(), last_returns))}

    # Are we done?
    is_terminated = state.state.is_terminal()
    terminateds = {a: is_terminated for a in state.possible_agents}
    truncateds = {a: False for a in state.possible_agents}
    infos = {a: {} for a in state.possible_agents}

    if is_terminated:
        state.agents = []

    return get_all_obs(state), rewards, terminateds, truncateds, infos

class OpenSpielPettingZooEnvironment:
    __init__ = init
    step = step
    reset = reset
    agents = lambda state: state.agents
    possible_agents = property(possible_agents)
    observation_space = pz_observation_space
    action_space = pz_action_space
    render = render
    close = close
