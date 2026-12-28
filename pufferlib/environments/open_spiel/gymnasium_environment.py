from pdb import set_trace as T

from open_spiel.python.algorithms import mcts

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


def create_bots(state):
    evaluator = mcts.RandomRolloutEvaluator(
        n_rollouts=state.n_rollouts,
        random_state=state.rng
    )

    return [mcts.MCTSBot(
        game=state.env,
        uct_c=2,
        max_simulations=a,
        evaluator=evaluator,
        random_state=state.rng,
        child_selection_fn=mcts.SearchNode.puct_value,
        solve=True,
    ) for a in range(state.min_simulations, state.max_simulations + 1)]
    
def init(state, **kwargs):
    base_init(state, **kwargs)
    state.all_bots = create_bots(state)

def reset(state, seed = None, options = None):
    if seed is not None:
        state.rng.seed(seed)

    new_game(state)
    state.bot = state.rng.choice(state.all_bots)

    if state.rng.rand() < 0.5:
        act(state, state.bot.step(state.state))

    return get_obs(state, state.state.current_player()), {}

def step(state, action):
    player = state.state.current_player()

    if action in state.state.legal_actions():
        act(state, action)

        # Take other move with a bot
        if not state.state.is_terminal():
            act(state, state.bot.step(state.state))

    # Now that we have applied all actions, get the next obs.
    obs = get_obs(state, player)
    reward = state.state.returns()[player]
    info = {}

    # Are we done?
    terminated = state.state.is_terminal()
    if terminated:
        info['win_mcts'] = int(reward==1)

    return obs, reward, terminated, False, info

class OpenSpielGymnasiumEnvironment:
    __init__ = init
    step = step
    reset = reset
    observation_space = property(observation_space)
    action_space = property(action_space)
    render = render
    close = close
