from pdb import set_trace as T
import numpy as np

import gymnasium



def init(self, 
    env,
    n_rollouts,
    min_simulations,
    max_simulations
    ):
    #state.num_agents = state.env.num_players()
    return self.__dict__.update(
        env=env,
        type=env.get_type(),
        n_rollouts=n_rollouts,
        min_simulations=min_simulations,
        max_simulations=max_simulations,
        state=None,
        agents=[],
        num_actions=env.num_distinct_actions(),
        rng=np.random.RandomState(),
    )

def observation_space(state):
    return gymnasium.spaces.Dict({
        'obs': gymnasium.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(state.env.observation_tensor_size(),),
            dtype=np.float32,
        ),
        'action_mask': gymnasium.spaces.Box(
            low=0,
            high=1,
            shape=(state.num_actions,),
            dtype=np.int8
        )
    })

def action_space(state):
    return gymnasium.spaces.Discrete(state.num_actions)

def render(state, mode=None) -> None:
    if mode == "human":
        print(state.state)

def close(state):
    pass

def new_game(state):
    state.state = state.env.new_initial_state()
    solve_chance_nodes(state)

def act(state, action):
    state.state.apply_action(action)
    solve_chance_nodes(state)

def get_obs(state, player):
    mask = np.zeros(state.num_actions, dtype=np.int8)
    mask[state.state.legal_actions(player)] = 1
    return {
        'obs': np.array(state.state.observation_tensor(player), dtype=np.float32),
        'action_mask': mask,
    }

def solve_chance_nodes(state):
    # After applying action(s), there could be chance nodes.
    # E.g. if env has to figure out, which agent's action should get
    # resolved first in a simultaneous node.
    # Chance node(s): Sample a (non-player) action and apply.
    while state.state.is_chance_node():
        assert state.state.current_player() == -1
        actions, probs = zip(*state.state.chance_outcomes())
        action = state.rng.choice(actions, p=probs)
        state.state.apply_action(action)
