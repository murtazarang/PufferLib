# Spec Delta

## MODIFIED Requirements

### Requirement: Truncations reach every native environment
Every native Ocean environment SHALL write its truncation flags into the `truncations` buffer that the vector API returns.

#### Scenario: CartPole time limit is visible
- **WHEN** a CartPole episode reaches its `max_episode_steps` (constructor argument, default 200) without the pole falling
- **THEN** `recv()` returns `truncations = True` and `terminals = False` for that env on that row

#### Scenario: CartPole with another limit
- **WHEN** CartPole is built with `max_episode_steps=500` and the pole does not fall
- **THEN** the row of step 200 has `truncations = False`, and the row of step 500 has `truncations = True` (VM-S12)

### Requirement: Flags describe only the current step
Each environment SHALL clear its `terminals` and `truncations` at the start of every step, so a flag is True only on the row of the end it reports. A reset inside the step SHALL NOT clear them, so the flag of the step that ends an episode survives the reset of that same step (VM-FF7).

#### Scenario: blastar terminal does not stick
- **WHEN** a blastar game ends on one row and the next step runs
- **THEN** the next row has `terminals = False` unless that step also ends a game

#### Scenario: impulse_wars time limit survives the reset
- **WHEN** the impulse_wars time limit ends `e5` with `e5_a3`, and the env resets in the same step
- **THEN** row 4 holds `e6_o0` with `truncations = True`
- **AND** row 5 has `truncations = False`

#### Scenario: tripletriad win survives the reset
- **WHEN** a tripletriad game ends with `e5_a3`, and the env resets in the same step
- **THEN** row 4 holds `e6_o0` with `terminals = True`
- **AND** row 5 has `terminals = False`

### Requirement: The task's own end writes a terminal
An episode end caused by the task itself (goal reached, death, game over, puzzle solved) SHALL write `terminals = True` for the affected agents on that row, and the reset inside the same step SHALL NOT clear it.

#### Scenario: checkers game over survives the reset
- **WHEN** a checkers game ends and the env resets inside the same step
- **THEN** that row has `terminals = True`

#### Scenario: terraform solved
- **WHEN** a terraform map is solved (`current_total_delta < 0.01`)
- **THEN** that row has `terminals = True` for all agents

#### Scenario: freeway game clock
- **WHEN** the game clock of freeway ends after action 2040
- **THEN** that row has `terminals = True` and `truncations = False`, because the clock is part of the task (VM-D53)

### Requirement: Limits outside the task write a truncation
An episode end caused by a step or time limit that is not part of the task SHALL write `truncations = True` and `terminals = False`, including limits that pay a penalty and fixed horizons of envs that never end by themselves.

#### Scenario: tripletriad step cap
- **WHEN** a tripletriad game is still running at its `max_episode_steps` (constructor argument, default 30)
- **THEN** that row has `truncations = True` and `terminals = False`

#### Scenario: chain_mdp horizon
- **WHEN** a chain_mdp episode reaches `size + 9` steps
- **THEN** that row has `truncations = True` and `terminals = False`

#### Scenario: asteroids tick limit
- **WHEN** an asteroids episode reaches its `max_episode_steps` (constructor argument, default 901 agent steps)
- **THEN** that row has `truncations = True` and `terminals = False`

#### Scenario: drone step limit
- **WHEN** a drone agent is alive at its `max_episode_steps` (constructor argument, default 1023)
- **THEN** that row has `truncations = True` and `terminals = False` for that agent (OX-V11)

#### Scenario: drive step limit
- **WHEN** a drive episode reaches its `max_episode_steps` (constructor argument, default 90)
- **THEN** that row has `truncations = True` and `terminals = False` for every agent, also for an agent that crashes or reaches its goal on that step (OX-V15, OX-V16)
- **AND** a crash or a goal on another row changes only the reward, with no flag

#### Scenario: drive changes its maps
- **WHEN** drive is built with `resample_frequency=100` and `max_episode_steps=90`
- **THEN** the new maps start on row 180, the first end row after 100 steps, and only rows 90 and 180 have a flag (OX-V16)

### Requirement: The end row keeps the final reward
The reset inside a step SHALL NOT change the reward of that step, and a reset row SHALL NOT repeat a reward from an earlier step.

#### Scenario: checkers final reward
- **WHEN** a checkers game ends with reward ±1 and the env resets inside the same step
- **THEN** that row has reward ±1

#### Scenario: terraform time limit row
- **WHEN** terraform resets at its `max_episode_steps` (constructor argument)
- **THEN** that row's rewards are those of that step, not the previous step's

## ADDED Requirements

### Requirement: Masks survive the same-step reset
Each environment in which an agent can be dead while its env goes on SHALL write the mask of every agent at the start of each step: 1 for an agent that acts in this step and 0 for every other agent. The reset inside the step SHALL NOT change a mask (VM-FF7, VM-FF9, VM-S8).

#### Scenario: shared_pool agent that died earlier
- **WHEN** shared_pool agent 1 dies on `e5_a1`, and the env ends with `e5_a3` and resets in the same step
- **THEN** row 4 of agent 1 holds `o = e6_o0` with `masks = 0`, reward 0 and no flag
- **AND** row 5 of agent 1 has `masks = 1`

#### Scenario: nmmo3 and impulse_wars dead agents
- **WHEN** an nmmo3 player or an impulse_wars drone is dead and waits for its respawn or for the round end
- **THEN** its rows have `masks = 0`, reward 0 and no flag

### Requirement: CartPole pays its step reward on end rows
Ocean CartPole SHALL pay its step reward 1 on every step, also on the row with `terminals = True` and on the row with `truncations = True` (VM-S4, VM-FF10).

#### Scenario: The pole falls
- **WHEN** the pole falls with `e5_a3`
- **THEN** row 4 has reward 1 and `terminals = True`, and the sum of the rewards of `e5` is 4

#### Scenario: The time limit
- **WHEN** a CartPole episode with the default limit ends at step 200 without the pole falling
- **THEN** that row has reward 1 and `truncations = True`, and the sum of the rewards of the episode is 200
