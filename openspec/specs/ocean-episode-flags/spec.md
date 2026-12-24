# ocean-episode-flags Specification

## Purpose

Native Ocean environments report each episode end on the row where it happens, through the `terminals` and `truncations` buffers that `recv()` returns, so training code can stop and bootstrap targets correctly.

## Requirements

### Requirement: Truncations reach every native environment
Every native Ocean environment SHALL write its truncation flags into the `truncations` buffer that the vector API returns.

#### Scenario: CartPole time limit is visible
- **WHEN** a CartPole episode reaches `MAX_STEPS` = 200 steps without the pole falling
- **THEN** `recv()` returns `truncations = True` and `terminals = False` for that env on that row

### Requirement: Flags describe only the current step
Each environment SHALL clear its `terminals` and `truncations` at the start of every step, so a flag is True only on the row of the end it reports.

#### Scenario: blastar terminal does not stick
- **WHEN** a blastar game ends on one row and the next step runs
- **THEN** the next row has `terminals = False` unless that step also ends a game

### Requirement: The task's own end writes a terminal
An episode end caused by the task itself (goal reached, death, game over, puzzle solved) SHALL write `terminals = True` for the affected agents on that row, and the reset inside the same step SHALL NOT clear it.

#### Scenario: checkers game over survives the reset
- **WHEN** a checkers game ends and the env resets inside the same step
- **THEN** that row has `terminals = True`

#### Scenario: terraform solved
- **WHEN** a terraform map is solved (`current_total_delta < 0.01`)
- **THEN** that row has `terminals = True` for all agents

### Requirement: Limits outside the task write a truncation
An episode end caused by a step or time limit that is not part of the task SHALL write `truncations = True` and `terminals = False`, including limits that pay a penalty and fixed horizons of envs that never end by themselves.

#### Scenario: tripletriad step cap
- **WHEN** a tripletriad game is still running at `MAX_EPISODE_LENGTH` = 30 steps
- **THEN** that row has `truncations = True` and `terminals = False`

#### Scenario: chain_mdp horizon
- **WHEN** a chain_mdp episode reaches `size + 9` steps
- **THEN** that row has `truncations = True` and `terminals = False`

#### Scenario: asteroids tick limit
- **WHEN** an asteroids episode reaches `MAX_TICK`
- **THEN** that row has `truncations = True` and `terminals = False`

### Requirement: A task end wins over a limit on the same row
When a task end and a limit fall on the same row, the environment SHALL write `terminals = True` and `truncations = False`.

#### Scenario: squared target on the cap step
- **WHEN** the squared agent reaches the target on the same step the `3·size` cap fires
- **THEN** that row has `terminals = True`, `truncations = False` and reward `+1`

### Requirement: Death that ends an agent's life is terminal
When an agent dies and its episode is logged and restarted (respawn) while other agents continue, the environment SHALL write `terminals = True` for that agent on that row.

#### Scenario: snake death
- **WHEN** a snake hits a wall or a body and respawns
- **THEN** that row has `terminals = True` for that snake only

### Requirement: The end row keeps the final reward
The reset inside a step SHALL NOT change the reward of that step, and a reset row SHALL NOT repeat a reward from an earlier step.

#### Scenario: checkers final reward
- **WHEN** a checkers game ends with reward ±1 and the env resets inside the same step
- **THEN** that row has reward ±1

#### Scenario: terraform time limit row
- **WHEN** terraform resets at `reset_frequency`
- **THEN** that row's rewards are those of that step, not the previous step's

### Requirement: Environments without episode ends write no flags
An environment that never ends an episode SHALL leave `terminals` and `truncations` False on every row.

#### Scenario: boids
- **WHEN** boids runs for any number of steps
- **THEN** every row has `terminals = False` and `truncations = False`
