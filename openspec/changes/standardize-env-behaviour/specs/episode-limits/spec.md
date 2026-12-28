# Spec Delta

## Purpose

Defines how an environment behind `pufferlib.vector.make` with the backend `Serial` or `Multiprocessing` counts and limits its own episode steps, how a user sets that limit, and which flag the limit writes. A consumer then needs only `d` and `t` and never counts steps itself. Other backends are not changed (VM-D21).

## ADDED Requirements

### Requirement: The environment owns its step limit
Each environment SHALL count its own steps and SHALL end its own episode at its limit. The vector layer and the emulation wrappers SHALL NOT count steps. A settable limit SHALL be an argument of the env creator. No limit SHALL be a keyword of `pufferlib.vector.make` (VM-S11, D-Q2).

#### Scenario: The env stops at the limit
- **WHEN** the env of lane b1 is built with `max_episode_steps=4` and is alive after `e5_a3`
- **THEN** row 4 holds `o = e6_o0`, `r = e5_r3`, `d = 0`, `t = 1`, `m = 1`
- **AND** the final observation of that row is `e5_o4`

#### Scenario: The limit is not a keyword of make
- **WHEN** a user calls `pufferlib.vector.make(creator, backend=Serial, num_envs=2, max_episode_steps=4)`
- **THEN** `make` raises an error for an invalid argument
- **AND** the same number given in `env_kwargs` reaches the env creator

#### Scenario: A reset starts the count again
- **WHEN** tower_climb with its default limit runs 40 steps, `reset()` is called, and the new episode does not reach the goal
- **THEN** the limit row comes after 61 more steps, not after 21 (RA-A9)

### Requirement: A step limit is a truncation
When an episode ends at a step limit and the task did not end, the row SHALL have `t = 1` and `d = 0`. When the task ends, the row SHALL have `d = 1` and `t = 0`, also when both fall on the same step (VM-S3, VM-S11, D-N2).

#### Scenario: nethack at its limit
- **WHEN** nethack runs with `max_episode_steps=5000` and the player is alive after `e5_a4999`
- **THEN** the row of `e5_a4999` has `t = 1, d = 0`

#### Scenario: A death on the limit step
- **WHEN** the nethack player dies from `e5_a4999`
- **THEN** the row has `d = 1, t = 0`

#### Scenario: Limits that came out as a terminal
- **WHEN** crafter, minihack, minigrid, slimevolley (Gym), pokemon_red, pysquared, vizdoom, drive, drone, craftax, kinetix, smac, cogames or microrts reaches its step limit and the task did not end
- **THEN** the row has `t = 1, d = 0` (VM-D29, OX-V11, OX-V16, VM-D68)

#### Scenario: A drone crashes on the limit step
- **WHEN** drone runs with `max_episode_steps=200`, one agent is alive after `e5_a199` and another agent crashes with `e5_a199`
- **THEN** the living agent has `t = 1, d = 0`
- **AND** the crashed agent has `d = 1, t = 0`

#### Scenario: dm_lab task end
- **WHEN** a dm_lab level ends itself with `e5_a3` before the episode length, as `tests/final_reward_test` does on step 10
- **THEN** row 4 has `d = 1, t = 0` (RA-A10). `seekavoid_arena_01` never ends itself: its last apple reloads the map, so it gives only `t`

#### Scenario: smac win on the limit step
- **WHEN** a smac team wins map `8m` on step 120, the limit of the map
- **THEN** the row has `d = 1, t = 0`
- **AND** units that are alive on step 120 with no win and no defeat have `t = 1, d = 0` (SM-S6)

#### Scenario: Time limit of an old gym env
- **WHEN** an old `gym` env stops at its time limit on the step of `e5_a3`
- **THEN** row 4 has `t = 1, d = 0` (VM-D9a)

### Requirement: The limit is set with max_episode_steps
An env with a settable step limit SHALL take the creator argument `max_episode_steps`. The value SHALL be the largest number of agent steps in one episode. The creator SHALL convert it to the argument and the unit of its env (VM-S12, D-N1, D-N3, VM-D30).

#### Scenario: CartPole with a longer limit
- **WHEN** Ocean CartPole is built with `max_episode_steps=500` and the pole does not fall
- **THEN** the row of `e5_a499` has `t = 1, d = 0`, and no earlier row of `e5` has a flag

#### Scenario: Frames
- **WHEN** Breakout with frameskip 4 is built with `max_episode_steps=27000`
- **THEN** the env ends the episode after 27000 agent steps, and the frames that its reset plays do not count
- **AND** the one exception is double_dunk with `repeat_action_probability > 0`, whose limit can be some steps off, because its reset plays a random number of frames

#### Scenario: Seconds
- **WHEN** dm_control walker, with a control step of 0.025 s, is built with `max_episode_steps=1000`
- **THEN** the episode ends after 1000 agent steps

#### Scenario: Envs with their own name for the limit
- **WHEN** mpe2, magent, butterfly, tribal_village, trash_pickup or terraform is built with `max_episode_steps=N`
- **THEN** the env stops after `N` agent steps, and the user does not pass `max_cycles`, `max_steps` or `reset_frequency`

#### Scenario: A larger number replaces the built-in limit
- **WHEN** minihack River, whose own limit is 350, is built with `max_episode_steps=400` and the task does not end
- **THEN** the episode has 400 steps

### Requirement: The default limit is today's real length
Without the argument, an env with a settable limit SHALL stop at the real episode length that it has today. minigrid SHALL run to its own limit, and PufferLib's cut at step 100 SHALL NOT exist (VM-S12, D-N2, D-N3, VM-D29).

#### Scenario: Ocean defaults
- **WHEN** an Ocean env is built without `max_episode_steps` and the task does not end
- **THEN** the limit row comes after this number of agent steps: cartpole 200, tripletriad 30, asteroids 901, onestateworld 1000, shared_pool 1001, tower_climb 61, impulse_wars 900 in its limited mode, pacman 10000, tetris 10000, slimevolley 3001, drive 90, drone 1023, terraform 8192, trash_pickup 300

#### Scenario: Defaults of the emulated families in the casRL catalog
- **WHEN** one of these envs is built without `max_episode_steps` and the task does not end
- **THEN** the limit row comes after this number of agent steps: box2d 1000; CartPole-v0 200, CartPole-v1 500, MountainCar-v0 200, MountainCarContinuous-v0 999; mujoco 1000, but Reacher 50 and Pusher 100; mpe2 25; magent 1000; butterfly 900; dm_control walker 1000; dm_lab 1200; tribal_village 1000; crafter 10000; minihack the number of the map (River 350); nethack 5000; slimevolley (Gym) 600; pokemon_red 20480 (VM 6.2)
- **AND** vizdoom stops at 2100 tics, which is 2100 ÷ `frame_skip` agent steps
- **AND** atari has no limit

#### Scenario: minigrid runs to its own limit
- **WHEN** minigrid LavaGapS7 is built without `max_episode_steps` and the task does not end
- **THEN** no row has a flag at step 100, and the row at step 196 has `t = 1`

#### Scenario: Defaults of the emulated families that the casRL catalog did not have
- **WHEN** one of these envs is built without `max_episode_steps`
- **THEN** its limit is: craftax 100000 (Craftax Classic 10000), kinetix 256, mani_skill 50 (PegInsertionSide 100), smac the number of the map (`8m` 120), cogames 1000, nmmo 1024, microrts 2000, griddly no limit (VM 6.6)

### Requirement: Values made from the limit follow the argument
A log value or an observation that an env computes from its step limit SHALL use the `max_episode_steps` of that env, not a fixed number (D-N3, VM-D29).

#### Scenario: CartPole performance log
- **WHEN** Ocean CartPole runs with `max_episode_steps=500` and an episode has 500 steps
- **THEN** the reported `perf` is at most 1, not 2.5

#### Scenario: tetris time observation
- **WHEN** Ocean tetris runs with `max_episode_steps=500`
- **THEN** the observation that shows the game time is divided by 500, not by 10000

### Requirement: Limits do not leak between envs
The `max_episode_steps` of one env SHALL NOT change the limit of another env in the same process (NM-V11).

#### Scenario: Two nmmo limits
- **WHEN** the nmmo env of lane b1 gets `max_episode_steps=4` and the env of lane b2 keeps the default 1024
- **THEN** b1 has its limit row after 4 steps, and b2 goes on

### Requirement: None means no limit
`max_episode_steps=None` SHALL mean that the env runs with no step limit. Only the creators of atari, terraform, impulse_wars outside its limited mode, griddly and cogames SHALL take `None` with this meaning. Every other limit SHALL be an integer with a real default (VM-S13, VM-D38), except the creators of the scenario below.

#### Scenario: Creators of many scenarios
- **WHEN** procgen (VM-D35), smac (`SM-S7`), minigrid, minihack, vizdoom or mani_skill (`MS-M10`) gets `max_episode_steps=None`
- **THEN** the env uses the limit of its own scenario, for example 1000 for coinrun and 120 for smac `8m`
- **AND** dm_lab defaults to 1200 steps for every level, the length of `seekavoid_arena_01`, its one catalog level

#### Scenario: terraform without a limit
- **WHEN** terraform is built with `max_episode_steps=None`
- **THEN** no row has `t = 1`, and only a solved map ends an episode

#### Scenario: cogames without a limit
- **WHEN** cogames is built with `max_episode_steps=None`
- **THEN** the env does not stop at step 1000

#### Scenario: CartPole-v0 states its number
- **WHEN** the Gymnasium `CartPole-v0` creator is built without `max_episode_steps`
- **THEN** its limit is the integer 200, and the creator does not state `None`, because Gymnasium keeps its cut at 200 when it gets `None`

### Requirement: The impulse_wars limit fits its mode
The limited mode of impulse_wars is `is_training` and `num_drones != num_agents`. Without the argument, `max_episode_steps` SHALL be 900 in the limited mode and `None` in every other mode, so the default never raises. An explicit value that does not fit the mode SHALL raise `ValueError` when the env is built: a number outside the limited mode, or `None` in it (VM-S12, VM-D34, VM-I12).

#### Scenario: Default in each mode
- **WHEN** impulse_wars is built without `max_episode_steps`, once with `num_drones=2, num_agents=1, is_training=True` and once in self-play with `num_drones=2, num_agents=2`
- **THEN** both builds succeed
- **AND** the first env has the limit 900, and the second env has no step limit

#### Scenario: Limited mode
- **WHEN** impulse_wars is built with `num_drones=2`, `num_agents=1`, `is_training=True` and `max_episode_steps=900`
- **THEN** a round that is still running after 900 agent steps ends with `t = 1`

#### Scenario: Self-play with a number
- **WHEN** impulse_wars is built with `num_drones=2`, `num_agents=2` and `max_episode_steps=900`
- **THEN** the constructor raises `ValueError`

#### Scenario: Limited mode without a number
- **WHEN** impulse_wars is built in its limited mode with an explicit `max_episode_steps=None`
- **THEN** the constructor raises `ValueError`

### Requirement: The procgen limit is fixed per game
The procgen creator SHALL accept `max_episode_steps` only as the timeout of its game. `None`, which is the default, SHALL select that timeout, and any other value SHALL raise `ValueError`. An end at the timeout with the level not complete SHALL give `t = 1, d = 0`; every other end SHALL give `d = 1, t = 0` (VM-D26, VM-D35).

#### Scenario: Timeout table
- **WHEN** a procgen env is built without `max_episode_steps`
- **THEN** its limit is: bigfish 6000; bossfight and plunder 4000; leaper and maze 500; jumper with `distribution_mode='memory'` 2000; caveflyer, chaser, climber, coinrun, dodgeball, fruitbot, heist, jumper in its other modes, miner, ninja and starpilot 1000

#### Scenario: A number that is not the timeout
- **WHEN** coinrun is built with `max_episode_steps=500`
- **THEN** the creator raises `ValueError`

#### Scenario: None on procgen
- **WHEN** coinrun is built with `max_episode_steps=None`
- **THEN** the build succeeds, and the limit is 1000, the timeout of the game

#### Scenario: Timeout and win on step 1000
- **WHEN** a coinrun level ends on `e5_a999`
- **THEN** the row has `t = 1, d = 0` if the level is not complete, and `d = 1, t = 0` if the level is complete

#### Scenario: A death on the timeout step stays a named limit
- **WHEN** the coinrun player dies on exactly step 1000
- **THEN** the row has `t = 1, d = 0`, because the library does not tell this death from a timeout (VM 4.4)

### Requirement: An env with no settable limit has no such argument
An env whose episode length is not a settable step limit SHALL NOT have the argument `max_episode_steps`. A clock or a fixed length that is part of the task SHALL give `d = 1` (VM-S13, VM-D28, VM-D53).

#### Scenario: g2048 has a cap that grows
- **WHEN** g2048 is built with `max_episode_steps=1000`
- **THEN** the constructor raises `TypeError`
- **AND** without that argument its own cap grows with the largest tile and the score, as today

#### Scenario: freeway clock
- **WHEN** the game clock of freeway ends after action 2040
- **THEN** the row has `d = 1, t = 0`, and freeway has no `max_episode_steps`

#### Scenario: Other envs with no argument
- **WHEN** a user builds any other env, for which this spec names no such argument, for example go, squared, pysquared, chain_mdp, grid, nmmo3, battle, memory, password, stochastic, breakout, pong, snake, blastar, checkers, moba, connect4, enduro, whisker_racer, tmaze, boids, bsuite, open_spiel, stable_retro or test
- **THEN** the env has no argument `max_episode_steps`

#### Scenario: stochastic horizon is part of the task
- **WHEN** Ocean stochastic is built with `horizon=40`
- **THEN** the episode ends after 40 steps with `d = 1` (RA-D4)
