# Spec Delta

## Purpose

Defines the seed of each environment behind `pufferlib.vector.make` with the backend `Serial` or `Multiprocessing`, the random generator that each environment owns, and what one seed repeats. The same seed and the same actions give the same rows on both backends and with every worker count, with the named exceptions. Other backends are not changed (VM-D21).

In this spec, `reset(s)` on a vector env means `vecenv.async_reset(s)` and then `recv()`.

## ADDED Requirements

### Requirement: One seed formula for every env
The seed of an env SHALL be `1 + seed * total_envs + global_index`. `total_envs` is the number of envs of the whole `make` call. `global_index` counts the envs from 0 in lane order, and counts envs, not agents. Two envs of one call SHALL NOT have the same seed. The exceptions are mani_skill and drive, in their own requirements below (VM-S14, RA-C16, VM-FF6, VM-D69, OX-V17).

#### Scenario: Seed 7 with 6 envs in every layout
- **WHEN** a user calls `reset(seed=7)` on 6 envs
- **THEN** the env seeds of lanes b0 to b5 are 43, 44, 45, 46, 47, 48
- **AND** they are the same for one native instance of 6 envs, for 3 native instances of 2 envs, and for 6 emulated envs, with Serial and with Multiprocessing with 3 workers

#### Scenario: Neighbour seeds share nothing
- **WHEN** a user runs 6 envs with `reset(seed=7)` and then with `reset(seed=8)`
- **THEN** the env seeds are 43 to 48 and then 49 to 54

#### Scenario: Agents of one env
- **WHEN** 2 envs with 3 agents each get `reset(seed=7)`
- **THEN** there are two env seeds, 15 and 16, and the 3 agents of one env share its seed

#### Scenario: Tracks of whisker_racer
- **WHEN** 3 whisker_racer instances of 2 envs each get `reset(seed=0)`
- **THEN** the env seeds are 1 to 6, and the six envs drive six different tracks (RA-C6)

### Requirement: Every env owns its random generator
Each env SHALL have its own random generator, set from its env seed. Every random draw of the env SHALL come from it: also a map, a track, an opponent, a bot or a day phase. A draw of one env SHALL NOT change the draws of another env. The one exception is mani_skill, in its own requirement below (VM-S15, RA-C1 to RA-C15, VM-D69). The Python classes `Bandit`, `Memory`, `Squared` and `Continuous` of `ocean/sanity.py` are not part of this change (VM-G8).

#### Scenario: breakout lanes are independent
- **WHEN** two runs use the same seed and the same actions for breakout lane b1, but other actions for lane b0
- **THEN** the rows of b1 are equal in both runs

#### Scenario: Three workers start with different episodes
- **WHEN** Ocean spaces runs with Multiprocessing and 3 workers
- **THEN** the lanes b0, b1 and b2 have three different first observations `e0_o0` (RA-C1)

#### Scenario: enduro day phases
- **WHEN** 3 enduro instances of 2 envs each get `reset(seed=7)`
- **THEN** the six envs have six different day phases (RA-C5)

#### Scenario: Envs with a fixed start state
- **WHEN** every episode of an env starts from one fixed state, as in stable_retro
- **THEN** its lanes can have equal rows until their first different action, and this does not break the rule

### Requirement: No shared or clock-based randomness
An env SHALL NOT take a random number or a seed from the clock, from the C library's shared random stream, or from the global generators of Python, NumPy or torch. An env SHALL NOT change those global generators (VM-S15).

#### Scenario: rware on two clock seconds
- **WHEN** two rware runs with seed 7 and the same actions start more than 1 s apart
- **THEN** all rows of the two runs are equal (RA-C3)

#### Scenario: performance_empiric
- **WHEN** two runs of performance_empiric use seed 7
- **THEN** `e0_o0` is equal in both runs
- **AND** the draws of the caller's global NumPy generator do not change (RA-C14)

#### Scenario: mani_skill reset
- **WHEN** a mani_skill lane ends and starts its next episode
- **THEN** the caller's global torch generator is in the same state as before the step (VM-D69)

### Requirement: The same seed gives the same rows
After `reset(seed)`, the rows SHALL depend only on the seed, the global index of the env and the actions. The backend, the number of workers, the number of instances and the steps before the reset SHALL NOT change them. The only exceptions are the kinetix, mani_skill and drive requirements of this spec (VM-S16, VM-D70, OX-V17).

#### Scenario: Serial equals Multiprocessing
- **WHEN** breakout runs 6 envs with seed 7 and equal actions, once with Serial and `num_workers=1`, and once with Multiprocessing and `num_workers=3`
- **THEN** every lane has equal rows in both runs

#### Scenario: A second reset repeats the first
- **WHEN** HalfCheetah gets `reset(7)`, 20 steps, `reset(7)` and the same 20 actions
- **THEN** the two first rows are equal, and the 20 rows after them are equal (VM-FF21)

#### Scenario: Two builds of nethack
- **WHEN** two nethack builds get `reset(123)` and the same actions over two episodes
- **THEN** their rows are equal, and `e1_o0` differs from `e0_o0` (RA-C11)

#### Scenario: Two runs of crafter
- **WHEN** two crafter runs use seed 7 and equal actions for 2000 rows
- **THEN** all 2000 rows are equal (RA-C10)

#### Scenario: craftax on the GPU
- **WHEN** two craftax runs on the GPU use seed 7 and equal actions
- **THEN** their rows are bit-equal

### Requirement: reset(seed) makes seeded content again
`reset(seed)` SHALL set the generator of each env again, and SHALL make again everything that the env made from its seed when it was built. The automatic reset at an episode end SHALL NOT set the generator again: the next episode SHALL draw on (VM-S16, RA-C15).

#### Scenario: terraform map
- **WHEN** terraform gets `reset(7)`, then `reset(8)`, then `reset(7)`
- **THEN** the first and the third first row are equal, and the map of seed 8 is another map (RA-C8)

#### Scenario: Maps of the next episodes
- **WHEN** lane b1 of tribal_village plays `e0`, `e1` and `e2` with no `reset()` call between them
- **THEN** the three episodes have three different maps (RA-C7)

#### Scenario: One map pool for every seed
- **WHEN** grid or tower_climb is built twice, with seed 7 and with seed 8
- **THEN** the pool of maps is the same in both builds, and the seed only changes which map an env picks (RA-C8)

#### Scenario: A library that takes its seed only at the build
- **WHEN** coinrun gets `reset(7)`, 20 steps and `reset(7)`
- **THEN** both resets give the same first level, although the procgen library takes a seed only when it is built

### Requirement: async_reset without a seed goes on with the generators
`vecenv.async_reset()` with no seed SHALL start a new episode in every env and SHALL keep the generators as they are. As the first reset after the build it SHALL do the same as `async_reset(0)`. The default of `seed` SHALL be `None` in Serial and in Multiprocessing, and both SHALL give the same rows (VM-S17, RA-C17).

#### Scenario: First reset
- **WHEN** one vector env gets `async_reset()` and `recv()` as its first calls, and an equal one gets `async_reset(0)` and `recv()`
- **THEN** the first rows are equal

#### Scenario: Reset in the middle of a run
- **WHEN** a vector env gets `async_reset(7)`, `recv()`, 20 steps, `async_reset()` and `recv()`, once with Serial and once with Multiprocessing with 3 workers
- **THEN** both backends give equal rows after the second reset
- **AND** the generators go on; they do not start again from seed 0

### Requirement: Opponents repeat
An opponent that plays inside an env SHALL give the same moves for the same seed and the same actions, and SHALL keep nothing of the episode before. An env SHALL NOT offer an opponent that cannot do this (VM-S15, VM-S16, VM-D51.3, VM-D73).

#### Scenario: slimevolley opponent memory
- **WHEN** two lanes of slimevolley (Gym) have equal seeds and equal actions over two episodes
- **THEN** their rows are equal, because the library's own opponent plays and its memory is empty at the start of each episode

#### Scenario: open_spiel bot
- **WHEN** a one-player open_spiel env gets `reset(123)`, 20 steps, `reset(123)` and the same 20 actions
- **THEN** the bot plays the same moves, and the rows are equal (RA-C13)

#### Scenario: microrts bots
- **WHEN** microrts runs with `workerRushAI`, `lightRushAI` or `passiveAI` and gets `reset(7)` two times with equal actions
- **THEN** the rows are equal for each of the three opponents
- **AND** the creator refuses the bot `coacAI`, which draws from an unseeded Java generator

### Requirement: kinetix on the GPU is the named exception
kinetix SHALL give bit-equal rows for one seed when JAX runs on the CPU. On the GPU its rows are allowed to differ between two runs with the same seed. kinetix SHALL NOT turn on a deterministic mode of its GPU library, because speed has priority. No env SHALL have a switch that turns the repeat rule off (VM-S16, VM-D70).

#### Scenario: kinetix on the CPU
- **WHEN** two kinetix runs use `JAX_PLATFORMS=cpu`, seed 7 and equal actions
- **THEN** the rows of lane b1 are bit-equal

#### Scenario: kinetix on the GPU
- **WHEN** two kinetix runs on the GPU use seed 7 and equal actions
- **THEN** the env seeds are the same, but the rows of lane b1 can differ in the last digits and more in later rows

### Requirement: mani_skill repeats for one worker layout
mani_skill SHALL have one random generator per instance, not per lane, set from `seed * instances + instance_index`. For the same seed, the same actions and the same number of instances and lanes per instance, its rows SHALL be equal. Another worker layout is allowed to change its rows (VM-S15, VM-S16, VM-D69).

#### Scenario: Same layout
- **WHEN** 3 mani_skill instances of 4 lanes run with seed 7 and equal actions, once with Serial and once with Multiprocessing
- **THEN** the rows are bit-equal

#### Scenario: Lanes that end together
- **WHEN** lanes b1 and b3 of one instance end together with `e5_a3`
- **THEN** both get a new start from one draw of the instance, and the two starts differ
- **AND** if b1 ends alone, its next start can be another one

#### Scenario: Another number of workers
- **WHEN** the same total number of lanes runs with another `num_workers`, so that each instance has another number of lanes
- **THEN** the rows are allowed to differ

### Requirement: drive draws its maps from the seed of an agent slot
drive SHALL have one random generator per agent slot, set from `1 + seed * total_agents + global_slot`, because the number of its envs depends on the maps. An env SHALL draw its map from the generator of its first slot, and SHALL skip a map that has no car to control (VM-S15, OX-V17).

#### Scenario: Maps repeat
- **WHEN** drive gets `reset(7)` in two builds, once with Serial and once with Multiprocessing, with equal actions over two episodes
- **THEN** all rows are equal, also after the change of maps at the end of an episode
- **AND** `reset(8)` gives other maps

### Requirement: drive repeats for one number of agents per instance
For the same seed, the same actions and the same `num_agents` per instance, the rows of drive SHALL be equal. Another `num_agents` per instance is allowed to change its rows, because it cuts the last map of an instance at another car (VM-S16, OX-V17).

#### Scenario: Instances that end at a map border
- **WHEN** every map has 5 cars, and drive runs with seed 7 as 1 instance of 30 agents and as 3 instances of 10 agents
- **THEN** the rows are equal

#### Scenario: Instance that cuts a map
- **WHEN** the last map of an instance has 5 cars and only 2 agent slots are free
- **THEN** the env controls 2 cars, and a run with a larger instance controls all 5, so their rows are allowed to differ

### Requirement: Drawing the screen uses no random number of the env
The drawing code of an Ocean env SHALL NOT draw from the generator of the env (VM 5.1 "Seeds", VM 4.4).

#### Scenario: Rendered impulse_wars run
- **WHEN** impulse_wars runs twice with seed 7 and equal actions, once with rendering and once without
- **THEN** the rendering changes no random number of the env

#### Scenario: Two named envs change when they are rendered
- **WHEN** asteroids or tower_climb is rendered
- **THEN** its rows can still differ from a run without rendering, because its drawing code changes the timing of the step, not its random numbers
