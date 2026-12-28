# Spec Delta

## Purpose

Defines what one row of `recv()` holds, with one meaning for every environment behind `pufferlib.vector.make` with the backend `Serial` or `Multiprocessing`, so that one training loop can treat all rows in the same way. Other backends are not changed (VM-D21). `recv()` gives one row per agent slot, so an env with 3 agents fills 3 rows per step. Toy: 2 envs × 3 agents give 6 rows.

Names in this spec: Row `k` of a lane is the row of one agent slot after step `k`. Row `k` holds the observation `o`, and the reward `r`, terminal flag `d`, truncation flag `t` and mask `m` of the action before it. `final_obs` is the row's slot in the `final_observations` buffer. Toy: lane `b1` plays episode `e5` with 4 actions. `e5_a3` ends `e5`, and row 4 holds its result. `e5_o4` is the final observation, and `e6_o0` is the first observation of the next episode. `reset(s)` on a vector env means `vecenv.async_reset(s)` and then `recv()`.

## ADDED Requirements

### Requirement: The step that ends an episode also resets the env
Every environment SHALL reset in the step that ends its episode. An episode of `T` actions SHALL give `T` rows. The end row SHALL hold the first observation of the next episode, with the reward and the flag of the action that ended the episode. For Gymnasium and PettingZoo envs, the info of this automatic reset SHALL be dropped, and the infos of the step itself SHALL stay (VM-S1, VM-FF1, VM-FF2, VM-FF7, VM 4.4).

#### Scenario: Emulated env reaches its limit
- **WHEN** a Gymnasium env in lane `b1` takes `e5_a3`, and the limit of 4 steps ends `e5`
- **THEN** row 4 has `o = e6_o0`, `r = e5_r3`, `t = 1`, `d = 0`, `m = 1`
- **AND** row 5 has `o = e6_o1` and `r = e6_r0`; no extra row stands between them

#### Scenario: Dict observation
- **WHEN** a nethack env, which has a `Dict` observation, ends `e5` with `e5_a3` at its limit
- **THEN** row 4 holds `e6_o0` in the same flat form as every other row

#### Scenario: Native env that resets late today
- **WHEN** `e5_a3` ends a round of impulse_wars, or a game of connect4, enduro or asteroids (VM-D27, VM-D32, `OX-V1`)
- **THEN** row 4 holds `e6_o0` and the flag

#### Scenario: Frame loop after a reset
- **WHEN** an episode of breakout or whisker_racer ends inside the frame loop of one step
- **THEN** row 4 holds the true `e6_o0`, and no later frame of that step moves `e6`

#### Scenario: Named limit, tower_climb with an open window
- **WHEN** tower_climb is rendered and `e5_a3` reaches the goal
- **THEN** the reset waits for the animation, so row 4 does not hold `e6_o0` (VM 4.4)
- **AND** without a window row 4 holds `e6_o0`

### Requirement: An agent that ends before its env does not reset the env
When one agent ends and its env goes on, and the env cannot restart that agent alone, the environment SHALL give the agent's end row its own flag, reward and final observation. The env SHALL reset when every agent has ended (VM-FF2, VM-D23, VM 4.4).

#### Scenario: PettingZoo agent ends first
- **WHEN** agent `p1` ends on `e0_a1` and the env ends on `e0_a3`
- **THEN** row 2 of `p1` has `o = e0_o2`, `r = e0_r1`, `d = 1`, `m = 1`, and its next action is ignored
- **AND** row 3 of `p1` is a padding row
- **AND** row 4 of `p1` has `o = e1_o0`, `r = d = t = 0`, `m = 0`, and its next action is real

#### Scenario: Agents end in different ways
- **WHEN** agent `p0` has a terminal and agent `p1` a truncation, and no other agent is left
- **THEN** the env resets in that step

#### Scenario: Agent is absent from the reset observation
- **WHEN** `p1` acts with `e0_a3`, the env ends with a truncation and resets, and the reset returns only `p0` (VM-D36)
- **THEN** row 4 of `p1` has `o = 0`, `r = e0_r3`, `t = 1`, `m = 1`
- **AND** row 5 of `p1` is a padding row

### Requirement: An agent that respawns gets its new life in the death row
When an agent dies and starts a new life while the env goes on, the environment SHALL put the first observation of the new life on the death row. The old action SHALL NOT move the new life (VM-S1, VM-S2, VM-FF7, VM-D46).

#### Scenario: battle unit leaves the map
- **WHEN** `e5_a3` moves a battle unit out of bounds
- **THEN** row 4 has `o = e6_o0`, `r = e5_r3`, `d = 1`, `m = 1`, and `final_obs = e5_o4`
- **AND** row 5 has `o = e6_o1`, `r = e6_r0` and no flag

#### Scenario: drone crashes
- **WHEN** `e5_a3` ends the episode of one drone agent (`OX-V10`)
- **THEN** its row 4 has `o = e6_o0` and the flag, and `final_obs = e5_o4`

### Requirement: The flag is on the row of the action that caused the end
An environment SHALL set the end flag on the row of the action that caused the end. The flag SHALL be on that one row only. The reset in the same step SHALL NOT clear it (VM-S2, VM-FF7).

#### Scenario: terraform reaches the goal
- **WHEN** `e5_a3` reaches the goal of a terraform env (`RA-A4`)
- **THEN** row 4 has `d = 1` and `r = 1`, and row 5 has no flag

#### Scenario: impulse_wars time limit
- **WHEN** the time limit of impulse_wars ends `e5` on `e5_a3`
- **THEN** row 4 has `t = 1`, and rows 5 and 6 have `t = 0`

#### Scenario: Shared pool agent dies
- **WHEN** a shared_pool agent dies on `e5_a1`
- **THEN** row 2 has `d = 1`, and no later row of `e5` has a flag for that agent

### Requirement: A row has at most one end flag and a terminal wins
A row SHALL have at most one end flag. When a terminal and a truncation fall on the same row, the environment SHALL write `d = 1` and `t = 0` (VM-S3, VM-FF4).

#### Scenario: Both flags from an emulated env
- **WHEN** the wrapped env returns terminated and truncated for `e5_a3`
- **THEN** row 4 has `d = 1`, `t = 0`

#### Scenario: Death on the limit step
- **WHEN** one of 4 impulse_wars drones dies on the time-out step (`RA-A13`)
- **THEN** that drone has `d = 1`, `t = 0`, and each living drone has `d = 0`, `t = 1`

#### Scenario: mani_skill success on the limit step
- **WHEN** lane `b1` succeeds on its limit step (`MS-M8`)
- **THEN** the row has `d = 1`, `t = 0`

#### Scenario: Named limit, procgen death on the timeout step
- **WHEN** a coinrun player dies on exactly step 1000, the timeout of the game
- **THEN** the row has `t = 1`, `d = 0`, because the library does not tell this death from a timeout (VM-D26)

### Requirement: A state of mani_skill or kinetix that is not finite is a terminal
mani_skill and kinetix SHALL end a lane whose simulator state is not finite with `d = 1`, `t = 0` and `r = 0`. Its `final_obs` SHALL be finite: each value that is not finite becomes 0. The log SHALL count these ends as `nan_end` (VM-S3, VM-S5, VM-D71).

#### Scenario: Broken physics
- **WHEN** `e5_a3` breaks the physics of lane `b1` in mani_skill or kinetix
- **THEN** row 4 has `o = e6_o0`, `r = 0`, `d = 1`, `t = 0`
- **AND** `final_obs` is `e5_o4` with each NaN set to 0
- **AND** the log counts one `nan_end`

#### Scenario: NaN on the limit step
- **WHEN** the state of `b1` breaks on the step that also reaches the limit
- **THEN** the row has `d = 1`, `t = 0`

### Requirement: The reward is the env's own value
`r` SHALL be the env's own reward for the action before the row, also on end rows. No creator SHALL normalize, clip or replace it. The one exception is a NaN end, in its own requirement above (VM-S4, VM-FF10, VM-FF21, VM-D9a, VM-D71).

#### Scenario: HalfCheetah
- **WHEN** the simulator gives the reward −0.577 for an action
- **THEN** the row has `r = -0.577`, and the same state and action give the same reward later in the run

#### Scenario: cartpole end row
- **WHEN** `e5_a3` ends a cartpole episode
- **THEN** row 4 has `r = 1`

#### Scenario: MountainCar
- **WHEN** a car of the continuous MountainCar reaches the goal with `e5_a3`
- **THEN** row 4 holds the env's own reward with the +100
- **AND** each step of the discrete MountainCar before the goal has `r = -1` (`RA-D6`)

#### Scenario: stable_retro score
- **WHEN** `e5_a2` scores 20 points (`SR-V1`)
- **THEN** row 3 has `r = 20`, not 1

#### Scenario: mani_skill reward
- **WHEN** the library's default reward `normalized_dense` of `e5_o2` and `e5_o3` is 0.15 and 0.25 (VM-D72)
- **THEN** rows 2 and 3 have `r = 0.15` and `r = 0.25`

#### Scenario: microrts loss
- **WHEN** `e5_a3` loses a microrts game with no other event, and `reward_weight` has its default `(10, 1, 1, 0.2, 1, 4)` (`MR7`)
- **THEN** row 4 has `r = -10`, the weighted sum of the game's raw rewards

### Requirement: A reward belongs to one step
An environment SHALL pay each reward once, on the row of the action that earned it. It SHALL NOT compute a reward of one episode from the state of another (VM-S4, VM-FF7).

#### Scenario: nmmo3 progress cut
- **WHEN** nmmo3 cuts `e5` on `e5_a3` because of no progress (`RA-A2`)
- **THEN** row 4 has `t = 1` and `r = e5_r3`, and `e5_r2` is not paid again

#### Scenario: blastar bullet death
- **WHEN** a bullet kills the player on `e5_a3` (`RA-A1`)
- **THEN** `r` on row 4 comes from `e5` only, not from the positions of `e6_o0`

#### Scenario: Two-player open_spiel
- **WHEN** `p0` wins connect_four with its action (D-Q9)
- **THEN** the end row has `r = 1` for `p0` and `r = -1` for `p1`
- **AND** a row holds the change of the return in that step, not the running total

### Requirement: The observation holds the env's own values
No creator SHALL transform the values of `o`: no running statistics, no scale, no clip and no clamp. A smaller or grey image and a dtype cast are format choices, not value transforms, so they are allowed. The one exception is a NaN end, in its own requirement above (VM-S5, VM-FF21, VM-D71).

#### Scenario: HalfCheetah
- **WHEN** a driver calls `reset(7)`, takes 20 steps and calls `reset(7)` again
- **THEN** column 0 of the first row is 0.079 both times
- **AND** the dtype is float32, because a cast is a format choice

#### Scenario: CartPole velocity
- **WHEN** the cart velocity of Gymnasium CartPole is above 1
- **THEN** `o` shows that velocity and does not clip it to 1

#### Scenario: mani_skill values
- **WHEN** a position is 2.0 and a velocity is 7.0 (`MS-M5`)
- **THEN** `o` shows 2.0 and 7.0 on reset rows and on step rows

#### Scenario: Atari image
- **WHEN** the atari creator returns a smaller grey image
- **THEN** `o` is the env's frame, made smaller and grey, with no other change

### Requirement: The observation is inside the declared space
Every value of `o` SHALL be inside the observation space that the env declares (VM-S5).

#### Scenario: Ocean envs that leave their space today
- **WHEN** connect4, freeway, drive, drone or template runs for any number of steps (`OX-V4`, `OX-V7`, `OX-V13`, `OX-V18`, `RA-D9`)
- **THEN** every `o` is inside the declared space
- **AND** the opponent's pieces in connect4 are −1, and the declared low bound is −1

### Requirement: The observation shows only its own episode
`o` SHALL show only the episode that it belongs to. On an end row, `o` SHALL NOT show a value of the ended episode (VM-S5).

#### Scenario: moba reward flags
- **WHEN** `e5_a3` sets a reward flag in moba and ends `e5` (`RA-A7`)
- **THEN** the 4 reward flags in `e6_o0` are 0
- **AND** `final_obs` still shows the flags of `e5_a3`

#### Scenario: battle reward and terminal cells
- **WHEN** a battle unit dies on `e5_a3` (VM-D46)
- **THEN** the reward cell and the terminal cell of `e6_o0` are 0

#### Scenario: cooperative_pong frame
- **WHEN** lane `b1` plays cooperative_pong (VM-D41)
- **THEN** each frame shows the paddles and the ball, and is not black

### Requirement: The first row after a reset starts clean
The first row after `vecenv.async_reset(seed)`, which the next `recv()` returns, SHALL hold the first observation of the new episode, with `r = d = t = 0`. It SHALL have `m = 1`, except `m = 0` for an agent that is absent at the reset (VM-S6, VM-FF3, VM-FF12, VM-D33).

#### Scenario: Reset directly after an end row
- **WHEN** a native cartpole row has `d = 1` and the caller resets the vector env
- **THEN** the next row has the new first observation, `r = d = t = 0` and `m = 1`

#### Scenario: Envs that give no first observation today
- **WHEN** asteroids, blastar, enduro, template or whisker_racer is built or reset during `e5`
- **THEN** the first row holds the first observation of the new episode, not zeros and not the old `e5_o2`

#### Scenario: Many agents in one env
- **WHEN** a snake env with 256 snakes is reset
- **THEN** all 256 slots have `r = d = t = 0` and `m = 1`

#### Scenario: Absent PettingZoo agent
- **WHEN** a PettingZoo reset returns no observation for agent `p1`
- **THEN** the first row of `p1` has `m = 0` and `r = d = t = 0`

### Requirement: A reset keeps nothing of the old episode
`vecenv.async_reset(seed)` SHALL keep no state, count, sum or observation of the old episode. A second `async_reset` and its `recv()` SHALL return with both backends (VM-S7, VM-FF21, `RA-A8`, `RA-A9`, `RA-B1`).

#### Scenario: tower_climb count
- **WHEN** tower_climb takes 40 steps and then the caller resets it
- **THEN** its default limit gives `t = 1` after 61 more steps, not after 21

#### Scenario: Motion state
- **WHEN** convert, convert_circle, onlyfish or target gets `reset(7)`, 20 steps and `reset(7)`
- **THEN** the two first rows are equal

#### Scenario: procgen level
- **WHEN** the caller resets coinrun after step 300 of a level (VM-D26)
- **THEN** the first row shows the first frame of a new level

#### Scenario: Second reset with 3 workers
- **WHEN** an env gives infos, and the caller runs `async_reset(1)`, `recv()`, `async_reset(2)`, `recv()` on Multiprocessing with 3 workers
- **THEN** the second `async_reset` returns and the last `recv()` gives the new first rows

#### Scenario: close
- **WHEN** a smac run with 3 workers calls `close()`
- **THEN** 0 worker processes and 0 StarCraft II games stay (VM-S7, VM-FF19)

### Requirement: The mask tells whether the action happened
`m` SHALL be 1 exactly when the agent's action before that row happened. The first row after `reset()` is the exception, because it has no action before it. Every env, also every native env, SHALL report `m`. The reset in the same step SHALL NOT change it (VM-S8, VM-FF2, VM-FF9).

#### Scenario: Agent died before the env end
- **WHEN** shared_pool agent 1 dies on `e5_a1` and the env ends on `e5_a3`
- **THEN** row 4 of agent 1 has `o = e6_o0`, `m = 0` and `r = d = t = 0`
- **AND** row 5 of agent 1 has `m = 1`

#### Scenario: First row after padding
- **WHEN** an agent has padding rows and then starts a new episode in the same-step reset
- **THEN** its first row has `m = 0` with a real observation, and the action chosen from it is real

#### Scenario: Waiting player
- **WHEN** `p1` waits while `p0` moves in two-player connect_four (D-Q9)
- **THEN** both players have a row with `m = 1`, and each row shows that player's own view of the board

### Requirement: Padding rows hold no transition
A padding row SHALL have `r = d = t = 0` and `m = 0`. An agent that ended SHALL have its flag once, with `m = 1`, and then padding rows until its next episode. The rule promises nothing about `o` and the action of a padding row (VM-S9, VM-FF2, VM-FF7, VM-D37).

#### Scenario: shared_pool death
- **WHEN** a shared_pool agent dies on `e5_a1`
- **THEN** row 2 has `d = 1`, `m = 1`, and row 3 has `r = d = t = 0`, `m = 0`

#### Scenario: PettingZoo env keeps reporting a dead agent
- **WHEN** `p1` dies on `e0_a1` and the wrapped env still returns `p1` as terminated
- **THEN** only row 2 of `p1` has `d = 1`; rows 3 and 4 have `d = 0`, `m = 0`

#### Scenario: nmmo3 death reward
- **WHEN** an nmmo3 agent dies and stays dead
- **THEN** its reward of −1 is on the death row only

#### Scenario: Dead agent next to food
- **WHEN** a living shared_pool agent takes food next to an agent that died in this step (`RA-A6`)
- **THEN** the dead agent stays dead, and its next rows have `m = 0`

### Requirement: End rows give the final observation
When the caller asks with `compute_final_obs=True`, `final_obs` on every end row SHALL hold the observation of the ended state, also when only one agent ends. The env SHALL take it before the reset. On other rows it holds an older value. The next requirement names the envs that cannot give it (VM-S10, VM-FF11, VM-D21).

#### Scenario: Limit in lane b1
- **WHEN** `e5_a3` ends `e5` in lane `b1`
- **THEN** `final_obs` of `b1` on row 4 is `e5_o4`, and `o` is `e6_o0`
- **AND** `final_obs` has the shape, the dtype and the flat form of `o`

#### Scenario: Row with no flag
- **WHEN** row 5 of `b1` has no end flag
- **THEN** its `final_obs` slot is not valid and can still hold `e5_o4`

#### Scenario: Agent ends before its env
- **WHEN** PettingZoo agent `p1` ends on `e0_a1` and the env goes on
- **THEN** `final_obs` of `p1` on row 2 is `e0_o2`

#### Scenario: Last move is on the board
- **WHEN** go reaches its cap with a legal last move, or a move ends connect_four (`RA-A3`, `RA-A11`, D-Q9)
- **THEN** `final_obs` shows the board with that last move

#### Scenario: Agent leaves the map
- **WHEN** an impulse_wars drone dies out of bounds
- **THEN** its `final_obs` is computed from the ended state, with the drone's last map cell, and is not `e5_o3`

#### Scenario: minihack River limit
- **WHEN** a River env in minihack ends at its limit or at its goal (VM-D31)
- **THEN** `final_obs` is the true last frame for every key, not zeros

### Requirement: Some sources give no valid final observation
`final_obs` SHALL be valid on every end row, except at the ends that the scenarios name. The env SHALL raise no error at these ends. At a NaN end `final_obs` is finite, but it is not a real state (VM-S10, VM-D20 rule 8, VM-D26, VM-D39, VM-D71).

#### Scenario: No valid value at any end
- **WHEN** `e5_a3` ends an episode of procgen, vizdoom, dm_lab or pysquared, by a limit or by the task
- **THEN** `final_obs` on row 4 is not valid and is not `e5_o4`
- **AND** procgen gives `e6_o0`, vizdoom gives zeros, dm_lab gives `e5_o3`, and pysquared does not fill the slot

#### Scenario: nethack
- **WHEN** a nethack player dies with `e5_a3`
- **THEN** `final_obs` is zeros on every key and is not valid, because the game has no screen after a death
- **AND** if `e5_a3` reaches the step limit and the player is alive, `final_obs` is `e5_o4`

#### Scenario: magent
- **WHEN** a magent agent dies with `e5_a3`
- **THEN** `final_obs` is the view from the dead agent's cell and is not valid, because it can show another agent at the centre
- **AND** if the agent is alive at the step limit, `final_obs` is `e5_o4`

#### Scenario: smac and nmmo
- **WHEN** a smac unit or an nmmo agent dies with `e5_a3`
- **THEN** `final_obs` is not valid: the smac unit gets zeros, and the nmmo agent gets the library's empty observation
- **AND** if the unit or the agent is alive at the step limit, `final_obs` is `e5_o4`

#### Scenario: griddly loss
- **WHEN** a griddly player loses with `e5_a3`, so its avatar is gone
- **THEN** `final_obs` is not valid: the library's player view is all zeros
- **AND** at a win or at the step limit, `final_obs` is `e5_o4`

#### Scenario: Other emulated families
- **WHEN** `e5_a3` ends an episode of craftax, kinetix, mani_skill, stable_retro, cogames, microrts or test, by a limit or by the task, and the simulator state is finite
- **THEN** `final_obs` on row 4 is `e5_o4`

#### Scenario: connect4, drive, drone and freeway
- **WHEN** `e5_a3` ends an episode of connect4, drive, drone or freeway (`OX-V1`, `OX-V10`, `OX-V15`, VM-FF11)
- **THEN** `final_obs` on row 4 is `e5_o4`
- **AND** the end of the freeway clock has `d = 1`, and its `final_obs` is the last observation of that game (VM-D53)

#### Scenario: minihack map that can kill the player
- **WHEN** the player dies with `e5_a3` in a minihack map, for example `MiniHack-LavaCross-Full-v0`
- **THEN** `final_obs` is zeros and is not valid
- **AND** in the River maps `final_obs` is `e5_o4` at the limit and at the goal

### Requirement: Each ended episode is reported once
An env that reports episode sums SHALL report each ended episode once, with the sums of the whole episode, also when a limit cuts it. A report interval in the middle of an episode SHALL NOT split or drop its sums (VM-S21, D-Q5, VM-D49). A logged `episode_length` SHALL count agent steps, not frames. A logged `episode_return` SHALL be the sum of the row rewards `r` of the episode (user, 2026-12-28).

#### Scenario: blastar game with freezes
- **WHEN** one blastar game with two freezes of 30 steps ends, and it is longer than the log interval (`RA-D8`)
- **THEN** its reports give a total of `n = 1`
- **AND** `episode_length` is the number of steps, and `episode_return` is the sum of all its `r`

#### Scenario: shared_pool deaths
- **WHEN** three shared_pool agents die on steps 130, 150 and 200, the env ends on step 200, and the report comes after step 256
- **THEN** the report has `n = 3`, if no agent dies again before step 256

#### Scenario: Agent cut by the limit
- **WHEN** a shared_pool agent lives at the limit, or the random reset of battle cuts a unit
- **THEN** its row has `t = 1`, and its episode is reported

#### Scenario: Emulated env at its limit
- **WHEN** crafter runs with `max_episode_steps=3` and the limit ends `e5` on `e5_a2`
- **THEN** the infos of that row hold `episode_length = 3`, `episode_return` and the achievement sums of `e5`

#### Scenario: Lanes of a batched env
- **WHEN** `e5` of lane `b1` ends after 4 steps in craftax, kinetix or mani_skill (`CX-V8`, `MS-M11`)
- **THEN** `e5` is reported once, with its own length 4, and not as a mean over all lanes on each step

#### Scenario: Length and return of a native env
- **WHEN** `e5` of breakout with frameskip 4 ends with `e5_a3`, and its 4 rows have `r = 0, 1, 0, 2`
- **THEN** its report adds `episode_length = 4`, not 16, and `episode_return = 3`

#### Scenario: Length in agent steps
- **WHEN** a stable_retro game has 363 agent steps (`SR-V2`)
- **THEN** its logged length (`info['episode']['l']` of `RecordEpisodeStatistics`) is 363, not the number of emulator frames
