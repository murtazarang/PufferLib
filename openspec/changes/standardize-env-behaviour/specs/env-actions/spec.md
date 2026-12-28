# Spec Delta

## Purpose

Defines how the actions of a policy reach every environment behind `pufferlib.vector.make` with the backend `Serial` or `Multiprocessing`: each action arrives with its own value and type, and an action outside the legal set does no harm.

Names in this spec: row `k` holds the observation `o`, and the reward `r`, terminal flag `d`, truncation flag `t` and mask `m` of the action before it. Toy: lane `b1` plays episode `e5`. `e5_a3` ends `e5`, and row 4 holds its result. `e6_a0` is the action that the policy chooses from row 4.

## ADDED Requirements

### Requirement: Every legal action of an agent that acts is applied
Every legal action of an agent that acts SHALL reach the env and SHALL be applied, also on the limit step and on the first row after an end (VM-S18, VM-FF1, VM-FF2, VM-FF7).

#### Scenario: First action after an end
- **WHEN** row 4 holds `e6_o0` and the policy sends `e6_a0`
- **THEN** the env applies `e6_a0` to `e6`, and row 5 has `o = e6_o1` and `r = e6_r0`

#### Scenario: Last move of a capped go game
- **WHEN** `e5_a3` is a legal go move on the cap step (`RA-A3`)
- **THEN** the move is on the final board and in the score, and then the cap ends `e5`

#### Scenario: Limit step of an Ocean env
- **WHEN** tripletriad, tower_climb or terraform gets `e5_a3` on its limit step, or nmmo3 gets it on its progress-cut step (`RA-A2`)
- **THEN** the env applies `e5_a3` before it ends `e5`

#### Scenario: connect4 after a game end
- **WHEN** a connect4 game ends on `e5_a3` and the policy sends `e6_a0` with a legal column (`OX-V1`)
- **THEN** row 5 shows the piece of `e6_a0` on the new board

#### Scenario: tribal_village agents
- **WHEN** the policy sends an action for each living agent of tribal_village (VM-D23)
- **THEN** every action reaches the env

#### Scenario: Two agents in one native env
- **WHEN** impulse_wars runs in self-play with 3 envs of 2 agents, and one slot gets another action (`RA-B2`)
- **THEN** only the drone of that slot moves in another way

#### Scenario: Named limit, asteroids with an open window
- **WHEN** asteroids is rendered and its render timer runs
- **THEN** the step does not apply the action (VM 4.4)
- **AND** without rendering every action is applied

### Requirement: An action arrives with its own value and type
An action inside the declared action space SHALL arrive at the env with the value that the policy chose and in the type that the env reads. This SHALL hold on both backends and for `Dict` and `Tuple` action spaces (VM-S19, VM-FF17).

#### Scenario: Env that reads its action buffer
- **WHEN** the policy sends 1, 2, 3 to three cogames envs with the Serial backend
- **THEN** the envs do 1, 2, 3, not 0, 0, 0

#### Scenario: int64 actions in a Dict space
- **WHEN** the policy sends `int64` values for a `Dict` action space
- **THEN** the env gets the same values, on Serial and on Multiprocessing

#### Scenario: Float action of an Ocean env
- **WHEN** the policy sends action 1 to the Ocean slimevolley env (`RA-D2`)
- **THEN** the env reads 1.0, not 1.4e-45

### Requirement: An env keeps its own rule for a continuous action outside its bounds
For a continuous (`Box`) action outside the bounds of its action space, an env SHALL keep its own rule. The mujoco envs SHALL keep their clip to the bounds, `ClipAction` (added detail, see the proposal; VM-FF21 and VM 4.4 for mujoco).

#### Scenario: HalfCheetah action above the bound
- **WHEN** the policy sends 1.5 for a joint of HalfCheetah, whose bounds are −1 and 1
- **THEN** the simulator gets 1.0 for that joint

#### Scenario: HalfCheetah action inside the bounds
- **WHEN** the policy sends 0.5 for that joint
- **THEN** the simulator gets 0.5

### Requirement: MultiBinary is n choices of 2
A `MultiBinary(n)` action space SHALL become `n` choices of 2 for the policy. The env SHALL get a row of `n` values, as the policy chose them (VM-S19, VM-FF18).

#### Scenario: Top-level MultiBinary
- **WHEN** an env has the action space `MultiBinary(3)` and the policy sends `[1, 0, 1]`
- **THEN** the policy sees the space `MultiDiscrete([2, 2, 2])`, and the env gets `[1, 0, 1]`

#### Scenario: MultiBinary inside a Dict
- **WHEN** a `Dict` action space holds a `MultiBinary(3)` and the policy sends `[1, 0, 1]` for it
- **THEN** the env gets `[1, 0, 1]` under that key

#### Scenario: MultiDiscrete inside a Dict
- **WHEN** a `Dict` action space holds a `MultiDiscrete`
- **THEN** the vector env builds, and each part keeps its own number of choices

### Requirement: An action outside the legal set is a no-op
A discrete action outside the legal set of an agent SHALL be a no-op. It SHALL NOT crash the env. It SHALL NOT change the state of another agent. For a continuous action outside its bounds, the env keeps its own rule, as stated above (VM-S20, VM-D51.2).

#### Scenario: mpe2 speaker
- **WHEN** the speaker of `simple_speaker_listener_v4` has 3 choices and sends action 4
- **THEN** the env uses action 0 for the speaker, which says symbol 0, and does not raise
- **AND** the listener moves as it chose

#### Scenario: smac unit
- **WHEN** a living smac unit of `b1` sends an action whose mask is 0 (`SM-S9`)
- **THEN** the unit stops, which is action 0 of the policy, and the worker does not crash

### Requirement: An illegal open_spiel move is not played
When the mover of an open_spiel game sends an action that is not legal, the environment SHALL NOT play a move. The board and the mover SHALL stay, the built-in opponent SHALL NOT move, and the row SHALL have `r = 0`, `d = 0` and `m = 1`. This holds for the one-player and the two-player class (VM-S20, VM-D51.2).

#### Scenario: Full column
- **WHEN** column 0 of connect_four is full and `p0` chooses it with `e5_a6`
- **THEN** row 7 has the same board, `r = 0`, `d = 0`, `m = 1`, and `p0` moves again

#### Scenario: Mover sends pass
- **WHEN** `p0` is the mover in the two-player class and sends "pass"
- **THEN** the board stays, both players have `r = 0`, `d = 0`, `m = 1`, and `p0` is still the mover

### Requirement: The waiting player of open_spiel passes
In the two-player open_spiel class, the action space SHALL have one more action, "pass". It SHALL be the one legal action of the waiting player. The env SHALL always ignore the action of the waiting player. The one-player class SHALL keep its action space (D-Q9, VM-D51.2).

#### Scenario: Size of the action space
- **WHEN** a caller builds connect_four
- **THEN** the two-player class has 8 actions, and the one-player class has 7

#### Scenario: Waiting player sends a column
- **WHEN** `p0` is the mover and the waiting player `p1` sends column 3
- **THEN** the env ignores the action of `p1`, and only the move of `p0` changes the board

### Requirement: An env keeps its own rule for an illegal move
An env whose own game rule answers an illegal move SHALL keep that rule in place of the plain no-op. The rule SHALL NOT crash the env (VM-S20, `RA-D3`).

#### Scenario: checkers
- **WHEN** `e0_a0` is not a valid checkers move
- **THEN** row 1 has `r = -1`, `d = 0`, and the board of `e0_o1` equals the board of `e0_o0`
- **AND** the scripted opponent does not move, and `e0_a1` moves the agent's own pieces

#### Scenario: connect4
- **WHEN** the policy sends an illegal move in the Ocean connect4 env
- **THEN** the agent loses the game, as the env's own rule says

### Requirement: The action mask shows the legal set of its row
An action mask is the way for a policy to avoid illegal actions. In microrts, mpe2, open_spiel and smac, the `action_mask` in `o` SHALL show the legal actions of the state in that same `o`, also on the first row after an end (VM-S20, `MR1`, VM-FF2, D-Q9).

#### Scenario: microrts worker
- **WHEN** a map cell of `b1` holds a worker with no enemy near
- **THEN** the mask of that cell has 0 for "attack" on that row

#### Scenario: mpe2 speaker
- **WHEN** `e5_a3` ends `e5` in `simple_speaker_listener_v4`
- **THEN** the speaker's mask on row 4 is `[1, 1, 1, 0, 0]`, as on every other row

#### Scenario: Two-player connect_four
- **WHEN** `p0` is the mover on row 6
- **THEN** the mask of `p0` shows the columns that are not full, and the mask of `p1` shows only "pass"

### Requirement: slimevolley plays the library's opponent
The Gym slimevolley env SHALL use the built-in opponent of its library, not random actions. The opponent's memory SHALL be empty at the start of each episode (VM-D51.3).

#### Scenario: Next episode
- **WHEN** `e5_a3` ends `e5` and `e6` starts in the same step
- **THEN** the opponent starts `e6` with the memory of a new opponent

#### Scenario: Equal lanes
- **WHEN** two lanes have equal seeds and get equal actions over two episodes
- **THEN** their rows are equal

### Requirement: microrts accepts only checked opponents
The microrts creator SHALL accept the opponents `workerRushAI`, `lightRushAI` and `passiveAI`, with `workerRushAI` as the default. Every other name SHALL raise `NotImplementedError` with the reason and the allowed names (VM-D73, VM-I11, `MR5`).

#### Scenario: Default opponent
- **WHEN** a caller builds microrts with no `opponent`
- **THEN** the policy plays against `workerRushAI`

#### Scenario: Opponent that cannot repeat
- **WHEN** a caller passes `opponent="coacAI"` or `opponent="randomBiasedAI"`
- **THEN** the build raises `NotImplementedError`, and the message says that the bot draws from an unseeded Java generator, so its rows cannot repeat for one seed

#### Scenario: Opponent that nobody checked
- **WHEN** a caller passes `opponent="naiveMCTSAI"`
- **THEN** the build raises `NotImplementedError` with "naiveMCTSAI is not checked for repeatable rows. Use workerRushAI, lightRushAI or passiveAI."
