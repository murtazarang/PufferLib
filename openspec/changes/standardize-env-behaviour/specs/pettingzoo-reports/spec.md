# Spec Delta

## MODIFIED Requirements

### Requirement: Key-first PettingZoo infos
The emulated PettingZoo env SHALL return infos from reset and step as a dict from field name to a tuple with one value per agent, in `possible_agents` order. The value of an agent that does not report that field SHALL be `None`. A field that no agent reports SHALL be absent, so infos with no reported field SHALL be `{}`. Infos SHALL contain no key named after an agent.

#### Scenario: Every agent reports the same fields
- **WHEN** the mpe2 `simple_spread_v4` env with `N=3` and `benchmark_data=True` takes one step
- **THEN** infos has exactly the keys `rew`, `collisions`, `min_dists` and `occupied_landmarks`
- **AND** each value is a tuple of 3 values, item `i` from agent `agent_i`

#### Scenario: No agent reports a field
- **WHEN** a PettingZoo env returns an empty dict for every agent, for example mpe2 `simple_spread_v4` with default options, `cooperative_pong_v6` or `battle_v4`
- **THEN** infos is `{}`

#### Scenario: An agent does not report a field
- **WHEN** the mpe2 `simple_adversary_v3` env with `benchmark_data=True` takes one step, so `adversary_0` reports only `goal_distance_squared` and `agent_0`, `agent_1` report only `landmark_dists` and `goal_dist`
- **THEN** infos is `{'goal_distance_squared': (d, None, None), 'landmark_dists': (None, landmark_dists_0, landmark_dists_1), 'goal_dist': (None, goal_dist_0, goal_dist_1)}`

### Requirement: Named mpe2 benchmark fields
With `benchmark_data=True`, the mpe2 creator SHALL report each agent's mpe2 1.2.0 `benchmark_data` value as the named fields of its env and role, and SHALL not report a `benchmark_data` key. A scalar value or a role with one field name SHALL give one field that holds the whole value. The value of a good agent of `simple_adversary_v3` has one distance per landmark and then the goal distance: `landmark_dists` SHALL hold the landmark distances as one tuple, and `goal_dist` SHALL hold the last value. Without `benchmark_data=True`, the creator SHALL not change the infos.

#### Scenario: Field names per env
- **WHEN** an mpe2 env takes one step with `benchmark_data=True`
- **THEN** the infos keys are:
  - `simple_spread_v4`: `rew`, `collisions`, `min_dists`, `occupied_landmarks`
  - `collect_treasure_v1`: `holding` (collectors), `carrying_matching` (deposits), `num_alive` (all)
  - `simple_adversary_v3`: `goal_distance_squared` (adversary), `landmark_dists` and `goal_dist` (good agents)
  - `simple_crypto_v3`: `communication`, `goal_color`
  - `simple_speaker_listener_v4`: `reward`
  - `simple_tag_v4` and `simple_world_comm_v3`: `collisions`
  - `simple_v3`, `simple_push_v3`, `simple_reference_v3`, `simple_formation_v2`, `simple_line_v2`: none, so infos is `{}`

#### Scenario: A tuple value stays one field
- **WHEN** a good agent of `simple_adversary_v3` reports its landmark distances
- **THEN** its item of `landmark_dists` is the whole tuple, with one distance per landmark
- **AND** its item of `goal_dist` is one number

## ADDED Requirements

### Requirement: Infos of an end step are the infos of that step
When a step ends the episode and the env resets in the same step, the emulated PettingZoo env SHALL return the infos of that step, key-first. It SHALL drop the infos of the automatic reset. A `reset()` that the user calls SHALL still return the infos of that reset, key-first (VM-FF2, VM 4.4).

#### Scenario: End row of simple_spread
- **WHEN** the mpe2 `simple_spread_v4` env with `N=3` and `benchmark_data=True` ends `e5` with `e5_a3` and resets in the same step
- **THEN** row 4 holds `e6_o0`
- **AND** the infos of row 4 have the keys `rew`, `collisions`, `min_dists` and `occupied_landmarks`, each with 3 values that `e5_a3` caused

#### Scenario: Infos of the automatic reset
- **WHEN** a PettingZoo env reports the field `start` only in the infos of its reset, and `e5_a3` ends `e5`
- **THEN** the infos of row 4 have no key `start`

#### Scenario: A reset that the user calls
- **WHEN** the user resets the same env
- **THEN** the returned infos have the key `start`, as a tuple with one value per agent
