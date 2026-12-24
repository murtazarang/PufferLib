# pettingzoo-reports Specification

## Purpose

Defines the shape and field names of the infos that PettingZoo envs return through PufferLib emulation, so that a consumer can read every reported field by name.

## Requirements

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
- **WHEN** the mpe2 `simple_adversary_v3` env with `benchmark_data=True` takes one step, so `adversary_0` reports only `goal_distance_squared` and `agent_0`, `agent_1` report only `dists`
- **THEN** infos is `{'goal_distance_squared': (d, None, None), 'dists': (None, dists_0, dists_1)}`

### Requirement: Named mpe2 benchmark fields
With `benchmark_data=True`, the mpe2 creator SHALL report each agent's mpe2 1.2.0 `benchmark_data` value as the named fields of its env and role, and SHALL not report a `benchmark_data` key. A scalar value or a role with one field name SHALL give one field that holds the whole value. Without `benchmark_data=True`, the creator SHALL not change the infos.

#### Scenario: Field names per env
- **WHEN** an mpe2 env takes one step with `benchmark_data=True`
- **THEN** the infos keys are:
  - `simple_spread_v4`: `rew`, `collisions`, `min_dists`, `occupied_landmarks`
  - `collect_treasure_v1`: `holding` (collectors), `carrying_matching` (deposits), `num_alive` (all)
  - `simple_adversary_v3`: `goal_distance_squared` (adversary), `dists` (good agents)
  - `simple_crypto_v3`: `communication`, `goal_color`
  - `simple_speaker_listener_v4`: `reward`
  - `simple_tag_v4` and `simple_world_comm_v3`: `collisions`
  - `simple_v3`, `simple_push_v3`, `simple_reference_v3`, `simple_formation_v2`, `simple_line_v2`: none, so infos is `{}`

#### Scenario: A tuple value stays one field
- **WHEN** a good agent of `simple_adversary_v3` reports its tuple of distances
- **THEN** its item of `dists` is that whole tuple
