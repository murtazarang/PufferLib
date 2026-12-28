# Spec Delta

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
