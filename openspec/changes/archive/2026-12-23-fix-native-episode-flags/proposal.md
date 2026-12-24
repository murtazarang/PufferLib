# Proposal

## Why

`pufferlib.vector.make(...).recv()` returns `observations, rewards, terminals, truncations, infos, agent_ids, masks`. For native Ocean envs the truncations buffer never reaches the C env (`pufferlib/ocean/env_binding.h:136`, `:421` are commented out), so `truncations` is always False. Many envs also report episode ends wrongly: time limits marked as terminal or not flagged, terminals wiped by the reset in the same step, terminals never set or never cleared, and final rewards zeroed by the reset. A consumer that builds RL targets from `terminals` and `truncations` (casRL) cannot tell where episodes end or whether to bootstrap.

## What Changes

- Hand the truncations buffer to every native env (shared binding) and add a `truncations` field to every built env struct.
- In 23 native envs, make every episode end write the right flag on its row: the task's own end (goal, death, game over) writes a terminal; a step or time limit that is not part of the task writes a truncation; flags are cleared at the start of each step and survive the reset inside that step.
- When a task end and a limit fall on the same row, write terminal only.
- Fix the reward bugs on reset rows in checkers, enduro, terraform and tripletriad, and the timeout row in tower_climb that applies its action to the new episode.
- **BREAKING** for consumers that relied on time limits being reported as terminals: asteroids, slimevolley, onestateworld, pacman, squared, trash_pickup, g2048, go and chain_mdp now report their limits as truncations. snake now reports death as terminal (upstream 4.0 disabled it).

The approved decisions behind this change are recorded in casRL: `~/github/Coordination-At-Scale-RL/human_docs/approved/pufferlib/native-episode-flags/native-episode-flags.md` (A1, B1, C1, D1).

## Capabilities

### New Capabilities
- `ocean-episode-flags`: how native Ocean envs report episode ends through the `terminals` and `truncations` buffers returned by `recv()`.

### Modified Capabilities
<!-- none: the project has no specs yet -->

## Impact

- `pufferlib/ocean/env_binding.h` (2 lines).
- C headers of 23 envs with flag changes: asteroids, battle, blastar, cartpole, chain_mdp, checkers, enduro, g2048, go, grid, impulse_wars, moba, nmmo3, onestateworld, pacman, shared_pool, slimevolley, snake, squared, terraform, tetris, tower_climb, trash_pickup, tripletriad.
- One struct line in each other built env: breakout, memory, pong, template, tmaze, whisker_racer, boids, convert, convert_circle, onlyfish, rware, target, connect4, drive, drone, freeway.
- No new tests in the repo; verification used throwaway drivers (design.md, decision 5).
- No Python API change; no new dependency.
