# Design

## Context

See proposal.md (Why). The per-env diffs, with `origin/3.0` line anchors and the comparison against upstream 4.0, are already written and reviewed:

- `~/github/Coordination-At-Scale-RL/agent_docs/pufferlib/native-flags-upstream/1797993220/UpstreamFlagsA.md`: shared binding; asteroids, battle, blastar, cartpole, checkers, slimevolley, enduro, g2048.
- `.../UpstreamFlagsB.md`: go, grid, impulse_wars, moba, nmmo3, onestateworld, pacman, shared_pool.
- `.../UpstreamFlagsC.md`: snake, squared, terraform, tetris, tower_climb, trash_pickup, tripletriad, chain_mdp.
- `~/github/Coordination-At-Scale-RL/agent_docs/pufferlib/native-truncation-scan/1797988051/report.md`: the first scan, including the struct-field-only list.

Base: branch `3.0-truncation` from `3.0` at `3b5c6046`, identical to upstream `PufferAI/PufferLib` `3.0`.

## Goals / Non-Goals

**Goals:**
- The fewest lines per env (1 to about 7) that satisfy specs/ocean-episode-flags.

**Non-Goals:**
- A final-observation buffer for truncation rows (the consumer gives the truncated action weight 0).
- Porting 4.0's vecenv or its float buffers.
- Fixing non-flag behaviour beyond the listed reward rows: cartpole's reward 0 on done rows, tripletriad's idle row after a win, nmmo3's repeated death reward, impulse_wars dead drones between death and round end.

## Decisions

1. **Per-env clear at the top of `c_step`, not a central clear.** 4.0 clears centrally in its vecenv (`origin/4.0:src/vecenv.h:288-289`). In 3.0 many wrappers call `env_init` on buffer slices and then `vectorize`, so the binding never holds the whole array, and 3.0 envs have no common agent-count field. A central clear is not smaller here.
2. **A `truncations` field in every built env struct.** Uncommenting the binding assignment makes it a compile error for any struct without the field. One line per env is cheaper than a macro guard.
3. **Classification of ends (approved in casRL, A1 B1 C1 D1):**
   - Penalised caps (tripletriad, squared, go) and tower_climb's cap are truncations.
   - chain_mdp's `size + 9` horizon is a truncation.
   - A task end and a limit on one row write terminal only. squared therefore checks the target before the cap; tower_climb returns after its timeout reset; impulse_wars labels a real round end on the `stepsLeft == 0` frame as terminal.
   - Death with respawn is terminal for that agent (snake, nmmo3, shared_pool, impulse_wars).
4. **Take 4.0's fix only where it matches these definitions:** the g2048 and go `c_reset` no longer clearing terminals, snake's per-snake clear placement, terraform's rewards clear before the end branch. Do not take 4.0's time limits as terminals, nmmo3's terminal-on-kill placement, or snake's disabled death terminal.
5. **Verification uses throwaway drivers; no new tests are added to the repo.** Each driver steps the env's Python class with scripted or random actions until an end path fires and checks `terminals`, `truncations` and the end-row reward on that row. Where a path cannot be reached by a short driver, it uses env parameters or Python-visible state; otherwise the path is checked by review only.

## Risks / Trade-offs

- [Consumers that treat time limits as terminals change behaviour] → Listed as BREAKING in the proposal; casRL is the consumer and wants this.
- [Some end paths are hard to trigger in a test (moba ancient destroyed, nmmo3 stall respawn)] → Allow parameter or state shortcuts; report any path left to review.
- [Building all extensions is slow] → Each group builds only its envs with `python setup.py build_<env> --inplace`; the full build runs once at the end.

## Migration Plan

1. Land the change on `3.0-truncation`, review the diff, commit and push to `murtazarang/PufferLib`.
2. casRL moves its `pyproject.toml` dependency from `PufferAI/PufferLib` `3.0` to the fork's `3.0-truncation` in its own OpenSpec change.
3. Rollback: point casRL back at `3.0`.
