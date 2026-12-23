# Tasks

Build one env: `python setup.py build_<env> --inplace --force` with casRL's venv Python (`~/github/Coordination-At-Scale-RL/.venvs/default/cuda/.venv/bin/python`); `--force` is needed because header edits do not trigger a rebuild. Verification drivers are throwaway scripts run with `PYTHONPATH=~/github/PufferLib`; they are not kept in the repo.

## 1. Shared binding and struct fields

- [x] 1.1 Uncomment `env->truncations = ...` at `pufferlib/ocean/env_binding.h:136` and `:421`; verify both lines assign the buffer pointer.
- [x] 1.2 Add `unsigned char* truncations;` after `terminals` in the structs of breakout, memory, pong, template, tmaze, whisker_racer, boids, convert, convert_circle, onlyfish, rware, target, connect4, drive, drone, freeway; verify each builds with `build_<env>`, and that boids, convert, convert_circle, onlyfish, rware and target report no flags over 2000 steps (throwaway driver).

## 2. Group A envs

- [x] 2.1 Apply the UpstreamFlagsA diffs to asteroids, battle, blastar, cartpole, checkers (with the `:662` reward fix), slimevolley, enduro (with `:822` and `:846`) and g2048; verify each builds.
- [x] 2.2 Drive every reachable end path of the group A envs with a throwaway driver; verify flag and end-row reward on each end row.

## 3. Group B envs

- [x] 3.1 Apply the UpstreamFlagsB diffs to go, grid, impulse_wars (with the per-step terminal clear and the `:1229` terminal-wins fix), moba, nmmo3, onestateworld, pacman and shared_pool; verify each builds.
- [x] 3.2 Drive every reachable end path of the group B envs with a throwaway driver; verify flag and end-row reward on each end row.

## 4. Group C envs

- [x] 4.1 Apply the UpstreamFlagsC diffs to snake, squared (target check before the cap), terraform (rewards clear before the end branch), tetris, tower_climb (with `return;` after the timeout reset), trash_pickup, tripletriad (`&& !game_over` on the cap) and chain_mdp (horizon as truncation, 3 lines); verify each builds.
- [x] 4.2 Drive every reachable end path of the group C envs with a throwaway driver; verify flag and end-row reward on each end row.

## 5. Integration

- [x] 5.1 Run the full C build `python setup.py build_c --inplace --force`; verify every Ocean extension builds.
- [x] 5.2 Rerun the group drivers after the full build; verify every check passes (done before the drivers were deleted: 20/20, 17/17, 16/16).
- [x] 5.3 Run `pufferlib.vector.make` with `Multiprocessing` on cartpole (8 envs, 2 workers) for 1000 steps; verify `recv()` returns `truncations = True` on the 200-step rows.
- [x] 5.4 Check `git diff --stat` and the per-env changed line counts against design.md; verify no env exceeds about 7 changed lines without a stated reason.

## Workflow follow-up

- User reviews the branch diff; then commit and push `3.0-truncation` to `murtazarang/PufferLib`.
- casRL moves its `pyproject.toml` to the fork branch through a casRL OpenSpec change.
- Archive this change after review.
