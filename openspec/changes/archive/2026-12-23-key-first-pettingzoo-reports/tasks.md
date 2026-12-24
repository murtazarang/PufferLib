# Tasks

Verification runs in a throwaway uv project with `pufferlib = { path = <git clone --local of this fork> }`, copied from casRL's `.venvs/mpe2/cuda/pyproject.toml` plus `pettingzoo[butterfly]`, `magent2` and `open-spiel`. The drivers are not kept in the repo.

## 1. Key-first infos

- [x] 1.1 Return infos key-first from `PettingZooPufferEnv.reset` and `.step` in `pufferlib/emulation.py`; verify one step of `cooperative_pong_v6`, `knights_archers_zombies_v11`, `battle_v4` and open_spiel `connect_four` (multiplayer) returns `{}`.

## 2. mpe2 benchmark fields

- [x] 2.1 Add the `BENCHMARK_FIELDS` table and a PettingZoo parallel wrapper to `pufferlib/environments/mpe2/environment.py`, applied only with `benchmark_data=True`; verify for all 12 mpe2 envs and `simple_spread_v4` with `N=5` that one step through `pufferlib.vector.make(...).recv()` gives the named fields of the spec, with `None` for agents without a field, and that default options give `{}`.

## 3. Integration

- [x] 3.1 Run casRL's `tmp/scratch/check_ocean.py` against the clone; verify it prints `OK 37` and `FAILED 0`.
- [x] 3.2 Run `openspec validate key-first-pettingzoo-reports --strict`; verify it passes.

## Workflow follow-up

- User reviews the branch diff; then push `3.0-truncation` to `murtazarang/PufferLib`.
- Archive this change after review.
