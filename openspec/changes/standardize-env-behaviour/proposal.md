# Proposal: one standard API and behaviour for every environment behind `pufferlib.vector.make`

Source of every decision: the approved casRL concept `human_docs/approved/pufferlib/vector-make-transitions/vector-make-transitions.md` (casRL repo `~/github/Coordination-At-Scale-RL`; called VM below). Ids such as VM-S4 or VM-FF17 point into it.

## Why

Today the same `recv()` row means different things for different environments. Native Ocean envs reset in the step that ends an episode. Emulated Gymnasium and PettingZoo envs reset one step later and ignore one action. Flags, masks, rewards, seeds, actions and `close()` also differ per env and per backend. So one training loop cannot treat all rows the same way.

The user's decision (2026-12-27): "there is no "later" everything gets fixed to one standardized API, and behavior for all environments (think of it as a clean-up pass) for pufferlib API for all environments." This change is that clean-up pass. All the fixes land together, because a partial state would leave two meanings of a row.

**Scope.** The change covers `pufferlib.vector.make` with the backend `Serial` or `Multiprocessing`. Other backends are not changed (VM-D21).

Toy used in all artifacts: lane `b1` plays episode `e5`. Its last action is `e5_a3`. Row 4 holds the result of `e5_a3`. `e5_o4` is the final observation, and `e6_o0` is the first observation of the next episode.

## What Changes

- **Row shape.** Every env resets in the step that ends an episode. An episode of `T` actions gives `T` rows. Row 4 = `o = e6_o0`, `r = e5_r3`, one end flag (VM-S1, VM-FF1, VM-FF2, VM-FF7).
  - **BREAKING** for emulated envs: the extra row after each end and the ignored action disappear.
- **Flags.** A flag is on the row of the action that caused the end, on one row only, and a terminal wins over a truncation. In mani_skill and kinetix, a NaN in the simulator state is a terminal with `r = 0` (VM-S2, VM-S3, VM-FF4, VM-D71).
- **Final observation.** A new `make` keyword `compute_final_obs` turns on a `final_observations` buffer. It holds `e5_o4` on every row that has an end flag. The spec names the sources and ends with no valid final observation (VM-S10, VM-FF11, VM-D21, VM-D51.1).
- **Masks and padding.** Every C env gets a `masks` buffer. `m = 1` exactly when the agent acted. A padding row has `r = d = t = 0, m = 0`. A dead agent gets `d = 1` once (VM-S8, VM-S9, VM-FF9, VM-FF2, VM-FF3).
- **Reset.** The first row after `async_reset(seed)`, which `recv()` returns, has the first observation, `r = d = t = 0` and `m = 1`. `async_reset(seed)` keeps nothing of the old episode (VM-S6, VM-S7, VM-FF12).
- **Episode limits.** The env counts its own steps. A settable limit is the creator argument `max_episode_steps`. A step limit gives `t = 1`; a task end gives `d = 1`. PufferLib's minigrid cut at 100 is deleted (VM-S11 to VM-S13).
  - **BREAKING**: minigrid runs to its own limit (196 for LavaGapS7). Ocean envs take the limit as a constructor argument in place of a compiled number.
- **Raw values.** `o` and `r` are the env's own values. **BREAKING**: the mujoco and procgen running normalizers and clips, the classic_control clips, the mani_skill clamp and the mujoco arguments `obs_norm` and `gamma` are deleted (VM-S4, VM-S5, VM-FF21).
- **Seeds.** The seed of each env is `1 + seed * total_envs + global_index`. Each env has its own random generator; no clock, no `rand()`, no global NumPy or torch generator. The same seed gives the same rows with `Serial`, with `Multiprocessing` and with every worker count. Named exceptions: kinetix on the GPU, mani_skill (per worker layout), drive (per `num_agents` of an instance) (VM-S14 to VM-S17, VM-D70).
  - `async_reset()` with no seed goes on with the generators on both backends. As the first call it is `async_reset(0)`. Today `Multiprocessing` starts again with seed 0 (VM-S17, `RA-C17`).
- **Actions.** Every action of a living agent reaches the env with the value and type that the policy chose. `Serial.send` copies the actions into its buffer. `MultiBinary(n)` becomes `n` choices of 2. An action outside the legal set is a no-op (VM-S18 to VM-S20, VM-FF17, VM-FF18).
- **Episode reports.** An env that reports episode sums reports each ended episode once, with the sums of the whole episode (VM-S21).
- **Backends.** **BREAKING**: `Multiprocessing` always starts its workers with `spawn`. A dead worker raises. `close()` ends every worker and the processes that its envs own, and it also runs at exit. `Serial` closes the env it builds only to read the spaces. `PufferEnv.close()` is `pass` by default (VM-FF13, VM-FF14, VM-FF16, VM-FF19, VM-FF20).
- **Other breaking changes of single envs.** **BREAKING**:
  - Renamed to `max_episode_steps`: `max_cycles` (mpe2), `max_steps` (trash_pickup, tribal_village) and `reset_frequency` (terraform).
  - Deleted arguments: `rng` and `i` of whisker_racer; `max_enemies`, `width`, `height`, `car_width` and `car_height` of enduro; `widths`, `heights` and `vision` of shared_pool; `x_window` and `y_window` of nmmo3; `vision_range` of grid and moba.
  - Two-player open_spiel has one more action, "pass": connect_four has 8 actions, not 7.
  - The C envs draw other random numbers for the same seed.
  - slimevolley (Gym) plays the library's own opponent, which is stronger than the random one.
  - microrts has new observation and action spaces.
  - The extras `nethack` and `minihack` need `nle==1.3.0` (was 0.9.1), and `minihack` needs `minihack==1.0.2` (was 0.1.5) and `setuptools<82`. Both drop their `gym` and `gymnasium` pins. Both creators set `fix_moon_phase=True`, so the first message does not depend on the date (VM-S16).
- **Old fork bugs (user, 2026-12-28).** **BREAKING**: these fixes change rows, defaults or logs.
  - Rows change in grid (`o`), asteroids (halves of a split asteroid can be hit), pong (score cells of `o`), moba (death and kill rewards), enduro (`crashed_penalty` is cleared), go (capture reward and ko) and battle (`attack_aa` hits only inside its angle).
  - battle has the default `size_x = size_z = 4`, not 1, and a size that is too small for `num_armies` raises.
  - The end row of a failed enduro day holds the full reward. terraform raises `ValueError` for a `map_size` above 66.
  - g2048 also logs its curriculum episodes.
  - A logged `episode_length` counts agent steps, and a logged `episode_return` is the sum of `r`.
- **Env fixes.** The per-env fixes of VM sections 5.1 to 5.3 and 6: the Ocean C envs, the emulated creators (procgen, minihack, butterfly, classic_control, mpe2, open_spiel, tribal_village and others), and the families craftax, kinetix, mani_skill, smac, stable_retro, cogames, nmmo, griddly, microrts and test.
  - **New class for your approval (VM-D57):** `RetroSubprocessEnv` in the stable_retro creator. It runs each emulator in its own child process, started with `spawn`, and `close()` ends the child. Toy: `num_envs = 3` on Serial gives 3 child processes and 0 emulators in the main process.
- **Wording for your approval (VM-D20):** the requirements of `specs/agent-rows/spec.md`.
- **Details this change adds.** VM does not write these out, but its rules require each of them:
  - impulse_wars: without the argument, `max_episode_steps` is 900 in the limited mode and `None` in every other mode. Source: the default is today's real length (VM-S12, VM 6.4), and 900 is valid only in the limited mode (VM-D34). An explicit `None` in the limited mode raises (VM-I12), so the constructor must tell "not given" from `None`.
  - connect4, drone and freeway give a valid final observation at every end. Source: their headers are on the list of VM-FF11; `OX-V1` and `OX-V10` give the toy for connect4 and drone.
  - `async_reset()` has the default `seed=None` on both backends. Source: VM-S17, `RA-C17`, and the user's words of 2026-12-28 about `async_reset()`.
  - The fork defaults of trash_pickup (300) and terraform (8192) stay. Source: VM-S12; VM-D40 leaves the terraform numbers of the fork as they are.
  - The `.ini` files that name a renamed or deleted argument follow it: `trash_pickup.ini`, `terraform.ini`, `tribal_village.ini` and `whisker_racer.ini`. Their values stay. Source: D-N3, VM-D30, `RA-C6`.
- **`ocean/drive` stays, with the standard (user NX-4 B, 2026-12-28).** **BREAKING**: an episode has 90 rows, not 91, and ends with `t = 1`; the maps come from the seed; the space is `-inf..inf`. The argument is `max_episode_steps`, default 90. A crash or a goal ends no episode, as before.
  - The fork holds no map data, also not the old `map_942.bin`. `ocean/drive/dataset.py`, from PufferLib 4.0, builds 1000 map files from the HuggingFace dataset `daphne-cornelisse/pufferdrive_womd_train_1000` (one download of 471 MB). The build raises `FileNotFoundError` if the maps are missing.
- **Removals.** **BREAKING**: `ocean/tactical` and the families gvgai, metta, minerl, links_awaken, gpudrive and trade_sim, with their install extras. The fork test files whose tested code is gone are deleted; eight others are repaired so they run (VM-FF15).

## Capabilities

### New Capabilities
- `agent-rows`: what one `recv()` row, the row of one agent slot, holds for every env: reset timing, end flags, rewards and observations as raw values, masks and padding, the first row after `async_reset(seed)`, the final observation and the ends where it is not valid, and the episode reports.
- `episode-limits`: how an env counts its own steps, the creator argument `max_episode_steps`, the flag a limit sets, and envs with no limit.
- `env-seeds`: the seed formula, one random generator per env, and repeatable rows on both backends and with every worker count, with the named exceptions.
- `env-actions`: how actions reach the env (values, types, `MultiBinary`), and the no-op rule for an action outside the legal set.
- `vector-backends`: the `Serial` and `Multiprocessing` lifecycle: worker start method, the `compute_final_obs` keyword and its buffer, reset of the buffers, dead-worker detection, and `close()`.

### Modified Capabilities
- `ocean-episode-flags`: native limits become the constructor argument `max_episode_steps`; flags and masks are cleared at the start of each step and survive the same-step reset; the cartpole step reward is paid on end rows too.
- `pettingzoo-reports`: the infos of a step that ends and resets the env are the infos of that step, not of the automatic reset.

## Impact

- Code: `pufferlib/vector.py`, `pufferlib/emulation.py`, `pufferlib/pufferlib.py`, `pufferlib/ocean/env_binding.h`, every Ocean env (`.h`, `binding.c`, `.py`), the creators under `pufferlib/environments/`, `pyproject.toml` extras, and `tests/`.
- API: one new `make` keyword `compute_final_obs`; new creator argument `max_episode_steps`; deleted mujoco arguments `obs_norm`, `gamma`; deleted envs and families listed above.
- Behaviour: rows of emulated envs, raw values for mujoco, procgen and classic_control, `spawn` start cost (about 0.7 s more to build 3 workers), and repeatable rows.
- Consumers: casRL updates its catalog configs, adds one for each family and Ocean env that it lacks (user NX-5), and updates its `DataScheduler`, in its own change. That change is not part of this proposal.
- Named limits that stay (VM 4.4): kinetix GPU rows can differ for one seed; procgen, vizdoom, dm_lab and pysquared give no valid final observation at any end; nethack, magent, smac and nmmo give none at a death; griddly gives none at a loss; mani_skill repeats only for one worker layout; drive repeats only for one `num_agents` per instance; the limit of atari double_dunk with `repeat_action_probability > 0` can be some steps off.
- Not covered: `Multiagent` in `ocean/sanity.py`, which no VM row names (VM-G8). `Bandit`, `Memory`, `Squared` and `Continuous` are fixed in tasks 7b.48 to 7b.51.
