# Design

Source of every decision: the approved casRL concept `human_docs/approved/pufferlib/vector-make-transitions/vector-make-transitions.md` in `~/github/Coordination-At-Scale-RL` (VM). Ids in parentheses point into it. VM 5.1 holds the fix row, the files and the driver of each id. VM 5.2 holds the diffs that exist. This document explains the approach and the reasons. It does not repeat the fix tables.

Paths are in this repo. `O/` = `pufferlib/ocean/`. `E/` = `pufferlib/environments/`. Line numbers are those of HEAD `50334841`.

Evidence marks: "(ran)" = seen in a throwaway run for VM or its reports. "(read)" = seen in code or text only. `[INFERENCE]` = not checked.

## Context

See proposal.md (Why) for the motivation.

**Toy for the whole document.** Lane `b1` plays episode `e5`. Its last action is `e5_a3`, and a time limit cuts it. Row 4 holds the result of `e5_a3`. `e5_o4` is the final observation. `e6_o0` is the first observation of the next episode.

**Today there are two row shapes (VM 3).**

| Kind of env | Where the reset runs | Row 4 | Row 5 |
|---|---|---|---|
| Native Ocean env | inside `c_step` of `e5_a3` | `e6_o0, e5_r3, t = 1`; the policy chooses the real `e6_a0` | `e6_o1, e6_r0` |
| Emulated env (Gymnasium, PettingZoo) | in the next `send` | `e5_o4, e5_r3, t = 1`; the policy chooses an action `x` | `e6_o0, r = 0`, no flag; no env step received `x` |

The code that makes the difference:
1. `GymnasiumPufferEnv.step` sets `self.done = done or truncated` (`pufferlib/emulation.py:265`).
2. The next `Serial.send` reads `if env.done:` and calls `env.reset()` in place of `env.step(atns)` (`pufferlib/vector.py:140-147`).
3. A native env always has `done = False` (`pufferlib/pufferlib.py:82-85`), so that branch never runs for it.
4. `Multiprocessing` runs a `Serial` or the native env in each worker, so its rows have the same two shapes.

Some envs have a third shape. For example, impulse_wars returns `e5_o4` on row 4 and then applies `x` to `e6`, so `e6_o0` is in no row (VM-D27).

**Constraints that shape the approach:**
- Third-party libraries are not patched. A creator may change an env instance (VM-D26, VM-D31, VM-D68).
- `recv()` keeps its 7 values (VM-D21).
- The C binding knows "env i", but not how many slots env i has. Toy: snake has 256 snakes in one C env (VM-D24, D-Q10).
- Many Ocean `.py` files call `env_init` on buffer slices and then `vectorize`. So a fix in `vec_init` alone does not reach every env (D-Q10).
- No fork test covers this code. Agents create no new tests (VM-G10).

## Goals / Non-Goals

**Goals:**
- One meaning of a row for every env behind `Serial` and `Multiprocessing` (VM-S1 to VM-S21).
- Generic behaviour has one home: `vector.py`, `emulation.py` or `env_binding.h`. An env file holds only what that env alone knows.
- Each fix is at the cause. A consumer needs no rule per env.
- All fixes land as one change. No partial state is released (VM-D9).

**Non-Goals:**
- casRL work: storage, stats, datasets, the `DataScheduler`, catalog configs, and the normalization map (`DS-D22`). The two facts `final_obs_at_truncation` and `final_obs_at_terminal` are fields of casRL's `CreatorMetadata`, and the raise at build is casRL's too (VM-D51.1).
- casRL catalog configs for the Ocean envs and families outside its catalog (VM-I10).
- Patches of external libraries (VM-D26, VM-D68).
- A limit wrapper or a step counter around an env (D-Q2).
- A `final_observations` buffer for the backend `Ray`. `make` raises if a caller asks for it there (VM-D21, decision 2).
- Envs without a built binding: matsci, robocode, rocket_lander, tcg (VM-D48, group G4).
- The policies in the families' `torch.py` files (VM 5.1).
- Rows of a run that somebody renders. asteroids and tower_climb can differ there (VM 4.4).
- New tests (VM-G10).

## Decisions

### Where each responsibility lives

| Layer | Owns | Ids |
|---|---|---|
| `pufferlib/vector.py` | shared buffers, clear at `reset()`, the instance seed `s`, the action copy, worker start, dead-worker check, `close()` | VM-FF11 to VM-FF14, VM-FF16, VM-FF17, VM-FF19, `RA-B1`, `RA-C16`, `RA-C17` |
| `pufferlib/emulation.py` | same-step reset, terminal wins, the set of ended agents, `MultiBinary` | VM-FF1 to VM-FF4, VM-FF11, VM-FF18 |
| `pufferlib/pufferlib.py` | the buffer attributes, `PufferEnv.close()`, the gym time limit in `GymToGymnasium` | VM-FF11, VM-FF20, VM-D9a |
| `O/env_binding.h` | the pointers of `masks` and `final_observations`, the row offset per env, the env seed, the generator functions | VM-FF9, VM-FF11, `RA-B2`, `RA-C15`, `RA-C16` |
| Ocean env files | flag and mask values, step order, the copy of the final observation, the own limit | VM-FF7, VM-FF11, D-N3, the `RA-` and `OX-` rows |
| Creators in `E/` | the limit argument and its unit, the correct end flag, raw values, the no-op, fixes for one library | D-Q2, D-N1, D-N2, VM-FF21, VM-D51, VM-D68 |

### 1. Every source resets in the step that ends the episode (VM-D1, VM-FF1, VM-FF2, VM-FF7, VM-S1)

The native shape is the one shape. The emulation wrappers reset inside `step`. `done` stays False after the first `reset()`, so `Serial.send` always steps. Its branch `if env.done` is then dead and harmless, and it stays (VM 5.1).

Order in `GymnasiumPufferEnv.step`: write the row, copy it to `final_observations`, reset, write the new first observation, then write `r, d, t, m`. The copy takes the flat row and not `ob`, because `ob` can be a dict (minigrid, minihack, nethack).

Why: an episode of 4 actions gives 4 rows for every source. No action is ignored, and there is no fake transition `(e5_o4, x) → e6_o0`.

Reference: Gymnasium has both orders. Its `SAME_STEP` mode is the shape chosen here; `NEXT_STEP` is today's emulated shape (`gymnasium/vector/sync_vector_env.py`, read).

Rejected:
- Align Ocean to the emulated shape. Each episode of 4 actions would give 5 rows, and snake and nmmo3 would need other dynamics.
- Keep two shapes. Every algorithm would need a branch per source.
- Let casRL convert the rows. casRL cannot reset an emulated env itself, so it would drop and repair rows.
- A `next_observations` column on every row. It costs about 2 times the observation memory.
- Fix only the emulation layer and keep exceptions for native envs (VM-D9).

### 2. The final observation is one more shared buffer (VM-D21 option A, VM-FF11, VM-D12a)

`make(..., compute_final_obs=True)` allocates `vecenv.final_observations`. It has the shape, dtype and slots of `observations`. Every place that slices `observations` slices it in the same way. Without the keyword, `Serial` and `Multiprocessing` do not allocate it: the binding passes a null pointer, and native envs skip the copy.

A row of it is valid only in the `recv()` whose `d` or `t` is set for that slot. Other rows keep old values, and nobody clears them. A clear would cost a write on each step.

In a native env the order at each flag site is: compute the observation of the ended state, copy, reset, compute (D-Q10). Toy, cartpole: a copy before the first compute gives `e5_o3`, one step old, with no error. snake, nmmo3 and battle build observations once, after the respawn, so their step is restructured. 33 env headers need the copy (list in VM 5.1).

`backend=PufferEnv`, the default of `make`, supports the keyword too (added detail, see the proposal). It returns one native env instance with no vector layer. The instance gets its buffers from `set_buffers(env, buf=None)` (`pufferlib/pufferlib.py:22-43`), and this path now also allocates `final_observations`: zeros, with the shape and dtype of `observations`. The env then fills it exactly as under `Serial`. Toy: one Cartpole instance has 2 lanes, and `e5_a3` ends `e5` in lane `b1`; `final_observations[b1] = e5_o4`.

`set_buffers` runs in the constructor of the env, and the binding takes the pointers there. `make` cannot tell the constructor whether the caller asked. So such an instance always has the buffer and always makes the copy on end rows. The cost is one more observation array and one copy per end. `Serial` calls `set_buffers` for its own buffers too, so it says whether the caller asked.

Only `Ray` does not support the keyword, because this change does not touch `Ray`. `compute_final_obs=True` with `Ray` makes `make` raise `pufferlib.APIUsageError`, its existing error for bad arguments, and the error names `Ray`. Reason: a caller must never read a buffer that nobody fills (VM-D21, VM-D12a).

Why a buffer: the worker writes into shared memory before it sets its semaphore, as it does for `observations`. There is no pickling, and callers of `recv()` do not change.

References: Gymnasium's `SAME_STEP` mode also hands out the final observation. Isaac Lab has the switch name `compute_final_obs` and gives `extras["final_obs"]`, the same form as this buffer (read).

Rejected:
- B: an 8th value of `recv()`. Every caller changes, also PufferLib's trainer (`pufferlib/pufferl.py:246`).
- C: an entry in `infos`. That list has no slot index, entries go through the worker pipe, and native envs still need the C buffer.
- Drop the final observation. No loss could then have the exact target at a time limit (VM-D1).

### 3. Some sources give no valid final observation, and the spec names them (VM-D26, VM-D39, VM-D51.1, VM-D31)

- procgen, vizdoom, dm_lab and pysquared give none at any end. The libraries of the first three have no frame there. pysquared resets itself, and no fix fills its buffer.
- nethack, magent, smac and nmmo give none at a death, but a valid one at a limit.

The fork states this in its spec and raises no error for such a source. Toy: a user calls `make(..., compute_final_obs=True)` on coinrun; the buffer holds `e6_o0`, and the spec says that the value is not valid (VM-D20, rule 8).

minihack is not an exception. NLE presses quit keys before it returns the last observation. The creator replaces `_quit_game` on the env instance with a no-op, so `e5_o4` is the true frame (VM-D31).

Rejected: one fact for both kinds of end (nethack would lose its valid frame at the limit, or claim a false one at a death); a fork of the procgen library; a declaration for minihack in place of the fix.

### 4. PettingZoo rows use one set of ended agents (D-Q8, VM-FF2, VM-FF3, VM-D36, VM-D37)

`PettingZooPufferEnv` keeps the set `ended`. An agent acts if it had an observation in the last row and is not in `ended`. Only agents that acted get `m = 1` and `r, d, t`. When every agent has ended, the env resets in the same step and the set becomes empty. `all_done` is deleted. If it stays, `Serial.send` resets a second time and drops an action.

One helper writes every row with its padded action mask. The infos of the step stay key-first. Only the info of the automatic reset is dropped, because a native env never returns one.

tribal_village uses this same path. Its creator adds only the class `TribalVillagePettingZoo`, which gives the env PettingZoo's attribute names (VM-D23).

Rejected: "acted = agents with a reward" (a dead agent gave `d = 1` on each later row, ran on toys); episode code only for tribal_village; to leave tribal_village as it is or to remove it.

### 5. Turn-based games give both players a row at every step (D-Q9)

The open_spiel PettingZoo class gives each player its own view. The waiting player has one legal action, "pass". Rewards are per step. The end board is the final observation. The pass action is added only for the two-player class, because the Gymnasium class shares `utils.py`.

Rejected: remove the two-player mode; waiting rows with `m = 0` that carry `r` and `d`; hold the reward until the next turn.

### 6. Flags and masks are cleared at the start of the step, not in the reset (VM-FF7, VM-FF9, VM-D24, D-Q11)

With a same-step reset, a clear inside the reset deletes the flag of the step that just ended. So the clear moves to the start of `c_step`:

| Env | Clear that leaves the reset | Where it goes |
|---|---|---|
| tripletriad | `terminals` (`tripletriad.h:300`) | the start of the step |
| impulse_wars | `terminals`, `truncations` (`impulse_wars/env.h:621-622`) | the start of the step; `terminals` is already cleared there |
| connect4 | the flag (`OX-V1`) | the start of `c_step` |
| shared_pool | `masks` set to 1 (`shared_pool.h:415`) | the start of the step writes `m` for each agent |

The line must move. It is not enough to delete it. Toy, impulse_wars, line only deleted: the limit gives `t = 1` on row 4 and on every row after it.

Every C env struct gets the fields `masks` and `final_observations`, and `vec_init` and `env_init` always pass both. shared_pool must also move its private mask array out of `init_ccpr`. Otherwise that array replaces the shared buffer.

`vector.py` clears `r, d, t` and sets `m = 1` for all slots before the envs reset (VM-FF12). The PettingZoo reset then writes the real presence. PufferLib 4.0 also clears in its native reset (`src/vecenv.h:564-584`, read).

Rejected: `MY_MASKS`, a switch per C env; the clear of VM-FF12 inside the binding (it does not know the slots per env); an exception for the first row after `reset()`.

### 7. The env owns its episode limit (D-Q2, D-N1, D-N2, D-N3, VM-D28 to VM-D30, VM-D34, VM-D35, VM-D38)

`max_episode_steps` is an argument of the env constructor or creator. It counts agent steps. The creator converts it to the unit of its env. Toy: Breakout with frameskip 4 turns 27000 steps into 108000 frames. The env stops itself, and the row gets `t = 1`.

- Where a library reports its own limit as a terminal, the creator corrects the flag from the env's own state (D-N2). This must also happen for pokemon_red and vizdoom, which set both flags: "terminal wins" would turn their limit into `d = 1`.
- The default is today's real length. Three C envs compare with `>` today, so their defaults are 61 (tower_climb), 1001 (shared_pool) and 901 (asteroids).
- procgen has no settable limit. Its creator holds a table of the timeouts, labels the timeout as `t`, and takes `max_episode_steps=None`. `None` selects the timeout of the game. Any other number than that timeout raises `ValueError` (VM-D26, VM-D35). The step number that it keeps never ends an episode. Toy: coinrun with `None` or 1000 builds; coinrun with 500 raises.
- Every env that takes `max_episode_steps` raises `ValueError` for a value below 1 (VM-S12). An episode has at least one action. Toy: `Cartpole(max_episode_steps=0)` raises.
- impulse_wars resolves its default by mode: 900 in the limited mode (`is_training` and `num_drones != num_agents`), and `None` in every other mode. So a call that does not name the argument never raises, and the default is today's real length (VM-S12, VM-D34). Only an explicit value that does not fit the mode raises `ValueError` (VM-I12). Toy: self-play with 900 raises; self-play without the argument builds with no limit. An explicit `None` in the limited mode raises too, so the constructor uses a sentinel default: "not given" then differs from an explicit `None`.
- g2048 gets no argument, because its cap grows during the episode (VM-D28). The clock of freeway is the task end, so it stays `d = 1` (VM-D53). ALE's Freeway-v5 also reports `terminated` there (ran).

Rejected:
- A step counter in the emulation layer (the old VM-FF5).
- `max_episode_steps` as a keyword of `vector.make`.
- A limit wrapper in each creator, also `gymnasium.wrappers.TimeLimit`.
- A step count in casRL.
- Griddly's own `max_steps`: it reports the limit as a loss (`GR3`).

### 8. Rows hold raw values (VM-FF21, D-Q21, VM-S4, VM-S5, VM-D9a, VM-D72)

The running normalizers and the value clips of mujoco, procgen and classic_control are deleted, and so are the clamp of mani_skill and the reward clip of stable_retro (`MS-M5`, `SR-V1`). `obs_norm` and `gamma` of mujoco go, because only the normalizers read them. `ClipAction` stays, because it changes only the action. mujoco casts `o` to float32 with Gymnasium's `DtypeObservation`, so the dtype stays as today.

Why: a running normalizer keeps its statistics over `reset(seed)`. Toy, HalfCheetah: `reset(7)`, 20 steps, `reset(7)`. Column 0 of the first row is 0.079 both times without the normalizer, and 0.001 then 1.862 with it (ran on the bare Gymnasium wrappers).

mani_skill also loses `reward_mode='delta'`. That mode exists only in a private patch of the library. The library's own default applies.

Rejected: keep the normalizers as named exceptions until casRL has its map; dataset statistics as mujoco arguments (the old VM-FF8); a reward-mode argument for mani_skill.

### 9. A NaN in the simulator is a terminal (VM-D71, VM-S3)

mani_skill and kinetix give `d = 1, t = 0, r = 0`, a finite `final_obs`, and the count `nan_end` in the log. The lane then takes the normal end path.

Why: a truncation needs the value of a real final state, and none exists. A terminal needs none. PufferLib 4.0, MuJoCo Playground, mjlab, dm_control and Gymnasium's MuJoCo envs also give a terminal (read).

Rejected: a truncation with the last finite observation. No reference does this.

### 10. One seed formula and one generator per env (`RA-C15` to `RA-C17`, VM-FF6, VM-D44, VM-S14 to VM-S17)

`env_seed = 1 + seed * total_envs + global_index`. The work is split, so that an instance does not need to know the others:

```text
vector.py, in Serial and in each worker:
  s = seed * instances + j                 # j = global index of the instance
  native instance:  reset(seed=s)
  emulated env:     reset(seed=1 + s)
env_binding.h, or a Python PufferEnv itself:
  env_seed = 1 + s * n + i                 # n = envs in the instance, i = index in it
```

Toy, seed 7 and 6 envs: the env seeds are 43 to 48 with 1 instance × 6, with 3 × 2 on Serial, and with 3 × 2 on Multiprocessing.

- Each C env holds its generator in its struct. The generator function returns 0 to `RAND_MAX`, so `rand() % n` keeps its distribution. Only the numbers change.
- `reset(seed)` sets the generator again, and it makes again what the env built from its seed (map, track). The same-step reset does not touch the generator.
- `vecenv.async_reset()` with no seed goes on with the generators on both backends. As the first call it is `async_reset(0)` (VM-S17, `RA-C17`). Today the default of `seed` is `None` in Serial (`vector.py:117`) and 0 in Multiprocessing (`:455`). Both get `None`.
- Drawing code (`c_render`) does not use the generator.

Why the `1 +`: glibc gives the same numbers for `srand(0)` and `srand(1)` (ran). Why one generator per env: today all C envs of a process share one `rand()` stream, so rows depend on the layout (breakout differs from row 1, ran).

For a library that hides its seed, the creator keeps the generator and feeds the library: NLE, crafter, dm_lab, open_spiel, procgen (`RA-C10` to `RA-C13`, VM-D26 P3).

mani_skill has one generator per instance, because one simulator hosts all its lanes. The creator resets the ended lanes with the library's unseeded partial reset, inside `torch.random.fork_rng()` and with a private torch seed from its generator (VM-D69). This costs about 4 to 5 ms at 4096 lanes. The library's seeded reset costs about 400 to 500 ms (ran).

Rejected:
- `seed + index`: neighbouring run seeds share most of their envs.
- Keep `rand()` and write a note that rows differ between backends.
- mani_skill: one reset per lane, the library's seeded partial reset, or `enhanced_determinism` (it repeats the start of lane 0).

### 11. kinetix on the GPU is the one exception to "same seed, same rows" (VM-D70)

Jax2D adds contact impulses with a float scatter, and the GPU adds them in a free order (read). The two XLA determinism options repair this, but a step with 2048 lanes then takes 100 ms and not 30 ms (ran). The user chose speed. The library's authors set no such option either. `JAX_PLATFORMS=cpu` gives bit-equal rows (ran). craftax repeats on the GPU without options (ran).

The evidence report `JaxMicrorts.md` recommends the options. VM-D70 is newer and replaces that recommendation.

Rejected: the two XLA options; an argument `deterministic=False` that lets any env leave the rule.

### 12. Actions arrive as chosen, and an illegal action is a no-op (VM-FF17, VM-FF18, VM-D51.2, VM-S18 to VM-S20)

- `Serial.send` copies the actions into `self.actions` and gives each env a slice of it. The copy also casts the type, as `Multiprocessing.send` does. In a worker the caller already passes that buffer, so there is no copy. Toy, cogames: the policy sends 1, 2, 3, and today each env does 0 (ran). The copy costs 0.4 µs for 6144 actions (ran).
- `MultiBinary(n)` becomes `n` choices of 2, as Stable-Baselines3 treats it. Only the action path passes the `int32` type, so observation layouts do not change.
- The creator replaces an illegal action where the library would raise: mpe2 uses action 0, smac uses "stop", open_spiel plays no move. checkers keeps its penalty `r = -1`, but the opponent does not move. An env whose game rule answers an illegal move keeps that rule: in connect4 the move loses the game.
- For a `Box` action outside its bounds, each env keeps its own rule (added detail, see the proposal). mujoco keeps `ClipAction` (VM-FF21). This change adds no clip to another env.
- slimevolley (Gym) plays against the library's own opponent, and the creator resets that opponent's memory at each env reset (VM-D51.3).

Rejected: let mpe2 raise; a random opponent for slimevolley (VM-D51).

### 13. Workers always start with `spawn` (VM-FF16, VM-D66)

`Multiprocessing` uses `multiprocessing.get_context('spawn')` for its pipes and processes. It does not change the global start method and has no argument for it. Creators travel in Gymnasium's `CloudpickleWrapper`, so a `lambda` creator works.

| Method | Result |
|---|---|
| `fork` (today) | copies a parent that already started JAX, CUDA, Vulkan or Java. The workers die, and `recv()` waits forever (ran). JAX, PyTorch and JPype all name `fork` as unsupported (read) |
| `forkserver` | also starts clean, but its workers miss environment variables that the parent sets after the first build (ran). It is not faster here (ran) |
| `spawn` (chosen) | the only method that JPype names. PufferLib 4.0 uses it for its own processes (read) |

Rejected: `fork`; `forkserver`; `spawn` only when a creator asks for it.

### 14. A dead worker raises, and `close()` ends everything (VM-FF13, VM-FF14, VM-FF19, VM-FF20, `RA-B1`, VM-D67)

- While `recv()` or `async_reset()` waits, it looks at the exit code of the process once every 1024 polls. The error names the worker and the exit code.
- After the main process reads the info of a worker, it sets the semaphore of that worker to `MAIN`. Today a second `async_reset()` can read an empty pipe forever (`RA-B1`).
- `Multiprocessing.close()` waits until each worker finishes its step, reads an unread info, sends `CLOSE`, and joins. It has 5 s for all workers together. Then it terminates the rest. It closes the driver env last, so that an error there leaves no worker. VM 5.2 has the code; the prototype ran.
- `close` is registered with `atexit` at the end of `__init__`. Today a script without `close()` never ends (ran).
- `Serial` closes the env that it builds only to read the spaces, before it builds the others.
- `PufferEnv.close()` is `pass`, as in Gymnasium. An env overrides it only if it owns something. microrts closes only its own client, because Java cannot start again in one process.

References: Gymnasium and Stable-Baselines3 finish the pending step, send a close message and join. EnvPool stops its queue and joins (read). The limit of 5 s is a chosen value; no reference gives a number.

Rejected: `daemon=True`. A daemon process cannot start the child processes of stable_retro, and it would skip `env.close()`.

### 15. Families outside the casRL catalog (VM-D48, VM-D55 to VM-D61, VM-D68, VM-D73)

connect4, drone and freeway, and the families craftax, kinetix, mani_skill, smac, stable_retro, test, cogames, nmmo, griddly and microrts, meet the same standard. Choices that shape the code:

- **craftax, kinetix (`CX-`).** Built with `auto_reset=False`. One jitted step per lane steps, sets the flags, keeps the final observation and resets. Today the library resets by itself and gives one flag for all ends.
- **Buffer writes (`CX-B5`, `MS-M2`).** The adapters write into the given arrays. Today they bind new arrays, so every row is zeros (ran).
- **stable_retro (VM-D57).** Each emulator runs in its own child process, because the library permits one per process. Rejected: one env per worker, because Serial with 2 envs would still fail.
- **cogames, griddly (VM-D58, VM-D60).** The fork hosts the wheels as releases with their build recipes. Rejected: the new package `cogsguard`, which has other missions.
- **microrts (VM-D61, VM-D73, VM-I11).** A new creator steps one Java client directly. The opponents are `workerRushAI` (default), `lightRushAI` and `passiveAI`. Two runs of each were equal in 4000 rows (ran). `coacAI` and `randomBiasedAI` draw from unseeded Java generators, so they raise `NotImplementedError`. Every other name raises it too, because nobody checked it. The default reward weights are those of the library's paper. Rejected: the class default, which pays 0 for a win; a seed written into private Java fields.
- **Extras (D-Q12).** An extra is repaired if a plain dependency list can install the family. It is deleted if the family needs a `uv` override. Then the casRL venv is the install path.

### 16. Delete envs that cannot meet the standard (VM-D52, VM-D54, VM-D62, VM-D63)

| Env | Reason |
|---|---|
| `ocean/tactical` | it does not import, and its step applies no action. To finish it is the design of a new game |
| `ocean/drive` | the user's decision; its map files are not in the repo |
| gvgai | its Java server draws each level seed itself and takes none from Python |
| metta, minerl, gpudrive | they need `numpy<2`, or interfaces that no longer exist |
| links_awaken, trade_sim | their packages are not public |

The class `Drive` in `O/torch.py`, the `.ini` files, `resources/drive/` and the extras go too. Rejected: gvgai as an exception to the seed rule; overrides of the libraries' version limits; private sources.

### 17. Fork bugs that change values join the same change (D-Q12, VM-D9, VM-D43, VM-D46, VM-D49, VM-D53)

Examples: cartpole pays 1 on its end row (VM-FF10); MountainCar keeps its own reward (VM-D9a, `RA-D6`); cooperative_pong gets real frames (VM-D41); blastar and shared_pool keep their logs (`RA-D8`, VM-D49). battle gets a new step order: move, attack, test for death, compute, copy, respawn, compute (VM-D46). So a unit dies in the step that kills it, and the flag is on the row of the action that caused it.

Rejected: a later change for these rows. The user's words are "there is no "later"".

### 18. Verification uses throwaway drivers (VM-G10, VM-D42, VM-FF15, VM-D74)

Each driver builds its env through `pufferlib.vector.make` and runs two times: `Serial` with `num_workers=1`, and `Multiprocessing` with `num_workers=3`. It steps until each end path fires and checks the rows. Then it compares the two runs row by row for the same seed and actions. VM 8 lists what each driver must show.

- A native env runs with 3 workers as a list of 3 creators.
- kinetix is compared with `JAX_PLATFORMS=cpu`. mani_skill is compared with the same instances and lanes in both runs.
- dm_lab runs one process per backend, because a second build in one process hung in the audit (ran, cause unknown).
- A `final_obs` driver runs for each of the 33 headers, because a copy at a wrong site gives a wrong value with no error.

The existing tests get repairs only: six files are repaired and seven are deleted, because their tested code is gone. Rejected: new tests; an import repair of `tests/test_extensions.py`.

### Order constraints

The change lands as one, but the work inside it has an order (VM 5.1, "Order of the work"):

| First | Then | Reason |
|---|---|---|
| `RA-B1` | VM-FF19 | `close()` needs a semaphore that tells the truth about an unread info |
| `RA-B1` | the drivers of VM-FF12 and VM-D33 | they call a second `reset()`, which can hang today |
| VM-FF20 | VM-FF14 | VM-FF14 calls `close()` on the first env. Today that raises for craftax and kinetix |
| `MR6` | the first microrts driver with Serial | VM-FF14 closes the first env, and the library's close stops Java for the whole process |
| VM-FF9 | the mask rules of VM-FF7 (shared_pool, nmmo3, impulse_wars) and the native part of VM-FF11 | the env needs the shared pointers before it can write `m = 0` or `final_obs` |
| the flag clears of tripletriad and impulse_wars move to the step start | their same-step reset (VM-FF7, VM-D27) | the reset would delete the flag of `e5_a3` |
| the mask clear of shared_pool leaves `c_reset` | its mask rule (VM-FF7, VM-FF9) | a dead agent would get `m = 1` on the env's end row |
| VM-D33 | the end rows of asteroids (VM-D32) | the last "compute" of that order is the one inside `c_reset` |
| `RA-C15`, `RA-C16` | the seed rows of single C envs (`RA-C3` to `RA-C6`, `RA-C8`, `RA-C9`) | they draw from the new generator |
| `RA-C7` | together with VM-D23 | the new reset of tribal_village would else repeat one map forever |
| VM-FF17, `CX-B5`, `MS-M2`, VM-FF16 | the other rows of the new families | without them actions or rows are wrong, or workers die |
| `OX-V5`, `OX-V8`, `OX-V2` | the other `OX-` rows | drone, freeway and connect4 crash before a long driver can end |
| `TE-V6` | the repair of `test.py` and `test_api.py` (VM-FF15) | both import the family `test` |

### Conflicts with approved texts that touch the fork (VM 10)

| Text | What changes | Ids |
|---|---|---|
| `openspec/specs/ocean-episode-flags/spec.md` | the scenarios that name `MAX_STEPS`, `MAX_EPISODE_LENGTH`, `MAX_TICK` and `reset_frequency` use `max_episode_steps`. The defaults keep today's behaviour. Scenarios for the clock of freeway and the limit of drone are added | VM-K39, VM-K50 |
| `openspec/specs/pettingzoo-reports/spec.md` | the field `dists` of `simple_adversary_v3` becomes `landmark_dists` and `goal_dist`, the names that the code reports since commit `92ca1aec`. The code does not change | — |
| Archived design of `fix-native-episode-flags` | its non-goals (a final-observation buffer; the cartpole reward; the idle row of tripletriad; the repeated death reward of nmmo3; the dead drones of impulse_wars) are now in scope. Its rule "clear at the top of `c_step`, not centrally" stays | VM-N1, VM-K19, VM-K26 |
| casRL's approved native-flags note | its list of changed native behaviours grows. The user approved each addition | VM-K36, VM-K41, VM-K49 |
| casRL `modern-api.md`, D10 | the mpe2 creator takes `max_episode_steps` in place of `max_cycles` | VM-K38 |
| casRL `modern-api.md`, D10c | an action outside the mask becomes a no-op and no longer goes to the env unchanged. The mask of two-player connect_four has 8 values and not 7 | VM-K52, VM-K42 |

The casRL texts change in casRL's own OpenSpec change, not here.

## Risks / Trade-offs

**Risks**

- [A native env copies the final observation at a wrong site, with no error] → One driver per header compares `final_obs` with the observation of a step that does not reset (VM-RK3).
- [A creator converts `max_episode_steps` to a wrong unit, so the limit fires at a wrong step with a correct flag] → One driver per family checks the exact step (VM-RK14).
- [No new family ran with all its fixes together, only prototypes of single fixes] → One driver per family on both backends. A family that cannot meet the standard goes back to the user as a question (VM-RK15).
- [The fork differs more from upstream 3.0, so a rebase costs more] → The emulation change is small, and generic code stays in `vector.py`, `emulation.py`, `pufferlib.py` and `env_binding.h` (VM-RK5).
- [Returns and random numbers of many C envs differ from upstream and from old runs] → This is intended. The proposal lists the breaking changes (VM-RK6).
- [Live mujoco and procgen can learn worse on raw values, until casRL has its map] → Accepted. The map of `DS-D22` is the answer, and no creator gets a normalizer back (VM-RK19).
- [`spawn` imports the family again in each worker] → Accepted. For cartpole with 3 workers the build and first row take about 0.7 s and not 0.02 s; the time per step does not change (ran). A family with large imports needs more (VM-RK18, VM-D66).
- [A script without `if __name__ == "__main__":` fails with `spawn`] → Python raises in the worker, and VM-FF13 reports the dead worker (VM 4.4).
- [The exit-code check slows the wait loop of `recv()`] → It runs once every 1024 polls. A micro-benchmark compares `recv()` before and after (VM-RK17).
- [The fork hosts two wheels that nobody else maintains; mettagrid needs glibc ≥ 2.43] → The release notes hold the build recipes (VM-RK16).
- [A value target has a small bias where a terminal wins on the limit step] → Accepted with the approved rule. It is zero for a loss that uses the final observation (VM-RK4).

**Named limits that stay (VM 4.4)**

- A PettingZoo agent that ends before its env keeps one row with its final observation and an ignored action, then padding rows. A PettingZoo env cannot reset one agent.
- The first row of an agent after its padding rows has a real observation and `m = 0`.
- An agent that is absent from the reset observation keeps its `r, d, t` and `m = 1` on the end row, with `o = 0` (VM-D36).
- Rendering loses the last frame of each emulated episode.
- The info of the automatic reset is dropped, for Gymnasium envs and for PettingZoo envs. The infos of the step itself stay.
- slimevolley (Gym) gives lower returns than before, because the library's opponent is stronger than PufferLib's random one (VM-D51.3).
- A procgen death on exactly the timeout step gets `t` (VM-D26).
- The sources of decision 3 give no valid final observation at the named ends. At a NaN end the final observation is finite but not a real state (VM-D71).
- kinetix rows can differ between two GPU runs (VM-D70).
- mani_skill repeats only for the same worker layout, because the lanes that end together share one draw (VM-D69).
- microrts has no `coacAI`, the main opponent of its paper (VM-D73).
- `mani_skill.ini` was tuned for the deleted reward mode (VM-D72) `[INFERENCE: its values can be wrong now]`.
- A worker that crashed or hangs cannot close its env, so a process of that env can stay (VM-FF19).
- An open_spiel policy that ignores the mask can repeat an illegal move without end (VM-D51.2).
- A freeway policy cannot see its episode end coming, because the clock is not in the observation (VM-D53).
- jaxlib 0.9.0 can have a scatter bug in its deterministic path. That path is off here (VM 4.4).

## Migration Plan

1. Do the work on the branch `3.0-truncation` in the order above. Do not release or use a partial state (VM-D9).
2. Run the drivers of VM 8 on both backends, in the venv of each family. Record the printed rows in this change, then delete the scripts.
3. Commit and push to `murtazarang/PufferLib`.
4. casRL moves to the new fork commit in its own OpenSpec change. That change also updates its configs, its `DataScheduler` and its specs. Until then casRL stays on the old commit, so nothing breaks in between.

A fork user who is not casRL must do this:
- Put a script that uses `Multiprocessing` under `if __name__ == "__main__":`.
- Delete code that skips the extra row of an emulated episode.
- Replace `reset_frequency` (terraform), `max_steps` (trash_pickup, tribal_village) and `max_cycles` (mpe2) with `max_episode_steps`.
- Remove `obs_norm` and `gamma` from mujoco calls.
- Remove `rng` and `i` from whisker_racer calls.

**Rollback:** revert the commits of this change. There is no data to migrate and no flag that selects the old behaviour. casRL rolls back by pointing its dependency at the old commit `50334841`. Do not revert single fixes: a part of the change gives two meanings of a row again.
