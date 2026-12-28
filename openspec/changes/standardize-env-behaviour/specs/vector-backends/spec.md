# Spec Delta

## Purpose

Defines the life of a `Serial` or `Multiprocessing` vector env behind `pufferlib.vector.make`: how it starts its workers and builds its envs, how it hands over the final observations, how a reset clears its buffers, how it reports a dead worker, and how it closes. It also defines the final observations of `backend=PufferEnv`, which returns one native env instance with no vector layer.

## ADDED Requirements

### Requirement: compute_final_obs asks for the final observations
`pufferlib.vector.make` SHALL take the boolean keyword `compute_final_obs`, default `False`, for the backends `Serial`, `Multiprocessing` and `PufferEnv`. With `True` the returned vector env SHALL have the attribute `final_observations`. With `False`, `Serial` and `Multiprocessing` SHALL NOT allocate the buffer, and their envs SHALL NOT copy a final observation (VM-D12a, VM-D21, VM-FF11).

#### Scenario: Buffer asked for
- **WHEN** a user calls `make(creator, backend=Serial, num_envs=2, compute_final_obs=True)` with one agent per env
- **THEN** `vecenv.final_observations` exists with the shape `[2, *obs_shape]`

#### Scenario: Buffer not asked for
- **WHEN** a user calls `make` with `Serial` or `Multiprocessing` and without `compute_final_obs`
- **THEN** no final observation buffer is allocated
- **AND** the rows of `recv()` equal the rows of a run with `compute_final_obs=True`

### Requirement: A native env without a vector layer gives final observations
A native env that is built with no buffers of a vector layer SHALL allocate its own `final_observations`: zeros, with the shape and the dtype of its `observations`. It SHALL fill the buffer as it does under `Serial`: compute, copy, reset. So `make` with `backend=PufferEnv` and `compute_final_obs=True` SHALL return an env whose `final_observations` is valid on end rows. This instance has the buffer also when the caller does not ask for it (VM-FF11; added detail, see the proposal).

#### Scenario: Two cartpole lanes in one PufferEnv
- **WHEN** a user calls `make(Cartpole, env_kwargs={'num_envs': 2}, backend=PufferEnv, compute_final_obs=True)`, and `e5_a3` ends `e5` in lane b1
- **THEN** `final_observations[b1]` is `e5_o4` on row 4, and `observations[b1]` is `e6_o0`
- **AND** `final_observations` has the shape and the dtype of `observations`

### Requirement: Ray refuses compute_final_obs
`pufferlib.vector.make` SHALL raise `pufferlib.APIUsageError`, as for its other invalid arguments, when it gets `compute_final_obs=True` with `backend=Ray`. The message SHALL name `Ray` (VM-D21).

#### Scenario: Ray
- **WHEN** a user calls `make` with `compute_final_obs=True` and `backend=Ray`
- **THEN** `make` raises `pufferlib.APIUsageError`, and the message names `Ray`

### Requirement: final_observations has the layout of the observations
After each `recv()`, `final_observations` SHALL have the shape, the dtype and the slots of the returned observations: row `j` of both is the same agent. A structured observation SHALL have the same flat form in both. `recv()` SHALL keep its 7 return values (VM-D21).

#### Scenario: Seven values
- **WHEN** a user calls `recv()` on a vector env with `compute_final_obs=True`
- **THEN** it returns observations, rewards, terminals, truncations, infos, agent ids and masks, and nothing more

#### Scenario: Structured observation
- **WHEN** nethack returns a dict as `e5_o4` and as `e6_o0`
- **THEN** row 4 of lane b1 holds the flat form of `e6_o0` in the observations and the flat form of `e5_o4` in `final_observations`

#### Scenario: Agent slots
- **WHEN** 2 envs with 3 agents each run, and agent 1 of env 1 is cut
- **THEN** row 4 of `final_observations` holds the final observation of that agent, as row 4 of `terminals` and `truncations` is its row

### Requirement: final_observations is valid only on an end row
Row `j` of `final_observations` SHALL hold the final observation of an ended episode in the `recv()` whose row `j` has `d` or `t` set. On every other row it holds an older value. The vector env SHALL NOT clear that value, and a consumer SHALL NOT read it (VM-D21, VM-S10).

#### Scenario: Two lanes end on different steps
- **WHEN** lane b0 ends `e0` on step 3 with `d = 1`, and lane b1 ends `e5` with `e5_a3` on step 4 with `t = 1`
- **THEN** after step 3 row 0 of `final_observations` is `e0_o4`
- **AND** after step 4 row 1 is `e5_o4`, and row 0 still holds the older `e0_o4`

#### Scenario: One agent ends before its env
- **WHEN** agent `p1` of a PettingZoo env dies on step 2 and the env goes on
- **THEN** the row of `p1` in `final_observations` is valid on step 2

#### Scenario: A source with no valid final observation
- **WHEN** a user calls `make` with `compute_final_obs=True` on procgen coinrun
- **THEN** `make` raises no error, and the value on an end row is not a valid final observation (VM-D20 rule 8)

### Requirement: A reset clears the buffers
A reset of the vector env SHALL set `rewards`, `terminals` and `truncations` of every slot to 0 and `masks` to 1 before the envs reset. An env then sets `m = 0` for an agent that is absent at the reset (VM-S6, VM-FF12, VM-D24).

#### Scenario: Reset on an end row
- **WHEN** native cartpole ends `e0` with `e0_a3` and `d = 1`, and the user then resets the vector env
- **THEN** the first row holds the first observation of a new episode, with `r = d = t = 0` and `m = 1`

#### Scenario: Many agents in one env
- **WHEN** a native snake env with 256 snakes is reset after a row with flags
- **THEN** all 256 slots have `r = d = t = 0` and `m = 1`, not only slot 0

### Requirement: A second reset returns
A reset of a running vector env SHALL return on both backends, also when a worker has just sent infos (VM-S7, RA-B1).

#### Scenario: Reset, reset
- **WHEN** a Multiprocessing vector env with 3 workers and an env that gives infos gets `async_reset(1)`, `recv()`, `async_reset(2)`, `recv()`
- **THEN** all four calls return, and the last one gives the first rows of seed 2

#### Scenario: Reset after steps
- **WHEN** the same vector env runs 5 steps and then gets `async_reset(2)` and `recv()`
- **THEN** both calls return

### Requirement: A dead worker raises
When a `Multiprocessing` worker process ends while `recv()` or a reset waits for it, that call SHALL raise an error. The error SHALL name the index of the worker and its exit code (VM-FF13).

#### Scenario: Crash in a step
- **WHEN** worker 1 of 3 ends with exit code 1 in step 5
- **THEN** `recv()` raises an error that names worker 1 and exit code 1, and does not wait forever

#### Scenario: Crash in a reset
- **WHEN** worker 2 of 3 ends during a reset
- **THEN** the waiting call raises an error that names worker 2 and its exit code

### Requirement: Serial keeps only the envs it runs
`Serial` SHALL close the env that it builds only to read the spaces and the agent count, before it builds the envs that it runs (VM-FF14).

#### Scenario: Three envs
- **WHEN** a user calls `make` with `backend=Serial` and `num_envs=3` on an env that counts its open instances
- **THEN** 3 instances are open after `make`, not 4

#### Scenario: Multiprocessing keeps one env in the parent
- **WHEN** the same env runs with Multiprocessing, `num_envs=3` and `num_workers=3`
- **THEN** 4 instances are open: 3 in the workers, and one in the parent until `close()`

### Requirement: Workers start as new processes
`Multiprocessing` SHALL always start its workers with `spawn`: a new Python process that imports the creator itself. It SHALL have no argument for the start method, and SHALL NOT change the global start method of Python (VM-FF16, VM-D66).

#### Scenario: The parent already uses the GPU
- **WHEN** the parent has already started JAX, CUDA or Java, and 3 workers of craftax, mani_skill or microrts start
- **THEN** each worker returns its first row `e5_o0`

#### Scenario: Script without a main guard
- **WHEN** a script calls `make` with `Multiprocessing` outside `if __name__ == "__main__":`
- **THEN** Python raises in the worker, and the parent reports the dead worker (VM 4.4)

### Requirement: Lambda creators keep working
A `lambda` or a local function SHALL work as an env creator with `Multiprocessing`, and so SHALL its arguments (VM-FF16).

#### Scenario: Lambda creator
- **WHEN** a user calls `make(lambda buf=None, seed=0: ToyEnv(buf=buf, seed=seed), backend=Multiprocessing, num_envs=3, num_workers=3)`
- **THEN** the three workers build the env and return their first rows

### Requirement: close ends every worker and its env
`Multiprocessing.close()` SHALL let each worker finish its step, close its envs, and end. It SHALL wait at most 5 s for all workers together, then terminate the workers that still run. The driver env of the parent SHALL be closed last. No worker SHALL stay (VM-S7, VM-FF19, VM-D67).

#### Scenario: StarCraft II games end
- **WHEN** smac runs with 3 workers and one game each, and `close()` comes after `e5_a3`
- **THEN** each worker finishes `e5_a3` and ends its game, and 0 games stay

#### Scenario: Any state of a worker
- **WHEN** each env owns one child process, and `close()` comes while the workers are idle, in a step, or hold infos that nobody has read
- **THEN** 0 child processes and 0 workers stay

#### Scenario: A hung worker
- **WHEN** one worker hangs in a step and `close()` is called
- **THEN** `close()` terminates it after the common 5 s and returns
- **AND** a process that the hung env owned can stay, because its env could not close (VM 4.4)

### Requirement: Workers end when the script ends
A `Multiprocessing` vector env that was not closed SHALL close by itself when the Python process exits (VM-FF19).

#### Scenario: Script without close
- **WHEN** a script with 3 workers ends without a call of `close()`
- **THEN** the workers end, and the script ends with exit code 0

### Requirement: A native env closes without an error by default
`PufferEnv.close()` SHALL do nothing by default and SHALL NOT raise. An env SHALL override it only for things that it owns, and its `close()` SHALL NOT stop other envs of the same process (VM-FF20).

#### Scenario: craftax and kinetix
- **WHEN** a user calls `close()` on a vector env of craftax or kinetix
- **THEN** no `NotImplementedError` is raised

#### Scenario: One microrts env closes
- **WHEN** one of several microrts envs in one process closes
- **THEN** the others still step, and a new microrts env can be built (MR6)
