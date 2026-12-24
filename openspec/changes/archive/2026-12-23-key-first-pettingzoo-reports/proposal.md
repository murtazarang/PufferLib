# Proposal

## Why

PettingZoo envs return infos keyed by agent name (`{agent: {key: value}}`), and `PettingZooPufferEnv` passed that dict on unchanged. A consumer that reads infos by field name (casRL) then sees fields named after agents, and mpe2 with `benchmark_data=True` reports one unnamed `benchmark_data` tuple per agent. casRL approved a rule for env reports: every field is a named key, and multi-agent values are key-first, one value per agent (`~/github/Coordination-At-Scale-RL/human_docs/working/pufferlib/modern-api/modern-api.md`, D10, and its decision ledger).

## What Changes

- **BREAKING** `PettingZooPufferEnv.reset` and `.step` return infos key-first: `{key: tuple of one value per agent in possible_agents order}`. An agent that does not report a key gets `None` at its position. A key that no agent reports is absent. If no agent reports a key, infos is `{}`.
- The mpe2 creator, with `benchmark_data=True`, replaces each agent's `benchmark_data` value with named fields per env and agent role (mpe2 1.2.0 field names). Without `benchmark_data=True`, the creator does not change infos.

## Capabilities

### New Capabilities
- `pettingzoo-reports`: the shape and field names of the infos that PettingZoo envs return through PufferLib emulation, including the mpe2 `benchmark_data` field names.

### Modified Capabilities
<!-- none: the project has no specs yet -->

## Impact

- `pufferlib/emulation.py`: `PettingZooPufferEnv.reset` and `.step`.
- `pufferlib/environments/mpe2/environment.py`: field table and a PettingZoo parallel wrapper applied when `benchmark_data=True`.
- Consumers that indexed infos by agent name (`infos[agent][key]`) must read `infos[key][i]`. Wrappers that merge agent infos before emulation (`pufferlib.MeanOverAgents`) no longer fit this shape; its only user, the nmmo creator, already imports a missing `pufferlib.postprocess` module.
- No new dependency; no new tests in the repo.
