"""CoGames wrapper for PufferLib."""

import functools
import numpy as np
from cogames.cli.mission import get_mission
from mettagrid import PufferMettaGridEnv
from mettagrid.envs.stats_tracker import StatsTracker
from mettagrid.simulator import Simulator
from mettagrid.util.stats_writer import NoopStatsWriter


def env_creator(name="cogames.cogs_v_clips.machina_1.open_world"):
    return functools.partial(make, name=name)


def make(name="cogames.cogs_v_clips.machina_1.open_world", variants=None, cogs=None, render_mode="auto", max_episode_steps=1000, seed=0, buf=None):
    mission_name = name.removeprefix("cogames.cogs_v_clips.") if name.startswith("cogames.cogs_v_clips.") else name
    variants = variants.split() if isinstance(variants, str) else variants
    _, env_cfg, _ = get_mission(mission_name, variants_arg=variants, cogs=cogs)
    env_cfg.game.max_steps = max_episode_steps or 0
    env_cfg.game.episode_truncates = True

    render = "none" if render_mode == "auto" else "unicode" if render_mode in {"human", "ansi"} else render_mode
    simulator = Simulator()
    simulator.add_event_handler(StatsTracker(NoopStatsWriter()))
    env = CoGamesEnv(simulator=simulator, cfg=env_cfg, buf=buf, seed=seed)
    env.render_mode = render
    return env


class CoGamesEnv(PufferMettaGridEnv):
    def __init__(self, simulator, cfg, buf=None, seed=0):
        self.rng = np.random.default_rng(1 + seed)
        super().__init__(simulator=simulator, cfg=cfg, buf=buf)

    def _new_sim(self):
        self._current_cfg.game.map_builder.seed = int(self.rng.integers(2**31))
        self._current_seed = int(self.rng.integers(2**31))
        super()._new_sim()

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(1 + seed)
        self._new_sim()
        return self.observations, []

    def step(self, actions):
        self.terminals[:] = False
        self.truncations[:] = False
        _, _, _, _, info = super().step(actions)
        if self.terminals.all() or self.truncations.all():
            ended = self.rewards.copy(), self.terminals.copy(), self.truncations.copy()
            if self.final_observations is not None:
                self.final_observations[:] = self.observations
            self._new_sim()
            self.rewards[:], self.terminals[:], self.truncations[:] = ended

        return self.observations, self.rewards, self.terminals, self.truncations, [info] if info else []
