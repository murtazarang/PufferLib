"""
Tribal Village Environment PufferLib Integration.

Prefers a local tribal-village checkout for rapid iteration; falls back to the
installed package if not present.
"""

import functools
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

import pufferlib.emulation


def _import_tribal_village_env():
    """Prefer local tribal-village checkout if present; else import package."""
    repo_root = Path(__file__).resolve().parents[2]
    fallback_dir = repo_root.parent / 'tribal-village'
    if fallback_dir.exists():
        if str(fallback_dir) not in sys.path:
            sys.path.insert(0, str(fallback_dir))
        try:
            from tribal_village_env.environment import TribalVillageEnv  # type: ignore
            return TribalVillageEnv
        except ImportError:
            pass

    try:
        from tribal_village_env.environment import TribalVillageEnv  # type: ignore
        return TribalVillageEnv
    except ImportError as exc:
        raise ImportError("""Failed to import tribal-village environment. Install the package with
  pip install pufferlib[tribal-village] --no-build-isolation
or keep a checkout at ../tribal-village containing tribal_village_env/.""") from exc


class TribalVillagePettingZoo:
    def __init__(self, env, seed):
        self.env = env
        self.rng = np.random.default_rng(seed)
        self.agents = self.possible_agents = env.possible_agents
        self.render_mode = env.render_mode
        self.render = env.render
        self.step = env.step
        self.close = env.close

    def observation_space(self, agent):
        return self.env.single_observation_space

    def action_space(self, agent):
        return self.env.single_action_space

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.env.config['seed'] = self.rng.integers(1, 2**31)
        self.env._apply_nim_config()
        return self.env.reset()


def env_creator(name='tribal_village'):
    return functools.partial(make, name=name)


def make(name='tribal_village', config=None, buf=None, seed=0, max_episode_steps=1000, **kwargs):
    """Create a tribal village PufferLib environment instance."""
    TribalVillageEnv = _import_tribal_village_env()

    # Merge config with kwargs
    if config is None:
        config = {}
    config = {**config, **kwargs, 'max_steps': max_episode_steps}

    # Create the environment
    env = TribalVillagePettingZoo(TribalVillageEnv(config=config), seed)
    return pufferlib.emulation.PettingZooPufferEnv(env=env, buf=buf)
