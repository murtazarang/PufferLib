"""Run PufferLib 4.0 ``torch_pufferl.PuffeRL`` on the PufferLib 3.0 Ocean CartPole vector.

PufferLib 4.0 trains through a native vector (``pufferlib._C``: CUDA kernels plus the compiled environment) that exposes pointers to
observation, reward and terminal buffers and steps them with ``cpu_step`` or ``gpu_step``. The Ocean environment of the casRL workload is
the PufferLib 3.0 CartPole (``pufferlib.ocean.cartpole``) and PufferLib 3.0 owns the package name ``pufferlib``, including its own ``pufferlib._C``.
Both cannot be imported as ``pufferlib`` in one process, so this module resolves the clash as follows:

* PufferLib 3.0 stays the importable ``pufferlib`` (Ocean binding, ``vector.Serial``).
* The 4.0 Python sources of this checkout (``../pufferlib``: ``torch_pufferl.py``, ``models.py``, ``muon.py``) are loaded from their files as the
  package ``pufferlib4``. ``torch_pufferl.py`` imports its siblings relatively, so the only upstream change is that import style.
* ``pufferlib4._C`` is this module's :data:`backend` object instead of the compiled extension. It provides ``gpu``, ``precision_bytes``,
  ``puff_advantage`` and ``get_utilization``, and :class:`OceanVector` provides the vector pointer interface that ``PuffeRL`` reads
  (``PuffeRL.__init__`` and ``rollouts``): ``gpu``, ``total_agents``, ``obs_size``, ``obs_dtype``, ``num_atns``, ``act_sizes``, ``gpu_obs_ptr``,
  ``gpu_rewards_ptr``, ``gpu_terminals_ptr``, ``reset``, ``gpu_step``, ``log`` and ``close``.

Dynamics differences from a native 4.0 run (see also ``baselines/README.md``):

* The environment steps on the host through the PufferLib 3.0 Serial vector; ``gpu_step`` copies the action pointer device-to-host and the
  observation, reward and terminal buffers host-to-device each step. The native 4.0 environment steps on the device. Environment dynamics are the 3.0 C code.
* ``terminals`` carries the 3.0 terminal flag only. The 200-tick limit resets the environment with zero reward and no flag, exactly as in the casRL workload.
* ``puff_advantage`` re-implements the 4.0 CUDA kernel in torch (the vectorised kernel for horizons divisible by four, the scalar one otherwise);
  the native ``_C`` is not built.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from baselines_common import make_cartpole_vector, vector_actions

SOURCES = Path(__file__).resolve().parents[1] / "pufferlib"
"""Directory of the PufferLib 4.0 Python sources of this checkout."""

_TYPESTR = {torch.float32: "<f4"}


class _DevicePointer:
    """Expose a raw CUDA pointer through ``__cuda_array_interface__`` so ``torch.as_tensor`` can view it without a copy."""

    def __init__(self, pointer: int, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        self.__cuda_array_interface__ = {"data": (pointer, False), "shape": shape, "typestr": _TYPESTR[dtype], "version": 2}


def _device_tensor(pointer: int, shape: tuple[int, ...]) -> torch.Tensor:
    return torch.as_tensor(_DevicePointer(pointer, shape, torch.float32))


def _puff_advantage(values_ptr, rewards_ptr, dones_ptr, importance_ptr, advantages_ptr, num_steps, horizon, gamma, lam, rho_clip, c_clip) -> None:
    """``_C.puff_advantage``: V-trace-corrected GAE written into ``advantages`` ``[num_steps, horizon]`` (``pufferlib.cu`` ``puff_advantage*``)."""
    shape = (num_steps, horizon)
    values, rewards, dones, importance = (_device_tensor(ptr, shape) for ptr in (values_ptr, rewards_ptr, dones_ptr, importance_ptr))
    advantages = _device_tensor(advantages_ptr, shape)
    vectorised_kernel = horizon % 4 == 0  # ``bindings.cu`` launches the float4 kernel exactly when horizon % N == 0 with N = 4 for float32
    next_value, next_done, next_reward = values[:, -1], dones[:, -1], rewards[:, -1]
    last = torch.zeros_like(next_value)
    for t in range(horizon - 2, -1, -1):
        not_terminal = 1.0 - next_done
        rho = importance[:, t].clamp(max=rho_clip)
        c = importance[:, t].clamp(max=c_clip)
        value = values[:, t]
        if vectorised_kernel:
            delta = rho * (next_reward + gamma * next_value * not_terminal - value)
        else:
            delta = rho * next_reward + gamma * next_value * not_terminal - value
        last = delta + gamma * lam * c * last * not_terminal
        advantages[:, t] = last
        next_value, next_done, next_reward = value, dones[:, t], rewards[:, t]


def _get_utilization(_gpu_id: int) -> dict:
    return {}


backend = ModuleType("pufferlib4._C")
backend.gpu = torch.cuda.is_available()
backend.precision_bytes = 4
backend.puff_advantage = _puff_advantage
backend.puff_advantage_cpu = None
backend.get_utilization = _get_utilization


def load_training_backend() -> ModuleType:
    """Import the 4.0 Python sources as ``pufferlib4`` with :data:`backend` as its ``_C`` and return ``pufferlib4.torch_pufferl``."""
    if "pufferlib4" not in sys.modules:
        spec = importlib.util.spec_from_file_location("pufferlib4", SOURCES / "__init__.py", submodule_search_locations=[str(SOURCES)])
        package = importlib.util.module_from_spec(spec)
        sys.modules["pufferlib4"] = package
        sys.modules["pufferlib4._C"] = backend
        package._C = backend
        spec.loader.exec_module(package)
    return importlib.import_module("pufferlib4.torch_pufferl")


class OceanVector:
    """The native-vector pointer interface of PufferLib 4.0 over the PufferLib 3.0 Serial Ocean CartPole vector."""

    gpu = True
    obs_dtype = "FloatTensor"
    obs_size = 4
    num_atns = 1

    def __init__(self, continuous: bool, total_agents: int, seed: int, recorder=None) -> None:
        self.continuous = continuous
        self.total_agents = total_agents
        self.act_sizes = (1,) if continuous else (2,)
        self.seed = seed
        self.recorder = recorder
        self._vec = make_cartpole_vector(continuous, num_envs=total_agents, seed=seed)
        device = torch.device("cuda")
        self._obs = torch.zeros(total_agents, self.obs_size, dtype=torch.float32, device=device)
        self._rewards = torch.zeros(total_agents, dtype=torch.float32, device=device)
        self._terminals = torch.zeros(total_agents, dtype=torch.float32, device=device)
        self.gpu_obs_ptr = self._obs.data_ptr()
        self.gpu_rewards_ptr = self._rewards.data_ptr()
        self.gpu_terminals_ptr = self._terminals.data_ptr()
        self._log_n = 0.0
        self._log_sums: dict[str, float] = {}

    def _publish(self, obs: np.ndarray, rewards: np.ndarray, terminals: np.ndarray) -> None:
        self._obs.copy_(torch.from_numpy(obs))
        self._rewards.copy_(torch.from_numpy(rewards))
        self._terminals.copy_(torch.from_numpy(terminals.astype(np.float32)))

    def reset(self) -> None:
        obs, _ = self._vec.reset(seed=self.seed)
        zeros = np.zeros(self.total_agents, dtype=np.float32)
        self._publish(obs, zeros, zeros)

    def gpu_step(self, actions_ptr: int) -> None:
        actions = _device_tensor(actions_ptr, (self.total_agents, self.num_atns)).cpu().numpy()
        obs, rewards, terminals, _truncations, infos = self._vec.step(vector_actions(actions, self.continuous))
        self._publish(obs, rewards, terminals)
        if self.recorder is not None:
            self.recorder.step(rewards, infos)
        for info in infos:
            if info:
                weight = float(info["n"])
                self._log_n += weight
                for key, value in info.items():
                    if key != "n":
                        self._log_sums[key] = self._log_sums.get(key, 0.0) + weight * float(value)

    def log(self) -> dict[str, float]:
        """Return the episode statistics averaged over the episodes completed since the previous call, like the native vector's ``log``."""
        if self._log_n == 0.0:
            return {}
        logs = {key: total / self._log_n for key, total in self._log_sums.items()}
        logs["n"] = self._log_n
        self._log_n = 0.0
        self._log_sums = {}
        return logs

    def close(self) -> None:
        self._vec.close()
