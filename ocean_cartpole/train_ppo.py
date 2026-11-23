"""PufferLib 4.0 ``torch_pufferl.py`` PPO on the shared Ocean CartPole workload (discrete and ``--env.continuous 1``).

The trainer is the upstream ``torch_pufferl.PuffeRL`` class (Muon, prioritized segment sampling, V-trace advantages, MinGRU policy), unchanged apart from the
relative imports that let it load beside PufferLib 3.0, driven through the vector pointer interface of ``vector_backend.py``. Configuration is the shipped
``config/default.ini`` plus ``config/cartpole.ini``; the workload is forced by arguments placed before yours (so yours still win):
``--vec.total-agents 8192 --train.total-timesteps 20971520``.

The loop is the training part of ``pufferl._train``: ``total_timesteps // (total_agents * horizon)`` times ``rollouts(); train()``. The checkpoint-driven
evaluation epochs are replaced by the shared protocol (``baselines_common.evaluate_policy``, sampled actions) on a fresh vector. The shipped recipe's
fractional ``policy.num_layers`` (a sweep result) is truncated to an integer because ``models.MinGRU`` builds ``range(num_layers)`` layers.

Usage: ``python baselines/pufferlib4/ocean_cartpole/train_ppo.py [--seed N] [--result-path P] [--env.continuous 1] [any config argument]``.
"""

from __future__ import annotations

import argparse
import ast
import configparser
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from baselines_common import (
    NUM_ENVS,
    TOTAL_AGENT_STEPS,
    RunRecord,
    default_result_path,
    evaluate_policy,
)
from vector_backend import OceanVector, load_training_backend

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
WORKLOAD_ARGUMENTS = ["--vec.total-agents", str(NUM_ENVS), "--train.total-timesteps", str(TOTAL_AGENT_STEPS), "--seed", "1"]


def load_config(env_name: str = "cartpole") -> dict:
    """Read ``default.ini`` then ``<env_name>.ini`` and expose every key as ``--section.key`` like ``pufferl.load_config``."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-path", type=str, default="", help="Where to write the result record")
    files = configparser.ConfigParser()
    files.read([CONFIG_DIR / "default.ini", CONFIG_DIR / f"{env_name}.ini"])
    for section in files.sections():
        for key in files[section]:
            try:
                value = ast.literal_eval(files[section][key])
            except (ValueError, SyntaxError):
                value = files[section][key]
            flag = f"--{key}" if section == "base" else f"--{section}.{key}"
            kind = type(value)
            parser.add_argument(flag.replace("_", "-"), default=value, type=lambda text, kind=kind: text if text == "auto" else kind(text))
    sys.argv = [sys.argv[0], *WORKLOAD_ARGUMENTS, *sys.argv[1:]]
    nested: dict = defaultdict(dict)
    for key, value in vars(parser.parse_args()).items():
        *sections, leaf = key.split(".")
        target = nested
        for section in sections:
            target = target.setdefault(section, {})
        target[leaf] = value
    nested["env_name"] = env_name
    return dict(nested)


def main() -> None:
    args = load_config()
    continuous = bool(args["env"]["continuous"])
    seed = args["seed"]
    args["train"]["seed"] = seed
    args["policy"]["num_layers"] = int(args["policy"]["num_layers"])
    args.update(load_id=None, load_model_path=None, wandb=False, checkpoint_dir="checkpoints", gpu_id=0)
    total_agents = args["vec"]["total_agents"]
    config = args["train"]
    assert config["minibatch_size"] % config["horizon"] == 0 and config["minibatch_size"] <= total_agents * config["horizon"]

    result_path = args["result_path"] or default_result_path("pufferlib4", "ppo", continuous, seed)
    run = RunRecord(
        framework="pufferlib4",
        algorithm="ppo",
        script=os.path.relpath(__file__),
        continuous=continuous,
        seed=seed,
        result_path=result_path,
        hyperparameters={key: value for key, value in args.items() if key in ("train", "vec", "env", "policy", "torch")},
        minibatch_size=config["minibatch_size"],
        num_envs=total_agents,
        total_agent_steps=config["total_timesteps"],
    )

    torch_pufferl = load_training_backend()
    vec = OceanVector(continuous, total_agents, seed, recorder=run.recorder)
    policy = torch_pufferl.load_policy(args, vec)
    trainer = torch_pufferl.PuffeRL(args, vec, policy, verbose=False)

    optimizer_updates = 0
    optimizer_step = trainer.optimizer.step

    def counted_step(*step_args, **step_kwargs):
        nonlocal optimizer_updates
        optimizer_updates += 1
        return optimizer_step(*step_args, **step_kwargs)

    trainer.optimizer.step = counted_step

    epochs = config["total_timesteps"] // (total_agents * config["horizon"])
    run.training_started()
    for epoch in range(epochs):
        trainer.rollouts()
        trainer.train()
        if epoch % 10 == 0:
            print(f"epoch={epoch} global_step={trainer.global_step} updates={optimizer_updates} env={trainer.env_logs}")
    run.training_finished(optimizer_updates, agent_steps=trainer.global_step)
    trainer.close()

    state = [policy.initial_state(total_agents, device="cuda")]

    @torch.no_grad()
    def sampled_actions(observations: np.ndarray) -> np.ndarray:
        logits, _, state[0] = policy.forward_eval(torch.as_tensor(observations, device="cuda"), state[0])
        action, _, _ = torch_pufferl.sample_logits(logits)
        return action.cpu().numpy()

    run.set_evaluation(evaluate_policy(sampled_actions, continuous, seed=seed + 1_000_000, num_envs=total_agents), "sample")
    result_file = run.write()
    print(f"result record: {result_file}")
    print(f"evaluation mean score={run.evaluation.mean_score:.2f} episode_return={run.evaluation.mean_episode_return:.2f}")


if __name__ == "__main__":
    main()
