"""Headless sanity check of the wheel-leg mjlab env (no viewer needed).

Builds the play-mode environment on CUDA, steps it with zero actions and prints
the observation layout plus a few physical quantities, so the MJCF / actuator /
closed-chain setup can be verified on a server without a display.

    uv run python -m wheelleg_ppo.scripts.check_env --steps 200
"""

from __future__ import annotations

from dataclasses import dataclass

import mjlab
import torch
import tyro

import wheelleg_ppo.tasks  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from wheelleg_ppo.tasks import TASK_ID


@dataclass
class CheckConfig:
  steps: int = 200
  num_envs: int = 4
  device: str = "cuda:0"


def main() -> None:
  cfg_cli = tyro.cli(CheckConfig, config=mjlab.TYRO_FLAGS)
  env_cfg = load_env_cfg(TASK_ID, play=True)
  env_cfg.scene.num_envs = cfg_cli.num_envs
  env = ManagerBasedRlEnv(cfg=env_cfg, device=cfg_cli.device)

  obs, _ = env.reset()
  print("obs groups:", {k: tuple(v.shape) for k, v in obs.items()})
  print("action dim:", env.action_manager.total_action_dim)
  print("command:", env.command_manager.get_command("command").tolist())

  robot = env.scene["robot"]
  print(f"init base z: {robot.data.root_link_pos_w[:, 2].tolist()}")
  print(f"init base quat: {robot.data.root_link_quat_w[0].tolist()}")
  print(f"joint names: {list(robot.joint_names) if hasattr(robot, 'joint_names') else 'n/a'}")

  zero = torch.zeros(
      env.num_envs, env.action_manager.total_action_dim, device=env.device
  )
  rew = torch.zeros(env.num_envs, device=env.device)
  n_term = 0
  n_timeout = 0
  for _ in range(cfg_cli.steps):
    obs, rew, term, trunc, _ = env.step(zero)
    n_term += int(term.sum())
    n_timeout += int(trunc.sum())

  print(f"after {cfg_cli.steps} steps ({cfg_cli.steps * env.step_dt:.2f} s):")
  print(f"  reward mean {rew.mean().item():+.4f}  terminated {n_term}  timeouts {n_timeout}")
  print(f"  base z  {[round(v, 4) for v in robot.data.root_link_pos_w[:, 2].tolist()]}")
  print(f"  base quat {[round(v, 3) for v in robot.data.root_link_quat_w[0].tolist()]}")
  print(f"  root vel b {[round(v, 3) for v in robot.data.root_link_lin_vel_b[0].tolist()]}")
  print("  obs stats:", {
      k: (round(float(v.min()), 3), round(float(v.max()), 3)) for k, v in obs.items()
  })
  print("CHECK ENV OK")


if __name__ == "__main__":
  main()
