"""Headless sanity check of the wheel-leg mjlab envs (no viewer needed).

Builds an environment on the GPU box, steps it with zero actions and prints the
observation layout, the terrain layout and a few physical quantities, so the
MJCF / actuator / closed-chain / terrain setup can be verified without a display.

    # flat-ground task, play config
    uv run python -m wheelleg_ppo.scripts.check_env --steps 200

    # complex-terrain task (builds the 8x6 procedural terrain grid)
    uv run python -m wheelleg_ppo.scripts.check_env --task parkour --steps 200

    # training config (domain randomization + curriculum on)
    uv run python -m wheelleg_ppo.scripts.check_env --task parkour --no-play

Run this before training: it catches every config error (bad field name, wrong
sensor name, missing env origin) in a few seconds instead of after a long run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import mjlab
import torch
import tyro

import wheelleg_ppo.tasks  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from wheelleg_ppo.tasks import (
  DEMO_TASK_ID,
  LEGACY_TASK_ID,
  PARKOUR_TASK_ID,
  TASK_ID,
)

TASKS: dict[str, str] = {
    "flat": TASK_ID,
    "legacy": LEGACY_TASK_ID,
    "demo": DEMO_TASK_ID,
    "parkour": PARKOUR_TASK_ID,
}


@dataclass
class CheckConfig:
  task: Literal["flat", "legacy", "demo", "parkour"] = "flat"
  """Which registered task to build."""
  play: bool = True
  """Use the play-mode config (deterministic, one env) instead of training."""
  steps: int = 200
  num_envs: int = 4
  device: str = "cuda:0"


def main() -> None:
  cfg_cli = tyro.cli(CheckConfig, config=mjlab.TYRO_FLAGS)
  task_id = TASKS[cfg_cli.task]
  env_cfg = load_env_cfg(task_id, play=cfg_cli.play)
  env_cfg.scene.num_envs = cfg_cli.num_envs
  env = ManagerBasedRlEnv(cfg=env_cfg, device=cfg_cli.device)

  obs, _ = env.reset()
  print(f"task      : {task_id}")
  print("obs groups:", {k: tuple(v.shape) for k, v in obs.items()})
  print("action dim:", env.action_manager.total_action_dim)
  print("command   :", env.command_manager.get_command("command").tolist())

  robot = env.scene["robot"]
  print(f"init base z: {robot.data.root_link_pos_w[:, 2].tolist()}")
  print(f"init base quat: {robot.data.root_link_quat_w[0].tolist()}")
  print(f"n joints  : {len(robot.joint_names)}  {list(robot.joint_names)}")

  scene = env.scene
  print("sensors   :", sorted(scene.sensors.keys()) if hasattr(scene.sensors, "keys") else scene.sensors)
  terrain = getattr(scene, "terrain", None)
  if terrain is not None:
    print(f"terrain   : type={terrain.cfg.terrain_type}")
    gen = terrain.cfg.terrain_generator
    if gen is not None:
      print(f"  generator: size={gen.size} rows={gen.num_rows} cols={gen.num_cols}"
            f" curriculum={gen.curriculum} border={gen.border_width}")
      print(f"  columns  : {list(gen.sub_terrains.keys())}")
    if getattr(terrain, "terrain_origins", None) is not None:
      origins = terrain.terrain_origins
      print(f"  origins  : shape={tuple(origins.shape)} z range"
            f" [{float(origins[..., 2].min()):+.3f}, {float(origins[..., 2].max()):+.3f}] m")
    if getattr(terrain, "env_origins", None) is not None:
      z = terrain.env_origins[:, 2]
      print(f"  spawn z  : [{float(z.min()):+.3f}, {float(z.max()):+.3f}] m")
  if env_cfg.curriculum:
    print("curriculum:", list(env_cfg.curriculum.keys()))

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
