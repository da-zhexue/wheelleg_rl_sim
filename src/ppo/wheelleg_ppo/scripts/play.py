"""Play a wheel-leg policy in the MuJoCo viewer.

Examples
--------
    # demo without any checkpoint (zero policy, shows the env / falls over)
    uv run python -m wheelleg_ppo.scripts.play --agent zero

    # trained policy, 1 env, Viser viewer
    uv run python -m wheelleg_ppo.scripts.play \
        --agent trained --checkpoint-file logs/wheelleg_ppo/<run>/model_<it>.pt

    # fixed command instead of the scripted demo (forward 0.4 m/s, no turn)
    uv run python -m wheelleg_ppo.scripts.play --agent trained \
        --checkpoint-file ... --vx 0.4 --wz 0.0

The command script drives the robot through stand -> drive -> turn -> reverse ->
leg-length changes, which is the wheel-leg equivalent of the body-frame
velocity commands SuperMimic plays (`[vx, wz]` held for a few seconds).  In the
Viser viewer the command joystick can override the script at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import mjlab
import tyro

import wheelleg_ppo.tasks  # noqa: F401  (registers the tasks)
from mjlab.scripts.play import PlayConfig, run_play
from wheelleg_ppo.tasks import DEMO_TASK_ID, TASK_ID, configure_play_command


@dataclass
class DemoConfig:
  agent: Literal["zero", "random", "trained"] = "zero"
  """Use a dummy policy (no checkpoint) or a trained one."""
  checkpoint_file: str | None = None
  num_envs: int = 1
  device: str | None = None
  viewer: Literal["auto", "native", "viser"] = "auto"
  no_terminations: bool = False
  log_root: str = "logs/rsl_rl"
  vx: float = 0.0
  """Forward-velocity setpoint (m/s)."""
  wz: float = 0.0
  """Yaw-rate setpoint (rad/s)."""
  leg_length: float = 0.0584
  """Virtual leg length / body-height setpoint (m), achievable ~0.0572-0.0654."""
  demo: bool = False
  """Ignore the setpoints and play the scripted demo sequence instead."""


def main() -> None:
  cfg = tyro.cli(DemoConfig, config=mjlab.TYRO_FLAGS)
  task_id = DEMO_TASK_ID if cfg.demo else TASK_ID
  if not cfg.demo:
    configure_play_command(cfg.vx, cfg.wz, cfg.leg_length, task_id=task_id)
  play_cfg = PlayConfig(
      agent=cfg.agent,
      checkpoint_file=cfg.checkpoint_file,
      num_envs=cfg.num_envs,
      device=cfg.device,
      viewer=cfg.viewer,
      no_terminations=cfg.no_terminations,
      log_root=cfg.log_root,
  )
  run_play(task_id, play_cfg)


if __name__ == "__main__":
  main()
