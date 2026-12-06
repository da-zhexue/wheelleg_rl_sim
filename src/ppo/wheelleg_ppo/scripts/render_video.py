"""Render a short demo video of a trained wheel-leg checkpoint (headless / EGL).

    MUJOCO_GL=egl uv run python -m wheelleg_ppo.scripts.render_video \
        --checkpoint logs/wheelleg_ppo/<run>/model_1500.pt --steps 900
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import mjlab
import torch
import tyro

import wheelleg_ppo.tasks  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.wrappers import VideoRecorder
from wheelleg_ppo.tasks import DEMO_TASK_ID, PARKOUR_TASK_ID, TASK_ID
from wheelleg_ppo.tasks.kinematics import DEFAULT_LEG_LENGTH


@dataclass
class VideoConfig:
  checkpoint: str
  steps: int = 900
  device: str = "cuda:0"
  out: str = "videos"
  width: int = 640
  height: int = 480
  distance: float = 0.75
  elevation: float = 28.0
  azimuth: float = 130.0
  demo: bool = True
  """Play the scripted demo sequence (else a fixed setpoint: vx/wz/leg_length)."""
  vx: float = 0.0
  wz: float = 0.0
  leg_length: float = DEFAULT_LEG_LENGTH
  parkour: bool = False
  """Render the complex-terrain task instead of the flat one."""
  jump_period: float = 0.0
  """Trigger a jump every N seconds so the video shows the three-phase pulse."""


def main() -> None:
  cfg = tyro.cli(VideoConfig, config=mjlab.TYRO_FLAGS)

  if cfg.demo:
    task_id = DEMO_TASK_ID
  elif cfg.parkour:
    task_id = PARKOUR_TASK_ID
  else:
    task_id = TASK_ID
  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.viewer.width = cfg.width
  env_cfg.viewer.height = cfg.height
  env_cfg.viewer.distance = cfg.distance
  env_cfg.viewer.elevation = cfg.elevation
  env_cfg.viewer.azimuth = cfg.azimuth
  if not cfg.demo:
    cmd_cfg = env_cfg.commands["command"]
    cmd_cfg.play_sequence = None
    cmd_cfg.fixed_command = (cfg.vx, cfg.wz, cfg.leg_length)
  if cfg.jump_period > 0.0:
    env_cfg.commands["command"].jump_period = cfg.jump_period
  agent_cfg = load_rl_cfg(task_id)

  base_env = ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device, render_mode="rgb_array")
  out_dir = Path(cfg.checkpoint).parent / cfg.out
  env = VideoRecorder(
      base_env,
      video_folder=out_dir,
      step_trigger=lambda step: step == 0,
      video_length=cfg.steps,
      name_prefix="wheelleg",
      disable_logger=False,
  )
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=cfg.device)
  runner.load(
      str(Path(cfg.checkpoint)),
      load_cfg={"actor": True},
      strict=True,
      map_location=cfg.device,
  )
  policy = runner.get_inference_policy(device=cfg.device)

  obs, _ = wrapped.reset()
  for _ in range(cfg.steps):
    with torch.no_grad():
      actions = policy(obs)
    obs, _, _, _ = wrapped.step(actions)
  env.close()
  print(f"video written under {out_dir}")


if __name__ == "__main__":
  main()
