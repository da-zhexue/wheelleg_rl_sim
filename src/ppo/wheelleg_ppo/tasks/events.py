"""Reset events for the wheel-leg task.

``reset_root_state_uniform`` applies its ``yaw`` offset in the *default body
frame*; for this robot the body frame is rotated 90 deg about x (x=lateral,
y=up, z=backward), so a body-frame "yaw" would roll the robot.  ``reset_base``
below samples the heading about the world z axis instead.
"""

from __future__ import annotations

import torch

from mjlab.envs import mdp
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from .state import invalidate

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def reset_base(
    env,
    env_ids: torch.Tensor | None,
    pose_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Reset the floating base: xy offsets and a world-frame yaw."""
  env_ids = resolve_env_ids(env, env_ids)
  asset = env.scene[asset_cfg.name]
  n = len(env_ids)
  default = asset.data.default_root_state[env_ids].clone()

  def sample(key: str) -> torch.Tensor:
    lo, hi = pose_range[key]
    return torch.empty(n, device=env.device).uniform_(lo, hi)

  x, y, z = sample("x"), sample("y"), sample("z")
  yaw = sample("yaw")
  quat_yaw = quat_from_euler_xyz(
      torch.zeros_like(yaw), torch.zeros_like(yaw), yaw
  )
  quat = quat_mul(quat_yaw, default[:, 3:7])
  pos = default[:, 0:3] + torch.stack([x, y, z], dim=-1) + env.scene.env_origins[env_ids]
  root_state = torch.cat([pos, quat, torch.zeros(n, 6, device=env.device)], dim=-1)
  asset.write_root_state_to_sim(root_state.to(torch.float32), env_ids=env_ids)
  invalidate(env)


def reset_joints(env, env_ids: torch.Tensor | None) -> None:
  """Reset all joints to the design stance."""
  env_ids = resolve_env_ids(env, env_ids)
  asset = env.scene["robot"]
  asset.write_joint_state_to_sim(
      asset.data.default_joint_pos[env_ids].clone(),
      torch.zeros_like(asset.data.default_joint_vel[env_ids]),
      env_ids=env_ids,
  )
  invalidate(env)


def push(env, env_ids: torch.Tensor | None, velocity_range: dict[str, tuple[float, float]]) -> None:
  """Interval disturbance: kick the base velocity (locomotion push)."""
  env_ids = resolve_env_ids(env, env_ids)
  mdp.push_by_setting_velocity(env, env_ids, velocity_range)
