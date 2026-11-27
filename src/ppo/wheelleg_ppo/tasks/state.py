"""Per-step wheel-leg state helpers shared by observations, rewards and events."""

from __future__ import annotations

import torch

from .kinematics import GEOMETRY, LEGS, leg_state, root_attitude


def leg_joint_ids(env) -> tuple[int, ...]:
  """Joint ids of the four hip joints, in ``(A_L, E_L, A_R, E_R)`` order."""
  cache = getattr(env, "_wheelleg_leg_ids", None)
  if cache is None:
    robot = env.scene["robot"]
    names = tuple(name for g in LEGS for name in (g["hipA"], g["hipE"]))
    ids, found = robot.find_joints(list(names), preserve_order=True)
    if tuple(found) != names:
      raise RuntimeError(
          f"leg joint order mismatch: requested={names}, got={tuple(found)}"
      )
    cache = tuple(int(i) for i in ids)
    env._wheelleg_leg_ids = cache
  return cache


def wheel_joint_ids(env) -> tuple[int, ...]:
  cache = getattr(env, "_wheelleg_wheel_ids", None)
  if cache is None:
    robot = env.scene["robot"]
    names = tuple(g["wheel"] for g in LEGS)
    ids, found = robot.find_joints(list(names), preserve_order=True)
    if tuple(found) != names:
      raise RuntimeError(
          f"wheel joint order mismatch: requested={names}, got={tuple(found)}"
      )
    cache = tuple(int(i) for i in ids)
    env._wheelleg_wheel_ids = cache
  return cache


def legs_state(env) -> dict[str, torch.Tensor]:
  """Virtual-leg state of both legs, all ``(N, 2)``.

  Returns ``L0``, ``leg_angle`` (world, = body leg angle + pitch), ``dL0``,
  ``dleg_angle`` and the pitch that was added.
  """
  robot = env.scene["robot"]
  ids = leg_joint_ids(env)
  q = robot.data.joint_pos[:, list(ids)].to(torch.float64)
  dq = robot.data.joint_vel[:, list(ids)].to(torch.float64)
  pitch, _, _, _, _ = root_attitude(
      robot.data.root_link_quat_w.to(torch.float64),
      robot.data.root_link_ang_vel_b.to(torch.float64),
  )
  L0 = []
  angle = []
  dL0 = []
  dangle = []
  for k, geom in enumerate(GEOMETRY):
    l0, ang, dl0, dang = leg_state(geom, q[:, 2 * k], q[:, 2 * k + 1],
                                   dq[:, 2 * k], dq[:, 2 * k + 1])
    L0.append(l0)
    angle.append(ang)
    dL0.append(dl0)
    dangle.append(dang)
  return {
      "L0": torch.stack(L0, dim=-1).float(),
      "leg_angle": (torch.stack(angle, dim=-1) + pitch.unsqueeze(-1)).float(),
      "dL0": torch.stack(dL0, dim=-1).float(),
      "dleg_angle": torch.stack(dangle, dim=-1).float(),
      "pitch": pitch.float(),
  }


def attitude(env) -> dict[str, torch.Tensor]:
  robot = env.scene["robot"]
  pitch, roll, pitch_rate, roll_rate, yaw_rate = root_attitude(
      robot.data.root_link_quat_w.to(torch.float64),
      robot.data.root_link_ang_vel_b.to(torch.float64),
  )
  return {
      "pitch": pitch.float(),
      "roll": roll.float(),
      "pitch_rate": pitch_rate.float(),
      "roll_rate": roll_rate.float(),
      "yaw_rate": yaw_rate.float(),
  }


def lin_vel_robot_frame(env) -> torch.Tensor:
  """Base linear velocity as ``(forward, lateral, up)``.

  The MJCF body frame is x=lateral, y=up, z=backward, so the raw body-frame
  velocity is reordered here to keep the observation meaningful.
  """
  v = env.scene["robot"].data.root_link_lin_vel_b.to(torch.float64)
  return torch.stack([-v[:, 2], v[:, 0], v[:, 1]], dim=-1).float()
