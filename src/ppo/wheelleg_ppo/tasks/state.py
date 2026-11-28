"""Per-step wheel-leg state, computed **once** per environment step and cached.

The classic controller reads a handful of quantities every cycle; here the same
quantities are shared by 12 observation terms and 12 reward terms.  Recomputing
the 4-bar FK in every term costs ~70 ms per environment step on GPU (tiny,
latency-bound kernels), which dominates both training throughput and the play
viewer frame rate — so everything is computed once and cached, keyed on the
environment step counter.
"""

from __future__ import annotations

import torch

from .kinematics import GEOMETRY, LEGS, leg_state, root_attitude

_CACHE_ATTR = "_wheelleg_state_cache"


def invalidate(env) -> None:
  """Drop the cached state (call after a reset that moves the robot)."""
  if hasattr(env, _CACHE_ATTR):
    delattr(env, _CACHE_ATTR)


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


def _compute(env) -> dict[str, torch.Tensor]:
  robot = env.scene["robot"]
  ids = list(leg_joint_ids(env))
  q = robot.data.joint_pos[:, ids].to(torch.float64)
  dq = robot.data.joint_vel[:, ids].to(torch.float64)
  quat = robot.data.root_link_quat_w.to(torch.float64)
  ang_b = robot.data.root_link_ang_vel_b.to(torch.float64)
  pitch, roll, pitch_rate, roll_rate, yaw_rate = root_attitude(quat, ang_b)

  L0, angle, dL0, dangle = [], [], [], []
  for k, geom in enumerate(GEOMETRY):
    l0, ang, dl0, dang = leg_state(
        geom, q[:, 2 * k], q[:, 2 * k + 1], dq[:, 2 * k], dq[:, 2 * k + 1]
    )
    L0.append(l0)
    angle.append(ang)
    dL0.append(dl0)
    dangle.append(dang)

  vel_b = robot.data.root_link_lin_vel_b.to(torch.float64)
  return {
      "L0": torch.stack(L0, dim=-1).float(),
      # World leg angle: body leg angle + pitch (the LQR state theta).
      "leg_angle": (torch.stack(angle, dim=-1) + pitch.unsqueeze(-1)).float(),
      "dL0": torch.stack(dL0, dim=-1).float(),
      "dleg_angle": torch.stack(dangle, dim=-1).float(),
      "pitch": pitch.float(),
      "roll": roll.float(),
      "pitch_rate": pitch_rate.float(),
      "roll_rate": roll_rate.float(),
      "yaw_rate": yaw_rate.float(),
      "lin_vel": torch.stack([-vel_b[:, 2], vel_b[:, 0], vel_b[:, 1]], dim=-1).float(),
  }


def _state(env) -> dict[str, torch.Tensor]:
  key = env.common_step_counter
  cache = getattr(env, _CACHE_ATTR, None)
  if cache is not None and cache[0] == key:
    return cache[1]
  state = _compute(env)
  setattr(env, _CACHE_ATTR, (key, state))
  return state


def legs_state(env) -> dict[str, torch.Tensor]:
  """Virtual-leg state of both legs, all ``(N, 2)``, plus the pitch ``(N,)``."""
  st = _state(env)
  return {
      "L0": st["L0"],
      "leg_angle": st["leg_angle"],
      "dL0": st["dL0"],
      "dleg_angle": st["dleg_angle"],
      "pitch": st["pitch"],
  }


def attitude(env) -> dict[str, torch.Tensor]:
  st = _state(env)
  return {
      "pitch": st["pitch"],
      "roll": st["roll"],
      "pitch_rate": st["pitch_rate"],
      "roll_rate": st["roll_rate"],
      "yaw_rate": st["yaw_rate"],
  }


def lin_vel_robot_frame(env) -> torch.Tensor:
  """Base linear velocity as ``(forward, lateral, up)``.

  The MJCF body frame is x=lateral, y=up, z=backward, so the raw body-frame
  velocity is reordered here to keep the observation meaningful.
  """
  return _state(env)["lin_vel"]
