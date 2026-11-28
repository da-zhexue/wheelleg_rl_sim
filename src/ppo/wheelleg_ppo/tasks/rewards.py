"""Reward terms for the wheel-leg velocity/leg-length task.

Every term is written for this robot's command layout
``[forward velocity, yaw rate, virtual leg length]`` and body frame
(x=lateral, y=up, z=backward).
"""

from __future__ import annotations

import torch

from mjlab.envs import mdp

from .kinematics import NOMINAL_LEG_LENGTH
from .state import attitude, legs_state, lin_vel_robot_frame

COMMAND_NAME = "command"


def track_forward_velocity(env, std: float = 0.35) -> torch.Tensor:
  """Gaussian reward for the commanded forward velocity (lateral/vertical = 0)."""
  cmd_vx = env.command_manager.get_command(COMMAND_NAME)[:, 0]
  vel = lin_vel_robot_frame(env)
  err = torch.square(vel[:, 0] - cmd_vx) + torch.square(vel[:, 1]) + torch.square(vel[:, 2])
  return torch.exp(-err / std**2)


def track_yaw_rate(env, std: float = 0.5) -> torch.Tensor:
  """Gaussian reward for the commanded yaw rate (roll/pitch rates = 0)."""
  cmd_wz = env.command_manager.get_command(COMMAND_NAME)[:, 1]
  att = attitude(env)
  err = (
      torch.square(att["yaw_rate"] - cmd_wz)
      + torch.square(att["pitch_rate"])
      + torch.square(att["roll_rate"])
  )
  return torch.exp(-err / std**2)


def track_leg_length(env, std: float = 0.006) -> torch.Tensor:
  """Gaussian reward for the commanded virtual leg length (mean of both legs)."""
  cmd = env.command_manager.get_command(COMMAND_NAME)[:, 2]
  L0 = legs_state(env)["L0"].mean(dim=-1)
  return torch.exp(-torch.square(L0 - cmd) / std**2)


def leg_length_abs(env) -> torch.Tensor:
  """Linear leg-length error (keeps a gradient outside the Gaussian's kernel)."""
  cmd = env.command_manager.get_command(COMMAND_NAME)[:, 2]
  L0 = legs_state(env)["L0"].mean(dim=-1)
  return torch.abs(L0 - cmd) * 100.0  # per cm of error


def upright(env, std: float = 0.12) -> torch.Tensor:
  """Reward for staying upright (small pitch and roll)."""
  att = attitude(env)
  err = torch.square(att["pitch"]) + torch.square(att["roll"])
  return torch.exp(-err / std**2)


def roll_l2(env) -> torch.Tensor:
  """Penalise body roll (the reference controller runs a separate roll PID)."""
  return torch.square(attitude(env)["roll"])


def pitch_l2(env) -> torch.Tensor:
  """Penalise body pitch.

  The Gaussian ``upright`` term is flat far from vertical, so this quadratic
  term keeps pulling the policy back to the upright posture (without it the
  policy settles in a leaned "wheelie" equilibrium that still tracks velocity).
  """
  return torch.square(attitude(env)["pitch"])


def leg_length_rate_l2(env) -> torch.Tensor:
  """Penalise fast leg-length changes (the leg PID should stay calm)."""
  return torch.sum(torch.square(legs_state(env)["dL0"]), dim=-1)


def leg_angle_rate_l2(env) -> torch.Tensor:
  """Penalise fast leg-angle changes."""
  return torch.sum(torch.square(legs_state(env)["dleg_angle"]), dim=-1)


def joint_vel_l2(env) -> torch.Tensor:
  return mdp.joint_vel_l2(env)


def joint_torques_l2(env) -> torch.Tensor:
  return mdp.joint_torques_l2(env)


def action_rate_l2(env) -> torch.Tensor:
  return mdp.action_rate_l2(env)


def alive(env) -> torch.Tensor:
  return mdp.is_alive(env)


def keep_legs_symmetric(env) -> torch.Tensor:
  """Penalise a left/right leg-length or leg-angle mismatch (anti-split)."""
  st = legs_state(env)
  return torch.square(st["L0"][:, 0] - st["L0"][:, 1]) * 1e4 + torch.square(
      st["leg_angle"][:, 0] - st["leg_angle"][:, 1]
  )


def nominal_leg_length(env) -> torch.Tensor:
  return torch.full((env.num_envs,), NOMINAL_LEG_LENGTH, device=env.device)
