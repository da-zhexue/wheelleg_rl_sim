"""Observation terms for the wheel-leg policy.

The layout reproduces the quantities the classic LQR / PID controller of
``src/lqr`` closes its loops on, plus the roll channel the reference controller
stabilises with a separate PID:

    leg_angle        (2)  world virtual-leg angle per side   [LQR state theta]
    leg_angle_rate   (2)  its rate                           [LQR state dtheta]
    leg_length       (2)  L0 - nominal, m                    [leg-length PID]
    leg_length_rate  (2)  dL0, m/s                           [leg-length PID]
    pitch            (1)  body pitch, nose-up positive       [LQR state]
    pitch_rate       (1)                                     [LQR state]
    roll             (1)  body roll                          [roll PID feedback]
    roll_delta       (1)  roll rate (Δroll / s)              [roll PID derivative]
    yaw_rate         (1)  body yaw rate                      [turn PID feedback]
    base_lin_vel     (3)  body-frame linear velocity as (forward, lateral, up)
                                                            [LQR x/v state]
    joint_pos        (4)  hip joints relative to the default stance
    joint_vel        (6)
    actions          (6)  last raw action
    command          (3)  [2*vx, 1.5*wz, 100*(L0 - nominal)]

Total: 35 values.
"""

from __future__ import annotations

import torch

from mjlab.envs import mdp

from .kinematics import NOMINAL_LEG_LENGTH
from .state import attitude, leg_joint_ids, legs_state, lin_vel_robot_frame


def leg_angle(env) -> torch.Tensor:
  return legs_state(env)["leg_angle"]


def leg_angle_rate(env) -> torch.Tensor:
  return legs_state(env)["dleg_angle"]


def leg_length(env) -> torch.Tensor:
  return legs_state(env)["L0"] - NOMINAL_LEG_LENGTH


def leg_length_rate(env) -> torch.Tensor:
  return legs_state(env)["dL0"]


def pitch(env) -> torch.Tensor:
  return attitude(env)["pitch"].unsqueeze(-1)


def pitch_rate(env) -> torch.Tensor:
  return attitude(env)["pitch_rate"].unsqueeze(-1)


def roll(env) -> torch.Tensor:
  return attitude(env)["roll"].unsqueeze(-1)


def roll_delta(env) -> torch.Tensor:
  """Δroll: roll rate, the derivative term of the reference roll PID."""
  return attitude(env)["roll_rate"].unsqueeze(-1)


def yaw_rate(env) -> torch.Tensor:
  return attitude(env)["yaw_rate"].unsqueeze(-1)


def base_lin_vel(env) -> torch.Tensor:
  return lin_vel_robot_frame(env)


def joint_pos(env) -> torch.Tensor:
  """Hip joints relative to the default stance (wheel angles are unbounded)."""
  robot = env.scene["robot"]
  ids = list(leg_joint_ids(env))
  return robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]


def joint_vel(env) -> torch.Tensor:
  return mdp.joint_vel_rel(env)


def last_action(env) -> torch.Tensor:
  return mdp.last_action(env)


def command(env) -> torch.Tensor:
  """Command, scaled like the rest of the observation."""
  cmd = mdp.generated_commands(env, command_name="command").clone()
  return torch.stack(
      [2.0 * cmd[:, 0], 1.5 * cmd[:, 1], 100.0 * (cmd[:, 2] - NOMINAL_LEG_LENGTH)],
      dim=-1,
  )
