"""Observation terms for the wheel-leg policy.

The layout reproduces the quantities the classic LQR / PID controller of
``src/lqr`` closes its loops on, plus the roll channel the reference controller
stabilises with a separate PID:

    leg_angle        (2)  world virtual-leg angle per side   [LQR state theta]
    leg_angle_rate   (2)  its rate                           [LQR state dtheta]
    leg_length       (2)  L0 - nominal, m                    [leg-length PID]
    leg_length_rate  (2)  dL0                                [leg-length PID]
    pitch            (1)  body pitch, nose-up positive       [LQR state]
    pitch_rate       (1)                                     [LQR state]
    roll             (1)  body roll                          [roll PID feedback]
    roll_delta       (1)  roll rate (Δroll / s)              [roll PID derivative]
    yaw_rate         (1)  body yaw rate                      [turn PID feedback]
    base_lin_vel     (3)  body-frame linear velocity as (forward, lateral, up)
                                                             [LQR x/v state]
    joint_pos        (4)  hip joints relative to the default stance
    joint_vel        (10) all ten joints, in MJCF order
    actions          (6)  last raw action
    command          (3)  [2*vx, 1.5*wz, 100*(L0_ref - nominal)]
    jump_phase       (1)  three-phase jump state machine, phase / 3
    airborne         (2)  per-wheel "off the ground" flag

Total: 42 values.

Every entry is measurable on the real robot, mirroring
``wheelleg_lqr`` (IMU pitch/roll/gyro, four hip encoders through the same
4-bar FK, wheel speeds, the filtered forward speed, and the firmware's
``ground_detection()`` flag).  There is deliberately **no terrain scan and no
height-above-ground term**: the firmware cannot measure them.  See
``docs/obs_jump_contract.md``.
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


def jump_phase(env) -> torch.Tensor:
  """Jump state-machine phase, ``(N, 1)``, scaled to ``[0, 1]``.

  ``0`` idle, ``1/3`` compress, ``2/3`` extend, ``1`` recover.  The reference leg
  length of the active phase is already part of the ``command`` term, so the
  policy sees both "where the pulse is" and "what height to track".
  """
  term = env.command_manager.get_term("command")
  phase = getattr(term, "jump_phase", None)
  if phase is None:  # command term without a jump machine (legacy task)
    return torch.zeros(env.num_envs, 1, device=env.device)
  return (phase.to(torch.float32) / 3.0).unsqueeze(-1)


def airborne(
    env,
    sensor_name: str = "wheel_contact",
    force_threshold: float = 3.0,
) -> torch.Tensor:
  """Per-wheel "is off the ground" flag, ``(N, 2)`` float 0/1.

  Same semantics as the firmware's ``ground_detection()``
  (``wheelleg_lqr/BSP/algorithm/vmc.c:85-108``): a leg whose support force is
  below 3 N counts as airborne.  In simulation the normal force comes from the
  wheel-terrain contact sensor (``netforce``); a wheel with no contact at all is
  airborne regardless of the force value.

  Args:
      env: the environment.
      sensor_name: contact sensor watching the two wheel geoms.
      force_threshold: support-force threshold in newtons (firmware uses 3 N).

  Returns:
      Float tensor ``(N, 2)``, 1.0 = off the ground.
  """
  sensor = env.scene[sensor_name]
  data = sensor.data
  batch = data.distances.shape[0] if getattr(data, "distances", None) is not None else env.num_envs
  force = getattr(data, "force", None)
  found = getattr(data, "found", None)
  if force is None:
    raise RuntimeError(
      f"airborne() needs the 'force' field of contact sensor '{sensor_name}'"
    )
  shape = force.shape
  # [B, N, 3] -> [B, N]; the vertical (world +z) component is the support load.
  normal = force.reshape(shape[0], -1, shape[-1])[..., 2].abs()
  normal = normal.reshape(batch, -1)
  if found is not None:
    touching = found.reshape(batch, -1) > 0
  else:
    touching = normal > 0.0
  out = (~touching) | (normal < force_threshold)
  return out.to(torch.float32)
