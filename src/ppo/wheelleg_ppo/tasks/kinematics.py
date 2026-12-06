"""Wheel-leg kinematic model (torch) used by the mjlab task.

The leg is the diamond 4-bar of ``urdf/MuJoCo/robot/robot.xml``: two actuated hip
joints A/E, two passive knees B/D and the wheel centre C, all in the sagittal
plane of the body (forward = +y, up = +z).  The constants below were measured
from the compiled MJCF (same numbers as ``src/lqr/controller.py`` derives at
runtime), with the base frame already rotated upright.

The quantities computed here are exactly the ones the classic LQR/PID controller
uses and that the policy observes:

    L0            virtual leg length (hip centre -> wheel centre)
    leg_angle     leg angle from the vertical (+: leg leans forward)
    dL0, dangle   their rates (from the joint velocities)
    theta         world leg angle = leg_angle + pitch (LQR state)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LegGeometry:
  """Planar diamond 4-bar of one side (body frame, forward/up coordinates)."""

  A: tuple[float, float]
  E: tuple[float, float]
  l1: float
  l2: float
  l3: float
  l4: float
  phiA0: float
  phiE0: float
  sA: float
  sE: float
  sW: float
  L0_nominal: float


# Leg order: L = (thigh 1, thigh 2), R = (thigh 4, thigh 3); the second side is
# mirrored, so its "A" hip is thigh_joint_4 (see src/lqr/controller.py).
LEGS: tuple[dict[str, str], ...] = (
    dict(
        name="L",
        hipA="thigh_joint_1",
        hipE="thigh_joint_2",
        calfA="calf_joint_1",
        calfE="calf_joint_2",
        wheel="wheel_joint_1",
        actA="hip_1",
        actE="hip_2",
        actW="wheel_1",
    ),
    dict(
        name="R",
        hipA="thigh_joint_4",
        hipE="thigh_joint_3",
        calfA="calf_joint_4",
        calfE="calf_joint_3",
        wheel="wheel_joint_2",
        actA="hip_4",
        actE="hip_3",
        actW="wheel_2",
    ),
)

GEOMETRY: tuple[LegGeometry, ...] = (
    LegGeometry(
        A=(-0.0395, 0.0365),
        E=(0.039440290, 0.036429861),
        l1=0.072500018,
        l2=0.139999966,
        l3=0.139999966,
        l4=0.072500018,
        phiA0=2.614512216,
        phiE0=0.547072464,
        sA=-1.0,
        sE=-1.0,
        sW=-1.0,
        L0_nominal=0.059056716,
    ),
    LegGeometry(
        A=(-0.0395, 0.0365),
        E=(0.0395, 0.0365),
        l1=0.0725,
        l2=0.14,
        l3=0.14,
        l4=0.0725,
        phiA0=2.444806863,
        phiE0=0.509295832,
        sA=1.0,
        sE=1.0,
        sW=1.0,
        L0_nominal=0.057812776,
    ),
)

NOMINAL_LEG_LENGTH: float = 0.5 * (GEOMETRY[0].L0_nominal + GEOMETRY[1].L0_nominal)
"""Design stance of the asset (all hinge angles zero): 0.058435 m."""

# ---------------------------------------------------------------- leg length --
# Measured with ``src/ppo/tools/check_leg_geometry.py`` (CPU MuJoCo; the analytic
# 4-bar FK of this module matches the compiled MJCF to 0.19 um):
#
#   * the diamond unfolds until both calf links line up with the thighs, which
#     puts the wheel centre 0.208 m below the hips — the earlier (0.052, 0.070)
#     here was the "leg stays vertical and near nominal" band the LQR controller
#     of ``src/lqr`` used, not the mechanism range;
#   * standing base height ~= L0 - 0.0082 m (the wheel just touches the ground).
#
# The training command range is 0.06-0.10 m (the operator's "0.6-1.0" in
# decimetres) with 0.07 m as the default stance, which leaves a 40 mm stroke for
# push-off — that stroke is what makes the jump/parkour task possible at all, so
# do not narrow it back without measuring again.
LEG_LENGTH_RANGE: tuple[float, float] = (0.0548, 0.2079)
"""Whole-mechanism range of the virtual leg length (L0), measured."""

LEG_LENGTH_SAFE_RANGE: tuple[float, float] = (0.0590, 0.1800)
"""Symmetric (leg-vertical) branch with headroom before the 4-bar singularity."""

DEFAULT_LEG_LENGTH: float = 0.070
"""Default / design leg length of the parkour task (was NOMINAL_LEG_LENGTH)."""

LEG_LENGTH_CMD_RANGE: tuple[float, float] = (0.060, 0.100)
"""Leg-length command range used for training ("0.6-1.0" decimetres)."""

LEG_STROKE: float = LEG_LENGTH_CMD_RANGE[1] - LEG_LENGTH_CMD_RANGE[0]
"""Push-off budget of the task: 40 mm of usable leg extension."""

#: Base-origin height with the wheels on the ground, measured per stance.
_BASE_HEIGHT_BY_STANCE: tuple[tuple[float, float], ...] = (
    (0.058434746, 0.0514),
    (0.070, 0.061963),
)

#: Joint angles of the L0 = 0.070 stance, solved with the analytic 4-bar IK and
#: verified in MuJoCo (``<connect>`` closure residual 0.00 um).  The 0.0584
#: stance is the asset's own zero pose.
STANCE_JOINTS_AT_DEFAULT: dict[str, float] = {
    "thigh_joint_1": -0.297149,
    "thigh_joint_2": 0.317141,
    "calf_joint_1": -0.212423,
    "calf_joint_2": 0.220229,
    "thigh_joint_4": 0.467619,
    "thigh_joint_3": -0.280129,
    "calf_joint_4": -0.292669,
    "calf_joint_3": -0.218036,
}

#: Hip angle change per metre of leg length on the symmetric branch, used to
#: size the action scale (0.426 rad for the 0.06 -> 0.10 command range).
HIP_ANGLE_PER_LEG_LENGTH: float = 0.426 / (LEG_LENGTH_CMD_RANGE[1] - LEG_LENGTH_CMD_RANGE[0])


def stance_joint_pos(leg_length: float = DEFAULT_LEG_LENGTH) -> dict[str, float]:
  """Joint angles of the symmetric stance at ``leg_length``.

  Only the two stances that were measured and verified in MuJoCo are supported
  (the asset's own 0.058435 m zero pose and the 0.070 m default); in between the
  pose is linearly interpolated.  Anything else raises: regenerate the constants
  with ``src/ppo/tools/check_leg_geometry.py`` before using a new stance, the
  closed-chain knees are not analytic in ``L0``.
  """
  if math.isclose(leg_length, NOMINAL_LEG_LENGTH, abs_tol=1e-6):
    return {name: 0.0 for name in STANCE_JOINTS_AT_DEFAULT}
  if math.isclose(leg_length, DEFAULT_LEG_LENGTH, abs_tol=1e-6):
    return dict(STANCE_JOINTS_AT_DEFAULT)
  raise ValueError(
      f"no measured stance for L0={leg_length:.6f} m; supported:"
      f" {NOMINAL_LEG_LENGTH:.6f} (asset zero pose) and {DEFAULT_LEG_LENGTH}."
      " Regenerate the constants with src/ppo/tools/check_leg_geometry.py."
  )


def stance_base_height(leg_length: float = DEFAULT_LEG_LENGTH) -> float:
  """Base-origin height (m) of the symmetric stance at ``leg_length``."""
  points = _BASE_HEIGHT_BY_STANCE
  if leg_length <= points[0][0]:
    return points[0][1]
  if leg_length >= points[-1][0]:
    return points[-1][1]
  for (l0, h0), (l1, h1) in zip(points[:-1], points[1:]):
    if l0 <= leg_length <= l1:
      t = (leg_length - l0) / (l1 - l0)
      return h0 + t * (h1 - h0)
  return points[-1][1]


def hip_joint_names() -> tuple[str, ...]:
  return tuple(name for g in LEGS for name in (g["hipA"], g["hipE"]))


def wheel_joint_names() -> tuple[str, ...]:
  return tuple(g["wheel"] for g in LEGS)


def hip_actuator_names() -> tuple[str, ...]:
  return tuple(name for g in LEGS for name in (g["actA"], g["actE"]))


def wheel_actuator_names() -> tuple[str, ...]:
  return tuple(g["actW"] for g in LEGS)


def actuator_names() -> tuple[str, ...]:
  return tuple(name for g in LEGS for name in (g["actA"], g["actE"], g["actW"]))


def leg_fk(
    geom: LegGeometry, q_a: torch.Tensor, q_e: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Forward kinematics: hip angles -> (L0, leg_angle, C). Shapes ``(N,)``."""
  phi1 = geom.phiA0 + geom.sA * q_a
  phi4 = geom.phiE0 + geom.sE * q_e
  a = torch.as_tensor(geom.A, dtype=q_a.dtype, device=q_a.device)
  e = torch.as_tensor(geom.E, dtype=q_a.dtype, device=q_a.device)
  B = a + geom.l1 * torch.stack([torch.cos(phi1), torch.sin(phi1)], dim=-1)
  D = e + geom.l4 * torch.stack([torch.cos(phi4), torch.sin(phi4)], dim=-1)

  d = D - B
  dist = torch.linalg.norm(d, dim=-1, keepdim=True)
  l2, l3 = geom.l2, geom.l3
  dist = torch.clamp(dist, min=abs(l2 - l3) + 1e-6, max=l2 + l3 - 1e-6)
  ex = d / dist
  along = (l2 * l2 - l3 * l3 + dist * dist) / (2.0 * dist)
  height = torch.sqrt(torch.clamp(l2 * l2 - along * along, min=0.0))
  base = B + along * ex
  normal = torch.stack([-ex[..., 1], ex[..., 0]], dim=-1)
  c1 = base + height * normal
  c2 = base - height * normal
  # The assembled mechanism is the lower intersection (below the hips).
  C = torch.where(c1[..., 1:2] < c2[..., 1:2], c1, c2)

  mid = 0.5 * (a + e)
  v = C - mid
  L0 = torch.linalg.norm(v, dim=-1)
  leg_angle = torch.atan2(v[..., 1], v[..., 0]) + math.pi / 2.0
  return L0, leg_angle, C


def leg_state(
    geom: LegGeometry,
    q_a: torch.Tensor,
    q_e: torch.Tensor,
    dq_a: torch.Tensor,
    dq_e: torch.Tensor,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """FK + rates: -> (L0, leg_angle, dL0, dleg_angle).

  The rates are the directional derivative of the FK along the joint-velocity
  direction, so only two extra FK evaluations are needed (per leg) instead of a
  full 2x2 Jacobian.
  """
  L0, angle, _ = leg_fk(geom, q_a, q_e)

  speed = torch.sqrt(dq_a * dq_a + dq_e * dq_e)
  h = eps / torch.clamp(speed, min=1e-3)  # |h * dq| == eps
  L0_p, ang_p, _ = leg_fk(geom, q_a + h * dq_a, q_e + h * dq_e)
  L0_m, ang_m, _ = leg_fk(geom, q_a - h * dq_a, q_e - h * dq_e)
  dL0 = (L0_p - L0_m) / (2.0 * eps)
  dangle = (ang_p - ang_m) / (2.0 * eps)
  return L0, angle, dL0, dangle


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  """Rotate vector(s) ``v`` by quaternion(s) ``q`` (wxyz)."""
  w, x, y, z = q.unbind(-1)
  qv = torch.stack([x, y, z], dim=-1)
  t = 2.0 * torch.cross(qv, v, dim=-1)
  return v + w.unsqueeze(-1) * t + torch.cross(qv, t, dim=-1)


def root_attitude(quat: torch.Tensor, ang_vel_b: torch.Tensor):
  """Pitch / roll and their rates for this (x-lateral, y-forward) robot.

  ``quat`` is the root body orientation (wxyz) and ``ang_vel_b`` the body-frame
  angular velocity.  The body frame of the MJCF is x=lateral, y=up, z=backward,
  so pitch is the elevation of the forward axis and roll the lateral tilt.
  """
  fwd_b = torch.tensor([0.0, 0.0, -1.0], dtype=quat.dtype, device=quat.device)
  fwd_w = quat_rotate(quat, fwd_b.expand_as(quat[..., :3]))
  lat_b = torch.tensor([1.0, 0.0, 0.0], dtype=quat.dtype, device=quat.device)
  lat_w = quat_rotate(quat, lat_b.expand_as(quat[..., :3]))

  pitch = torch.asin(torch.clamp(fwd_w[..., 2], -1.0, 1.0))
  roll = torch.asin(torch.clamp(-lat_w[..., 2], -1.0, 1.0))

  # Rates projected on the body axes: lateral (x) = pitch, back (-z) = roll.
  pitch_rate = ang_vel_b[..., 0]
  roll_rate = -ang_vel_b[..., 2]
  yaw_rate = ang_vel_b[..., 1]
  return pitch, roll, pitch_rate, roll_rate, yaw_rate
