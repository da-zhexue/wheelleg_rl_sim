"""Parkour MDP terms for the wheel-leg robot (``Mjlab-WheelLeg-Parkour``).

**There is no terrain look-ahead observation in this task.**  The user requires
the policy to see only quantities the flight firmware (``wheelleg_lqr``) can
measure, so the raycast height map and the base-to-ground clearance that earlier
revisions had were removed (``docs/obs_jump_contract.md`` §4).  Slopes, gaps and
drop edges are therefore *blind*: the robot has to solve them from proprioception
(leg state, IMU, wheel speed) plus the reward signal.  Ground contact is the one
exteroceptive bit that survives, as the firmware's ``ground_detection()``
(``wheelleg_lqr/BSP/algorithm/vmc.c:85-108``: air time = support force ``FN``
below 3 N) reports it as a per-leg flag; the simulated equivalent lives in
``tasks/observations.py`` and reads the wheel-terrain ``ContactSensor`` with the
same 3 N threshold.

Every quantity here serves one of the five terrain skills; the table below is the
contract between this module and ``env_cfg_parkour.py`` (see
``docs/parkour_design.md`` §2.3 and ``docs/obs_jump_contract.md`` §4 for the
frozen signatures and weights).  All rewards are "per control step" gains: the
env sets ``scale_rewards_by_dt=False``, so a term must *not* multiply by ``dt``
itself (``mjlab/managers/reward_manager.py:122-140``).

+-----------------------+------------------------------------------------+---------+
| skill                 | terms                                          | weight  |
+=======================+================================================+=========+
| contact / air phase   | ``wheel_contact``                              | (obs)   |
| slope climbing        | ``wheel_slip``                                 | -0.2    |
| kicker / jump-off     | ``flight_bonus``, ``landing_impact``           | +0.6/-0.3|
| hop / ledge / gap     | ``push_off_speed``, ``flight_bonus``           | +0.4/+0.6|
| drop landing          | ``landing_impact``                             | -0.3    |
| leg-length tracking   | ``leg_length_unscaled`` (critic)               | (obs)   |
| progress              | ``terrain_traversed``                          | (term)  |
| curriculum            | ``terrain_levels_distance``,``command_curriculum``| (log)|
+-----------------------+------------------------------------------------+---------+

Landing height tracking is covered by ``track_leg_length`` on the flat-task side
(the jump state machine rewrites the leg-length command phase by phase), not by
a clearance term here.

Design notes that are easy to get wrong on this robot
-----------------------------------------------------
* **Leg lengths are big.**  The 4-bar reaches ``L0 = 0.0548 .. 0.2079 m``; the
  task commands ``0.060 .. 0.100 m`` (``kinematics.DEFAULT_LEG_LENGTH = 0.070``)
  so the usable push-off stroke is 40 mm and a hop can leave the ground for
  ~0.15-0.30 s.  Air time is therefore normalised by 0.30 s, not by a walking
  gait's 0.05-0.5 s.
* **The body frame is x=lateral, y=up, z=backward** (the root quaternion is a
  90 deg rotation about x, ``robot.BASE_QUAT``).  Never use
  ``data.projected_gravity_b`` or ``data.heading_w`` here; use
  ``state.attitude()`` for pitch/roll and ``state.lin_vel_robot_frame()`` for
  (forward, lateral, up).
* **Reuse the per-step FK cache.**  ``state.legs_state`` / ``lin_vel_robot_frame``
  cost nothing extra (they share one FK per control step), so no term in this
  module recomputes the 4-bar kinematics.
* **Rebuilding contacts by hand is forbidden.**  Air time, first contact and
  first air all come from ``ContactSensor(track_air_time=True)``
  (``mjlab/sensor/contact_sensor.py:374-394``).
* **``kinematics.leg_state``'s ``dL0`` is m/rad, not m/s** (the deployment code
  keeps that convention on purpose for the ``leg_length_rate`` observation,
  ``src/ctrl/model.py:41-54, 383-399``), so ``push_off_speed`` multiplies it back
  by the leg's joint speed before rewarding it.

Contract deviations (mujoco/mjlab source wins, reported to the Lead)
-------------------------------------------------------------------
1. ``ContactSensorCfg(fields=("force",), track_air_time=True)`` cannot produce
   air time: ``ContactSensor._update_air_time_tracking`` returns early unless
   ``"found"`` is in ``fields`` (``mjlab/sensor/contact_sensor.py:444-446``).
   Every air-time consumer here degrades gracefully (warns once, then falls back
   to a contact-derived estimate) instead of silently returning zero.
2. ``netforce`` + ``num_slots=2`` is legal (``sensor_dim = fields * num_slots``,
   verified against mujoco 4.0.1) but only slot 0 per primary carries data, so
   all per-contact aggregations below reduce over the slot axis.
3. ``TerrainOutput.origin`` sits at the patch *centre* (``parkour_design.md``
   §2.1), so the usable course length along +y is ``patch_length / 2``; the
   curriculum and the traversal check apply that half-length internally.
4. ``terrain_traversed`` / ``out_of_terrain_bounds`` only read ``env_origins``
   and the root position (no sensor), so they survive the "no terrain sensing"
   constraint unchanged (``docs/obs_jump_contract.md`` §4).
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import torch

from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from .kinematics import hip_joint_names, wheel_joint_names
from .state import invalidate, legs_state, lin_vel_robot_frame

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

##
# Constants (parkour_design.md §1, §3, §4).
##

_WHEEL_RADIUS: float = 0.0285
"""Tyre radius, mean of the 28.3 / 28.6 mm left/right values (design §1)."""

_AIR_TIME_REF: float = 0.30
"""Air time that saturates ``flight_bonus`` (s), design §3."""

_FLIGHT_CMD_GATE: float = 0.15
"""Only reward flight when ``|vx_cmd|`` exceeds this (m/s), design §3."""

_LANDING_VZ_THRESHOLD: float = 0.6
"""Touchdown vertical speed that starts the impact penalty (m/s), design §3."""

_PUSH_OFF_DL0_CAP: float = 1.5
"""Cap on the per-leg extension speed that earns ``push_off_speed`` (m/s)."""

_FORCE_EPS: float = 1.0e-3
"""Contact force magnitude (N) below which a wheel counts as airborne."""

_SLIP_CMD_GATE: float = 0.02
"""Command magnitude above which ``wheel_slip`` is active (same as the official
``feet_slip``, ``mjlab/tasks/velocity/mdp/rewards.py:342-345``)."""

_TRAVERSED_MIN_STEP: int = 2
"""Skip the first steps after a reset, whose positions may be stale
(``mjlab/tasks/velocity/mdp/terminations.py:99-101``)."""

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

_WARNED: set[str] = set()


##
# Private helpers.
##


def _warn_once(key: str, message: str) -> None:
  """Emit ``message`` once per ``key`` (keeps the training log readable)."""
  if key in _WARNED:
    return
  _WARNED.add(key)
  warnings.warn(message, RuntimeWarning, stacklevel=3)


def _asset(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> Any:
  """Entity handle; ``SceneEntityCfg.name`` alone is enough here."""
  return env.scene[asset_cfg.name]


def _command(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Command tensor ``[B, 3]`` = ``[lin_vel_x, ang_vel_z, leg_length]``."""
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  return command


def _sensor(env: ManagerBasedRlEnv, sensor_name: str) -> Any:
  """Scene sensor by name (``Scene.__getitem__`` covers entities *and* sensors,
  ``mjlab/scene/scene.py:157-165``)."""
  return env.scene[sensor_name]


def _contact_layout(sensor: Any) -> tuple[int, int]:
  """Return ``(num_primaries, num_slots)`` of a contact sensor.

  ``ContactData`` per-contact fields are laid out primary-major with
  ``num_slots`` rows per primary (``mjlab/sensor/contact_sensor.py:8-19,
  396-418``), so the flat contact axis is ``num_primaries * num_slots``.
  """
  try:
    num_primary = len(sensor.primary_names)  # contact_sensor.py:245-253
  except (AttributeError, TypeError):
    num_primary = 1
  num_slots = max(1, int(getattr(sensor.cfg, "num_slots", 1)))
  return num_primary, num_slots


def _in_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Per-wheel contact flag ``[B, P]``.

  Prefers ``ContactData.found`` (0 = no contact); falls back to the contact force
  magnitude when the sensor was configured without the ``"found"`` field, which
  is what ``parkour_design.md`` §2.4 does today.
  """
  sensor = _sensor(env, sensor_name)
  data = sensor.data
  num_primary, num_slots = _contact_layout(sensor)
  batch = env.num_envs

  found = getattr(data, "found", None)
  if found is not None:
    return found.reshape(batch, num_primary, num_slots).gt(0.0).any(dim=-1)

  force = data.force
  if force is None:
    raise RuntimeError(
      f"Contact sensor '{sensor_name}' must provide 'found' or 'force'."
    )
  magnitude = torch.linalg.vector_norm(
    force.reshape(batch, num_primary, num_slots, 3), dim=-1
  )
  return magnitude.gt(_FORCE_EPS).any(dim=-1)


def _air_time(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor | None:
  """Current air time ``[B]`` (s), or ``None`` if the sensor cannot track it.

  ``ContactSensor.current_air_time`` is accumulated per physics substep and is
  only updated when ``"found"`` is in ``fields``
  (``mjlab/sensor/contact_sensor.py:441-446``).  Returns the *minimum* over the
  primaries, i.e. "both wheels are off the ground".
  """
  sensor = _sensor(env, sensor_name)
  fields = tuple(getattr(sensor.cfg, "fields", ()))
  if getattr(sensor.data, "current_air_time", None) is None or "found" not in fields:
    _warn_once(
      f"air_time:{sensor_name}",
      f"Contact sensor '{sensor_name}' cannot track air time: "
      f"ContactSensorCfg.track_air_time requires 'found' in fields "
      f"(mjlab/sensor/contact_sensor.py:444-446), got fields={fields}. "
      "Falling back to a contact-derived estimate.",
    )
    return None
  return sensor.data.current_air_time.amin(dim=-1)


def _first_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor | None:
  """``[B, P]`` mask of wheels that landed within this step, or ``None``.

  ``compute_first_contact`` needs live air-time tracking; without ``"found"`` it
  silently returns all-``False`` (the contact timers never advance), so the
  caller falls back to the plain contact mask instead.
  """
  sensor = _sensor(env, sensor_name)
  fields = tuple(getattr(sensor.cfg, "fields", ()))
  if not getattr(sensor.cfg, "track_air_time", False) or "found" not in fields:
    return None
  return sensor.compute_first_contact(dt=env.step_dt)  # contact_sensor.py:374-383


def _wheel_joint_ids(env: ManagerBasedRlEnv) -> tuple[int, ...]:
  """Wheel joint ids in ``(left, right)`` order, cached on the env.

  Same pattern as ``state.leg_joint_ids`` (``state.py:26-39``): resolving the
  names with a regex every control step would be pure overhead.
  """
  cached = getattr(env, "_parkour_wheel_ids", None)
  if cached is not None:
    return cached
  robot = env.scene["robot"]
  names = tuple(wheel_joint_names())
  ids, found = robot.find_joints(list(names), preserve_order=True)
  if tuple(found) != names:
    raise RuntimeError(f"wheel joint order mismatch: requested={names}, got={tuple(found)}")
  cached = tuple(int(i) for i in ids)
  env._parkour_wheel_ids = cached
  return cached


def _wheel_omega(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Wheel joint velocities ``[B, 2]`` (rad/s), sign as in the MJCF."""
  robot = env.scene["robot"]
  return robot.data.joint_vel[:, list(_wheel_joint_ids(env))]


def _hip_joint_ids(env: ManagerBasedRlEnv) -> tuple[int, ...]:
  """Hip joint ids in ``(A_L, E_L, A_R, E_R)`` order, cached on the env.

  Same order and caching pattern as ``state.leg_joint_ids`` (``state.py:26-39``),
  so the ``[B, 4]`` hip velocities reshape to ``[B, 2, 2]`` with one ``(A, E)``
  pair per leg.
  """
  cached = getattr(env, "_parkour_hip_ids", None)
  if cached is not None:
    return cached
  robot = env.scene["robot"]
  names = tuple(hip_joint_names())
  ids, found = robot.find_joints(list(names), preserve_order=True)
  if tuple(found) != names:
    raise RuntimeError(f"hip joint order mismatch: requested={names}, got={tuple(found)}")
  cached = tuple(int(i) for i in ids)
  env._parkour_hip_ids = cached
  return cached


def _leg_joint_speed(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Joint-space speed of each leg ``[B, 2]`` in rad/s.

  ``||(dq_A, dq_E)||`` per leg, exactly the ``max(speed, 1e-3)`` factor that
  ``kinematics.leg_state`` divides out (see ``src/ctrl/model.py:383-399``).
  """
  robot = env.scene["robot"]
  hip_vel = robot.data.joint_vel[:, list(_hip_joint_ids(env))]
  return torch.linalg.vector_norm(hip_vel.reshape(env.num_envs, 2, 2), dim=-1)


def _as_ids(env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
  """Normalise ``env_ids`` to a concrete index tensor."""
  if env_ids is None:
    return torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  if isinstance(env_ids, slice):
    return torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
  return env_ids.to(device=env.device, dtype=torch.long)


##
# Observations.
##


def wheel_contact(
  env: ManagerBasedRlEnv, sensor_name: str = "wheel_contact"
) -> torch.Tensor:
  """Per-wheel ground contact flag, ``(N, 2)`` as 0.0/1.0.

  Built from ``ContactData.found`` when available, else from the net contact
  force magnitude (the current sensor config only requests ``"force"``).  Order
  follows ``ContactSensor.primary_names`` (the two wheel geoms); every consumer
  in this module is symmetric in the two wheels.

  Args:
    env: The environment.
    sensor_name: Name of the ``ContactSensor`` watching the two wheel geoms.

  Returns:
    Float tensor of shape ``(N, 2)``.
  """
  return _in_contact(env, sensor_name).to(torch.float32)


def leg_length_unscaled(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Virtual leg length ``L0`` per leg, ``(N, 2)`` in metres (privileged).

  Raw ``state.legs_state()["L0"]`` without the deployment offset that
  ``observations.leg_length`` applies (``L0 - NOMINAL_LEG_LENGTH``); meant for
  the critic so the actor keeps the layout ``src/ctrl`` depends on.

  Args:
    env: The environment.

  Returns:
    Tensor of shape ``(N, 2)``.
  """
  return legs_state(env)["L0"]


##
# Rewards.
##


def flight_bonus(
  env: ManagerBasedRlEnv,
  sensor_name: str = "wheel_contact",
  command_name: str = "command",
  min_vx: float = _FLIGHT_CMD_GATE,
  target_air_time: float = _AIR_TIME_REF,
) -> torch.Tensor:
  """Reward time spent airborne while actually travelling, ``(N,)``.

  ``min(air_time, target_air_time) / target_air_time`` while both wheels are off
  the ground and the forward command exceeds ``min_vx`` (the gate stops the
  policy from farming the term by hopping in place).  Air time comes from the
  contact sensor's ``current_air_time``
  (``mjlab/sensor/contact_sensor.py:441-485``).

  If the sensor cannot track air time (``"found"`` missing from ``fields``), the
  term degrades to a flat per-step credit ``step_dt / target_air_time`` so that
  the integral over a flight is still proportional to its duration.

  Args:
    env: The environment.
    sensor_name: Contact sensor on the two wheels.
    command_name: Command term holding ``[vx, wz, L0]``.
    min_vx: Forward command (m/s) below which flight earns nothing.
    target_air_time: Air time (s) that saturates the reward.

  Returns:
    Tensor of shape ``(N,)``, weight +0.6.
  """
  command = _command(env, command_name)
  airborne = ~_in_contact(env, sensor_name).any(dim=-1)
  gate = command[:, 0].abs().gt(min_vx)

  air_time = _air_time(env, sensor_name)
  if air_time is None:
    reward = torch.full_like(command[:, 0], env.step_dt / target_air_time)
  else:
    reward = torch.clamp(air_time, max=target_air_time) / target_air_time
  return reward * (airborne & gate).to(reward.dtype)


def landing_impact(
  env: ManagerBasedRlEnv,
  sensor_name: str = "wheel_contact",
  soft_landing_vz: float = _LANDING_VZ_THRESHOLD,
) -> torch.Tensor:
  """Penalise hard touchdowns, ``(N,)`` in m/s above ``soft_landing_vz``.

  ``max(|vz| - soft_landing_vz, 0)`` on the step the wheels touch down.
  Vertical speed is preferred over the contact force: the force spike is one
  solver substep wide and its magnitude (tens to hundreds of N against a 32 N
  static load) would need a separate, unstable weight, while ``|vz|`` is exactly
  the quantity the contract's weight (-0.3) is scaled for.  The term fires on
  ``first_contact`` when air-time tracking is live, and otherwise on any
  in-contact step, which is equivalent for a real touchdown (the vertical speed
  is gone one step later).

  Args:
    env: The environment.
    sensor_name: Contact sensor on the two wheels.
    soft_landing_vz: Touchdown vertical speed (m/s) that starts the penalty.

  Returns:
    Tensor of shape ``(N,)``, weight -0.3.
  """
  asset = _asset(env)
  vertical_speed = asset.data.root_link_lin_vel_w[:, 2].abs()
  excess = torch.clamp(vertical_speed - soft_landing_vz, min=0.0)

  first_contact = _first_contact(env, sensor_name)
  if first_contact is None:
    touched_down = _in_contact(env, sensor_name).any(dim=-1)
  else:
    touched_down = first_contact.any(dim=-1)
  return excess * touched_down.to(excess.dtype)


def wheel_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str = "wheel_contact",
  command_name: str = "command",
) -> torch.Tensor:
  """Penalise wheel spin that does not translate into motion, ``(N,)``.

  ``max(|r * mean(omega)| - |v_forward|, 0)`` while in contact.  The *mean* of
  the two wheel surface speeds equals the forward speed of a differential drive
  for any yaw rate, so turning does not leak into the penalty; the absolute
  values make the term independent of the wheel-axis sign convention (the MJCF
  axis is -y, which is easy to get backwards).  Active only when a command asks
  for motion, mirroring the official ``feet_slip`` gate
  (``mjlab/tasks/velocity/mdp/rewards.py:340-351``).

  Args:
    env: The environment.
    sensor_name: Contact sensor on the two wheels.
    command_name: Command term holding ``[vx, wz, L0]``.

  Returns:
    Tensor of shape ``(N,)``, weight -0.2.
  """
  command = _command(env, command_name)
  active = (command[:, 0].abs() > _SLIP_CMD_GATE) | (command[:, 1].abs() > 5.0 * _SLIP_CMD_GATE)

  wheel_surface = _WHEEL_RADIUS * _wheel_omega(env).mean(dim=-1)
  forward_speed = lin_vel_robot_frame(env)[:, 0]
  slip = torch.clamp(wheel_surface.abs() - forward_speed.abs(), min=0.0)

  in_contact = _in_contact(env, sensor_name).any(dim=-1)
  return slip * (in_contact & active).to(slip.dtype)


def push_off_speed(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Reward fast leg extension, ``(N,)`` in m/s (capped at 1.5 per leg).

  Sum of the positive *true* leg extension rate over both legs.  This is the
  energy source of every jump: a 40 mm stroke only lifts the robot if it is used
  quickly, and a "jump height" reward is flat until the policy has learned to
  extend fast, so this term is what actually makes hopping learnable.

  Units: ``state.legs_state()["dL0"]`` is **not** a time derivative, it is the
  directional derivative along the unit joint-velocity direction, i.e. m/rad
  (``kinematics.leg_state`` divides by ``2 * eps`` while perturbing by ``h * dq``
  with ``h = eps / max(||dq||, 1e-3)``).  The deployment code reproduces that
  convention on purpose for the ``leg_length_rate`` / ``leg_angle_rate``
  observations (``src/ctrl/model.py:41-54, 383-399``), so ``kinematics`` is left
  untouched and this training-only reward multiplies the factor back in:
  ``dL0 [m/rad] * ||(dq_A, dq_E)|| [rad/s] = dL0/dt [m/s]``.  With the 40 mm
  stroke spent in ~0.1 s the extension rate is ~0.4 m/s, so the 1.5 m/s cap only
  clips a chattering policy.

  Args:
    env: The environment.

  Returns:
    Tensor of shape ``(N,)``, weight +0.4.
  """
  direction_rate = legs_state(env)["dL0"]  # (N, 2), m/rad along the dq direction.
  extension_speed = direction_rate * _leg_joint_speed(env)  # (N, 2), m/s.
  return torch.clamp(extension_speed, min=0.0, max=_PUSH_OFF_DL0_CAP).sum(dim=-1)


##
# Terminations.
##


def out_of_terrain_bounds(env: ManagerBasedRlEnv, margin: float = 0.25) -> torch.Tensor:
  """Terminate when the robot leaves the generated terrain footprint, ``(N,)``.

  Copied from ``mjlab/tasks/velocity/mdp/terminations.py:32-68``: it is a no-op
  for ``terrain_type != "generator"`` (and for a generator without terrain
  origins), which makes it safe to attach to any task.  Intended as
  ``time_out=True``.

  Args:
    env: The environment.
    margin: Shrink of the allowed footprint on each side (m).

  Returns:
    Bool tensor of shape ``(N,)``.
  """
  no_hit = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

  terrain = env.scene.terrain
  if terrain is None or terrain.cfg.terrain_type != "generator":
    return no_hit

  generator = terrain.cfg.terrain_generator
  if generator is None or terrain.terrain_origins is None:
    return no_hit

  asset = _asset(env)
  root_xy = asset.data.root_link_pos_w[:, :2]

  # Rows of the generated grid span x, columns span y
  # (mjlab/tasks/velocity/mdp/terminations.py:60-66).
  num_rows, num_cols = terrain.terrain_origins.shape[:2]
  half_x = 0.5 * (num_rows * generator.size[0]) + generator.border_width
  half_y = 0.5 * (num_cols * generator.size[1]) + generator.border_width
  limit_x = max(0.0, half_x - margin)
  limit_y = max(0.0, half_y - margin)

  return (root_xy[:, 0].abs() > limit_x) | (root_xy[:, 1].abs() > limit_y)


def terrain_traversed(
  env: ManagerBasedRlEnv, threshold_fraction: float = 0.85
) -> torch.Tensor:
  """Terminate when the far edge of the course is reached, ``(N,)`` bool.

  The robot spawns at the patch centre (``parkour_design.md`` §2.1), so the run
  left along +y is half the patch length: the trigger is
  ``y - env_origin_y >= 0.85 * 0.5 * patch_length``.  Note that ``env_origins``
  is the spawn point of the *current* patch and moves when the terrain
  curriculum promotes the env.  Intended as ``time_out=True`` (success, and
  therefore bootstrapped instead of penalised).

  Args:
    env: The environment.
    threshold_fraction: Fraction of the remaining runway that counts as done.

  Returns:
    Bool tensor of shape ``(N,)``.
  """
  no_hit = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

  terrain = env.scene.terrain
  if terrain is None or terrain.cfg.terrain_type != "generator":
    return no_hit
  generator = terrain.cfg.terrain_generator
  if generator is None or terrain.terrain_origins is None:
    return no_hit

  asset = _asset(env)
  progress = asset.data.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]
  runway = 0.5 * generator.size[1]
  reached = progress >= threshold_fraction * runway
  # Ignore the first steps after a reset, whose position may be stale
  # (mjlab/tasks/velocity/mdp/terminations.py:99-101).
  return reached & (env.episode_length_buf > _TRAVERSED_MIN_STEP)


##
# Events.
##


def reset_parkour_base(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  pose_range: dict[str, tuple[float, float]],
  drop_prob: float = 0.0,
  drop_height_range: tuple[float, float] = (0.10, 0.30),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Reset the floating base, optionally from a drop height, ``None``.

  Same conventions as ``tasks.events.reset_base``: the sampled ``yaw`` is applied
  about the **world** z axis (the body frame is rotated 90 deg about x, so a
  body-frame Euler yaw would roll the robot), positions are offset by
  ``env.scene.env_origins`` and the root velocity is zeroed.  On top of that,
  each env raised by a random height with probability ``drop_prob`` to give the
  "fall from a platform and stay stable" skill its initial condition.

  Args:
    env: The environment.
    env_ids: Environments to reset (``None`` means all).
    pose_range: Ranges for ``x``, ``y``, ``z`` and ``yaw``; missing keys are 0.
    drop_prob: Probability that an env is spawned above the terrain.
    drop_height_range: Extra spawn height range (m) for those envs.
    asset_cfg: Robot entity.

  Returns:
    ``None`` (writes simulation state).
  """
  ids = _as_ids(env, resolve_env_ids(env, env_ids))
  asset = _asset(env, asset_cfg)
  num = len(ids)

  default = asset.data.default_root_state[ids].clone()

  def sample(key: str) -> torch.Tensor:
    low, high = pose_range.get(key, (0.0, 0.0))
    return torch.empty(num, device=env.device).uniform_(low, high)

  drop = torch.zeros(num, device=env.device)
  if drop_prob > 0.0:
    low, high = drop_height_range
    raised = torch.rand(num, device=env.device) < drop_prob
    drop = torch.where(raised, torch.empty(num, device=env.device).uniform_(low, high), drop)

  position = default[:, 0:3] + torch.stack(
    [sample("x"), sample("y"), sample("z") + drop], dim=-1
  )
  position = position + env.scene.env_origins[ids]

  yaw = sample("yaw")
  quat_yaw = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
  quat = quat_mul(quat_yaw, default[:, 3:7])  # world-frame yaw (tasks/events.py:41-44)

  root_state = torch.cat([position, quat, torch.zeros(num, 6, device=env.device)], dim=-1)
  asset.write_root_state_to_sim(root_state.to(torch.float32), env_ids=ids)
  # The FK cache is keyed on common_step_counter, which a reset does not bump
  # (state.py:92-99), so it must be dropped explicitly.
  invalidate(env)


##
# Curriculum.
##


def terrain_levels_distance(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str = "command",
  promotion_fraction: float = 0.6,
  demotion_fraction: float = 0.2,
  course_length: float = 2.4,
) -> dict[str, torch.Tensor]:
  """Promote/demote the sub-terrain level by distance travelled along +y.

  An env is promoted when it covers ``promotion_fraction`` of the usable runway
  and demoted when it covers less than ``demotion_fraction`` of it.  The runway
  is half of ``course_length`` because the spawn point sits at the patch centre
  (``parkour_design.md`` §2.1/§2.2, ``terrains_cfg.COURSE_LENGTH = size[1]``).
  Unlike the official ``terrain_levels_vel`` this does not need
  ``UniformVelocityCommand.episode_start_pos_w``/``commanded_displacement_w``
  (``mjlab/tasks/velocity/mdp/curriculums.py:45-59``), which ``WheelLegCommand``
  does not provide.

  Args:
    env: The environment.
    env_ids: Environments whose levels are updated.
    command_name: Unused; kept so the stage dict in the task config matches the
        other curriculum terms (the label is still resolvable).
    promotion_fraction: Fraction of the runway needed to level up.
    demotion_fraction: Fraction of the runway below which the level drops.
    course_length: Patch length along +y (m), i.e. ``size[1]``.

  Returns:
    Logged scalars ``{"mean", "max", "distance"}``.
  """
  del command_name  # Progress is measured from the spawn point, not the command.
  ids = _as_ids(env, env_ids)
  empty = {"mean": torch.zeros((), device=env.device),
           "max": torch.zeros((), device=env.device),
           "distance": torch.zeros((), device=env.device)}
  if len(ids) == 0:
    return empty

  terrain = env.scene.terrain
  if terrain is None or terrain.terrain_origins is None:
    return empty
  generator = terrain.cfg.terrain_generator
  if generator is None:
    return empty

  asset = _asset(env)
  # The terrain origins are the spawn points of the current patches, so this is
  # the distance covered since the robot appeared on the patch.
  distance = asset.data.root_link_pos_w[ids, 1] - env.scene.env_origins[ids, 1]
  runway = 0.5 * course_length

  move_up = distance >= promotion_fraction * runway
  move_down = distance < demotion_fraction * runway
  move_down &= ~move_up

  # On the very first reset the robot has not walked anywhere yet, so promoting
  # would ignore max_init_terrain_level (mjlab/tasks/velocity/mdp/curriculums.py:72-78).
  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)

  terrain.update_env_origins(ids, move_up, move_down)  # terrain_entity.py:216-233

  levels = terrain.terrain_levels.float()
  return {
    "mean": levels.mean(),
    "max": levels.max(),
    "distance": distance.mean(),
  }


def command_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str = "command",
  stages: list[dict[str, Any]] | None = None,
) -> dict[str, torch.Tensor]:
  """Widen the command ranges in stages, ``(N,)``-free log dict.

  Mutates the resolved command term config in place, exactly like the official
  ``commands_vel`` (``mjlab/tasks/velocity/mdp/curriculums.py:106-131``): a stage
  applies once ``env.common_step_counter`` reaches its ``step`` and only the keys
  it names are touched (``lin_vel_x``, ``ang_vel_z``, ``leg_length``).  The
  change takes effect on the next command resample, which happens on reset or
  when the command timer expires.

  Args:
    env: The environment.
    env_ids: Unused (the schedule is global, not per env).
    command_name: Command term to widen.
    stages: ``[{"step": int, "lin_vel_x": (lo, hi), ...}, ...]``; ``None`` is a
        no-op that only reports the current ranges.

  Returns:
    Current ranges as tensors, logged under ``Curriculum/commands/<key>``.
  """
  del env_ids  # The schedule is per training run, not per environment.

  term = env.command_manager.get_term(command_name)
  ranges = term.cfg.ranges  # mjlab/managers/command_manager.py:294
  for stage in stages or ():
    if env.common_step_counter < int(stage.get("step", 0)):
      continue
    for key in ("lin_vel_x", "ang_vel_z", "leg_length"):
      value = stage.get(key)
      if value is not None:
        setattr(ranges, key, tuple(value))

  return {
    "lin_vel_x_min": torch.tensor(ranges.lin_vel_x[0], device=env.device),
    "lin_vel_x_max": torch.tensor(ranges.lin_vel_x[1], device=env.device),
    "ang_vel_z_max": torch.tensor(ranges.ang_vel_z[1], device=env.device),
    "leg_length_min": torch.tensor(ranges.leg_length[0], device=env.device),
    "leg_length_max": torch.tensor(ranges.leg_length[1], device=env.device),
  }
