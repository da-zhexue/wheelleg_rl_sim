"""mjlab environment configuration for the wheel-leg robot (flat ground).

Observation / action / command layout is documented in the module docstrings of
``observations.py``, ``actions.py`` and ``commands.py``.  The control rate is
100 Hz (physics 500 Hz, decimation 5) so the wheel torque and the hip PD run at
the same order of magnitude as the classic LQR controller in ``src/lqr``.

Leg length
----------
The command is ``[forward velocity, yaw rate, virtual leg length L0]``.  The
leg-length range is the operator's 0.06-0.10 m ("0.6-1.0" in decimetres) with a
0.07 m default stance, which the mechanism reaches easily: the diamond 4-bar
unfolds to L0 = 0.208 m, see ``kinematics.LEG_LENGTH_RANGE`` and
``src/ppo/tools/check_leg_geometry.py``.  ``wheelleg_env_cfg(legacy=True)``
reproduces the previous 0.0584 m / +-5 mm setup for the checkpoint that was
trained with it (``Mjlab-WheelLeg-Legacy``).

Parkour
-------
``env_cfg_parkour.py`` builds on this module and swaps the terrain, sensors and
MDP terms for the complex-terrain task.
"""

from __future__ import annotations

import math
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from . import observations as obs
from . import rewards as rew
from . import terminations as term
from .actions import WheelLegActionCfg
from .commands import WheelLegCommandCfg
from .events import push, reset_base, reset_joints
from .jump import JumpCfg
from .kinematics import DEFAULT_LEG_LENGTH, LEG_LENGTH_CMD_RANGE, NOMINAL_LEG_LENGTH
from .robot import get_wheelleg_robot_cfg

#: Hip PD / action scaling.  ``hip_scale`` must cover the +-0.426 rad the leg
#: needs between L0 = 0.06 and 0.10 m; ``hip_kp`` sets how much torque the PD can
#: push out at a given tracking error, and the push-off ("jump") height scales
#: with it -- 40 N*m/rad only ever produces ~2-3 N*m, 120 reaches the 6 N*m rated
#: torque within a 0.05 rad error (see docs/mjlab_terrain_api.md section 8.2).
#: ``hip_kd`` stays small: it is applied through ``ctrl`` (explicit damping) and
#: must satisfy kd < 2*J/dt (~1 N*m*s/rad here) or the closed-chain legs chatter.
HIP_SCALE: float = 0.55
HIP_KP: float = 120.0
HIP_KD: float = 0.4

#: Legacy (pre-2026-12) action envelope, kept for the old checkpoint only.
LEGACY_HIP_SCALE: float = 0.35
LEGACY_HIP_KP: float = 40.0
LEGACY_HIP_KD: float = 0.3
LEGACY_LEG_LENGTH_CMD_RANGE: tuple[float, float] = (-0.0049, 0.0061)

#: Demo script used by ``play`` (duration_s, (forward velocity, yaw rate, leg length)).
#: Leg-length steps are now ~1/8 of the 40 mm command range instead of the old
#: ~5 mm, which is what the wider range allows.
PLAY_SEQUENCE: tuple[tuple[float, tuple[float, float, float]], ...] = (
    (3.0, (0.0, 0.0, DEFAULT_LEG_LENGTH)),  # stand (default height)
    (3.0, (0.0, 0.0, DEFAULT_LEG_LENGTH - 0.0080)),  # crouch
    (3.0, (0.0, 0.0, DEFAULT_LEG_LENGTH + 0.0200)),  # stand tall
    (3.0, (0.0, 0.0, DEFAULT_LEG_LENGTH)),  # back to default
    (4.0, (0.35, 0.0, DEFAULT_LEG_LENGTH)),  # drive forward
    (3.0, (0.0, 0.0, DEFAULT_LEG_LENGTH)),  # stop
    (3.0, (0.0, 0.6, DEFAULT_LEG_LENGTH)),  # turn left
    (3.0, (0.0, -0.6, DEFAULT_LEG_LENGTH)),  # turn right
    (3.0, (-0.25, 0.0, DEFAULT_LEG_LENGTH)),  # reverse
)


def wheelleg_env_cfg(
    *,
    play: bool = False,
    num_envs: int = 32,
    dr_scale: float = 1.0,
    demo: bool = False,
    legacy: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Build the wheel-leg task configuration (flat ground).

  Args:
      play: evaluation mode: deterministic commands, no noise and no random
          pushes, long episodes, one environment by default.
      num_envs: number of parallel environments.
      dr_scale: domain-randomization amplitude (0 disables).
      demo: play with the scripted ``PLAY_SEQUENCE`` instead of a fixed setpoint
          (used by the ``Mjlab-WheelLeg-Demo`` task for showcase videos).
      legacy: reproduce the pre-2026-12 setup exactly (L0 = 0.058435 m stance,
          0.0572-0.0654 m command range, hip_scale 0.35 / kp 40 / kd 0.3) so the
          checkpoint ``logs/wheelleg_ppo/2026-11-28_04-09-18_dm17e`` still runs.
  """
  noise = (not play) and dr_scale > 0.0
  if legacy:
    default_leg_length = NOMINAL_LEG_LENGTH
    leg_length_range = (
        NOMINAL_LEG_LENGTH + LEGACY_LEG_LENGTH_CMD_RANGE[0],
        NOMINAL_LEG_LENGTH + LEGACY_LEG_LENGTH_CMD_RANGE[1],
    )
    hip_scale, hip_kp, hip_kd = LEGACY_HIP_SCALE, LEGACY_HIP_KP, LEGACY_HIP_KD
    leg_length_std = 0.004
  else:
    default_leg_length = DEFAULT_LEG_LENGTH
    leg_length_range = LEG_LENGTH_CMD_RANGE
    hip_scale, hip_kp, hip_kd = HIP_SCALE, HIP_KP, HIP_KD
    # The command range is 4x wider, the Gaussian kernel has to follow it.
    leg_length_std = 0.008

  # ------------------------------------------------------------------ observations
  # Everything the LQR and the PID loops of src/lqr measure, plus roll / Δroll.
  actor_terms: dict[str, ObservationTermCfg] = {
      "leg_angle": ObservationTermCfg(
          func=obs.leg_angle,
          scale=2.0,
          noise=Unoise(n_min=-0.02, n_max=0.02) if noise else None,
      ),
      "leg_angle_rate": ObservationTermCfg(
          func=obs.leg_angle_rate,
          scale=0.2,
          noise=Unoise(n_min=-0.3, n_max=0.3) if noise else None,
      ),
      "leg_length": ObservationTermCfg(
          func=obs.leg_length,
          scale=100.0,
          noise=Unoise(n_min=-0.001, n_max=0.001) if noise else None,
      ),
      "leg_length_rate": ObservationTermCfg(
          func=obs.leg_length_rate,
          scale=2.0,
          noise=Unoise(n_min=-0.05, n_max=0.05) if noise else None,
      ),
      "pitch": ObservationTermCfg(
          func=obs.pitch,
          scale=2.0,
          noise=Unoise(n_min=-0.02, n_max=0.02) if noise else None,
      ),
      "pitch_rate": ObservationTermCfg(
          func=obs.pitch_rate,
          scale=0.2,
          noise=Unoise(n_min=-0.3, n_max=0.3) if noise else None,
      ),
      "roll": ObservationTermCfg(
          func=obs.roll,
          scale=2.0,
          noise=Unoise(n_min=-0.02, n_max=0.02) if noise else None,
      ),
      "roll_delta": ObservationTermCfg(
          func=obs.roll_delta,
          scale=0.2,
          noise=Unoise(n_min=-0.3, n_max=0.3) if noise else None,
      ),
      "yaw_rate": ObservationTermCfg(
          func=obs.yaw_rate,
          scale=0.5,
          noise=Unoise(n_min=-0.2, n_max=0.2) if noise else None,
      ),
      "base_lin_vel": ObservationTermCfg(
          func=obs.base_lin_vel,
          scale=1.0,
          noise=Unoise(n_min=-0.1, n_max=0.1) if noise else None,
      ),
      "joint_pos": ObservationTermCfg(
          func=obs.joint_pos,
          scale=2.0,
          noise=Unoise(n_min=-0.01, n_max=0.01) if noise else None,
      ),
      "joint_vel": ObservationTermCfg(
          func=obs.joint_vel,
          scale=0.1,
          noise=Unoise(n_min=-0.5, n_max=0.5) if noise else None,
      ),
      "actions": ObservationTermCfg(func=obs.last_action),
      # Already scaled inside the term: [2*vx, 1.5*wz, 100*(L0_command - nominal)].
      "command": ObservationTermCfg(func=obs.command),
  }
  if not legacy:
    # Appended after the 39 base dimensions so the layout stays: 0:39 unchanged,
    # then jump phase and the two "off the ground" flags.  Both are measurable on
    # the robot (firmware ``ground_detection()``), see docs/obs_jump_contract.md.
    actor_terms["jump_phase"] = ObservationTermCfg(func=obs.jump_phase)
    actor_terms["airborne"] = ObservationTermCfg(
        func=obs.airborne, params={"sensor_name": "wheel_contact"}
    )

  observations = {
      "actor": ObservationGroupCfg(
          terms=actor_terms,
          concatenate_terms=True,
          enable_corruption=noise,
      ),
      "critic": ObservationGroupCfg(
          terms={
              **actor_terms,
              # The critic sees the true (unnormalised) leg length as privileged info.
              "leg_length": ObservationTermCfg(func=obs.leg_length, scale=100.0),
          },
          concatenate_terms=True,
          enable_corruption=False,
      ),
  }

  # ------------------------------------------------------------------ actions
  # Hip PD on the real joint motors (17 N*m peak), wheel torque scaled to 1 N*m
  # per unit action (hub motor limit 3 N*m).
  actions: dict[str, ActionTermCfg] = {
      "wheelleg": WheelLegActionCfg(
          entity_name="robot",
          hip_scale=hip_scale,
          hip_kp=hip_kp,
          hip_kd=hip_kd,
          wheel_scale=1.0,
      ),
  }

  # ------------------------------------------------------------------ commands
  if play:
    command_cfg = WheelLegCommandCfg(
        resampling_time_range=(1e9, 1e9),
        rel_standing_envs=0.0,
        debug_vis=False,
        # Play jumps on request only (RT / viser button / --jump), never randomly.
        jump=None if legacy else JumpCfg(),
        jump_prob=0.0,
        # Play follows the user's setpoint by default; the scripted demo sequence
        # is only used by the separate Mjlab-WheelLeg-Demo task (demo=True).
        fixed_command=None if demo else (0.0, 0.0, default_leg_length),
        play_sequence=PLAY_SEQUENCE if demo else None,
        ranges=WheelLegCommandCfg.Ranges(
            lin_vel_x=(-0.5, 0.5),
            ang_vel_z=(-0.8, 0.8),
            leg_length=leg_length_range,
        ),
    )
  else:
    command_cfg = WheelLegCommandCfg(
        resampling_time_range=(4.0, 8.0),
        rel_standing_envs=0.2,
        debug_vis=False,
        # A quarter of the environments is asked to jump after each resample; the
        # state machine publishes the reference and ``track_leg_length`` follows.
        jump=None if legacy else JumpCfg(),
        jump_prob=0.0 if legacy else 0.25,
        ranges=WheelLegCommandCfg.Ranges(
            lin_vel_x=(-0.5, 0.5),
            ang_vel_z=(-0.8, 0.8),
            leg_length=leg_length_range,
        ),
    )
  commands: dict[str, CommandTermCfg] = {"command": command_cfg}

  # ------------------------------------------------------------------ events
  events = {
      "reset_base": EventTermCfg(
          func=reset_base,
          mode="reset",
          params={
              "pose_range": {
                  "x": (-0.05, 0.05),
                  "y": (-0.05, 0.05),
                  "z": (0.0, 0.002),
                  "yaw": (-math.pi, math.pi),
              },
          },
      ),
      "reset_joints": EventTermCfg(func=reset_joints, mode="reset"),
  }
  if not play and dr_scale > 0.0:
    events["push_robot"] = EventTermCfg(
        func=push,
        mode="interval",
        interval_range_s=(2.0, 5.0),
        params={
            "velocity_range": {
                "x": (-0.25, 0.25),
                "y": (-0.15, 0.15),
                "z": (-0.1, 0.1),
                "roll": (-0.3, 0.3),
                "pitch": (-0.3, 0.3),
                "yaw": (-0.4, 0.4),
            },
        },
    )

  # ------------------------------------------------------------------ rewards
  rewards = {
      "track_forward_velocity": RewardTermCfg(
          func=rew.track_forward_velocity, weight=2.0, params={"std": 0.35}
      ),
      "track_yaw_rate": RewardTermCfg(
          func=rew.track_yaw_rate, weight=2.0, params={"std": 0.6}
      ),
      "track_leg_length": RewardTermCfg(
          func=rew.track_leg_length, weight=4.0, params={"std": leg_length_std}
      ),
      # Linear leg-length error: without it the Gaussian is flat once the error
      # exceeds ~2 std and the policy settles at a fixed squat instead of
      # following the height command.
      "leg_length_abs": RewardTermCfg(func=rew.leg_length_abs, weight=-1.5),
      "upright": RewardTermCfg(func=rew.upright, weight=1.0, params={"std": 0.30}),
      "pitch_l2": RewardTermCfg(func=rew.pitch_l2, weight=-4.0),
      "roll_l2": RewardTermCfg(func=rew.roll_l2, weight=-1.5),
      "keep_legs_symmetric": RewardTermCfg(func=rew.keep_legs_symmetric, weight=-0.5),
      "action_rate_l2": RewardTermCfg(func=rew.action_rate_l2, weight=-0.05),
      "joint_torques_l2": RewardTermCfg(func=rew.joint_torques_l2, weight=-5e-4),
      "leg_length_rate_l2": RewardTermCfg(func=rew.leg_length_rate_l2, weight=-0.2),
      "leg_angle_rate_l2": RewardTermCfg(func=rew.leg_angle_rate_l2, weight=-0.02),
      "joint_vel_l2": RewardTermCfg(func=rew.joint_vel_l2, weight=-1e-3),
      "alive": RewardTermCfg(func=rew.alive, weight=0.3),
  }

  # ------------------------------------------------------------------ terminations
  terminations = {
      "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
      "fallen": TerminationTermCfg(
          func=term.fallen,
          params={"limit_pitch": math.radians(45.0), "limit_roll": math.radians(40.0)},
      ),
      "chassis_contact": TerminationTermCfg(
          func=term.chassis_contact, params={"min_force": 2.0}
      ),
      "low_base": TerminationTermCfg(
          func=term.low_base, params={"minimum_height": 0.030}
      ),
      "nan": TerminationTermCfg(func=term.nan),
  }

  # ------------------------------------------------------------------ scene
  # Chassis-ground contact is used as a "you fell over" termination.
  body_ground = ContactSensorCfg(
      name="body_ground_contact",
      primary=ContactMatch(
          mode="geom", pattern=("base_link_collision_0",), entity="robot"
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("force",),
      reduce="netforce",
      num_slots=1,
  )
  # Wheel-ground contact: the "is this wheel off the ground" observation, the
  # same signal the firmware derives from its leg force estimate.
  wheel_contact = ContactSensorCfg(
      name="wheel_contact",
      primary=ContactMatch(
          mode="geom",
          pattern=("wheel_link_1_collision_0", "wheel_link_2_collision_0"),
          entity="robot",
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
      # Air-time tracking also feeds ``flight_bonus`` / ``landing_impact`` in the
      # parkour task; the sensor only tracks it when "found" is requested.
      track_air_time=True,
  )
  sensors: tuple = (body_ground,) if legacy else (body_ground, wheel_contact)

  scene = SceneCfg(
      num_envs=num_envs if not play else 1,
      env_spacing=1.0,
      extent=2.0,
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": get_wheelleg_robot_cfg(default_leg_length)},
      sensors=sensors,
  )

  return ManagerBasedRlEnvCfg(
      scene=scene,
      observations=observations,
      actions=actions,
      commands=commands,
      events=events,
      rewards=rewards,
      terminations=terminations,
      sim=SimulationCfg(
          nconmax=64,
          njmax=256,
          contact_sensor_maxmatch=64,
          mujoco=MujocoCfg(
              timestep=0.002,
              integrator="implicitfast",
              cone="elliptic",
              impratio=10.0,
              # The diamond legs are closed by stiff equality constraints, so give
              # the Newton line search more room than the standard 20 iterations.
              iterations=20,
              ls_iterations=50,
          ),
      ),
      decimation=5,
      episode_length_s=1.0e9 if play else 20.0,
      scale_rewards_by_dt=False,
      viewer=ViewerConfig(
          origin_type=ViewerConfig.OriginType.ASSET_BODY,
          entity_name="robot",
          body_name="base_link",
          distance=0.9,
          elevation=-12.0,
          azimuth=135.0,
      ),
      seed=42,
  )

