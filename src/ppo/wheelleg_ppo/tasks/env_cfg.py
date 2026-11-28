"""mjlab environment configuration for the wheel-leg robot.

Observation / action / command layout is documented in the module docstrings of
``observations.py``, ``actions.py`` and ``commands.py``.  The control rate is
100 Hz (physics 500 Hz, decimation 5) so the wheel torque and the hip PD run at
the same order of magnitude as the classic LQR controller in ``src/lqr``.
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
from .kinematics import NOMINAL_LEG_LENGTH
from .robot import BASE_HEIGHT, get_wheelleg_robot_cfg

DEFAULT_LEG_LENGTH = NOMINAL_LEG_LENGTH

#: Demo script used by ``play`` (duration_s, (forward velocity, yaw rate, leg length)).
#: With the real joint motors (17 N*m rated, 30 N*m peak, see the asset XML) the
#: 4-bar can hold its whole geometric range (~0.053-0.067 m), so crouch/tall are
#: ~5 mm steps instead of the ~2 mm the previous +/-2 N*m clamp allowed.
PLAY_SEQUENCE: tuple[tuple[float, tuple[float, float, float]], ...] = (
    (3.0, (0.0, 0.0, DEFAULT_LEG_LENGTH)),  # stand (nominal height)
    (3.0, (0.0, 0.0, DEFAULT_LEG_LENGTH - 0.0040)),  # crouch
    (3.0, (0.0, 0.0, DEFAULT_LEG_LENGTH + 0.0055)),  # stand tall
    (3.0, (0.0, 0.0, DEFAULT_LEG_LENGTH)),  # back to nominal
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
) -> ManagerBasedRlEnvCfg:
  """Build the wheel-leg task configuration.

  Args:
      play: evaluation mode: deterministic commands, no noise and no random
          pushes, long episodes, one environment by default.
      num_envs: number of parallel environments.
      dr_scale: domain-randomization amplitude (0 disables).
      demo: play with the scripted ``PLAY_SEQUENCE`` instead of a fixed setpoint
          (used by the ``Mjlab-WheelLeg-Demo`` task for showcase videos).
  """
  noise = (not play) and dr_scale > 0.0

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
      # Already scaled inside the term: [2*vx, 1.5*wz, 100*(L0 - nominal)].
      "command": ObservationTermCfg(func=obs.command),
  }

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
  # Hip PD on the real joint motors (17 N*m rated), wheel torque scaled to 1 N*m
  # per unit action (hub motor limit 3 N*m); a bigger wheel scale made the random
  # initial policy throw the robot over instantly.
  actions: dict[str, ActionTermCfg] = {
      "wheelleg": WheelLegActionCfg(
          entity_name="robot",
          hip_scale=0.35,
          hip_kp=40.0,
          hip_kd=0.3,
          wheel_scale=1.0,
      ),
  }

  # ------------------------------------------------------------------ commands
  if play:
    command_cfg = WheelLegCommandCfg(
        resampling_time_range=(1e9, 1e9),
        rel_standing_envs=0.0,
        debug_vis=False,
        # Play follows the user's setpoint by default; the scripted demo sequence
        # is only used by the separate Mjlab-WheelLeg-Demo task (demo=True).
        fixed_command=None if demo else (0.0, 0.0, DEFAULT_LEG_LENGTH),
        play_sequence=PLAY_SEQUENCE if demo else None,
        ranges=WheelLegCommandCfg.Ranges(
            lin_vel_x=(-0.5, 0.5),
            ang_vel_z=(-0.8, 0.8),
            leg_length=(DEFAULT_LEG_LENGTH - 0.0049, DEFAULT_LEG_LENGTH + 0.0061),
        ),
    )
  else:
    command_cfg = WheelLegCommandCfg(
        resampling_time_range=(4.0, 8.0),
        rel_standing_envs=0.2,
        debug_vis=False,
        ranges=WheelLegCommandCfg.Ranges(
            lin_vel_x=(-0.5, 0.5),
            ang_vel_z=(-0.8, 0.8),
            leg_length=(DEFAULT_LEG_LENGTH - 0.0049, DEFAULT_LEG_LENGTH + 0.0061),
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
          func=rew.track_leg_length, weight=4.0, params={"std": 0.004}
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
          func=term.low_base, params={"minimum_height": 0.03}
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

  scene = SceneCfg(
      num_envs=num_envs if not play else 1,
      env_spacing=1.0,
      extent=2.0,
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": get_wheelleg_robot_cfg()},
      sensors=(body_ground,),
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
