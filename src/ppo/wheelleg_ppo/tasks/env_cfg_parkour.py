"""Complex-terrain / extreme-manoeuvre task for the wheel-leg robot.

The flat-ground task (``env_cfg.py``) trains velocity tracking, yaw tracking and
leg-length tracking on a plane.  This task keeps the same robot, action term,
command layout and **42-dim observation** and adds the terrain adaptation skills
the operator asked for:

===========  ====================================================================
技能          地形列（``terrains_cfg.py``）与 MDP 支撑
===========  ====================================================================
上斜坡        ``slope``：5-22 deg 上坡跑道；奖励靠速度跟踪 + ``wheel_slip``
飞坡          ``kicker``：助跑 → 上坡 → 起跳唇口 → 更低落地平台；``flight_bonus``
跳跃          ``ledge``：低平台 → 高台阶（要跳上去）；``push_off_speed``
             外加操作手触发的三阶段跳跃状态机（``jump.py``，参考固件
             ``wheelleg_lqr/APP/chassis_task.c:302-409``）
前进间跳跃     ``gap``：助跑 → 沟槽（0.02-0.30 m）→ 等高平台；``flight_bonus``
高处落地稳定   ``drop``：抬高平台 + ``reset_parkour_base`` 的随机下落高度；
             ``landing_impact``
===========  ====================================================================

**没有地形前瞻观测**：固件测不到高度图/离地高度，所以观测与平地任务完全一致（42 维，
全部是 IMU + 4 个髋编码器 + 轮速 + 轮-地接触可算出的量，见
``docs/obs_jump_contract.md``）。坡/沟/台阶只能靠本体感觉、操作手触发的跳跃状态机和
奖励去适应 —— 这是本任务的能力上限，也是用户明确要求的约束。

Curriculum: 8 难度行（列 = 技能，行 = 难度），按"沿跑道方向走了多远"升级；指令范围
（速度 / 偏航 / 腿长）也按训练步数分阶段放宽。

Play mode uses a small random terrain patch instead of the curriculum grid (see
``docs/mjlab_terrain_api.md`` section 7.5: terrain is built in ``Scene.__init__``,
so play overrides have to happen here, not at runtime).
"""

from __future__ import annotations

from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from . import parkour_mdp as pm
from .env_cfg import wheelleg_env_cfg
from .terrains_cfg import (
  COURSE_LENGTH,
  WHEELLEG_PARKOUR_TERRAINS_CFG,
)

#: Command curriculum stages, keyed on ``env.common_step_counter`` (control steps).
#: The opening stage is deliberately narrow: slopes and gaps only become usable
#: once the policy can hold a leg length and track a slow forward command.
COMMAND_STAGES: list[dict] = [
    {
        "step": 0,
        "lin_vel_x": (0.0, 0.40),
        "ang_vel_z": (-0.30, 0.30),
        "leg_length": (0.065, 0.085),
    },
    {
        "step": 2000 * 24,
        "lin_vel_x": (0.0, 0.60),
        "ang_vel_z": (-0.50, 0.50),
        "leg_length": (0.062, 0.095),
    },
    {
        "step": 6000 * 24,
        "lin_vel_x": (-0.20, 0.80),
        "ang_vel_z": (-0.80, 0.80),
        "leg_length": (0.060, 0.100),
    },
    {
        "step": 12000 * 24,
        "lin_vel_x": (-0.30, 1.00),
        "ang_vel_z": (-1.00, 1.00),
    },
]


def wheelleg_parkour_env_cfg(
    *,
    play: bool = False,
    num_envs: int = 32,
    dr_scale: float = 1.0,
) -> ManagerBasedRlEnvCfg:
  """Build the complex-terrain wheel-leg task.

  Args:
      play: evaluation mode: one environment, deterministic setup, no pushes,
          no curriculum, a small random terrain patch instead of the 8x6 grid.
      num_envs: number of parallel environments (ignored in play: always 1).
      dr_scale: domain-randomization amplitude (0 disables).
  """
  cfg = wheelleg_env_cfg(
      play=play, num_envs=num_envs, dr_scale=dr_scale, legacy=False
  )
  noise = (not play) and dr_scale > 0.0

  # ------------------------------------------------------------------ terrain
  if play:
    generator = replace(
        WHEELLEG_PARKOUR_TERRAINS_CFG,
        curriculum=False,
        num_rows=2,
        num_cols=3,
        border_width=8.0,
    )
    terrain = TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=generator,
        debug_vis=False,
    )
  else:
    terrain = TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=replace(WHEELLEG_PARKOUR_TERRAINS_CFG),
        # Start on the easy rows only; the curriculum promotes from there.
        max_init_terrain_level=2,
        debug_vis=False,
    )

  # ------------------------------------------------------------------ scene
  # Only the terrain changes; the base task already attaches the body-ground and
  # wheel-ground contact sensors (the latter feeds the "airborne" observation).
  cfg.scene = replace(cfg.scene, terrain=terrain, extent=None)

  # ------------------------------------------------------------- observations
  # The observation layout is exactly the base task's 42 dims (39 proprioceptive
  # terms + jump phase + two airborne flags).  There is deliberately no terrain
  # scan and no height-above-ground term: the firmware cannot measure them (see
  # docs/obs_jump_contract.md).  Terrain adaptation therefore relies on
  # proprioception, the operator-triggered jump state machine and the rewards.
  critic_terms = cfg.observations["critic"].terms
  # Privileged (unscaled) leg length for the value function.
  critic_terms["leg_length_unscaled"] = ObservationTermCfg(
      func=pm.leg_length_unscaled
  )

  # ------------------------------------------------------------------ rewards
  # Inherited flat-task terms keep their weights; the ones that would suppress
  # the push-off are relaxed and the parkour terms are added.
  cfg.rewards["leg_length_rate_l2"] = RewardTermCfg(
      func=cfg.rewards["leg_length_rate_l2"].func, weight=-0.05
  )
  cfg.rewards["leg_length_abs"] = RewardTermCfg(
      func=cfg.rewards["leg_length_abs"].func, weight=-1.0
  )
  cfg.rewards["push_off_speed"] = RewardTermCfg(
      func=pm.push_off_speed,
      weight=0.4,
  )
  cfg.rewards["flight_bonus"] = RewardTermCfg(
      func=pm.flight_bonus,
      weight=0.6,
      params={
          "sensor_name": "wheel_contact",
          "command_name": "command",
          "min_vx": 0.15,
          "target_air_time": 0.30,
      },
  )
  cfg.rewards["landing_impact"] = RewardTermCfg(
      func=pm.landing_impact,
      weight=-0.3,
      params={"sensor_name": "wheel_contact", "soft_landing_vz": 0.6},
  )
  cfg.rewards["wheel_slip"] = RewardTermCfg(
      func=pm.wheel_slip,
      weight=-0.2,
      params={"sensor_name": "wheel_contact", "command_name": "command"},
  )

  # ------------------------------------------------------------------ events
  cfg.events["reset_base"] = EventTermCfg(
      func=pm.reset_parkour_base,
      mode="reset",
      params={
          "pose_range": {
              "x": (-0.04, 0.04),
              # The courses run along +y and the robot faces +y at yaw 0, so keep
              # the heading near the course direction instead of (-pi, pi).
              "y": (-0.04, 0.04),
              "z": (0.0, 0.004),
              "yaw": (-0.12, 0.12),
          },
          "drop_prob": 0.0 if play else 0.25,
          "drop_height_range": (0.10, 0.30),
      },
  )

  # -------------------------------------------------------------- terminations
  # ``low_base`` (absolute base height) is meaningless once the ground moves with
  # the difficulty row, and the firmware has no height sensor to replace it with;
  # falling is caught by ``chassis_contact`` (chassis on the ground) and
  # ``fallen`` (pitch/roll) instead.
  cfg.terminations.pop("low_base", None)
  cfg.terminations["out_of_terrain_bounds"] = TerminationTermCfg(
      func=pm.out_of_terrain_bounds,
      time_out=True,
      params={"margin": 0.25},
  )
  cfg.terminations["terrain_traversed"] = TerminationTermCfg(
      func=pm.terrain_traversed,
      time_out=True,
      params={"threshold_fraction": 0.85},
  )

  # ---------------------------------------------------------------- curriculum
  cfg.curriculum = {
      "terrain_levels": CurriculumTermCfg(
          func=pm.terrain_levels_distance,
          params={
              "command_name": "command",
              "promotion_fraction": 0.60,
              "demotion_fraction": 0.20,
              "course_length": COURSE_LENGTH,
          },
      ),
      "commands": CurriculumTermCfg(
          func=pm.command_curriculum,
          params={"command_name": "command", "stages": COMMAND_STAGES},
      ),
  }

  # ------------------------------------------------------------------ physics
  # Terrain contacts during a landing can exceed the flat-ground worst case.
  cfg.sim = replace(
      cfg.sim,
      nconmax=128,
      njmax=512,
      contact_sensor_maxmatch=128,
  )
  cfg.episode_length_s = 1.0e9 if play else 15.0
  cfg.viewer = replace(cfg.viewer, distance=1.6, elevation=-15.0)

  # --------------------------------------------------------------- play fixes
  if play:
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
        func=envs_mdp.randomize_terrain,
        mode="reset",
        params={},
    )
    # The curriculum term is gone; keep the terrain at a mid difficulty.
    if cfg.scene.terrain is not None:
      cfg.scene.terrain.max_init_terrain_level = 1

  return cfg
