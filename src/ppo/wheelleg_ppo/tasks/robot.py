"""Robot entity configuration for the wheel-leg MJCF."""

from __future__ import annotations

from pathlib import Path

import mujoco

from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils import spec_config as spec_cfg

from .kinematics import (
  DEFAULT_LEG_LENGTH,
  hip_joint_names,
  stance_base_height,
  stance_joint_pos,
  wheel_joint_names,
)

XML_PATH: Path = Path(__file__).resolve().parents[1] / "assets" / "wheelleg.xml"

# The base frame of the exported MJCF is rotated 90 deg about x; the robot only
# stands upright with this root orientation (same value as model.qpos0).
BASE_QUAT: tuple[float, float, float, float] = (0.7071067811865476, 0.7071067811865476, 0.0, 0.0)
BASE_HEIGHT: float = 0.0514
"""Standing height of the asset's own stance (L0 = NOMINAL_LEG_LENGTH)."""

#: The exported MJCF gives every geom the default group 0, which is also the
#: group of the generated terrain.  Terrain raycasts filter with
#: ``include_geom_groups=(0,)`` ("terrain only"), so the robot's own geoms are
#: moved to group 2 here; otherwise every height-scan ray would hit a leg.
_ROBOT_GEOM_GROUP: int = 2


def get_wheelleg_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(XML_PATH))


def base_height_for(leg_length: float = DEFAULT_LEG_LENGTH) -> float:
  """Base-origin height (m) for a given virtual leg length."""
  return stance_base_height(leg_length)


def get_wheelleg_robot_cfg(leg_length: float = DEFAULT_LEG_LENGTH) -> EntityCfg:
  """Entity config of the wheel-leg robot, standing at ``leg_length``.

  Args:
      leg_length: virtual leg length (hip centre to wheel centre) of the initial
          stance.  Only the verified stances are supported, see
          ``kinematics.stance_joint_pos``; the default is the 0.07 m parkour
          stance, ``NOMINAL_LEG_LENGTH`` (0.058435 m) reproduces the old
          training setup (the asset's zero pose).
  """
  return EntityCfg(
      init_state=EntityCfg.InitialStateCfg(
          pos=(0.0, 0.0, base_height_for(leg_length)),
          rot=BASE_QUAT,
          # Joint angles of the symmetric stance at ``leg_length``; the passive
          # knees are part of the closed 4-bar, so they are set to their solved
          # value instead of zero to avoid a constraint jerk on the first step.
          joint_pos=stance_joint_pos(leg_length),
          joint_vel={".*": 0.0},
      ),
      geoms=(spec_cfg.GeomCfg(geom_names_expr=(".*",), group=_ROBOT_GEOM_GROUP),),
      articulation=EntityArticulationInfoCfg(
          # XmlActuatorCfg targets the actuator's *joint* (one motor per joint in
          # the asset XML).
          actuators=tuple(
              XmlActuatorCfg(target_names_expr=(name,))
              for name in hip_joint_names() + wheel_joint_names()
          ),
          # The knee joints are passive and limited=false, so no soft limits are
          # needed there; hip joints get the usual 1.0 factor.
          soft_joint_pos_limit_factor=1.0,
      ),
      spec_fn=get_wheelleg_spec,
  )
