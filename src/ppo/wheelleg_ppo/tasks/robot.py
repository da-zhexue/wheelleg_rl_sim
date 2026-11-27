"""Robot entity configuration for the wheel-leg MJCF."""

from __future__ import annotations

from pathlib import Path

import mujoco

from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from .kinematics import hip_joint_names, wheel_joint_names

XML_PATH: Path = Path(__file__).resolve().parents[1] / "assets" / "wheelleg.xml"

# The base frame of the exported MJCF is rotated 90 deg about x; the robot only
# stands upright with this root orientation (same value as model.qpos0).
BASE_QUAT: tuple[float, float, float, float] = (0.7071067811865476, 0.7071067811865476, 0.0, 0.0)
BASE_HEIGHT: float = 0.0514
"""Design standing height of the base origin (wheels on the ground)."""


def get_wheelleg_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(XML_PATH))


def get_wheelleg_robot_cfg() -> EntityCfg:
  return EntityCfg(
      init_state=EntityCfg.InitialStateCfg(
          pos=(0.0, 0.0, BASE_HEIGHT),
          rot=BASE_QUAT,
          # All hinges start at their XML zero, which is the design stance.
          joint_pos={".*": 0.0},
          joint_vel={".*": 0.0},
      ),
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
