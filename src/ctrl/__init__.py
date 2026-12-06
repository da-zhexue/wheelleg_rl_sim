"""Upper-computer (上位机) control package for the wheel-leg robot.

Add ``<repo>/src`` to ``sys.path`` and import from here::

    import sys
    sys.path.insert(0, "<repo>/src")
    from ctrl import WheelLegController

    with WheelLegController("COM3") as robot:
        robot.stand()
        robot.enable()
        robot.run(duration=10.0)

Xbox 手柄遥操（A 启动 / B 停机 / RT 跳跃 / 左摇杆速度 / 右摇杆腿长）::

    from ctrl import JoystickTeleop

    with WheelLegController("COM3") as robot:
        with JoystickTeleop(robot) as teleop:      # 没检测到手柄会一直重试
            teleop.run()

真机状态 → 仿真状态（镜像/离线复现，纯数据、不碰串口）::

    from ctrl import RealToSim, RealSample

    mapper = RealToSim()
    sample = mapper.update(RealSample(q_hip=..., dq_hip=..., dq_wheel=...,
                                      pitch=..., pitch_rate=..., roll=...,
                                      roll_rate=..., yaw_rate=...))
    qpos, qvel = sample.qpos, sample.qvel     # 直接写进 MuJoCo 的 MjData

Modules
-------
``protocol``      : USB-VCP frame codec, CRC8/CRC16, ``RobotState``/``RobotCommand``
                    (mirror of ``wheelleg_rl/Module/USB_VCP/usb_vcp.h``).
``model``         : numpy 4-bar kinematics + passive-calf reconstruction.
``policy``        : deterministic actor inference from the PPO checkpoint.
``wheelleg_ctrl`` : :class:`WheelLegController`, the class the upper layer calls.
``joystick``      : :class:`XboxJoystick` (pygame) + :class:`JoystickTeleop`.
``real_to_sim``   : :class:`RealToSim`, decoupled real-state → MuJoCo-state mapper
                    (no serial/protocol/mujoco imports).
"""

from __future__ import annotations

from .joystick import (
    AxisMap,
    ButtonMap,
    JoystickState,
    JoystickTeleop,
    JumpProfile,
    PadConfig,
    TeleopStep,
    XboxJoystick,
)
from .model import NOMINAL_LEG_LENGTH
from .policy import ActorPolicy
from .protocol import RobotCommand, RobotState
from .real_to_sim import (
    BASE_POS0,
    BASE_QUAT0,
    JOINT_ORDER_MJCF,
    NQ,
    NV,
    RealSample,
    RealToSim,
    SimSample,
)
from .wheelleg_ctrl import (
    JUMP_PHASES,
    JUMP_PHASE_NAMES,
    PROFILES,
    Command,
    ControlStep,
    DeploymentProfile,
    JumpCfg,
    JumpReference,
    JumpStateMachine,
    WheelLegController,
    profile_for_obs_dim,
)

__all__ = [
    "WheelLegController",
    "RobotState",
    "RobotCommand",
    "ActorPolicy",
    "NOMINAL_LEG_LENGTH",
    "Command",
    "ControlStep",
    "JumpCfg",
    "JumpReference",
    "JumpStateMachine",
    "JUMP_PHASES",
    "JUMP_PHASE_NAMES",
    "DeploymentProfile",
    "PROFILES",
    "profile_for_obs_dim",
    "XboxJoystick",
    "JoystickTeleop",
    "JoystickState",
    "JumpProfile",
    "TeleopStep",
    "AxisMap",
    "ButtonMap",
    "PadConfig",
    "RealToSim",
    "RealSample",
    "SimSample",
    "JOINT_ORDER_MJCF",
    "BASE_POS0",
    "BASE_QUAT0",
    "NQ",
    "NV",
]

__version__ = "0.3.0"
