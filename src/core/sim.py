"""MuJoCo 仿真里用 Xbox 手柄遥控训练好的 PPO 策略。

作用
----
不用真机就能验证“策略 + 观测组装 + 动作映射 + 手柄手感”这一整条链路：

    Xbox 手柄 ──► Command(vx, wz, L0) ──► 39/42 维观测 ──► PPO ──► 6 维动作
                                                                  │
                                                       髋位置 PD + 轮力矩
                                                                  │
                                                          MuJoCo (100 Hz 控制)

被控对象是 ``src/ppo/wheelleg_ppo/assets/wheelleg.xml`` 这一份 MJCF（训练用的同一份模型），
动作与观测的语义和 ``src/ctrl`` 里真机那条链**完全共用**：

* 观测：直接调 ``ctrl.wheelleg_ctrl.build_observation()``（39 或 42 维，随 checkpoint
  的部署档位；含 4 个被动小腿的重建）；
* 动作：``q_target = 0.35*a[:4]``、``tau_wheel = 1.0*a[4:]``、髋 PD ``kp=40, kd=0.3``、
  力矩限幅 ±17 / ±3 N·m，与 ``wheelleg_ppo/tasks/actions.py`` 一致；
* 髋 PD 以 1 kHz 重算（``SimConfig.pd_hz``）、策略 100 Hz —— 与真机固件同构（策略发目标、
  底层 1 kHz 追目标）。训练里是 100 Hz 算一次 PD，但 ``kd < 2*J/dt`` 在这台机器人上
  （armature 1e-4）只允许 ~1 kHz 的 PD 频率，100 Hz 的显式阻尼在 CPU MuJoCo 上会自激；
* 手柄：直接复用 ``ctrl.joystick.JoystickTeleop``（A 启动 / B 停机 / RT 跳跃 / 掉线停机），
  所以仿真里练出来的手感跟真机一致。

与训练环境的差异（有意为之，都写在 ``SimConfig`` 的注释里）：训练用 mjlab/mujoco_warp，
这里用 CPU 版 MuJoCo；但 MJCF、积分器设置（``implicitfast``/``elliptic``/``impratio=10``）、
控制周期（2 ms × 5 = 100 Hz）都照抄，所以行为非常接近。

用法
----
::

    python -m core.sim                      # 有显示时开窗口 + 手柄；插上手柄后按 A 启动
    python -m core.sim --headless --duration 10        # 无窗口跑 10 s，打印指标
    python -m core.sim --headless --script             # 不用手柄，跑脚本化指令序列
    python -m core.sim --record out/              # 另外把每帧存成 PNG（需要 OpenGL）

真机那条链见 ``python -m core.teleop_real --port COM3``。
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ctrl.joystick import JoystickTeleop, JumpProfile, PadConfig, XboxJoystick
from ctrl.policy import ACTION_DIM, ActorPolicy
from ctrl.protocol import (
    STATUS_ARMED,
    STATUS_CALIBRATED,
    STATUS_RX_ALIVE,
    STATUS_USB_READY,
    RobotState,
)
from ctrl.wheelleg_ctrl import (
    PROFILE_LEGACY,
    REASON_DISABLED,
    REASON_OK,
    Command,
    ControlStep,
    DeploymentProfile,
    build_observation,
    profile_for_obs_dim,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]

#: 训练用的 MJCF（含 6 个 motor 执行器），与真机固件、观测、动作同一份模型。
DEFAULT_XML = REPO_ROOT / "src" / "ppo" / "wheelleg_ppo" / "assets" / "wheelleg.xml"

#: 发布版的最终 checkpoint（同目录的 ``best.pt`` 是损坏导出，不要用）。
DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / "src"
    / "ppo"
    / "logs"
    / "wheelleg_ppo"
    / "2026-11-28_04-09-18_dm17e"
    / "model_2997.pt"
)

#: 4 个髋关节，PPO 动作序（= 观测里的 joint_pos 序）。
HIP_JOINTS_PPO: tuple[str, ...] = (
    "thigh_joint_1",  # hip_1，实机右腿 A 髋
    "thigh_joint_2",  # hip_2，实机右腿 E 髋
    "thigh_joint_4",  # hip_4，实机左腿 A 髋
    "thigh_joint_3",  # hip_3，实机左腿 E 髋
)
WHEEL_JOINTS_PPO: tuple[str, ...] = ("wheel_joint_1", "wheel_joint_2")

#: MJCF 里执行器的顺序是 [hip_1, hip_2, hip_3, hip_4, wheel_1, wheel_2]，
#: 而 PPO 动作序是 [hip_1, hip_2, hip_4, hip_3, wheel_1, wheel_2]：
#: ``ACTUATOR_FOR_ACTION[ppo_idx] = actuator_idx``。
ACTUATOR_FOR_ACTION: tuple[int, ...] = (0, 1, 3, 2, 4, 5)


# =============================================================================
# 配置
# =============================================================================
@dataclass(frozen=True)
class SimConfig:
    """仿真环境的物理与执行器参数（默认值与训练配置一致）。"""

    xml: Path = DEFAULT_XML

    timestep: float = 0.002
    """物理步长 [s]（``wheelleg_ppo/tasks/env_cfg.py`` 的 ``MujocoCfg.timestep``）。"""

    decimation: int = 5
    """每个控制周期跑几步物理：2 ms × 5 = 100 Hz 控制（``env_cfg.py`` 的 ``decimation``）。"""

    hip_kp: float = 40.0
    hip_kd: float = 0.3
    hip_scale: float = 0.35

    pd_hz: float = 1000.0
    """髋关节 PD 的重算频率 [Hz]，0 = 每个物理步都算。

    默认 1 kHz，与真机固件一致（策略 100 Hz 下发目标，底层 1 kHz 追目标）。训练时
    （mujoco_warp）是 100 Hz 算一次 PD，但在 CPU MuJoCo 上 100 Hz 的显式阻尼不稳
    （``kd < 2*J/dt``，髋关节 armature 只有 1e-4 时上界约 0.08，而 kd=0.3），
    1 kHz 既稳又符合实际上车结构。
    """
    wheel_scale: float = 1.0
    hip_torque_limit: float = 17.0
    wheel_torque_limit: float = 3.0

    fall_pitch: float = 0.7853981633974483
    """|pitch| 超过它判定摔倒 [rad]（训练的 termination：``limit_pitch``）。"""
    fall_roll: float = 0.6981317007977318
    """|roll| 超过它判定摔倒 [rad]（训练：``limit_roll``）。"""
    min_base_height: float = 0.03
    """base 高度低于它判定摔倒 [m]（训练：``low_base``）。"""

    true_body_velocity: bool = True
    """True：观测里的 ``base_lin_vel`` 用仿真真值（与训练一致，表现最好）。
    False：只喂 ``[v_forward, 0, 0]``，即真机能提供的信息量（用来看 sim2real 差距）。"""

    reset_on_fall: bool = True
    """摔倒后自动复位（手柄遥控时方便）；False 则停在那里等下一次 A。"""

    friction: tuple[float, ...] | None = None
    """地面滑动摩擦，``None`` = MuJoCo 默认（1, 0.005, 0.0001）。"""


# =============================================================================
# 仿真本体
# =============================================================================
class WheelLegSim:
    """MuJoCo 侧的被控对象：加载 MJCF、执行 6 维动作、给出观测要用的状态。

    Args:
        config: :class:`SimConfig`。

    Example:
        >>> sim = WheelLegSim()
        >>> sim.control_tick(np.zeros(6, dtype=np.float32))   # 零动作：髋保持、轮零力矩
        >>> sim.base_height > 0.0
        True
    """

    def __init__(self, config: SimConfig = SimConfig()) -> None:
        self.config = config
        import mujoco  # 只在仿真入口导入，库侧（src/ctrl）不依赖 mujoco

        self.mujoco = mujoco
        self.model = self._build_model(mujoco, config)
        self.data = mujoco.MjData(self.model)

        # 关节/执行器索引：一次建好，控制环里只做 numpy 索引
        jname = {mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i): i
                 for i in range(self.model.njnt)}
        self._hip_qadr = np.array([self.model.jnt_qposadr[jname[n]] for n in HIP_JOINTS_PPO])
        self._hip_dadr = np.array([self.model.jnt_dofadr[jname[n]] for n in HIP_JOINTS_PPO])
        self._wheel_qadr = np.array([self.model.jnt_qposadr[jname[n]] for n in WHEEL_JOINTS_PPO])
        self._wheel_dadr = np.array([self.model.jnt_dofadr[jname[n]] for n in WHEEL_JOINTS_PPO])
        self._act = [self.model.actuator(f"hip_{i + 1}").id for i in range(4)]
        self._act += [self.model.actuator("wheel_1").id, self.model.actuator("wheel_2").id]

        self._prev_action: np.ndarray = np.zeros(ACTION_DIM, dtype=np.float32)
        self._last_tau: np.ndarray = np.zeros(ACTION_DIM, dtype=np.float32)
        self._hip_target: np.ndarray = np.zeros(4, dtype=np.float64)
        self._wheel_tau: np.ndarray = np.zeros(2, dtype=np.float64)
        self._pd_active = False
        self._tick = 0
        self.fallen = False
        self.reset()

    # -- 建模型 --------------------------------------------------------------
    @staticmethod
    def _build_model(mujoco, config: SimConfig):
        """加载 MJCF、补一块地面、把积分器设置成训练用的那一套。

        ``wheelleg.xml`` 通过 ``<include>`` 引用 ``urdf/MuJoCo/robot/robot.xml``，其中
        的 STL 是相对路径；``MjSpec`` 解析 include 后这些路径会变成相对**进程 CWD** 的
        形式，直接从别的目录启动就会找不到网格。这里在编译前把它们改写成绝对路径
        （找得到才改，找不到就原样留着，让 MuJoCo 自己报错）。
        """
        spec = mujoco.MjSpec.from_file(str(config.xml))
        for mesh in spec.meshes:
            path = mesh.file
            if path and not Path(path).is_absolute() and Path(path).is_file():
                mesh.file = str(Path(path).resolve())

        # 训练场景里是一块无限大的平面（terrain_type=plane），MJCF 本身没有地面
        floor = spec.worldbody.add_geom()
        floor.name = "floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [0.0, 0.0, 0.05]
        floor.rgba = [0.30, 0.34, 0.40, 1.0]
        if config.friction is not None:
            floor.friction = list(config.friction)

        option = spec.option
        option.timestep = config.timestep
        option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        option.impratio = 10.0
        option.iterations = 20
        option.ls_iterations = 50
        option.disableflags = 0
        return spec.compile()

    # -- 复位 ----------------------------------------------------------------
    def reset(self, *, xy: tuple[float, float] = (0.0, 0.0), yaw: float = 0.0) -> None:
        """回到训练初始位姿（qpos0），清空速度、动作历史与积分器状态。

        ``_tick``（会话时间）不复位：摔倒自动复位后日志的时间轴仍然单调。
        """
        mujoco = self.mujoco
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[0:2] = xy
        if yaw:
            half = 0.5 * yaw
            q = self.model.qpos0[3:7].copy()
            # 绕世界 z 预乘一个偏航：q = qz * q0
            qz = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
            self.data.qpos[3:7] = _quat_mul(qz, q)
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        if self.model.na:
            self.data.act[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._prev_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._last_tau = np.zeros(ACTION_DIM, dtype=np.float32)
        self._hip_target = np.zeros(4, dtype=np.float64)
        self._wheel_tau = np.zeros(2, dtype=np.float64)
        self._pd_active = False
        self.fallen = False

    # -- 状态 ----------------------------------------------------------------
    @property
    def hip_pos(self) -> np.ndarray:
        """4 个髋角 [rad]，PPO 序。"""
        return np.asarray(self.data.qpos[self._hip_qadr], dtype=np.float64)

    @property
    def hip_vel(self) -> np.ndarray:
        """4 个髋角速度 [rad/s]，PPO 序。"""
        return np.asarray(self.data.qvel[self._hip_dadr], dtype=np.float64)

    @property
    def wheel_vel(self) -> np.ndarray:
        """2 个轮关节速度 [rad/s]（sim 关节语义：wheel_joint_1 正 = 前进）。"""
        return np.asarray(self.data.qvel[self._wheel_dadr], dtype=np.float64)

    @property
    def base_height(self) -> float:
        """base 原点的高度 [m]。"""
        return float(self.data.qpos[2])

    @property
    def base_pos(self) -> np.ndarray:
        return np.asarray(self.data.qpos[0:3], dtype=np.float64)

    @property
    def base_quat(self) -> np.ndarray:
        """根四元数，wxyz。"""
        return np.asarray(self.data.qpos[3:7], dtype=np.float64)

    def attitude(self) -> tuple[float, float, float, float, float]:
        """(pitch, roll, pitch_rate, roll_rate, yaw_rate)，全部按**仿真/训练约定**。

        与 ``wheelleg_ppo/tasks/state.py::root_attitude`` 同一套定义：机体系
        x=横向(右)、y=上、z=向后；pitch 抬头为正、roll 右倾为正、yaw 左转为正。
        """
        mujoco = self.mujoco
        quat = self.base_quat
        # 机体系坐标轴在世界的方向：x = 横向，-z = 前进
        fwd = np.zeros(3)
        lat = np.zeros(3)
        mujoco.mju_rotVecQuat(fwd, np.array([0.0, 0.0, -1.0]), quat)
        mujoco.mju_rotVecQuat(lat, np.array([1.0, 0.0, 0.0]), quat)
        pitch = math.asin(max(-1.0, min(1.0, fwd[2])))
        roll = math.asin(max(-1.0, min(1.0, -lat[2])))
        omega = self.body_angular_velocity()  # 机体系
        return pitch, roll, float(omega[0]), float(-omega[2]), float(omega[1])

    def body_velocity(self) -> np.ndarray:
        """机体系线速度 [vx, vy, vz] = [横向, 上, 向后] m/s（MJCF 机体系）。

        ``qvel[0:3]`` 是世界系线速度，这里用四元数共轭转到机体系。
        """
        mujoco = self.mujoco
        vel = np.zeros(3)
        mujoco.mju_rotVecQuat(
            vel,
            np.asarray(self.data.qvel[0:3], dtype=np.float64),
            _conj(self.base_quat),
        )
        return vel

    def body_angular_velocity(self) -> np.ndarray:
        """机体系角速度 [rad/s]（MJCF 机体系）。

        MuJoCo 的自由关节 ``qvel[3:6]`` **已经是机体系角速度**（实测 mujoco 4.0.1：
        ``R(q) @ qvel[3:6]`` 等于 ``mj_objectVelocity`` 给的世界系角速度），所以这里
        不能再转一次；只有 ``qvel[0:3]``（线速度）是世界系、需要转到机体系。
        """
        return np.asarray(self.data.qvel[3:6], dtype=np.float64).copy()

    def robot_state(self) -> RobotState:
        """把仿真状态包成固件同款的 ``RobotState``（直接喂 ``build_observation``）。"""
        pitch, roll, pitch_rate, roll_rate, yaw_rate = self.attitude()
        vel_b = self.body_velocity()
        # 训练/真机的 v_body = [前进, 横向]：前进 = -vel_b[2]（机体系 z 向后）
        v_body = np.array(
            [-vel_b[2], vel_b[0] if self.config.true_body_velocity else 0.0],
            dtype=np.float64,
        )
        status = STATUS_USB_READY | STATUS_RX_ALIVE | STATUS_CALIBRATED | STATUS_ARMED
        return RobotState(
            tick_ms=self._tick * int(self.config.timestep * self.config.decimation * 1e3),
            seq=self._tick,
            cmd_seq=self._tick,
            status=status,
            error=0,
            q_hip=self.hip_pos.astype(np.float32),
            dq_hip=self.hip_vel.astype(np.float32),
            dq_wheel=self.wheel_vel.astype(np.float32),
            tau_hip=self._last_tau[:4].astype(np.float32),
            tau_wheel=self._last_tau[4:].astype(np.float32),
            pitch=float(pitch),
            roll=float(roll),
            pitch_rate=float(pitch_rate),
            roll_rate=float(roll_rate),
            yaw_rate=float(yaw_rate),
            acc_b=np.zeros(3, dtype=np.float32),
            v_body=v_body.astype(np.float32),
            kp_hip=self.config.hip_kp,
            kd_hip=self.config.hip_kd,
        )

    def observation(
        self,
        prev_action: np.ndarray,
        command: Command,
        profile: DeploymentProfile = PROFILE_LEGACY,
    ) -> np.ndarray:
        """与真机同一个 ``build_observation``；维数取决于部署档位（39 legacy / 42 current）。

        :class:`SimConfig` 的默认动作尺度/增益本来就是 legacy 那一套（0.35、40/0.3），
        所以这里也默认 legacy；``SimRobotAdapter`` 会按实际策略的观测维数传档位。
        """
        return build_observation(
            self.robot_state(), prev_action, command, profile=profile
        )

    # -- 动作与推进 ----------------------------------------------------------
    def apply_action(self, action: np.ndarray) -> np.ndarray:
        """记录 6 维 PPO 动作给出的目标（髋目标角 + 轮力矩），返回瞬时力矩。

        注意：这里**只设置目标**，真正的髋 PD 在 :meth:`advance` 里按 ``pd_hz`` 反复
        计算（默认每个物理步 1 kHz，与固件一致）。只在 100 Hz 算一次 PD 在数值上不
        稳：训练代码自己也写了 ``kd < 2*J/dt``，髋关节 armature 只有 1e-4，100 Hz
        时上界约 0.08，而 kd = 0.3。
        """
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(ACTION_DIM), -1.0, 1.0)
        self._pd_active = True
        # 训练时 default_joint_pos = 0，所以目标角就是 hip_scale * a
        self._hip_target = self.config.hip_scale * a[:4]
        self._wheel_tau = np.clip(
            self.config.wheel_scale * a[4:6],
            -self.config.wheel_torque_limit,
            self.config.wheel_torque_limit,
        )
        tau = self._hip_torque()
        for ppo_idx, actuator_idx in enumerate(ACTUATOR_FOR_ACTION):
            self.data.ctrl[actuator_idx] = (
                tau[ppo_idx] if ppo_idx < 4 else self._wheel_tau[ppo_idx - 4]
            )
        self._last_tau = np.concatenate([tau, self._wheel_tau]).astype(np.float32)
        return self._last_tau.copy()

    def _hip_torque(self) -> np.ndarray:
        """按当前关节状态算髋 PD 力矩（限幅后）[N·m]，PPO 序。"""
        tau = (
            self.config.hip_kp * (self._hip_target - self.hip_pos)
            - self.config.hip_kd * self.hip_vel
        )
        return np.clip(tau, -self.config.hip_torque_limit, self.config.hip_torque_limit)

    def _pd_stride(self) -> int:
        """每几个物理步重算一次髋 PD：``pd_hz`` <= 0 或高于物理频率时每步都算。"""
        hz = self.config.pd_hz
        if hz <= 0.0:
            return 1
        physics_hz = 1.0 / self.config.timestep
        return max(1, int(round(physics_hz / hz)))

    def advance(self) -> None:
        """推进一个控制周期（``decimation`` 步物理，髋 PD 按 ``pd_hz`` 重算）。

        未使能（``zero_torque_tick``）时不做 PD，六个执行器都是 0 力矩——和真机
        ``enable=0`` 完全一致（机器人会塌下来）。
        """
        stride = self._pd_stride()
        for substep in range(self.config.decimation):
            if self._pd_active and substep % stride == 0:
                tau = self._hip_torque()
                for ppo_idx in range(4):
                    self.data.ctrl[ACTUATOR_FOR_ACTION[ppo_idx]] = tau[ppo_idx]
                self._last_tau[:4] = tau
            self.mujoco.mj_step(self.model, self.data)
        self._tick += 1
        if not self._check_valid():
            self.fallen = True

    def _check_valid(self) -> bool:
        if not np.all(np.isfinite(self.data.qpos)):
            return False
        pitch, roll, _, _, _ = self.attitude()
        if abs(pitch) > self.config.fall_pitch or abs(roll) > self.config.fall_roll:
            return False
        return self.base_height >= self.config.min_base_height

    def control_tick(self, action: np.ndarray) -> np.ndarray:
        """一个完整控制周期：下发动作 → 推进物理。返回实际力矩。"""
        self._prev_action = np.asarray(
            np.clip(np.asarray(action, dtype=np.float32).reshape(ACTION_DIM), -1.0, 1.0),
            dtype=np.float32,
        )
        tau = self.apply_action(action)
        self.advance()
        return tau

    def zero_torque_tick(self) -> None:
        """零力矩周期（停机/未使能时用）：清除力矩指令（含髋 PD）并推进物理。"""
        self._pd_active = False
        self._hip_target = np.zeros(4, dtype=np.float64)
        self._wheel_tau = np.zeros(2, dtype=np.float64)
        self._last_tau = np.zeros(ACTION_DIM, dtype=np.float32)
        self.data.ctrl[:] = 0.0
        self._prev_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self.advance()

    @property
    def prev_action(self) -> np.ndarray:
        """上一拍的动作（观测里的 ``actions`` 项）。"""
        return self._prev_action

    @property
    def last_torques(self) -> np.ndarray:
        """最近一次真正下发的 6 个力矩 [N·m]（PPO 序）。"""
        return self._last_tau

    # -- 指标 ----------------------------------------------------------------
    def metrics(self) -> dict:
        """给日志用的一组量。"""
        vel_b = self.body_velocity()
        pitch, roll, _, _, yaw_rate = self.attitude()
        return {
            "t": self._tick * self.config.timestep * self.config.decimation,
            "base_z": self.base_height,
            "v_forward": float(-vel_b[2]),
            "v_lateral": float(vel_b[0]),
            "v_up": float(vel_b[1]),
            "pitch": pitch,
            "roll": roll,
            "yaw_rate": yaw_rate,
            "hip_pos": self.hip_pos.copy(),
            "wheel_vel": self.wheel_vel.copy(),
            "tau_hip_max": float(np.abs(self._last_tau[:4]).max()),
            "tau_wheel_max": float(np.abs(self._last_tau[4:]).max()),
            "ncon": int(self.data.ncon),
            "fallen": self.fallen,
        }


def _conj(quat: np.ndarray) -> np.ndarray:
    """四元数共轭（wxyz）：把世界系向量旋到机体系时用。"""
    return np.array([quat[0], -quat[1], -quat[2], -quat[3]])


def build_model(config: SimConfig = SimConfig()):
    """按 :class:`SimConfig` 建一个 MuJoCo 模型（MJCF + 地面 + 训练用的求解器设置）。

    单独暴露出来是为了让 ``core.teleop_real`` 的“镜像窗口”复用同一份模型，避免两处
    各建一份、参数不一致。

    Args:
        config: 仿真配置（只用到 ``xml`` / ``timestep`` / ``friction``）。

    Returns:
        ``mujoco.MjModel``。
    """
    import mujoco

    return WheelLegSim._build_model(mujoco, config)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """四元数乘法（wxyz 在前），``a * b``。"""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


# =============================================================================
# 适配器：让 JoystickTeleop（原本对着 WheelLegController）也能驱动仿真
# =============================================================================
class SimRobotAdapter:
    """把 :class:`WheelLegSim` + 策略包装成 ``WheelLegController`` 的接口子集。

    这样 ``ctrl.joystick.JoystickTeleop`` **原封不动**就能遥控仿真：A/B/RT 边沿、
    跳跃脉冲、摇杆死区、掉线保护、``enable`` 语义全都与真机同一份代码。
    """

    def __init__(
        self,
        sim: WheelLegSim,
        policy: ActorPolicy,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        self.sim = sim
        self.policy = policy
        # 观测维数 / 动作尺度 / 腿长命令范围都跟着 checkpoint 走（与真机同一套档位）
        self.profile = profile_for_obs_dim(policy.obs_dim)
        self._log = logger or logging.getLogger(f"{__name__}.SimRobotAdapter")
        self.enabled = False
        self._command = Command()
        self._state: RobotState | None = None
        self.steps = 0
        self.falls = 0
        self.last_step: ControlStep | None = None

    # -- WheelLegController 的子集 -------------------------------------------
    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False
        # 停机 = 零力矩（和真机 enable=0 的行为一致：髋关节没有阻尼，机器人会塌下来）
        self.sim.zero_torque_tick()

    def stand(self) -> None:
        self.set_command(vx=0.0, wz=0.0, leg_length=self.profile.default_leg_length)

    def set_command(self, vx=None, wz=None, leg_length=None) -> None:
        current = self._command
        self._command = Command(
            vx=current.vx if vx is None else float(vx),
            wz=current.wz if wz is None else float(wz),
            leg_length=current.leg_length if leg_length is None else float(leg_length),
        ).clamped(self.profile.leg_length_range)

    @property
    def command(self) -> Command:
        return self._command

    def step(self) -> ControlStep:
        self.steps += 1
        if not self.enabled:
            # 未使能 = 真机断电：机器人本来就该趴着，不计数也不自动复位
            self.sim.zero_torque_tick()
            self.sim.fallen = False
            state = self.sim.robot_state()
            self._state = state
            step = ControlStep(
                t=time.monotonic(),
                state=state,
                obs=np.zeros(self.profile.obs_dim, dtype=np.float32),
                action=np.zeros(ACTION_DIM, dtype=np.float32),
                q_target=np.zeros(4, dtype=np.float32),
                tau_wheel=np.zeros(2, dtype=np.float32),
                sent=False,
                reason=REASON_DISABLED,
            )
            self.last_step = step
            return step

        obs = self.sim.observation(
            self.sim.prev_action, self._command, self.profile
        )
        action = np.asarray(self.policy(obs), dtype=np.float32).reshape(ACTION_DIM)
        self.sim.control_tick(action)
        state = self.sim.robot_state()
        self._state = state

        self._handle_fall()

        step = ControlStep(
            t=time.monotonic(),
            state=state,
            obs=obs,
            action=action,
            q_target=(self.sim.config.hip_scale * action[:4]).astype(np.float32),
            tau_wheel=(self.sim.config.wheel_scale * action[4:]).astype(np.float32),
            sent=True,
            reason=REASON_OK,
        )
        self.last_step = step
        return step

    def _handle_fall(self) -> None:
        """摔倒计数：``reset_on_fall`` 时复位（保持使能），否则停机。"""
        if not self.sim.fallen:
            return
        self.falls += 1
        self._log.warning("摔倒（第 %d 次）：base_z=%.3f", self.falls, self.sim.base_height)
        if self.sim.config.reset_on_fall:
            self.sim.reset()
        else:
            self.enabled = False

    @property
    def state(self) -> RobotState | None:
        return self._state


# =============================================================================
# 主循环：手柄 → 策略 → 仿真（可选窗口/录像）
# =============================================================================
class SimLoop:
    """把策略 + 手柄 + 窗口粘起来的 100 Hz 循环。"""

    def __init__(
        self,
        sim: WheelLegSim,
        teleop: JoystickTeleop,
        *,
        viewer=None,
        realtime: bool = True,
        report_every: float = 1.0,
        logger: logging.Logger | None = None,
    ) -> None:
        self.sim = sim
        self.teleop = teleop
        self.viewer = viewer
        self.realtime = realtime
        self.report_every = report_every
        self._log = logger or logging.getLogger(f"{__name__}.SimLoop")
        self._dt = sim.config.timestep * sim.config.decimation
        self._next_report = report_every
        self.samples: list[dict] = []

    def step(self) -> None:
        self.teleop.step()
        if self.viewer is not None:
            self.viewer.sync()
        m = self.sim.metrics()
        self.samples.append(m)
        if m["t"] >= self._next_report:
            self._next_report += self.report_every
            self._log.info(
                "t=%5.1fs  z=%.3fm  v_fwd=%+.2f  pitch=%+.3f  roll=%+.3f  "
                "|tau|hip=%.1fNm  wheel=%.1fNm  %s",
                m["t"], m["base_z"], m["v_forward"], m["pitch"], m["roll"],
                m["tau_hip_max"], m["tau_wheel_max"],
                "FALLEN" if m["fallen"] else "",
            )

    def run(self, duration: float | None = None) -> None:
        """跑 ``duration`` 秒（``None`` = 直到窗口关闭 / Ctrl-C）。"""
        started = time.perf_counter()
        next_tick = started
        try:
            while True:
                if duration is not None and time.perf_counter() - started >= duration:
                    break
                if self.viewer is not None and not self.viewer.is_running():
                    break
                self.step()
                if self.realtime:
                    next_tick += self._dt
                    remaining = next_tick - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)
                    else:
                        next_tick = time.perf_counter()
        except KeyboardInterrupt:
            self._log.info("仿真被用户中断")
        finally:
            self.teleop.close()
            if self.viewer is not None:
                self.viewer.close()


# =============================================================================
# 脚本化指令序列（没有手柄时验证整条链路 / CI 用）
# =============================================================================
#: ``(时长 s, (vx, wz, L0 相对标称的增量 m))``，与训练里的 PLAY_SEQUENCE 同构。
SCRIPT_SEQUENCE: tuple[tuple[float, tuple[float, float, float]], ...] = (
    (2.0, (0.0, 0.0, 0.0)),
    (2.0, (0.0, 0.0, -0.0012)),
    (2.0, (0.0, 0.0, +0.0070)),
    (2.0, (0.0, 0.0, 0.0)),
    (3.0, (+0.30, 0.0, 0.0)),
    (2.0, (0.0, 0.0, 0.0)),
    (2.0, (0.0, +0.6, 0.0)),
    (2.0, (0.0, -0.6, 0.0)),
    (2.0, (-0.25, 0.0, 0.0)),
)


def run_scripted(
    sim: WheelLegSim,
    policy: ActorPolicy,
    *,
    duration: float | None = None,
    viewer=None,
    realtime: bool = False,
    logger: logging.Logger | None = None,
) -> dict:
    """不使用手柄：按 :data:`SCRIPT_SEQUENCE` 跑一遍，返回汇总指标。"""
    log = logger or logging.getLogger(f"{__name__}.run_scripted")
    adapter = SimRobotAdapter(sim, policy, logger=log)
    adapter.stand()
    adapter.enable()
    dt = sim.config.timestep * sim.config.decimation
    total = duration if duration is not None else sum(s[0] for s in SCRIPT_SEQUENCE)

    elapsed = 0.0
    seg_idx = 0
    seg_elapsed = 0.0
    log_rows: list[dict] = []
    next_report = 1.0
    start = time.perf_counter()
    next_tick = start
    try:
        while elapsed < total:
            while seg_idx < len(SCRIPT_SEQUENCE) and seg_elapsed >= SCRIPT_SEQUENCE[seg_idx][0]:
                seg_elapsed -= SCRIPT_SEQUENCE[seg_idx][0]
                seg_idx += 1
            if seg_idx >= len(SCRIPT_SEQUENCE):
                vx, wz, dL = 0.0, 0.0, 0.0
            else:
                vx, wz, dL = SCRIPT_SEQUENCE[seg_idx][1]
            adapter.set_command(
                vx=vx,
                wz=wz,
                leg_length=adapter.profile.default_leg_length + dL,
            )
            adapter.step()
            if viewer is not None:
                viewer.sync()
            m = sim.metrics()
            log_rows.append(m)
            if m["t"] >= next_report:
                next_report += 1.0
                log.info(
                    "t=%5.1fs cmd(vx=%+.2f wz=%+.2f)  z=%.3fm v_fwd=%+.2f pitch=%+.3f roll=%+.3f",
                    m["t"], vx, wz, m["base_z"], m["v_forward"], m["pitch"], m["roll"],
                )
            elapsed += dt
            seg_elapsed += dt
            if realtime:
                next_tick += dt
                remaining = next_tick - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                else:
                    next_tick = time.perf_counter()
    except KeyboardInterrupt:
        log.info("脚本序列被中断")

    keys = ("base_z", "v_forward", "pitch", "roll")
    arr = {k: np.array([row[k] for row in log_rows]) for k in keys}
    summary = {
        "duration": elapsed,
        "steps": len(log_rows),
        "falls": adapter.falls,
        "base_z_mean": float(arr["base_z"].mean()) if len(arr["base_z"]) else float("nan"),
        "base_z_min": float(arr["base_z"].min()) if len(arr["base_z"]) else float("nan"),
        "pitch_rms": float(np.sqrt(np.mean(arr["pitch"] ** 2)))
        if len(arr["pitch"])
        else float("nan"),
        "roll_rms": float(np.sqrt(np.mean(arr["roll"] ** 2))) if len(arr["roll"]) else float("nan"),
    }
    return summary


# =============================================================================
# 命令行
# =============================================================================
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m core.sim",
        description="MuJoCo 里用手柄遥控训练好的轮腿 PPO 策略"
        "（A 启动 / B 停机 / RT 跳跃 / 左摇杆速度 / 右摇杆腿长）。",
    )
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="策略 checkpoint")
    parser.add_argument("--xml", default=str(DEFAULT_XML), help="MJCF 路径")
    parser.add_argument("--headless", action="store_true", help="不开窗口（默认有显示时开窗口）")
    parser.add_argument("--script", action="store_true", help="不用手柄，跑脚本化指令序列")
    parser.add_argument("--duration", type=float, default=None, help="运行时长 [s]")
    parser.add_argument("--no-realtime", action="store_true", help="不按实时节拍跑（尽快跑完）")
    parser.add_argument("--deployment-obs", action="store_true",
                        help="观测里的机体速度只用 v_forward（与真机信息量一致）")
    parser.add_argument("--index", type=int, default=0, help="用第几个手柄")
    parser.add_argument("--vx-max", type=float, default=0.35, help="最大前进速度 m/s")
    parser.add_argument("--wz-max", type=float, default=0.6, help="最大偏航角速度 rad/s")
    parser.add_argument("--deadzone", type=float, default=0.12, help="摇杆死区 0..1")
    parser.add_argument("--no-jump", action="store_true", help="禁用 RT 跳跃")
    parser.add_argument("--report", type=float, default=1.0, help="指标打印周期 [s]")
    parser.add_argument("-v", "--verbose", action="store_true", help="打印调试日志")
    return parser


def _make_viewer(model, data, *, headless: bool):
    """尽量开一个被动窗口；没有显示环境就退回 headless。"""
    if headless:
        return None
    try:
        import mujoco.viewer
    except Exception:  # noqa: BLE001 - 没有 viewer 模块（无 GUI 构建）
        logger.warning("mujoco.viewer 不可用，改为 headless")
        return None
    try:
        return mujoco.viewer.launch_passive(model, data)
    except Exception as exc:  # noqa: BLE001 - 无显示/驱动问题
        logger.warning("打开窗口失败（%s），改为 headless", exc)
        return None


def main(argv: list[str] | None = None) -> int:
    """``python -m core.sim`` 的实现。返回进程退出码。"""
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        print(f"找不到 checkpoint：{checkpoint}")
        return 2
    policy = ActorPolicy.from_checkpoint(checkpoint)
    profile = profile_for_obs_dim(policy.obs_dim)
    logger.info(
        "部署档位：%s（%d 维观测）——动作尺度/PD 增益/腿长范围都按这个档位跑",
        profile.name,
        profile.obs_dim,
    )

    config = SimConfig(
        xml=Path(args.xml),
        true_body_velocity=not args.deployment_obs,
        hip_scale=profile.hip_scale,
        hip_kp=profile.kp_hip,
        hip_kd=profile.kd_hip,
    )
    sim = WheelLegSim(config)
    viewer = _make_viewer(sim.model, sim.data, headless=args.headless)

    if args.script:
        summary = run_scripted(
            sim, policy, duration=args.duration, viewer=viewer,
            realtime=not args.no_realtime and viewer is not None,
        )
        print(
            f"脚本序列完成：{summary['duration']:.1f}s / {summary['steps']} 步，摔倒 "
            f"{summary['falls']} 次\n"
            f"  base_z  mean={summary['base_z_mean']:.3f} m  min={summary['base_z_min']:.3f} m\n"
            f"  |pitch| RMS={summary['pitch_rms']:.3f} rad  "
            f"|roll| RMS={summary['roll_rms']:.3f} rad"
        )
        if viewer is not None:
            viewer.close()
        return 0

    pad = XboxJoystick(
        args.index,
        config=PadConfig(
            vx_max=args.vx_max,
            wz_max=args.wz_max,
            deadzone=args.deadzone,
        ),
    )
    try:
        pad.open()
    except KeyboardInterrupt:
        print("已取消")
        return 130
    except RuntimeError as exc:
        print(f"打开手柄失败：{exc}\n（没有手柄可以先用 --script 跑脚本化指令序列）")
        return 2

    adapter = SimRobotAdapter(sim, policy)
    teleop = JoystickTeleop(adapter, pad, jump=None if args.no_jump else JumpProfile())
    teleop.open()
    loop = SimLoop(
        sim, teleop, viewer=viewer,
        realtime=not args.no_realtime,
        report_every=args.report,
    )
    print(
        "仿真已就绪：A 启动 / B 停机 / RT 跳跃 / 左摇杆速度 / 右摇杆腿长 / Ctrl-C 退出"
        + ("" if viewer is not None else "（headless）")
    )
    loop.run(args.duration)
    pad.close()
    return 0


if __name__ == "__main__":  # pragma: no cover - 手工运行
    raise SystemExit(main())
