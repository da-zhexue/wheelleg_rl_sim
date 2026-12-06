"""手柄 + 策略遥控**真机**，可选把真机状态镜像到 MuJoCo 窗口。

    python -m core.teleop_real --port COM3
    python -m core.teleop_real --port COM3 --mirror
    python -m core.teleop_real --port COM3 --checkpoint <path> --vx-max 0.25 --no-jump

链路
----
::

    Xbox 手柄 ──┐
                ├─► ctrl.joystick.JoystickTeleop ──► ctrl.wheelleg_ctrl.WheelLegController
    A/B/RT ─────┘        （与 core.sim 共用同一套手柄语义）          │
                                                                  100 Hz 策略 + 状态上传
                                                                        ▼
                                                              STM32（1 kHz 髋 PD + 轮力矩）
                                                                        │
                               ctrl.real_to_sim.RealToSim ◄──── RobotState（USB VCP）
                                        │
                                   MuJoCo qpos/qvel ──► 镜像窗口（--mirror）

设计要点
--------
* **不重复实现控制**：真机控制完全是 ``WheelLegController`` + ``JoystickTeleop``，
  与 ``python -m ctrl`` 命令行走的是同一份代码；这里只负责“串起来 + 可选镜像”。
* **镜像解耦**：真机状态到仿真状态的映射在 ``ctrl.real_to_sim`` 里，那个类既不读串口
  也不导入协议层，只吃纯数据；本文件负责把 ``RobotState`` 转成它的 ``RealSample``。
* **安全**：B 停机、手柄掉线 0.5 s 自动停机、Ctrl-C / 异常退出必定 ``disable()``；
  镜像窗口只是旁路显示，窗口关掉不影响控制。

上车前的核对清单见 ``src/ctrl/README.md`` 第 6 节（关节方向、轮子方向、零位标定姿态、
IMU 符号、掉线保护）。
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np

from ctrl.joystick import JoystickTeleop, JumpProfile, PadConfig, XboxJoystick
from ctrl.wheelleg_ctrl import WheelLegController

from .sim import DEFAULT_CHECKPOINT, SimConfig, build_model

logger = logging.getLogger(__name__)


# =============================================================================
# 镜像窗口：把真机状态写进一个 MuJoCo 模型并显示
# =============================================================================
class MirrorViewer:
    """把 :class:`ctrl.real_to_sim.RealToSim` 的输出写进 MuJoCo 并显示。

    Args:
        headless: True 时只维护数据不建窗口（测试/无显示环境用）。

    Raises:
        RuntimeError: 没装 ``mujoco`` 或没装 ``ctrl.real_to_sim``。
    """

    def __init__(self, *, headless: bool = False, config: SimConfig = SimConfig()) -> None:
        try:
            import mujoco  # noqa: F401
        except ImportError as exc:  # pragma: no cover - 取决于环境
            raise RuntimeError("镜像窗口需要 mujoco：pip install mujoco") from exc
        try:
            from ctrl.real_to_sim import RealSample, RealToSim
        except ImportError as exc:  # pragma: no cover - 模块缺失时给清晰提示
            raise RuntimeError(
                "镜像需要 ctrl.real_to_sim（真机→仿真状态映射类），文件不存在"
            ) from exc

        self._RealSample = RealSample
        self.mapper = RealToSim()
        self.mujoco = __import__("mujoco")
        self.model = build_model(config)
        self.data = self.mujoco.MjData(self.model)
        self.viewer = None
        self.headless = headless
        if not headless:
            try:
                import mujoco.viewer

                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            except Exception as exc:  # noqa: BLE001 - 无显示/驱动问题
                logger.warning("打开镜像窗口失败（%s），改为无窗口", exc)
                self.headless = True
        self._last_error = 0.0

    # -- 每拍更新 ------------------------------------------------------------
    def update(self, state) -> float:
        """用一帧真机状态更新镜像，返回镜像里 base 原点的高度 [m]。

        Args:
            state: ``ctrl.protocol.RobotState``（鸭子类型即可：只要 q_hip/dq_hip/
                dq_wheel/pitch/roll/pitch_rate/roll_rate/yaw_rate/v_body 这些属性）。

        Returns:
            映射后的 base 高度 [m]（``state`` 为 ``None`` 时返回上一帧的值）。
        """
        if state is None:
            return self.data.qpos[2]
        sample = self._RealSample(
            q_hip=np.asarray(state.q_hip, dtype=np.float64),
            dq_hip=np.asarray(state.dq_hip, dtype=np.float64),
            dq_wheel=np.asarray(state.dq_wheel, dtype=np.float64),
            pitch=float(state.pitch),
            pitch_rate=float(state.pitch_rate),
            roll=float(state.roll),
            roll_rate=float(state.roll_rate),
            yaw_rate=float(state.yaw_rate),
            v_forward=float(state.v_body[0]),
            v_lateral=float(state.v_body[1]),
        )
        mapped = self.mapper.update(sample)
        self.data.qpos[:] = mapped.qpos
        self.data.qvel[:] = mapped.qvel
        self.data.ctrl[:] = 0.0
        self.mujoco.mj_forward(self.model, self.data)
        if self.viewer is not None:
            self.viewer.sync()
        return float(mapped.base_pos[2])

    @property
    def running(self) -> bool:
        """窗口是否还开着（headless 时恒为 True）。"""
        if self.viewer is None:
            return True
        return bool(self.viewer.is_running())

    def close(self) -> None:
        if self.viewer is not None:
            try:
                self.viewer.close()
            except Exception:  # noqa: BLE001 - 关闭路径不允许抛
                pass
            self.viewer = None


# =============================================================================
# 主循环
# =============================================================================
class RealTeleopLoop:
    """100 Hz 循环：``JoystickTeleop.step()`` + 可选镜像。

    Args:
        teleop: 已经 ``open()`` 的 :class:`ctrl.joystick.JoystickTeleop`。
        mirror: :class:`MirrorViewer` 或 ``None``。
        report_every: 打印指标的周期 [s]，0 = 不打印。
    """

    def __init__(
        self,
        teleop: JoystickTeleop,
        mirror: MirrorViewer | None = None,
        *,
        report_every: float = 1.0,
        logger: logging.Logger | None = None,
    ) -> None:
        self.teleop = teleop
        self.mirror = mirror
        self.report_every = report_every
        self._log = logger or logging.getLogger(f"{__name__}.RealTeleopLoop")
        self._next_report = report_every
        self._started = time.monotonic()

    def step(self) -> None:
        step = self.teleop.step()
        if self.mirror is not None:
            self.mirror.update(step.control.state)
        if self.report_every > 0.0:
            now = time.monotonic() - self._started
            if now >= self._next_report:
                self._next_report += self.report_every
                state = step.control.state
                pad = step.pad
                if state is None:
                    detail = "无状态帧"
                else:
                    detail = (
                        f"v_fwd={float(state.v_body[0]):+.2f}m/s "
                        f"pitch={state.pitch:+.3f} roll={state.roll:+.3f} "
                        f"{'OK' if step.control.sent else step.control.reason}"
                    )
                self._log.info(
                    "t=%5.1fs  cmd(vx=%+.2f wz=%+.2f L0=%.4f)  %s  %s",
                    now,
                    pad.vx,
                    pad.wz,
                    pad.leg_length,
                    "arm" if self.teleop.controller.enabled else "off",
                    detail,
                )

    def run(self, duration: float | None = None) -> None:
        """跑到 ``duration`` 秒（``None`` = 直到 Ctrl-C 或窗口关闭）；退出前一定停机。"""
        period = self.teleop.poll_dt
        started = time.perf_counter()
        next_tick = started
        try:
            while True:
                if duration is not None and time.perf_counter() - started >= duration:
                    break
                if self.mirror is not None and not self.mirror.running:
                    self._log.info("镜像窗口已关闭，停止遥控")
                    break
                self.step()
                next_tick += period
                remaining = next_tick - time.perf_counter()
                if remaining > 0.0:
                    time.sleep(remaining)
                else:
                    next_tick = time.perf_counter()
        except KeyboardInterrupt:
            self._log.info("遥控被用户中断")
        finally:
            self.teleop.close()


# =============================================================================
# 命令行
# =============================================================================
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m core.teleop_real",
        description="手柄 + 策略遥控真机（A 启动 / B 停机 / RT 跳跃 / 左摇杆速度 / 右摇杆腿长）",
    )
    parser.add_argument("--port", required=True, help='串口，例如 "COM3"、"/dev/ttyACM0"')
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="策略 checkpoint")
    parser.add_argument("--mirror", action="store_true", help="同时开一个 MuJoCo 窗口镜像真机")
    parser.add_argument("--index", type=int, default=0, help="用第几个手柄")
    parser.add_argument("--vx-max", type=float, default=0.35, help="最大前进速度 m/s")
    parser.add_argument("--wz-max", type=float, default=0.6, help="最大偏航角速度 rad/s")
    parser.add_argument("--deadzone", type=float, default=0.12, help="摇杆死区 0..1")
    parser.add_argument("--kp-hip", type=float, default=40.0, help="髋关节 kp")
    parser.add_argument("--kd-hip", type=float, default=0.3, help="髋关节 kd")
    parser.add_argument("--no-calibrate", action="store_true", help="不自动标定（默认启动时标定）")
    parser.add_argument("--no-jump", action="store_true", help="禁用 RT 跳跃")
    parser.add_argument("--duration", type=float, default=None, help="运行时长 [s]")
    parser.add_argument("-v", "--verbose", action="store_true", help="打印调试日志")
    return parser


def main(argv: list[str] | None = None) -> int:
    """``python -m core.teleop_real`` 的实现。返回进程退出码。"""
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

    robot = WheelLegController(
        args.port,
        checkpoint=checkpoint,
        kp_hip=args.kp_hip,
        kd_hip=args.kd_hip,
    )
    try:
        robot.open()
    except Exception as exc:  # noqa: BLE001 - 串口打不开/策略加载失败
        print(f"打开串口或策略失败：{exc}")
        return 2

    pad = XboxJoystick(
        args.index,
        config=PadConfig(vx_max=args.vx_max, wz_max=args.wz_max, deadzone=args.deadzone),
    )
    try:
        pad.open()
    except KeyboardInterrupt:
        robot.close()
        print("已取消")
        return 130
    except RuntimeError as exc:
        robot.close()
        print(f"打开手柄失败：{exc}")
        return 2

    mirror = None
    if args.mirror:
        try:
            mirror = MirrorViewer()
        except RuntimeError as exc:
            print(f"镜像窗口不可用：{exc}（继续只用真机遥控）")

    teleop = JoystickTeleop(robot, pad, jump=None if args.no_jump else JumpProfile())
    teleop.open()
    if not args.no_calibrate:
        # 必须在按 A（开总开关）之前标定：固件只在未 arm 时受理
        robot.calibrate()
        logging.info("已发送零位标定（3 帧）；确认机器人处于训练零位姿态")

    loop = RealTeleopLoop(teleop, mirror)
    print(
        f"真机遥控已就绪：{args.port}"
        + ("（带镜像窗口）" if mirror is not None else "")
        + "\nA 启动 / B 停机 / RT 跳跃 / 左摇杆速度 / 右摇杆腿长 / Ctrl-C 退出"
    )
    try:
        loop.run(args.duration)
    finally:
        if mirror is not None:
            mirror.close()
        robot.close()
    return 0


if __name__ == "__main__":  # pragma: no cover - 手工运行
    raise SystemExit(main())
