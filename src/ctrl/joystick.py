"""Xbox 手柄遥控（上位机侧）：读取 pad → 生成速度/腿长指令 → 驱动 ``WheelLegController``。

为什么用 ``pygame.joystick``
---------------------------
``pygame`` 2.x 底层是 SDL2，Windows(XInput) 与 Linux(xpad/evdev) 上都能直接拿到
Xbox 手柄的原始轴/按键，而且只依赖一个纯 pip 包，不需要额外驱动或蓝图。它是
**惰性导入**的：本模块 import 时不碰 pygame，只有在 :meth:`XboxJoystick.open`
里才 ``import pygame``，所以没装 pygame、没插手柄的机器上照样能跑测试和
``WheelLegController``。

默认映射（Xbox / SDL2 的**原始**轴序，注意不是 SDL_GameController 的语义序）
---------------------------------------------------------------------------
SDL2 把 XInput 的四个摇杆/扳机按 ``LX, LY, LT, RX, RY, RT`` 排列，所以
pygame 里常见的 Xbox 手柄是::

    axis 0 = 左摇杆 X      axis 1 = 左摇杆 Y（往上推是 -1）
    axis 2 = LT            axis 3 = 右摇杆 X
    axis 4 = 右摇杆 Y      axis 5 = RT

不同驱动/系统可能不同，所以轴号全部可配；第一次接手柄先跑
:meth:`XboxJoystick.watch` 看一眼实际读数，再把 ``AxisMap``/``ButtonMap`` 改一行。

操作映射
--------
============  ==================================================
左摇杆 上下   前进/后退速度 ``vx``（上 = 前进，满量程 ±``vx_max``）
左摇杆 左右   偏航角速度 ``wz``（右 = 右转；``wz > 0`` 是左转，所以取负）
右摇杆 上下   虚拟腿长 ``L0``（上 = 站高，下 = 蹲低）
A            启动：``controller.enable()``
B            关机：``controller.disable()``（立刻下发 ``enable=0`` → 零力矩）
RT           跳跃：只发一次“跳”的请求（见下面的“跳跃”）
============  ==================================================

固件侧的总开关
--------------
``wheelleg_rl/APP/chassis.h`` 的 ``CHASSIS_ARM_FROM_HOST`` 默认是 1：上位机
``enable`` + 髋零位已标定 + 控制帧新鲜就等效于“总开关打开”，所以只接 Xbox 手柄
也能起车；把它改成 0 则必须先按 PS2 的 ○（此时 A 键只是上位机侧解禁）。
:class:`JoystickTeleop` 会在“已要求使能但固件仍未 arm”时打一条一次性提示。

跳跃
----
RT 只负责**请求跳一次**：轨迹由 :class:`ctrl.wheelleg_ctrl.WheelLegController`
里的三阶段状态机按实测 ``L0`` 推进（压缩 10 mm → 伸展 +22 mm → 落回 +2 mm），
参考腿长通过 ``Command.leg_length`` 送进观测，由策略自己去蹬地。
这与固件 ``wheelleg_lqr`` 的 ``chassis_jump()`` 是同一套结构（那里是 73/77/74 mm
的 VMC 力脉冲），旧版上位机那种“固定腿长脉冲”（先蹲 1.2 mm 再顶 7 mm）已经删掉：
它不是几何下蹲，而且脉冲期间策略看到的指令和训练分布不一致。

RT 的上升沿 + :class:`JumpProfile` 的冷却只是**去抖**；真正的冷却/相位判断在
状态机里（正在跳或冷却中时 ``request_jump()`` 返回 ``False``，这里只打一行日志）。
``--no-jump`` 关掉的是“RT → 请求”这条绑定，不影响状态机本身。

用法
----
::

    from ctrl import WheelLegController, JoystickTeleop

    with WheelLegController("COM3") as robot:
        with JoystickTeleop(robot) as pad:      # 没检测到手柄会一直重试
            pad.run()                           # A 启动 / B 停机 / RT 跳 / Ctrl-C 退出

只读手柄、不接机器人（核对轴号用）::

    with XboxJoystick() as pad:
        pad.watch()
"""

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass, replace
from typing import Any, Protocol

from .wheelleg_ctrl import (
    CONTROL_DT,
    DEFAULT_LEG_LENGTH,
    Command,
    ControlStep,
)

__all__ = [
    "DEFAULT_DEADZONE",
    "DEFAULT_VX_MAX",
    "DEFAULT_WZ_MAX",
    "DEFAULT_LEG_UP",
    "DEFAULT_LEG_DOWN",
    "AxisMap",
    "ButtonMap",
    "PadConfig",
    "JoystickState",
    "JumpProfile",
    "TeleopStep",
    "JoystickBackend",
    "PygameBackend",
    "XboxJoystick",
    "JoystickTeleop",
]

logger = logging.getLogger(__name__)

#: 摇杆死区（归一化量）：小于它的推杆视为 0，避免松手后机器人慢慢漂。
DEFAULT_DEADZONE = 0.12

#: 默认最大前进速度 [m/s]。训练命令范围是 ±0.5，遥控留一点余量。
DEFAULT_VX_MAX = 0.35

#: 默认最大偏航角速度 [rad/s]。训练范围 ±0.8。
DEFAULT_WZ_MAX = 0.6

#: 腿长向“高”的可调量 [m]（= 训练命令上沿 0.100 - 默认站姿 0.070）。
DEFAULT_LEG_UP = 0.030

#: 腿长向“低”的可调量 [m]（= 默认站姿 0.070 - 训练命令下沿 0.060）。
DEFAULT_LEG_DOWN = 0.010

#: 扳机按下判据。Xbox 扳机在 pygame 里松手时可能是 -1（XInput 风格）也可能是 0，
#: 但两种情况下“踩到一半以上”都满足 ``value > 0.5``，所以用绝对阈值。
DEFAULT_TRIGGER_THRESHOLD = 0.5

#: 手柄掉线多久之后自动停机 [s]。
DEFAULT_PAD_TIMEOUT = 0.5


# =============================================================================
# 轴/键映射
# =============================================================================
@dataclass(frozen=True)
class AxisMap:
    """手柄轴号（pygame 原始轴序）。默认值对应 Xbox 手柄 + SDL2。"""

    left_x: int = 0
    left_y: int = 1
    right_x: int = 3
    right_y: int = 4
    trigger_left: int | None = 2
    trigger_right: int | None = 5


@dataclass(frozen=True)
class ButtonMap:
    """按键号（pygame 原始键序）。默认值对应 Xbox 手柄。"""

    a: int = 0
    b: int = 1
    x: int = 2
    y: int = 3
    left_bumper: int = 4
    right_bumper: int = 5
    back: int = 6
    start: int = 7
    left_stick: int = 8
    right_stick: int = 9

    #: 有些驱动把 RT 当按键上报（而不是轴）；设了它就不用 ``AxisMap.trigger_right``。
    right_trigger: int | None = None


@dataclass(frozen=True)
class PadConfig:
    """遥控手感与安全阈值。单位：m / rad / (m/s) / (rad/s) / s。"""

    vx_max: float = DEFAULT_VX_MAX
    wz_max: float = DEFAULT_WZ_MAX
    leg_up: float = DEFAULT_LEG_UP
    leg_down: float = DEFAULT_LEG_DOWN
    deadzone: float = DEFAULT_DEADZONE
    expo: float = 0.0
    """摇杆曲线：``s' = (1-expo)*s + expo*s**3``，0 = 线性。"""

    invert_left_y: bool = False
    invert_left_x: bool = False
    invert_right_y: bool = False

    trigger_threshold: float = DEFAULT_TRIGGER_THRESHOLD
    retry_interval: float = 0.5
    """没检测到手柄时的重试间隔 [s]。"""

    retry_warn_every: float = 5.0
    """重试期间每隔多少秒打一次日志（避免刷屏）。"""

    max_retries: int | None = None
    """``None`` = 一直重试（默认，符合“未检测到就反复重试”的要求）。"""


# =============================================================================
# 状态
# =============================================================================
@dataclass(frozen=True)
class JoystickState:
    """一次 :meth:`XboxJoystick.poll` 的结果。"""

    connected: bool
    name: str = ""
    axes: tuple[float, ...] = ()
    buttons: tuple[bool, ...] = ()

    vx: float = 0.0
    """前进速度指令 [m/s]，+前进。"""
    wz: float = 0.0
    """偏航角速度指令 [rad/s]，+左转。"""
    leg_length: float = DEFAULT_LEG_LENGTH
    """虚拟腿长指令 [m]。"""

    a_down: bool = False
    b_down: bool = False
    rt_down: bool = False
    start_pressed: bool = False
    """A 的上升沿：这一拍刚按下。"""
    stop_pressed: bool = False
    """B 的上升沿。"""
    jump_pressed: bool = False
    """RT 的上升沿。"""

    def describe(self) -> str:
        """一行摘要，便于日志。"""
        return (
            f"vx={self.vx:+.3f} wz={self.wz:+.3f} L0={self.leg_length:.4f} "
            f"A={int(self.a_down)} B={int(self.b_down)} RT={int(self.rt_down)}"
        )


# =============================================================================
# 后端：把 pygame 隔离在这里，测试注入假后端
# =============================================================================
class JoystickBackend(Protocol):
    """手柄后端接口（pygame 实现或测试用假后端）。"""

    def init(self) -> None:
        """(重新)初始化子系统——重试时每次都调用，热插拔的手柄才能被发现。"""

    def count(self) -> int:
        """当前检测到的手柄数量。"""

    def open(self, index: int) -> None:
        """打开第 ``index`` 个手柄。"""

    def close(self) -> None:
        """关闭手柄与子系统。"""

    def poll(self) -> None:
        """泵一次事件，让轴/键数据是最新的。"""

    def name(self) -> str:
        """设备名。"""

    def axes(self) -> tuple[float, ...]:
        """所有轴的当前值（-1..1）。"""

    def buttons(self) -> tuple[bool, ...]:
        """所有按键的当前状态。"""


class PygameBackend:
    """``pygame.joystick`` 的薄封装（惰性导入 pygame）。

    ``pygame.event.pump()`` 需要 video 子系统，否则抛
    ``pygame.error: video system not initialized``，所以这里会先起一个 1x1 的隐藏
    窗口；无显示环境（服务器/SSH）自动退回 SDL 的 dummy 视频驱动。
    """

    def __init__(self) -> None:
        self._pygame: Any = None
        self._joy: Any = None

    def init(self) -> None:
        if self._pygame is None:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
            self._pygame = self._import_pygame()
        pg = self._pygame
        self._ensure_video(pg)
        # 每次重试都重开 joystick 子系统，热插拔手柄才会被重新枚举
        pg.joystick.quit()
        pg.joystick.init()

    @staticmethod
    def _import_pygame():
        try:
            import pygame
        except ImportError as exc:  # pragma: no cover - 取决于运行环境
            raise RuntimeError(
                "读取手柄需要 pygame：pip install pygame "
                "（或 pip install -r src/ctrl/requirements.txt）"
            ) from exc
        return pygame

    @staticmethod
    def _ensure_video(pg) -> None:
        if pg.display.get_init():
            return
        try:
            pg.display.init()
            pg.display.set_mode((1, 1), getattr(pg, "HIDDEN", 0))
        except pg.error:
            # 无显示环境：退回 dummy 视频驱动（event.pump 仍然可用）
            os.environ["SDL_VIDEODRIVER"] = "dummy"
            pg.display.quit()
            pg.display.init()
            pg.display.set_mode((1, 1))

    def count(self) -> int:
        return int(self._pygame.joystick.get_count())

    def open(self, index: int) -> None:
        joy = self._pygame.joystick.Joystick(index)
        joy.init()
        self._joy = joy

    def close(self) -> None:
        if self._joy is not None:
            try:
                self._joy.quit()
            except Exception:  # noqa: BLE001 - 关闭路径不允许抛
                pass
            self._joy = None
        if self._pygame is not None:
            try:
                self._pygame.joystick.quit()
            except Exception:  # noqa: BLE001
                pass

    def poll(self) -> None:
        self._pygame.event.pump()

    def name(self) -> str:
        if self._joy is None:
            return ""
        try:
            return str(self._joy.get_name())
        except Exception:  # noqa: BLE001 - 拔线后某些平台会抛
            return ""

    def axes(self) -> tuple[float, ...]:
        joy = self._joy
        if joy is None:
            return ()
        try:
            return tuple(float(joy.get_axis(i)) for i in range(joy.get_numaxes()))
        except Exception:  # noqa: BLE001
            return ()

    def buttons(self) -> tuple[bool, ...]:
        joy = self._joy
        if joy is None:
            return ()
        try:
            return tuple(bool(joy.get_button(i)) for i in range(joy.get_numbuttons()))
        except Exception:  # noqa: BLE001
            return ()


# =============================================================================
# 手柄读取类
# =============================================================================
def _shape(value: float, deadzone: float, expo: float) -> float:
    """死区 + 归一化 + 可选三次曲线，返回 -1..1。"""
    if not math.isfinite(value):
        return 0.0
    value = max(-1.0, min(1.0, value))
    magnitude = abs(value)
    if magnitude <= deadzone:
        return 0.0
    scaled = (magnitude - deadzone) / (1.0 - deadzone)
    if expo > 0.0:
        scaled = (1.0 - expo) * scaled + expo * scaled**3
    return math.copysign(scaled, value)


class XboxJoystick:
    """Xbox 手柄读取类：没检测到手柄会反复重试，读出摇杆/按键并映射成指令。

    Args:
        index: 用第几个手柄（多手柄时指定，默认 0）。
        axis_map / button_map: 轴号/键号映射，默认值见模块文档。
        config: 手感与重试参数。
        backend: 注入后端（测试用），``None`` = pygame。
        leg_length_nominal: 腿长指令基准 [m]，默认站姿 0.070（不是观测偏移 0.0584）。
        logger: 日志器。

    Raises:
        RuntimeError: pygame 未安装，或 ``max_retries`` 用尽仍没检测到手柄。

    Example:
        >>> pad = XboxJoystick().open()          # 没插手柄就一直等，插上自动接上
        >>> st = pad.poll()
        >>> st.vx, st.wz                   # doctest: +SKIP
        (0.0, 0.0)
        >>> pad.close()
    """

    def __init__(
        self,
        index: int = 0,
        *,
        axis_map: AxisMap | None = None,
        button_map: ButtonMap | None = None,
        config: PadConfig | None = None,
        backend: JoystickBackend | None = None,
        leg_length_nominal: float = DEFAULT_LEG_LENGTH,
        logger: logging.Logger | None = None,
    ) -> None:
        if index < 0:
            raise ValueError(f"index must be >= 0, got {index}")
        self.index = int(index)
        self.axis_map = axis_map or AxisMap()
        self.button_map = button_map or ButtonMap()
        self.config = config or PadConfig()
        self.leg_length_nominal = float(leg_length_nominal)
        self._log = logger or logging.getLogger(f"{__name__}.XboxJoystick")
        self._backend: JoystickBackend = backend if backend is not None else PygameBackend()
        self._owns_backend = backend is None
        self._opened = False
        self._state = JoystickState(connected=False)
        self._prev_a = False
        self._prev_b = False
        self._prev_rt = False

    # -- 生命周期 ------------------------------------------------------------
    def open(self, retries: int | None = None) -> "XboxJoystick":
        """打开手柄；没检测到就按 ``config.retry_interval`` **反复重试**。

        Args:
            retries: 覆盖 ``config.max_retries``；``None`` 用配置值（默认无限重试）。

        Returns:
            ``self``，便于链式/``with`` 使用。

        Raises:
            RuntimeError: pygame 缺失，或重试次数用尽仍没找到手柄。
        """
        if self._opened:
            return self

        limit = self.config.max_retries if retries is None else retries
        attempt = 0
        started = time.monotonic()
        next_warn = 0.0
        while True:
            attempt += 1
            try:
                self._backend.init()
                count = self._backend.count()
            except RuntimeError:
                raise
            except Exception as exc:  # noqa: BLE001 - 驱动偶发错误，继续重试
                self._log.warning("初始化手柄子系统失败（第 %d 次尝试）：%s", attempt, exc)
                count = 0

            if count > 0:
                index = min(self.index, count - 1)
                try:
                    self._backend.open(index)
                except Exception as exc:  # noqa: BLE001 - 拔线/驱动忙等，继续重试
                    self._log.warning(
                        "打开手柄 %d 失败（第 %d 次尝试）：%s", index, attempt, exc
                    )
                else:
                    self._opened = True
                    self._backend.poll()
                    self._log.info(
                        "手柄已连接：%s（index=%d，第 %d 次尝试，等待 %.1f s）",
                        self._backend.name() or "unknown",
                        index,
                        attempt,
                        time.monotonic() - started,
                    )
                    return self

            if limit is not None and attempt >= limit:
                self._backend.close()
                raise RuntimeError(
                    f"以 {self.config.retry_interval:.1f} s 间隔重试 {attempt} 次仍未检测到手柄："
                    "请确认手柄已连接并被系统识别（Windows 用 XInput 驱动，Linux 用 "
                    "xpad/xone），或用 index= 指定另一个手柄"
                )

            now = time.monotonic()
            if now >= next_warn:
                self._log.warning(
                    "未检测到手柄：第 %d 次尝试，已等待 %.1f s，每 %.1f s 重试一次"
                    "（Ctrl-C 退出；插上后会自动接上）",
                    attempt,
                    now - started,
                    self.config.retry_interval,
                )
                next_warn = now + self.config.retry_warn_every
            time.sleep(self.config.retry_interval)

    def close(self) -> None:
        """关闭手柄（可重复调用）。"""
        try:
            self._backend.close()
        except Exception:  # noqa: BLE001 - 关闭路径不允许抛
            self._log.warning("关闭手柄时出错", exc_info=True)
        self._opened = False
        self._state = JoystickState(connected=False)
        self._prev_a = self._prev_b = self._prev_rt = False

    def __enter__(self) -> "XboxJoystick":
        return self.open()

    def __exit__(self, *exc_info) -> None:
        self.close()

    @property
    def opened(self) -> bool:
        """是否已经连接到手柄。"""
        return self._opened

    @property
    def state(self) -> JoystickState:
        """最近一次 :meth:`poll` 的结果。"""
        return self._state

    # -- 读取与映射 ----------------------------------------------------------
    def poll(self) -> JoystickState:
        """泵一次事件并返回映射后的状态（100 Hz 调用一次即可）。

        Returns:
            :class:`JoystickState`：``vx``/``wz``/``leg_length`` 为连续量，
            ``start_pressed``/``stop_pressed``/``jump_pressed`` 为**上升沿**
            （按住不放只有第一拍为 True）。

        Raises:
            RuntimeError: 还没 :meth:`open`。
        """
        if not self._opened:
            raise RuntimeError("手柄还没打开：先调用 open()（它会重试直到检测到手柄）")

        self._backend.poll()
        axes = tuple(self._backend.axes())
        buttons = tuple(self._backend.buttons())
        cfg = self.config
        connected = len(axes) > 0

        def axis(index: int | None, default: float = 0.0) -> float:
            if index is None or index >= len(axes):
                return default
            value = float(axes[index])
            return value if math.isfinite(value) else default

        def button(index: int | None) -> bool:
            if index is None or index >= len(buttons):
                return False
            return bool(buttons[index])

        # --- 连续量 ---------------------------------------------------------
        left_y = _shape(axis(self.axis_map.left_y), cfg.deadzone, cfg.expo)
        left_x = _shape(axis(self.axis_map.left_x), cfg.deadzone, cfg.expo)
        right_y = _shape(axis(self.axis_map.right_y), cfg.deadzone, cfg.expo)
        if cfg.invert_left_y:
            left_y = -left_y
        if cfg.invert_left_x:
            left_x = -left_x
        if cfg.invert_right_y:
            right_y = -right_y

        # pygame 里“往上推”是 -1：前进取负；右推是 +1，而 wz>0 是左转，也取负。
        vx = -left_y * cfg.vx_max
        wz = -left_x * cfg.wz_max

        # 右摇杆上推 = 站高（+leg_up），下拉 = 蹲低（-leg_down）；量程不对称以贴合训练范围
        rise = -right_y
        delta_leg = rise * (cfg.leg_up if rise >= 0.0 else cfg.leg_down)
        leg_length = self.leg_length_nominal + delta_leg

        # --- 按键 -----------------------------------------------------------
        a_down = button(self.button_map.a)
        b_down = button(self.button_map.b)
        rt_axis = axis(self.axis_map.trigger_right, default=-1.0)
        rt_down = (rt_axis > cfg.trigger_threshold) or button(self.button_map.right_trigger)

        state = JoystickState(
            connected=connected,
            name=self._backend.name(),
            axes=axes,
            buttons=buttons,
            vx=vx,
            wz=wz,
            leg_length=leg_length,
            a_down=a_down,
            b_down=b_down,
            rt_down=rt_down,
            start_pressed=a_down and not self._prev_a,
            stop_pressed=b_down and not self._prev_b,
            jump_pressed=rt_down and not self._prev_rt,
        )
        self._prev_a, self._prev_b, self._prev_rt = a_down, b_down, rt_down
        self._state = state
        return state

    # -- 调试/调参辅助 -------------------------------------------------------
    def describe(self) -> str:
        """返回设备名、轴/键数量与当前读数（用来核对 ``AxisMap``/``ButtonMap``）。"""
        if not self._opened:
            return "手柄未连接（先 open()）"
        self._backend.poll()
        axes = self._backend.axes()
        buttons = self._backend.buttons()
        pressed = ", ".join(str(i) for i, v in enumerate(buttons) if v) or "（无）"
        return "\n".join(
            [
                f"设备：{self._backend.name()}",
                f"轴  ：{len(axes)} 个 → "
                + " ".join(f"[{i}]={v:+.2f}" for i, v in enumerate(axes)),
                f"按键：{len(buttons)} 个 → 当前按下 = {pressed}",
                f"映射：LX={self.axis_map.left_x} LY={self.axis_map.left_y} "
                f"RX={self.axis_map.right_x} RY={self.axis_map.right_y} "
                f"RT={self.axis_map.trigger_right} | "
                f"A={self.button_map.a} B={self.button_map.b}",
            ]
        )

    def watch(self, interval: float = 0.05, printer=print) -> None:
        """实时打印读数，第一次接手柄时用它核对轴号/方向（Ctrl-C 退出）。"""
        self._log.info("开始监视手柄读数（Ctrl-C 退出）")
        try:
            while True:
                st = self.poll()
                printer(
                    f"{st.describe()}  axes={tuple(round(v, 2) for v in st.axes)}  "
                    f"btn={[i for i, v in enumerate(st.buttons) if v]}"
                )
                time.sleep(interval)
        except KeyboardInterrupt:
            self._log.info("停止监视手柄")

    def with_config(self, **kwargs) -> "XboxJoystick":
        """返回一个只改了 :class:`PadConfig` 若干字段的副本（用来快速试手感）。"""
        return XboxJoystick(
            self.index,
            axis_map=self.axis_map,
            button_map=self.button_map,
            config=replace(self.config, **kwargs),
            backend=self._backend,
            leg_length_nominal=self.leg_length_nominal,
            logger=self._log,
        )


# =============================================================================
# 跳跃
# =============================================================================
@dataclass(frozen=True)
class JumpProfile:
    """RT 的“跳一次”请求：只有冷却，不再带腿长轨迹。

    三阶段轨迹（压缩 → 伸展 → 恢复）现在由
    :class:`ctrl.wheelleg_ctrl.JumpStateMachine` 按实测 ``L0`` 推进，
    上位机侧只负责把 RT 的上升沿变成一次 :meth:`WheelLegController.request_jump`。
    这里的 ``cooldown`` 只是**去抖**：避免同一个扳机抖动/长按被反复请求；真正的
    相位与冷却判断在状态机里（``request_jump()`` 会返回 ``False``）。

    字段刻意保持向后兼容：``JumpProfile()`` / ``JumpProfile(cooldown=...)``
    都还能用，旧代码（``src/core``）不需要改。
    """

    cooldown: float = 0.40
    """两次 RT 请求之间的最小间隔 [s]（与状态机的冷却一致）。"""

    def accepts(self, now: float, last_request: float | None) -> bool:
        """``now`` 的 RT 上升沿是否应该转成一次跳跃请求。

        Args:
            now: 当前时刻 [s]（手柄遥控用的是注入的单调时钟）。
            last_request: 上一次**被接受**的请求时刻 [s]；``None`` = 还没请求过。

        Returns:
            ``True`` 表示这次上升沿可以往控制器发请求。
        """
        if last_request is None:
            return True
        return (now - last_request) >= self.cooldown


# =============================================================================
# 遥控桥：手柄 → WheelLegController
# =============================================================================
@dataclass
class TeleopStep:
    """一次 :meth:`JoystickTeleop.step` 的结果。"""

    pad: JoystickState
    control: ControlStep
    jumping: bool
    arm_warned: bool = False


class JoystickTeleop:
    """把 :class:`XboxJoystick` 接到 :class:`WheelLegController` 上，100 Hz 跑遥控。

    按键语义：A 启动（``enable``）、B 关机（``disable``）、RT 请求跳一次；左摇杆速度、
    右摇杆腿长。跳跃期间腿长**参考**由控制器的三阶段状态机给出（``Command.leg_length``
    被它改写），摇杆设定值保持不变，跳完自动恢复跟踪摇杆。
    手柄掉线超过 ``pad_timeout`` 会自动停机。

    Args:
        controller: 已 ``open()`` 的控制器。
        pad: 手柄实例；``None`` 时现场创建并 ``open()``（会一直重试到插上手柄）。
        jump: RT 请求的去抖参数；``None`` = 禁用 RT 跳跃。
        poll_dt: 控制周期 [s]，默认与控制器一致（10 ms）。
        pad_timeout: 手柄掉线多久后自动停机 [s]。
        logger: 日志器。

    Example:
        >>> with WheelLegController("COM3") as robot:      # doctest: +SKIP
        ...     with JoystickTeleop(robot) as teleop:
        ...         teleop.run()                            # Ctrl-C 退出，退出前一定 disable()
    """

    def __init__(
        self,
        controller,
        pad: XboxJoystick | None = None,
        *,
        jump: JumpProfile | None = JumpProfile(),
        poll_dt: float = CONTROL_DT,
        pad_timeout: float = DEFAULT_PAD_TIMEOUT,
        clock=None,
        logger: logging.Logger | None = None,
    ) -> None:
        if poll_dt <= 0.0:
            raise ValueError(f"poll_dt must be > 0, got {poll_dt}")
        if pad_timeout <= 0.0:
            raise ValueError(f"pad_timeout must be > 0, got {pad_timeout}")
        self.controller = controller
        self.pad = pad
        self.jump = jump
        self.poll_dt = float(poll_dt)
        self.pad_timeout = float(pad_timeout)
        self._clock = clock or time.monotonic
        self._log = logger or logging.getLogger(f"{__name__}.JoystickTeleop")
        self._owns_pad = pad is None
        self._jump_requested: float | None = None
        self._last_jumping = False
        self._no_jump_support = False
        self._arm_warned = False
        self._last_pad = JoystickState(connected=False)
        self._disconnected_since: float | None = None

    # -- 生命周期 ------------------------------------------------------------
    def open(self) -> "JoystickTeleop":
        """连上手柄（必要时），并把控制器切到遥控初始状态：站立 + 关闭使能。"""
        if self.pad is None:
            self.pad = XboxJoystick().open()
        self.controller.stand()
        self.controller.disable()
        self._sync_pad_leg_range()
        return self

    def _sync_pad_leg_range(self) -> None:
        """把摇杆的腿长量程对齐到控制器当前档位（legacy 的范围窄得多）。

        39 维 ``model_2997.pt`` 档位的腿长命令只有 0.0572–0.0654 m：如果右摇杆
        仍按默认的 0.070 +(30/10) mm 走，中位就会被夹到上沿、半个行程失效。
        控制器没有 ``profile``（例如 ``src/core`` 的仿真适配器）时什么也不做。
        """
        profile = getattr(self.controller, "profile", None)
        pad = self.pad
        if profile is None or pad is None:
            return
        lo, hi = profile.leg_length_range
        base = profile.default_leg_length
        pad.leg_length_nominal = base
        pad.config = replace(
            pad.config,
            leg_up=max(0.0, hi - base),
            leg_down=max(0.0, base - lo),
        )
        self._log.info(
            "遥控腿长量程对齐到 %s 档位：%.4f..%.4f m（中位 %.4f）",
            profile.name,
            lo,
            hi,
            base,
        )

    def close(self) -> None:
        """先停机器人，再关手柄（可重复调用）。"""
        try:
            self.controller.disable()
        finally:
            if self._owns_pad and self.pad is not None:
                self.pad.close()

    def __enter__(self) -> "JoystickTeleop":
        return self.open()

    def __exit__(self, *exc_info) -> None:
        self.close()

    # -- 主循环 --------------------------------------------------------------
    def step(self) -> TeleopStep:
        """一拍：读手柄 → 处理 A/B/RT → 下发速度/腿长 → 控制器 :meth:`step`。

        Raises:
            RuntimeError: 手柄未初始化（没调用 :meth:`open`）。
        """
        if self.pad is None:
            raise RuntimeError("手柄未初始化：先调用 open()")
        pad = self.pad.poll()
        self._last_pad = pad
        now = self._clock()

        # --- 掉线保护：手柄拔了/驱动崩了，别让机器人继续跑 ---------------
        if not pad.connected:
            if self._disconnected_since is None:
                self._disconnected_since = now
            elif now - self._disconnected_since >= self.pad_timeout:
                if self.controller.enabled:
                    self._log.warning("手柄掉线超过 %.1f s，自动停机", self.pad_timeout)
                    self.controller.disable()
            pad = replace(pad, vx=0.0, wz=0.0, leg_length=self.pad.leg_length_nominal)
        else:
            self._disconnected_since = None

        # --- A 启动 / B 关机 ------------------------------------------------
        if pad.start_pressed:
            self.controller.enable()
            self._log.info("A：启动（enable=1）")
            self._arm_warned = False
        if pad.stop_pressed:
            self.controller.disable()
            self._log.warning("B：停机（enable=0，零力矩）")

        # --- RT 跳跃：只发“请求”，三阶段轨迹由控制器状态机推进 --------------
        if pad.jump_pressed and self.jump is not None:
            if self.jump.accepts(now, self._jump_requested):
                if self._request_jump():
                    self._jump_requested = now
                    self._log.info("RT：跳跃请求已接受（三阶段状态机接管腿长参考）")
                else:
                    self._log.info("RT：跳跃请求被忽略（正在跳、冷却中或后端不支持）")
            else:
                self._log.debug("RT：去抖，忽略这次上升沿")

        # --- 速度 / 腿长 ----------------------------------------------------
        self.controller.set_command(vx=pad.vx, wz=pad.wz, leg_length=pad.leg_length)

        control = self.controller.step()
        jumping = bool(getattr(control, "jump_phase", 0))
        self._last_jumping = jumping
        arm_warned = self._check_arm(control)
        return TeleopStep(pad=pad, control=control, jumping=jumping, arm_warned=arm_warned)

    def _check_arm(self, control: ControlStep) -> bool:
        """已要求使能但固件还没 arm 时，打一条一次性提示（多半是 PS2 总开关没按）。"""
        if self._arm_warned or not self.controller.enabled or not control.sent:
            return False
        state = control.state
        if state is None or state.armed or state.ps2_start:
            return False
        self._arm_warned = True
        self._log.warning(
            "上位机已 enable，但固件还没 arm（status 的 ARMED=0）：若固件按 "
            "CHASSIS_ARM_FROM_HOST=0 编译，请先按 PS2 的 ○；否则把 "
            "wheelleg_rl/APP/chassis.h 的 CHASSIS_ARM_FROM_HOST 改成 1 重新编译"
        )
        return True

    def run(self, duration: float | None = None) -> None:
        """按 ``poll_dt`` 实时跑遥控，直到 ``duration`` 到点或 Ctrl-C；退出前必定停机。

        Args:
            duration: 运行时长 [s]；``None`` = 一直跑（Ctrl-C 退出）。
        """
        started = self._clock()
        deadline = started
        try:
            while True:
                if duration is not None and self._clock() - started >= duration:
                    break
                self.step()
                deadline += self.poll_dt
                remaining = deadline - self._clock()
                if remaining > 0.0:
                    time.sleep(remaining)
                else:  # 超时了：重新对齐，不补跑
                    deadline = self._clock()
        except KeyboardInterrupt:
            self._log.info("遥控被用户中断")
        finally:
            self.close()

    # -- 只读信息 ------------------------------------------------------------
    def _request_jump(self) -> bool:
        """把一次跳跃请求转给控制器；后端没有该接口时提示一次并返回 ``False``。

        ``WheelLegController`` 有 ``request_jump()``；``src/core/sim.py`` 的
        ``SimRobotAdapter`` 这类只实现 ``enable/disable/stand/set_command/step``
        的后端没有，RT 在它们上面就是空操作，而不是 AttributeError。
        """
        request = getattr(self.controller, "request_jump", None)
        if request is None:
            if not self._no_jump_support:
                self._no_jump_support = True
                self._log.info(
                    "%s 没有 request_jump()：这个后端不支持跳跃，RT 被忽略",
                    type(self.controller).__name__,
                )
            return False
        return bool(request())

    @property
    def pad_state(self) -> JoystickState:
        """最近一次手柄读数。"""
        return self._last_pad

    @property
    def jumping(self) -> bool:
        """上一次 :meth:`step` 时控制器是否正在跳跃（相位非 0）。"""
        return self._last_jumping

    def command(self) -> Command:
        """控制器当前实际生效的指令（跳跃期间是状态机的参考腿长）。"""
        effective = getattr(self.controller, "effective_command", None)
        return self.controller.command if effective is None else effective


# =============================================================================
# 命令行入口：python -m ctrl.joystick --port COM3
# =============================================================================
def _build_parser():
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m ctrl.joystick",
        description="Xbox 手柄遥控轮腿机器人（A 启动 / B 停机 / RT 跳跃）。"
        "不带 --port 时只读手柄，用来核对轴号与方向。",
    )
    parser.add_argument("--port", help='STM32 的串口，例如 "COM3"、"/dev/ttyACM0"；省略 = 只看手柄')
    parser.add_argument("--index", type=int, default=0, help="用第几个手柄（默认 0）")
    parser.add_argument("--checkpoint", default=None, help="策略 checkpoint（默认用 model_2997.pt）")
    parser.add_argument(
        "--profile",
        choices=("auto", "legacy", "current"),
        default="auto",
        help="部署档位：auto（默认）按 checkpoint 观测维数自动选 39→legacy / 42→current，"
        "也可强制 legacy / current（必须与 checkpoint 匹配）",
    )
    parser.add_argument("--vx-max", type=float, default=DEFAULT_VX_MAX, help="最大前进速度 m/s")
    parser.add_argument("--wz-max", type=float, default=DEFAULT_WZ_MAX, help="最大偏航角速度 rad/s")
    parser.add_argument("--deadzone", type=float, default=DEFAULT_DEADZONE, help="摇杆死区 0..1")
    parser.add_argument("--expo", type=float, default=0.0, help="摇杆三次曲线系数 0..1")
    parser.add_argument("--retry", type=float, default=0.5, help="手柄重试间隔 s")
    parser.add_argument("--no-jump", action="store_true", help="禁用 RT 跳跃")
    parser.add_argument(
        "--describe", action="store_true", help="打印手柄读数与映射后退出（不发指令）"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="打印调试日志")
    return parser


def main(argv: list[str] | None = None) -> int:
    """``python -m ctrl.joystick`` 的实现。返回进程退出码。"""
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    config = PadConfig(
        vx_max=args.vx_max,
        wz_max=args.wz_max,
        deadzone=args.deadzone,
        expo=args.expo,
        retry_interval=args.retry,
    )
    pad = XboxJoystick(args.index, config=config)
    try:
        # --describe 只是看一眼设备信息，别无限等；正常遥控时一直重试到插上手柄
        pad.open(retries=3 if args.describe else None)
    except KeyboardInterrupt:
        print("已取消")
        return 130
    except RuntimeError as exc:  # pygame 缺失 / 重试上限
        print(f"打开手柄失败：{exc}")
        return 2

    try:
        if args.describe or not args.port:
            print(pad.describe())
            if args.describe:
                return 0
            print("只读模式：Ctrl-C 退出（加 --port COMx 才会驱动机器人）")
            pad.watch()
            return 0

        from .wheelleg_ctrl import WheelLegController

        checkpoint = args.checkpoint
        robot = WheelLegController(
            args.port,
            profile=args.profile,
            **({} if checkpoint is None else {"checkpoint": checkpoint}),
        )
        robot.open()
        teleop = JoystickTeleop(robot, pad, jump=None if args.no_jump else JumpProfile())
        try:
            print(
                f"遥控已就绪：{robot.port}  手柄={pad.state.name or '?'}\n"
                f"部署档位：{robot.profile.name}（{robot.obs_dim} 维观测）\n"
                "A 启动 / B 停机 / RT 跳跃 / 左摇杆速度 / 右摇杆腿长 / Ctrl-C 退出"
            )
            teleop.run()
        finally:
            teleop.close()
            robot.close()
        return 0
    except KeyboardInterrupt:  # 只读模式 / 打开串口时按了 Ctrl-C
        print("\n已退出")
        return 130
    finally:
        pad.close()


if __name__ == "__main__":  # pragma: no cover - 手工运行
    raise SystemExit(main())
