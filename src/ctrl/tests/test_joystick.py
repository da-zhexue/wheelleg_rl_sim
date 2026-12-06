"""Tests for the Xbox gamepad teleop (``ctrl.joystick``).

Everything runs without a real gamepad or pygame: ``XboxJoystick`` takes a
``backend=`` object that mimics the ``pygame.joystick`` surface, and
``JoystickTeleop`` takes an injectable ``clock=`` so the jump pulse and the
pad-disconnect timeout are testable in microseconds.

Run from the repository root::

    python -m pytest src/ctrl/tests/test_joystick.py -q
"""

from __future__ import annotations

import pytest

from ctrl.joystick import (
    DEFAULT_LEG_DOWN,
    DEFAULT_LEG_UP,
    DEFAULT_VX_MAX,
    DEFAULT_WZ_MAX,
    AxisMap,
    ButtonMap,
    JoystickTeleop,
    JoystickState,
    JumpProfile,
    PadConfig,
    XboxJoystick,
)
from ctrl.model import NOMINAL_LEG_LENGTH
from ctrl.wheelleg_ctrl import (
    DEFAULT_LEG_LENGTH,
    HIP_SCALE,
    JUMP_COMPRESS,
    PROFILE_LEGACY,
    Command,
    ControlStep,
)

# =============================================================================
# Fakes
# =============================================================================


class FakeBackend:
    """Scripted stand-in for ``PygameBackend``.

    ``counts`` is consumed one entry per ``init()`` call (the last value is
    sticky), which is how a hot-plugged pad appearing after N retries is
    modelled.
    """

    def __init__(
        self,
        counts: list[int] | None = None,
        axes: tuple[float, ...] = (0.0, 0.0, -1.0, 0.0, 0.0, -1.0),
        buttons: tuple[bool, ...] = (False,) * 10,
        name: str = "Xbox Wireless Controller",
    ) -> None:
        self._counts = list(counts) if counts is not None else [1]
        self.axes_value = tuple(axes)
        self.buttons_value = tuple(buttons)
        self.name_value = name
        self.inits = 0
        self.polls = 0
        self.opened_index: int | None = None
        self.closed = 0
        self.fail_open = False

    # -- JoystickBackend -----------------------------------------------------
    def init(self) -> None:
        self.inits += 1

    def count(self) -> int:
        if len(self._counts) > 1:
            return self._counts.pop(0)
        return self._counts[0]

    def open(self, index: int) -> None:
        if self.fail_open:
            raise OSError("device is busy")
        self.opened_index = index

    def close(self) -> None:
        self.closed += 1

    def poll(self) -> None:
        self.polls += 1

    def name(self) -> str:
        return self.name_value

    def axes(self) -> tuple[float, ...]:
        return self.axes_value

    def buttons(self) -> tuple[bool, ...]:
        return self.buttons_value

    # -- helpers -------------------------------------------------------------
    def set(
        self,
        *,
        axes: tuple[float, ...] | None = None,
        buttons: tuple[bool, ...] | None = None,
        disconnected: bool = False,
    ) -> None:
        if axes is not None:
            self.axes_value = tuple(axes)
        if buttons is not None:
            self.buttons_value = tuple(buttons)
        if disconnected:
            self.axes_value = ()
            self.buttons_value = ()


def make_pad(backend: FakeBackend, **kwargs) -> XboxJoystick:
    cfg = kwargs.pop("config", None) or PadConfig(retry_interval=0.0, retry_warn_every=1e9)
    pad = XboxJoystick(backend=backend, config=cfg, **kwargs)
    return pad.open()


class FakeClock:
    """Monotonic clock under test control."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += dt


class FakeController:
    """Records the calls ``JoystickTeleop`` makes on ``WheelLegController``."""

    def __init__(self) -> None:
        self.enabled = False
        self.enable_calls = 0
        self.disable_calls = 0
        self.commands: list[Command] = []
        self.steps = 0
        self.state = None
        self.jump_requests = 0
        self.request_jump_result = True
        self.jump_phase = 0
        self._command = Command()
        self._effective = Command()

    # -- API used by the teleop ---------------------------------------------
    def enable(self) -> None:
        self.enabled = True
        self.enable_calls += 1

    def disable(self) -> None:
        self.enabled = False
        self.disable_calls += 1

    def stand(self) -> None:
        self.set_command(vx=0.0, wz=0.0, leg_length=DEFAULT_LEG_LENGTH)

    def set_command(self, vx=None, wz=None, leg_length=None) -> None:
        cur = self._command
        self._command = Command(
            vx=cur.vx if vx is None else float(vx),
            wz=cur.wz if wz is None else float(wz),
            leg_length=cur.leg_length if leg_length is None else float(leg_length),
        )
        self.commands.append(self._command)

    def request_jump(self) -> bool:
        self.jump_requests += 1
        if self.request_jump_result:
            self.jump_phase = JUMP_COMPRESS
        return self.request_jump_result

    def step(self) -> ControlStep:
        self.steps += 1
        self._effective = self._command
        return ControlStep(
            t=0.0,
            state=self.state,
            obs=__import__("numpy").zeros(42, dtype="float32"),
            action=__import__("numpy").zeros(6, dtype="float32"),
            q_target=__import__("numpy").zeros(4, dtype="float32"),
            tau_wheel=__import__("numpy").zeros(2, dtype="float32"),
            sent=True,
            reason="ok",
            command=self._command,
            jump_phase=self.jump_phase,
        )

    @property
    def command(self) -> Command:
        return self._command

    @property
    def effective_command(self) -> Command:
        return self._effective


# =============================================================================
# 1. 初始化重试
# =============================================================================
class TestOpenRetry:
    def test_retries_until_the_pad_appears(self):
        backend = FakeBackend(counts=[0, 0, 0, 1])
        pad = XboxJoystick(backend=backend, config=PadConfig(retry_interval=0.0))
        assert not pad.opened
        pad.open()
        assert pad.opened
        assert backend.inits == 4          # 每次重试都重新 init 一次
        assert backend.opened_index == 0
        pad.close()

    def test_keeps_retrying_forever_by_default(self):
        backend = FakeBackend(counts=[0, 0, 0, 0, 0, 1])
        pad = XboxJoystick(backend=backend, config=PadConfig(retry_interval=0.0))
        pad.open()
        assert pad.opened
        assert backend.inits == 6

    def test_max_retries_raises_with_actionable_message(self):
        backend = FakeBackend(counts=[0])
        pad = XboxJoystick(
            backend=backend, config=PadConfig(retry_interval=0.0, max_retries=3)
        )
        with pytest.raises(RuntimeError, match="未检测到手柄"):
            pad.open()
        assert backend.inits == 3
        assert backend.closed >= 1

    def test_open_is_idempotent_and_close_repeatable(self):
        backend = FakeBackend()
        pad = make_pad(backend)
        pad.open()
        assert backend.inits == 1
        pad.close()
        pad.close()
        assert not pad.opened

    def test_open_failure_is_retried(self):
        backend = FakeBackend(counts=[1])
        backend.fail_open = True
        pad = XboxJoystick(
            backend=backend, config=PadConfig(retry_interval=0.0, max_retries=2)
        )
        with pytest.raises(RuntimeError):
            pad.open()

    def test_poll_before_open_raises(self):
        pad = XboxJoystick(backend=FakeBackend(), config=PadConfig(retry_interval=0.0))
        with pytest.raises(RuntimeError, match="open"):
            pad.poll()


# =============================================================================
# 2. 摇杆映射
# =============================================================================
NEUTRAL_AXES = (0.0, 0.0, -1.0, 0.0, 0.0, -1.0)
NEUTRAL_BUTTONS = (False,) * 10


class TestStickMapping:
    def _state(self, axes=None, buttons=None) -> JoystickState:
        backend = FakeBackend(
            axes=axes or NEUTRAL_AXES, buttons=buttons or NEUTRAL_BUTTONS
        )
        pad = make_pad(backend)
        try:
            return pad.poll()
        finally:
            pad.close()

    def test_neutral_is_zero(self):
        st = self._state()
        assert st.connected
        assert st.vx == 0.0
        assert st.wz == 0.0
        assert st.leg_length == pytest.approx(DEFAULT_LEG_LENGTH)

    @pytest.mark.parametrize(
        "axis, value, field, expected",
        [
            (1, -1.0, "vx", DEFAULT_VX_MAX),    # 左摇杆上 = 前进
            (1, +1.0, "vx", -DEFAULT_VX_MAX),   # 左摇杆下 = 后退
            (0, +1.0, "wz", -DEFAULT_WZ_MAX),   # 左摇杆右 = 右转（wz 为负）
            (0, -1.0, "wz", DEFAULT_WZ_MAX),    # 左摇杆左 = 左转（wz 为正）
        ],
    )
    def test_left_stick(self, axis, value, field, expected):
        axes = list(NEUTRAL_AXES)
        axes[axis] = value
        st = self._state(axes=tuple(axes))
        assert getattr(st, field) == pytest.approx(expected)

    def test_right_stick_controls_leg_length(self):
        up = list(NEUTRAL_AXES)
        up[4] = -1.0
        st = self._state(axes=tuple(up))
        assert st.leg_length == pytest.approx(DEFAULT_LEG_LENGTH + DEFAULT_LEG_UP)

        down = list(NEUTRAL_AXES)
        down[4] = +1.0
        st = self._state(axes=tuple(down))
        assert st.leg_length == pytest.approx(DEFAULT_LEG_LENGTH - DEFAULT_LEG_DOWN)

    def test_deadzone_suppresses_drift(self):
        axes = list(NEUTRAL_AXES)
        axes[0] = 0.05
        axes[1] = -0.05
        axes[4] = 0.05
        st = self._state(axes=tuple(axes))
        assert st.vx == 0.0
        assert st.wz == 0.0
        assert st.leg_length == pytest.approx(DEFAULT_LEG_LENGTH)

    def test_expo_curve_keeps_endpoints_and_shrinks_midrange(self):
        axes = list(NEUTRAL_AXES)
        axes[1] = -0.5
        linear = self._state(axes=tuple(axes)).vx

        backend = FakeBackend(axes=tuple(axes), buttons=NEUTRAL_BUTTONS)
        pad = XboxJoystick(
            backend=backend,
            config=PadConfig(retry_interval=0.0, expo=0.5),
        ).open()
        try:
            curved = pad.poll().vx
            backend.set(axes=(0.0, -1.0, -1.0, 0.0, 0.0, -1.0))
            full = pad.poll().vx
        finally:
            pad.close()
        assert abs(curved) < abs(linear)          # 曲线让小推杆更柔和
        assert full == pytest.approx(DEFAULT_VX_MAX)  # 满量程不变

    def test_inversion_flags(self):
        # 左摇杆上推（LY=-1）取反后等于“后退”；右摇杆下拉（RY=+1）取反后等于“站高”
        backend = FakeBackend(axes=(0.0, -1.0, -1.0, 0.0, +1.0, -1.0))
        pad = XboxJoystick(
            backend=backend,
            config=PadConfig(
                retry_interval=0.0,
                invert_left_y=True,
                invert_right_y=True,
            ),
        ).open()
        try:
            st = pad.poll()
        finally:
            pad.close()
        assert st.vx == pytest.approx(-DEFAULT_VX_MAX)
        assert st.leg_length == pytest.approx(DEFAULT_LEG_LENGTH + DEFAULT_LEG_UP)

    def test_custom_axis_map(self):
        # 例如某些 Linux 驱动把右摇杆放在 3/4 之外的轴号上
        backend = FakeBackend(axes=(0.0, 0.0, -1.0, -1.0, 0.0, -1.0))
        pad = XboxJoystick(
            backend=backend,
            axis_map=AxisMap(left_x=0, left_y=1, right_x=2, right_y=3,
                             trigger_left=None, trigger_right=5),
            config=PadConfig(retry_interval=0.0),
        ).open()
        try:
            st = pad.poll()
        finally:
            pad.close()
        assert st.leg_length == pytest.approx(DEFAULT_LEG_LENGTH + DEFAULT_LEG_UP)


# =============================================================================
# 3. 按键与边沿
# =============================================================================
class TestButtons:
    def _pad(self, buttons, axes=NEUTRAL_AXES) -> XboxJoystick:
        backend = FakeBackend(axes=axes, buttons=buttons)
        return make_pad(backend)

    @staticmethod
    def _press(index: int) -> tuple[bool, ...]:
        buttons = list(NEUTRAL_BUTTONS)
        buttons[index] = True
        return tuple(buttons)

    def test_a_is_start_and_only_fires_on_the_edge(self):
        pad = self._pad(self._press(0))
        try:
            first = pad.poll()
            second = pad.poll()
        finally:
            pad.close()
        assert first.a_down and first.start_pressed
        assert second.a_down and not second.start_pressed

    def test_b_is_stop(self):
        pad = self._pad(self._press(1))
        try:
            st = pad.poll()
        finally:
            pad.close()
        assert st.b_down and st.stop_pressed

    def test_rt_axis_fires_jump_once(self):
        axes = list(NEUTRAL_AXES)
        axes[5] = 0.9
        pad = self._pad(NEUTRAL_BUTTONS, axes=tuple(axes))
        try:
            first = pad.poll()
            second = pad.poll()
        finally:
            pad.close()
        assert first.rt_down and first.jump_pressed
        assert second.rt_down and not second.jump_pressed

    def test_rt_axis_resting_at_minus_one_is_not_pressed(self):
        st = self._pad(NEUTRAL_BUTTONS).poll()
        assert not st.rt_down

    def test_rt_as_button(self):
        pad = XboxJoystick(
            backend=FakeBackend(buttons=self._press(5)),
            button_map=ButtonMap(right_trigger=5),
            config=PadConfig(retry_interval=0.0),
        ).open()
        try:
            st = pad.poll()
        finally:
            pad.close()
        assert st.rt_down and st.jump_pressed

    def test_release_clears_the_edge(self):
        backend = FakeBackend(buttons=self._press(0))
        pad = make_pad(backend)
        try:
            pad.poll()
            backend.set(buttons=NEUTRAL_BUTTONS)
            released = pad.poll()
            pressed_again = None
            backend.set(buttons=self._press(0))
            pressed_again = pad.poll()
        finally:
            pad.close()
        assert not released.a_down and not released.start_pressed
        assert pressed_again.start_pressed


# =============================================================================
# 4. describe / watch
# =============================================================================
class TestDescriptions:
    def test_describe_mentions_device_axes_and_mapping(self):
        pad = make_pad(FakeBackend())
        try:
            text = pad.describe()
        finally:
            pad.close()
        assert "Xbox" in text
        assert "[0]" in text and "[5]" in text
        assert "LX=0" in text and "A=0" in text

    def test_describe_before_open(self):
        pad = XboxJoystick(backend=FakeBackend(), config=PadConfig(retry_interval=0.0))
        assert "未连接" in pad.describe()

    def test_state_describe_is_one_line(self):
        st = JoystickState(connected=True)
        assert st.describe().startswith("vx=")


# =============================================================================
# 5. 跳跃请求（轨迹在状态机里，见 test_jump.py）
# =============================================================================
class TestJumpProfile:
    def test_default_cooldown_matches_the_state_machine(self):
        assert JumpProfile().cooldown == pytest.approx(0.40)

    def test_accepts_the_first_request_and_respects_the_cooldown(self):
        jump = JumpProfile(cooldown=0.5)
        assert jump.accepts(10.0, None) is True        # 第一次请求
        assert jump.accepts(10.2, 10.0) is False       # 冷却中
        assert jump.accepts(10.5, 10.0) is True        # 冷却结束

    def test_no_leg_length_pulse_fields_are_left(self):
        """旧版的固定腿长脉冲（crouch/extend/recover/duration/delta）已经删掉。"""
        jump = JumpProfile()
        for gone in ("crouch", "extend", "recover", "duration", "delta"):
            assert not hasattr(jump, gone), gone


# =============================================================================
# 6. Teleop 桥
# =============================================================================
class TestTeleop:
    def _teleop(self, backend: FakeBackend, clock: FakeClock, **kwargs):
        pad = make_pad(backend)
        controller = FakeController()
        teleop = JoystickTeleop(controller, pad, clock=clock, **kwargs)
        return teleop, pad, controller

    def test_open_stands_and_disables(self):
        backend = FakeBackend()
        pad = make_pad(backend)
        controller = FakeController()
        controller.enabled = True
        JoystickTeleop(controller, pad, clock=FakeClock()).open()
        assert not controller.enabled
        assert controller.disable_calls >= 1
        assert controller.command.leg_length == pytest.approx(DEFAULT_LEG_LENGTH)

    def test_open_aligns_the_pad_leg_travel_with_the_profile(self):
        """legacy 档位的腿长命令只有 0.0572–0.0654 m，摇杆量程必须跟着缩。"""
        backend = FakeBackend()
        pad = make_pad(backend)
        controller = FakeController()
        controller.profile = PROFILE_LEGACY
        try:
            JoystickTeleop(controller, pad, clock=FakeClock()).open()
            assert pad.leg_length_nominal == pytest.approx(NOMINAL_LEG_LENGTH)
            assert pad.config.leg_up == pytest.approx(0.0070, rel=1e-6)
            assert pad.config.leg_down == pytest.approx(0.0012, rel=1e-6)
            # neutral stick -> the legacy stance, not 0.070 m
            assert pad.poll().leg_length == pytest.approx(NOMINAL_LEG_LENGTH)
            # full up / full down stay inside the legacy command range
            backend.set(axes=(0.0, 0.0, -1.0, 0.0, -1.0, -1.0))
            assert pad.poll().leg_length == pytest.approx(NOMINAL_LEG_LENGTH + 0.0070)
            backend.set(axes=(0.0, 0.0, -1.0, 0.0, 1.0, -1.0))
            assert pad.poll().leg_length == pytest.approx(NOMINAL_LEG_LENGTH - 0.0012)
        finally:
            pad.close()

    def test_open_leaves_a_controller_without_profile_alone(self):
        """``src/core`` 的仿真适配器没有 profile：摇杆量程保持默认。"""
        backend = FakeBackend()
        pad = make_pad(backend)
        controller = FakeController()
        JoystickTeleop(controller, pad, clock=FakeClock()).open()
        pad.close()
        assert pad.leg_length_nominal == pytest.approx(DEFAULT_LEG_LENGTH)
        assert pad.config.leg_up == pytest.approx(DEFAULT_LEG_UP)

    def test_a_enables_b_disables(self):
        clock = FakeClock()
        backend = FakeBackend(buttons=(True,) + (False,) * 9)   # A 按住
        teleop, pad, controller = self._teleop(backend, clock)
        try:
            teleop.step()
            assert controller.enabled and controller.enable_calls == 1

            backend.set(buttons=(False, True) + (False,) * 8)   # B
            teleop.step()
            assert not controller.enabled and controller.disable_calls >= 1
        finally:
            teleop.close()

    def test_sticks_reach_the_controller_command(self):
        clock = FakeClock()
        axes = (1.0, -1.0, -1.0, 0.0, -1.0, -1.0)   # 右转 + 前进 + 站高
        teleop, pad, controller = self._teleop(FakeBackend(axes=axes), clock)
        try:
            teleop.step()
        finally:
            teleop.close()
        cmd = controller.command
        assert cmd.vx == pytest.approx(DEFAULT_VX_MAX)
        assert cmd.wz == pytest.approx(-DEFAULT_WZ_MAX)
        assert cmd.leg_length == pytest.approx(DEFAULT_LEG_LENGTH + DEFAULT_LEG_UP)

    def test_rt_only_requests_a_jump_and_leaves_the_stick_command_alone(self):
        """RT 不再自己改腿长：只调一次 request_jump，摇杆指令原样下发。"""
        clock = FakeClock()
        teleop, pad, controller = self._teleop(FakeBackend(axes=NEUTRAL_AXES), clock)
        backend = pad._backend
        try:
            teleop.step()
            assert controller.jump_requests == 0
            base = controller.command.leg_length

            backend.set(axes=(0.0, 0.0, -1.0, 0.0, 0.0, 0.9))   # RT 踩下
            step = teleop.step()
            assert pad.state.jump_pressed
            assert controller.jump_requests == 1
            assert step.jumping is True                          # FakeController 进入压缩相位
            assert controller.command.leg_length == pytest.approx(base)  # 设定值没被改写

            # 按住不放没有新边沿 -> 不会重复请求
            clock.advance(0.5)
            teleop.step()
            assert controller.jump_requests == 1
        finally:
            teleop.close()

    def test_jump_request_is_debounced_by_the_profile(self):
        clock = FakeClock()
        teleop, pad, controller = self._teleop(
            FakeBackend(axes=NEUTRAL_AXES), clock, jump=JumpProfile(cooldown=1.0)
        )
        backend = pad._backend
        try:
            backend.set(axes=(0.0, 0.0, -1.0, 0.0, 0.0, 0.9))
            teleop.step()
            assert controller.jump_requests == 1
            controller.jump_phase = 0        # 假装状态机已经结束
            # 松手再按（新边沿），但还在 1 s 去抖窗口内 -> 不发请求
            backend.set(axes=NEUTRAL_AXES)
            teleop.step()
            clock.advance(0.2)
            backend.set(axes=(0.0, 0.0, -1.0, 0.0, 0.0, 0.9))
            teleop.step()
            assert controller.jump_requests == 1
            # 过窗口后再按 -> 发请求
            backend.set(axes=NEUTRAL_AXES)
            teleop.step()
            clock.advance(1.5)
            backend.set(axes=(0.0, 0.0, -1.0, 0.0, 0.0, 0.9))
            teleop.step()
            assert controller.jump_requests == 2
        finally:
            teleop.close()

    def test_a_rejected_request_is_not_counted_as_the_debounce_start(self):
        clock = FakeClock()
        teleop, pad, controller = self._teleop(FakeBackend(axes=NEUTRAL_AXES), clock)
        backend = pad._backend
        controller.request_jump_result = False
        try:
            backend.set(axes=(0.0, 0.0, -1.0, 0.0, 0.0, 0.9))
            step = teleop.step()
            assert controller.jump_requests == 1
            assert step.jumping is False
            # 状态机没接受（正在跳/冷却）：松手再按可以马上重试
            backend.set(axes=NEUTRAL_AXES)
            teleop.step()
            backend.set(axes=(0.0, 0.0, -1.0, 0.0, 0.0, 0.9))
            teleop.step()
            assert controller.jump_requests == 2
        finally:
            teleop.close()

    def test_jump_can_be_disabled(self):
        clock = FakeClock()
        teleop, pad, controller = self._teleop(
            FakeBackend(axes=(0.0, 0.0, -1.0, 0.0, 0.0, 0.9)), clock, jump=None
        )
        try:
            step = teleop.step()
        finally:
            teleop.close()
        assert not step.jumping
        assert controller.jump_requests == 0

    def test_backends_without_request_jump_do_not_crash(self):
        """``src/core/sim.py`` 的适配器没有 request_jump：RT 应当被忽略而不是报错。"""
        clock = FakeClock()
        teleop, pad, controller = self._teleop(FakeBackend(axes=NEUTRAL_AXES), clock)
        controller.request_jump = None  # type: ignore[assignment]
        backend = pad._backend
        try:
            backend.set(axes=(0.0, 0.0, -1.0, 0.0, 0.0, 0.9))
            step = teleop.step()
        finally:
            teleop.close()
        assert step.jumping is False
        assert teleop._no_jump_support is True  # noqa: SLF001 - 一次性提示的开关

    def test_pad_disconnect_zeroes_the_command_and_disables_after_timeout(self):
        clock = FakeClock()
        teleop, pad, controller = self._teleop(FakeBackend(), clock, pad_timeout=0.5)
        teleop.controller.enable()
        backend = pad._backend
        try:
            teleop.step()
            backend.set(disconnected=True)
            clock.advance(0.1)
            teleop.step()
            assert controller.command.vx == 0.0
            assert controller.enabled          # 还没到超时

            clock.advance(0.6)
            teleop.step()
            assert not controller.enabled      # 掉线超时自动停机
        finally:
            teleop.close()

    def test_arm_warning_fires_once_when_the_firmware_is_not_armed(self):
        clock = FakeClock()
        teleop, pad, controller = self._teleop(FakeBackend(), clock)

        class _State:
            armed = False
            ps2_start = False

        class _ControlStep:
            sent = True
            state = _State()

        controller.step = lambda: (_ControlStep())  # type: ignore[method-assign]
        controller.enabled = True
        try:
            assert teleop._check_arm(_ControlStep()) is True
            assert teleop._check_arm(_ControlStep()) is False   # 只提示一次
        finally:
            teleop.close()

    def test_no_arm_warning_when_firmware_armed(self):
        clock = FakeClock()
        teleop, pad, controller = self._teleop(FakeBackend(), clock)
        controller.enabled = True

        class _State:
            armed = True
            ps2_start = False

        class _ControlStep:
            sent = True
            state = _State()

        try:
            assert teleop._check_arm(_ControlStep()) is False
        finally:
            teleop.close()

    def test_run_stops_and_disables(self):
        clock = FakeClock()
        teleop, pad, controller = self._teleop(FakeBackend(), clock)
        controller.enabled = True
        teleop.poll_dt = 0.0
        teleop.run(duration=0.0)               # 立即退出
        assert not controller.enabled

    def test_step_before_open_raises(self):
        teleop = JoystickTeleop(FakeController(), None)
        with pytest.raises(RuntimeError, match="open"):
            teleop.step()


# =============================================================================
# 7. 与真实 WheelLegController 的端到端（假串口 + 假策略）
# =============================================================================
class TestTeleopWithRealController:
    """复用 ``test_controller`` 的 FakeLink/StubActor，验证遥控真的接到了协议上。"""

    def _fixture(self):
        tc = pytest.importorskip("test_controller")
        import numpy as np

        link = tc.FakeLink()
        controller = tc.WheelLegController("COM3", link=link, actor=tc.StubActor())
        controller.open()
        tc.push(link, tc.make_state())
        tc.wait_for_state(controller)
        return tc, link, controller, np

    def test_a_enables_and_the_frame_carries_the_action(self):
        tc, link, controller, np = self._fixture()
        backend = FakeBackend(
            axes=(0.0, -1.0, -1.0, 0.0, 0.0, -1.0),   # 左摇杆上推
            buttons=(True,) + (False,) * 9,            # A
        )
        pad = make_pad(backend)
        teleop = JoystickTeleop(controller, pad, clock=FakeClock())
        try:
            step = teleop.step()
            assert controller.enabled
            assert step.control.sent

            cmd = link.last_command()
            assert cmd.enable == 1
            assert cmd.q_hip == pytest.approx(HIP_SCALE * step.control.action[:4], abs=1e-6)
            assert cmd.tau_wheel == pytest.approx(step.control.action[4:6], abs=1e-6)
            assert cmd.kp_hip == pytest.approx(controller.kp_hip)
            assert cmd.kd_hip == pytest.approx(controller.kd_hip)
            # 左摇杆上推 → command 观测 [2*vx, 1.5*wz, ...] 的第一项同步变大
            assert step.control.obs[36] == pytest.approx(2.0 * DEFAULT_VX_MAX, abs=1e-5)
        finally:
            teleop.close()
        assert not controller.enabled
        assert link.last_command().enable == 0

    def test_rt_jump_moves_the_leg_length_command_term(self):
        tc, link, controller, np = self._fixture()
        clock = FakeClock()
        backend = FakeBackend(buttons=(True,) + (False,) * 9)   # 先按 A 使能
        pad = make_pad(backend)
        teleop = JoystickTeleop(controller, pad, clock=clock)
        try:
            teleop.step()
            assert controller.enabled
            user_leg = controller.command.leg_length
            assert controller.jump_phase == 0  # 未跳时相位为 0

            backend.set(
                buttons=(False,) * 10,
                axes=(0.0, 0.0, -1.0, 0.0, 0.0, 0.9),           # 松开 A、踩 RT
            )
            step = teleop.step()
            assert step.jumping
            # 第一拍参考腿长 = 用户设定 - 10 mm（压缩），观测里折算成 100*Δ
            crouch = user_leg + controller.jump.cfg.compress_delta
            assert step.control.command.leg_length == pytest.approx(crouch)
            assert step.control.obs[38] == pytest.approx(
                100.0 * (crouch - NOMINAL_LEG_LENGTH), abs=1e-4
            )
            assert step.control.obs[39] == pytest.approx(step.control.jump_phase / 3.0)
            # 摇杆设定值本身没被改写
            assert controller.command.leg_length == pytest.approx(user_leg)
        finally:
            teleop.close()

    def test_b_stops_the_robot_through_the_protocol(self):
        tc, link, controller, np = self._fixture()
        backend = FakeBackend(buttons=(True,) + (False,) * 9)   # A
        pad = make_pad(backend)
        teleop = JoystickTeleop(controller, pad, clock=FakeClock())
        try:
            teleop.step()
            assert controller.enabled
            backend.set(buttons=(False, True) + (False,) * 8)   # B
            teleop.step()
            assert not controller.enabled
            assert link.last_command().enable == 0
        finally:
            teleop.close()
