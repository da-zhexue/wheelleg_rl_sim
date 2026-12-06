"""End-to-end controller tests with an injected fake link (no hardware).

The transport is a :class:`FakeLink` implementing the two methods the controller
uses (``read(n)`` / ``write(bytes)``), so the whole pipeline runs: frame bytes ->
RX thread -> incremental parser -> observation -> policy -> control frame, and
the frames the controller writes are decoded back and checked field by field.

A stub actor replaces the checkpoint here so the tests stay independent of
``src/ppo/logs`` (which is gitignored); ``test_policy.py`` covers the real one.
"""

from __future__ import annotations

import struct
import threading
import time

import numpy as np
import pytest

from ctrl import protocol as P
from ctrl.wheelleg_ctrl import (
    DEFAULT_CHECKPOINT,
    DEFAULT_KP_HIP,
    DEFAULT_KD_HIP,
    DEFAULT_LEG_LENGTH,
    HIP_SCALE,
    JUMP_COMPRESS,
    JUMP_EXTEND,
    JUMP_IDLE,
    LEG_LENGTH_RANGE,
    LEG_LENGTH_RANGE_LEGACY,
    LEGACY_HIP_SCALE,
    LEGACY_KD_HIP,
    LEGACY_KP_HIP,
    OBS_DIM,
    OBS_DIM_LEGACY,
    OBS_LAYOUT,
    OBS_LAYOUT_LEGACY,
    PROFILE_CURRENT,
    PROFILE_LEGACY,
    VX_RANGE,
    WZ_RANGE,
    Command,
    WheelLegController,
    build_observation,
    profile_for_obs_dim,
)
from ctrl.model import NOMINAL_LEG_LENGTH

STUB_ACTION = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6], dtype=np.float32)


# =============================================================================
# Fakes
# =============================================================================


class FakeLink:
    """Minimal stand-in for ``serial.Serial``."""

    def __init__(self) -> None:
        self._rx = bytearray()
        self._lock = threading.Lock()
        self.writes: list[bytes] = []
        self.fail_write = False
        self.closed = False

    def feed(self, data: bytes) -> None:
        with self._lock:
            self._rx += data

    def read(self, size: int) -> bytes:
        with self._lock:
            chunk = bytes(self._rx[:size])
            del self._rx[:size]
        return chunk

    def write(self, data: bytes) -> int:
        if self.fail_write:
            raise OSError("link is down")
        with self._lock:
            self.writes.append(bytes(data))
        return len(data)

    def close(self) -> None:
        self.closed = True

    # -- helpers -------------------------------------------------------------
    def last_command(self) -> P.RobotCommand:
        assert self.writes, "the controller did not write any frame"
        frames, rest = P.decode_frames(self.writes[-1])
        assert rest == b"", "the written frame does not end on a frame boundary"
        assert len(frames) == 1, f"expected one frame, got {len(frames)}"
        return P.RobotCommand.from_payload(frames[0].payload)


class StubActor:
    """Deterministic stand-in for :class:`ctrl.policy.ActorPolicy`."""

    def __init__(self, action=None, obs_dim: int = OBS_DIM) -> None:
        self.action = (
            STUB_ACTION.copy() if action is None else np.asarray(action, np.float32)
        )
        self.obs_dim = obs_dim
        self.calls: list[np.ndarray] = []

    def __call__(self, obs) -> np.ndarray:
        self.calls.append(np.array(obs, copy=True))
        return self.action.copy()


def make_state(**overrides) -> P.RobotState:
    """A non-trivial but finite state frame."""
    state = P.RobotState(
        tick_ms=1234,
        seq=1,
        cmd_seq=0,
        status=P.STATUS_USB_READY | P.STATUS_ENABLED,
        error=0,
        q_hip=np.array([0.01, -0.02, 0.03, -0.04], np.float32),
        dq_hip=np.array([0.5, -0.5, 0.4, -0.4], np.float32),
        dq_wheel=np.array([2.0, -3.0], np.float32),
        tau_hip=np.array([0.01, -0.02, 0.03, -0.04], np.float32),
        tau_wheel=np.array([0.05, -0.06], np.float32),
        pitch=0.02,
        roll=-0.01,
        pitch_rate=0.1,
        roll_rate=-0.1,
        yaw_rate=0.05,
        acc_b=np.array([0.01, 0.02, 9.81], np.float32),
        v_body=np.array([0.2, 0.01], np.float32),
        kp_hip=40.0,
        kd_hip=0.3,
    )
    for key, value in overrides.items():
        setattr(state, key, value)
    return state


def push(link: FakeLink, state: P.RobotState, seq: int | None = None) -> None:
    link.feed(P.encode_frame(P.CMD_ID_STATE, state.seq if seq is None else seq,
                             state.to_payload()))


def wait_for_state(ctrl: WheelLegController, timeout: float = 1.0) -> P.RobotState:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = ctrl.state
        if state is not None:
            return state
        time.sleep(0.002)
    raise AssertionError("no state frame reached the controller")


def wait_for_seq(
    ctrl: WheelLegController, seq: int, timeout: float = 1.0
) -> P.RobotState:
    """Block until the controller has published the state frame with ``seq``."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = ctrl.state
        if state is not None and state.seq == seq:
            return state
        time.sleep(0.002)
    raise AssertionError(f"state frame seq={seq} never reached the controller")


@pytest.fixture
def harness():
    link = FakeLink()
    actor = StubActor()
    ctrl = WheelLegController("COM3", link=link, actor=actor)
    yield ctrl, link, actor
    ctrl.close()


@pytest.fixture
def live(harness):
    """Controller open, enabled, with one state frame received."""
    ctrl, link, actor = harness
    ctrl.open()
    push(link, make_state())
    wait_for_state(ctrl)
    ctrl.enable()
    return ctrl, link, actor


# =============================================================================
# Happy path
# =============================================================================


def test_control_frame_matches_the_action(live):
    ctrl, link, _ = live
    step = ctrl.step()

    assert step.sent is True
    assert step.reason == "ok"
    command = link.last_command()
    assert command.enable == 1
    assert command.mode == 0
    assert command.kp_hip == pytest.approx(DEFAULT_KP_HIP)
    assert command.kd_hip == pytest.approx(DEFAULT_KD_HIP, abs=1e-6)
    # q_hip = home (0.0) + hip_scale * a[:4], tau_wheel = wheel_scale * a[4:]
    np.testing.assert_allclose(command.q_hip, HIP_SCALE * STUB_ACTION[:4], atol=1e-7)
    np.testing.assert_allclose(command.tau_wheel, STUB_ACTION[4:], atol=1e-7)
    np.testing.assert_allclose(step.q_target, HIP_SCALE * step.action[:4], atol=1e-7)
    np.testing.assert_allclose(step.tau_wheel, step.action[4:6], atol=1e-7)


def test_observation_shape_dtype_and_finiteness(live):
    ctrl, _, _ = live
    step = ctrl.step()
    assert step.obs.shape == (OBS_DIM,)
    assert step.obs.dtype == np.float32
    assert np.all(np.isfinite(step.obs))
    assert ctrl.obs.shape == (OBS_DIM,)
    assert ctrl.action.shape == (6,)
    assert ctrl.obs_dim == OBS_DIM


def test_observation_matches_build_observation(live):
    ctrl, _, _ = live
    step = ctrl.step()
    expected = build_observation(ctrl.state, np.zeros(6, np.float32), Command())
    np.testing.assert_allclose(step.obs, expected, atol=1e-6)


def test_state_frame_fields_reach_the_observation(live):
    ctrl, _, actor = live
    step = ctrl.step()
    state = step.state
    obs = step.obs
    assert obs[8] == pytest.approx(2.0 * state.pitch, abs=1e-6)
    assert obs[9] == pytest.approx(0.2 * state.pitch_rate, abs=1e-6)
    assert obs[10] == pytest.approx(2.0 * state.roll, abs=1e-6)
    assert obs[11] == pytest.approx(0.2 * state.roll_rate, abs=1e-6)
    assert obs[12] == pytest.approx(0.5 * state.yaw_rate, abs=1e-6)
    np.testing.assert_allclose(obs[13:16], [state.v_body[0], state.v_body[1], 0.0])
    np.testing.assert_allclose(obs[16:20], 2.0 * state.q_hip)
    np.testing.assert_allclose(obs[30:36], np.zeros(6))  # no previous action yet
    # default command = the 0.070 stance, as a scaled offset from NOMINAL_LEG_LENGTH
    np.testing.assert_allclose(
        obs[36:39], [0.0, 0.0, 100.0 * (DEFAULT_LEG_LENGTH - NOMINAL_LEG_LENGTH)],
        rtol=1e-6,
    )
    assert obs[20:30].shape == (10,)
    # no jump, no firmware airborne bits -> the three new dims are zero
    np.testing.assert_allclose(obs[39:42], np.zeros(3))


def test_previous_action_populates_the_actions_term(live):
    ctrl, _, actor = live
    first = ctrl.step()
    second = ctrl.step()
    np.testing.assert_allclose(second.obs[30:36], first.action, atol=1e-7)
    np.testing.assert_allclose(first.action, STUB_ACTION, atol=1e-7)
    third = ctrl.step()
    np.testing.assert_allclose(third.obs[30:36], second.action, atol=1e-7)


def test_command_term_tracks_set_command(live):
    ctrl, _, _ = live
    ctrl.set_command(vx=0.3, wz=-0.4, leg_length=0.0600)
    step = ctrl.step()
    np.testing.assert_allclose(
        step.obs[36:39],
        [2.0 * 0.3, 1.5 * -0.4, 100.0 * (0.0600 - NOMINAL_LEG_LENGTH)],
        atol=1e-5,
    )


def test_control_sequence_number_increments(live):
    ctrl, link, _ = live
    ctrl.step()
    first = link.last_command()
    ctrl.step()
    second = link.last_command()
    assert second.seq == first.seq + 1
    # frame seq is the low byte of the payload seq
    frames, _ = P.decode_frames(link.writes[-1])
    assert frames[0].seq == second.seq & 0xFF


def test_frames_are_well_formed_on_the_wire(live):
    ctrl, link, _ = live
    ctrl.step()
    frame = link.writes[-1]
    assert len(frame) == 9 + P.CTRL_PAYLOAD_LEN
    assert frame[0] == P.SOF
    assert struct.unpack("<H", frame[1:3])[0] == P.CTRL_PAYLOAD_LEN
    assert frame[4] == P.crc8(frame[0:4])
    assert struct.unpack("<H", frame[5:7])[0] == P.CMD_ID_CTRL
    assert P.verify_crc16(frame)


# =============================================================================
# Gating / safety
# =============================================================================


def test_no_state_means_no_enable(harness):
    ctrl, link, _ = harness
    ctrl.open()
    ctrl.enable()
    step = ctrl.step()
    assert step.reason == "no_state"
    assert step.sent is False
    assert step.state is None
    command = link.last_command()
    assert command.enable == 0
    np.testing.assert_allclose(command.q_hip, np.zeros(4))
    np.testing.assert_allclose(command.tau_wheel, np.zeros(2))


def test_disabled_means_no_enable_but_still_heartbeats(harness):
    ctrl, link, actor = harness
    ctrl.open()
    push(link, make_state())
    wait_for_state(ctrl)
    step = ctrl.step()
    assert step.reason == "disabled"
    assert step.sent is False
    assert link.last_command().enable == 0
    assert actor.calls == []  # the policy is not even evaluated
    assert link.writes != []


def test_stale_state_disables_the_command(harness):
    link = FakeLink()
    actor = StubActor()
    ctrl = WheelLegController("COM3", link=link, actor=actor, cmd_timeout=0.03)
    try:
        ctrl.open()
        push(link, make_state())
        wait_for_state(ctrl)
        ctrl.enable()
        fresh = ctrl.step()
        assert fresh.reason == "ok" and fresh.sent is True
        assert link.last_command().enable == 1

        time.sleep(0.06)  # > cmd_timeout, no new frame arrives
        stale = ctrl.step()
        assert stale.reason == "stale_state"
        assert stale.sent is False
        assert link.last_command().enable == 0
        np.testing.assert_allclose(link.last_command().tau_wheel, np.zeros(2))

        # a new frame re-arms the controller
        push(link, make_state(seq=2))
        deadline = time.monotonic() + 1.0
        while ctrl.diagnostics()["state_seq"] == 1 and time.monotonic() < deadline:
            time.sleep(0.002)
        again = ctrl.step()
        assert again.reason == "ok" and again.sent is True
    finally:
        ctrl.close()


def test_manual_disable_stops_the_command(live):
    ctrl, link, _ = live
    assert ctrl.step().sent is True
    ctrl.disable()
    assert ctrl.enabled is False
    assert link.last_command().enable == 0  # disable frame is sent immediately
    assert ctrl.step().sent is False


def test_disable_clears_the_action_history(live):
    ctrl, _, _ = live
    ctrl.step()
    ctrl.disable()
    ctrl.enable()
    step = ctrl.step()
    np.testing.assert_allclose(step.obs[30:36], np.zeros(6), atol=1e-7)


def test_non_finite_state_raises(live):
    ctrl, link, _ = live
    nan_state = make_state(seq=7, pitch=float("nan"))
    push(link, nan_state)
    deadline = time.monotonic() + 1.0
    while ctrl.diagnostics()["state_seq"] != 7 and time.monotonic() < deadline:
        time.sleep(0.002)
    with pytest.raises(ValueError, match="non-finite observation"):
        ctrl.step()
    # the firmware is told to stop before the error reaches the caller
    assert link.last_command().enable == 0
    assert ctrl.diagnostics()["frames_tx"] >= 1


def test_write_error_is_reported(live):
    ctrl, link, _ = live
    link.fail_write = True
    step = ctrl.step()
    assert step.reason == "write_error"
    assert step.sent is False
    assert ctrl.diagnostics()["tx_errors"] == 1


# =============================================================================
# calibration
# =============================================================================


def test_calibrate_flags_the_next_three_frames(live):
    ctrl, link, _ = live
    ctrl.step()
    assert link.last_command().flags == 0
    ctrl.calibrate()
    flags = []
    for _ in range(4):
        ctrl.step()
        flags.append(link.last_command().flags)
    assert flags == [P.FLAG_CALIBRATE, P.FLAG_CALIBRATE, P.FLAG_CALIBRATE, 0]
    assert ctrl.diagnostics()["calibrate_frames_left"] == 0


# =============================================================================
# commands
# =============================================================================


def test_set_command_clamps_to_the_training_ranges(harness):
    ctrl, _, _ = harness
    ctrl.set_command(vx=5.0, wz=-9.0, leg_length=1.0)
    assert ctrl.command.vx == pytest.approx(VX_RANGE[1])
    assert ctrl.command.wz == pytest.approx(WZ_RANGE[0])
    assert ctrl.command.leg_length == pytest.approx(LEG_LENGTH_RANGE[1])

    ctrl.set_command(vx=-5.0, wz=9.0, leg_length=0.0)
    assert ctrl.command.vx == pytest.approx(VX_RANGE[0])
    assert ctrl.command.wz == pytest.approx(WZ_RANGE[1])
    assert ctrl.command.leg_length == pytest.approx(LEG_LENGTH_RANGE[0])


def test_set_command_keeps_omitted_fields(harness):
    ctrl, _, _ = harness
    ctrl.set_command(vx=0.2, wz=0.3, leg_length=0.061)
    ctrl.set_command(wz=-0.5)
    assert ctrl.command.vx == pytest.approx(0.2)
    assert ctrl.command.wz == pytest.approx(-0.5)
    assert ctrl.command.leg_length == pytest.approx(0.061)


def test_stand_resets_the_command(harness):
    ctrl, _, _ = harness
    ctrl.set_command(vx=0.4, wz=0.7, leg_length=0.090)
    ctrl.stand()
    assert ctrl.command.vx == 0.0
    assert ctrl.command.wz == 0.0
    assert ctrl.command.leg_length == pytest.approx(DEFAULT_LEG_LENGTH)


def test_set_command_rejects_non_finite(harness):
    ctrl, _, _ = harness
    with pytest.raises(ValueError):
        ctrl.set_command(vx=float("nan"))
    with pytest.raises(ValueError):
        ctrl.set_command(leg_length=float("inf"))


def test_training_ranges_match_the_parkour_task():
    """The command ranges/gains are the parkour task's (``tasks/kinematics.py``,
    ``env_cfg.HIP_*``), not the legacy 0.0572-0.0654 m run."""
    assert VX_RANGE == (-0.5, 0.5)
    assert WZ_RANGE == (-0.8, 0.8)
    assert LEG_LENGTH_RANGE == (0.060, 0.100)
    assert DEFAULT_LEG_LENGTH == 0.070
    assert HIP_SCALE == 0.55
    assert (DEFAULT_KP_HIP, DEFAULT_KD_HIP) == (120.0, 0.4)


def test_the_two_profiles_hold_the_two_training_runs_values():
    """Current = parkour run, legacy = the published 39-dim ``model_2997.pt`` run."""
    assert PROFILE_CURRENT.obs_dim == OBS_DIM == 42
    assert PROFILE_CURRENT.hip_scale == HIP_SCALE == 0.55
    assert (PROFILE_CURRENT.kp_hip, PROFILE_CURRENT.kd_hip) == (120.0, 0.4)
    assert PROFILE_CURRENT.leg_length_range == LEG_LENGTH_RANGE
    assert PROFILE_CURRENT.default_leg_length == DEFAULT_LEG_LENGTH
    assert PROFILE_CURRENT.jump and PROFILE_CURRENT.jump_obs
    assert PROFILE_CURRENT.airborne_obs

    assert PROFILE_LEGACY.obs_dim == OBS_DIM_LEGACY == 39
    assert PROFILE_LEGACY.hip_scale == LEGACY_HIP_SCALE == 0.35
    assert (PROFILE_LEGACY.kp_hip, PROFILE_LEGACY.kd_hip) == (
        LEGACY_KP_HIP,
        LEGACY_KD_HIP,
    ) == (40.0, 0.3)
    assert PROFILE_LEGACY.leg_length_range == LEG_LENGTH_RANGE_LEGACY
    assert LEG_LENGTH_RANGE_LEGACY == pytest.approx(
        (NOMINAL_LEG_LENGTH - 0.0012, NOMINAL_LEG_LENGTH + 0.007), abs=1e-12
    )
    assert PROFILE_LEGACY.default_leg_length == NOMINAL_LEG_LENGTH
    assert not PROFILE_LEGACY.jump
    assert not PROFILE_LEGACY.jump_obs and not PROFILE_LEGACY.airborne_obs

    # the legacy layout is exactly the first 39 dims of the current one
    assert OBS_LAYOUT_LEGACY == OBS_LAYOUT[: len(OBS_LAYOUT_LEGACY)]
    assert OBS_LAYOUT_LEGACY[-1] == (36, 39, "command", 1.0)
    assert profile_for_obs_dim(39) is PROFILE_LEGACY
    assert profile_for_obs_dim(42) is PROFILE_CURRENT
    with pytest.raises(ValueError, match="39.*42|42.*39"):
        profile_for_obs_dim(35)


def test_nominal_leg_length_is_only_the_observation_offset():
    """0.058434746 must stay: it is the offset inside the observation, not a stance."""
    assert NOMINAL_LEG_LENGTH == pytest.approx(0.058434746, abs=1e-12)
    assert NOMINAL_LEG_LENGTH != pytest.approx(DEFAULT_LEG_LENGTH)


# =============================================================================
# jump state machine through the controller
# =============================================================================


def test_request_jump_drives_the_command_term_and_phase(live):
    ctrl, _, _ = live
    ctrl.set_command(leg_length=DEFAULT_LEG_LENGTH)
    before = ctrl.step()
    assert before.jump_phase == JUMP_IDLE
    assert before.command.leg_length == pytest.approx(DEFAULT_LEG_LENGTH)
    np.testing.assert_allclose(before.obs[39:42], np.zeros(3))

    assert ctrl.request_jump() is True
    step = ctrl.step()
    # First tick always reports the crouch reference (the training task computes
    # the reference before advancing the phase, and so does this machine).
    crouch = DEFAULT_LEG_LENGTH + ctrl.jump.cfg.compress_delta
    assert step.command.leg_length == pytest.approx(crouch)
    assert step.obs[38] == pytest.approx(
        100.0 * (crouch - NOMINAL_LEG_LENGTH), rel=1e-6
    )
    assert step.jump_phase in (JUMP_COMPRESS, JUMP_EXTEND)
    assert step.obs[39] == pytest.approx(step.jump_phase / 3.0)
    # the operator's setpoint is untouched, and a second request is ignored
    assert ctrl.command.leg_length == pytest.approx(DEFAULT_LEG_LENGTH)
    assert ctrl.request_jump() is False


def test_jump_returns_to_the_user_command_and_cools_down(live):
    ctrl, _, _ = live
    ctrl.set_command(vx=0.1, leg_length=0.080)
    assert ctrl.request_jump() is True
    for _ in range(40):  # 0.4 s at the nominal 10 ms tick
        step = ctrl.step()
    assert step.jump_phase == JUMP_IDLE
    assert step.command.leg_length == pytest.approx(0.080)
    assert step.obs[39] == pytest.approx(0.0)
    assert ctrl.jump.jumps == 1
    assert ctrl.jump.cooldown > 0.0
    assert ctrl.request_jump() is False  # still cooling down


def test_disable_cancels_a_running_jump(live):
    ctrl, _, _ = live
    assert ctrl.request_jump() is True
    assert ctrl.step().jump_phase != JUMP_IDLE
    assert ctrl.jumping is True

    ctrl.disable()
    assert ctrl.jumping is False
    assert ctrl.jump.phase == JUMP_IDLE
    step = ctrl.step()  # disabled: heartbeats only, no phase advance
    assert step.command.leg_length == pytest.approx(ctrl.command.leg_length)


def test_airborne_bits_reach_the_observation_in_sim_leg_order(live):
    """Firmware bit7/8 are *physical* legs; sim "L" (obs[40]) is the physical right."""
    ctrl, link, _ = live
    # physical left off the ground (bit7 -> sim "R" -> obs[41])
    push(
        link,
        make_state(seq=8, status=P.STATUS_ENABLED | P.STATUS_LEFT_AIRBORNE),
    )
    state = wait_for_seq(ctrl, 8)
    assert state.airborne_left is True and state.airborne_right is False
    np.testing.assert_allclose(ctrl.step().obs[40:42], [0.0, 1.0])

    # physical right off the ground (bit8 -> sim "L" -> obs[40])
    push(
        link,
        make_state(seq=9, status=P.STATUS_ENABLED | P.STATUS_RIGHT_AIRBORNE),
    )
    state = wait_for_seq(ctrl, 9)
    assert state.airborne_left is False and state.airborne_right is True
    np.testing.assert_allclose(ctrl.step().obs[40:42], [1.0, 0.0])

    # both -> both flags, and diagnostics expose them
    push(
        link,
        make_state(
            seq=10,
            status=P.STATUS_ENABLED
            | P.STATUS_LEFT_AIRBORNE
            | P.STATUS_RIGHT_AIRBORNE,
        ),
    )
    wait_for_seq(ctrl, 10)
    np.testing.assert_allclose(ctrl.step().obs[40:42], [1.0, 1.0])
    assert ctrl.diagnostics()["airborne_left"] is True
    assert ctrl.diagnostics()["airborne_right"] is True


# =============================================================================
# legacy profile (the 39-dim model_2997.pt that already runs on the robot)
# =============================================================================


@pytest.fixture
def legacy_harness():
    """Controller driven by a 39-dim actor: the profile must be ``legacy``."""
    link = FakeLink()
    actor = StubActor(obs_dim=OBS_DIM_LEGACY)
    ctrl = WheelLegController("COM3", link=link, actor=actor)
    yield ctrl, link, actor
    ctrl.close()


@pytest.fixture
def legacy_live(legacy_harness):
    ctrl, link, actor = legacy_harness
    ctrl.open()
    push(link, make_state())
    wait_for_state(ctrl)
    ctrl.enable()
    return ctrl, link, actor


def test_legacy_actor_selects_the_legacy_profile(legacy_harness):
    ctrl, _, _ = legacy_harness
    assert ctrl.profile.name == "legacy"
    assert ctrl.profile.obs_dim == ctrl.obs_dim == OBS_DIM_LEGACY
    assert ctrl.kp_hip == pytest.approx(LEGACY_KP_HIP)
    assert ctrl.kd_hip == pytest.approx(LEGACY_KD_HIP)
    # the legacy run stands at the asset zero pose, not at 0.070 m
    assert ctrl.command.leg_length == pytest.approx(NOMINAL_LEG_LENGTH)
    assert ctrl.diagnostics()["profile"] == "legacy"
    assert ctrl.diagnostics()["obs_dim"] == OBS_DIM_LEGACY


def test_legacy_observation_is_39_dims_and_has_no_extra_terms(legacy_live):
    ctrl, link, _ = legacy_live
    step = ctrl.step()
    assert step.obs.shape == (OBS_DIM_LEGACY,)
    assert step.obs.shape == (39,)
    assert np.all(np.isfinite(step.obs))
    # no jump phase / airborne entries were appended
    assert step.jump_phase == JUMP_IDLE
    np.testing.assert_allclose(step.obs[36:39], [0.0, 0.0, 0.0])  # stand = 0 offset
    assert step.command.leg_length == pytest.approx(NOMINAL_LEG_LENGTH)
    # legacy action scale + gains go to the firmware
    command = link.last_command()
    assert command.kp_hip == pytest.approx(LEGACY_KP_HIP)
    assert command.kd_hip == pytest.approx(LEGACY_KD_HIP, abs=1e-6)
    np.testing.assert_allclose(
        command.q_hip, LEGACY_HIP_SCALE * step.action[:4], atol=1e-7
    )


def test_legacy_profile_clamps_to_the_old_leg_length_range(legacy_harness):
    ctrl, _, _ = legacy_harness
    ctrl.set_command(leg_length=0.090)
    assert ctrl.command.leg_length == pytest.approx(LEG_LENGTH_RANGE_LEGACY[1])
    ctrl.set_command(leg_length=0.050)
    assert ctrl.command.leg_length == pytest.approx(LEG_LENGTH_RANGE_LEGACY[0])
    ctrl.stand()
    assert ctrl.command.leg_length == pytest.approx(NOMINAL_LEG_LENGTH)


def test_legacy_profile_never_jumps(legacy_live):
    """The 39-dim policy has never seen a jump command: refuse it."""
    ctrl, _, _ = legacy_live
    assert ctrl.request_jump() is False
    step = ctrl.step()
    assert step.jump_phase == JUMP_IDLE
    assert step.command.leg_length == pytest.approx(ctrl.command.leg_length)
    assert ctrl.jump.jumps == 0


def test_build_observation_legacy_layout_matches_the_first_39_dims():
    state = make_state()
    action = np.zeros(6, dtype=np.float32)
    command = Command(leg_length=NOMINAL_LEG_LENGTH)
    legacy = build_observation(state, action, command, profile=PROFILE_LEGACY)
    current = build_observation(state, action, command, profile=PROFILE_CURRENT)
    assert legacy.shape == (OBS_DIM_LEGACY,)
    np.testing.assert_allclose(legacy, current[:OBS_DIM_LEGACY], atol=0)


def test_published_checkpoint_selects_the_legacy_profile(checkpoint):
    """The checkpoint that already runs on the robot must still be loadable."""
    ctrl = WheelLegController("COM3", checkpoint=checkpoint, link=FakeLink())
    try:
        assert ctrl.profile.name == "legacy"
        assert ctrl.obs_dim == OBS_DIM_LEGACY
        assert ctrl.actor.obs_dim == OBS_DIM_LEGACY
        assert ctrl.request_jump() is False
        obs = build_observation(
            P.RobotState(), np.zeros(6, np.float32), ctrl.command, profile=ctrl.profile
        )
        assert obs.shape == (39,)
        # auto-detected profile matches the explicit one
        explicit = WheelLegController(
            "COM3", checkpoint=checkpoint, link=FakeLink(), profile="legacy"
        )
        try:
            assert explicit.profile is PROFILE_LEGACY
        finally:
            explicit.close()
    finally:
        ctrl.close()


# =============================================================================
# link / thread behaviour
# =============================================================================


def test_rx_thread_reassembles_split_frames(harness):
    ctrl, link, _ = harness
    ctrl.open()
    frame = P.encode_frame(
        P.CMD_ID_STATE, 1, make_state(seq=42, pitch=0.123).to_payload()
    )
    link.feed(frame[:40])
    time.sleep(0.03)
    assert ctrl.state is None  # nothing complete yet
    link.feed(frame[40:])
    state = wait_for_state(ctrl)
    assert state.seq == 42
    assert state.pitch == pytest.approx(0.123, abs=1e-6)


def test_rx_thread_survives_garbage(harness):
    ctrl, link, _ = harness
    ctrl.open()
    link.feed(b"\x00\xa5\xff\xff\x01not-a-frame")
    push(link, make_state(seq=3))
    state = wait_for_state(ctrl)
    assert state.seq == 3
    diagnostics = ctrl.diagnostics()
    assert diagnostics["frames_rx"] == 1
    assert diagnostics["bad_length"] + diagnostics["crc8_errors"] >= 1


def test_close_sends_a_disable_frame_and_stops_the_thread(live):
    ctrl, link, _ = live
    ctrl.step()
    ctrl.close()
    assert link.last_command().enable == 0
    assert ctrl.diagnostics()["opened"] is False
    assert ctrl.enabled is False
    assert ctrl._thread is None  # noqa: SLF001 - the thread is a private detail
    # an injected link belongs to the caller, so the controller must not close it
    assert link.closed is False
    ctrl.close()  # idempotent


def test_context_manager_opens_and_closes(live):
    ctrl, link, _ = live
    assert ctrl._opened is True
    ctrl.__exit__(None, None, None)
    assert ctrl._opened is False
    assert link.last_command().enable == 0


def test_run_steps_and_always_disables(harness):
    ctrl, link, actor = harness
    ctrl.control_dt = 0.002
    ctrl.open()
    push(link, make_state())
    wait_for_state(ctrl)
    ctrl.enable()
    ctrl.run(duration=0.02)
    assert actor.calls, "run() never evaluated the policy"
    assert link.last_command().enable == 0
    assert ctrl.enabled is False
    frame_count = len(link.writes)
    assert frame_count > 2


def test_run_is_keyboard_interrupt_safe(harness, monkeypatch):
    ctrl, link, _ = harness
    ctrl.open()
    push(link, make_state())
    wait_for_state(ctrl)
    ctrl.enable()

    def interrupt():
        raise KeyboardInterrupt

    monkeypatch.setattr(ctrl, "step", interrupt)
    ctrl.run()  # must not raise
    assert link.last_command().enable == 0
    assert ctrl.enabled is False


# =============================================================================
# diagnostics / construction
# =============================================================================


def test_diagnostics_reports_the_link_and_parser(live):
    ctrl, link, _ = live
    ctrl.step()
    diagnostics = ctrl.diagnostics()
    for key in (
        "frames_rx",
        "frames_tx",
        "frames_tx_enabled",
        "crc_errors",
        "crc8_errors",
        "crc16_errors",
        "state_age",
        "policy_ms",
        "state_seq",
        "state_status",
        "last_reason",
    ):
        assert key in diagnostics, key
    assert diagnostics["crc_errors"] == (
        diagnostics["crc8_errors"] + diagnostics["crc16_errors"]
    )
    assert diagnostics["frames_rx"] >= 1
    assert diagnostics["frames_tx"] >= 1
    assert diagnostics["frames_tx_enabled"] >= 1
    assert diagnostics["state_age"] is not None and diagnostics["state_age"] >= 0.0
    assert diagnostics["policy_ms"] > 0.0
    assert diagnostics["last_reason"] == "ok"


def test_actor_with_an_unknown_obs_dim_is_rejected():
    with pytest.raises(ValueError, match=r"39.*42|\(39, 42\)"):
        WheelLegController("COM3", link=FakeLink(), actor=StubActor(obs_dim=35))


def test_explicit_profile_must_match_the_checkpoint():
    """Forcing the wrong profile cannot work, so it is an error, not a downgrade."""
    with pytest.raises(ValueError, match="profile"):
        WheelLegController(
            "COM3", link=FakeLink(), actor=StubActor(obs_dim=OBS_DIM), profile="legacy"
        )
    with pytest.raises(ValueError, match="unknown deployment profile"):
        WheelLegController("COM3", link=FakeLink(), actor=StubActor(), profile="parkour")


def test_construction_requires_a_policy():
    with pytest.raises(ValueError):
        WheelLegController("COM3", link=FakeLink(), checkpoint=None)


def test_invalid_timing_is_rejected():
    with pytest.raises(ValueError):
        WheelLegController("COM3", link=FakeLink(), actor=StubActor(), control_dt=-1.0)
    with pytest.raises(ValueError):
        WheelLegController("COM3", link=FakeLink(), actor=StubActor(), cmd_timeout=0.0)


def test_default_checkpoint_is_the_published_run_not_best_pt():
    """``best.pt`` in the same folder is a broken export (hips saturate at -1)."""
    assert DEFAULT_CHECKPOINT.name == "model_2997.pt"
    assert "2026-11-28_04-09-18_dm17e" in str(DEFAULT_CHECKPOINT)
    assert DEFAULT_CHECKPOINT.parent.parent.name == "wheelleg_ppo"
    assert DEFAULT_CHECKPOINT.parent.parent.name != "best.pt"


def test_open_without_pyserial_raises_a_clear_error(monkeypatch):
    """``import serial`` failing must not look like a wiring problem."""
    import builtins
    import sys

    monkeypatch.delitem(sys.modules, "serial", raising=False)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "serial":
            raise ImportError("no module named serial")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    ctrl = WheelLegController("COM3", actor=StubActor())  # no link -> serial
    with pytest.raises(RuntimeError, match="pip install pyserial"):
        ctrl.open()
