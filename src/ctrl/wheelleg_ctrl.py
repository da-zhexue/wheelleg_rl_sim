"""Upper-computer (上位机) side of the wheel-leg PPO link.

``WheelLegController`` owns the USB virtual COM port of the STM32, turns the
200 Hz ``usb_vcp_state_t`` stream into the 42-dim observation the policy was
trained on, and sends a 40-byte ``usb_vcp_cmd_t`` at 100 Hz.  It is the only
class the upper layer needs::

    import sys; sys.path.insert(0, "<repo>/src")
    from ctrl import WheelLegController

    with WheelLegController("COM3") as robot:
        robot.stand()
        robot.calibrate()              # latch the hip zero pose (a few frames)
        robot.enable()
        robot.run(duration=10.0)       # 100 Hz control, disables on exit

    # or drive it yourself:
    robot.set_command(vx=0.3, wz=0.0, leg_length=0.070)
    robot.request_jump()               # one jump request, the state machine does the rest
    while True:
        step = robot.step()            # every 10 ms
        if not step.sent:
            print(step.reason)

Hardware can be replaced by ``link=`` (anything with ``read(n) -> bytes`` and
``write(bytes)``), which is how the test suite runs without a serial port;
``pyserial`` is imported lazily inside :meth:`WheelLegController.open` only.

Observation layout (42 dims = 39 base + 3 jump/airborne, ``obs_jump_contract.md``)
----------------------------------------------------------------------------------
The first 39 dims are unchanged: ``observations.py`` lists 35 because it counts
``joint_vel (6)``, but ``mdp.joint_vel_rel`` returns *all ten* joints (4 hips + 4
passive knees + 2 wheels), and the training run used that (35 + 4 = 39).  The
three new dims are **appended at the end** so the policy's first 39 inputs keep
their order and scale::

    idx    term              dim  scale   value
    0:2    leg_angle          2   2.0     body leg angle + pitch, per leg (L then R)
    2:4    leg_angle_rate     2   0.2     dleg_angle (no pitch rate)
    4:6    leg_length         2   100.0   L0 - NOMINAL_LEG_LENGTH
    6:8    leg_length_rate    2   2.0     dL0
    8      pitch              1   2.0     rad, nose-up positive
    9      pitch_rate         1   0.2     rad/s
    10     roll               1   2.0     rad, right-tilt positive
    11     roll_delta         1   0.2     roll rate, rad/s
    12     yaw_rate           1   0.5     rad/s, left-turn positive
    13:16  base_lin_vel       3   1.0     [v_forward, v_lateral, 0.0]
    16:20  joint_pos          4   2.0     q_hip (relative to the calibrated zero)
    20:30  joint_vel          10  0.1     all joints in model.joint_state order
    30:36  actions            6   1.0     previous clipped action
    36:39  command            3   1.0     [2*vx, 1.5*wz, 100*(L - L_nominal)]
    39     jump_phase         1   1/3     state machine phase: 0/1/2/3 -> 0, 1/3, 2/3, 1
    40     airborne_left      1   1.0     sim "L" leg off the ground (= physical right)
    41     airborne_right     1   1.0     sim "R" leg off the ground (= physical left)

The ``command`` observation already carries the jump reference leg length while a
jump is running (see :class:`JumpStateMachine`), so ``track_leg_length`` follows
the pulse without a separate reward term.

Two deployable checkpoints (``DeploymentProfile``)
--------------------------------------------------
The 42-dim layout above is the *current* one.  The already-trained 39-dim
``model_2997.pt`` stays deployable through :data:`PROFILE_LEGACY`: the
observation is exactly the 39 base dims, the action scale / gains / leg-length
command switch to the values that run trained with (0.35 rad, 40/0.3,
0.0572-0.0654 m, standing at :data:`NOMINAL_LEG_LENGTH`) and the jump machine is
disabled (that policy has never seen a jump command).  The profile is detected
from the checkpoint's observation size when it is loaded (``profile="auto"``);
``--profile legacy|current`` forces one and errors when it does not match.

A non-finite observation is a hard error (:class:`ValueError`): the firmware
must never receive garbage, and a single NaN would poison the whole rollout.

Coordinate frame / side naming
-----------------------------
Everything here stays in the **simulation's** frame and actuator order
``[hip_1, hip_2, hip_4, hip_3, wheel_1, wheel_2]`` (joints ``thigh_joint_1/2/4/3``,
``wheel_joint_1/2``): the firmware maps those to the real motors.  Note that the
sim's ``LEGS[0]`` ("L" in ``wheelleg_ppo``, ``wheel_joint_1``) is the robot's
**physical right** side per ``urdf/MuJoCo/robot/joint_directions.md`` -- the
labels are not physical sides, and nothing in this module compensates for that.
Consequently ``dq_wheel[0]``/``dq_wheel[1]`` of the state frame must be the sim
joint velocities of ``wheel_joint_1``/``wheel_joint_2`` (positive = forward
rolling for ``wheel_joint_1`` but *backward* for ``wheel_joint_2``), which is
what the ``joint_vel`` observation was trained on; they are used as-is.

Confirmed with the firmware (``wheelleg_rl``), so no host-side flip is needed:

* ``dq_wheel[0]`` <- VESC 0x19 (physical **right** wheel, forward rolling
  positive) and ``dq_wheel[1]`` <- VESC 0x1A (physical **left** wheel,
  backward rolling positive), i.e. ``obs[27]`` really is a mirrored-sign channel.
* hip/wheel targets go through the firmware's ``HIP_Q_DIR = {+1, +1, -1, -1}``
  and PPO index -> motor mapping ``[0x03, 0x01, 0x02, 0x04]`` (wheels
  ``[0x19, 0x1A]``), so this class always speaks the simulation frame and the
  physical left/right mapping lives only in ``APP/chassis.c``.
* ``q_hip`` arrives already zeroed (the firmware subtracts ``hip_zero[]``), and
  ``v_body[1]`` is 0 for now: there is no lateral sensor.

Checkpoint
----------
The default is the published run's final iteration, ``model_2997.pt``.
``best.pt`` in the same folder is a broken export (all four hip pre-activations
are large negatives, so the action saturates at -1 for every observation);
:func:`WheelLegController.__init__` warns instead of falling back to it.

Timing safety
-------------
``step()`` keeps sending frames when the robot is disabled or when the state
stream goes stale, but with ``enable = 0``; only a fresh state inside
``cmd_timeout`` (0.2 s, > 40 state frames at 200 Hz) produces an enabled frame.
``run()`` and ``close()`` always leave the robot disabled.  The firmware treats
``enable = 0`` as "zero torque" (hip damping is added by its own 200 ms
control-frame watchdog), and it has a frame timeout of its own, so this is a
second line of defence.  The ``enable = 0`` heartbeat also keeps the calibration
path alive: ``USB_VCP_FLAG_CALIBRATE`` is edge-detected and only honoured while
the PS2 master switch is off.

Jump
----
The action space has no "jump": the operator only asks for one with
:meth:`WheelLegController.request_jump` (RT on the pad, ``--jump`` on the command
line).  The three-phase machine (:class:`JumpStateMachine`, the numpy twin of
``src/ppo/wheelleg_ppo/tasks/jump.py``) then advances on the *measured* ``L0``
and publishes its reference leg length through ``Command.leg_length``, so the
policy is the one that actually pushes off.  It also publishes the phase in
``obs[39]`` and the two firmware airborne flags in ``obs[40:42]``.

The machine is relative to whatever leg length the operator commanded
(0.060–0.100 m), has a per-phase timeout (the firmware has none: safe
fall-through) and a 0.4 s cooldown between jumps.  All three phases of the
reference are allowed outside ``LEG_LENGTH_RANGE`` -- the extend pulse goes 22 mm
above the commanded height -- because that is what the training task does; the
*command* the operator sets is still clipped.  Under the legacy profile
``request_jump()`` always returns ``False``: that policy would only see an
out-of-distribution leg-length command.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import model
from .model import NOMINAL_LEG_LENGTH
from .policy import (
    ACTION_DIM,
    KNOWN_OBS_DIMS,
    OBS_DIM,
    OBS_DIM_LEGACY,
    ActorPolicy,
)
from .protocol import (
    CMD_ID_CTRL,
    CMD_ID_STATE,
    FLAG_CALIBRATE,
    ParserStats,
    RobotCommand,
    RobotState,
    decode_frames,
    encode_frame,
)

__all__ = [
    "DEFAULT_CHECKPOINT",
    "OBS_LAYOUT",
    "OBS_LAYOUT_LEGACY",
    "OBS_DIM",
    "OBS_DIM_LEGACY",
    "VX_RANGE",
    "WZ_RANGE",
    "LEG_LENGTH_RANGE",
    "LEG_LENGTH_RANGE_LEGACY",
    "DEFAULT_LEG_LENGTH",
    "DEFAULT_KP_HIP",
    "DEFAULT_KD_HIP",
    "HIP_SCALE",
    "LEGACY_HIP_SCALE",
    "LEGACY_KP_HIP",
    "LEGACY_KD_HIP",
    "WHEEL_SCALE",
    "DEFAULT_CMD_TIMEOUT",
    "CALIBRATE_FRAMES",
    "JUMP_IDLE",
    "JUMP_COMPRESS",
    "JUMP_EXTEND",
    "JUMP_RECOVER",
    "JUMP_PHASES",
    "JUMP_PHASE_NAMES",
    "JumpCfg",
    "JumpReference",
    "JumpStateMachine",
    "DeploymentProfile",
    "PROFILE_CURRENT",
    "PROFILE_LEGACY",
    "PROFILES",
    "profile_for_obs_dim",
    "Command",
    "ControlStep",
    "build_observation",
    "WheelLegController",
    "NOMINAL_LEG_LENGTH",
]

logger = logging.getLogger(__name__)

#: Default policy checkpoint: the final iteration of the published run.
#: ``best.pt`` next to it is a **broken export** (hips saturated at -1 for every
#: observation, so the robot would just fold up); do not fall back to it.
DEFAULT_CHECKPOINT: Path = (
    Path(__file__).resolve().parents[1]
    / "ppo"
    / "logs"
    / "wheelleg_ppo"
    / "2026-11-28_04-09-18_dm17e"
    / "model_2997.pt"
)

# -- action mapping (env_cfg.py: WheelLegActionCfg) ---------------------------
HIP_SCALE = 0.55
"""Hip position target for a unit action [rad] (``env_cfg.HIP_SCALE``).

0.55 rad covers the +-0.426 rad the four-bar needs between ``L0`` = 0.06 and
0.10 m, with a little headroom; the old 0.35 was sized for the 0.0572-0.0654 m
command range of the previous run.
"""
WHEEL_SCALE = 1.0
"""Wheel torque for a unit action [N*m] (``wheel_scale``)."""

# -- command ranges of the parkour task (``tasks/kinematics.py``) -------------
VX_RANGE = (-0.5, 0.5)
"""Forward velocity command range [m/s]."""
WZ_RANGE = (-0.8, 0.8)
"""Yaw-rate command range [rad/s]."""
DEFAULT_LEG_LENGTH = 0.070
"""Default / design leg length ``L0`` of the stance [m] (``DEFAULT_LEG_LENGTH``).

This is the *command* the robot stands at.  It is **not**
:data:`NOMINAL_LEG_LENGTH` (0.0584 m), which is only the offset the training task
subtracts from ``L0`` in the ``leg_length`` observation and command term.
"""
LEG_LENGTH_RANGE = (0.060, 0.100)
"""Virtual leg length command range [m] (``LEG_LENGTH_CMD_RANGE``)."""

# -- hip PD gains (``env_cfg.HIP_KP`` / ``HIP_KD``) ---------------------------
DEFAULT_KP_HIP = 120.0
"""Hip position gain the firmware runs [N*m/rad] (``HIP_KP``).

The deployed controller always sends it in the control frame; 120 N*m/rad is what
makes a 0.55 rad hip sweep actually track the ``L0`` transient of a jump.
"""
DEFAULT_KD_HIP = 0.4
"""Hip damping gain [N*m*s/rad] (``HIP_KD``); explicit damping, stability limit is
``2*J/dt`` (see ``env_cfg.HIP_KD``)."""

# -- legacy (39-dim ``model_2997.pt``) values --------------------------------
#: These are the values the published 39-dim run was trained with
#: (``env.yaml``: ``hip_scale=0.35``, ``kp=40``, ``kd=0.3``, leg-length command
#: 0.0572-0.0654 m).  :data:`PROFILE_LEGACY` uses them verbatim: the point of the
#: legacy profile is to run that exact policy unchanged.
LEGACY_HIP_SCALE = 0.35
"""Hip position target per unit action for the legacy profile [rad]."""
LEGACY_KP_HIP = 40.0
"""Hip position gain of the legacy profile [N*m/rad]."""
LEGACY_KD_HIP = 0.3
"""Hip damping gain of the legacy profile [N*m*s/rad]."""
LEG_LENGTH_RANGE_LEGACY = (NOMINAL_LEG_LENGTH - 0.0012, NOMINAL_LEG_LENGTH + 0.007)
"""Leg-length command range of the legacy profile [m]: 0.057234746 .. 0.065434746."""
DEFAULT_LEG_LENGTH_LEGACY = NOMINAL_LEG_LENGTH
"""Standing leg length of the legacy profile [m] (the asset zero pose)."""

# -- link / timing -----------------------------------------------------------
DEFAULT_CMD_TIMEOUT = 0.2
"""State age after which a control frame stops enabling the robot [s]."""
CONTROL_DT = 0.01
"""Nominal 100 Hz control period [s]."""
CALIBRATE_FRAMES = 3
"""Number of control frames that repeat ``USB_VCP_FLAG_CALIBRATE``."""
RX_CHUNK = 64
"""Bytes requested per read (one USB full-speed packet)."""
SERIAL_TIMEOUT = 0.005
"""pyserial read timeout [s]: short enough for a 100 Hz loop."""
EMPTY_READ_SLEEP = 0.0002
"""Pause after a read that returned no data, to avoid spinning a core."""
THREAD_JOIN_TIMEOUT = 1.0
"""How long ``close()`` waits for the receive thread [s]."""

#: Observation layout: ``(start, stop, term, scale)``, for documentation and for
#: the import-time consistency check in :func:`build_observation`.
OBS_LAYOUT: tuple[tuple[int, int, str, float], ...] = (
    (0, 2, "leg_angle", 2.0),
    (2, 4, "leg_angle_rate", 0.2),
    (4, 6, "leg_length", 100.0),
    (6, 8, "leg_length_rate", 2.0),
    (8, 9, "pitch", 2.0),
    (9, 10, "pitch_rate", 0.2),
    (10, 11, "roll", 2.0),
    (11, 12, "roll_delta", 0.2),
    (12, 13, "yaw_rate", 0.5),
    (13, 16, "base_lin_vel", 1.0),
    (16, 20, "joint_pos", 2.0),
    (20, 30, "joint_vel", 0.1),
    (30, 36, "actions", 1.0),
    (36, 39, "command", 1.0),
    (39, 40, "jump_phase", 1.0),
    (40, 41, "airborne_left", 1.0),
    (41, 42, "airborne_right", 1.0),
)

#: Legacy (39-dim) layout: the 14 base terms of :data:`OBS_LAYOUT` (0:39), without
#: the jump phase and the two airborne flags (``model_2997.pt`` was trained on this).
OBS_LAYOUT_LEGACY: tuple[tuple[int, int, str, float], ...] = OBS_LAYOUT[:14]

if OBS_LAYOUT[-1][1] != OBS_DIM:  # pragma: no cover - guards a future edit
    raise RuntimeError(
        f"observation layout covers {OBS_LAYOUT[-1][1]} dims, policy needs {OBS_DIM}"
    )
if OBS_LAYOUT_LEGACY[-1][1] != OBS_DIM_LEGACY:  # pragma: no cover - same guard
    raise RuntimeError(
        f"legacy observation layout covers {OBS_LAYOUT_LEGACY[-1][1]} dims, the "
        f"legacy policy needs {OBS_DIM_LEGACY}"
    )

# -- reasons reported by ControlStep ----------------------------------------
REASON_OK = "ok"
REASON_DISABLED = "disabled"
REASON_STALE = "stale_state"
REASON_NO_STATE = "no_state"
REASON_WRITE_ERROR = "write_error"


# =============================================================================
# Deployment profiles (which checkpoint is loaded decides the layout)
# =============================================================================


@dataclass(frozen=True)
class DeploymentProfile:
    """Everything that differs between the two deployable checkpoints.

    The observation dimension of the loaded policy selects the profile
    automatically (:func:`profile_for_obs_dim`), because the two runs were
    trained with different action scales, leg-length commands and observation
    layouts.  Mixing them would feed a policy inputs from a different
    distribution, which is exactly the kind of silent sim2real break this table
    exists to prevent.

    Attributes:
        name: ``"legacy"`` or ``"current"``.
        obs_dim: observation dimension of the checkpoint (39 or 42).
        hip_scale: hip position target per unit action [rad].
        kp_hip, kd_hip: hip PD gains sent to the firmware [N*m/rad, N*m*s/rad].
        leg_length_range: leg-length command clip [m].
        default_leg_length: standing leg-length command [m].
        jump: whether the three-phase jump state machine is active.
        jump_obs, airborne_obs: whether the three extra observation dims are
            filled (both true only for the current layout).
    """

    name: str
    obs_dim: int
    hip_scale: float
    kp_hip: float
    kd_hip: float
    leg_length_range: tuple[float, float]
    default_leg_length: float
    jump: bool
    jump_obs: bool
    airborne_obs: bool

    def __str__(self) -> str:
        return (
            f"{self.name} (obs={self.obs_dim}, hip_scale={self.hip_scale:g}, "
            f"kp/kd={self.kp_hip:g}/{self.kd_hip:g}, "
            f"L0={self.leg_length_range[0]:.4f}..{self.leg_length_range[1]:.4f}, "
            f"jump={'on' if self.jump else 'off'})"
        )


PROFILE_CURRENT = DeploymentProfile(
    name="current",
    obs_dim=OBS_DIM,
    hip_scale=HIP_SCALE,
    kp_hip=DEFAULT_KP_HIP,
    kd_hip=DEFAULT_KD_HIP,
    leg_length_range=LEG_LENGTH_RANGE,
    default_leg_length=DEFAULT_LEG_LENGTH,
    jump=True,
    jump_obs=True,
    airborne_obs=True,
)
"""The 42-dim layout: jump state machine + airborne flags, 0.55 rad / 120 / 0.4."""

PROFILE_LEGACY = DeploymentProfile(
    name="legacy",
    obs_dim=OBS_DIM_LEGACY,
    hip_scale=LEGACY_HIP_SCALE,
    kp_hip=LEGACY_KP_HIP,
    kd_hip=LEGACY_KD_HIP,
    leg_length_range=LEG_LENGTH_RANGE_LEGACY,
    default_leg_length=DEFAULT_LEG_LENGTH_LEGACY,
    jump=False,
    jump_obs=False,
    airborne_obs=False,
)
"""The 39-dim ``model_2997.pt`` layout: no jump, no airborne terms, old gains.

Keeping this profile deployable matters: that checkpoint is the one that already
works on the robot, and it must keep working until a 42-dim policy is trained.
"""

PROFILES: dict[str, DeploymentProfile] = {
    PROFILE_LEGACY.name: PROFILE_LEGACY,
    PROFILE_CURRENT.name: PROFILE_CURRENT,
}
"""Name -> profile, for the explicit ``--profile`` override."""

for _profile in PROFILES.values():  # pragma: no cover - guards a future edit
    _extra = int(_profile.jump_obs) + 2 * int(_profile.airborne_obs)
    if _profile.obs_dim != OBS_DIM_LEGACY + _extra:
        raise RuntimeError(
            f"deployment profile {_profile.name}: obs_dim {_profile.obs_dim} does not "
            f"match its extra terms ({_extra})"
        )


def profile_for_obs_dim(obs_dim: int) -> DeploymentProfile:
    """Pick the deployment profile that matches a checkpoint's observation size.

    Args:
        obs_dim: observation dimension of the loaded policy (``ActorPolicy.obs_dim``).

    Returns:
        The matching :class:`DeploymentProfile`.

    Raises:
        ValueError: if the dimension is neither 39 (legacy) nor 42 (current); the
            message says what the checkpoint needs and how to bridge it.
    """
    for profile in PROFILES.values():
        if profile.obs_dim == obs_dim:
            return profile
    raise ValueError(
        f"no deployment profile for a {obs_dim}-dim observation: this build only "
        f"knows {KNOWN_OBS_DIMS} (39 = legacy model_2997.pt, 42 = current "
        f"jump/airborne layout) -- use a matching checkpoint or pad it with "
        f"src/ppo/tools/expand_checkpoint.py"
    )


def resolve_profile(
    name: str, obs_dim: int, logger: logging.Logger | None = None
) -> DeploymentProfile:
    """Resolve the ``profile=`` option against the loaded policy's observation size.

    Args:
        name: ``"auto"`` (pick from ``obs_dim``), or ``"legacy"``/``"current"``.
        obs_dim: observation dimension of the loaded policy.
        logger: logger to announce the selected profile on.

    Returns:
        The :class:`DeploymentProfile` to run.

    Raises:
        ValueError: on an unknown ``name``, or when an explicit profile does not
            match the checkpoint (that combination cannot work, so it is an
            error instead of a silent downgrade).
    """
    log = logger or logging.getLogger(__name__)
    if name == "auto":
        profile = profile_for_obs_dim(obs_dim)
        reason = f"checkpoint has {obs_dim} observations"
    elif name in PROFILES:
        profile = PROFILES[name]
        if profile.obs_dim != obs_dim:
            raise ValueError(
                f"profile='{name}' needs a {profile.obs_dim}-dim observation, but the "
                f"checkpoint has {obs_dim} -- drop the explicit profile (auto "
                f"detects it) or pass the matching checkpoint"
            )
        reason = "explicit --profile"
    else:
        raise ValueError(
            f"unknown deployment profile {name!r}: use 'auto', 'legacy' or 'current'"
        )
    log.info("deployment profile: %s [%s]", profile, reason)
    return profile


@dataclass(frozen=True)
class Command:
    """One command triple, as used by the ``command`` observation term."""

    vx: float = 0.0
    """Forward velocity [m/s], +forward."""
    wz: float = 0.0
    """Yaw rate [rad/s], +left turn."""
    leg_length: float = DEFAULT_LEG_LENGTH
    """Virtual leg length ``L0`` [m] (the current stance is 0.070, not 0.0584)."""

    def clamped(self, leg_length_range: tuple[float, float] | None = None) -> "Command":
        """Copy with every field clipped to the given/training ranges.

        Args:
            leg_length_range: clip for ``leg_length``; the current profile's
                :data:`LEG_LENGTH_RANGE` when omitted (the legacy profile passes
                its own, much narrower range).
        """
        lo, hi = LEG_LENGTH_RANGE if leg_length_range is None else leg_length_range
        return Command(
            vx=float(np.clip(self.vx, *VX_RANGE)),
            wz=float(np.clip(self.wz, *WZ_RANGE)),
            leg_length=float(np.clip(self.leg_length, lo, hi)),
        )


# =============================================================================
# Three-phase jump state machine (``docs/obs_jump_contract.md`` section 3)
# =============================================================================

JUMP_IDLE = 0
"""Phase 0: no jump, the commanded leg length is passed through unchanged."""
JUMP_COMPRESS = 1
"""Phase 1: crouch onto ``L0_cmd - 0.010`` m."""
JUMP_EXTEND = 2
"""Phase 2: push off onto ``L0_cmd + 0.022`` m."""
JUMP_RECOVER = 3
"""Phase 3: land/absorb onto ``L0_cmd + 0.002`` m."""
JUMP_PHASES = 4
"""Number of phase values (``phase / 3.0`` is the observation scale)."""
JUMP_PHASE_NAMES: tuple[str, ...] = ("idle", "compress", "extend", "recover")
"""Names of :data:`JUMP_PHASES`, indexed by phase."""


@dataclass(frozen=True)
class JumpCfg:
    """Parameters of the three-phase jump pulse, relative to the commanded ``L0``.

    Every leg-length entry is an *offset* from the leg-length command in effect
    when the jump was requested, so a jump works at any height inside
    :data:`LEG_LENGTH_RANGE`.  The defaults are the training task's
    (``tasks/jump.py:JumpCfg``), i.e. the re-targeted version of the firmware's
    ``chassis_jump()`` pulse (``wheelleg_lqr/APP/chassis_task.c:302-409``): a
    10 mm crouch, a 22 mm push-off and a 2 mm landing hold.
    """

    compress_delta: float = -0.010
    """Setpoint offset of the crouch phase [m]."""
    compress_done_bound: float = -0.006
    """Both legs below ``L0_cmd + bound`` means the crouch finished [m]."""
    compress_hold_s: float = 0.010
    """Consecutive time both legs must satisfy the bound [s] (10 cycles @1 kHz)."""

    extend_delta: float = 0.022
    """Setpoint offset of the push-off phase [m]."""
    extend_done_bound: float = 0.016
    """Both legs above ``L0_cmd + bound`` means the push-off finished [m]."""
    extend_hold_s: float = 0.002
    """Consecutive time above the bound [s] (2 cycles @1 kHz)."""

    recover_delta: float = 0.002
    """Setpoint offset of the landing/recovery phase [m]."""
    recover_done_bound: float = 0.006
    """Both legs below ``L0_cmd + bound`` means recovery finished [m]."""
    recover_hold_s: float = 0.003
    """Consecutive time below the bound [s] (3 cycles @1 kHz)."""

    compress_timeout_s: float = 0.15
    """Safety fall-through to ``EXTEND`` if the crouch never completes [s]."""
    extend_timeout_s: float = 0.15
    """Safety fall-through to ``RECOVER`` if the push-off never completes [s]."""
    recover_timeout_s: float = 0.30
    """Safety fall-through to ``IDLE`` if the landing never completes [s]."""

    cooldown_s: float = 0.40
    """Minimum time between two jumps [s]."""

    max_leg_gap: float = 0.020
    """Largest left/right leg-length difference still treated as "both legs" [m].

    The firmware keeps a counter per leg and only advances when *both* pass,
    which is what :meth:`JumpStateMachine.update` does with the two measured leg
    lengths.  A split larger than this (one leg stuck) would otherwise keep a
    phase alive until its timeout, so the hold counters stall instead.
    """


@dataclass(frozen=True)
class JumpReference:
    """One tick of state-machine output."""

    phase: int
    """Phase reported to the policy (``phase / 3.0`` is the observation scale)."""
    reference_leg_length: float
    """Leg-length reference of this tick [m]; already the command term value."""

    @property
    def jumping(self) -> bool:
        """True while any jump phase is active."""
        return self.phase != JUMP_IDLE


class JumpStateMachine:
    """Three-phase jump pulse driven by the *measured* leg length.

    This is the deployment (numpy) twin of ``src/ppo/wheelleg_ppo/tasks/jump.py``:
    same constants, same advance rules, so the policy sees the same reference in
    training and on the robot.  The operator only ever *requests* one jump
    (:meth:`request`); everything else is feedback:

    1. :data:`JUMP_COMPRESS` -- aim ``L0_cmd - 0.010`` m, done once both legs are
       6 mm below ``L0_cmd`` for 10 ms (the firmware's ">10 cycles"),
    2. :data:`JUMP_EXTEND` -- aim ``L0_cmd + 0.022`` m, done once both legs are
       16 mm above ``L0_cmd`` for 2 ms,
    3. :data:`JUMP_RECOVER` -- aim ``L0_cmd + 0.002`` m, done once both legs are
       back within 6 mm for 3 ms, then :data:`JUMP_IDLE` plus a cooldown.

    Every phase has a timeout that falls through to the next one: the firmware
    has none because it is feedback-driven, but a live robot that never reaches a
    bound (leg blocked, sensor fault) must not stay crouched forever.

    "Both legs" follows the firmware -- a per-leg check, not the mean; the
    contract's ``L0_mean`` is accepted as a scalar (then both legs are identical)
    and ``max_leg_gap`` guards a pathologically split pair.  On the transition
    tick the returned ``phase`` is already the *new* phase while the reference is
    still the previous phase's setpoint: that is exactly what the training
    pipeline does (command term first, observation of the phase after), so it is
    intentional.

    Args:
        cfg: pulse parameters; the training defaults when omitted.

    Example:
        >>> machine = JumpStateMachine()
        >>> machine.request(0.070)
        True
        >>> machine.update((0.065, 0.066), 0.070, 0.01).phase
        1
    """

    def __init__(self, cfg: JumpCfg | None = None) -> None:
        self.cfg = JumpCfg() if cfg is None else cfg
        self._phase = JUMP_IDLE
        self._hold_s = 0.0
        self._phase_s = 0.0
        self._cooldown_s = 0.0
        self._base = float(DEFAULT_LEG_LENGTH)
        self._jumps = 0

    # -- read-only state -----------------------------------------------------
    @property
    def phase(self) -> int:
        """Current phase (one of ``JUMP_*``)."""
        return self._phase

    @property
    def jumping(self) -> bool:
        """True while a jump is running (any phase but :data:`JUMP_IDLE`)."""
        return self._phase != JUMP_IDLE

    @property
    def cooldown(self) -> float:
        """Remaining cooldown before the next request is accepted [s]."""
        return self._cooldown_s

    @property
    def base_leg_length(self) -> float:
        """``L0_cmd`` captured when the current jump was requested [m]."""
        return self._base

    @property
    def jumps(self) -> int:
        """Number of jumps started since construction (diagnostics)."""
        return self._jumps

    @property
    def time_in_phase(self) -> float:
        """Time spent in the current phase [s] (for diagnostics/tests)."""
        return self._phase_s

    def reset(self) -> None:
        """Return to :data:`JUMP_IDLE` as if the machine had just been built."""
        self._phase = JUMP_IDLE
        self._hold_s = 0.0
        self._phase_s = 0.0
        self._cooldown_s = 0.0
        self._base = float(DEFAULT_LEG_LENGTH)
        # ``jumps`` is a diagnostics counter and deliberately keeps counting.

    # -- events --------------------------------------------------------------
    def request(self, leg_length_cmd: float) -> bool:
        """Ask for one jump at the current leg-length command.

        Args:
            leg_length_cmd: ``L0_cmd`` the pulse is built around [m].

        Returns:
            ``True`` if the jump started, ``False`` if the machine is still
            jumping or cooling down (the firmware ignores RT the same way).
        """
        if not np.isfinite(leg_length_cmd):
            raise ValueError(f"leg_length_cmd must be finite, got {leg_length_cmd!r}")
        if self._phase != JUMP_IDLE or self._cooldown_s > 0.0:
            return False
        self._phase = JUMP_COMPRESS
        self._base = float(leg_length_cmd)
        self._hold_s = 0.0
        self._phase_s = 0.0
        self._jumps += 1
        return True

    # -- per-tick update -----------------------------------------------------
    def update(
        self,
        leg_length,
        leg_length_cmd: float,
        dt: float,
    ) -> JumpReference:
        """Advance the machine one control tick.

        Args:
            leg_length: measured ``L0`` [m]: one scalar (the contract's
                ``L0_mean``) or the two per-leg values ``(left, right)``.  With
                two values the firmware's "both legs" rule is used.
            leg_length_cmd: the *unmodulated* leg-length command ``L0_cmd`` [m].
            dt: control period [s] (``>= 0``; negative raises).

        Returns:
            The :class:`JumpReference` for this tick: the phase the policy should
            observe and the leg-length reference to publish in
            ``Command.leg_length``.

        Raises:
            ValueError: if ``dt`` is negative or any input is not finite.
        """
        dt = float(dt)
        if not np.isfinite(dt) or dt < 0.0:
            raise ValueError(f"dt must be finite and >= 0, got {dt!r}")
        lo, hi, both_sane_geometry = self._leg_bounds(leg_length)
        cfg = self.cfg

        self._cooldown_s = max(0.0, self._cooldown_s - dt)
        self._phase_s += dt

        base = self._base
        ref = float(leg_length_cmd)

        if self._phase == JUMP_COMPRESS:
            ref = base + cfg.compress_delta
            self._hold(both_sane_geometry and hi < base + cfg.compress_done_bound, dt)
            if (
                self._hold_s >= cfg.compress_hold_s
                or self._phase_s >= cfg.compress_timeout_s
            ):
                self._enter(JUMP_EXTEND)
        elif self._phase == JUMP_EXTEND:
            ref = base + cfg.extend_delta
            self._hold(both_sane_geometry and lo > base + cfg.extend_done_bound, dt)
            if (
                self._hold_s >= cfg.extend_hold_s
                or self._phase_s >= cfg.extend_timeout_s
            ):
                self._enter(JUMP_RECOVER)
        elif self._phase == JUMP_RECOVER:
            ref = base + cfg.recover_delta
            self._hold(both_sane_geometry and lo < base + cfg.recover_done_bound, dt)
            if (
                self._hold_s >= cfg.recover_hold_s
                or self._phase_s >= cfg.recover_timeout_s
            ):
                self._enter(JUMP_IDLE)
                self._cooldown_s = cfg.cooldown_s

        return JumpReference(phase=self._phase, reference_leg_length=ref)

    # -- internals -----------------------------------------------------------
    def _leg_bounds(self, leg_length) -> tuple[float, float, bool]:
        """``(min, max, both_legs_plausible)`` of the measured leg lengths."""
        values = np.asarray(leg_length, dtype=float).reshape(-1)
        if values.size == 1:
            values = np.repeat(values, 2)
        if values.size != 2:
            raise ValueError(
                f"leg_length must be a scalar or two per-leg values, got "
                f"{values.size} entries"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"leg_length must be finite, got {leg_length!r}")
        lo = float(min(values[0], values[1]))
        hi = float(max(values[0], values[1]))
        return lo, hi, (hi - lo) <= self.cfg.max_leg_gap

    def _hold(self, satisfied: bool, dt: float) -> None:
        """Accumulate/reset the consecutive-time counter of the current phase."""
        self._hold_s = self._hold_s + dt if satisfied else 0.0

    def _enter(self, phase: int) -> None:
        """Switch phase and clear the per-phase counters."""
        self._phase = int(phase)
        self._hold_s = 0.0
        self._phase_s = 0.0


@dataclass
class ControlStep:
    """Result of one 10 ms control tick.

    Attributes:
        t: ``time.monotonic()`` at the start of the tick [s].
        state: newest :class:`RobotState` (``None`` before the first frame).
        obs: 42-dim observation fed to the policy (zeros when not computed).
        action: 6-dim clipped action (zeros when not computed).
        q_target: 4 hip position targets sent to the firmware [rad].
        tau_wheel: 2 wheel torque targets sent to the firmware [N*m].
        sent: ``True`` if this tick transmitted an *enabled* control frame.
        reason: ``"ok"`` or why nothing was enabled: ``"disabled"``,
            ``"stale_state"``, ``"no_state"``, ``"write_error"``.
        command: command actually used for the observation: the user setpoint,
            with the leg length replaced by the jump reference while jumping.
        jump_phase: jump state-machine phase of this tick (0 = idle).
    """

    t: float
    state: RobotState | None
    obs: np.ndarray
    action: np.ndarray
    q_target: np.ndarray
    tau_wheel: np.ndarray
    sent: bool
    reason: str
    command: Command = Command()
    jump_phase: int = JUMP_IDLE


def build_observation(
    state: RobotState,
    prev_action: np.ndarray,
    command: Command,
    jump_phase: int = JUMP_IDLE,
    *,
    js: dict[str, np.ndarray] | None = None,
    profile: DeploymentProfile = PROFILE_CURRENT,
) -> np.ndarray:
    """Assemble the policy observation for one state frame.

    Args:
        state: decoded 128-byte state frame.
        prev_action: 6-dim action of the previous tick, already clipped.
        command: velocity / leg-length setpoint (the *effective* one: while a
            jump runs its ``leg_length`` is the state machine's reference).
        jump_phase: phase of the jump state machine of this tick (``JUMP_*``);
            stored as ``jump_phase / 3.0``.  Ignored by the legacy profile.
        js: optional pre-computed :func:`model.joint_state` of ``state``, to spare
            the caller a second forward-kinematics pass.
        profile: which layout to assemble; :data:`PROFILE_CURRENT` (42 dims) by
            default, :data:`PROFILE_LEGACY` for the 39-dim ``model_2997.pt``
            (no jump-phase / airborne entries, so the frame is exactly 39 long).

    Returns:
        ``(profile.obs_dim,)`` float32 observation (42 or 39).

    Raises:
        ValueError: if any entry is NaN or infinite (the firmware must not get
            a control command derived from garbage).
    """
    if js is None:
        js = model.joint_state(
            state.q_hip, state.dq_hip, state.dq_wheel, pitch=float(state.pitch)
        )
    obs = np.empty(profile.obs_dim, dtype=np.float32)

    obs[0:2] = 2.0 * js["leg_angle"]  # body leg angle + pitch (LQR theta)
    obs[2:4] = 0.2 * js["leg_angle_rate"]  # dleg_angle, no pitch rate
    obs[4:6] = 100.0 * js["leg_length"]  # L0 - NOMINAL_LEG_LENGTH
    obs[6:8] = 2.0 * js["leg_length_rate"]  # dL0
    obs[8] = 2.0 * state.pitch
    obs[9] = 0.2 * state.pitch_rate
    obs[10] = 2.0 * state.roll
    obs[11] = 0.2 * state.roll_rate
    obs[12] = 0.5 * state.yaw_rate
    obs[13:16] = (state.v_body[0], state.v_body[1], 0.0)  # forward, lateral, up
    obs[16:20] = 2.0 * state.q_hip  # relative to the calibrated zero pose
    obs[20:30] = 0.1 * js["joint_vel"]  # 10 joints in JOINT_ORDER
    obs[30:36] = prev_action
    obs[36:39] = (
        2.0 * command.vx,
        1.5 * command.wz,
        100.0 * (command.leg_length - NOMINAL_LEG_LENGTH),
    )
    if profile.jump_obs:
        obs[39] = float(jump_phase) / 3.0
    if profile.airborne_obs:
        # The firmware reports the *physical* legs (protocol.STATUS_*_AIRBORNE),
        # while this module's "L"/"R" are the simulation's labels: LEGS[0] ("L")
        # is the physical right side (see the module docstring), so the flags swap.
        obs[40] = float(state.airborne_right)  # sim "L" = physical right leg
        obs[41] = float(state.airborne_left)  # sim "R" = physical left leg

    if not np.all(np.isfinite(obs)):
        bad = np.flatnonzero(~np.isfinite(obs))
        raise ValueError(
            f"non-finite observation at indices {bad.tolist()} "
            f"(obs={np.round(obs[bad], 3).tolist()}): refusing to command the "
            f"firmware from an invalid state frame"
        )
    return obs


class WheelLegController:
    """PPO controller for the wheel-leg robot over the USB VCP link.

    Args:
        port: serial port of the STM32 (``"COM3"``, ``"/dev/ttyACM0"``); unused
            when ``link`` is given.
        checkpoint: policy checkpoint path (default:
            :data:`DEFAULT_CHECKPOINT`, the published run's ``model_2997.pt``).
        baudrate: serial baud rate (the USB CDC ignores it, kept for pyserial).
        control_dt: control period of :meth:`run` [s] (100 Hz).
        kp_hip: hip position PD gain echoed to the firmware [N*m/rad]
            (default: the selected profile's gain -- 120 for ``current``,
            40 for ``legacy``).
        kd_hip: hip velocity PD gain echoed to the firmware [N*m*s/rad]
            (default: the selected profile's gain -- 0.4 ``current`` / 0.3
            ``legacy``).
        link: pre-built transport instead of a serial port -- any object with
            ``read(n) -> bytes`` and ``write(bytes)``.  Used by the test suite.
        logger: logger to use; defaults to the module logger.
        cmd_timeout: state age above which frames are sent with ``enable = 0``.
        actor: pre-built :class:`ActorPolicy` (skips the checkpoint load).
        jump_cfg: parameters of the jump state machine; the training defaults
            when omitted (the legacy profile never runs it).
        profile: ``"auto"`` (default) picks the deployment profile from the
            checkpoint's observation size (39 -> legacy, 42 -> current);
            ``"legacy"`` / ``"current"`` force one and must match the checkpoint.

    The class is agnostic to hardware: with a ``link`` the whole pipeline (frame
    parsing, observation assembly, policy, control frames) runs without pyserial.
    """

    def __init__(
        self,
        port: str = "COM3",
        *,
        checkpoint: str | Path | None = DEFAULT_CHECKPOINT,
        baudrate: int = 115200,
        control_dt: float = CONTROL_DT,
        kp_hip: float | None = None,
        kd_hip: float | None = None,
        link=None,
        logger: logging.Logger | None = None,
        cmd_timeout: float = DEFAULT_CMD_TIMEOUT,
        actor: ActorPolicy | None = None,
        jump_cfg: JumpCfg | None = None,
        profile: str = "auto",
    ) -> None:
        if control_dt < 0.0:
            raise ValueError(f"control_dt must be >= 0, got {control_dt}")
        if cmd_timeout <= 0.0:
            raise ValueError(f"cmd_timeout must be > 0, got {cmd_timeout}")
        self.port = str(port)
        self.baudrate = int(baudrate)
        self.control_dt = float(control_dt)
        self.cmd_timeout = float(cmd_timeout)
        self._log = logger or logging.getLogger(f"{__name__}.WheelLegController")

        if actor is not None:
            self._actor = actor
        elif checkpoint is not None:
            self._actor = ActorPolicy.from_checkpoint(checkpoint)
        else:
            raise ValueError("either checkpoint= or actor= must be given")

        # The checkpoint decides the layout, the action scale and the command
        # ranges: the 39-dim model_2997.pt and a 42-dim retrain were trained with
        # different values, so they must never share one set of constants.
        self._profile = resolve_profile(profile, self._actor.obs_dim, self._log)
        # An explicit gain overrides the profile (bench tuning); otherwise the
        # profile's own training gain is sent to the firmware.
        self.kp_hip = (
            self._profile.kp_hip if kp_hip is None else float(kp_hip)
        )
        self.kd_hip = (
            self._profile.kd_hip if kd_hip is None else float(kd_hip)
        )
        if checkpoint is not None and actor is None:
            self._check_actor()

        self._link = link
        self._owns_link = link is None
        self._opened = False
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

        # receive side, guarded by _rx_lock
        self._rx_lock = threading.Lock()
        self._rx_buf = b""
        self._rx_stats = ParserStats()
        self._state: RobotState | None = None
        self._state_t: float | None = None
        self._rx_frames = 0
        self._bad_payloads = 0

        # transmit side, guarded by _tx_lock
        self._tx_lock = threading.Lock()
        self._cmd_seq = 0
        self._tx_frames = 0
        self._tx_enabled = 0
        self._tx_errors = 0

        self._enabled = False
        self._calib_left = 0
        self._command = Command(leg_length=self._profile.default_leg_length)
        self.jump = JumpStateMachine(jump_cfg)
        self._jump_phase = JUMP_IDLE
        self._prev_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._last_obs = np.zeros(self._profile.obs_dim, dtype=np.float32)
        self._last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._last_command = self._command
        self._last_reason = ""
        self._policy_ms = 0.0
        self._policy_ms_mean = 0.0
        self._policy_ticks = 0

    # -- construction / lifecycle -------------------------------------------
    def __enter__(self) -> "WheelLegController":
        return self.open()

    def __exit__(self, *exc_info) -> None:
        self.close()

    def open(self) -> "WheelLegController":
        """Open the serial port (if needed) and start the receive thread.

        Returns:
            ``self``, so it can be chained with ``with``/``= ...open()``.

        Raises:
            RuntimeError: if pyserial is not installed.
        """
        if self._opened:
            return self
        if self._link is None:
            try:
                import serial  # imported here so the module works without it
            except ImportError as exc:  # pragma: no cover - depends on the host
                raise RuntimeError(
                    "pyserial is required to open the STM32 USB virtual COM "
                    "port: pip install pyserial (or pass link= to inject a "
                    "transport)"
                ) from exc
            self._link = serial.Serial(
                self.port, self.baudrate, timeout=SERIAL_TIMEOUT
            )
            self._owns_link = True
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._rx_loop, name="wheelleg-rx", daemon=True
        )
        self._thread.start()
        self._opened = True
        self._log.info("link open on %s", self.port)
        return self

    def close(self) -> None:
        """Send a disable frame, stop the receive thread and close the port."""
        if self._opened or self._link is not None:
            try:
                self._transmit(
                    enable=False,
                    q_target=np.zeros(4, dtype=np.float32),
                    tau_wheel=np.zeros(2, dtype=np.float32),
                    flags=0,
                )
            except Exception:  # noqa: BLE001 - closing must never raise
                self._log.warning("could not send the disable frame", exc_info=True)
        self._enabled = False
        self._prev_action = np.zeros(ACTION_DIM, dtype=np.float32)

        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(THREAD_JOIN_TIMEOUT)
            if thread.is_alive():  # pragma: no cover - only on a stuck driver
                self._log.warning("receive thread did not stop within %.1f s",
                                  THREAD_JOIN_TIMEOUT)
        self._thread = None

        if self._link is not None and self._owns_link:
            try:
                self._link.close()
            except Exception:  # noqa: BLE001
                self._log.warning("closing the link failed", exc_info=True)
            self._link = None
        self._opened = False
        self._log.info("link closed")

    # -- receive side --------------------------------------------------------
    def _rx_loop(self) -> None:
        """Read the link forever, feeding the frame parser."""
        link = self._link
        if link is None:  # pragma: no cover - open() guarantees a link
            return
        while not self._stop.is_set():
            try:
                chunk = link.read(RX_CHUNK)
            except Exception:  # noqa: BLE001 - a read error must not kill the thread
                if self._stop.is_set():
                    break
                self._log.warning("link read failed; retrying", exc_info=True)
                time.sleep(0.05)
                continue
            if chunk:
                try:
                    self._ingest(chunk)
                except Exception:  # noqa: BLE001 - the RX thread must never die
                    self._log.exception("dropping an unparsable receive chunk")
            else:
                time.sleep(EMPTY_READ_SLEEP)

    def _ingest(self, chunk: bytes) -> None:
        """Append ``chunk`` to the receive buffer and publish complete states."""
        with self._rx_lock:
            frames, self._rx_buf = decode_frames(
                self._rx_buf + bytes(chunk), self._rx_stats
            )
            now = time.monotonic()
            for frame in frames:
                if frame.cmd_id != CMD_ID_STATE:
                    continue
                try:
                    state = RobotState.from_payload(frame.payload)
                except ValueError:
                    self._bad_payloads += 1
                    continue
                self._state = state
                self._state_t = now
                self._rx_frames += 1

    # -- transmit side -------------------------------------------------------
    def _transmit(
        self, *, enable: bool, q_target: np.ndarray, tau_wheel: np.ndarray, flags: int
    ) -> bool:
        """Frame one control command and write it; returns ``False`` on failure."""
        link = self._link
        if link is None:
            return False
        with self._tx_lock:
            self._cmd_seq = (self._cmd_seq + 1) & 0xFFFFFFFF
            command = RobotCommand(
                seq=self._cmd_seq,
                enable=1 if enable else 0,
                mode=0,
                flags=int(flags),
                q_hip=np.asarray(q_target, dtype=np.float32).reshape(4),
                tau_wheel=np.asarray(tau_wheel, dtype=np.float32).reshape(2),
                kp_hip=self.kp_hip,
                kd_hip=self.kd_hip,
            )
            frame = encode_frame(CMD_ID_CTRL, self._cmd_seq & 0xFF, command.to_payload())
            try:
                link.write(frame)
            except Exception:  # noqa: BLE001 - report, do not crash the control loop
                self._tx_errors += 1
                self._log.warning("control frame write failed", exc_info=True)
                return False
            self._tx_frames += 1
            if enable:
                self._tx_enabled += 1
        return True

    # -- commands ------------------------------------------------------------
    def set_command(
        self, vx: float | None = None, wz: float | None = None,
        leg_length: float | None = None,
    ) -> None:
        """Update the velocity / leg-length setpoint (values are clamped).

        Args:
            vx: forward velocity [m/s], clipped to ``[-0.5, 0.5]``.
            wz: yaw rate [rad/s], clipped to ``[-0.8, 0.8]``.
            leg_length: virtual leg length [m], clipped to
                ``[0.060, 0.100]``.

        Omitted fields keep their current value.  Clamping is silent (the ranges
        are the ones the policy was trained in); non-finite values raise.

        This is the *operator* setpoint: while a jump runs the observation uses
        the state machine's reference instead (see :meth:`request_jump`).
        """
        current = self._command
        new = Command(
            vx=current.vx if vx is None else float(vx),
            wz=current.wz if wz is None else float(wz),
            leg_length=current.leg_length if leg_length is None else float(leg_length),
        )
        for name, value in (
            ("vx", new.vx), ("wz", new.wz), ("leg_length", new.leg_length)
        ):
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
        self._command = new.clamped(self._profile.leg_length_range)

    def stand(self) -> None:
        """Command zero velocity at the profile's standing leg length.

        That is 0.070 m for the ``current`` profile and
        :data:`NOMINAL_LEG_LENGTH` (0.0584 m) for ``legacy``, because the 39-dim
        policy was trained to stand at the asset zero pose.
        """
        self.set_command(
            vx=0.0, wz=0.0, leg_length=self._profile.default_leg_length
        )

    def request_jump(self) -> bool:
        """Ask the state machine for one jump at the current leg-length command.

        This is all RT / ``--jump`` does: the pulse itself (crouch, push-off,
        landing) is driven by :attr:`jump` from the *measured* ``L0``.

        Returns:
            ``True`` if the jump started, ``False`` if the legacy profile is
            active (that policy has never seen a jump command, so it must not be
            fed one), if one is already running, or if the machine is still
            cooling down.
        """
        if not self._profile.jump:
            self._log.info(
                "jump request ignored: the %s profile has no jump state machine",
                self._profile.name,
            )
            return False
        if not self.jump.request(self._command.leg_length):
            self._log.debug(
                "jump request ignored (phase=%s, cooldown=%.2f s)",
                JUMP_PHASE_NAMES[self.jump.phase],
                self.jump.cooldown,
            )
            return False
        self._log.info(
            "jump started at L0_cmd=%.4f m (compress %.0f mm, extend +%.0f mm)",
            self.jump.base_leg_length,
            -1e3 * self.jump.cfg.compress_delta,
            1e3 * self.jump.cfg.extend_delta,
        )
        return True

    def cancel_jump(self) -> None:
        """Abort a running jump and drop the cooldown (emergency/test helper)."""
        self.jump.reset()
        self._jump_phase = JUMP_IDLE
        self._log.debug("jump state machine reset")

    def enable(self) -> None:
        """Allow the next fresh state to be actuated."""
        self._enabled = True
        self._log.info("control enabled")

    def disable(self) -> None:
        """Stop actuating and tell the firmware immediately.

        Also clears the action history, so a later :meth:`enable` starts from the
        same zeros the simulation resets to.
        """
        was_enabled = self._enabled
        self._enabled = False
        self._prev_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self.cancel_jump()  # a jump must not survive a stop
        if was_enabled or self._link is not None:
            self._transmit(
                enable=False,
                q_target=np.zeros(4, dtype=np.float32),
                tau_wheel=np.zeros(2, dtype=np.float32),
                flags=0,
            )
        if was_enabled:
            self._log.info("control disabled")

    def calibrate(self) -> None:
        """Request a hip zero-pose calibration for the next few control frames."""
        self._calib_left = CALIBRATE_FRAMES
        self._log.info("calibration requested (%d frames)", CALIBRATE_FRAMES)

    # -- control loop --------------------------------------------------------
    def step(self) -> ControlStep:
        """Run one 10 ms tick: newest state -> observation -> policy -> frame.

        The jump state machine advances here, once per tick, on the ``L0`` that is
        measured from the newest state frame.  Its reference leg length replaces
        the operator's in the ``command`` observation term while it is running.

        Returns:
            A :class:`ControlStep` describing what happened.  ``sent`` is ``True``
            only when an enabled (motion) control frame was written; the frame
            itself is always sent, with ``enable = 0`` when the controller is
            disabled or the state is older than ``cmd_timeout``.

        Raises:
            ValueError: from :func:`build_observation` if the state frame
                contains non-finite values.
        """
        now = time.monotonic()
        with self._rx_lock:
            state = self._state
            state_t = self._state_t
        age = None if state_t is None else now - state_t

        obs: np.ndarray = np.zeros(self._profile.obs_dim, dtype=np.float32)
        action: np.ndarray = np.zeros(ACTION_DIM, dtype=np.float32)
        q_target: np.ndarray = np.zeros(4, dtype=np.float32)
        tau_wheel: np.ndarray = np.zeros(2, dtype=np.float32)

        if state is None:
            reason = REASON_NO_STATE
        elif age is not None and age > self.cmd_timeout:
            reason = REASON_STALE
        elif not self._enabled:
            reason = REASON_DISABLED
        else:
            reason = REASON_OK

        command = self._command
        jump_phase = JUMP_IDLE
        actuate = reason == REASON_OK and state is not None
        if actuate:
            assert state is not None  # narrowed by the reason checks above
            try:
                js = model.joint_state(
                    state.q_hip,
                    state.dq_hip,
                    state.dq_wheel,
                    pitch=float(state.pitch),
                )
                jump = self.jump.update(js["L0"], self._command.leg_length,
                                        self.control_dt)
                jump_phase = jump.phase
                if jump.jumping:
                    # The state machine owns the leg-length reference while it
                    # runs; the velocities stay the operator's.
                    command = Command(
                        vx=command.vx,
                        wz=command.wz,
                        leg_length=jump.reference_leg_length,
                    )
                obs = build_observation(
                    state,
                    self._prev_action,
                    command,
                    jump_phase,
                    js=js,
                    profile=self._profile,
                )
            except ValueError:
                # Never command from garbage: tell the firmware to stop, then
                # surface the error (``run()`` will disable as well on the way out
                # of its finally block).
                self._log.error("rejected an invalid state frame; disabling")
                self._transmit(
                    enable=False,
                    q_target=np.zeros(4, dtype=np.float32),
                    tau_wheel=np.zeros(2, dtype=np.float32),
                    flags=0,
                )
                raise
            t0 = time.perf_counter()
            action = np.asarray(self._actor(obs), dtype=np.float32).reshape(ACTION_DIM)
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            self._policy_ms = elapsed_ms
            self._policy_ticks += 1
            self._policy_ms_mean += (elapsed_ms - self._policy_ms_mean) / self._policy_ticks
            action = np.clip(action, -1.0, 1.0).astype(np.float32)
            q_target = np.float32(self._profile.hip_scale) * action[:4]
            tau_wheel = np.float32(WHEEL_SCALE) * action[4:6]
            self._prev_action = action

        flags = FLAG_CALIBRATE if self._calib_left > 0 else 0
        wrote = self._transmit(
            enable=actuate, q_target=q_target, tau_wheel=tau_wheel, flags=flags
        )
        if wrote and self._calib_left > 0:
            self._calib_left -= 1
        if actuate and not wrote:
            reason = REASON_WRITE_ERROR
            actuate = False

        self._last_obs = obs
        self._last_action = action
        self._last_command = command
        self._jump_phase = jump_phase
        self._last_reason = reason
        return ControlStep(
            t=now,
            state=state,
            obs=obs,
            action=action,
            q_target=q_target,
            tau_wheel=tau_wheel,
            sent=actuate,
            reason=reason,
            command=command,
            jump_phase=jump_phase,
        )

    def run(self, duration: float | None = None) -> None:
        """Step the controller in real time until ``duration`` elapses or Ctrl-C.

        Args:
            duration: seconds to run; ``None`` runs until interrupted.

        The tick schedule is deadline based (no drift accumulation, no burst
        catch-up after an overrun) and the robot is always disabled on exit,
        including on ``KeyboardInterrupt``.
        """
        start = time.perf_counter()
        deadline = start
        try:
            while True:
                if duration is not None and time.perf_counter() - start >= duration:
                    break
                self.step()
                deadline += self.control_dt
                remaining = deadline - time.perf_counter()
                if remaining > 0.0:
                    time.sleep(remaining)
                else:  # overran: resynchronise instead of bursting
                    deadline = time.perf_counter()
        except KeyboardInterrupt:
            self._log.info("run() interrupted")
        finally:
            self.disable()

    # -- introspection -------------------------------------------------------
    @property
    def state(self) -> RobotState | None:
        """Newest state frame (``None`` before the first one arrives)."""
        with self._rx_lock:
            return self._state

    @property
    def obs(self) -> np.ndarray:
        """Observation of the last tick (zeros if none was computed)."""
        return self._last_obs.copy()

    @property
    def action(self) -> np.ndarray:
        """Action of the last tick (zeros if none was computed)."""
        return self._last_action.copy()

    @property
    def command(self) -> Command:
        """Operator command (clamped); the jump reference is separate."""
        return self._command

    @property
    def effective_command(self) -> Command:
        """Command used by the last tick (jump reference applied if jumping)."""
        return self._last_command

    @property
    def jump_phase(self) -> int:
        """Jump phase of the last tick (``JUMP_IDLE`` before the first one)."""
        return self._jump_phase

    @property
    def jumping(self) -> bool:
        """True while the jump state machine is running."""
        return self.jump.jumping

    @property
    def enabled(self) -> bool:
        """True between :meth:`enable` and :meth:`disable`."""
        return self._enabled

    @property
    def obs_dim(self) -> int:
        """Observation dimension of the deployed profile (42 current / 39 legacy)."""
        return self._profile.obs_dim

    @property
    def profile(self) -> DeploymentProfile:
        """Selected deployment profile (``legacy`` or ``current``)."""
        return self._profile

    @property
    def actor(self) -> ActorPolicy:
        """The policy being run."""
        return self._actor

    def diagnostics(self) -> dict:
        """Snapshot of the link, the parser and the policy timing."""
        now = time.monotonic()
        with self._rx_lock:
            state = self._state
            state_t = self._state_t
            stats = self._rx_stats
            rx_frames = self._rx_frames
            bad_payloads = self._bad_payloads
            buffered = len(self._rx_buf)
        with self._tx_lock:
            tx_frames = self._tx_frames
            tx_enabled = self._tx_enabled
            tx_errors = self._tx_errors
            cmd_seq = self._cmd_seq
        return {
            "port": self.port,
            "opened": self._opened,
            "enabled": self._enabled,
            "profile": self._profile.name,
            "obs_dim": self._profile.obs_dim,
            "frames_rx": rx_frames,
            "frames_tx": tx_frames,
            "frames_tx_enabled": tx_enabled,
            "tx_errors": tx_errors,
            "crc_errors": stats.crc8_errors + stats.crc16_errors,
            "crc8_errors": stats.crc8_errors,
            "crc16_errors": stats.crc16_errors,
            "bad_length": stats.bad_length,
            "garbage_bytes": stats.garbage_bytes,
            "bad_payloads": bad_payloads,
            "rx_buffer_bytes": buffered,
            "state_age": None if state_t is None else now - state_t,
            "state_seq": None if state is None else int(state.seq),
            "state_tick_ms": None if state is None else int(state.tick_ms),
            "state_status": None if state is None else int(state.status),
            "cmd_seq": cmd_seq,
            "cmd_seq_echo": None if state is None else int(state.cmd_seq),
            "policy_ms": self._policy_ms,
            "policy_ms_mean": self._policy_ms_mean,
            "command": (self._command.vx, self._command.wz, self._command.leg_length),
            "effective_command": (
                self._last_command.vx,
                self._last_command.wz,
                self._last_command.leg_length,
            ),
            "jump_phase": self._jump_phase,
            "jump_phase_name": JUMP_PHASE_NAMES[self._jump_phase],
            "jump_jumps": self.jump.jumps,
            "jump_cooldown": self.jump.cooldown,
            "airborne_left": None if state is None else state.airborne_left,
            "airborne_right": None if state is None else state.airborne_right,
            "calibrate_frames_left": self._calib_left,
            "last_reason": self._last_reason,
        }

    # -- internal guards -----------------------------------------------------
    def _check_actor(self) -> None:
        """Warn if the checkpoint looks like the broken ``best.pt`` export.

        ``best.pt`` saturates all four hips at -1 for every observation.  A
        correct policy sits near zero at the nominal standing pose, so a
        pre-activation magnitude above 3 there is a strong sign of a broken
        export.
        """
        nominal = build_observation(
            RobotState(),
            np.zeros(ACTION_DIM, dtype=np.float32),
            Command(leg_length=self._profile.default_leg_length),
            profile=self._profile,
        )
        action = np.asarray(self._actor(nominal), dtype=np.float32)
        if np.any(np.abs(action[:4]) >= 0.99):
            self._log.warning(
                "policy saturates the hips at the nominal standing observation "
                "(action=%s): this is what the broken 'best.pt' export does -- "
                "use model_2997.pt or another checkpoint",
                np.round(action, 3).tolist(),
            )

    def __repr__(self) -> str:
        return (
            f"WheelLegController(port={self.port!r}, enabled={self._enabled}, "
            f"opened={self._opened}, profile={self._profile.name!r}, "
            f"command={self._command}, actor={self._actor!r})"
        )
