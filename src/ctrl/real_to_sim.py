"""Real-robot state -> MuJoCo simulation state, as plain data (no I/O).

This module is the mirror's translator: it takes one state frame of the real
machine (four hip angles/rates, two wheel rates, IMU attitude and rates, an
estimated body velocity) and produces the arrays a MuJoCo model needs --
``qpos`` (17) and ``qvel`` (16) -- plus the quantities the 39-dim PPO
observation consumes.  The caller owns the simulator; writing into ``MjData``
is *its* job::

    from ctrl.real_to_sim import RealToSim

    mapper = RealToSim()
    sample = mapper.update(state, dt=0.01)   # state: RealSample or any object
    data.qpos[:] = sample.qpos               # with the documented attributes
    data.qvel[:] = sample.qvel
    mujoco.mj_forward(model, data)

Why importing ``ctrl.model`` is not coupling to the machine
-----------------------------------------------------------
``ctrl.model`` is pure math: four angles in, the diamond 4-bar closed chain
out.  It performs no I/O, opens no port, keeps no global state and knows
nothing about the wire protocol -- calling it costs the same as calling
``numpy.sin``.  Reusing it here is therefore reuse of a *formula*, not a
channel to the lower-level machine.  The real coupling layer is
``protocol.RobotState.from_payload`` + ``wheelleg_ctrl`` (pyserial plus a
receive thread); this module imports neither and never reads hardware or opens
a port -- it only accepts plain data.  ``tests/test_real_to_sim.py`` pins that
down with an AST test over the imports of this file, plus a subprocess import
test with the heavy modules blocked.

Frames, axes and signs
----------------------
World (MJCF): forward ``+Y``, up ``+Z``, right ``+X`` (``x cross y = z``).  At
the rest pose (``qpos0``) the base body frame is the MJCF ``base_link`` frame
``x = right/lateral, y = up, z = backward``, i.e. the root quaternion is
``BASE_QUAT0 = (0.7071, 0.7071, 0, 0)`` wxyz, the ``+90 deg`` rotation about
world ``+X``.

* ``pitch`` [+]: nose up -- rotation about the world lateral axis ``+X``.
* ``roll``  [+]: right side down -- rotation about the world forward axis ``+Y``.
* ``yaw``   [+]: turn left -- rotation about the world up axis ``+Z``.

Those are *world-axis* rotations, applied extrinsically in the order
pitch -> roll -> yaw::

    R = Rz(yaw) @ Ry(roll) @ Rx(pitch) @ R0,   q = qz * qy * qx * BASE_QUAT0

with ``R0`` the rest rotation (``BASE_QUAT0``), so ``pitch = roll = yaw = 0``
gives exactly ``BASE_QUAT0``.  Single-axis consequences (used by the tests):
``pitch = +e`` lifts the forward axis (world ``+Y`` at rest) by ``e``;
``roll = +e`` tips the right axis (world ``+X`` at rest) down by ``e``;
``yaw = +pi/2`` turns the forward axis from ``+Y`` to ``-X`` (left is ``-X``,
because right is ``+X``).

Rates use the training code's definition (``tasks/state.py::root_attitude``),
which projects the IMU onto the base body axes::

    pitch_rate = omega_x   (body x = lateral)
    roll_rate  = -omega_z  (body z = backward)
    yaw_rate   = omega_y   (body y = up)

so inverting it gives the body-frame angular velocity
``omega_b = (pitch_rate, yaw_rate, -roll_rate)``.

MuJoCo free-joint ``qvel`` convention
-------------------------------------
``qvel[0:3]`` is the base linear velocity in the **world** frame, while
``qvel[3:6]`` is the base angular velocity in the **body/local** frame.  The
second half is easy to get wrong; it was verified empirically against
MuJoCo 4.0 (``mj_integratePos`` right-multiplies the root quaternion by
``exp(0.5 * qvel[3:6] * dt)``, and ``mj_objectVelocity``'s world output is
``R @ qvel[3:6]``), in agreement with the MuJoCo manual.  Feeding a
*world*-frame angular velocity there would be reinterpreted as body-frame and
silently apply the wrong rotation, so this module writes ``omega_b`` -- no
extra rotation.  (``qvel[0:3]`` *is* world, so the body-frame measurement is
rotated into it; see below.)

Produced layout (all ``float64``)
---------------------------------
::

    qpos[0:3]   base position (x, y, z)                      world
    qpos[3:7]   base quaternion (w, x, y, z)                  world, Rz*Ry*Rx*R0
    qpos[7:]    the 10 hinge angles in JOINT_ORDER_MJCF

    qvel[0:3]   base linear velocity                         world
    qvel[3:6]   base angular velocity (pitch, yaw, -roll rates)   body
    qvel[6:]    the 10 hinge rates, same order as qpos[7:]

``JOINT_ORDER_MJCF`` is the model's own joint order::

    thigh_joint_1, calf_joint_1, wheel_joint_1, thigh_joint_2, calf_joint_2,
    thigh_joint_3, calf_joint_3, wheel_joint_2, thigh_joint_4, calf_joint_4

The hip angles use the PPO order ``[L_A, L_E, R_A, R_E]`` of ``LEGS``
(L = 1/2, R = 4/3), so ``thigh_joint_4`` takes ``q_hip[2]``.  The wheel
*joint angles* are not observable on the real robot (no encoders) and the
wheel is rotationally symmetric, so they are left at ``0.0``; only their rates
are mirrored.

Calf (passive knee) reconstruction
----------------------------------
The four calf joints have no encoders -- they are closed by ``connect``
equality constraints -- so they are reconstructed from the two hip angles of
each leg.  That is exactly what ``ctrl.model.joint_state`` does (its ``q_calf``
and ``dq_calf`` are zero at the design pose, matching ``qpos0``, and it matches
a MuJoCo closure solve to ~3e-7 rad).  ``q_calf`` is in
``CALF_JOINT_NAMES`` order and is only scattered into the MJCF slots above;
``joint_vel`` is already the 10 hinge rates in ``JOINT_ORDER``, which is the
same order as ``JOINT_ORDER_MJCF``, so ``qvel[6:] = joint_vel`` one to one.

Dead reckoning (base position)
------------------------------
The real machine reports velocity in the body frame; the sim needs world xyz.
With the heading convention above, a body-frame velocity
``(v_lateral, v_forward)`` maps to the world as::

    v_world = Rz(yaw) @ [v_lateral, v_forward]
            = [cos(yaw) * v_lateral - sin(yaw) * v_forward,
               sin(yaw) * v_lateral + cos(yaw) * v_forward]

Worked example: ``v_forward = 0.5 m/s``, ``yaw = 0``, ``dt = 1 s`` for two
samples -> ``base_pos = (0, 1)`` m, i.e. forward is world ``+Y`` as it should
be.  The same speed with ``yaw = +pi/2`` gives
``Rz(pi/2) @ (0, 0.5) = (-0.5, 0)``, so after 2 s ``base_pos = (-1, 0)``:
facing ``-X`` (the yaw ``+90 deg`` direction), moving forward moves along
world ``-X``.  Lateral velocity at ``yaw = 0`` moves along ``+X`` (right).
The heading used for the rotation is the one at the end of the interval; it
comes from ``sample.yaw`` when the upper layer knows it, otherwise
``yaw_rate * dt`` is integrated and wrapped to ``[-pi, pi]``.

Base height (estimate)
----------------------
The MJCF base origin sits ``hip_offset_z = 0.0365 m`` above the hip axes
(``thigh_link_*`` y offset in the base frame) and the wheel centre sits
``wheel_radius = 0.02848 m`` above the ground contact, so with the wheels on
the ground::

    base_z = mean_i(L0_i * cos(leg_angle_i)) + wheel_radius - hip_offset_z

with ``L0_i`` the absolute virtual leg length and ``leg_angle_i`` the
body-frame leg angle (0 = straight down).  At the design pose this gives
0.050402 m, about 1 mm below the MJCF ``qpos0`` height (0.051361 m, rounded to
``BASE_POS0``'s 0.0514); ``qpos0`` is just the initial drop pose.  The estimate
ignores roll (with the body rolled, the two wheels cannot both touch the
ground at the heights the formula assumes), wheel/suspension compliance and
flight phases.  It is only good enough to make the mirror stand at the right
height instead of sinking through (or hovering above) the floor -- but that is
much better than a fixed height, which visibly sinks when the policy squats.
It is clamped to ``[0.5, 2.0] * nominal_base_height``.  Pass
``base_height_from_legs=False`` to use ``nominal_base_height`` unchanged
instead.

``SimSample.leg_length`` is the absolute ``L0`` in metres (what the height
formula needs).  The policy's ``leg_length`` observation term is the *relative*
``L0 - NOMINAL_LEG_LENGTH`` and ``build_observation`` re-derives it from
``q_hip``, so this module never needs that constant.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .model import CALF_JOINT_NAMES, JOINT_ORDER, joint_state

__all__ = [
    "JOINT_ORDER_MJCF",
    "NQ",
    "NV",
    "BASE_POS0",
    "BASE_QUAT0",
    "RealSample",
    "SimSample",
    "RealToSim",
]

# =============================================================================
# MJCF layout constants
# =============================================================================

#: Hinge joint order of ``urdf/MuJoCo/robot/robot.xml`` (after the free joint).
JOINT_ORDER_MJCF: tuple[str, ...] = (
    "thigh_joint_1",
    "calf_joint_1",
    "wheel_joint_1",
    "thigh_joint_2",
    "calf_joint_2",
    "thigh_joint_3",
    "calf_joint_3",
    "wheel_joint_2",
    "thigh_joint_4",
    "calf_joint_4",
)

#: Number of position coordinates: 7 free-joint values + 10 hinges.
NQ = 17
#: Number of velocity coordinates: 6 free-joint values + 10 hinges.
NV = 16

#: Base position of ``model.qpos0`` as documented by the API (the exact MJCF
#: value is 0.051361045 m; 0.0514 is that rounded to four decimals).
BASE_POS0: tuple[float, float, float] = (0.0, 0.0, 0.0514)
#: Root quaternion of the rest pose (wxyz): ``Rx(+90 deg)``, i.e. the body
#: frame ``x = right, y = up, z = backward``.
BASE_QUAT0: tuple[float, float, float, float] = (
    0.7071067811865476,
    0.7071067811865476,
    0.0,
    0.0,
)

if tuple(JOINT_ORDER) != JOINT_ORDER_MJCF:  # pragma: no cover - import guard
    raise RuntimeError(
        f"ctrl.model.JOINT_ORDER != JOINT_ORDER_MJCF, the qvel[6:] mapping "
        f"would be wrong: {JOINT_ORDER} vs {JOINT_ORDER_MJCF}"
    )

#: Index into the PPO-order hip vector ``q_hip = [L_A, L_E, R_A, R_E]`` for each
#: MJCF thigh joint (``ctrl.model.LEGS``: L = 1/2, R = 4/3, so R_A is the
#: ``thigh_joint_4`` slot and R_E the ``thigh_joint_3`` one).
_HIP_COLUMN: dict[str, int] = {
    "thigh_joint_1": 0,
    "thigh_joint_2": 1,
    "thigh_joint_4": 2,
    "thigh_joint_3": 3,
}

#: Index into ``joint_state()["q_calf"]`` for each MJCF calf joint.
_CALF_COLUMN: dict[str, int] = {name: i for i, name in enumerate(CALF_JOINT_NAMES)}

#: Wheel joints: no angle is measured, so their qpos slot stays at 0.
_WHEEL_JOINTS: frozenset[str] = frozenset(("wheel_joint_1", "wheel_joint_2"))

#: Sane clamp of the leg-based base height, relative to the nominal stance.
_BASE_Z_MIN_FACTOR = 0.5
_BASE_Z_MAX_FACTOR = 2.0


# =============================================================================
# Data containers
# =============================================================================


@dataclass(frozen=True)
class RealSample:
    """真机一次回传（只读数据，不给任何“怎么读”的能力）。"""

    q_hip: np.ndarray
    """(4,) PPO order ``[L_A, L_E, R_A, R_E]`` [rad], relative to the
    calibrated zero pose (the firmware already subtracts ``hip_zero[]``)."""
    dq_hip: np.ndarray
    """(4,) hip rates [rad/s], same order."""
    dq_wheel: np.ndarray
    """(2,) wheel rates [rad/s] in the *simulation* joint convention:
    ``wheel_joint_1`` positive = forward rolling, ``wheel_joint_2`` positive =
    backward rolling (the firmware already returns sim-frame values)."""
    pitch: float
    """Base pitch [rad], nose up positive."""
    pitch_rate: float
    """Pitch rate [rad/s] = body ``omega_x``."""
    roll: float
    """Base roll [rad], right side down positive."""
    roll_rate: float
    """Roll rate [rad/s] = ``-body omega_z``."""
    yaw_rate: float
    """Yaw rate [rad/s], left turn positive = body ``omega_y``."""
    v_forward: float = 0.0
    """Body-frame forward velocity [m/s]."""
    v_lateral: float = 0.0
    """Body-frame lateral velocity [m/s], right positive."""
    yaw: float | None = None
    """Absolute heading [rad] if the upper layer knows it; ``None`` means
    dead-reckon it internally from ``yaw_rate * dt``."""
    dt: float | None = None
    """Time since the previous sample [s] for dead reckoning; ``None`` means
    reuse the estimator's last ``dt`` (0 for the first sample)."""


@dataclass(frozen=True)
class SimSample:
    """One simulation-frame state (everything the mirror and the observation need)."""

    qpos: np.ndarray
    """(17,) ``float64``, MuJoCo order: 3 base position + quat wxyz + 10 hinges."""
    qvel: np.ndarray
    """(16,) ``float64``: 3 world linear + 3 body angular + 10 hinge rates."""
    q_hip: np.ndarray
    """(4,) PPO-order hip angles [rad] (echo of the validated input)."""
    dq_hip: np.ndarray
    """(4,) PPO-order hip rates [rad/s]."""
    dq_wheel: np.ndarray
    """(2,) wheel rates [rad/s], sim joint convention."""
    q_calf: np.ndarray
    """(4,) reconstructed passive calves in ``CALF_JOINT_NAMES`` order [rad]."""
    dq_calf: np.ndarray
    """(4,) reconstructed calf rates [rad/s], same order."""
    base_pos: np.ndarray
    """(3,) base position in the world [m]."""
    base_quat: np.ndarray
    """(4,) base quaternion in the world, wxyz, normalised."""
    leg_angle: np.ndarray
    """(2,) body-frame virtual leg angle [rad], 0 = straight down; the
    policy's world leg angle is this plus ``pitch``."""
    leg_length: np.ndarray
    """(2,) absolute virtual leg length ``L0`` [m]."""
    leg_angle_rate: np.ndarray
    """(2,) ``model.joint_state``'s ``leg_angle_rate`` (the training task's
    directional-derivative convention, exactly what the policy saw)."""
    leg_length_rate: np.ndarray
    """(2,) ``model.joint_state``'s ``leg_length_rate`` [m/s]."""
    joint_vel: np.ndarray
    """(10,) hinge rates in ``JOINT_ORDER_MJCF`` [rad/s]."""
    pitch: float
    """Base pitch [rad], nose up positive."""
    roll: float
    """Base roll [rad], right side down positive."""
    yaw: float
    """Heading [rad], wrapped to ``[-pi, pi]``, left turn positive."""
    pitch_rate: float
    """Pitch rate [rad/s]."""
    roll_rate: float
    """Roll rate [rad/s]."""
    yaw_rate: float
    """Yaw rate [rad/s]."""
    v_body: np.ndarray
    """(2,) body-frame velocity ``[forward, lateral]`` [m/s]."""


# =============================================================================
# Small helpers: input validation, quaternions, angles
# =============================================================================


def _attribute(sample: object, name: str) -> Any:
    """``getattr`` with a ``ValueError`` (not ``AttributeError``) on absence."""
    try:
        return getattr(sample, name)
    except AttributeError:
        raise ValueError(
            f"sample must provide a {name!r} attribute (a RealSample or any "
            f"object with the same attributes); got {type(sample).__name__}"
        ) from None


def _vector(sample: object, name: str, size: int) -> np.ndarray:
    """Read a finite ``(size,)`` ``float64`` vector (lists/tuples accepted)."""
    raw = _attribute(sample, name)
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be {size} numbers, got {type(raw).__name__}: {exc}"
        ) from None
    if arr.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf: {arr.tolist()}")
    return arr


def _finite_scalar(value: Any, name: str) -> float:
    """Coerce one finite real number, or raise ``ValueError``."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be a real number, got {type(value).__name__}"
        ) from None
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out!r}")
    return out


def _optional_scalar(sample: object, name: str) -> float | None:
    """Read an optional finite scalar attribute; missing or ``None`` -> ``None``."""
    value = getattr(sample, name, None)
    if value is None:
        return None
    return _finite_scalar(value, name)


def _wrap_angle(angle: float) -> float:
    """Wrap an angle to ``[-pi, pi]``."""
    return float(math.remainder(angle, 2.0 * math.pi))


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product ``a * b`` of two quaternions in wxyz order."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def _quat_axis_angle(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    """Quaternion (wxyz) of a rotation by ``angle`` about a unit ``axis``."""
    ax, ay, az = axis
    half = 0.5 * float(angle)
    sin_half = math.sin(half)
    return np.array(
        [math.cos(half), ax * sin_half, ay * sin_half, az * sin_half],
        dtype=np.float64,
    )


def _quat_normalize(quat: np.ndarray) -> np.ndarray:
    """Unit quaternion (wxyz); raises ``ValueError`` only on garbage input."""
    norm = float(np.linalg.norm(quat))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"cannot normalise quaternion {quat.tolist()}")
    return np.asarray(quat, dtype=np.float64) / norm


def _attitude_quat(pitch: float, roll: float, yaw: float) -> np.ndarray:
    """Sim-convention attitude -> MJCF root quaternion (wxyz).

    ``R = Rz(yaw) @ Ry(roll) @ Rx(pitch) @ R0`` applied to the rest pose
    ``R0 = Rx(+90 deg)`` (``BASE_QUAT0``), i.e. the quaternion product
    ``qz * qy * qx * BASE_QUAT0``.
    """
    qx = _quat_axis_angle((1.0, 0.0, 0.0), pitch)
    qy = _quat_axis_angle((0.0, 1.0, 0.0), roll)
    qz = _quat_axis_angle((0.0, 0.0, 1.0), yaw)
    q0 = np.asarray(BASE_QUAT0, dtype=np.float64)
    return _quat_normalize(_quat_mul(_quat_mul(_quat_mul(qz, qy), qx), q0))


def _hinge_angles(q_hip: np.ndarray, q_calf: np.ndarray) -> np.ndarray:
    """The 10 MJCF hinge angles in ``JOINT_ORDER_MJCF`` (wheel angles at 0)."""
    out = np.zeros(len(JOINT_ORDER_MJCF), dtype=np.float64)
    for i, name in enumerate(JOINT_ORDER_MJCF):
        hip = _HIP_COLUMN.get(name)
        if hip is not None:
            out[i] = q_hip[hip]
            continue
        calf = _CALF_COLUMN.get(name)
        if calf is not None:
            out[i] = q_calf[calf]
            continue
        if name not in _WHEEL_JOINTS:  # pragma: no cover - constants guard
            raise RuntimeError(f"unexpected joint {name!r} in JOINT_ORDER_MJCF")
    return out


# =============================================================================
# The mapper
# =============================================================================


class RealToSim:
    """Map real-machine state samples to MuJoCo simulation state samples.

    The only state kept between calls is the integrated heading and base ``xy``
    (plus the last ``dt``); everything else is a pure function of the sample.
    Call :meth:`reset` to start a new session.

    Args:
        base_height_from_legs: estimate ``base_z`` from the leg geometry every
            sample (default); ``False`` uses ``nominal_base_height`` unchanged.
        wheel_radius: wheel radius [m] (N5065: 0.02848 m).
        nominal_base_height: base-origin height [m] used when the legs are not
            used for the estimate, and the scale of the sane clamp
            ``[0.5, 2.0] * nominal_base_height``.
        hip_offset_z: height of the hip axes above the base origin in the base
            frame [m] (MJCF ``thigh_link_*`` y offset: 0.0365 m).
    """

    _yaw: float
    _xy: np.ndarray
    _last_dt: float
    _sample: SimSample | None
    _z_min: float
    _z_max: float

    def __init__(
        self,
        *,
        base_height_from_legs: bool = True,
        wheel_radius: float = 0.02848,
        nominal_base_height: float = 0.0514,
        hip_offset_z: float = 0.0365,
    ) -> None:
        self.wheel_radius = _finite_scalar(wheel_radius, "wheel_radius")
        self.nominal_base_height = _finite_scalar(
            nominal_base_height, "nominal_base_height"
        )
        self.hip_offset_z = _finite_scalar(hip_offset_z, "hip_offset_z")
        if self.wheel_radius <= 0.0:
            raise ValueError(f"wheel_radius must be > 0, got {self.wheel_radius}")
        if self.nominal_base_height <= 0.0:
            raise ValueError(
                f"nominal_base_height must be > 0, got {self.nominal_base_height}"
            )
        if self.hip_offset_z < 0.0:
            raise ValueError(f"hip_offset_z must be >= 0, got {self.hip_offset_z}")
        self.base_height_from_legs = bool(base_height_from_legs)
        self._z_min = _BASE_Z_MIN_FACTOR * self.nominal_base_height
        self._z_max = _BASE_Z_MAX_FACTOR * self.nominal_base_height
        self.reset()

    # -- session state -------------------------------------------------------
    def reset(self) -> None:
        """Restore the initial state: ``BASE_POS0``, heading 0, base xy 0.

        The integrated state is cleared and the last sample dropped, so the
        next :meth:`update` starts from scratch (``dt`` defaults to 0 again).
        """
        self._yaw = 0.0
        self._xy = np.zeros(2, dtype=np.float64)
        self._last_dt = 0.0
        self._sample = None

    @property
    def sample(self) -> SimSample | None:
        """The sample produced by the last successful :meth:`update`."""
        return self._sample

    # -- mapping -------------------------------------------------------------
    def update(self, sample: RealSample | object, dt: float | None = None) -> SimSample:
        """Map one real-machine sample to a simulation sample.

        Args:
            sample: a :class:`RealSample` or any object with the same
                attributes (duck typing; ``v_forward``, ``v_lateral``, ``yaw``
                and ``dt`` may be missing and default to 0 / ``None``).
            dt: time since the previous sample [s]; overrides ``sample.dt``.
                When both are ``None`` the last ``dt`` used is repeated (0 for
                the very first sample, i.e. no dead-reckoning step).

        Returns:
            The new frozen :class:`SimSample`, also available as
            :attr:`sample`.

        Raises:
            ValueError: if a required attribute is missing, a vector has the
                wrong shape, an entry is NaN/Inf, ``dt`` is negative, etc.
                The mapper state is left untouched when this happens, so a
                bad frame cannot poison the next one.
        """
        q_hip = _vector(sample, "q_hip", 4)
        dq_hip = _vector(sample, "dq_hip", 4)
        dq_wheel = _vector(sample, "dq_wheel", 2)
        pitch = _finite_scalar(_attribute(sample, "pitch"), "pitch")
        roll = _finite_scalar(_attribute(sample, "roll"), "roll")
        pitch_rate = _finite_scalar(_attribute(sample, "pitch_rate"), "pitch_rate")
        roll_rate = _finite_scalar(_attribute(sample, "roll_rate"), "roll_rate")
        yaw_rate = _finite_scalar(_attribute(sample, "yaw_rate"), "yaw_rate")
        v_forward = _optional_scalar(sample, "v_forward")
        v_lateral = _optional_scalar(sample, "v_lateral")
        v_forward = 0.0 if v_forward is None else v_forward
        v_lateral = 0.0 if v_lateral is None else v_lateral
        yaw_opt = _optional_scalar(sample, "yaw")
        step = self._step_dt(sample, dt)

        # Passive calves + the whole per-tick kinematic state (pure numpy math).
        js = joint_state(q_hip, dq_hip, dq_wheel, pitch=pitch)
        q_calf = np.array(js["q_calf"], dtype=np.float64, copy=True)
        dq_calf = np.array(js["dq_calf"], dtype=np.float64, copy=True)
        joint_vel = np.array(js["joint_vel"], dtype=np.float64, copy=True)
        leg_length = np.array(js["L0"], dtype=np.float64, copy=True)
        # joint_state() adds pitch to the leg angle for the *world* leg angle
        # (the LQR theta the policy observes); SimSample.leg_angle is the
        # body-frame one (the `before +pitch` value), so undo that here.
        leg_angle = np.array(js["leg_angle"], dtype=np.float64, copy=True) - pitch
        leg_angle_rate = np.array(
            js["leg_angle_rate"], dtype=np.float64, copy=True
        )
        leg_length_rate = np.array(
            js["leg_length_rate"], dtype=np.float64, copy=True
        )

        # -- base xy: dead reckoning on the (possibly new) heading ------------
        if yaw_opt is None:
            yaw = _wrap_angle(self._yaw + yaw_rate * step)
        else:
            yaw = _wrap_angle(yaw_opt)
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        v_world = np.array(
            [
                cos_yaw * v_lateral - sin_yaw * v_forward,
                sin_yaw * v_lateral + cos_yaw * v_forward,
            ],
            dtype=np.float64,
        )
        xy = self._xy + step * v_world

        # -- base attitude and height ----------------------------------------
        base_quat = _attitude_quat(pitch, roll, yaw)
        base_z = self._base_height(leg_length, leg_angle)
        base_pos = np.array([xy[0], xy[1], base_z], dtype=np.float64)

        # -- qpos / qvel (MuJoCo layout) -------------------------------------
        qpos = np.empty(NQ, dtype=np.float64)
        qpos[0:3] = base_pos
        qpos[3:7] = base_quat
        qpos[7:] = _hinge_angles(q_hip, q_calf)

        qvel = np.zeros(NV, dtype=np.float64)
        qvel[0:3] = (v_world[0], v_world[1], 0.0)  # world, vertical unknown -> 0
        # body-frame angular velocity: root_attitude's (x, y, -z) inverse.
        qvel[3:6] = (pitch_rate, yaw_rate, -roll_rate)
        qvel[6:] = joint_vel

        out = SimSample(
            qpos=qpos,
            qvel=qvel,
            q_hip=q_hip.copy(),
            dq_hip=dq_hip.copy(),
            dq_wheel=dq_wheel.copy(),
            q_calf=q_calf,
            dq_calf=dq_calf,
            base_pos=base_pos,
            base_quat=base_quat,
            leg_angle=leg_angle,
            leg_length=leg_length,
            leg_angle_rate=leg_angle_rate,
            leg_length_rate=leg_length_rate,
            joint_vel=joint_vel,
            pitch=pitch,
            roll=roll,
            yaw=yaw,
            pitch_rate=pitch_rate,
            roll_rate=roll_rate,
            yaw_rate=yaw_rate,
            v_body=np.array([v_forward, v_lateral], dtype=np.float64),
        )

        # Commit the integrated state only after everything succeeded.
        self._yaw = yaw
        self._xy = xy
        self._last_dt = step
        self._sample = out
        return out

    def to_observation_state(self) -> dict[str, np.ndarray | float]:
        """The fields ``build_observation`` consumes, as a plain dict.

        Returns exactly::

            {"q_hip", "dq_hip", "dq_wheel", "pitch", "pitch_rate", "roll",
             "roll_rate", "yaw_rate", "v_body"}

        with ``(4,)``, ``(4,)``, ``(2,)``, floats, floats, floats, floats,
        float and ``(2,)`` respectively (``v_body = [forward, lateral]``).
        The caller wraps this into its own ``RobotState``-like dataclass; that
        is why this module never imports ``protocol``.

        Raises:
            RuntimeError: if no :meth:`update` has produced a sample yet
                (including right after :meth:`reset`).
        """
        current = self._sample
        if current is None:
            raise RuntimeError(
                "RealToSim.to_observation_state() needs a sample: call "
                "update() first (reset() clears the previous one)"
            )
        return {
            "q_hip": current.q_hip.copy(),
            "dq_hip": current.dq_hip.copy(),
            "dq_wheel": current.dq_wheel.copy(),
            "pitch": current.pitch,
            "pitch_rate": current.pitch_rate,
            "roll": current.roll,
            "roll_rate": current.roll_rate,
            "yaw_rate": current.yaw_rate,
            "v_body": current.v_body.copy(),
        }

    # -- internals -----------------------------------------------------------
    def _step_dt(self, sample: object, dt: float | None) -> float:
        """Resolve and validate the dead-reckoning step."""
        if dt is not None:
            step = _finite_scalar(dt, "dt")
        else:
            sample_dt = getattr(sample, "dt", None)
            step = self._last_dt if sample_dt is None else _finite_scalar(sample_dt, "dt")
        if step < 0.0:
            raise ValueError(f"dt must be >= 0, got {step!r}")
        return step

    def _base_height(self, leg_length: np.ndarray, leg_angle: np.ndarray) -> float:
        """Base-origin height estimate, clamped to the sane range (see module doc)."""
        if not self.base_height_from_legs:
            return float(self.nominal_base_height)
        height = (
            float(np.mean(leg_length * np.cos(leg_angle)))
            + self.wheel_radius
            - self.hip_offset_z
        )
        return min(max(height, float(self._z_min)), float(self._z_max))
