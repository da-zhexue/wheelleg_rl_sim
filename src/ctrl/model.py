"""Deployment kinematics of the wheel-leg robot (numpy only).

This is a faithful port of ``src/ppo/wheelleg_ppo/tasks/kinematics.py`` (the
model the PPO policy was trained with) plus the one piece of state the
simulation gets for free but the real robot cannot measure: the four **passive
calf (knee) joints**, which have no encoders.  They are reconstructed from the
two hip encoders of each leg, which is exact because the diamond 4-bar is a
one-degree-of-freedom closed chain once the hip angles are known.

Frame convention (identical to the MJCF and to ``src/lqr/controller.py``)
-----------------------------------------------------------------------
The leg lives in the sagittal plane of the body: ``(forward, up)`` is
``(-z_body, +y_body)`` of ``urdf/MuJoCo/robot/robot.xml``.  Hip "A" is the
thigh of the ``..._1``/``..._4`` chain and hip "E" the ``..._2``/``..._3`` one::

    L leg: A = thigh_joint_1, E = thigh_joint_2, calves calf_joint_1/2,
           wheel = wheel_joint_1
    R leg: A = thigh_joint_4, E = thigh_joint_3, calves calf_joint_4/3,
           wheel = wheel_joint_2

The hip angles ``q_a``/``q_e`` are the PPO-order values of
``usb_vcp_state_t`` (positive in the simulation's direction).  All geometry
constants are the ones measured from the compiled MJCF by the training task;
they are not re-derived here.

Functions
---------
``leg_fk``         ``L0`` (virtual leg length), ``leg_angle``, wheel centre ``C``
``leg_state``      the same plus ``dL0`` / ``dleg_angle``
``leg_full_state`` adds the reconstructed calf angles *and* rates
``joint_state``    the whole per-tick state the observation needs

Rates use the reference's directional-derivative trick: the FK is evaluated
twice more along the joint-velocity direction, so ``|h * dq| == eps`` with
``eps = 1e-4`` and the derivative is ``(f(+eps) - f(-eps)) / (2 * eps)``.  That
keeps the port a literal transcription instead of a second, independently
wrongable derivation.

Two rate conventions -- read before "fixing" anything
----------------------------------------------------
``kinematics.leg_state`` perturbs the joints by ``h * dq`` with
``h = eps / max(||dq||, 1e-3)`` but still divides by ``2 * eps``.  The result is
therefore **not** a time derivative: it is the directional derivative along the
*unit* joint-velocity direction, i.e. ``d(true quantity)/dt / max(||dq||, 1e-3)``
(bounded per radian of joint-space arc, independent of speed).  Whatever that
quirk is, it is what the policy was trained on for the ``leg_angle_rate`` and
``leg_length_rate`` observation terms, so ``leg_full_state`` deliberately
reproduces it for ``dL0`` / ``dleg_angle``.

The ``joint_vel`` observation term is different: it is ``mdp.joint_vel_rel``,
i.e. the simulator's **true** joint velocities in rad/s.  The reconstructed calf
rates handed to ``joint_vel`` are therefore rescaled back to true rad/s inside
``leg_full_state`` (``* max(speed, 1e-3)``).  Mixing the two conventions is the
easy mistake here: ``leg_length_rate`` must stay quirky, ``dq_calf`` must be a
real rate.

Calf reconstruction
-------------------
The calf joint angle is the angle between the thigh link and the calf link.
With ``phi1`` the A -> B thigh direction, ``phi4`` the E -> D one, ``phi2`` the
B -> C calf direction and ``phi3`` the D -> C one::

    q_calf(A side) = SIGMA * ((phi2 - phi1) - baseline_a)
    q_calf(E side) = SIGMA * ((phi3 - phi4) - baseline_e)

where ``baseline_*`` is the same bracket evaluated at the design pose
``q_a = q_e = 0`` (so ``q_calf`` is exactly 0 there, matching the MJCF init
state) and ``SIGMA = +1`` for ``calf_joint_1``, ``calf_joint_2`` and
``calf_joint_4`` but ``-1`` for ``calf_joint_3``: the right leg's E joint turns
the other way because that calf is mounted mirrored.  ``tests/test_model.py``
re-derives all of this against MuJoCo by closing the ``connect`` equality
constraints numerically.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "LEGS",
    "GEOMETRY",
    "NOMINAL_LEG_LENGTH",
    "LegGeometry",
    "LegKinematics",
    "LegState",
    "JOINT_ORDER",
    "CALF_JOINT_NAMES",
    "CALF_JOINT_INDICES",
    "CALF_SIGN",
    "leg_kinematics",
    "leg_fk",
    "leg_state",
    "leg_calf_state",
    "leg_full_state",
    "joint_state",
]

# =============================================================================
# Geometry (copied from src/ppo/wheelleg_ppo/tasks/kinematics.py)
# =============================================================================


@dataclass(frozen=True)
class LegGeometry:
    """Planar diamond 4-bar of one side (body frame, forward/up coordinates).

    ``name``/``calfA``/``calfE`` are deployment-only additions (the training
    task looks the joint names up through :data:`LEGS`); they let the calf
    reconstruction work from a geometry alone.
    """

    A: np.ndarray  # noqa: N815 - names follow the MJCF / training task
    E: np.ndarray  # noqa: N815
    l1: float
    l2: float
    l3: float
    l4: float
    phiA0: float
    phiE0: float
    sA: float
    sE: float
    sW: float
    L0_nominal: float
    name: str = ""
    calfA: str = ""
    calfE: str = ""


#: Leg order: L = (thigh 1, thigh 2), R = (thigh 4, thigh 3).
LEGS: tuple[dict[str, str], ...] = (
    {
        "name": "L",
        "hipA": "thigh_joint_1",
        "hipE": "thigh_joint_2",
        "calfA": "calf_joint_1",
        "calfE": "calf_joint_2",
        "wheel": "wheel_joint_1",
    },
    {
        "name": "R",
        "hipA": "thigh_joint_4",
        "hipE": "thigh_joint_3",
        "calfA": "calf_joint_4",
        "calfE": "calf_joint_3",
        "wheel": "wheel_joint_2",
    },
)

GEOMETRY: tuple[LegGeometry, ...] = (
    LegGeometry(
        A=np.array([-0.0395, 0.0365]),
        E=np.array([0.039440290, 0.036429861]),
        l1=0.072500018,
        l2=0.139999966,
        l3=0.139999966,
        l4=0.072500018,
        phiA0=2.614512216,
        phiE0=0.547072464,
        sA=-1.0,
        sE=-1.0,
        sW=-1.0,
        L0_nominal=0.059056716,
        name=LEGS[0]["name"],
        calfA=LEGS[0]["calfA"],
        calfE=LEGS[0]["calfE"],
    ),
    LegGeometry(
        A=np.array([-0.0395, 0.0365]),
        E=np.array([0.0395, 0.0365]),
        l1=0.0725,
        l2=0.14,
        l3=0.14,
        l4=0.0725,
        phiA0=2.444806863,
        phiE0=0.509295832,
        sA=1.0,
        sE=1.0,
        sW=1.0,
        L0_nominal=0.057812776,
        name=LEGS[1]["name"],
        calfA=LEGS[1]["calfA"],
        calfE=LEGS[1]["calfE"],
    ),
)

NOMINAL_LEG_LENGTH: float = 0.5 * (GEOMETRY[0].L0_nominal + GEOMETRY[1].L0_nominal)
"""(= 0.058434746 m) Virtual leg length of the nominal stance.

The training task subtracts this value from ``L0`` in both the ``leg_length``
observation and the leg-length command, so ``src/ctrl`` must use the same number
or the policy sees a constant height offset.
"""

#: MJCF joint order used by the ``joint_vel`` observation term (10 joints:
#: 4 hips, 4 passive calves, 2 wheels).  This is the model's own joint order --
#: do not sort it, the policy was trained on it.
JOINT_ORDER: tuple[str, ...] = (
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

#: The four passive knee joints, in the order of ``joint_state()["q_calf"]``.
CALF_JOINT_NAMES: tuple[str, ...] = (
    "calf_joint_1",
    "calf_joint_2",
    "calf_joint_3",
    "calf_joint_4",
)

CALF_JOINT_INDICES: tuple[int, ...] = tuple(
    JOINT_ORDER.index(name) for name in CALF_JOINT_NAMES
)
"""``joint_vel`` indices of :data:`CALF_JOINT_NAMES` (1, 4, 6, 9)."""

#: Sign of each calf joint relative to ``phi_knee - phi_thigh`` (see the module
#: docstring).  Measured against MuJoCo; the two E joints do not share a sign.
CALF_SIGN: dict[str, float] = {
    "calf_joint_1": 1.0,
    "calf_joint_2": 1.0,
    "calf_joint_3": -1.0,
    "calf_joint_4": 1.0,
}

EPS = 1e-4
"""Step of the directional derivative, same value as the training task."""


# =============================================================================
# Forward kinematics
# =============================================================================


@dataclass(frozen=True)
class LegKinematics:
    """One leg at one pose."""

    L0: float
    leg_angle: float
    C: np.ndarray
    B: np.ndarray
    D: np.ndarray
    phi1: float
    phi2: float
    phi3: float
    phi4: float


def _direction(origin: np.ndarray, tip: np.ndarray) -> float:
    """Angle of ``tip - origin`` in the sagittal plane."""
    return math.atan2(float(tip[1] - origin[1]), float(tip[0] - origin[0]))


def leg_kinematics(geom: LegGeometry, q_a: float, q_e: float) -> LegKinematics:
    """Closed-chain FK of one leg, including the four link directions.

    Args:
        geom: leg geometry (one entry of :data:`GEOMETRY`).
        q_a: hip-A joint angle [rad], simulation sign convention.
        q_e: hip-E joint angle [rad].

    Returns:
        A :class:`LegKinematics`; ``C`` is the wheel centre, ``B``/``D`` the two
        knees.  ``phi2``/``phi3`` are the calf-link directions used by the
        passive-joint reconstruction.
    """
    phi1 = geom.phiA0 + geom.sA * q_a
    phi4 = geom.phiE0 + geom.sE * q_e
    a, e = geom.A, geom.E
    b = a + geom.l1 * np.array([math.cos(phi1), math.sin(phi1)])
    d = e + geom.l4 * np.array([math.cos(phi4), math.sin(phi4)])

    delta = d - b
    dist = float(np.linalg.norm(delta))
    l2, l3 = geom.l2, geom.l3
    # Keep the two knee circles intersecting.  The reference divides by the
    # clamped distance (not by |delta|), so do the same to stay identical.
    dist = min(max(dist, abs(l2 - l3) + 1e-6), l2 + l3 - 1e-6)
    ex = delta / dist
    along = (l2 * l2 - l3 * l3 + dist * dist) / (2.0 * dist)
    height = math.sqrt(max(l2 * l2 - along * along, 0.0))
    base = b + along * ex
    normal = np.array([-ex[1], ex[0]])
    c1 = base + height * normal
    c2 = base - height * normal
    # The assembled mechanism is the lower intersection (below the hips).
    c = c1 if c1[1] < c2[1] else c2

    mid = 0.5 * (a + e)
    v = c - mid
    return LegKinematics(
        L0=float(np.linalg.norm(v)),
        leg_angle=math.atan2(float(v[1]), float(v[0])) + math.pi / 2.0,
        C=c,
        B=b,
        D=d,
        phi1=phi1,
        phi2=_direction(b, c),
        phi3=_direction(d, c),
        phi4=phi4,
    )


def leg_fk(
    geom: LegGeometry, q_a: float, q_e: float
) -> tuple[float, float, np.ndarray]:
    """Hip angles -> ``(L0, leg_angle, C)``, exactly as ``kinematics.leg_fk``."""
    kin = leg_kinematics(geom, q_a, q_e)
    return kin.L0, kin.leg_angle, kin.C


@dataclass(frozen=True)
class LegState:
    """One leg's full kinematic state (virtual leg + reconstructed knees)."""

    L0: float
    leg_angle: float
    dL0: float
    dleg_angle: float
    q_calf_a: float
    q_calf_e: float
    dq_calf_a: float
    dq_calf_e: float


def _design_pose(geom: LegGeometry) -> tuple[float, float]:
    """``phi2 - phi1`` and ``phi3 - phi4`` at the design pose ``q_a = q_e = 0``."""
    kin = leg_kinematics(geom, 0.0, 0.0)
    return kin.phi2 - kin.phi1, kin.phi3 - kin.phi4


#: Per-leg design-pose reference of the calf angles (module constant).
_DESIGN_POSE: tuple[tuple[float, float], ...] = tuple(
    _design_pose(geom) for geom in GEOMETRY
)


def _calf_factor(geom: LegGeometry) -> tuple[float, float]:
    """``(SIGMA_a, SIGMA_e)`` of a leg; +1 for an unnamed geometry."""
    return (
        CALF_SIGN.get(geom.calfA, 1.0),
        CALF_SIGN.get(geom.calfE, 1.0),
    )


def leg_full_state(
    geom: LegGeometry,
    q_a: float,
    q_e: float,
    dq_a: float,
    dq_e: float,
    eps: float = EPS,
    baseline: tuple[float, float] | None = None,
) -> LegState:
    """Everything one leg contributes: virtual-leg state + passive calf state.

    The three FK evaluations are shared by the virtual-leg rates and the calf
    reconstruction, so one control tick costs six FK calls in total.

    Args:
        geom: leg geometry.
        q_a, q_e: hip angles [rad].
        dq_a, dq_e: hip rates [rad/s].
        eps: directional-derivative step (``1e-4`` as in training).
        baseline: design-pose calf reference; computed from ``geom`` when
            omitted (cache it when calling in a loop).
    """
    if baseline is None:
        baseline = _design_pose(geom)
    kin = leg_kinematics(geom, q_a, q_e)

    speed = math.hypot(dq_a, dq_e)
    h = eps / max(speed, 1e-3)  # |h * dq| == eps
    kin_p = leg_kinematics(geom, q_a + h * dq_a, q_e + h * dq_e)
    kin_m = leg_kinematics(geom, q_a - h * dq_a, q_e - h * dq_e)
    scale = 0.5 / eps

    # Convention 1 (training-exact, *not* a time derivative):
    #   dL0, dleg_angle = (f(+h dq) - f(-h dq)) / (2 eps)
    #                  = d(true)/dt / max(speed, 1e-3)
    # This is what leg_geometry.leg_state returns and what the policy saw for the
    # leg_length_rate / leg_angle_rate observations -- keep it verbatim.
    dL0 = (kin_p.L0 - kin_m.L0) * scale
    dleg_angle = (kin_p.leg_angle - kin_m.leg_angle) * scale

    # Convention 2 (true rad/s, needed by the joint_vel observation):
    # phi1/phi4 are the hip angles themselves, so their rates are exact; the
    # differentiated phi2/phi3 carry convention 1 and are rescaled back to rad/s.
    quirk = max(speed, 1e-3)
    dphi1 = geom.sA * dq_a
    dphi4 = geom.sE * dq_e
    dphi2 = (kin_p.phi2 - kin_m.phi2) * scale * quirk
    dphi3 = (kin_p.phi3 - kin_m.phi3) * scale * quirk

    sigma_a, sigma_e = _calf_factor(geom)
    return LegState(
        L0=kin.L0,
        leg_angle=kin.leg_angle,
        dL0=dL0,
        dleg_angle=dleg_angle,
        q_calf_a=sigma_a * ((kin.phi2 - kin.phi1) - baseline[0]),
        q_calf_e=sigma_e * ((kin.phi3 - kin.phi4) - baseline[1]),
        dq_calf_a=sigma_a * (dphi2 - dphi1),
        dq_calf_e=sigma_e * (dphi3 - dphi4),
    )


def leg_state(
    geom: LegGeometry,
    q_a: float,
    q_e: float,
    dq_a: float,
    dq_e: float,
    eps: float = EPS,
) -> tuple[float, float, float, float]:
    """``(L0, leg_angle, dL0, dleg_angle)``, exactly as ``kinematics.leg_state``."""
    st = leg_full_state(geom, q_a, q_e, dq_a, dq_e, eps=eps)
    return st.L0, st.leg_angle, st.dL0, st.dleg_angle


def leg_calf_state(
    geom: LegGeometry,
    q_a: float,
    q_e: float,
    dq_a: float,
    dq_e: float,
    eps: float = EPS,
) -> tuple[float, float, float, float]:
    """Reconstructed passive joints: ``(q_calf_a, q_calf_e, dq_calf_a, dq_calf_e)``."""
    st = leg_full_state(geom, q_a, q_e, dq_a, dq_e, eps=eps)
    return st.q_calf_a, st.q_calf_e, st.dq_calf_a, st.dq_calf_e


# =============================================================================
# Whole-robot state used by the observation
# =============================================================================


def joint_state(
    q_hip4,
    dq_hip4,
    dq_wheel2,
    *,
    pitch: float = 0.0,
) -> dict[str, np.ndarray]:
    """Per-tick kinematic state behind the joint-related observation terms.

    Args:
        q_hip4: four hip angles [rad], PPO order ``[L_A, L_E, R_A, R_E]``.
        dq_hip4: four hip rates [rad/s], same order.
        dq_wheel2: two wheel rates [rad/s], ``[L, R]``.
        pitch: body pitch [rad]; added to the leg angles to give the *world* leg
            angle the policy observes (the LQR state ``theta``).

    Returns:
        ``leg_angle`` (2) body leg angle + ``pitch``, ``leg_angle_rate`` (2)
        without the pitch rate, ``leg_length`` (2) ``L0 - NOMINAL_LEG_LENGTH``,
        ``leg_length_rate`` (2) [m/s], ``joint_vel`` (10) in :data:`JOINT_ORDER`,
        ``q_calf``/``dq_calf`` (4) in :data:`CALF_JOINT_NAMES` order, and the raw
        ``L0`` (2) [m].
    """
    q = np.asarray(q_hip4, dtype=np.float64).reshape(4)
    dq = np.asarray(dq_hip4, dtype=np.float64).reshape(4)
    dw = np.asarray(dq_wheel2, dtype=np.float64).reshape(2)

    leg_angle = np.empty(2)
    leg_angle_rate = np.empty(2)
    leg_length = np.empty(2)
    leg_length_rate = np.empty(2)
    q_calf_by_name: dict[str, float] = {}
    dq_calf_by_name: dict[str, float] = {}
    joint_vel_by_name: dict[str, float] = {}

    for k, (geom, names) in enumerate(zip(GEOMETRY, LEGS, strict=True)):
        st = leg_full_state(
            geom,
            float(q[2 * k]),
            float(q[2 * k + 1]),
            float(dq[2 * k]),
            float(dq[2 * k + 1]),
            baseline=_DESIGN_POSE[k],
        )
        leg_angle[k] = st.leg_angle
        leg_angle_rate[k] = st.dleg_angle
        leg_length[k] = st.L0 - NOMINAL_LEG_LENGTH
        leg_length_rate[k] = st.dL0

        q_calf_by_name[names["calfA"]] = st.q_calf_a
        q_calf_by_name[names["calfE"]] = st.q_calf_e
        dq_calf_by_name[names["calfA"]] = st.dq_calf_a
        dq_calf_by_name[names["calfE"]] = st.dq_calf_e

        joint_vel_by_name[names["hipA"]] = float(dq[2 * k])
        joint_vel_by_name[names["hipE"]] = float(dq[2 * k + 1])
        joint_vel_by_name[names["calfA"]] = st.dq_calf_a
        joint_vel_by_name[names["calfE"]] = st.dq_calf_e
        joint_vel_by_name[names["wheel"]] = float(dw[k])

    return {
        # World leg angle: the pod's leg angle plus the body pitch (LQR theta).
        "leg_angle": leg_angle + float(pitch),
        "leg_angle_rate": leg_angle_rate,
        "leg_length": leg_length,
        "leg_length_rate": leg_length_rate,
        "joint_vel": np.array(
            [joint_vel_by_name[name] for name in JOINT_ORDER], dtype=np.float64
        ),
        "q_calf": np.array(
            [q_calf_by_name[name] for name in CALF_JOINT_NAMES], dtype=np.float64
        ),
        "dq_calf": np.array(
            [dq_calf_by_name[name] for name in CALF_JOINT_NAMES], dtype=np.float64
        ),
        "L0": leg_length + NOMINAL_LEG_LENGTH,
    }
