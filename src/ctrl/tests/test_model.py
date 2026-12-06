"""Kinematics tests: MJCF cross-checks plus the two rate conventions.

The MuJoCo part re-derives the deployment model from the robot description:

* load ``src/ppo/wheelleg_ppo/assets/wheelleg.xml``,
* set the four ``thigh_joint_*`` to a random pose,
* solve the four passive ``calf_joint_*`` so the ``connect`` equality site pairs
  coincide (``mj_kinematics`` + ``scipy.optimize.least_squares``),
* compare the closed-loop angles, the virtual-leg state and -- by solving again
  at ``q +/- eps*dq`` -- the reconstructed calf *rates*.

That is the only independent source of truth for the closed chain; if MuJoCo or
scipy is missing, only those tests skip and the numpy-only ones still run.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ctrl import model as M

XML_JOINT_ORDER = M.JOINT_ORDER  # the order under test

RMS = 1e-6  # angle / rate tolerance for the closed-chain comparison


# =============================================================================
# MuJoCo harness
# =============================================================================


class Mjcf:
    """Tiny wrapper around the MJCF used by the cross-checks."""

    def __init__(self, xml) -> None:
        mujoco = pytest.importorskip("mujoco")
        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)

        def name(objtype, index):
            return mujoco.mj_id2name(self.model, objtype, index)

        self.qadr = {
            name(mujoco.mjtObj.mjOBJ_JOINT, j): int(self.model.jnt_qposadr[j])
            for j in range(self.model.njnt)
        }
        self.body = {
            name(mujoco.mjtObj.mjOBJ_BODY, b): b for b in range(self.model.nbody)
        }
        #: connect pairs (site ids) of the two closed loops, in model order
        self.pairs = [
            (int(self.model.eq_obj1id[e]), int(self.model.eq_obj2id[e]))
            for e in range(self.model.neq)
        ]
        self.calf_qadr = {
            leg["calfA"]: self.qadr[leg["calfA"]] for leg in M.LEGS
        } | {leg["calfE"]: self.qadr[leg["calfE"]] for leg in M.LEGS}

        self.up: np.ndarray | None = None  # filled by planar_pose()
        self.fwd: np.ndarray | None = None
        self.origin: np.ndarray | None = None

    # -- geometry ------------------------------------------------------------
    def solve(self, q_hip4) -> dict[str, float]:
        """Close the two 4-bars for a hip pose; returns ``{calf_name: angle}``."""
        mujoco, model, data = self.mujoco, self.model, self.data
        mujoco.mj_resetData(model, data)
        qpos = np.zeros(model.nq)
        # base upright, which is the frame the deployment model is written in
        qpos[3:7] = (0.7071067811865476, 0.7071067811865476, 0.0, 0.0)
        for k, leg in enumerate(M.LEGS):
            qpos[self.qadr[leg["hipA"]]] = q_hip4[2 * k]
            qpos[self.qadr[leg["hipE"]]] = q_hip4[2 * k + 1]
        calf_names = [leg["calfA"] for leg in M.LEGS] + [
            leg["calfE"] for leg in M.LEGS
        ]
        calf_qadr = np.array([self.qadr[name] for name in calf_names])

        def residual(x):
            q = qpos.copy()
            q[calf_qadr] = x
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            return np.concatenate(
                [(data.site_xpos[a] - data.site_xpos[b]) for a, b in self.pairs]
            )

        solution = least_squares_5(residual, np.zeros(4))
        data.qpos[:] = np.where(np.isin(np.arange(model.nq), calf_qadr), 0.0, qpos)
        data.qpos[calf_qadr] = solution
        mujoco.mj_kinematics(model, data)
        self.planar_pose()
        return {name: float(solution[i]) for i, name in enumerate(calf_names)}

    def planar_pose(self) -> None:
        """Cache the base-frame ``(forward, up)`` axes for the current pose."""
        rot = np.asarray(self.data.xmat[self.body["base_link"]]).reshape(3, 3)
        self.up = rot[:, 1]
        self.fwd = -rot[:, 2]
        self.origin = np.asarray(self.data.xpos[self.body["base_link"]]).copy()

    def planar(self, world_pos) -> np.ndarray:
        delta = np.asarray(world_pos) - self.origin
        return np.array([delta @ self.fwd, delta @ self.up])

    def leg_state_from_mjcf(self, leg_index: int) -> tuple[float, float]:
        """``(L0, leg_angle)`` of one leg, measured from the solved pose."""
        geom = M.GEOMETRY[leg_index]
        wheel_name = "wheel_link_1" if leg_index == 0 else "wheel_link_2"
        wheel = self.planar(self.data.xpos[self.body[wheel_name]])
        mid = 0.5 * (geom.A + geom.E)
        vec = wheel - mid
        L0 = float(np.linalg.norm(vec))
        leg_angle = math.atan2(float(vec[1]), float(vec[0])) + math.pi / 2.0
        return L0, leg_angle


def least_squares_5(residual, x0):
    """``scipy.optimize.least_squares`` with tight tolerances."""
    scipy_optimize = pytest.importorskip("scipy.optimize")
    return scipy_optimize.least_squares(
        residual, x0, xtol=1e-15, ftol=1e-15, gtol=1e-15
    ).x


@pytest.fixture(scope="module")
def mjcf(wheelleg_xml) -> Mjcf:
    return Mjcf(wheelleg_xml)


POSES = [
    np.zeros(4),
    np.array([0.10, -0.08, 0.06, 0.12]),
    np.array([-0.2072, -0.1316, 0.1506, 0.0411]),
    np.array([0.22, 0.18, -0.15, -0.20]),
]


# =============================================================================
# numpy-only tests (no MuJoCo needed)
# =============================================================================


def test_nominal_leg_length_matches_the_training_task():
    assert M.NOMINAL_LEG_LENGTH == pytest.approx(0.058434746, abs=1e-12)
    assert M.NOMINAL_LEG_LENGTH == pytest.approx(
        0.5 * (M.GEOMETRY[0].L0_nominal + M.GEOMETRY[1].L0_nominal)
    )


def test_joint_order_is_the_mjcf_order():
    assert len(M.JOINT_ORDER) == 10
    assert len(set(M.JOINT_ORDER)) == 10
    assert XML_JOINT_ORDER == (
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
    assert M.CALF_JOINT_INDICES == (1, 4, 6, 9)
    assert [M.JOINT_ORDER[i] for i in M.CALF_JOINT_INDICES] == list(M.CALF_JOINT_NAMES)
    assert M.CALF_SIGN == {
        "calf_joint_1": 1.0,
        "calf_joint_2": 1.0,
        "calf_joint_3": -1.0,
        "calf_joint_4": 1.0,
    }


def test_design_pose_is_the_calf_zero():
    for geom in M.GEOMETRY:
        q_a, q_e, dq_a, dq_e = M.leg_calf_state(geom, 0.0, 0.0, 0.0, 0.0)
        assert q_a == 0.0 and q_e == 0.0
        assert dq_a == 0.0 and dq_e == 0.0
        L0, leg_angle, C = M.leg_fk(geom, 0.0, 0.0)
        assert L0 == pytest.approx(geom.L0_nominal, abs=1e-6)
        assert leg_angle == pytest.approx(
            math.atan2(*(C - 0.5 * (geom.A + geom.E))[::-1]) + math.pi / 2.0
        )


def test_joint_state_shapes_and_order():
    q = np.array([0.05, -0.04, 0.03, -0.02])
    dq = np.array([0.6, -0.5, 0.4, -0.3])
    dw = np.array([7.0, -8.0])
    js = M.joint_state(q, dq, dw, pitch=0.1)
    for key, dim in (
        ("leg_angle", 2),
        ("leg_angle_rate", 2),
        ("leg_length", 2),
        ("leg_length_rate", 2),
        ("joint_vel", 10),
        ("q_calf", 4),
        ("dq_calf", 4),
        ("L0", 2),
    ):
        assert js[key].shape == (dim,), key
        assert np.all(np.isfinite(js[key])), key

    # JOINT_ORDER mapping of the directly measured joints
    assert js["joint_vel"][0] == pytest.approx(dq[0])  # thigh_joint_1 (L_A)
    assert js["joint_vel"][3] == pytest.approx(dq[1])  # thigh_joint_2 (L_E)
    assert js["joint_vel"][5] == pytest.approx(dq[3])  # thigh_joint_3 (R_E)
    assert js["joint_vel"][8] == pytest.approx(dq[2])  # thigh_joint_4 (R_A)
    assert js["joint_vel"][2] == pytest.approx(dw[0])  # wheel_joint_1
    assert js["joint_vel"][7] == pytest.approx(dw[1])  # wheel_joint_2
    # the reconstructed calves land in the calf slots
    np.testing.assert_allclose(js["joint_vel"][list(M.CALF_JOINT_INDICES)], js["dq_calf"])
    # pitch is added to the leg angle only
    plain = M.joint_state(q, dq, dw, pitch=0.0)
    np.testing.assert_allclose(js["leg_angle"], plain["leg_angle"] + 0.1)
    np.testing.assert_allclose(js["leg_angle_rate"], plain["leg_angle_rate"])
    np.testing.assert_allclose(js["leg_length"], plain["L0"] - M.NOMINAL_LEG_LENGTH)


def _true_rate(geom, q_a, q_e, dq_a, dq_e, what: str, step: float = 1e-6) -> float:
    """Un-normalised time derivative of a leg quantity, by central difference."""
    hi = M.leg_kinematics(geom, q_a + step * dq_a, q_e + step * dq_e)
    lo = M.leg_kinematics(geom, q_a - step * dq_a, q_e - step * dq_e)
    if what == "L0":
        return (hi.L0 - lo.L0) / (2.0 * step)
    if what == "leg_angle":
        return (hi.leg_angle - lo.leg_angle) / (2.0 * step)
    raise ValueError(what)


@pytest.mark.parametrize(
    "q_a, q_e, dq_a, dq_e",
    [
        (0.12, -0.08, 1.7, -0.6),
        (-0.2072, -0.1316, -1.6235, -0.2675),
        (0.05, 0.04, 0.0008, -0.0004),  # slow motion, inside the 1e-3 clamp
    ],
)
def test_rate_terms_keep_the_reference_quirk(q_a, q_e, dq_a, dq_e):
    """``leg_length_rate``/``leg_angle_rate`` are NOT time derivatives.

    ``kinematics.leg_state`` divides by ``2 * eps`` while perturbing by
    ``h * dq`` with ``h = eps / max(speed, 1e-3)``, so the value it reports is
    ``d(true)/dt / max(speed, 1e-3)``.  That is what the policy saw during
    training; this test locks it so a later "fix" cannot silently change the
    observation.
    """
    geom = M.GEOMETRY[0]
    quirk = max(math.hypot(dq_a, dq_e), 1e-3)
    L0, leg_angle, dL0, dleg_angle = M.leg_state(geom, q_a, q_e, dq_a, dq_e)

    dL0_true = _true_rate(geom, q_a, q_e, dq_a, dq_e, "L0")
    dangle_true = _true_rate(geom, q_a, q_e, dq_a, dq_e, "leg_angle")
    # rel=1e-4 because the reference differentiates over |h*dq| = eps instead of
    # taking the analytic limit: its truncation error grows with h = eps/quirk
    # (h = 0.1 rad for the slow case, which is why the tolerance is not tighter).
    assert dL0 == pytest.approx(dL0_true / quirk, rel=1e-4, abs=1e-12)
    assert dleg_angle == pytest.approx(dangle_true / quirk, rel=1e-4, abs=1e-12)
    if quirk > 1.2:  # not equal to the true rate, i.e. the quirk is real
        assert abs(dL0 - dL0_true) > 0.1 * abs(dL0_true)


def test_calf_rates_are_true_radians_per_second():
    """``dq_calf`` must be a real rate: equal to the closure FD at any eps.

    Verified here with our own FK; ``test_calf_rates_match_mujoco`` repeats it
    against the MJCF closure.
    """
    q = np.array([-0.2072, -0.1316, 0.1506, 0.0411])
    dq = np.array([-1.6235, -0.2675, -0.0838, -1.361])
    js = M.joint_state(q, dq, np.zeros(2))
    for step in (1e-5, 1e-6, 1e-7):
        q_hi = M.joint_state(q + step * dq, dq, np.zeros(2))["q_calf"]
        q_lo = M.joint_state(q - step * dq, dq, np.zeros(2))["q_calf"]
        np.testing.assert_allclose(
            js["dq_calf"], (q_hi - q_lo) / (2.0 * step), atol=1e-6,
            err_msg=f"dq_calf is not an eps-independent rate (eps={step})",
        )


def test_calf_rates_are_not_the_quirky_normalisation():
    """Guard against rescaling ``dq_calf`` the way the rate terms are."""
    q = np.array([0.2, 0.1, -0.1, -0.2])
    dq = np.array([1.5, 0.9, -1.1, -0.7])
    js = M.joint_state(q, dq, np.zeros(2))
    step = 1e-6
    q_hi = M.joint_state(q + step * dq, dq, np.zeros(2))["q_calf"]
    q_lo = M.joint_state(q - step * dq, dq, np.zeros(2))["q_calf"]
    true_rate = (q_hi - q_lo) / (2.0 * step)
    speed = max(math.hypot(dq[0], dq[1]), math.hypot(dq[2], dq[3]))
    assert speed > 1.2
    assert np.max(np.abs(js["dq_calf"] - true_rate / speed)) > 1e-3


# =============================================================================
# MuJoCo cross-checks
# =============================================================================


def test_joint_order_matches_the_mjcf(mjcf: Mjcf):
    order = [
        mjcf.mujoco.mj_id2name(mjcf.model, mjcf.mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in range(1, mjcf.model.njnt)  # skip base_free_joint
    ]
    assert tuple(order) == M.JOINT_ORDER


@pytest.mark.parametrize("pose", POSES)
def test_calf_angles_match_mujoco(mjcf: Mjcf, pose):
    solved = mjcf.solve(pose)
    for k, geom in enumerate(M.GEOMETRY):
        q_a, q_e, dq_a, dq_e = M.leg_calf_state(geom, pose[2 * k], pose[2 * k + 1], 0.0, 0.0)
        assert q_a == pytest.approx(solved[M.LEGS[k]["calfA"]], abs=1e-6)
        assert q_e == pytest.approx(solved[M.LEGS[k]["calfE"]], abs=1e-6)


@pytest.mark.parametrize("pose", POSES)
def test_virtual_leg_state_matches_mujoco(mjcf: Mjcf, pose):
    mjcf.solve(pose)
    for k, geom in enumerate(M.GEOMETRY):
        L0, leg_angle, _ = M.leg_fk(geom, pose[2 * k], pose[2 * k + 1])
        L0_mj, angle_mj = mjcf.leg_state_from_mjcf(k)
        assert L0 == pytest.approx(L0_mj, abs=1e-5)
        assert leg_angle == pytest.approx(angle_mj, abs=1e-5)


@pytest.mark.parametrize("eps", [1e-5, 1e-6])
def test_calf_rates_match_mujoco(mjcf: Mjcf, eps):
    """Closure finite difference against the deployment reconstruction."""
    q = np.array([-0.2072, -0.1316, 0.1506, 0.0411])
    dq = np.array([-1.6235, -0.2675, -0.0838, -1.361])
    hi = mjcf.solve(q + eps * dq)
    lo = mjcf.solve(q - eps * dq)
    mjcf.solve(q)  # restore the pose under test (solve() re-caches the frame)

    js = M.joint_state(q, dq, np.zeros(2))
    for i, name in enumerate(M.CALF_JOINT_NAMES):
        expected = (hi[name] - lo[name]) / (2.0 * eps)
        assert js["dq_calf"][i] == pytest.approx(expected, abs=1e-6), name


def test_mujoco_closed_loop_is_solved_tightly(mjcf: Mjcf):
    """Sanity check of the harness itself: the equality pairs coincide."""
    pose = np.array([0.15, -0.12, 0.09, 0.05])
    mjcf.solve(pose)
    data = mjcf.data
    for site_a, site_b in mjcf.pairs:
        assert np.allclose(data.site_xpos[site_a], data.site_xpos[site_b], atol=1e-9)
