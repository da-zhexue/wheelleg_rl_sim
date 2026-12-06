"""Tests for ``ctrl.real_to_sim``: the decoupled real -> sim state mapper.

Two kinds of tests, same split as ``test_model.py``:

* **numpy only** -- rest pose, quaternion composition (single axis and order),
  dead reckoning signs, base-height estimate, input validation, the
  observation-state dict, ``reset``, and the decoupling checks (an AST scan of
  the imports plus a subprocess import with the machine/heavy modules blocked).
* **MuJoCo cross-checks** (skipped when mujoco/scipy are missing) -- the
  four passive calves are re-derived by closing the MJCF ``connect``
  constraints with ``scipy.optimize.least_squares``, then compared with the
  mapper's ``qpos[7:]`` / ``qvel[6:]``; and the free-joint qvel layout is
  verified against ``mujoco.mj_integratePos`` (world linear + body angular).
"""

from __future__ import annotations

import ast
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from ctrl import model as M
from ctrl.real_to_sim import (
    BASE_POS0,
    BASE_QUAT0,
    JOINT_ORDER_MJCF,
    NQ,
    NV,
    RealSample,
    RealToSim,
)

TESTS_DIR = Path(__file__).resolve().parent
CTRL_DIR = TESTS_DIR.parent
SRC_DIR = CTRL_DIR.parent
MODULE_PATH = CTRL_DIR / "real_to_sim.py"


# =============================================================================
# Helpers
# =============================================================================


def zeros_sample(**overrides) -> RealSample:
    """A ``RealSample`` with everything zero, then ``overrides`` applied."""
    fields = {
        "q_hip": np.zeros(4),
        "dq_hip": np.zeros(4),
        "dq_wheel": np.zeros(2),
        "pitch": 0.0,
        "pitch_rate": 0.0,
        "roll": 0.0,
        "roll_rate": 0.0,
        "yaw_rate": 0.0,
    }
    fields.update(overrides)
    return RealSample(**fields)


def quat_to_mat(quat) -> np.ndarray:
    """Rotation matrix of a wxyz quaternion (independent of the module's code)."""
    w, x, y, z = (float(v) for v in quat)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def quat_mul(a, b) -> np.ndarray:
    """Hamilton product in wxyz order."""
    aw, ax, ay, az = (float(v) for v in a)
    bw, bx, by, bz = (float(v) for v in b)
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def quat_conj(quat) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat)
    return np.array([w, -x, -y, -z])


def quat_rotvec(quat) -> np.ndarray:
    """Axis-angle vector of a unit quaternion (shortest arc)."""
    w = float(np.clip(quat[0], -1.0, 1.0))
    angle = 2.0 * math.acos(w)
    sin_half = math.sqrt(max(1.0 - w * w, 0.0))
    if sin_half < 1e-12:
        return np.zeros(3)
    return np.asarray(quat[1:], dtype=np.float64) / sin_half * angle


def rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Mjcf:
    """Minimal closure solver over the training MJCF (same as test_model's)."""

    def __init__(self, xml: Path) -> None:
        mujoco = pytest.importorskip("mujoco")
        optimize = pytest.importorskip("scipy.optimize")
        self.mujoco = mujoco
        self.optimize = optimize
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        self.qadr = {
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j): int(
                self.model.jnt_qposadr[j]
            )
            for j in range(self.model.njnt)
        }
        self.pairs = [
            (int(self.model.eq_obj1id[e]), int(self.model.eq_obj2id[e]))
            for e in range(self.model.neq)
        ]
        self.calf_names = list(M.CALF_JOINT_NAMES)
        self.calf_qadr = np.array([self.qadr[name] for name in self.calf_names])

    def solve(self, q_hip4) -> dict[str, float]:
        """Close the two 4-bars for a hip pose; returns ``{calf_name: angle}``."""
        mujoco, model, data = self.mujoco, self.model, self.data
        mujoco.mj_resetData(model, data)
        qpos = np.zeros(model.nq)
        # base upright: the frame the deployment model is written in
        qpos[3:7] = BASE_QUAT0
        for name, angle in zip(
            ("thigh_joint_1", "thigh_joint_2", "thigh_joint_4", "thigh_joint_3"),
            q_hip4,
            strict=True,
        ):
            qpos[self.qadr[name]] = float(angle)

        def residual(x):
            trial = qpos.copy()
            trial[self.calf_qadr] = x
            data.qpos[:] = trial
            mujoco.mj_kinematics(model, data)
            return np.concatenate(
                [data.site_xpos[a] - data.site_xpos[b] for a, b in self.pairs]
            )

        solution = self.optimize.least_squares(
            residual, np.zeros(4), xtol=1e-15, ftol=1e-15, gtol=1e-15
        ).x
        return {
            name: float(solution[i]) for i, name in enumerate(self.calf_names)
        }


@pytest.fixture(scope="module")
def mjcf(wheelleg_xml) -> Mjcf:
    return Mjcf(wheelleg_xml)


POSES = [
    np.zeros(4),
    np.array([0.10, -0.08, 0.06, 0.12]),
    np.array([-0.2072, -0.1316, 0.1506, 0.0411]),
    np.array([0.22, 0.18, -0.15, -0.20]),
]

RATE_CASES = [
    (
        np.array([-0.2072, -0.1316, 0.1506, 0.0411]),
        np.array([-1.6235, -0.2675, -0.0838, -1.361]),
    ),
    (
        np.array([0.10, -0.08, 0.06, 0.12]),
        np.array([1.7, -0.6, -0.9, 0.8]),
    ),
    (
        np.array([0.22, 0.18, -0.15, -0.20]),
        np.array([-2.1, 1.4, 2.0, -1.1]),
    ),
]

#: MJCF slot of every calf, from the joint order itself (1, 4, 6, 9).
CALF_SLOT = {name: JOINT_ORDER_MJCF.index(name) for name in M.CALF_JOINT_NAMES}


# =============================================================================
# Layout constants
# =============================================================================


def test_layout_constants():
    assert NQ == 17 and NV == 16
    assert len(JOINT_ORDER_MJCF) == 10
    assert len(set(JOINT_ORDER_MJCF)) == 10
    assert JOINT_ORDER_MJCF == M.JOINT_ORDER
    assert JOINT_ORDER_MJCF[:3] == ("thigh_joint_1", "calf_joint_1", "wheel_joint_1")
    assert M.CALF_JOINT_INDICES == (1, 4, 6, 9)
    assert CALF_SLOT == {
        "calf_joint_1": 1,
        "calf_joint_2": 4,
        "calf_joint_3": 6,
        "calf_joint_4": 9,
    }
    assert BASE_POS0 == (0.0, 0.0, 0.0514)
    assert BASE_QUAT0 == (0.7071067811865476, 0.7071067811865476, 0.0, 0.0)


# =============================================================================
# Rest pose
# =============================================================================


def test_rest_pose_qpos_is_the_documented_initial_state():
    mapper = RealToSim(base_height_from_legs=False)
    sample = mapper.update(zeros_sample())

    expected = np.zeros(NQ)
    expected[0:3] = BASE_POS0
    expected[3:7] = BASE_QUAT0
    np.testing.assert_allclose(sample.qpos, expected, atol=1e-12)
    np.testing.assert_allclose(sample.base_quat, BASE_QUAT0, atol=1e-12)
    np.testing.assert_array_equal(sample.qvel, np.zeros(NV))
    assert sample.yaw == 0.0
    assert np.all(np.isfinite(sample.qpos))
    assert np.all(np.isfinite(sample.qvel))


def test_rest_pose_matches_the_mjcf_initial_pose(mjcf: Mjcf):
    sample = RealToSim(base_height_from_legs=False).update(zeros_sample())
    qpos0 = np.asarray(mjcf.model.qpos0, dtype=np.float64)
    np.testing.assert_allclose(sample.qpos[0:2], qpos0[0:2], atol=1e-12)
    np.testing.assert_allclose(sample.qpos[3:7], qpos0[3:7], atol=1e-12)
    np.testing.assert_allclose(sample.qpos[7:], qpos0[7:], atol=1e-12)
    # BASE_POS0 is the documented 0.0514 m; the compiled MJCF says 0.051361045.
    assert sample.qpos[2] == pytest.approx(float(qpos0[2]), abs=1e-4)


def test_rest_pose_with_the_leg_based_height_is_within_2mm_of_qpos0(mjcf: Mjcf):
    sample = RealToSim().update(zeros_sample())
    qpos0 = np.asarray(mjcf.model.qpos0, dtype=np.float64)
    assert sample.qpos[2] == pytest.approx(0.0504, abs=2e-3)
    assert abs(sample.qpos[2] - float(qpos0[2])) < 2e-3
    # everything except the estimated height is the MJCF initial pose
    np.testing.assert_allclose(sample.qpos[0:2], qpos0[0:2], atol=1e-12)
    np.testing.assert_allclose(sample.qpos[3:7], qpos0[3:7], atol=1e-12)
    np.testing.assert_allclose(sample.qpos[7:], qpos0[7:], atol=1e-12)


# =============================================================================
# qpos / qvel assembly
# =============================================================================


def test_qpos_qvel_layout_and_joint_mapping():
    q = np.array([0.05, -0.04, 0.03, -0.02])  # [L_A, L_E, R_A, R_E]
    dq = np.array([0.6, -0.5, 0.4, -0.3])
    dw = np.array([7.0, -8.0])
    sample = RealToSim().update(zeros_sample(q_hip=q, dq_hip=dq, dq_wheel=dw))

    assert sample.qpos.shape == (NQ,)
    assert sample.qvel.shape == (NV,)
    assert sample.qpos.dtype == np.float64 and sample.qvel.dtype == np.float64

    # Independent expectation: build the 10 hinges by name.
    js = M.joint_state(q, dq, dw)
    hinge_by_name = {
        "thigh_joint_1": q[0],  # L_A
        "thigh_joint_2": q[1],  # L_E
        "thigh_joint_4": q[2],  # R_A
        "thigh_joint_3": q[3],  # R_E
    }
    hinge_by_name.update(zip(M.CALF_JOINT_NAMES, js["q_calf"]))
    expected_qpos = np.array([hinge_by_name.get(name, 0.0) for name in JOINT_ORDER_MJCF])
    np.testing.assert_allclose(sample.qpos[7:], expected_qpos, atol=1e-15)
    np.testing.assert_allclose(sample.qvel[6:], js["joint_vel"], atol=1e-15)

    # Explicit slots, independent of the mapping above.
    assert sample.qpos[7 + 0] == q[0]  # thigh_joint_1 = L_A
    assert sample.qpos[7 + 3] == q[1]  # thigh_joint_2 = L_E
    assert sample.qpos[7 + 5] == q[3]  # thigh_joint_3 = R_E
    assert sample.qpos[7 + 8] == q[2]  # thigh_joint_4 = R_A
    assert sample.qpos[7 + 2] == 0.0  # wheel angles are not measured
    assert sample.qpos[7 + 7] == 0.0
    assert sample.qvel[6 + 2] == dw[0]  # wheel_joint_1
    assert sample.qvel[6 + 7] == dw[1]  # wheel_joint_2
    for name in M.CALF_JOINT_NAMES:
        calf = list(M.CALF_JOINT_NAMES).index(name)
        slot = CALF_SLOT[name]
        assert sample.qpos[7 + slot] == js["q_calf"][calf]
        assert sample.qvel[6 + slot] == js["dq_calf"][calf]
    # no base motion, no attitude: the free-joint block is all zeros
    np.testing.assert_array_equal(sample.qvel[:6], np.zeros(6))


def test_free_joint_qvel_is_world_linear_plus_body_angular(mjcf: Mjcf):
    """Pin the MuJoCo free-joint convention: qvel[0:3] world, qvel[3:6] body."""
    mujoco = mjcf.mujoco
    sample = RealToSim().update(
        zeros_sample(
            pitch=0.2,
            roll=-0.15,
            yaw=1.1,
            pitch_rate=-0.4,
            roll_rate=0.3,
            yaw_rate=0.7,
            v_forward=0.5,
            v_lateral=-0.2,
        )
    )
    # documented rate inversion: omega_body = (pitch_rate, yaw_rate, -roll_rate)
    np.testing.assert_allclose(
        sample.qvel[3:6],
        [sample.pitch_rate, sample.yaw_rate, -sample.roll_rate],
        atol=0.0,
    )
    # world linear velocity, rotated by the heading from the body frame
    cos_yaw, sin_yaw = math.cos(sample.yaw), math.sin(sample.yaw)
    expected_world = np.array(
        [
            cos_yaw * (-0.2) - sin_yaw * 0.5,
            sin_yaw * (-0.2) + cos_yaw * 0.5,
        ]
    )
    np.testing.assert_allclose(sample.qvel[0:2], expected_world, atol=1e-15)
    assert sample.qvel[2] == 0.0

    # MuJoCo's own integrator: position advances by the world linear velocity,
    # the quaternion by the *body-frame* angular velocity (right multiplication).
    step = 1e-4
    integrated = np.array(sample.qpos, dtype=np.float64, copy=True)
    mujoco.mj_integratePos(mjcf.model, integrated, np.array(sample.qvel), step)
    np.testing.assert_allclose(
        integrated[0:3] - sample.qpos[0:3], step * sample.qvel[0:3], atol=1e-12
    )
    delta = quat_mul(quat_conj(sample.qpos[3:7]), integrated[3:7])
    np.testing.assert_allclose(quat_rotvec(delta) / step, sample.qvel[3:6], atol=1e-6)


# =============================================================================
# Passive calves vs the MJCF closure
# =============================================================================


@pytest.mark.parametrize("pose", POSES)
def test_calf_angles_match_the_mujoco_closure(mjcf: Mjcf, pose):
    solved = mjcf.solve(pose)
    sample = RealToSim().update(zeros_sample(q_hip=pose))

    expected = np.zeros(10)
    expected[JOINT_ORDER_MJCF.index("thigh_joint_1")] = pose[0]
    expected[JOINT_ORDER_MJCF.index("thigh_joint_2")] = pose[1]
    expected[JOINT_ORDER_MJCF.index("thigh_joint_4")] = pose[2]
    expected[JOINT_ORDER_MJCF.index("thigh_joint_3")] = pose[3]
    for name in M.CALF_JOINT_NAMES:
        expected[CALF_SLOT[name]] = solved[name]
    np.testing.assert_allclose(sample.qpos[7:], expected, atol=1e-6)


@pytest.mark.parametrize("pose, dq_hip", RATE_CASES)
def test_calf_rates_match_the_mujoco_closure(mjcf: Mjcf, pose, dq_hip):
    dq_wheel = np.array([7.0, -8.0])
    eps = 1e-6
    hi = mjcf.solve(pose + eps * dq_hip)
    lo = mjcf.solve(pose - eps * dq_hip)

    expected = np.zeros(10)
    expected[JOINT_ORDER_MJCF.index("thigh_joint_1")] = dq_hip[0]
    expected[JOINT_ORDER_MJCF.index("thigh_joint_2")] = dq_hip[1]
    expected[JOINT_ORDER_MJCF.index("thigh_joint_4")] = dq_hip[2]
    expected[JOINT_ORDER_MJCF.index("thigh_joint_3")] = dq_hip[3]
    expected[JOINT_ORDER_MJCF.index("wheel_joint_1")] = dq_wheel[0]
    expected[JOINT_ORDER_MJCF.index("wheel_joint_2")] = dq_wheel[1]
    for name in M.CALF_JOINT_NAMES:
        expected[CALF_SLOT[name]] = (hi[name] - lo[name]) / (2.0 * eps)

    sample = RealToSim().update(
        zeros_sample(q_hip=pose, dq_hip=dq_hip, dq_wheel=dq_wheel)
    )
    # Tolerance: the mapper copies model.joint_state()'s dq_calf verbatim (the
    # exact slot/rate mapping is asserted in the qpos/qvel layout test), but
    # ctrl.model.py's closed-form q_calf carries a small pose-dependent bias
    # against the MJCF closure (up to ~1.6e-7 rad, measured while writing this
    # test).  Differentiating that bias reaches ~2e-6 rad/s at the extreme
    # poses, so the rate comparison allows 1e-5 relative on top of the
    # absolute 1e-6: an accuracy limit of the kinematics port, not of the
    # mapper.
    np.testing.assert_allclose(sample.qvel[6:], expected, atol=1e-6, rtol=1e-5)


# =============================================================================
# Base quaternion
# =============================================================================


def test_rest_pose_quaternion_is_base_quat0():
    sample = RealToSim().update(zeros_sample())
    np.testing.assert_allclose(sample.base_quat, BASE_QUAT0, atol=1e-12)
    assert np.linalg.norm(sample.base_quat) == pytest.approx(1.0, abs=1e-15)


def test_quaternion_pitch_only_is_nose_up():
    sample = RealToSim().update(zeros_sample(pitch=0.1))
    rot = quat_to_mat(sample.base_quat)
    forward = rot @ np.array([0.0, 0.0, -1.0])  # MJCF body z is backward
    assert forward[0] == pytest.approx(0.0, abs=1e-12)
    assert forward[1] == pytest.approx(math.cos(0.1), abs=1e-12)
    assert forward[2] == pytest.approx(math.sin(0.1), abs=1e-12)  # nose up
    np.testing.assert_allclose(
        rot, rot_z(0.0) @ rot_y(0.0) @ rot_x(0.1) @ rot_x(math.pi / 2.0), atol=1e-12
    )


def test_quaternion_roll_only_is_right_side_down():
    sample = RealToSim().update(zeros_sample(roll=0.1))
    rot = quat_to_mat(sample.base_quat)
    right = rot @ np.array([1.0, 0.0, 0.0])
    up = rot @ np.array([0.0, 1.0, 0.0])
    assert right[0] == pytest.approx(math.cos(0.1), abs=1e-12)
    assert right[2] == pytest.approx(-math.sin(0.1), abs=1e-12)  # tips down
    assert up[0] == pytest.approx(math.sin(0.1), abs=1e-12)  # up leans right
    assert up[2] == pytest.approx(math.cos(0.1), abs=1e-12)
    np.testing.assert_allclose(
        rot, rot_y(0.1) @ rot_x(math.pi / 2.0), atol=1e-12
    )


def test_quaternion_yaw_only_turns_left():
    sample = RealToSim().update(zeros_sample(yaw=math.pi / 2.0))
    rot = quat_to_mat(sample.base_quat)
    # at rest the body frame is x=right, y=up, z=backward (forward = -z)
    np.testing.assert_allclose(
        rot @ np.array([0.0, 0.0, -1.0]), [-1.0, 0.0, 0.0], atol=1e-12
    )
    np.testing.assert_allclose(rot @ np.array([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(rot @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12)


@pytest.mark.parametrize(
    "pitch, roll, yaw",
    [
        (0.31, -0.22, 1.7),
        (-0.4, 0.15, -2.9),
        (0.0, 0.0, math.pi / 2.0),
        (0.05, 0.05, 0.05),
    ],
)
def test_quaternion_composition_order(pitch, roll, yaw):
    sample = RealToSim().update(
        zeros_sample(pitch=pitch, roll=roll, yaw=yaw)
    )
    expected = rot_z(yaw) @ rot_y(roll) @ rot_x(pitch) @ rot_x(math.pi / 2.0)
    np.testing.assert_allclose(quat_to_mat(sample.base_quat), expected, atol=1e-9)
    assert np.linalg.norm(sample.base_quat) == pytest.approx(1.0, abs=1e-15)


# =============================================================================
# Dead reckoning
# =============================================================================


def test_dead_reckoning_forward_is_world_plus_y():
    mapper = RealToSim()
    for _ in range(2):
        sample = mapper.update(zeros_sample(v_forward=0.5), dt=1.0)
    assert sample.base_pos[1] == pytest.approx(1.0, abs=1e-12)
    assert sample.base_pos[0] == pytest.approx(0.0, abs=1e-12)


def test_dead_reckoning_lateral_is_world_plus_x():
    mapper = RealToSim()
    for _ in range(2):
        sample = mapper.update(zeros_sample(v_lateral=0.5), dt=1.0)
    assert sample.base_pos[0] == pytest.approx(1.0, abs=1e-12)  # right is +X
    assert sample.base_pos[1] == pytest.approx(0.0, abs=1e-12)


def test_dead_reckoning_uses_the_heading():
    mapper = RealToSim()
    for _ in range(2):
        sample = mapper.update(
            zeros_sample(v_forward=0.5, yaw=math.pi / 2.0), dt=1.0
        )
    # yaw +90 deg turns forward from +Y to -X, so forward motion goes to -X
    assert sample.base_pos[0] == pytest.approx(-1.0, abs=1e-12)
    assert sample.base_pos[1] == pytest.approx(0.0, abs=1e-12)


def test_absolute_yaw_wins_over_the_integrated_yaw():
    mapper = RealToSim()
    sample = mapper.update(
        zeros_sample(yaw=0.3, yaw_rate=100.0), dt=1.0
    )
    assert sample.yaw == pytest.approx(0.3, abs=1e-15)


def test_yaw_is_integrated_and_wrapped():
    mapper = RealToSim()
    first = mapper.update(zeros_sample(yaw_rate=2.0), dt=1.0)
    assert first.yaw == pytest.approx(2.0, abs=1e-15)
    second = mapper.update(zeros_sample(yaw_rate=2.0), dt=1.0)
    assert second.yaw == pytest.approx(4.0 - 2.0 * math.pi, abs=1e-12)
    assert abs(second.yaw) <= math.pi


def test_sample_dt_is_used_when_the_argument_is_missing():
    mapper = RealToSim()
    mapper.update(zeros_sample(dt=0.25))
    sample = mapper.update(zeros_sample(v_forward=1.0, dt=0.5))
    assert sample.base_pos[1] == pytest.approx(1.0 * 0.5, abs=1e-12)


def test_last_dt_is_repeated_and_the_argument_wins():
    mapper = RealToSim()
    mapper.update(zeros_sample(dt=0.25))
    # no sample.dt and no argument -> the estimator repeats the last dt (0.25)
    sample = mapper.update(zeros_sample(v_forward=1.0))
    assert sample.base_pos[1] == pytest.approx(0.25, abs=1e-12)
    # the explicit argument overrides sample.dt
    sample = mapper.update(zeros_sample(v_forward=1.0, dt=99.0), dt=0.5)
    assert sample.base_pos[1] == pytest.approx(0.75, abs=1e-12)


# =============================================================================
# Base height
# =============================================================================


def test_base_height_estimate_at_the_nominal_pose():
    sample = RealToSim().update(zeros_sample())
    js = M.joint_state(np.zeros(4), np.zeros(4), np.zeros(2))
    expected = (
        float(np.mean(js["L0"] * np.cos(js["leg_angle"]))) + 0.02848 - 0.0365
    )
    assert sample.base_pos[2] == pytest.approx(expected, abs=1e-12)
    assert sample.base_pos[2] == pytest.approx(0.0504, abs=2e-3)


def test_base_height_fallback_is_exact():
    sample = RealToSim(base_height_from_legs=False).update(zeros_sample())
    assert sample.base_pos[2] == 0.0514


def test_base_height_is_clamped_to_a_sane_range():
    # default estimate (~0.0504 m) above 2 * nominal -> clamped high
    high = RealToSim(nominal_base_height=0.01).update(zeros_sample())
    assert high.base_pos[2] == pytest.approx(0.02, abs=1e-15)
    # ... and below 0.5 * nominal -> clamped low
    low = RealToSim(nominal_base_height=0.5).update(zeros_sample())
    assert low.base_pos[2] == pytest.approx(0.25, abs=1e-15)


# =============================================================================
# Observation-state dict
# =============================================================================


def test_to_observation_state_fields_shapes_and_values():
    q = np.array([0.05, -0.04, 0.03, -0.02])
    dq = np.array([0.6, -0.5, 0.4, -0.3])
    dw = np.array([7.0, -8.0])
    mapper = RealToSim()
    sample = mapper.update(
        zeros_sample(
            q_hip=q,
            dq_hip=dq,
            dq_wheel=dw,
            pitch=0.1,
            pitch_rate=-0.2,
            roll=-0.05,
            roll_rate=0.15,
            yaw_rate=0.3,
            v_forward=0.4,
            v_lateral=-0.1,
        )
    )
    state = mapper.to_observation_state()

    assert set(state) == {
        "q_hip",
        "dq_hip",
        "dq_wheel",
        "pitch",
        "pitch_rate",
        "roll",
        "roll_rate",
        "yaw_rate",
        "v_body",
    }
    assert len(state) == 9
    for key, shape in {
        "q_hip": (4,),
        "dq_hip": (4,),
        "dq_wheel": (2,),
        "v_body": (2,),
    }.items():
        value = state[key]
        assert isinstance(value, np.ndarray), key
        assert value.shape == shape, key
        assert value.dtype == np.float64, key
        assert np.all(np.isfinite(value)), key
    for key in ("pitch", "pitch_rate", "roll", "roll_rate", "yaw_rate"):
        assert isinstance(state[key], float), key
        assert math.isfinite(state[key]), key

    np.testing.assert_array_equal(state["q_hip"], q)
    np.testing.assert_array_equal(state["dq_hip"], dq)
    np.testing.assert_array_equal(state["dq_wheel"], dw)
    np.testing.assert_array_equal(state["v_body"], np.array([0.4, -0.1]))
    assert state["pitch"] == sample.pitch
    assert state["pitch_rate"] == sample.pitch_rate
    assert state["roll"] == sample.roll
    assert state["roll_rate"] == sample.roll_rate
    assert state["yaw_rate"] == sample.yaw_rate

    # the arrays are copies: mutating them cannot corrupt the stored sample
    state["q_hip"][0] = 99.0
    state["v_body"][0] = 99.0
    assert mapper.sample.q_hip[0] == q[0]
    assert mapper.sample.v_body[0] == 0.4


def test_to_observation_state_needs_a_sample():
    mapper = RealToSim()
    with pytest.raises(RuntimeError, match="update"):
        mapper.to_observation_state()


# =============================================================================
# Validation and reset
# =============================================================================


class _Bare:
    """Duck-typed sample with no attributes at all."""


def test_missing_attributes_raise_value_error_per_field():
    base = {
        "q_hip": [0.0, 0.0, 0.0, 0.0],
        "dq_hip": [0.0, 0.0, 0.0, 0.0],
        "dq_wheel": [0.0, 0.0],
        "pitch": 0.0,
        "pitch_rate": 0.0,
        "roll": 0.0,
        "roll_rate": 0.0,
        "yaw_rate": 0.0,
    }
    for missing in base:
        fields = {key: value for key, value in base.items() if key != missing}
        with pytest.raises(ValueError, match=missing):
            RealToSim().update(types.SimpleNamespace(**fields))
    with pytest.raises(ValueError, match="q_hip"):
        RealToSim().update(_Bare())


@pytest.mark.parametrize(
    "overrides, field",
    [
        ({"q_hip": np.zeros(3)}, "q_hip"),
        ({"q_hip": np.zeros((1, 4))}, "q_hip"),
        ({"dq_hip": np.zeros(5)}, "dq_hip"),
        ({"dq_wheel": np.zeros(3)}, "dq_wheel"),
        ({"q_hip": np.array([0.0, np.nan, 0.0, 0.0])}, "q_hip"),
        ({"dq_hip": np.array([0.0, np.inf, 0.0, 0.0])}, "dq_hip"),
        ({"dq_wheel": np.array([np.nan, 0.0])}, "dq_wheel"),
        ({"pitch": float("nan")}, "pitch"),
        ({"roll": float("inf")}, "roll"),
        ({"pitch_rate": float("nan")}, "pitch_rate"),
        ({"roll_rate": float("nan")}, "roll_rate"),
        ({"yaw_rate": float("nan")}, "yaw_rate"),
        ({"v_forward": float("nan")}, "v_forward"),
        ({"v_lateral": float("inf")}, "v_lateral"),
        ({"yaw": float("nan")}, "yaw"),
        ({"q_hip": ["a", "b", "c", "d"]}, "q_hip"),
    ],
)
def test_invalid_samples_raise_value_error(overrides, field):
    mapper = RealToSim()
    with pytest.raises(ValueError, match=field):
        mapper.update(zeros_sample(**overrides))
    assert mapper.sample is None


@pytest.mark.parametrize(
    "dt", [-1.0, -1e-9, float("nan"), float("inf"), "soon"]
)
def test_invalid_dt_raises_value_error(dt):
    with pytest.raises(ValueError, match="dt"):
        RealToSim().update(zeros_sample(), dt=dt)


def test_sample_dt_is_validated_too():
    with pytest.raises(ValueError, match="dt"):
        RealToSim().update(zeros_sample(dt=-0.5))


def test_failed_update_keeps_the_previous_state():
    mapper = RealToSim()
    good = mapper.update(zeros_sample(v_forward=0.5), dt=1.0)
    with pytest.raises(ValueError):
        mapper.update(zeros_sample(q_hip=np.zeros(3)), dt=1.0)
    assert mapper.sample is good
    after = mapper.update(zeros_sample(v_forward=0.5), dt=1.0)
    assert after.base_pos[1] == pytest.approx(1.0, abs=1e-12)


def test_accepts_duck_typed_plain_data():
    data = types.SimpleNamespace(
        q_hip=[0.05, -0.04, 0.03, -0.02],  # lists, not arrays
        dq_hip=[0.6, -0.5, 0.4, -0.3],
        dq_wheel=[7.0, -8.0],
        pitch=0.1,
        pitch_rate=-0.2,
        roll=-0.05,
        roll_rate=0.15,
        yaw_rate=0.3,
        v_forward=0.4,
        v_lateral=-0.1,
        # no yaw / dt: optional, default to dead reckoning / last dt
    )
    sample = RealToSim().update(data)
    np.testing.assert_allclose(sample.q_hip, [0.05, -0.04, 0.03, -0.02])
    np.testing.assert_allclose(sample.v_body, [0.4, -0.1])
    assert sample.pitch == 0.1
    assert sample.yaw == 0.0


def test_reset_clears_the_integrated_state():
    mapper = RealToSim()
    mapper.update(zeros_sample(v_forward=0.5, yaw_rate=1.0), dt=1.0)
    assert mapper.sample is not None
    assert mapper.sample.base_pos[1] > 0.0

    mapper.reset()
    assert mapper.sample is None
    with pytest.raises(RuntimeError):
        mapper.to_observation_state()

    fresh = mapper.update(zeros_sample())
    assert fresh.base_pos[0] == 0.0
    assert fresh.base_pos[1] == 0.0
    assert fresh.yaw == 0.0


# =============================================================================
# Decoupling: no machine layer, no mujoco, no heavy imports
# =============================================================================

#: Modules ``real_to_sim`` must never import (the machine layer + mujoco).
FORBIDDEN_MODULES = frozenset(
    ("protocol", "wheelleg_ctrl", "serial", "pygame", "mujoco", "usb_vcp")
)

#: Top-level modules of the standard library (+ numpy) it is allowed to import.
ALLOWED_ABSOLUTE = frozenset(("__future__", "math", "dataclasses", "typing", "numpy"))


def _imports_of(path: Path) -> set[str]:
    """All imported module names of a Python file, relative ones dotted (``.model``)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            prefix = "." * node.level
            modules.add(prefix + module)
            for alias in node.names:
                if module:
                    modules.add(prefix + f"{module}.{alias.name}")
    return modules


def test_module_does_not_import_the_machine_layer():
    modules = _imports_of(MODULE_PATH)
    assert modules, "the AST scan found no imports -- wrong file?"

    parts = {part for name in modules for part in name.split(".") if part}
    forbidden = parts & FORBIDDEN_MODULES
    assert not forbidden, f"real_to_sim.py imports {sorted(forbidden)}"

    relative = {name for name in modules if name.startswith(".")}
    assert ".protocol" not in relative
    assert ".wheelleg_ctrl" not in relative
    assert all(name == ".model" or name.startswith(".model.") for name in relative), (
        f"only ctrl.model may be imported from this package, got {sorted(relative)}"
    )

    absolute_top = {
        name.split(".")[0] for name in modules if not name.startswith(".")
    }
    assert absolute_top <= ALLOWED_ABSOLUTE, (
        f"real_to_sim.py must stay numpy/stdlib only, got {sorted(absolute_top)}"
    )

    # no dynamic-import loophole around the static check
    source = MODULE_PATH.read_text(encoding="utf-8")
    assert "importlib" not in source
    assert "__import__" not in source


#: Subprocess probe: import the module with the heavy/machine modules blocked.
_IMPORT_PROBE = r'''
import sys

BLOCKED = {"mujoco", "serial", "pygame", "usb_vcp", "torch", "scipy"}


class _Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"blocked by the decoupling test: {name}")
        return None


sys.meta_path.insert(0, _Blocker())
sys.path.insert(0, __SRC_DIR__)
import ctrl.real_to_sim as r2s

print(r2s.NQ, r2s.NV, len(r2s.JOINT_ORDER_MJCF))
'''


def test_imports_without_the_heavy_dependencies():
    code = _IMPORT_PROBE.replace("__SRC_DIR__", repr(str(SRC_DIR)))
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(SRC_DIR.parent),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"{NQ} {NV} 10"
