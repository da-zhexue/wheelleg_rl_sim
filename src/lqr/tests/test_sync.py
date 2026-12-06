"""Regression tests for the firmware-ported wheel-leg controller.

Run from the repository root:

    python -m pytest src/lqr/tests -q
    python src/lqr/tests/test_sync.py          # same checks, no pytest needed

What is checked
---------------
1. ``sim_gain`` maps the firmware's design gain onto exactly the gain the
   validated ``lqr_design.m`` produced (the polarity anchor).
2. The 4-bar geometry measured from the MJCF matches ``chassis_task.h``'s
   ``LEG_LEN_*`` and ``tools/README.md``'s CAD standing length.
3. The analytic Jacobian of ``vmc.c`` equals the numerical FK Jacobian, i.e.
   ``tools/verify_sync.m``'s claim, reproduced in Python.
4. ``PID`` reproduces ``pid.c``'s discretisation: per-tick derivative, no
   integral (max_iout = 0), output clamp and slew limit.
5. The saturation chain is the firmware's: |F0| <= 100 N, |T_wheel| <= 0.8 N*m,
   |T_joint| <= 2 N*m.
6. The closed loop stands and tracks a velocity setpoint.
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import controller as C  # noqa: E402
import mujoco  # noqa: E402

SCENE = str((HERE.parent / "scene.xml").resolve())

# -K of lqr_design.m, i.e. the gain the previously validated controller.py used
# (printed by lqr_design.m as "K for the MuJoCo controller").
K_MJCF = np.array([
    [23.237897, 2.182420, -1.748255, -17.840234, 20.933037, 2.614164],
    [3.831220, 0.369642, -0.485697, -4.917659, -19.632040, -0.875007],
])


def make_controller(seconds=0.0):
    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    ctrl = C.WheelLegController(model, data)
    return model, data, ctrl


class TestGainMapping(unittest.TestCase):
    def test_polarity_matches_validated_design(self):
        """sim_gain(design block) == -K from lqr_design.m, to 1e-6."""
        got = C.sim_gain(C.LQR_K_DESIGN)
        np.testing.assert_allclose(got, -K_MJCF, atol=1e-6)

    def test_live_gain_keeps_design_sign_structure(self):
        """LQR_K is the design gain retuned, so every channel keeps its sign."""
        live = C.sim_gain(C.LQR_K)
        design = C.sim_gain(C.LQR_K_DESIGN)
        np.testing.assert_array_equal(np.sign(live), np.sign(design))

    def test_sim_gain_only_flips_two_pairs(self):
        live = C.LQR_K
        mapped = C.sim_gain(live)
        np.testing.assert_allclose(mapped[0, 0:4], live[0, 0:4])
        np.testing.assert_allclose(mapped[1, 2:6], live[1, 2:6])
        np.testing.assert_allclose(mapped[0, 4:6], -live[0, 4:6])
        np.testing.assert_allclose(mapped[1, 0:2], -live[1, 0:2])


class TestGeometry(unittest.TestCase):
    def setUp(self):
        _, _, self.ctrl = make_controller()

    def test_link_lengths_match_chassis_task_h(self):
        for leg in self.ctrl.legs:
            self.assertAlmostEqual(leg.l1, C.LEG_LEN_1, delta=1e-5)
            self.assertAlmostEqual(leg.l2, C.LEG_LEN_2, delta=1e-5)
            self.assertAlmostEqual(leg.l4, C.LEG_LEN_1, delta=1e-5)
            self.assertAlmostEqual(leg.l3, C.LEG_LEN_2, delta=1e-5)
            self.assertAlmostEqual(leg.l5, C.LEG_LEN_5, delta=1e-3)

    def test_standing_leg_length_matches_cad(self):
        # tools/README.md: CAD standing pose 0.0584 m
        self.assertAlmostEqual(self.ctrl.stationary_leg_len, 0.0584, delta=1e-3)

    def test_jacobian_equals_fk_jacobian(self):
        """verify_sync.m, in Python: j11..j22 == dL0/dphi, dalpha/dphi.

        vmc.c / Leg keep the jacobian transposed (rows are the two joints, columns
        are L0 and alpha), which is the layout tau = j^T [F0; Tp] needs.
        """
        for leg in self.ctrl.legs:
            for dphi in (-0.3, 0.0, 0.3):
                p1, p4 = leg.phi_a0 + dphi, leg.phi_e0 - dphi
                L0, phi0, c, b, d = leg.fk(p1, p4)
                analytic = leg.jacobian(p1, p4, L0, phi0, c, b, d)
                eps = 1e-6
                num = np.zeros((2, 2))        # [dL/dphi, dalpha/dphi]
                for k, (d1, d4) in enumerate(((eps, 0.0), (0.0, eps))):
                    Lp, pp, *_ = leg.fk(p1 + d1, p4 + d4)
                    Lm, pm, *_ = leg.fk(p1 - d1, p4 - d4)
                    num[0, k] = (Lp - Lm) / (2 * eps)
                    num[1, k] = (pp - pm) / (2 * eps)
                np.testing.assert_allclose(analytic, num.T, atol=1e-6)

    def test_torque_map_is_jacobian_transpose(self):
        leg = self.ctrl.legs[0]
        leg.update(self.ctrl.data.qpos, self.ctrl.data.qvel, 0.0, 0.0, 0.002)
        leg.F0, leg.Tp = 12.0, 0.4
        leg.torque_map()
        expected = leg.j @ np.array([12.0, 0.4])   # rows of j are the joints
        np.testing.assert_allclose(leg.torque, expected, atol=1e-12)


class TestPID(unittest.TestCase):
    def cfg(self, **kw):
        cfg = dict(C.LEG_PID_CONFIG)
        cfg.update(kw)
        return cfg

    def test_derivative_is_per_tick_increment(self):
        """pid.c: Dout = Kd * (e[k] - e[k-1]), no division by dt."""
        pid = C.PID(self.cfg(kp=0.0, ki=0.0, kd=10.0))
        pid(0.0, 0.0)                 # e = 0
        out = pid(0.0, 0.01)          # e = +0.01 -> Dout = 10 * 0.01
        self.assertAlmostEqual(out, 0.1, places=12)

    def test_no_integral_when_max_iout_is_zero(self):
        pid = C.PID(self.cfg(kp=0.0, ki=5.0, kd=0.0, max_iout=0.0))
        for _ in range(10):
            out = pid(0.0, 1.0)
        self.assertEqual(out, 0.0)
        self.assertEqual(pid.iout, 0.0)

    def test_output_clamp(self):
        pid = C.PID(self.cfg(kp=1000.0, ki=0.0, kd=0.0, max_out=100.0, slew=1e9))
        self.assertEqual(pid(0.0, 0.5), 100.0)

    def test_slew_limit(self):
        """out_limit_delta = 40 per tick, as in chassis_task.c's pid_config."""
        pid = C.PID(self.cfg(kp=10000.0, ki=0.0, kd=0.0, max_out=1000.0, slew=40.0))
        self.assertEqual(pid(0.0, 1.0), 40.0)          # 10000 -> slewed to 40
        self.assertEqual(pid(0.0, 1.0), 80.0)          # 40 + 40
        self.assertEqual(pid(0.0, 1.0), 120.0)         # 80 + 40

    def test_error_sign_is_set_minus_ref(self):
        pid = C.PID(self.cfg(kp=1.0, ki=0.0, kd=0.0))
        self.assertAlmostEqual(pid(0.5, 1.0), 0.5, places=12)
        pid.reset()
        self.assertAlmostEqual(pid(1.0, 0.5), -0.5, places=12)


class TestObserver(unittest.TestCase):
    def test_kalman_state_matches_observe_task(self):
        """F/P/Q/R/H identically initialised, filter converges to a ramp input."""
        obs = C.VelocityObserver()
        np.testing.assert_allclose(obs.p, C.KF_P)
        for _ in range(200):
            obs.update(0.2, 0.0)
        self.assertAlmostEqual(obs.filtered[0], 0.2, delta=0.05)

    def test_reset_clears_state(self):
        obs = C.VelocityObserver()
        for _ in range(50):
            obs.update(1.0, 0.0)
        obs.reset()
        np.testing.assert_allclose(obs.filtered, np.zeros(2))


def _run(ctrl, data, u, seconds, v_set=0.0, record=None):
    n = int(seconds / ctrl.dt)
    peak_pitch = 0.0
    for _ in range(n):
        ctrl.step(u, target_v=v_set, target_yaw=0.0, target_L0=ctrl.leg_set)
        data.ctrl[:] = u
        mujoco.mj_step(ctrl.model, data)
        pitch = ctrl.body_state(data.qpos, data.qvel)[0]
        peak_pitch = max(peak_pitch, abs(pitch))
        if record is not None:
            record.append((data.time, pitch, ctrl))
    return peak_pitch


class TestClosedLoop(unittest.TestCase):
    def test_stands(self):
        model, data, ctrl = make_controller()
        u = np.zeros(model.nu)
        peak = _run(ctrl, data, u, 5.0)
        pitch, _, x, v, _, _ = ctrl.body_state(data.qpos, data.qvel)
        self.assertLess(math.degrees(peak), 10.0, "robot fell over")
        self.assertGreater(data.qpos[2], 0.03, "robot collapsed")
        self.assertLess(abs(x), 0.30, "position drifted away")
        self.assertLess(abs(v), 0.30, "velocity did not settle")

    def test_torques_respect_firmware_limits(self):
        model, data, ctrl = make_controller()
        u = np.zeros(model.nu)
        _run(ctrl, data, u, 2.0)
        for leg in ctrl.legs:
            self.assertLessEqual(abs(leg.F0), C.F0_TORCH_LIMIT + 1e-9)
            self.assertLessEqual(abs(ctrl.T_w[leg.id]), C.WHEEL_TORCH_LIMIT + 1e-9)
            self.assertLessEqual(abs(leg.torque[0]), C.JOINT_TORCH_LIMIT_DEFAULT + 1e-9)
            self.assertLessEqual(abs(leg.torque[1]), C.JOINT_TORCH_LIMIT_DEFAULT + 1e-9)

    def test_tracks_forward_velocity(self):
        model, data, ctrl = make_controller()
        u = np.zeros(model.nu)
        peak = _run(ctrl, data, u, 4.0, v_set=0.15)
        _, _, x, _, _, _ = ctrl.body_state(data.qpos, data.qvel)
        self.assertLess(math.degrees(peak), 10.0, "robot fell over while driving")
        self.assertGreater(x, 0.30, "robot did not move forward")
        self.assertAlmostEqual(ctrl.x_set, 0.15 * ctrl.dt * int(4.0 / ctrl.dt),
                               delta=0.02)

    def test_reset_restores_standing_pose(self):
        model, data, ctrl = make_controller()
        u = np.zeros(model.nu)
        _run(ctrl, data, u, 1.0, v_set=0.1)
        ctrl.reset()
        np.testing.assert_allclose(data.qpos, model.qpos0)
        self.assertEqual(ctrl.v_filter, 0.0)
        self.assertEqual(ctrl.x_set, 0.0)
        self.assertEqual(ctrl.leg_set, ctrl.stationary_leg_len)


class TestJump(unittest.TestCase):
    def test_jump_state_machine_thresholds(self):
        """chassis_jump: 10 ticks in stage 1, 2 in stage 2, 3 in stage 3."""
        _, _, ctrl = make_controller()
        ctrl.jump_flag = ctrl.jump_flag2 = 1
        ctrl.jump_time = [11, 0]                # only one leg finished -> wait
        ctrl._jump_state_machine()
        self.assertEqual(ctrl.jump_flag, 1)
        ctrl.jump_time = [11, 11]
        ctrl._jump_state_machine()
        self.assertEqual(ctrl.jump_flag, 2)
        self.assertEqual(ctrl.jump_time, [0, 0])
        ctrl.jump_time = [3, 3]
        ctrl._jump_state_machine()
        self.assertEqual(ctrl.jump_flag, 3)
        ctrl.jump_time = [4, 4]
        ctrl._jump_state_machine()
        self.assertEqual(ctrl.jump_flag, 0)
        self.assertEqual(ctrl.jump_flag2, 0)
        self.assertAlmostEqual(ctrl.leg_set, C.DEFAULT_LEG_LEN)

    def test_jump_raises_joint_torque_limit(self):
        model, data, ctrl = make_controller()
        u = np.zeros(model.nu)
        _run(ctrl, data, u, 0.3)
        ctrl.step(u, jump=True)
        self.assertEqual(ctrl.jump_flag, 1)
        data.ctrl[:] = u
        mujoco.mj_step(model, data)
        # stage 1 compresses towards JUMP_1_LEG_LEN with the jump torque limit
        self.assertAlmostEqual(ctrl.leg_pid[0].setpoint, C.JUMP_1_LEG_LEN)
        for leg in ctrl.legs:
            self.assertLessEqual(abs(leg.torque[0]), C.JOINT_TORCH_LIMIT_JUMP + 1e-9)


class TestLegPIDOffset(unittest.TestCase):
    """The leg-length loop's steady-state offset.

    ``F0 = kp*(leg_set - L0) + MG/cos(theta)``, so a leg that carries no load
    settles at ``L0 = leg_set + MG/kp``.  This is the mechanism that pulls the
    real robot's leg out to ~20 cm with the firmware's live ``kp = 150``
    (``0.0784 + 17.54/150 = 0.195 m``), and it only shows once the hips -- not the
    leg -- carry the body.
    """

    def test_unloaded_leg_settles_at_leg_set_plus_mg_over_kp(self):
        model = mujoco.MjModel.from_xml_path(SCENE)
        model.opt.gravity[:] = 0.0          # unload the leg so F0 -> 0
        data = mujoco.MjData(model)
        ctrl = C.WheelLegController(model, data)
        u = np.zeros(model.nu)
        lengths = []
        for _ in range(int(4.0 / ctrl.dt)):
            ctrl.step(u, target_L0=0.0784)
            data.ctrl[:] = u
            mujoco.mj_step(model, data)
            lengths.append(ctrl.legs[0].L0)
        # kd ~ 0.02 N*s/m leaves the loop nearly undamped, so average the tail
        settled = float(np.mean(lengths[-int(1.0 / ctrl.dt):]))
        expected = 0.0784 + C.MG / C.LEG_PID_CONFIG["kp"]
        self.assertAlmostEqual(settled, expected, delta=0.010)

    def test_firmware_kp_is_soft_enough_to_reach_20cm(self):
        offset = C.MG / C.LEG_PID_CONFIG["kp"]
        self.assertGreater(offset, 0.10, "kp=150 should give >100 mm of offset")

    def test_documented_kp_keeps_the_offset_under_5mm(self):
        # chassis_task.c's own comment: kp = 5000 N/m, kd = 50000 (=100 N*s/m)
        for kp in (3500.0, 5000.0):
            self.assertLess(C.MG / kp, 0.005)


if __name__ == "__main__":
    unittest.main(verbosity=2)
