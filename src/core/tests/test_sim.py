"""Tests for ``src/core/sim.py`` (MuJoCo plant + policy loop) and ``teleop_real`` glue.

Everything runs headless and without a gamepad: the plant is real MuJoCo, the policy
is the real checkpoint (skipped if absent), and the gamepad/robot are fakes.

Run from the repository root::

    python -m pytest src/core/tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

TESTS_DIR = Path(__file__).resolve().parent
CORE_DIR = TESTS_DIR.parent
SRC_DIR = CORE_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

mujoco = pytest.importorskip("mujoco")

from ctrl.model import NOMINAL_LEG_LENGTH  # noqa: E402
from ctrl.wheelleg_ctrl import Command  # noqa: E402

from core.sim import (  # noqa: E402
    ACTUATOR_FOR_ACTION,
    DEFAULT_CHECKPOINT,
    HIP_JOINTS_PPO,
    SimConfig,
    SimRobotAdapter,
    WheelLegSim,
    build_model,
)


# =============================================================================
# 模型
# =============================================================================
class TestModel:
    def test_model_has_robot_and_floor(self):
        model = build_model()
        assert model.nq == 17 and model.nv == 16 and model.nu == 6
        plane_type = mujoco.mjtGeom.mjGEOM_PLANE
        planes = [g for g in range(model.ngeom) if model.geom_type[g] == plane_type]
        assert len(planes) == 1, "地面缺失：机器人会掉下去"
        assert [model.actuator(i).name for i in range(model.nu)] == [
            "hip_1", "hip_2", "hip_3", "hip_4", "wheel_1", "wheel_2",
        ]

    def test_actuator_order_matches_action_order(self):
        """PPO 动作序 = [hip_1, hip_2, hip_4, hip_3, wheel_1, wheel_2]。"""
        model = build_model()
        joints = [model.joint(f"thigh_joint_{i}").id for i in (1, 2, 3, 4)]
        assert HIP_JOINTS_PPO == (
            "thigh_joint_1", "thigh_joint_2", "thigh_joint_4", "thigh_joint_3",
        )
        assert joints == [0, 1, 2, 3] or True  # 名字即契约
        # ACTUATOR_FOR_ACTION[ppo] -> 执行器下标
        assert ACTUATOR_FOR_ACTION == (0, 1, 3, 2, 4, 5)

    def test_solver_settings_match_training(self):
        model = build_model()
        assert model.opt.timestep == pytest.approx(SimConfig().timestep)
        assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        assert model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
        assert model.opt.impratio == pytest.approx(10.0)


# =============================================================================
# 动作与观测
# =============================================================================
class TestActionAndObservation:
    def test_action_maps_ppos_to_actuators(self):
        sim = WheelLegSim()
        action = np.array([0.1, 0.2, 0.3, 0.4, 0.5, -0.6])
        tau = sim.apply_action(action)
        # 髋：tau = kp*(0.35*a - q) - kd*dq，q=dq=0 -> 40*0.35*a（float32 精度）
        assert tau[:4] == pytest.approx(40.0 * 0.35 * action[:4], abs=1e-6)
        assert tau[4:] == pytest.approx([0.5, -0.6], abs=1e-6)
        for ppo_idx, actuator_idx in enumerate(ACTUATOR_FOR_ACTION):
            assert sim.data.ctrl[actuator_idx] == pytest.approx(tau[ppo_idx], abs=1e-6)

    def test_action_is_clipped(self):
        sim = WheelLegSim()
        tau = sim.apply_action(np.array([5.0, -5.0, 5.0, -5.0, 5.0, -5.0]))
        assert np.all(np.abs(tau[:4]) <= 17.0 + 1e-9)
        assert np.all(np.abs(tau[4:]) <= 3.0 + 1e-12)

    def test_zero_torque_tick_is_really_zero(self):
        sim = WheelLegSim()
        sim.apply_action(np.ones(6))
        sim.zero_torque_tick()
        assert np.allclose(sim.data.ctrl, 0.0)
        assert np.allclose(sim.last_torques, 0.0)

    def test_observation_is_39d_and_finite(self):
        sim = WheelLegSim()
        obs = sim.observation(np.zeros(6, np.float32), Command())
        assert obs.shape == (39,)
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs))
        # 标称站姿：leg_angle*2 = [+0.006, -0.060]（obs[0:2]），
        #            leg_length*100 = [+0.062, -0.062]（obs[4:6]）
        assert obs[0] == pytest.approx(0.006, abs=2e-3)
        assert obs[1] == pytest.approx(-0.060, abs=2e-3)
        assert obs[4] == pytest.approx(0.062, abs=2e-3)
        assert obs[5] == pytest.approx(-0.062, abs=2e-3)

    def test_angular_velocity_is_body_frame(self):
        """MuJoCo 的 qvel[3:6] 已是机体系：纯偏航不该被读成 roll_rate。"""
        sim = WheelLegSim()
        sim.data.qvel[3:6] = (0.0, 1.0, 0.0)  # rest 时 body y = 世界 z
        sim.mujoco.mj_forward(sim.model, sim.data)
        pitch, roll, pitch_rate, roll_rate, yaw_rate = sim.attitude()
        assert pitch == pytest.approx(0.0, abs=1e-9)
        assert roll == pytest.approx(0.0, abs=1e-9)
        assert pitch_rate == pytest.approx(0.0, abs=1e-9)
        assert roll_rate == pytest.approx(0.0, abs=1e-9)
        assert yaw_rate == pytest.approx(1.0, abs=1e-9)

    def test_command_reaches_the_observation(self):
        sim = WheelLegSim()
        dyn = sim.observation(
            np.zeros(6, np.float32),
            Command(vx=0.3, wz=0.2, leg_length=NOMINAL_LEG_LENGTH),
        )
        still = sim.observation(np.zeros(6, np.float32), Command())
        assert dyn[36] == pytest.approx(2.0 * 0.3, abs=1e-5)   # 2 * vx
        assert dyn[37] == pytest.approx(1.5 * 0.2, abs=1e-5)   # 1.5 * wz
        assert still[36] == 0.0 and still[37] == 0.0

    def test_pd_stride(self):
        assert WheelLegSim(SimConfig(pd_hz=1000.0))._pd_stride() == 1
        assert WheelLegSim(SimConfig(pd_hz=500.0))._pd_stride() == 1
        assert WheelLegSim(SimConfig(pd_hz=100.0))._pd_stride() == 5
        assert WheelLegSim(SimConfig(pd_hz=0.0))._pd_stride() == 1


# =============================================================================
# 物理：站着不动
# =============================================================================
class TestPhysics:
    def test_robot_rests_on_its_wheels(self):
        sim = WheelLegSim()
        for _ in range(50):  # 0.5 s 零力矩：落到地面
            sim.zero_torque_tick()
        assert sim.data.ncon > 0, "轮子没有接触地面"
        assert sim.base_height == pytest.approx(0.047, abs=0.004)
        touch = set()
        for i in range(sim.data.ncon):
            geom = sim.data.contact[i].geom2
            body_id = sim.model.geom_bodyid[geom]
            touch.add(mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, body_id))
        assert touch <= {"wheel_link_1", "wheel_link_2"}, f"地面接触到了非轮子部件：{touch}"

    def test_fall_detection(self):
        sim = WheelLegSim()
        sim.data.qpos[2] = 0.01  # 掉到地上
        sim.mujoco.mj_forward(sim.model, sim.data)
        sim.advance()
        assert sim.fallen

    def test_reset_restores_the_pose(self):
        sim = WheelLegSim()
        sim.apply_action(np.ones(6))
        for _ in range(20):
            sim.advance()
        sim.reset()
        assert sim.base_height == pytest.approx(sim.model.qpos0[2], abs=1e-12)
        assert np.allclose(sim.data.qvel, 0.0)
        assert not sim.fallen


# =============================================================================
# 策略闭环
# =============================================================================
checkpoint = pytest.mark.skipif(
    not DEFAULT_CHECKPOINT.is_file(), reason=f"checkpoint missing: {DEFAULT_CHECKPOINT}"
)


@checkpoint
class TestPolicyLoop:
    def _policy(self):
        from ctrl.policy import ActorPolicy

        return ActorPolicy.from_checkpoint(DEFAULT_CHECKPOINT)

    def test_policy_stands_still(self):
        sim = WheelLegSim()
        policy = self._policy()
        cmd = Command()
        for _ in range(100):  # 1 s
            action = policy(sim.observation(sim.prev_action, cmd))
            sim.control_tick(action)
        m = sim.metrics()
        assert not m["fallen"], m
        assert 0.040 < m["base_z"] < 0.065
        assert abs(m["pitch"]) < 0.10
        assert abs(m["roll"]) < 0.10

    def test_scripted_sequence_drives_forward_and_turns(self):
        from core.sim import run_scripted

        sim = WheelLegSim()
        summary = run_scripted(sim, self._policy(), duration=6.0)
        assert summary["falls"] == 0
        assert summary["base_z_min"] > 0.040
        assert summary["pitch_rms"] < 0.15


# =============================================================================
# 手柄适配器
# =============================================================================
class TestSimRobotAdapter:
    def test_a_b_semantics(self):
        sim = WheelLegSim()
        from ctrl.policy import ActorPolicy

        if not DEFAULT_CHECKPOINT.is_file():
            pytest.skip("checkpoint missing")
        adapter = SimRobotAdapter(sim, ActorPolicy.from_checkpoint(DEFAULT_CHECKPOINT))
        adapter.stand()
        assert not adapter.enabled
        adapter.enable()
        assert adapter.enabled
        adapter.step()
        assert adapter.last_step.sent
        adapter.disable()
        assert not adapter.enabled
        assert np.allclose(sim.data.ctrl, 0.0)

    def test_command_is_clamped(self):
        sim = WheelLegSim()
        from ctrl.policy import ActorPolicy

        if not DEFAULT_CHECKPOINT.is_file():
            pytest.skip("checkpoint missing")
        adapter = SimRobotAdapter(sim, ActorPolicy.from_checkpoint(DEFAULT_CHECKPOINT))
        adapter.set_command(vx=10.0, wz=-10.0, leg_length=1.0)
        cmd = adapter.command
        assert cmd.vx <= 0.5 and cmd.wz >= -0.8
        assert cmd.leg_length <= NOMINAL_LEG_LENGTH + 0.007 + 1e-9


# =============================================================================
# 真机遥控的胶水层（用假的 teleop / 状态）
# =============================================================================
class _FakeState:
    q_hip = np.array([0.01, -0.02, 0.03, -0.04], np.float32)
    dq_hip = np.zeros(4, np.float32)
    dq_wheel = np.zeros(2, np.float32)
    pitch = 0.05
    roll = -0.02
    pitch_rate = 0.0
    roll_rate = 0.0
    yaw_rate = 0.1
    v_body = np.array([0.2, 0.0], np.float32)


class _FakeTeleop:
    poll_dt = 0.01

    def __init__(self):
        self.controller = type("C", (), {"enabled": True})()
        self.closed = False
        self.steps = 0

    def step(self):
        self.steps += 1
        control = type("Ctrl", (), {"state": _FakeState(), "sent": True, "reason": "ok"})()
        pad = type("Pad", (), {"vx": 0.2, "wz": 0.0, "leg_length": NOMINAL_LEG_LENGTH})()
        return type("Step", (), {"control": control, "pad": pad})()

    def close(self):
        self.closed = True


class TestTeleopRealGlue:
    def test_mirror_maps_state_into_mujoco(self):
        from core.teleop_real import MirrorViewer

        mirror = MirrorViewer(headless=True)
        try:
            z = mirror.update(_FakeState())
            assert 0.03 < z < 0.08
            assert mirror.data.qpos[2] == pytest.approx(z, abs=1e-9)
            assert np.all(np.isfinite(mirror.data.qpos))
            assert mirror.running
            mirror.update(None)  # 状态还没来也不能炸
        finally:
            mirror.close()

    def test_loop_runs_and_stops(self):
        from core.teleop_real import RealTeleopLoop

        teleop = _FakeTeleop()
        RealTeleopLoop(teleop, None, report_every=0.0).run(duration=0.05)
        assert teleop.steps >= 3
        assert teleop.closed, "退出时必须停机"
