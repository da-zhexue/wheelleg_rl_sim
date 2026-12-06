"""Wheel-leg controller ported 1:1 from the STM32 firmware in ``wheelleg_lqr``.

``wheelleg_lqr`` is the reference implementation and is never edited from here;
this module reproduces its control chain on the MuJoCo model of
``urdf/MuJoCo/robot/robot.xml`` so that a simulation run and a robot run execute
the same law with the same numbers.

Firmware sources reproduced below
---------------------------------
    APP/chassis_task.c        chassis_feedback_update / chassis_T_calc /
                              chassis_jump / chassis_motor_torque_calc
    APP/chassis_task.h        limits, LEG_LEN_*, WHEEL_TORCH_LIMIT, ...
                              (LQR_K lives in chassis_task.c)
    APP/observe_task.c        wheel-speed velocity observer + Kalman filter
    BSP/algorithm/vmc.c       VMC_calc_1 (state) / VMC_calc_2 (analytic jacobian)
    BSP/algorithm/lqr.c       LQR_Calc:  T = +K * err
    BSP/algorithm/pid.c       PID_calc:  PID_POSITION mode, per-tick derivative,
                              `out_limit_delta` slew limiting, I disabled by
                              max_iout = 0
    tools/verify_sync.m       shows the analytic jacobian == the FK jacobian
    tools/lqr_design_real.m   where LQR_K comes from

Control chain, one 2 ms tick (same order as chassis{L,R}_task)
-------------------------------------------------------------
    1. rc_update()        x_set += v_set*dt, clamp leg_set, turn_T
    2. feedback_update()  VMC_calc_1 -> L0, alpha, theta and their rates;
                          observer -> v_filter, x_filter += v_filter*dt
    3. t_calc()           LQR_Calc -> T_wheel, T_hip;  T_wheel -= turn_T
    4. torque_calc()      F0 = PID(L0, leg_set) + MG/cos(theta);
                          VMC_calc_2 -> joint torques
    5. limits             |F0| <= 100 N, |T_wheel| <= 0.8 N*m,
                          |T_joint| <= 2 N*m (6 N*m while jumping)

Sign conventions (the only thing that had to be translated)
-----------------------------------------------------------
* The firmware's ``pitchR = IMU_PITCH_SIGN * ins.Roll`` is positive nose-**down**;
  the MuJoCo pitch is positive nose-**up**.  ``sim_gain`` folds that one sign
  change into the LQR gain, exactly like ``lqr_design.m`` folds the polarity into
  the gain it prints.
* vmc.c computes ``theta = pi/2 - Pitch - phi0`` with ``alpha = pi/2 - phi0`` in a
  frame whose Y axis points from the hip towards the wheel.  ``Leg`` measures
  ``leg_angle = phi0 + pi/2`` in the MJCF frame (Y = up); since the two phi0 have
  opposite signs the definitions coincide: ``theta = leg_angle - pitchR``.
* vmc.c solves the C point on the ``B0 + sqrt(disc)`` branch, which on this
  linkage selects the knee-down assembly (L0 ~ 0.133 m).  ``Leg.fk`` keeps the
  branch that matches the model and ``verify_sync.m`` (L0 ~ 0.059 m at the
  standing pose); see the project report.
* vmc.c emits ``torque_set[0] = j11*F0 + j12*Tp`` and sends it to
  ``joint_motor[0]``; which motor that is depends on the wiring, and the two legs
  are wired mirrored.  Here the physically unambiguous mapping is used instead:
  ``tau_phi1 = j11*F0 + j12*Tp`` goes to the joint that owns ``phi1``, i.e.
  ``tau = J^T [F0; Tp]`` from verify_sync.m.
* The firmware's left leg runs the mirrored implementation (negated pitch, phi1 /
  phi4 swapped, negated x / v error); its net physical law equals the right
  leg's, so the symmetric MuJoCo model runs the right-leg law on both legs.
* ``chassis_T_calc`` subtracts ``turn_T`` from both wheel channels.  That is a yaw
  couple on the robot only because the left wheel's motor is wired mirrored; the
  MJCF has no mirrored wiring, so ``TURN_COUPLING`` writes the couple out.

Model-dependent constants
-------------------------
Four firmware numbers describe the *robot* rather than the control law and are
mapped to the model's equivalent here; each one is flagged at its definition:
``MG`` (robot mass vs model mass), ``DEFAULT_LEG_LEN`` and ``LEG_LEN_MIN`` /
``LEG_LEN_MAX`` (robot encoder frame vs CAD frame).

Consequences visible in the simulation
--------------------------------------
The port is byte-for-byte in structure, and it runs the *polarity-corrected*
``LQR_K`` (see ``sim_gain``).  Two firmware numbers are still much softer than
the model's LQR solution, so a sim run does not settle exactly at the CAD pose.
Both are the firmware's own values, kept verbatim:

* ``LQR_K``'s pitch pair is ~4x the ``lqr_design.m`` solution, so the tilt loop
  saturates the 0.8 N*m wheel limit within ~0.25 deg and the sim shows a ~1-2 deg
  / ~0.8 Hz pitch oscillation.
* **the leg PID is far too soft.**  ``F0 = kp*(leg_set - L0) + MG/cos(theta)``, so
  an *unloaded* leg settles at ``L0 = leg_set + MG/kp``.  With the firmware's live
  ``kp = 150`` that is ``0.0784 + 17.54/150 = 0.195 m`` -- the leg runs out to
  ~20 cm the moment the hips (instead of the leg) carry the body.  The same line
  is why the leg loop has no damping: ``kd = 10`` is a per-tick increment, i.e.
  ~0.02 N*s/m against ~33 N*s/m for critical damping.  ``chassis_task.c``'s own
  comment wants ``kp = 5000``, ``kd = 50000`` (100 N*s/m): 3.5 mm offset and real
  damping.  See ``tests/test_sync.py::TestLegPIDOffset``.

Known firmware defect this port deliberately corrects (see ``diagnose.py`` for
the symptom): the right leg's crossed ``torque_set[0]`` / ``torque_set[1]`` in
``chassis_motor_control`` -- the right leg reads ``phi4`` from
``joint_motor_right[0]`` but sends the ``phi1`` torque to that same motor, so its
``F0`` comes out inverted and that leg collapses.  Fixed on the machine
2026-12-05; the robot then needs ``LQR_K``'s hip row *all positive*, as written.

The hip leg-angle flip in ``sim_gain`` is therefore a property of this model, not
of the firmware: do not derive a firmware change from a sim run.
"""

import math

import mujoco
import numpy as np

# =============================================================================
# APP/chassis_task.c : LQR_K[12] and its polarity
# =============================================================================

# Verbatim from the firmware.  `err` there (chassis_T_calc, right leg) is
#   [theta, d_theta, x_filter - x_set, v_filter - v_set*V_COE,
#    pitchR - PITCH_OFFSET, pitchgyroR]
LQR_K = np.array([
    [-25.1483, -3.9164, 1.3709, 15.3445, 161.6179, 13.5250],   # 轮端 T_w
    [20.9227, 2.3179, 0.6141, 6.8591, 45.4753, 0.9607],        # 髋关节 T_p
])

# The gain `lqr_design_real.m` prints for the *design* solution.  It is kept only
# so tests/test_sync.py can prove that sim_gain() maps it onto the validated
# lqr_design.m gain; the firmware has it commented out in chassis_task.c.
LQR_K_DESIGN = np.array([
    [-23.237897, -2.182420, 1.748255, 17.840234, 20.933037, 2.614164],
    [3.831220, 0.369642, 0.485697, 4.917659, 19.632040, 0.875007],
])


# Model-side correction, NOT a firmware bug -- see sim_gain().
LQR_HIP_LEG_PAIR_SIGN = -1.0


def sim_gain(k_fw):
    """Express the firmware's ``LQR_K`` in the MuJoCo controller's state basis.

    Two flips, of very different standing:

    * **Physical.**  The firmware's ``pitchR = IMU_PITCH_SIGN * ins.Roll`` is
      nose-down positive while the MuJoCo pitch is nose-up positive -> negate the
      wheel row's pitch pair.
    * **Model-side, unjustified on the robot.**  This model also needs the hip
      row's leg-angle pair flipped (``LQR_HIP_LEG_PAIR_SIGN``) for the hip loop to
      be stable.  The robot does *not*: once the right leg's crossed torque
      channels are fixed, ``LQR_K``'s hip row is correct **as written, all six
      numbers positive**, confirmed on the machine.  So the flip below belongs to
      the simulator's sign chain -- one of this ``Leg``'s ``alpha``, the ``Tp``
      convention, or the hip actuator sense in the MJCF -- and must not be mirrored
      into ``chassis_task.c``.  It stays here so a sim run still stands.

    Note that ``theta = pi/2 - Pitch - phi0`` mixes pitch into the leg-angle
    channel, so "which numbers of the row to flip" only makes sense as a group;
    flipping the leg-angle pair alone also moves the pitch coefficient
    (``k0 - k4``), which is why this cannot be reasoned about one number at a time.

    Anchor (asserted by tests/test_sync.py): feeding ``LQR_K_DESIGN`` through this
    function returns exactly ``-K`` from ``lqr_design.m``, i.e. the gain the
    validated simulation has always used.

    The returned matrix is used as ``T = sim_gain(LQR_K) @ err`` with the
    firmware's own `err`, so ``LQR_K`` stays the single tuning knob.
    """
    gain = np.array(k_fw, dtype=float)
    gain[0, 4:6] *= -1.0        # 轮端：实机 pitch 低头为正 -> 仿真抬头为正（物理）
    gain[1, 0:2] *= LQR_HIP_LEG_PAIR_SIGN   # 髋端：仿真侧符号链差异，实机不需要
    return gain


LQR_K_SIM = sim_gain(LQR_K)

# =============================================================================
# APP/chassis_task.h
# =============================================================================

# MG macro is `0.5f * 3.57582f * 9.81f` in the firmware.  3.57582 kg is the real
# robot (CAD 3.27582 kg plus battery/hardware); the MJCF model weighs 3.27582 kg,
# so the feed-forward has to use the model's mass or the leg loop fights a 9 %
# offset and settles ~10 mm away from leg_set.
MG = 0.5 * 3.27582 * 9.81

PITCH_OFFSET = 0.0               # PITCH_OFFSET
V_COE = 1.0                      # V_COE
IMU_PITCH_SIGN = 1.0             # IMU_PITCH_SIGN

LEG_LEN_1 = 0.0725               # 大腿 (髋 -> 膝)
LEG_LEN_2 = 0.1400               # 小腿 (膝 -> 轮心)
LEG_LEN_5 = 0.0790               # 同一腿两个髋关节 A/E 的前后间距

WHEEL_TORCH_LIMIT = 0.8          # 轮端扭矩限幅 [N*m]
F0_TORCH_LIMIT = 100.0           # VMC 虚拟腿力限幅 [N]
# 关节扭矩限幅。注意 F0 本身的占用：立姿 j11 = dL0/dphi1 随腿长快速变化
#   L0=0.059 -> j11=0.0117 -> F0=17.5 N 需要 0.20 N*m
#   L0=0.078 -> j11=0.0324 -> 需要 0.57 N*m   (实车 DEFAULT_LEG_LEN = 0.0784)
# 所以限幅 0.8 N*m 在实车腿长下只剩 0.24 N*m 给控制，很小的 Tp 就会把关节顶住。
JOINT_TORCH_LIMIT_DEFAULT = 2.0  # 关节扭矩限幅 [N*m]
JOINT_TORCH_LIMIT_JUMP = 6.0     # 跳跃时的关节扭矩限幅 [N*m]

# 腿长工作区间。固件写的是 DEFAULT 0.0784 / MIN 0.062 / MAX 0.120，那是实车编码器
# 零位下的读数，与 CAD 站立位 0.0584 正好差 0.0200；本模型的 L0 由关节角直接算出，
# 站立位 = 0.05843（FK，与 tools/README.md 的 CAD 0.0584 一致），机械下死点 0.0548。
# 所以这里用 CAD 坐标系下的数值。
DEFAULT_LEG_LEN = 0.05843        # CAD 站立位 (== 固件 0.0784 的等价量)
LEG_LEN_MIN = 0.0550             # 机械下死点 0.0548 附近
LEG_LEN_MAX = 0.0800

# chassis_task.c : jump state machine
JUMP_1_LEG_LEN = 0.0730
JUMP_1_LEG_BOUNDER = 0.0750
JUMP_2_LEG_LEN = 0.0770
JUMP_2_LEG_BOUNDER = 0.0820
JUMP_3_LEG_LEN = 0.0740
JUMP_3_LEG_BOUNDER = 0.0760

# chassis_task.c : pid_config blocks.
# PID_calc differentiates with the per-tick error increment and does not divide by
# dt, so `kd` is a per-tick gain, exactly like the firmware.  Note that the
# firmware's leg kd = 10 therefore behaves like 10*0.002 = 0.02 N*s/m: the leg
# loop has almost no damping (chassis_task.c's own comment expects kd = 50000 for
# 100 N*s/m).  Kept verbatim; see the report.
LEG_PID_CONFIG = dict(kp=150.0, ki=0.0, kd=10.0, max_out=100.0, max_iout=0.0,
                      deadzone=0.0, slew=40.0)
TURN_PID_CONFIG = dict(kp=2.0, ki=0.0, kd=0.4, max_out=0.8, max_iout=0.0,
                       deadzone=0.0, slew=40.0)

# chassis_T_calc computes turn_T, but that line is commented out in the firmware,
# so turn_T is always 0 on the robot.  The sim keeps the same formula and gains so
# the yaw axis stays testable; False reproduces the firmware exactly.
TURN_PID_ENABLED = True

# chassis_T_calc subtracts turn_T from *both* wheel channels.  On the robot that
# is a yaw couple because the left wheel's motor is wired mirrored; the MJCF has
# no mirrored wiring, so the couple is written out explicitly here (leg 0 = left,
# leg 1 = right -- see src/ppo/wheelleg_ppo/tasks/kinematics.py).  A positive
# turn_T yaws positive: with this pair the yaw settles on turn_set, with the
# firmware's common-mode form it does not respond at all.
TURN_COUPLING = (1.0, -1.0)

# APP/chassis_task.h : CHASSIS_CTRL_LOOP = 1 ms, CHASSIS_DELAY_CNT = 2.0
# -> one control tick every 2 ms, which is also the MuJoCo timestep.
CHASSIS_CTRL_LOOP = 0.002

# =============================================================================
# APP/observe_task.h / observe_task.c
# =============================================================================

WHEEL_RADIUS = 0.02848
OBESERVE_TASK_LOOP = 0.001        # 观测任务周期 [s]

KF_F = np.array([[1.0, 0.003], [0.0, 1.0]])       # vaEstimateKF_F
KF_P = np.array([[1.0, 0.0], [0.0, 1.0]])         # vaEstimateKF_P
KF_Q = np.array([[1.0, 0.0], [0.0, 1.0]])         # vaEstimateKF_Q
KF_R = np.array([[200.0, 0.0], [0.0, 200.0]])     # vaEstimateKF_R
KF_H = np.array([[1.0, 0.0], [0.0, 1.0]])         # vaEstimateKF_H

# Actuator-side sign factors of this MJCF.  The firmware has no equivalent: motor
# mounting fixes the direction there.  Unchanged from the previous version of this
# file, i.e. known to drive the model the right way round.
HIP_TORQUE_SIGN = 1.0
WHEEL_TORQUE_SIGN = -1.0


def quat2mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _limit_max(value, limit):
    """LimitMax() from pid.c."""
    if value > limit:
        return limit
    if value < -limit:
        return -limit
    return value


def _cos_guard(theta):
    """cos(theta) with a floor, so MG/cos cannot divide by zero (vmc.c does not)."""
    cos_t = math.cos(theta)
    if abs(cos_t) < 1e-3:
        cos_t = math.copysign(1e-3, cos_t)
    return cos_t


class PID:
    """BSP/algorithm/pid.c, PID_POSITION mode, verbatim."""

    def __init__(self, config):
        self.kp = config["kp"]
        self.ki = config["ki"]
        self.kd = config["kd"]
        self.max_out = config["max_out"]
        self.max_iout = config["max_iout"]
        self.deadzone = config["deadzone"]
        self.out_limit_delta = config["slew"]
        self.reset()

    def reset(self):
        self.out = [0.0, 0.0]
        self.error = [0.0, 0.0, 0.0]
        self.dbuf = [0.0, 0.0, 0.0]
        self.pout = self.iout = self.dout = 0.0
        self.setpoint = self.feedback = 0.0

    def __call__(self, ref, set_):
        """PID_calc(pid, ref, set); error = set - ref."""
        self.out[1] = self.out[0]
        self.error[2] = self.error[1]
        self.error[1] = self.error[0]
        self.setpoint = set_
        self.feedback = ref
        self.error[0] = set_ - ref
        if self.deadzone > 0.0 and -self.deadzone < self.error[0] < self.deadzone:
            self.out[0] = 0.0
        else:
            self.dbuf[2] = self.dbuf[1]
            self.dbuf[1] = self.dbuf[0]
            self.dbuf[0] = self.error[0] - self.error[1]
            self.pout = self.kp * self.error[0]
            self.iout += self.ki * self.error[0]
            self.dout = self.kd * self.dbuf[0]
            self.iout = _limit_max(self.iout, self.max_iout)
            self.out[0] = self.pout + self.iout + self.dout
            if self.iout * self.error[0] < 0.0:
                self.iout = 0.0
            self.out[0] = _limit_max(self.out[0], self.max_out)
        # 输出变化率限幅 (out_limit_delta_P / out_limit_delta_N, both 40)
        temp = self.out[0] - self.out[1]
        if self.out[1] >= 0.0:
            if temp > self.out_limit_delta:
                self.out[0] = self.out[1] + self.out_limit_delta
            elif temp < -self.out_limit_delta:
                self.out[0] = self.out[1] - self.out_limit_delta
        else:
            if temp < -self.out_limit_delta:
                self.out[0] = self.out[1] - self.out_limit_delta
            elif temp > self.out_limit_delta:
                self.out[0] = self.out[1] + self.out_limit_delta
        return self.out[0]


class VelocityObserver:
    """APP/observe_task.c: 2-state Kalman filter on [velocity, acceleration]."""

    def __init__(self):
        self.xhat = np.zeros(2)
        self.p = KF_P.copy()
        self.filtered = np.zeros(2)

    def reset(self):
        self.xhat[:] = 0.0
        self.p = KF_P.copy()
        self.filtered[:] = 0.0

    def update(self, vel, acc):
        # 1. xhat'(k) = F xhat(k-1)
        xhat_minus = KF_F @ self.xhat
        # 2. P'(k) = F P(k-1) F' + Q
        p_minus = KF_F @ self.p @ KF_F.T + KF_Q
        # 3. K(k) = P'(k) H' (H P'(k) H' + R)^-1
        kalman = p_minus @ KF_H.T @ np.linalg.inv(KF_H @ p_minus @ KF_H.T + KF_R)
        # 4. xhat(k) = xhat'(k) + K (z - H xhat'(k))
        z = np.array([vel, acc], dtype=float)
        self.xhat = xhat_minus + kalman @ (z - KF_H @ xhat_minus)
        # 5. P(k) = P'(k) - K H P'(k)
        self.p = p_minus - kalman @ KF_H @ p_minus
        self.filtered = self.xhat.copy()
        return self.filtered


class Leg:
    """One diamond 4-bar leg in the sagittal plane of the MJCF base frame."""

    def __init__(self, model, data, names, frame, leg_id):
        self.id = leg_id
        self.hip_a = model.joint(names["hipA"]).id
        self.hip_e = model.joint(names["hipE"]).id
        self.cal_a = model.joint(names["calfA"]).id
        self.cal_e = model.joint(names["calfE"]).id
        self.wheel = model.joint(names["wheel"]).id
        self.wheel_body = model.body(names["wheelBody"]).id
        self.act_a = model.actuator(names["actA"]).id
        self.act_e = model.actuator(names["actE"]).id
        self.act_w = model.actuator(names["actW"]).id

        r0, base0 = frame
        self.lateral, self.up, self.fwd = r0[:, 0], r0[:, 1], -r0[:, 2]

        def planar(p):
            d = p - base0
            return np.array([d @ self.fwd, d @ self.up])

        self.a = planar(data.xanchor[self.hip_a])
        self.e = planar(data.xanchor[self.hip_e])
        b = planar(data.xanchor[self.cal_a])
        d = planar(data.xanchor[self.cal_e])
        c0 = planar(data.xpos[self.wheel_body])

        # 4-bar link lengths, measured once from the standing pose
        self.l1 = float(np.linalg.norm(b - self.a))
        self.l2 = float(np.linalg.norm(c0 - b))
        self.l4 = float(np.linalg.norm(d - self.e))
        self.l3 = float(np.linalg.norm(c0 - d))
        self.l5 = float(np.linalg.norm(self.e - self.a))

        self.s_a = float(np.sign(data.xaxis[self.hip_a] @ self.lateral))
        self.s_e = float(np.sign(data.xaxis[self.hip_e] @ self.lateral))
        self.s_w = float(np.sign(data.xaxis[self.wheel] @ self.lateral))
        self.phi_a0 = math.atan2(float(b[1] - self.a[1]), float(b[0] - self.a[0]))
        self.phi_e0 = math.atan2(float(d[1] - self.e[1]), float(d[0] - self.e[0]))
        self.hip_mid = 0.5 * (self.a + self.e)
        self.qadr = [int(model.jnt_qposadr[j]) for j in (self.hip_a, self.hip_e, self.wheel)]
        self.vadr = [int(model.jnt_dofadr[j]) for j in (self.hip_a, self.hip_e, self.wheel)]

        # vmc_leg_t
        self.phi1 = self.phi_a0
        self.phi4 = self.phi_e0
        self.L0 = 0.0
        self.phi0 = 0.0
        self.alpha = 0.0
        self.d_phi0 = 0.0
        self.d_alpha = 0.0
        self.d_L0 = 0.0
        self.theta = 0.0
        self.d_theta = 0.0
        self.phi2 = self.phi3 = 0.0
        self.j = np.zeros((2, 2))
        self.j21 = self.j22 = 0.0
        self.F0 = 0.0
        self.Tp = 0.0
        self.torque = np.zeros(2)
        self.first_flag = False
        self.last_phi0 = 0.0
        self.last_alpha = 0.0
        self.last_L0 = 0.0
        self.last_d_L0 = 0.0
        self.last_d_theta = 0.0

    # -- kinematics ----------------------------------------------------------
    def links(self, q):
        return (self.phi_a0 + self.s_a * q[self.qadr[0]],
                self.phi_e0 + self.s_e * q[self.qadr[1]])

    def fk(self, phi1, phi4):
        """C point of the 4-bar, plus the virtual leg length and angle."""
        b = self.a + self.l1 * np.array([math.cos(phi1), math.sin(phi1)])
        d = self.e + self.l4 * np.array([math.cos(phi4), math.sin(phi4)])
        delta = d - b
        dist = float(np.linalg.norm(delta))
        l2, l3 = self.l2, self.l3
        # keep the two circles intersecting
        dist = min(max(dist, abs(l2 - l3) + 1e-6), l2 + l3 - 1e-6)
        ex = delta / float(np.linalg.norm(delta))
        a = (l2 * l2 - l3 * l3 + dist * dist) / (2.0 * dist)
        h = math.sqrt(max(l2 * l2 - a * a, 0.0))
        base = b + a * ex
        n = np.array([-ex[1], ex[0]])
        cand1, cand2 = base + h * n, base - h * n
        # knee-up / wheel-down assembly (the branch the MJCF and verify_sync.m use)
        c = cand1 if cand1[1] < cand2[1] else cand2
        L0 = float(np.linalg.norm(c - self.hip_mid))
        phi0 = math.atan2(float(c[1] - self.hip_mid[1]), float(c[0] - self.hip_mid[0]))
        return L0, phi0, c, b, d

    def jacobian(self, phi1, phi4, L0, phi0, c, b, d):
        """VMC_calc_2's analytic jacobian (verify_sync.m: j == FK jacobian).

        Returns [[dL0/dphi1, dalpha/dphi1], [dL0/dphi4, dalpha/dphi4]].  vmc.c
        writes the same four numbers as j11, j12, j21, j22.
        """
        l1, l4 = self.l1, self.l4
        phi2 = math.atan2(float(c[1] - b[1]), float(c[0] - b[0]))
        phi3 = math.atan2(float(c[1] - d[1]), float(c[0] - d[0]))
        den = math.sin(phi3 - phi2)
        if abs(den) < 1e-9:
            return np.zeros((2, 2))
        j11 = l1 * math.sin(phi0 - phi3) * math.sin(phi1 - phi2) / den
        j12 = l1 * math.cos(phi0 - phi3) * math.sin(phi1 - phi2) / (L0 * den)
        j21 = l4 * math.sin(phi0 - phi2) * math.sin(phi3 - phi4) / den
        j22 = l4 * math.cos(phi0 - phi2) * math.sin(phi3 - phi4) / (L0 * den)
        self.phi2, self.phi3 = phi2, phi3
        return np.array([[j11, j12], [j21, j22]])

    def update(self, q, qd, pitch, pitchgyro, dt):
        """VMC_calc_1: joint angles -> L0 / alpha / theta and their rates."""
        self.phi1, self.phi4 = self.links(q)
        self.L0, self.phi0, c, b, d = self.fk(self.phi1, self.phi4)
        self.j = self.jacobian(self.phi1, self.phi4, self.L0, self.phi0, c, b, d)
        self.alpha = self.phi0 + math.pi / 2.0        # 腿摆角，向前为正

        # vmc.c differentiates phi0 numerically instead of using the jacobian
        if not self.first_flag:
            self.last_phi0 = self.phi0
            self.last_alpha = self.alpha
            self.first_flag = True
        self.d_phi0 = (self.phi0 - self.last_phi0) / dt
        self.d_alpha = (self.alpha - self.last_alpha) / dt
        self.last_phi0 = self.phi0
        self.last_alpha = self.alpha

        self.theta = self.alpha - pitch                # vmc.c: pi/2 - Pitch - phi0
        self.d_theta = self.d_alpha - pitchgyro        # vmc.c: -PithGyro - d_phi0

        self.d_L0 = (self.L0 - self.last_L0) / dt
        self.last_d_L0 = self.d_L0
        self.last_L0 = self.L0
        self.last_d_theta = self.d_theta

    def torque_map(self):
        """VMC_calc_2: tau = J^T [F0; Tp]."""
        self.torque[0] = self.j[0, 0] * self.F0 + self.j[0, 1] * self.Tp
        self.torque[1] = self.j[1, 0] * self.F0 + self.j[1, 1] * self.Tp
        if self.phi2 == self.phi3:      # vmc.c's degenerate guard
            self.torque[:] = 0.0
        return self.torque

    def wheel_spin(self, data):
        """Absolute wheel angular velocity, forward rolling positive [rad/s]."""
        ang = np.asarray(data.cvel[self.wheel_body]).reshape(-1)[0:3]
        return -float(ang @ self.lateral)

    def hip_velocity(self, data):
        """observe_task.c: vrb = w*R + L0*d_theta*cos(theta) + dL0*sin(theta)."""
        return (self.wheel_spin(data) * WHEEL_RADIUS
                + self.L0 * self.d_theta * math.cos(self.theta)
                + self.d_L0 * math.sin(self.theta))


class WheelLegController:
    """chassis_t / chassis_ctrl_t of the firmware, running on one MuJoCo model."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        self.dt = float(model.opt.timestep)

        data.qpos[:] = model.qpos0
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        self.base = model.body("base_link").id
        r0 = data.xmat[self.base].reshape(3, 3).copy()
        frame = (r0, data.xpos[self.base].copy())
        self.legs = [
            Leg(model, data, dict(hipA="thigh_joint_1", hipE="thigh_joint_2",
                                  calfA="calf_joint_1", calfE="calf_joint_2",
                                  wheel="wheel_joint_1", wheelBody="wheel_link_1",
                                  actA="hip_1", actE="hip_2", actW="wheel_1"),
                frame, 0),
            Leg(model, data, dict(hipA="thigh_joint_4", hipE="thigh_joint_3",
                                  calfA="calf_joint_4", calfE="calf_joint_3",
                                  wheel="wheel_joint_2", wheelBody="wheel_link_2",
                                  actA="hip_4", actE="hip_3", actW="wheel_2"),
                frame, 1),
        ]
        self.lateral, self.up, self.fwd = r0[:, 0], r0[:, 1], -r0[:, 2]

        # legs at the standing pose, for DEFAULT_LEG_LEN
        self.stationary_leg_len = float(np.mean(
            [leg.fk(*leg.links(model.qpos0))[0] for leg in self.legs]))

        self.leg_pid = [PID(LEG_PID_CONFIG) for _ in self.legs]
        self.turn_pid = PID(TURN_PID_CONFIG)
        self.observer = VelocityObserver()

        self.T_w = np.zeros(len(self.legs))
        self.T_p = np.zeros(len(self.legs))
        self.err = np.zeros((len(self.legs), 6))
        self.jump_time = [0, 0]
        self.reset()

    # -- state ---------------------------------------------------------------
    def reset(self):
        """Put the plant and every controller state back to the standing pose."""
        self.data.qpos[:] = self.model.qpos0
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.v_set = 0.0
        self.x_set = 0.0
        self.turn_set = 0.0
        self.theta_set = 0.0
        self.leg_set = self.stationary_leg_len
        self.last_leg_set = self.leg_set
        self.v_filter = 0.0
        self.x_filter = 0.0
        self.pitch = 0.0
        self.pitchgyro = 0.0
        self.total_yaw = 0.0
        self.yaw_rate = 0.0
        self.turn_T = 0.0
        self.leg_tp = 0.0            # 防劈叉，固件里 PID_calc 被注释 -> 恒 0
        self.roll_f0 = 0.0           # 横滚补偿，固件里从未赋值 -> 恒 0
        self.leg_flag = 0
        self.jump_flag = 0
        self.jump_flag2 = 0
        self.jump_time = [0, 0]

        for pid in self.leg_pid:
            pid.reset()
        self.turn_pid.reset()
        self.observer.reset()
        for leg in self.legs:
            leg.first_flag = False
            leg.F0 = 0.0
            leg.Tp = 0.0
            leg.torque[:] = 0.0
        self.T_w[:] = 0.0
        self.T_p[:] = 0.0
        self.err[:] = 0.0

    # -- measurement ---------------------------------------------------------
    def body_state(self, q, qd):
        """(pitch, pitch_rate, x, v, yaw, yaw_rate) of the base body.

        pitch / pitch_rate come out in the firmware's convention (nose-down
        positive, i.e. what ``IMU_PITCH_SIGN * ins.Roll`` reads), so they can be
        fed to the vmc.c / chassis_task.c formulas unchanged.
        """
        r = quat2mat(q[3:7])
        fwd, up, lateral = -r[:, 2], r[:, 1], r[:, 0]
        pitch_up = math.atan2(float(fwd[2]), float(fwd[1]))
        yaw = math.atan2(float(fwd[0]), math.hypot(float(fwd[1]), float(fwd[2])))
        omega = r @ qd[3:6]
        return (-pitch_up, -float(omega @ lateral),
                float(fwd @ q[0:3]), float(fwd @ qd[0:3]),
                yaw, float(omega @ up))

    def _acc_forward(self, data):
        """Body forward acceleration for the observer [m/s^2]."""
        acc = np.asarray(data.cacc[self.base]).reshape(-1)[3:6]
        return float(acc @ self.fwd)

    def feedback_update(self):
        """chassis_feedback_update + observe_task.c."""
        q, qd = self.data.qpos, self.data.qvel
        (pitch, pitchgyro, _x, _v,
         self.total_yaw, self.yaw_rate) = self.body_state(q, qd)
        self.pitch = IMU_PITCH_SIGN * pitch
        self.pitchgyro = IMU_PITCH_SIGN * pitchgyro

        for leg in self.legs:
            leg.update(q, qd, self.pitch, self.pitchgyro, self.dt)

        # 机体前向速度，由轮速 + 腿运动学观测 (observe_task.c's vrb / vlb average)
        v_meas = sum(leg.hip_velocity(self.data) for leg in self.legs) / len(self.legs)
        self.observer.update(v_meas, self._acc_forward(self.data))
        self.v_filter = float(self.observer.filtered[0])
        # observe_task.c: x_filter += v_filter * OBESERVE_TASK_LOOP / 1000
        self.x_filter += self.v_filter * self.dt

    # -- setpoints -----------------------------------------------------------
    def rc_update(self, v_set=None, turn_set=None, leg_set=None, reset_pos=False):
        """chassis_rc_update's setpoint half (the PS2 keys stay in sim.py)."""
        if reset_pos:
            self.x_set = self.x_filter
            self.v_set = 0.0
            self.turn_set = self.total_yaw
            self.leg_set = self.stationary_leg_len
            self.last_leg_set = self.leg_set
            for pid in self.leg_pid:
                pid.reset()
            self.observer.reset()
            self.v_filter = 0.0
            self.x_filter = 0.0
            for leg in self.legs:
                leg.first_flag = False
        if v_set is not None:
            self.v_set = float(v_set)
        if turn_set is not None:
            self.turn_set = float(turn_set)
        if leg_set is not None:
            self.leg_set = min(max(float(leg_set), LEG_LEN_MIN), LEG_LEN_MAX)
        if abs(self.leg_set - self.last_leg_set) > 0.0001:
            self.leg_flag = 1
        self.last_leg_set = self.leg_set

        # chassis_rc_update:  x_set += v_set * CHASSIS_CTRL_LOOP*CHASSIS_DELAY_CNT / 1000
        self.x_set += self.v_set * self.dt

    # -- LQR -----------------------------------------------------------------
    def t_calc(self):
        """chassis_T_calc:  T = LQR_K * err."""
        if TURN_PID_ENABLED:
            turn_err = self.turn_set - self.total_yaw
            if turn_err > math.pi:
                turn_err -= 2.0 * math.pi
            elif turn_err < -math.pi:
                turn_err += 2.0 * math.pi
            self.turn_T = self.turn_pid.kp * turn_err - self.turn_pid.kd * self.yaw_rate
        else:
            self.turn_T = 0.0

        for i, leg in enumerate(self.legs):
            # The firmware's err.  err[4] / err[5] carry the MuJoCo pitch
            # (nose-up positive), i.e. -pitchR; sim_gain() already accounts for
            # that sign (row 0's pitch pair is flipped).
            self.err[i] = (leg.theta,
                           leg.d_theta,
                           self.x_filter - self.x_set,
                           self.v_filter - self.v_set * V_COE,
                           -(self.pitch - PITCH_OFFSET),
                           -self.pitchgyro)
            self.T_w[i] = LQR_K_SIM[0] @ self.err[i]
            self.T_p[i] = LQR_K_SIM[1] @ self.err[i]
            # chassis_T_calc: right_T[0] -= turn_T, right_T[1] += leg_tp
            # (the yaw couple is written out, see TURN_COUPLING)
            self.T_w[i] = _limit_max(self.T_w[i] - TURN_COUPLING[i] * self.turn_T,
                                     WHEEL_TORCH_LIMIT)
            self.T_p[i] += self.leg_tp

    # -- force / torque ------------------------------------------------------
    def _f0(self, i, leg):
        """chassis_jump, then chassis_motor_torque_calc's F0 clamp."""
        if self.jump_flag == 0:
            leg.F0 = (self.leg_pid[i](leg.L0, self.leg_set)
                      + MG / _cos_guard(leg.theta))
        elif self.jump_flag == 1:                     # 压缩
            leg.F0 = (self.leg_pid[i](leg.L0, JUMP_1_LEG_LEN)
                      + MG / _cos_guard(leg.theta))
            if leg.L0 < JUMP_1_LEG_BOUNDER:
                self.jump_time[i] += 1
        elif self.jump_flag == 2:                     # 伸展
            leg.F0 = (self.leg_pid[i](leg.L0, JUMP_2_LEG_LEN)
                      + MG / _cos_guard(leg.theta))
            if leg.L0 > JUMP_2_LEG_BOUNDER:
                self.jump_time[i] += 1
        else:                                         # 恢复
            leg.F0 = self.leg_pid[i](leg.L0, JUMP_3_LEG_LEN)
            self.theta_set = 0.0
            self.x_filter = 0.0
            self.x_set = 0.0
            if leg.L0 < JUMP_3_LEG_BOUNDER:
                self.jump_time[i] += 1
        leg.F0 = _limit_max(leg.F0, F0_TORCH_LIMIT)

    def torque_calc(self, ctrl):
        """chassis_motor_torque_calc: F0 -> joint torques -> actuator commands."""
        limit = JOINT_TORCH_LIMIT_JUMP if self.jump_flag else JOINT_TORCH_LIMIT_DEFAULT
        for i, leg in enumerate(self.legs):
            self._f0(i, leg)
            leg.Tp = self.T_p[i]
            leg.torque_map()
            tau_a = _limit_max(leg.torque[0], limit)
            tau_e = _limit_max(leg.torque[1], limit)
            ctrl[leg.act_a] = leg.s_a * HIP_TORQUE_SIGN * tau_a
            ctrl[leg.act_e] = leg.s_e * HIP_TORQUE_SIGN * tau_e
            ctrl[leg.act_w] = _limit_max(
                WHEEL_TORQUE_SIGN * leg.s_w * self.T_w[i], WHEEL_TORCH_LIMIT)
        self._jump_state_machine()

    def _jump_state_machine(self):
        """Advance jump_flag, the same thresholds as chassis_jump."""
        if self.jump_flag == 1 and all(t > 10 for t in self.jump_time):
            self.jump_flag = self.jump_flag2 = 2
            self.jump_time = [0, 0]
        elif self.jump_flag == 2 and all(t > 2 for t in self.jump_time):
            self.jump_flag = self.jump_flag2 = 3
            self.jump_time = [0, 0]
        elif self.jump_flag == 3 and all(t > 3 for t in self.jump_time):
            self.leg_set = self.last_leg_set = DEFAULT_LEG_LEN
            self.jump_flag = self.jump_flag2 = 0
            self.jump_time = [0, 0]
            for pid in self.leg_pid:
                pid.reset()

    # -- top level -----------------------------------------------------------
    def step(self, ctrl, target_v=None, target_yaw=None, target_L0=None,
             reset_pos=False, jump=False):
        """One 2 ms control tick, in the firmware's order."""
        if jump:
            self.jump_flag = self.jump_flag2 = 1
            self.jump_time = [0, 0]
        self.rc_update(v_set=target_v, turn_set=target_yaw, leg_set=target_L0,
                       reset_pos=reset_pos)
        self.feedback_update()
        self.t_calc()
        self.torque_calc(ctrl)
        return ctrl

    @property
    def target_L0(self):
        """Alias for sim.py / tests: the leg-length setpoint."""
        return self.leg_set
