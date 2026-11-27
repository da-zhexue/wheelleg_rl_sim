"""Traditional wheel-leg controller (VMC + LQR + leg-length PID).

Ported from the Webots controller in
    E:\\webots_ws\\wheel_leg\\controllers\\wheelleg_sim
to the MuJoCo model (urdf/MuJoCo/robot/robot.xml).

Reference control chain (kept here):
    1. VMC_1: joint angles -> virtual leg (L0, phi0), the reduced state of the
       equivalent 3-body model (wheel + leg + body);
    2. LQR: [leg angle, leg rate, x, dx, pitch, dpitch]
       -> [wheel torque, virtual hip torque];
    3. leg length PID: F0 = MG / cos(theta) + PID(target_L0 - L0);
    4. VMC_2: (F0, Tp) -> the two hip joint torques through the 4-bar Jacobian;
    5. wheel torque = LQR wheel output (plus the yaw PID differential).

Sign conventions of the MuJoCo model (sagittal plane: forward = +y, up = +z,
pitch axis = +x):
    * measured pitch  > 0  : nose up (body leaning backward);
    * leg angle = atan2(hip - wheel) measured from the vertical, forward > 0.

The planar model in lqr_design.m counts a forward lean as positive for both the
body pitch and the leg angle, and on this closed 4-bar leg the leg-angle channel
reacts with the opposite sign to the planar model, so the polarity of the
leg-angle and pitch channels (reference readme, polarity step) is folded into
the gain printed by lqr_design.m.
"""

import math

import mujoco
import numpy as np

# Plant matrices of the equivalent planar model (printed by lqr_design.m)
A_PLANT = np.array([
    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [-3.3538, 0.0, 0.0, 0.0, 2.5308, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    [-0.0013, 0.0, 0.0, 0.0, -32.6916, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    [-0.0858, 0.0, 0.0, 0.0, 678.9552, 0.0],
])
B_PLANT = np.array([
    [0.0, 0.0],
    [-0.9, 74.3],
    [0.0, 0.0],
    [80.6, 25.2],
    [0.0, 0.0],
    [-1407.8, -521.3],
])

# LQR gain for this model, printed by lqr_design.m ("K for the MuJoCo
# controller").  State order: [leg angle, leg rate, x error, v error, pitch,
# pitch rate], pitch measured nose-up; the polarity of the leg-angle and pitch
# channels (reference readme, polarity step) is already folded in.
K = np.array([
    [23.237897, 2.182420, -1.748255, -17.840234, 20.933037, 2.614164],
    [3.831220, 0.369642, -0.485697, -4.917659, -19.632040, -0.875007],
])

HIP_TORQUE_SIGN = 1.0
WHEEL_TORQUE_SIGN = -1.0

MASS = 3.27582
MG = 0.5 * MASS * 9.81

LEG_LENGTH_KP = 5000.0
LEG_LENGTH_KD = 100.0
TURN_KP = 2.0
TURN_KD = 0.4
PITCH_COMPENSATION = 0.0
MAX_HIP_TORQUE = 2.0
MAX_WHEEL_TORQUE = 0.8


def quat2mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


class PID:
    def __init__(self, kp, ki, kd, limit):
        self.kp, self.ki, self.kd, self.limit = kp, ki, kd, limit
        self.integral = 0.0
        self.last_err = None

    def __call__(self, err, dt):
        if self.last_err is None:
            self.last_err = err
        self.integral += err * dt
        out = self.kp * err + self.ki * self.integral + self.kd * (err - self.last_err) / dt
        self.last_err = err
        return float(np.clip(out, -self.limit, self.limit))


class Leg:
    """Diamond 4-bar leg of one side, in the sagittal plane of the body."""

    def __init__(self, model, data, names, frame):
        self.hipA = model.joint(names["hipA"]).id
        self.hipE = model.joint(names["hipE"]).id
        self.calA = model.joint(names["calfA"]).id
        self.calE = model.joint(names["calfE"]).id
        self.wheel = model.joint(names["wheel"]).id
        self.wheel_body = model.body(names["wheelBody"]).id
        self.actA = model.actuator(names["actA"]).id
        self.actE = model.actuator(names["actE"]).id
        self.actW = model.actuator(names["actW"]).id

        R0, base0 = frame
        lateral, up = R0[:, 0], R0[:, 1]
        fwd = -R0[:, 2]

        def planar(p):
            d = p - base0
            return np.array([d @ fwd, d @ up])

        self.A = planar(data.xanchor[self.hipA])
        self.E = planar(data.xanchor[self.hipE])
        B = planar(data.xanchor[self.calA])
        D = planar(data.xanchor[self.calE])
        self.C0 = planar(data.xpos[self.wheel_body])
        self.l1 = float(np.linalg.norm(B - self.A))
        self.l2 = float(np.linalg.norm(self.C0 - B))
        self.l4 = float(np.linalg.norm(D - self.E))
        self.l3 = float(np.linalg.norm(self.C0 - D))
        self.dir1 = (B - self.A) / self.l1
        self.dir4 = (D - self.E) / self.l4

        self.sA = float(np.sign(data.xaxis[self.hipA] @ lateral))
        self.sE = float(np.sign(data.xaxis[self.hipE] @ lateral))
        self.sW = float(np.sign(data.xaxis[self.wheel] @ lateral))
        self.phiA0 = math.atan2(float(B[1] - self.A[1]), float(B[0] - self.A[0]))
        self.phiE0 = math.atan2(float(D[1] - self.E[1]), float(D[0] - self.E[0]))
        self.hip_mid = 0.5 * (self.A + self.E)
        self.qadr = [int(model.jnt_qposadr[j]) for j in (self.hipA, self.hipE, self.wheel)]
        self.vadr = [int(model.jnt_dofadr[j]) for j in (self.hipA, self.hipE, self.wheel)]

    def links(self, q):
        return (self.phiA0 + self.sA * q[self.qadr[0]],
                self.phiE0 + self.sE * q[self.qadr[1]])

    def fk(self, phi1, phi4):
        B = self.A + self.l1 * np.array([math.cos(phi1), math.sin(phi1)])
        D = self.E + self.l4 * np.array([math.cos(phi4), math.sin(phi4)])
        d = D - B
        dist = float(np.linalg.norm(d))
        l2, l3 = self.l2, self.l3
        dist = min(max(dist, abs(l2 - l3) + 1e-6), l2 + l3 - 1e-6)
        ex = d / dist
        a = (l2 * l2 - l3 * l3 + dist * dist) / (2.0 * dist)
        h = math.sqrt(max(l2 * l2 - a * a, 0.0))
        base = B + a * ex
        n = np.array([-ex[1], ex[0]])
        cand1, cand2 = base + h * n, base - h * n
        C = cand1 if cand1[1] < cand2[1] else cand2
        L0 = float(np.linalg.norm(C - self.hip_mid))
        phi0 = math.atan2(float(C[1] - self.hip_mid[1]), float(C[0] - self.hip_mid[0]))
        return L0, phi0

    def jacobian(self, phi1, phi4, eps=1e-5):
        L0a, p0a = self.fk(phi1 + eps, phi4)
        L0b, p0b = self.fk(phi1 - eps, phi4)
        dL1, dp1 = (L0a - L0b) / (2 * eps), (p0a - p0b) / (2 * eps)
        L0a, p0a = self.fk(phi1, phi4 + eps)
        L0b, p0b = self.fk(phi1, phi4 - eps)
        dL4, dp4 = (L0a - L0b) / (2 * eps), (p0a - p0b) / (2 * eps)
        return np.array([[dL1, dp1], [dL4, dp4]])

    def state(self, q, qd):
        phi1, phi4 = self.links(q)
        L0, phi0 = self.fk(phi1, phi4)
        J = self.jacobian(phi1, phi4)
        dphi1 = self.sA * qd[self.vadr[0]]
        dphi4 = self.sE * qd[self.vadr[1]]
        dphi0 = float(J[0, 1] * dphi1 + J[1, 1] * dphi4)
        leg_angle = phi0 + math.pi / 2.0
        return L0, leg_angle, dphi0, J

    def torques(self, F0, Tp_leg, J):
        return (J[0, 0] * F0 + J[0, 1] * Tp_leg,
                J[1, 0] * F0 + J[1, 1] * Tp_leg)


class WheelLegController:
    def __init__(self, model, data, gain=None, leg_angle_scale=1.0):
        data.qpos[:] = model.qpos0
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        self.model, self.data = model, data

        base = model.body("base_link").id
        R0 = data.xmat[base].reshape(3, 3).copy()
        frame = (R0, data.xpos[base].copy())
        self.legs = [
            Leg(model, data, dict(hipA="thigh_joint_1", hipE="thigh_joint_2",
                                  calfA="calf_joint_1", calfE="calf_joint_2",
                                  wheel="wheel_joint_1", wheelBody="wheel_link_1",
                                  actA="hip_1", actE="hip_2", actW="wheel_1"), frame),
            Leg(model, data, dict(hipA="thigh_joint_4", hipE="thigh_joint_3",
                                  calfA="calf_joint_4", calfE="calf_joint_3",
                                  wheel="wheel_joint_2", wheelBody="wheel_link_2",
                                  actA="hip_4", actE="hip_3", actW="wheel_2"), frame),
        ]
        K_used = K if gain is None else np.asarray(gain, dtype=float)
        self.K = K_used.copy()
        self.K[:, 0:2] *= leg_angle_scale
        self.leg_pid = [PID(LEG_LENGTH_KP, 0.0, LEG_LENGTH_KD, 100.0) for _ in self.legs]
        self.turn_pid = PID(TURN_KP, 0.0, TURN_KD, 50.0)
        self.base = base
        self.dt = float(model.opt.timestep)
        lengths = [leg.fk(*leg.links(model.qpos0))[0] for leg in self.legs]
        self.target_L0 = float(np.mean(lengths))
        self.x_ref = 0.0

    def body_state(self, q, qd):
        R = quat2mat(q[3:7])
        fwd = -R[:, 2]
        pitch = math.atan2(float(fwd[2]), float(fwd[1]))
        yaw = math.atan2(float(fwd[0]), math.hypot(float(fwd[1]), float(fwd[2])))
        omega_world = R @ qd[3:6]
        return pitch, float(omega_world[0]), float(q[1]), float(qd[1]), yaw, float(omega_world[2])

    def step(self, ctrl, target_v=0.0, target_yaw=0.0, target_L0=None, reset_pos=False):
        q, qd = self.data.qpos, self.data.qvel
        pitch, pitch_rate, x, v, yaw, yaw_rate = self.body_state(q, qd)
        if reset_pos:
            self.x_ref = x
        target_L0 = self.target_L0 if target_L0 is None else target_L0
        self.x_ref += target_v * self.dt
        ctrl[:] = 0.0

        turn_err = target_yaw - yaw
        if turn_err > math.pi:
            turn_err -= 2 * math.pi
        elif turn_err < -math.pi:
            turn_err += 2 * math.pi
        turn_torque = self.turn_pid.kp * turn_err - self.turn_pid.kd * yaw_rate

        for i, leg in enumerate(self.legs):
            L0, leg_angle, dleg, J = leg.state(q, qd)
            theta = leg_angle + pitch
            dtheta = dleg + pitch_rate
            err = np.array([theta, dtheta, x - self.x_ref, v - target_v,
                            pitch - PITCH_COMPENSATION, pitch_rate])
            T_w, Tp = -self.K @ err

            F0 = MG / max(math.cos(theta), 0.3) + self.leg_pid[i](target_L0 - L0, self.dt)
            F0 = float(np.clip(F0, -100.0, 100.0))
            tauA, tauE = leg.torques(F0, HIP_TORQUE_SIGN * Tp, J)
            ctrl[leg.actA] = np.clip(leg.sA * tauA, -MAX_HIP_TORQUE, MAX_HIP_TORQUE)
            ctrl[leg.actE] = np.clip(leg.sE * tauE, -MAX_HIP_TORQUE, MAX_HIP_TORQUE)
            ctrl[leg.actW] = np.clip(WHEEL_TORQUE_SIGN * leg.sW * T_w - turn_torque,
                                     -MAX_WHEEL_TORQUE, MAX_WHEEL_TORQUE)
        return ctrl
