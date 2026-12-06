"""Symptom matcher: inject a suspected firmware defect and see what the model does.

When the robot misbehaves with the hip control enabled but is fine with the hips
mechanically locked, the fastest way to find out which sign/mapping is wrong is to
reproduce the defect on the model and compare the *symptom*.

Usage:
    python src/lqr/diagnose.py                 # run every case, 3 s each
    python src/lqr/diagnose.py --case all --seconds 5
    python src/lqr/diagnose.py --case none      # baseline

Cases (each is one concrete defect in wheelleg_lqr, see the report):
    none         the ported controller as controller.py runs it (polarity-corrected)
    f0-invert    leg force F0 pushes the wrong way  (a crossed hip torque channel)
    tp-invert    virtual hip torque Tp has the wrong sign  (hip motor direction)
    hip-row      LQR_K's hip row *as written on the robot* (all six positive).  This
                 model cannot stand on that sign, while the machine can -- i.e. it
                 shows a simulator-side divergence, NOT a firmware bug.  Do not
                 "fix" chassis_task.c from this line.
    right-cross  only the right leg's torque_set[0]/[1] go to the wrong motors
                 (chassis_task.c sends torque_set[0] to the motor that owns phi4)
    leg-pid-kd   chassis_task.c's leg PID kd = 10 per tick (~0.02 N*s/m)

Column meanings:
    z      body height [m]           L0      virtual leg length [m]
    ripple peak-to-peak L0 over the second half [mm]
    |p|max worst body pitch [deg]    tau     final joint torques of leg 0 / leg 1

Rule of thumb for comparing with the robot:
    * one leg collapses while the other holds                        -> right-cross
    * legs drive to full extension (~0.16 m) and the body drops      -> hip-row
    * both legs sink to ~0.055 and the body sits on the ground       -> f0-invert
    * violent flapping, pitch > 30 deg, joints on the 2 N*m limit    -> tp-invert
"""

import argparse
import math
from pathlib import Path

import mujoco
import numpy as np

import controller as C

SCENE = str(Path(__file__).with_name("scene.xml"))
GOOD_GAIN = C.sim_gain(C.LQR_K).copy()
BASE_TORQUE_CALC = C.WheelLegController.torque_calc


def make_torque_calc(f0_sign=1.0, tp_sign=1.0, swap=()):
    def torque_calc(self, ctrl):
        limit = (C.JOINT_TORCH_LIMIT_JUMP if self.jump_flag
                 else C.JOINT_TORCH_LIMIT_DEFAULT)
        for i, leg in enumerate(self.legs):
            self._f0(i, leg)
            leg.Tp = self.T_p[i]
            leg.F0 *= f0_sign
            leg.Tp *= tp_sign
            leg.torque_map()
            tau = leg.torque.copy()
            if i in swap:
                tau = tau[::-1].copy()
            ctrl[leg.act_a] = leg.s_a * C._limit_max(tau[0], limit)
            ctrl[leg.act_e] = leg.s_e * C._limit_max(tau[1], limit)
            ctrl[leg.act_w] = C._limit_max(
                C.WHEEL_TORQUE_SIGN * leg.s_w * self.T_w[i], C.WHEEL_TORCH_LIMIT)
        self._jump_state_machine()
    return torque_calc


def run_case(case, seconds):
    C.LQR_K_SIM = GOOD_GAIN.copy()
    C.WheelLegController.torque_calc = BASE_TORQUE_CALC
    leg_cfg = dict(C.LEG_PID_CONFIG)

    if case == "none":
        pass
    elif case == "f0-invert":
        C.WheelLegController.torque_calc = make_torque_calc(f0_sign=-1.0)
    elif case == "tp-invert":
        C.WheelLegController.torque_calc = make_torque_calc(tp_sign=-1.0)
    elif case == "right-cross":
        C.WheelLegController.torque_calc = make_torque_calc(swap=(1,))
    elif case == "hip-row":
        C.LQR_K_SIM[1, 0:2] *= -1.0
    elif case == "leg-pid-kd":
        pass                       # already the firmware's value
    else:
        raise SystemExit(f"unknown case {case!r}")

    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    ctrl = C.WheelLegController(model, data)
    u = np.zeros(model.nu)
    lengths, pmax = [], 0.0
    for _ in range(int(seconds / ctrl.dt)):
        ctrl.step(u, target_v=0.0, target_yaw=0.0, target_L0=ctrl.leg_set)
        data.ctrl[:] = u
        mujoco.mj_step(model, data)
        lengths.append(ctrl.legs[0].L0)
        pmax = max(pmax, abs(ctrl.body_state(data.qpos, data.qvel)[0]))
    half = np.array(lengths[len(lengths) // 2:])
    ripple = 1e3 * (half.max() - half.min())
    tq = [(round(float(leg.torque[0]), 2), round(float(leg.torque[1]), 2))
          for leg in ctrl.legs]
    return dict(z=float(data.qpos[2]),
                L0=[round(leg.L0, 4) for leg in ctrl.legs],
                ripple=ripple, pmax=math.degrees(pmax), tau=tq)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="all",
                    choices=["all", "none", "f0-invert", "tp-invert",
                             "right-cross", "hip-row", "leg-pid-kd"])
    ap.add_argument("--seconds", type=float, default=3.0)
    args = ap.parse_args(argv)

    cases = (["none", "f0-invert", "tp-invert", "right-cross", "hip-row"]
             if args.case == "all" else [args.case])
    print(f"{'case':<12} {'z':>7} {'L0':>18} {'ripple':>8} {'|p|max':>8}   tau(leg0/leg1)")
    for case in cases:
        r = run_case(case, args.seconds)
        print(f"{case:<12} {r['z']:7.4f} {str(r['L0']):>18} "
              f"{r['ripple']:7.1f}mm {r['pmax']:7.1f}d   {r['tau']}")
    C.WheelLegController.torque_calc = BASE_TORQUE_CALC
    C.LQR_K_SIM = GOOD_GAIN.copy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
