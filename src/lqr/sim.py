"""Run the firmware-ported wheel-leg controller on the MuJoCo model.

Usage:  python src/lqr/sim.py

The controller in ``controller.py`` is a 1:1 port of ``wheelleg_lqr`` (STM32), so
this script only feeds it setpoints and prints the same quantities the robot
streams over VOFA.

Keys (viewer window):
    W / S      v_set  +-0.05 m/s   (firmware stick range is +-0.256 m/s)
    A / D      turn_set +-0.2 rad
    Q / E      leg_set  -+ 5 mm
    Space      one jump (chassis_jump state machine)
    R          reset robot + all controller states
"""

import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from controller import (LEG_LEN_MAX, LEG_LEN_MIN, WheelLegController)

SCENE = Path(__file__).with_name("scene.xml")
PRINT_PERIOD = 0.5

V_STEP = 0.05
V_LIMIT = 0.25
YAW_STEP = 0.2
LEG_STEP = 0.005


def main():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    ctrl = WheelLegController(model, data)

    target = dict(v=0.0, yaw=0.0, L0=ctrl.leg_set, jump=False)
    u = np.zeros(model.nu)

    def reset():
        ctrl.reset()
        u[:] = 0.0
        target.update(v=0.0, yaw=0.0, L0=ctrl.leg_set, jump=False)

    def key_callback(code):
        if code == 87:      # W
            target["v"] = min(target["v"] + V_STEP, V_LIMIT)
        elif code == 83:    # S
            target["v"] = max(target["v"] - V_STEP, -V_LIMIT)
        elif code == 65:    # A
            target["yaw"] += YAW_STEP
        elif code == 68:    # D
            target["yaw"] -= YAW_STEP
        elif code == 81:    # Q
            target["L0"] = max(target["L0"] - LEG_STEP, LEG_LEN_MIN)
        elif code == 69:    # E
            target["L0"] = min(target["L0"] + LEG_STEP, LEG_LEN_MAX)
        elif code == 32:    # Space
            target["jump"] = True
        elif code == 82:    # R
            reset()

    reset()

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        viewer.cam.distance = 0.9
        viewer.cam.lookat[:] = [0.0, 0.0, 0.06]
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -12

        next_tick = time.perf_counter()
        next_print = time.perf_counter() + PRINT_PERIOD
        while viewer.is_running():
            ctrl.step(u, target_v=target["v"], target_yaw=target["yaw"],
                      target_L0=target["L0"], jump=target["jump"])
            target["jump"] = False
            data.ctrl[:] = u
            mujoco.mj_step(model, data)
            viewer.sync()

            if time.perf_counter() >= next_print:
                pitch, pitch_rate, x, v, yaw, _ = ctrl.body_state(
                    data.qpos, data.qvel)
                print(f"t={data.time:6.2f}  pitch={math.degrees(pitch):+6.2f}deg "
                      f"({math.degrees(pitch_rate):+5.1f}deg/s)  "
                      f"x={x:+.3f}m (set {ctrl.x_set:+.3f})  "
                      f"v={v:+.2f} (obs {ctrl.v_filter:+.2f})  "
                      f"yaw={math.degrees(yaw):+6.1f}deg  "
                      f"L0=[{ctrl.legs[0].L0:.4f},{ctrl.legs[1].L0:.4f}] "
                      f"(set {ctrl.leg_set:.4f})  "
                      f"|tau|max={np.abs(u).max():.2f}  "
                      f"v_set={ctrl.v_set:+.2f} jump={ctrl.jump_flag}",
                      flush=True)
                next_print += PRINT_PERIOD

            next_tick += model.opt.timestep
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()


if __name__ == "__main__":
    main()
