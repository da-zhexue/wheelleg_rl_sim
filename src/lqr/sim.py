"""Run the LQR wheel-leg controller on the MuJoCo model.

Usage:  python src/lqr/sim.py

Keys (viewer window):
    W / S      target speed +-0.1 m/s
    A / D      target yaw  +-0.2 rad
    Q / E      target leg length -/+ 5 mm
    R          reset the robot and the references
"""

import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from controller import WheelLegController

SCENE = Path(__file__).with_name("scene.xml")
PRINT_PERIOD = 0.5


def main():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    ctrl = WheelLegController(model, data)

    target = dict(v=0.0, yaw=0.0, L0=ctrl.target_L0)
    u = np.zeros(model.nu)

    def key_callback(code):
        if code == 87:      # W
            target["v"] = min(target["v"] + 0.1, 0.6)
        elif code == 83:    # S
            target["v"] = max(target["v"] - 0.1, -0.6)
        elif code == 65:    # A
            target["yaw"] += 0.2
        elif code == 68:    # D
            target["yaw"] -= 0.2
        elif code == 81:    # Q
            target["L0"] = max(target["L0"] - 0.005, 0.050)
        elif code == 69:    # E
            target["L0"] = min(target["L0"] + 0.005, 0.072)
        elif code == 82:    # R
            data.qpos[:] = model.qpos0
            data.qvel[:] = 0.0
            data.ctrl[:] = 0.0
            ctrl.x_ref = 0.0
            target.update(v=0.0, yaw=0.0, L0=ctrl.target_L0)

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        viewer.cam.distance = 0.9
        viewer.cam.lookat[:] = [0.0, 0.0, 0.06]
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -12

        next_tick = time.perf_counter()
        next_print = time.perf_counter() + PRINT_PERIOD
        while viewer.is_running():
            step_start = time.perf_counter()
            ctrl.step(u, target_v=target["v"], target_yaw=target["yaw"],
                      target_L0=target["L0"])
            data.ctrl[:] = u
            mujoco.mj_step(model, data)
            viewer.sync()

            if time.perf_counter() >= next_print:
                pitch, pitch_rate, x, v, yaw, yaw_rate = ctrl.body_state(data.qpos, data.qvel)
                legs = [leg.state(data.qpos, data.qvel) for leg in ctrl.legs]
                print(f"t={data.time:6.2f}  pitch={math.degrees(pitch):+6.2f}deg  "
                      f"x={x:+.3f}m  v={v:+.2f}m/s  yaw={math.degrees(yaw):+6.1f}deg  "
                      f"L0=[{legs[0][0]:.4f}, {legs[1][0]:.4f}]  "
                      f"|tau|max={np.abs(u).max():.2f}  target v={target['v']:+.1f} "
                      f"L0={target['L0']:.3f}", flush=True)
                next_print += PRINT_PERIOD

            next_tick += model.opt.timestep
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()


if __name__ == "__main__":
    main()
