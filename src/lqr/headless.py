"""Run the ported controller without a viewer (CI / quick regressions).

Usage:
    python src/lqr/headless.py                       # 5 s standing
    python src/lqr/headless.py 8 --v-set 0.15        # 8 s at 0.15 m/s
    python src/lqr/headless.py 4 --turn 0.5 --jump   # yaw command + one jump
    python src/lqr/headless.py 5 --firmware-turn     # turn_T forced to 0

Prints the same quantities ``sim.py`` streams and exits non-zero if the robot
falls (|pitch| > 30 deg) so it can be used as a smoke test.
"""

import argparse
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import controller as C  # noqa: E402

SCENE = Path(__file__).with_name("scene.xml")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seconds", nargs="?", type=float, default=5.0)
    ap.add_argument("--v-set", type=float, default=0.0, help="v_set [m/s]")
    ap.add_argument("--turn", type=float, default=0.0, help="turn_set [rad]")
    ap.add_argument("--leg-set", type=float, default=None, help="leg_set [m]")
    ap.add_argument("--jump", action="store_true", help="trigger one jump at 0.5 s")
    ap.add_argument("--firmware-turn", action="store_true",
                    help="reproduce the firmware, where turn_T is commented out")
    args = ap.parse_args(argv)

    if args.firmware_turn:
        C.TURN_PID_ENABLED = False

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    ctrl = C.WheelLegController(model, data)
    u = np.zeros(model.nu)
    if args.leg_set is not None:
        ctrl.leg_set = min(max(args.leg_set, C.LEG_LEN_MIN), C.LEG_LEN_MAX)

    print(f"tick {ctrl.dt * 1e3:.0f} ms, leg_set {ctrl.leg_set:.4f} m "
          f"(standing {ctrl.stationary_leg_len:.4f} m), LQR_K_SIM:")
    print(np.array2string(C.LQR_K_SIM, precision=4, suppress_small=True))

    n = int(args.seconds / ctrl.dt)
    jump_at = int(0.5 / ctrl.dt)
    peak_pitch = 0.0
    for k in range(n):
        ctrl.step(u, target_v=args.v_set, target_yaw=args.turn,
                  target_L0=args.leg_set, jump=(args.jump and k == jump_at))
        data.ctrl[:] = u
        mujoco.mj_step(model, data)
        pitch = ctrl.body_state(data.qpos, data.qvel)[0]
        peak_pitch = max(peak_pitch, abs(pitch))
        if k % max(int(0.25 / ctrl.dt), 1) == 0:
            print(f"t={data.time:5.2f} pitch={math.degrees(pitch):+6.2f}deg "
                  f"x={ctrl.body_state(data.qpos, data.qvel)[2]:+.4f} "
                  f"v={ctrl.body_state(data.qpos, data.qvel)[3]:+.3f} "
                  f"v_obs={ctrl.v_filter:+.3f} x_set={ctrl.x_set:+.3f} "
                  f"L0=[{ctrl.legs[0].L0:.4f},{ctrl.legs[1].L0:.4f}] "
                  f"z={data.qpos[2]:.4f} |tau|={np.abs(u).max():.2f} "
                  f"jump={ctrl.jump_flag}")

    pitch, _, x, v, yaw, _ = ctrl.body_state(data.qpos, data.qvel)
    print(f"final: z={data.qpos[2]:.4f} m  pitch={math.degrees(pitch):+.2f} deg  "
          f"|pitch|max={math.degrees(peak_pitch):.2f} deg  "
          f"x={x:+.3f} m  v={v:+.3f} m/s  yaw={math.degrees(yaw):+.1f} deg")
    if math.degrees(peak_pitch) > 30.0:
        print("FAIL: robot fell", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
