import time

import mujoco
import mujoco.viewer

XML_PATH = r"E:\Download\rl\wheelleg_rlsim\urdf\MuJoCo\robot\scene.xml"

model = mujoco.MjModel.from_xml_path(XML_PATH)
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.distance = 0.5
    while viewer.is_running():
        step_start = time.perf_counter()
        mujoco.mj_step(model, data)
        viewer.sync()
        remaining = model.opt.timestep - (time.perf_counter() - step_start)
        if remaining > 0:
            time.sleep(remaining)
