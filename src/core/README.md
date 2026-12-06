# src/core —— 手柄 + 强化学习：仿真与真机

`src/ctrl` 是库（协议 / 状态估计 / 策略 / 串口 / 手柄 / 真机→仿真映射），`src/core` 只负责
把它们接起来。两个入口共用同一套手柄语义，所以**仿真里调好的手感直接上车**：

| 按键 | 作用 |
| --- | --- |
| 左摇杆 上/下 | 前进 / 后退 `vx`（满量程由 `--vx-max` 给，默认 0.35 m/s） |
| 左摇杆 左/右 | 左转 / 右转 `wz`（默认 ±0.6 rad/s） |
| 右摇杆 上/下 | 站高 / 蹲低 腿长（量程按 checkpoint 档位自动对齐：legacy +7/−1.2 mm，current +30/−10 mm） |
| A | 启动（`enable()`） |
| B | 停机（`enable=0` → 零力矩） |
| RT | 跳跃（只发请求；三阶段轨迹由 `ctrl` 状态机推进，见 `src/ctrl/README.md` 的 4.2） |
| Ctrl-C | 退出（退出前必定停机） |

---

## 1. 仿真：`python -m core.sim`

在 MuJoCo 里跑训练好的策略，用手柄遥控。用**训练用的同一份 MJCF**，观测直接调
`ctrl.wheelleg_ctrl.build_observation()`，动作与 `tasks/actions.py` 同语义
（`q_target = hip_scale·a[:4]`、`tau_wheel = a[4:]`、髋 PD `kp/kd`、限幅 ±17 / ±3 N·m）。
**动作尺度/PD 增益/观测维数/腿长范围都从 checkpoint 自动识别**：`model_2997.pt`（39 维）走
legacy（0.35、40/0.3、39 维观测），新训练的 42 维策略走 current（0.55、120/0.4、42 维观测）。

```bash
cd <repo>/src            # 或者 PYTHONPATH=<repo>/src
python -m core.sim                              # 开窗口（有显示时）+ 手柄：插上手柄后按 A
python -m core.sim --headless --duration 10     # 无窗口跑 10 s，打印指标
python -m core.sim --script                     # 不用手柄，跑脚本化指令序列（站立→蹲→蹬→前进→转弯→后退）
python -m core.sim --deployment-obs             # 观测里的机体速度只喂 v_forward（与真机信息量一致）
python -m core.sim --no-realtime --headless     # 尽快跑（时间相关的功能会失真：跳跃脉冲/掉线超时）
```

要点：

- **髋 PD 跑 1 kHz、策略跑 100 Hz**（`SimConfig.pd_hz`）。训练里是 100 Hz 算一次 PD，但
  `kd < 2·J/dt` 这台机器人的髋 armature 只有 1e-4，100 Hz 的显式阻尼在 CPU 版 MuJoCo 上会
  自激；1 kHz 既稳定、又正好是真机固件的结构（策略发目标、底层 1 kHz 追目标）。
- 物理步长 2 ms × 5 = 100 Hz，求解器设置照抄训练（`implicitfast` / `elliptic` / `impratio=10`）。
- 主循环 100 Hz；摔倒自动复位并计数（`--no-realtime` 时不按实时节拍跑，跳跃脉冲会拖长）。
- 指标每秒打印一次：`base_z / v_forward / pitch / roll / |tau| / FALLEN`。

## 2. 真机：`python -m core.teleop_real`

```bash
python -m core.teleop_real --port COM3                        # 纯真机遥控
python -m core.teleop_real --port COM3 --mirror               # 同时开窗口镜像真机姿态
python -m core.teleop_real --port /dev/ttyACM0 --vx-max 0.25 --wz-max 0.5 --deadzone 0.15
python -m core.teleop_real --port COM3 --no-calibrate --no-jump --duration 30
```

启动流程（与 `src/ctrl/README.md` 第 2 节一致）：

1. 架机/吊装，让机器人处于**训练零位姿态**（虚拟腿长 `L0 ≈ 0.0584 m`、两腿竖直）；
2. `--port` 打开串口 + 加载 checkpoint（默认 `model_2997.pt`），随后**自动发零位标定**
   （`calibrate()`，连发 3 帧；固件只在未 arm 时受理）；
3. 插 Xbox 手柄（未检测到会一直重试，插上自动接上）；
4. 按 **A** 启动（`enable=1`）；B 随时停机；RT 跳跃；Ctrl-C 退出必定 `disable()`。

安全链：上位机 `cmd_timeout=0.2 s` 没收到状态帧 → 自动改发 `enable=0`；固件 200 ms 没收到
控制帧 → 髋阻尼 + 轮卸力；手柄掉线 0.5 s → 自动 `disable()`。

### `--mirror` 的原理

`ctrl.real_to_sim.RealToSim` 是一个**解耦**的纯映射类：只吃纯数据（`RealSample`），不读串口、
不导入协议层、也不导入 mujoco；它把真机的髋角/轮速/IMU/速度估计映射成 MuJoCo 的
`qpos(17)/qvel(16)`：

- 4 个被动小腿由 `ctrl.model.joint_state` 的四杆闭合解重建（与 MJCF 的 `<connect>` 一致）；
- 根部姿态 `R = Rz(yaw)·Ry(roll)·Rx(pitch)·R0`（`R0` = 静止的 90° 绕 x）；
- 航位推算：`v_world = Rz(yaw)·[v_lateral, v_forward]`；
- 高度由腿长估计：`base_z = mean(L0·cos(leg_angle)) + R_wheel − hip_offset_z`（设计姿态 ≈
  0.0504 m，忽略 roll，所以镜像轮可能小幅穿/离地几毫米）。

`src/core/teleop_real.py` 只做两件事：把 `RobotState` 包成 `RealSample` 喂给它，再把
`qpos/qvel` 写进 `MjData` 后 `mj_forward` + `viewer.sync()`。镜像窗口只是旁路显示，
关掉窗口不影响控制。

---

## 3. 自检

```bash
python -m pytest src/core/tests -q        # 19 项：模型/动作映射/观测/物理/策略闭环/镜像/循环
python -m pytest src/ctrl/tests -q        # 206 项：协议/运动学/策略/控制器/手柄/真机→仿真映射
```

`src/core/tests/test_sim.py` 里带 checkpoint 的用例在没有模型文件时会自动 skip。

## 4. 常见问题

| 现象 | 处理 |
| --- | --- |
| `python -m core.sim` 报 `No module named 'core'` | 在 `<repo>/src` 下运行，或设 `PYTHONPATH=<repo>/src` |
| 打开窗口失败，自动退回 headless | 无显示/驱动环境（SSH、CI）；要用窗口就在本机跑 |
| 一直提示“未检测到手柄” | 手柄没连/驱动缺失/被占用；先 `python -m ctrl` 核对读数 |
| 仿真里机器人一启动就摔 | 检查 `SimConfig.pd_hz`（默认 1000）；`--headless --script` 应打印 `摔倒 0 次` |
| 真机 A 键没反应 | 固件 `CHASSIS_ARM_FROM_HOST=0` 时要先按 PS2 的 ○；看 `status & ARMED` |
| `--mirror` 窗口里轮子不转 | 真机没有轮子编码器（`dq_wheel` 只有速度），镜像只积姿态不积轮角 |
