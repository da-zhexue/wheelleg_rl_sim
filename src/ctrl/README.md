# 轮腿强化学习运控：上位机 ↔ STM32 USB VCP 通信与部署说明

本目录（`src/ctrl`）是**上位机**部分的实现：一个类 `WheelLegController`，由上层（遥控/规划/调试脚本）调用，
负责把 PPO 策略跑成 100 Hz 的电机目标流，并和下位机固件（`wheelleg_rl`）通过 USB 虚拟串口交换 200 Hz 状态 / 100 Hz 指令。

```
        上位机 (PC / NUC, src/ctrl)                         下位机 (STM32H723, wheelleg_rl)
┌──────────────────────────────────────┐            ┌────────────────────────────────────────┐
│ WheelLegController.step()  @100 Hz   │  0x0302    │ USB_VCP 中断：拼包/CRC/解析 -> 结构体     │
│  状态帧 -> 42 维观测 -> PPO -> 6 维动作│ ────────► │ chassis_task @1 kHz：髋 PD + 轮力矩      │
│  动作 -> 髋目标(4) + 轮力矩(2)         │            │   + ground_detection()（离地 bit7/8）    │
│  RX 线程：解 0x0301 状态帧             │ ◄──────── │ chassis_upload_task @200 Hz：状态帧      │
└──────────────────────────────────────┘  0x0301    └────────────────────────────────────────┘
```

---

## 1. 快速上手

> 上层应用（手柄遥控仿真 / 手柄遥控真机 + MuJoCo 镜像窗口）在 ``src/core``，
> 见 `src/core/README.md`；本文件只讲 ``src/ctrl`` 这个库本身。

```python
import sys; sys.path.insert(0, "<repo>/src")
from ctrl import WheelLegController

with WheelLegController("COM3") as robot:   # Linux: "/dev/ttyACM0"；波特率对 VCP 无意义
    robot.stand()                            # vx=0, wz=0, 站姿腿长 0.070 m
    robot.calibrate()                        # 请求零位标定（连发 3 帧）
    robot.enable()
    robot.run(duration=10.0)                 # 100 Hz 闭环，退出时必定下发 enable=0

# 或者由上层自己驱动 100 Hz 循环：
robot = WheelLegController("COM3").open()
robot.calibrate(); robot.enable()
robot.set_command(vx=0.30, wz=0.0, leg_length=0.070)
robot.request_jump()                         # 请求跳一次；三阶段轨迹由状态机推进
while True:
    step = robot.step()                      # 每 10 ms 一次
    if not step.sent:                        # "stale_state" / "disabled" / "no_state"
        print(step.reason)
```

- 依赖：`numpy`、`torch`（只用来读 `.pt`）、`pyserial`（只在 `open()` 里 `import`，测试用 `link=` 注入就不需要）、`pygame`（只在手柄模块 `open()` 里 `import`，注入 `backend=` 就不需要）。一次性安装：`pip install -r src/ctrl/requirements.txt`。
- 硬件不在场也能跑：`WheelLegController(link=FakeLink())`，`FakeLink` 只需 `read(n) -> bytes` 和 `write(bytes)`；手柄同理，`XboxJoystick(backend=FakePad())`。
- `pyserial` 缺失时 `open()` 抛 `RuntimeError`，提示 `pip install pyserial`；`pygame` 缺失时同理。

### 1.1 Xbox 手柄遥控

```python
import sys; sys.path.insert(0, "<repo>/src")
from ctrl import WheelLegController, JoystickTeleop

with WheelLegController("COM3") as robot:
    with JoystickTeleop(robot) as teleop:     # 没检测到手柄会一直重试（0.5 s 一次，插上自动接上）
        teleop.run()                          # A 启动 / B 停机 / RT 跳 / Ctrl-C 退出

# 只想看手柄读数、不动机器人（第一次核对轴号用这个）：
from ctrl import XboxJoystick
with XboxJoystick() as pad:
    pad.watch()
```

命令行也一样（在 `<repo>/src` 下运行，或 `PYTHONPATH=<repo>/src`）：

```bash
python -m ctrl                      # 只读手柄：打印设备信息 + 实时读数（核对轴号/方向）
python -m ctrl --describe           # 打印一次手柄信息就退出（没手柄会重试 3 次后报错）
python -m ctrl --port COM3          # 遥控：A 启动 / B 停机 / RT 跳跃 / Ctrl-C 退出
python -m ctrl --port /dev/ttyACM0 --vx-max 0.25 --wz-max 0.5 --deadzone 0.15
python -m ctrl --port COM3 --no-jump --checkpoint <path/to/model_xxxx.pt>
python -m ctrl --port COM3 --profile auto          # auto（默认）/ legacy / current，见 4.2
```

| 输入 | 作用 |
| --- | --- |
| 左摇杆 上/下 | 前进 / 后退速度 `vx`（满量程 ±0.35 m/s，训练范围 ±0.5） |
| 左摇杆 左/右 | 左转 / 右转 `wz`（满量程 ±0.6 rad/s；`wz > 0` 约定为左转，所以右推取负） |
| 右摇杆 上/下 | 站高 / 蹲低腿长（上 +30 mm、下 −10 mm，正好卡在训练命令范围 0.060–0.100 m 两端） |
| A | 启动：`enable()` |
| B | 停机：`disable()`（立刻 `enable=0` → 零力矩） |
| RT | 请求跳一次（三阶段状态机，见下） |

- 默认轴号/键号是 **Xbox + SDL2 原始序**：`LX=0, LY=1, LT=2, RX=3, RY=4, RT=5`，`A=0, B=1, X=2, Y=3`。不同驱动可能不同，`pad.describe()` / `pad.watch()` 看一眼实际读数，再用 `AxisMap`/`ButtonMap` 改一行。
- 手感参数在 `PadConfig`：死区（默认 0.12）、`vx_max`/`wz_max`、`leg_up`/`leg_down`、`expo` 曲线、方向取反、重试间隔（`retry_interval`，默认 0.5 s）与重试上限（`max_retries=None` = 无限重试）。
- **RT 跳跃**只负责“请求跳一次”，轨迹由 `WheelLegController` 里的三阶段状态机
  （`JumpStateMachine`，与训练侧 `tasks/jump.py` 同一套参数）按**实测 `L0`** 推进：
  `COMPRESS` 目标 `L0_cmd − 10 mm` → `EXTEND` 目标 `L0_cmd + 22 mm` → `RECOVER` 目标
  `L0_cmd + 2 mm`，每相位有超时兜底（0.15/0.15/0.30 s），跳完冷却 0.4 s。
  状态机把参考腿长写进 `Command.leg_length`（所以 `track_leg_length` 自动跟踪），
  相位进 `obs[39]`。结构照搬固件 `wheelleg_lqr` 的 `chassis_jump()`，但腿长已按本机构
  （0.059–0.207 m）重标定成真几何脉冲，不再是 73→77 mm 的 VMC 力脉冲。
  `JoystickTeleop(jump=None)` / `--no-jump` 只是关掉 RT→请求这条绑定。
- 安全：手柄掉线超过 0.5 s（`pad_timeout`）自动 `disable()`；B 键随时停机；退出（含 Ctrl-C）一定 `disable()`。

---

## 2. 上车流程（建议严格按顺序）

1. **架机/吊装**：让机器人悬空、四条腿自然下垂到**训练零位姿态**（仿真 `qpos0`：虚拟腿长
   `L0 ≈ 0.0584 m`、两腿基本竖直）。标定就是把这个姿态记成 `q_hip = 0`，标错姿态 =
   策略的“动作 0”对应错姿态，后面所有目标整体偏掉。
2. **核对关节与轮子方向**（见第 6 节清单，约 1 分钟，必须做）。
3. `robot.stand(); robot.calibrate()`：固件把当前 4 个髋角写进 `hip_zero[]`，`status` 置
   `CALIBRATED`；**未标定时固件拒绝出力**（只发零力矩）。注意 `CALIBRATE` 位是**边沿触发**
   且只在总开关**关闭**时才受理，所以要在按 A（或 ○）**之前**标定；`calibrate()` 会连发 3 帧，
   期间 `enable=0` 的心跳帧照常发（固件本来也只在这条链路上收标定请求）。
4. **开总开关**——固件有两种来源（`wheelleg_rl/APP/chassis.h` 的 `CHASSIS_ARM_FROM_HOST`）：
   - 默认 **1**：上位机 `enable` + 已标定 + 控制帧新鲜就等效于总开关打开，所以只接
     Xbox 手柄也能起车（**A 键**就是那个 enable）；B 键 / 拔 USB / 上位机崩溃都会
     立刻掉使能（断电 + 关电机）。
   - 改成 **0**：必须先按 PS2 的 **○**（RED），固件才上电并使能 4 个 RS02（约 1.4 s，
     期间不出力），上位机 `enable` 只在这之后生效；**×**（BLUE）随时停机。
     `JoystickTeleop` 在“已要求使能但固件未 arm”时会打一条一次性提示。
5. `robot.enable()`（手柄：按 **A**），再 `robot.set_command(...)` / `robot.run()` / `teleop.run()`。异常或掉线时：
   - 上位机超过 `cmd_timeout = 0.2 s` 没收到状态帧 → 自动改发 `enable=0`；
   - 固件超过 200 ms 没收到控制帧 → 髋关节切阻尼（`-1.0 N·m·s/rad × dq`）、轮子卸力，
     `status` 置 `CMD_TIMEOUT`；
   - 按 **B**（或 PS2 的 **×**）、断开 USB、拔手柄（0.5 s）都不会让机器人“保持最后一帧力矩”。

---

## 3. 通信协议（与 `Module/NUC/nuc.c` 的帧格式一致）

固件契约以 `wheelleg_rl/Module/USB_VCP/usb_vcp.h` 为准，上位机侧是 `src/ctrl/protocol.py`。

```
[0]      0xA5                       帧头
[1..2]   data_length   u16 小端     payload 长度（不含 7 字节帧头 + 2 字节 CRC16）
[3]      seq           u8           发送方自增（低位）
[4]      CRC8                       对 [0..3] 求 CRC8，初值 0xFF（表见 BSP/algorithm/crc.c）
[5..6]   cmd_id        u16 小端
[7..]    payload
[7+len..] CRC16        u16 小端     对 [0..7+len-1] 求 CRC16，初值 0xFFFF
帧头 7 字节 + 帧尾 2 字节，一帧总长 = 9 + data_length
```

> 关于 `usb_vcp.h` 的 `USB_VCP_FRAME_HEADER_LEN`：早期版本写成 9（那是**帧总开销**
> = 7 字节帧头 + 2 字节 CRC16，不是帧头长度），固件解析器已按 7/9 修正。
> 线上实际长度：控制帧 `0x0302` = 40 + 9 = **49 字节**，状态帧 `0x0301` = 128 + 9 = **137 字节**；
> 两端已按 1/13/17/49/64/137 的读块长度双向验证过字段偏移。

USB 包最多 64 字节，所以 128 字节的状态帧会被拆成多个包：两端都用“增量拼包 + 校验失败丢 1 字节重新同步”的解析器。

| cmd_id | 方向 | payload | 周期 |
| --- | --- | --- | --- |
| `0x0301` | MCU → 上位机 | `usb_vcp_state_t`，128 字节 | 200 Hz |
| `0x0302` | 上位机 → MCU | `usb_vcp_cmd_t`，40 字节 | 100 Hz |

### 3.1 状态帧 `usb_vcp_state_t`（128 B）

| 偏移 | 字段 | 类型 | 含义 |
| --- | --- | --- | --- |
| 0 | `tick_ms` | u32 | 固件上电毫秒 |
| 4 | `seq` | u32 | 状态帧序号（模块自增） |
| 8 | `cmd_seq` | u32 | 最近一次收到的控制帧序号（回环，可算延迟/丢包） |
| 12 | `status` | u16 | 见 3.3 |
| 14 | `error` | u16 | 电机错误位：bit0..3 = 髋（PPO 序），bit4..5 = 轮（预留） |
| 16 | `q_hip[4]` | f32×4 | 髋关节角 rad（PPO 序） |
| 32 | `dq_hip[4]` | f32×4 | 髋角速度 rad/s |
| 48 | `dq_wheel[2]` | f32×2 | sim 轮关节速度 rad/s（`WHEEL_DIR={-1,-1}`：idx0←VESC 0x19 右轮、前进为正；idx1←VESC 0x1A 左轮、**后退为正**） |
| 56 | `tau_hip[4]` | f32×4 | 实际下发的髋力矩 N·m |
| 72 | `tau_wheel[2]` | f32×2 | 实际下发的轮力矩 N·m |
| 80 | `pitch` / `roll` | f32×2 | rad，pitch 抬头为正、roll 向右倾为正 |
| 88 | `pitch_rate` / `roll_rate` / `yaw_rate` | f32×3 | rad/s，yaw 左转为正 |
| 100 | `acc_b[3]` | f32×3 | IMU 机体系加速度（`ins.MotionAccel_b` 原值，轴序未在真机核实） |
| 112 | `v_body[2]` | f32×2 | 估计的机体系速度 [前, 侧] m/s（`observe_task` 卡尔曼滤波；目前无侧向传感器，`v_body[1]` 恒为 0） |
| 120 | `kp_hip` / `kd_hip` | f32×2 | 固件当前实际使用的 PD 增益（回显） |

### 3.2 控制帧 `usb_vcp_cmd_t`（40 B）

| 偏移 | 字段 | 类型 | 含义 |
| --- | --- | --- | --- |
| 0 | `seq` | u32 | 上位机自增序号 |
| 4 | `enable` | u8 | 1 = 使能（跑策略）；0 = 零力矩（髋阻尼只在固件自己的 200 ms 超时保护里加） |
| 5 | `mode` | u8 | 预留，0 |
| 6 | `flags` | u16 | bit0 = `CALIBRATE`：把当前髋角标成零位 |
| 8 | `q_hip[4]` | f32×4 | 髋关节**目标角** rad（PPO 序，相对标定零位） |
| 24 | `tau_wheel[2]` | f32×2 | 轮关节**力矩目标** N·m（sim joint effort 语义） |
| 32 | `kp_hip` / `kd_hip` | f32×2 | 髋 PD 增益（0 = 用固件默认 40 / 0.3） |

髋关节的执行方式是 **MCU 侧 PD**（与仿真 `actions.py` 一致）：
`tau = kp*(q_target - q) - kd*dq`，限幅 ±17 N·m；轮端直接力矩，限幅 ±3 N·m。
因此 `q_hip`/`tau_wheel` 是“位置 + 力矩”混合指令，不是纯力矩。

### 3.3 `status` 位

| 位 | 宏 | 含义 |
| --- | --- | --- |
| 0 | `USB_READY` | USB 已枚举配置 |
| 1 | `RX_ALIVE` | 200 ms 内收到过控制帧 |
| 2 | `ENABLED` | 固件正在按策略出力（髋 PD + 轮力矩已下发） |
| 3 | `CALIBRATED` | 髋零位已标定 |
| 4 | `CMD_TIMEOUT` | 控制帧超时，已进阻尼保护 |
| 5 | `PS2_START` | PS2 的 ○ 处于按下态（跟 `CHASSIS_ARM_FROM_HOST` 无关，只反映这颗键） |
| 6 | `ARMED` | 总开关已打开（PS2 ○，或 `ARM_FROM_HOST=1` 时的上位机 enable + 已标定 + 帧新鲜） |
| 7 | `LEFT_AIRBORNE` | **物理左腿**离地（固件 `ground_detection(&vmc_l, MotionAccel_n[2])`，支持力 < 3 N） |
| 8 | `RIGHT_AIRBORNE` | **物理右腿**离地（`ground_detection(&vmc_r, ...)`） |

> bit7/8 不改变 payload 长度（128 B 不变，向后兼容：老固件不发这两位，上位机读到 0 = 未离地）。
> 注意命名：线上这两位是**物理**左右腿，而仿真把物理右腿叫 `LEGS[0]`/“L”，所以
> `build_observation()` 填 `obs[40]`（仿真 “L”）时取的是 bit8、`obs[41]` 取 bit7
> （见 `test_controller.py::test_airborne_bits_reach_the_observation_in_sim_leg_order`）。

---

## 4. 观测（42 维）与动作（6 维）语义

策略的 checkpoint 输入是 **42 维**：前 **39 维**是原布局（`observations.py` 的 docstring 写 35，是因为它把
`joint_vel` 记成 6 维，而实际训练用的是 `mdp.joint_vel_rel`，即模型**全部 10 个关节**
（4 髋 + 4 被动小腿 + 2 轮），总数 35 + 4 = 39），新增的 3 维**追加在末尾**，
前 39 维的顺序与缩放完全不变（契约：`src/ppo/docs/obs_jump_contract.md` §2）。

| idx | 项 | 维 | 缩放 | 取值 |
| --- | --- | --- | --- | --- |
| 0:2 | `leg_angle` | 2 | ×2.0 | 机体系腿摆角 + pitch（= LQR 的 `theta`） |
| 2:4 | `leg_angle_rate` | 2 | ×0.2 | 腿摆角速度（**不加** pitch rate） |
| 4:6 | `leg_length` | 2 | ×100 | `L0 - 0.058434746` |
| 6:8 | `leg_length_rate` | 2 | ×2.0 | `dL0` |
| 8 | `pitch` | 1 | ×2.0 | rad，抬头为正 |
| 9 | `pitch_rate` | 1 | ×0.2 | rad/s |
| 10 | `roll` | 1 | ×2.0 | rad，右倾为正 |
| 11 | `roll_delta` | 1 | ×0.2 | 横滚角速度 |
| 12 | `yaw_rate` | 1 | ×0.5 | rad/s，左转为正 |
| 13:16 | `base_lin_vel` | 3 | ×1.0 | 机体系 `[前, 侧, 上]` = `[v_body[0], v_body[1], 0]` |
| 16:20 | `joint_pos` | 4 | ×2.0 | 4 个髋角（相对标定零位） |
| 20:30 | `joint_vel` | 10 | ×0.1 | MJCF 关节序，见下 |
| 30:36 | `actions` | 6 | ×1.0 | 上一拍的原始动作（裁剪到 ±1） |
| 36:39 | `command` | 3 | ×1.0 | `[2*vx, 1.5*wz, 100*(L0_cmd - 0.058434746)]`（跳跃期间 `L0_cmd` 是状态机参考） |
| **39** | `jump_phase` | 1 | ×1/3 | 跳跃相位：0 空闲 / 1/3 压缩 / 2/3 伸展 / 1 恢复 |
| **40** | `airborne_left` | 1 | ×1.0 | 仿真 “L”腿离地（= 物理右腿，对应 `status` bit8） |
| **41** | `airborne_right` | 1 | ×1.0 | 仿真 “R”腿离地（= 物理左腿，对应 `status` bit7） |

`joint_vel` 的 10 维顺序（**模型自己的关节序，不要重排**）：
`thigh_joint_1, calf_joint_1, wheel_joint_1, thigh_joint_2, calf_joint_2, thigh_joint_3, calf_joint_3,
wheel_joint_2, thigh_joint_4, calf_joint_4`。
其中 4 个被动小腿（`calf_joint_*`）真机没有编码器，由两条髋角通过四杆闭链解析重建（`src/ctrl/model.py`，
与 MuJoCo 闭链解对齐到 1e-7 rad）。

动作 6 维 = `[hip_1, hip_2, hip_4, hip_3, wheel_1, wheel_2]`（原始动作，裁剪到 ±1），映射方式：

```
髋：q_target[i] = 0.0 + 0.55 * a[i]        (i = 0..3)   # 训练 default_joint_pos = 0
轮：tau[i]     = 1.0  * a[4+i]            (i = 0..1)
髋 PD：kp = 120 N·m/rad, kd = 0.4 N·m·s/rad（随控制帧下发，与 env_cfg 一致；固件默认 40/0.3 只在帧里传 0 时兜底）
```

`command` 范围（训练分布）：`vx ∈ [-0.5, 0.5] m/s`、`wz ∈ [-0.8, 0.8] rad/s`、
`L0 ∈ [0.060, 0.100] m`，`set_command()` 里会自动裁剪；默认站姿 `L0 = 0.070 m`
（`DEFAULT_LEG_LENGTH`）。`NOMINAL_LEG_LENGTH = 0.058434746` **只是观测偏移**（资产零位姿态），
不是站姿，也不是命令基准。

跳跃期间的 `command`：状态机把 `L0_cmd` 换成当前相位的参考腿长（压缩 `−10 mm`、伸展 `+22 mm`、
恢复 `+2 mm`，都相对**请求时**的指令腿长），所以 `track_leg_length` 奖励自动跟踪脉冲，不需要新奖励项。
参考腿长允许超出 `[0.060, 0.100]` 命令范围（训练侧同样如此），但**用户设定**始终被裁剪。

### 4.1 两个容易踩的约定

1. **“per-rad”而不是“per-second”**：训练代码 `kinematics.leg_state()` 的有限差分是按
   `2*eps` 归一的，所以它输出的 `dL0` / `dleg_angle` 实际等于 `(d/dt) / |dq|`（每弧度，不是每秒）。
   策略就是在这种量上训出来的，`leg_length_rate` / `leg_angle_rate` **必须照抄**这个口径，
   不要“修正”；而 `joint_vel` 来自物理引擎的真值，必须是真 rad/s（两者别混）。
2. **仿真左右标签 ≠ 实机左右**：`urdf/MuJoCo/robot/joint_directions.md` 用 `mjData.xaxis` 实测
   给出“前进 = +Y、上 = +Z ⇒ 右侧 = +X”，`thigh_link_1/2`、`wheel_link_1` 在 +X 侧，
   所以 `hip_1/hip_2/wheel_1` 是**实机右腿/右轮**，而 `kinematics.py` 里把它们叫作 "L"。
   本目录的代码完全工作在**仿真坐标系**（`[hip_1, hip_2, hip_4, hip_3, wheel_1, wheel_2]`），
   实机左右映射只发生在固件 `APP/chassis.c` 里：PPO 序 → 电机 `{0x03, 0x01, 0x02, 0x04}`、
   轮 `{0x19, 0x1A}`，`HIP_Q_DIR = {+1, +1, -1, -1}`、`WHEEL_DIR = {-1, -1}`。
   同理 `dq_wheel[0]` 正 = 右轮前进、`dq_wheel[1]` 正 = 左轮后退（MJCF 两轮轴互为镜像），
   `tau_wheel[1] > 0` 是**左轮后退**力矩——这是策略学到并依赖的符号，两边都不要“归一化”。
   上位机侧**不需要**任何翻符号：`protocol.py` / `wheelleg_ctrl.py` 直接用状态帧里的两个值。

---

### 4.2 两种 checkpoint 都能部署（自动识别 + 各自配置）

观测从 39 维扩到 42 维以后，**已经跑通的真机策略 `model_2997.pt`（39 维）仍然可以部署**：
加载 checkpoint 时按 `actor_state_dict["mlp.0.weight"].shape[1]` 的观测维数自动选档，
`WheelLegController.profile` / `diagnostics()["profile"]` / `--profile` 都能看到或强制它。

| 项 | `legacy`（39 维，`model_2997.pt`） | `current`（42 维，新训练） |
| --- | --- | --- |
| 观测 | 39 维（只有 0:39，不拼 `jump_phase`/`airborne`） | 42 维（+`jump_phase`、两个离地标志） |
| `hip_scale` | 0.35 | 0.55 |
| 髋 PD `kp` / `kd` | 40 / 0.3 | 120 / 0.4 |
| 腿长命令范围 | `0.057234746 .. 0.065434746 m` | `0.060 .. 0.100 m` |
| 默认/站姿腿长 | `0.058434746 m`（资产零位） | `0.070 m` |
| 跳跃 | **关闭**：`request_jump()` 恒返回 `False`（旧策略没见过跳跃指令，不发 OOD 指令） | 启用三阶段状态机 |
| 右手柄腿长量程 | 自动缩到 −1.2 / +7 mm | −10 / +30 mm |

- 这些数值就是两次训练各自 `env.yaml` 里的真实值，**不能混用**：拿 current 的 0.55/120 去跑 legacy
  策略等于给它 1.6 倍的动作幅值；反过来则蹬不动。
- `profile="auto"`（默认）自动识别；`--profile legacy|current` 可强制，**与 checkpoint 不匹配会直接报错**
  （不会悄悄降级）。未知观测维数同样报错，并提示用 `src/ppo/tools/expand_checkpoint.py` 补齐。
- `JoystickTeleop.open()` 会把右摇杆的腿长量程对齐到当前档位（否则 legacy 档中位就被夹到上沿、
  半个行程失效）；`src/core` 的仿真适配器没有 `profile`，保持默认量程。

---

## 5. 固件侧对照（`wheelleg_rl`）

| 文件 | 职责 |
| --- | --- |
| `Module/USB_VCP/usb_vcp.{h,c}` | 协议层：USB 中断里拼包/CRC/解析到结构体；任务侧取快照、组状态帧发送；`CDC_Is_TxReady()` 忙时丢帧不覆盖缓冲 |
| `USB_DEVICE/App/usbd_cdc_if.c` | `CDC_Receive_HS()` 把 OUT 包转给 `USB_VCP_RxCallback()`（USER CODE 段，CubeMX 重新生成不会丢） |
| `APP/chassis.{h,c}` | 1 kHz `chassis_task`（6 电机反馈 + IMU + 髋 PD + 轮力矩，PS2 总开关/超时保护）、200 Hz `chassis_upload_task`、零位标定、每周期 `ground_detection()` 离地检测（`status` bit7/8） |
| `APP/task_init.c` | 两个任务：`chassisTask`（AboveNormal，4 KB 栈）、`chassisUploadTask`（BelowNormal，2 KB 栈）；`Observe_Task` 原样保留 |
| `APP/module_init.c` | 新增 `usb_vcp_init()`；`vofa_usb` 不再占用 CDC（这条链路归上位机） |

关键数值：`HIP_KP_DEFAULT=40`、`HIP_KD_DEFAULT=0.3`（**只在控制帧里传 0 时兜底**；上位机
`WheelLegController` 默认显式下发训练增益 120 / 0.4）、髋限幅 ±17 N·m、轮限幅 ±3 N·m、
控制帧超时 200 ms、`VESC_TORQUE_COE=5.0 A/(N·m)`。VMC 仍在跑，为 `observe_task` 的前进速度估计和
离地检测服务。

> **离地检测的已知限制**：`ground_detection()` 的公式是
> `FN = F0·cosθ + Tp·sinθ/L0 + 0.6·(纵向加速度项)`，而 `wheelleg_rl` 没有 VMC 力控环
> （不调用 `VMC_calc_2()`），所以 `F0`/`Tp` 恒为 0，`FN` 只剩 0.6×加速度那一项——
> 阈值 3 N 的语义与 `wheelleg_lqr` 不一致。`status` bit7/8 已按契约接好，但**上车前必须实测标定**。
> 更稳的做法是补一个力估计器：用本周期实际下发的髋力矩 `tau_hip[0..3]` 经 VMC 雅可比
> （`VMC_calc_2()` 的 `j11/j12/j21/j22`，2×2 求逆）反投影出 `F0`/`Tp`，再代回
> `ground_detection()` 算 `FN`——这样才是“支持力 < 3 N”的原始语义（见
> `docs/obs_jump_contract.md` §5.2）。

---

## 6. 上车必须核对的清单

| # | 项 | 方法 | 判据 | 不对怎么办 |
| --- | --- | --- | --- | --- |
| 1 | 髋方向 `HIP_Q_DIR[4]` | 离地，小 kp（≈5）或手推：把 PPO 0 号关节（rs02 **0x03**）往车头方向掰 | `state.q_hip[0]` 增大 | 把 `HIP_Q_DIR[0]` 取反；1/2/3 号（0x01/0x02/0x04）逐个核对 |
| 2 | 轮速度方向 | 手把右轮（0x19）往前滚 | `dq_wheel[0] > 0`；左轮（0x1A）前滚 `dq_wheel[1] > 0` | 改 `WHEEL_DIR[2]` 对应项 |
| 3 | 轮力矩方向 | 离地，`tau_wheel[0]=+0.2` / `tau_wheel[1]=+0.2` | 右轮向前 / 左轮向后（sim 语义） | 同上 |
| 4 | 零位标定 | 动作 0 姿态悬空，`robot.calibrate()` | `q_hip≈0`，`status & CALIBRATED` | 重新摆姿态再标定；标定会清总开关，需重新按 ○ |
| 5 | IMU 符号 | 抬头 / 右倾 / 左转 | `pitch>0` / `roll>0` / `yaw_rate>0` | 改固件 `IMU_PITCH_SIGN`（俯仰）、必要时改 `chassis_feedback_update()` 的 roll/yaw 符号 |
| 6 | `acc_b` 轴序 | 手动倾斜/抬起 | 上报顺序确为 [前, 侧, 上] | 目前只上传、不参与控制；确认后改注释或改固件 |
| 7 | 安全链路 | 运行中拔 USB / 关上位机 | 200 ms 内髋阻尼、轮卸力、`status & CMD_TIMEOUT` | 检查 `CHASSIS_CMD_TIMEOUT_MS` 与 `cmd_timeout` |

> 清单里 1–3 项是“改一个常数/改一个符号”的事，但**没核对完不要上电跑策略**：
> 方向反了是正反馈，第一次上电就会把腿甩开。

---

## 7. 故障排查

| 现象 | 可能原因 | 处理 |
| --- | --- | --- |
| `step().reason == "no_state"` | USB 未枚举、固件未跑 `MX_USB_DEVICE_Init()`、端口选错 | 看 `status`/`diagnostics()`；Linux 用 `/dev/ttyACM*` |
| 一直 `"stale_state"` | 固件卡在 1 kHz 环里（例如启动时 `osDelay(1000)`）、USB 发送一直忙 | 等启动序列结束；看 `tx_drops` |
| `diagnostics()["crc_errors"]` 增长 | 波特率无关，多半是 USB 线材/供电/flash 干扰 | 换线；重跑 |
| 策略不动 / 一直 `"disabled"` | 没 `enable()`（手柄 A），或固件未 arm，或未标定 | 看 `status & (ENABLED\|ARMED\|CALIBRATED)`；`ARMED=0` 且 `PS2_START=0` → 按 PS2 ○ 或把 `CHASSIS_ARM_FROM_HOST` 改 1 |
| 髋一使能就抽/抖 | `HIP_Q_DIR` 符号错、零位标错、kd 太大 | 回清单 1/4；`kd_hip` 先给 0.3 |
| 轮子往反方向跑 | `WHEEL_DIR` 或左右映射 | 回清单 2/3 |
| 装错模型 | 用了 `best.pt`（该导出已损坏：4 个髋输出恒饱和到 −1） | 用 `model_2997.pt`（默认） |
| 一直提示“未检测到手柄” | 手柄没连/驱动缺失（Windows 需 XInput）、`index` 不对、被别的程序占用 | `pad.watch()` 看有没有读数；换 USB 口；`pip install pygame`；多手柄时指定 `index=` |
| 手柄读到了但摇杆方向反 | 轴号/符号与默认映射不符 | `pad.describe()` 看轴号 → 改 `AxisMap`；方向用 `PadConfig(invert_left_x=True, ...)` |
| RT 没反应 | 扳机被识别成轴还是按键不一致（松手可能是 −1 或 0）；或 `--no-jump` 关掉了绑定；或去抖窗口/状态机正在跳或被冷却拒绝 | `pad.describe()` 里看按 RT 时哪个轴/键在变；`diagnostics()["jump_phase"]` / `["jump_cooldown"]` |
| 跳跃相位卡住不动 | 实测 `L0` 没进当前相位的判定带（腿被卡住、编码器/零位不对） | 每个相位有 0.15/0.15/0.30 s 超时兜底，不会永远卡住；同时查 `L0`（obs[4:6]）是否合理 |
| 离地标志恒为 1（或恒为 0） | `wheelleg_rl` 的 VMC 没有力控环，`ground_detection()` 只剩加速度项，阈值 3 N 的语义与 LQR 版不同 | 见第 5 节“离地检测的已知限制”，需要上车标定或补 `F0/Tp` 估计 |

---

## 8. 文件

| 文件 | 内容 |
| --- | --- |
| `protocol.py` | 帧编解码（CRC8/CRC16 表与 `crc.c` 一致）、`RobotState` / `RobotCommand`、增量解析器 |
| `model.py` | 部署用四杆正解 + 被动小腿重建（与训练 `kinematics.py` 逐位一致） |
| `policy.py` | checkpoint 加载与确定性推理（obs 归一化 + ELU MLP + ±1 裁剪）；接受 39/42 维两种布局，其余报错 |
| `wheelleg_ctrl.py` | `WheelLegController`：串口/RX 线程、42 维观测组装、100 Hz 控制、三阶段跳跃状态机（`JumpStateMachine`）、`DeploymentProfile`（legacy/current 自动识别）、安全超时、诊断 |
| `joystick.py` | `XboxJoystick`（pygame 读 Xbox 手柄，未检测到反复重试）+ `JoystickTeleop`（A 启动 / B 停机 / RT 请求跳跃 / 摇杆速度与腿长）+ `python -m ctrl` 的 CLI |
| `__main__.py` | `python -m ctrl` 入口（等价于 `python -m ctrl.joystick`，但不触发 runpy 警告） |
| `requirements.txt` | 上位机依赖（`numpy`/`torch`/`pyserial`/`pygame`，后三个都可注入替身） |
| `tests/` | 协议回环与 CRC 独立实现、MuJoCo 交叉验证、假链路端到端、策略加载、手柄映射与遥控桥 |
