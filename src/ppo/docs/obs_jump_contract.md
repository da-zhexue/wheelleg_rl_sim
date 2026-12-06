# 变更契约：观测与 `wheelleg_lqr` 对齐 + 三阶段跳跃状态机（Lead 维护）

> 用户 2026-12-06 要求：**不加地形扫描、不加离地高度**；**可以有"是否离地"**；
> 可获取观测量**全面与 `wheelleg_lqr` 固件对齐**；**跳跃动作参考固件的跳跃状态机**；**部署端同步修改**。
> 本文件是训练侧（`src/ppo`）与部署侧（`src/ctrl` + `wheelleg_rl` 固件）的共同契约。

## 1. 固件事实（`wheelleg_lqr/APP/chassis_task.c`、`BSP/algorithm/vmc.c`）

### 1.1 跳跃状态机 `chassis_jump()`（chassis_task.c:302-409）

三阶段，`jump_flag`（右腿）/`jump_flag2`（左腿）同步推进，**双腿都满足条件才切换**：

| 阶段 | 腿长设定 | 完成判据（滞后比较） | 连续计数 | 其它 |
| --- | --- | --- | --- | --- |
| 1 压缩 | `JUMP_1_LEG_LEN = 0.0730` | `L0 < JUMP_1_LEG_BOUNDER = 0.0750` | `>10` 周期（1 kHz → 10 ms） | `F0 = MG/cosθ + PID(L0→目标)` |
| 2 伸展 | `JUMP_2_LEG_LEN = 0.0770` | `L0 > JUMP_2_LEG_BOUNDER = 0.0820` | `>2` 周期 | 同上 |
| 3 恢复 | `JUMP_3_LEG_LEN = 0.0740` | `L0 < JUMP_3_LEG_BOUNDER = 0.0760` | `>3` 周期 | 额外 `theta_set=0; x_filter=0; x_set=0`；完成后 `leg_set=last_leg_set=DEFAULT_LEG_LEN` |
| 0 空闲 | `chassis.ctrl.leg_set` | — | — | `F0 = PID(L0→leg_set) + MG/cosθ` |

其它相关常量（chassis_task.h）：`DEFAULT_LEG_LEN=0.0704`、`LEG_LEN_MIN=0.062`、
`LEG_LEN_MAX=0.120`、`JOINT_TORCH_LIMIT_JUMP=6.0 N·m`、`JOINT_TORCH_LIMIT_DEFAULT=0.8 N·m`；
RT 按下 → 两个 `jump_flag` 置 1（chassis_task.c:226-230）。

> 注意：固件三个跳跃目标（0.0730/0.0770/0.0740）都在默认腿长 0.0704 **之上**，且判据
> (`L0 < 0.0750`) 在起跳瞬间就已成立 —— 它是"以 VMC F0 加载 + 8 mm 腿长脉冲"的实机实现，
> **不是几何下蹲**。本工程按实测机构范围（0.059–0.207 m）把它重标定为**真几何三阶段脉冲**，
> 结构（3 阶段 / 双阈值 / 双腿同步 / 连续计数 / 第三阶段清零 / 跳时放宽力矩限幅）照搬。

### 1.2 离地检测 `ground_detection()`（vmc.c:85-108）

```c
FN = F0*cos(theta) + Tp*sin(theta)/L0
   + 0.6*(g - dd_L0*cos(theta) + 2*d_L0*d_theta*sin(theta)
          + L0*dd_theta*sin(theta) + L0*d_theta^2*cos(theta));
aver_fn = 4 点滑动平均(FN);
离地 = (aver_fn < 3.0 N);
```

`left_flag` / `right_flag`（chassis_ctrl_t）即"是否离地"。仿真侧用轮-地接触力
`FN < 3 N` 复刻同一语义（物理上等价的法向力阈值）。

### 1.3 固件可获取量（观测来源）

IMU：`pitch/roll`（`ins.Roll`，符号见 `IMU_PITCH_SIGN`）、三轴 gyro、`MotionAccel_b/n`；
关节：4 髋编码器（角度）+ VMC 反解 `L0/theta/d_L0/d_theta`；轮：VESC `erpm`；
`aver_v`（轮速+腿运动学合成、Kalman 滤波）→ `v_filter`，积分得 `x_filter`；`total_yaw`；
`theta_err`（两腿夹角）；`left_flag/right_flag`。
→ 训练观测里的 39 维**全部**来自这些量（`leg_angle/leg_length/...` 由 `model.py` 的同款 FK
从髋角算出），没有地形/离地高度一类不可测信号。

## 2. 观测契约（训练与部署必须逐位一致）

**`OBS_DIM = 42`** = 原 39 维（不动）+ 新增 3 维**追加在末尾**（保证前 39 维顺序不变）：

| 维 | 名称 | 缩放 | 含义 / 固件来源 |
| --- | --- | --- | --- |
| 0:39 | 原 39 维 | 见 `wheelleg_ctrl.OBS_LAYOUT` | 不变 |
| **39** | `jump_phase` | `phase / 3.0` | 跳跃状态机相位：0=空闲、1/3=压缩、2/3=伸展、1=恢复 |
| **40** | `airborne_left` | 1.0 | 左腿离地（`ground_detection` / 仿真 `FN<3 N`） |
| **41** | `airborne_right` | 1.0 | 右腿离地 |

**`leg_length` 命令（`command[2]`）在跳跃期间由状态机改写**为当前阶段的参考腿长，所以
`track_leg_length` 奖励自动跟踪状态机轨迹，不需要新奖励项。

## 3. 跳跃状态机（训练侧 `tasks/jump.py`，部署侧 `src/ctrl/wheelleg_ctrl.py` 同一逻辑）

相对当前指令腿长 `L0_cmd` 定义脉冲（默认值，均可用 `JumpCfg` 覆盖）：

| 阶段 | 目标 | 完成判据 | 连续计数 | 超时（安全，固件没有） |
| --- | --- | --- | --- | --- |
| `COMPRESS` | `L0_cmd - 0.010` | `L0_mean < L0_cmd - 0.006` | `>= 0.010 s` | `0.15 s` → 直接进 `EXTEND` |
| `EXTEND` | `L0_cmd + 0.022` | `L0_mean > L0_cmd + 0.016` | `>= 0.002 s` | `0.15 s` → 直接进 `RECOVER` |
| `RECOVER` | `L0_cmd + 0.002` | `L0_mean < L0_cmd + 0.006` | `>= 0.003 s` | `0.30 s` → 回 `IDLE` |
| `IDLE` | `L0_cmd` | — | — | 冷却 `0.4 s` 后才能再次触发 |

- `L0_mean` = 两腿平均（固件是双腿分别判定并要求同时满足；本节用平均 + 双腿容差 3 mm 近似，
  理由写进实现注释）。
- 触发：仿真训练时每个 episode 以 `jump_prob`（默认 0.25）在随机时刻请求一次；
  play 时由手柄 RT / 命令行 `--jump` 触发。
- 跳跃期间**不改变动作限幅**（仿真的 hip 力矩上限本来就是 17 N·m 峰值；
  固件在跳跃时把关节力矩限幅 0.8→6 N·m，部署侧仍按固件执行）。
- 训练侧的 `jump_prob` 采样用环境 RNG，保证可复现。

## 4. 要删除的东西（因为固件测不到）

| 删除项 | 原用途 | 替代 |
| --- | --- | --- |
| `height_scan`（121 维射线） | 地形前瞻 | **无**（盲走，靠本体感觉；README 里写明这是能力上限） |
| `base_height`（离地高度） | 机身净空 | **无** |
| `low_base_relative` 终止 | 机身压到底 | `chassis_contact`（底盘触地 >2 N）+ `fallen`（pitch/roll） |
| `stance_height_error` 奖励 | 落地后回弹到指令高度 | `track_leg_length`（已在跟踪状态机参考） |
| `terrain_scan` / `base_height` 传感器 | — | `wheel_contact`（保留，用于"是否离地"） |

`terrain_traversed` 用 `env_origins` + 位移（不依赖传感器）→ 保留；
`out_of_terrain_bounds` 同理 → 保留。

## 5. 部署端（`src/ctrl` + `wheelleg_rl` 固件）

1. `protocol.py`：`usb_vcp_state_t` 的 `status`（u16）新增两位
   `STATUS_LEFT_AIRBORNE = 1 << 7`、`STATUS_RIGHT_AIRBORNE = 1 << 8`，**payload 长度不变**
   （向后兼容：固件不发这两位时 host 读到 0 = 未离地）。
2. `wheelleg_rl`：在 `chassis.c` 的每周期计算里调用 `ground_detection(&vmc_l, acc_z)` /
   `(&vmc_r, acc_z)`，把结果写进 `usb_vcp` 状态帧的 status 位（`Module/.../usb_vcp.c` 的
   `usb_vcp_state_t` 填充处）。
3. `src/ctrl/model.py` / `wheelleg_ctrl.py`：
   - `LEG_LENGTH_RANGE = (0.060, 0.100)`、默认 `0.070`、`HIP_SCALE = 0.55`、
     `kp_hip=120`、`kd_hip=0.4`（与训练动作项一致）；
   - `OBS_DIM = 42`，`OBS_LAYOUT` 追加 39:40 `jump_phase`、40:41 `airborne_left`、
     41:42 `airborne_right`；
   - 跳跃状态机（§3）替换 `joystick.JumpProfile` 的固定脉冲：手柄 RT 只负责"请求跳一次"，
     状态机在 `WheelLegController` 里按实测 `L0` 推进并把参考腿长写进 `Command.leg_length`。
4. `src/lqr/tests`、`src/ctrl/tests` 里引用旧腿长范围/旧 obs 维数的断言同步更新。
5. `src/ctrl/README.md` 的观测表（39→42）、跳跃说明（固定脉冲→三阶段状态机）更新。

## 6. 验证（本机可做）

- 训练侧：`python src/ppo/tools/verify_parkour.py` 必须 OK；新增观测维数一致性检查
  （`OBS_DIM`、`OBS_LAYOUT`、`env_cfg` 的项数三者相等）。
- 部署侧：`python -m pytest src/ctrl/tests -x -q`（无硬件也能跑，`link=` 是假传输）。
- 状态机：两侧各有一组纯函数单元测试（相位推进/超时/冷却/双腿容差）。
