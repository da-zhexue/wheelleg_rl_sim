# Wheel-leg PPO on mjlab（`src/ppo`）

参考 `E:\PY\robotics\mjlab_ws\go2`（mjlab + rsl_rl 的 PPO 工程骨架）把本仓库的轮腿机器人
（`urdf/MuJoCo/robot/robot.xml`）接进 mjlab 强化学习。

- 观测：直接复刻 `src/lqr` 传统控制器闭环用到的量（LQR 的腿倾角/角速度、x/v、pitch/pitch 角速度，
  腿长 PID 的 L0/ḋL0），再加 **roll** 与 **Δroll**（横滚角速度，对应参考控制器的横滚 PID 微分项）。
- 动作：4 个髋关节位置 PD + 2 个轮毂力矩，共 6 维（和 `src/lqr` 的力矩/PD 结构一致）。
- 指令：机体系 `[前进速度 vx, 偏航角速度 wz, 虚拟腿长 L0]`，训练时按回合重采样并带"站立"概率
  （与 SuperMimic 的 velocity 指令设置同构：机体系速度指令 + 随机 standing）；play 时用脚本化的
  演示指令序列，Viser 里还有摇杆滑块可以实时改指令。

## 目录

```
src/ppo/
  pyproject.toml                # 包 wheelleg-ppo，注册 mjlab.tasks 入口点
  wheelleg_ppo/
    assets/wheelleg.xml         # include 机器人的 MJCF + 6 个 motor 执行器
    tasks/
      __init__.py               # 注册 Mjlab-WheelLeg（train / play）
      env_cfg.py                # ManagerBasedRlEnvCfg（观测/动作/指令/奖励/终止/DR）
      rl_cfg.py                 # PPO（rsl_rl）超参
      robot.py                  # EntityCfg（初始位姿 = 站立设计位姿）
      kinematics.py             # 菱形四杆正解（torch，常量由 MJCF 量出）
      state.py                  # 观测/奖励共用的状态量
      observations.py           # 观测项（LQR/PID 量 + roll/Δroll）
      actions.py                # 自定义动作项
      commands.py               # 自定义指令项（含 play 演示序列与 GUI）
      rewards.py                # 奖励项
      terminations.py           # 终止项
      events.py                 # reset / push
    scripts/
      play.py                   # 播放（可覆盖演示指令）
      train.py                  # 训练入口（转发 mjlab）
```

## 安装（在有 GPU 的机器上）

```bash
# 1) mjlab 环境（按其官方方式，uv 工程里已经锁好 CUDA 版本）
cd <mjlab_ws> && uv sync

# 2) 把本任务装进同一个环境（editable，注册 mjlab.tasks entry point）
uv pip install -e <repo>/src/ppo

# 3) 确认任务已注册
uv run list-envs        # 应出现 Mjlab-WheelLeg
```

> 本机没有 GPU，也没有安装 `mjlab` / `mujoco-warp`，所以这里**只提交代码、不训练、不跑环境**。
> 所有数值（权重、DR 范围、PPO 超参）都是按 GO2 / cartpole 参考工程缩放出来的起点，需要上机后再调。

## 训练

```bash
uv run python -m wheelleg_ppo.scripts.train Mjlab-WheelLeg \
    --agent.max-iterations 3000 --log-root logs/wheelleg_ppo
# 或直接用 mjlab 的入口
uv run python -m mjlab.scripts.train Mjlab-WheelLeg --agent.max-iterations 3000
```

日志写到 `logs/wheelleg_ppo/<experiment>/<run>/`，checkpoint 形如 `model_<it>.pt`。

## 播放 / 演示

```bash
# 没有 checkpoint 时先看环境（zero 策略＝不控制，机器人会倒）
uv run python -m wheelleg_ppo.scripts.play --agent zero

# 训练好的策略
uv run python -m wheelleg_ppo.scripts.play --agent trained \
    --checkpoint-file logs/wheelleg_ppo/<run>/model_<it>.pt

# 固定指令演示（前进 0.4 m/s、不转、腿长取默认）
uv run python -m wheelleg_ppo.scripts.play --agent trained \
    --checkpoint-file ... --vx 0.4 --wz 0.0

# 兼容 mjlab 原生入口
uv run python -m mjlab.scripts.play Mjlab-WheelLeg --agent zero --num-envs 1
```

play 的演示指令序列（`env_cfg.PLAY_SEQUENCE`，每段 3–4 s，循环）：

| 段 | vx (m/s) | wz (rad/s) | L0 (m) |
| --- | --- | --- | --- |
| 站立 | 0 | 0 | 0.0584 |
| 前进 | 0.35 | 0 | 0.0584 |
| 停 | 0 | 0 | 0.0584 |
| 左转 | 0 | +0.6 | 0.0584 |
| 右转 | 0 | -0.6 | 0.0584 |
| 后退 | -0.25 | 0 | 0.0584 |
| 蹲 | 0 | 0 | 0.0544 |
| 站高 | 0 | 0 | 0.0634 |

这就是参考 SuperMimic 的做法：**机体系速度指令**（`[vx, wz]`）+ 保持若干秒，再加"站立"段；
轮腿多一个腿长通道。Viser 查看器里勾选 `Command → Enable joystick` 可以随时接管。

## 观测（35 维）

| 观测项 | 维数 | 含义 | 对应传统控制 |
| --- | --- | --- | --- |
| `leg_angle` | 2 | 世界系虚拟腿倾角（左/右） | LQR 状态 `theta` |
| `leg_angle_rate` | 2 | 腿倾角速度 | LQR 状态 `dtheta` |
| `leg_length` | 2 | `L0 - L0_nominal`（m） | 腿长 PID 反馈 |
| `leg_length_rate` | 2 | `dL0`（m/s） | 腿长 PID 微分项 |
| `pitch` / `pitch_rate` | 1 + 1 | 机体俯仰角/角速度 | LQR 状态 |
| `roll` | 1 | 机体横滚角 | 横滚 PID 反馈 |
| `roll_delta` | 1 | 横滚角速度（**Δroll**） | 横滚 PID 微分项 |
| `yaw_rate` | 1 | 偏航角速度 | 转向 PID 反馈 |
| `base_lin_vel` | 3 | 机体系（前进/侧向/竖直）速度 | LQR 的 `v` |
| `joint_pos` | 4 | 4 髋相对默认位（轮转角无界，不喂） | PD 目标跟踪 |
| `joint_vel` | 6 | 关节速度 | PD 微分项 |
| `actions` | 6 | 上一步动作 | — |
| `command` | 3 | `[2*vx, 1.5*wz, 100*(L0-L0_nom)]` | 指令 |

放缩系数写在 `env_cfg.py` 的 `ObservationTermCfg(scale=...)` 里；训练时对以上项加均匀噪声，
critic 组不加噪声且能看到未缩放的腿长（特权信息）。

## 动作（6 维，`[-1, 1]`）

- 髋：`target = default + 0.45 * a`，`tau = kp(target - q) - kd * dq`，`kp=40, kd=2`
- 轮：`tau = 0.8 * a`（N·m，XML 里 `ctrlrange` 再限幅 ±0.8）

## 奖励 / 终止 / DR

| 项 | 权重 | 说明 |
| --- | --- | --- |
| `track_forward_velocity` | 2.0 | `exp(-(vx-vx*)^2/0.35^2)`（含 vy/vz 罚） |
| `track_yaw_rate` | 1.0 | `exp(-(wz-wz*)^2/0.5^2)`（含 wx/wy 罚） |
| `track_leg_length` | 1.5 | `exp(-(L0-L0*)^2/0.006^2)` |
| `upright` | 1.0 | `exp(-(pitch^2+roll^2)/0.12^2)` |
| `roll_l2` | -1.0 | 横滚惩罚 |
| `keep_legs_symmetric` | -0.5 | 左右腿长/腿角不一致惩罚（防劈叉） |
| `action_rate_l2` / `joint_torques_l2` / `joint_vel_l2` | 小负 | 平滑、能耗 |
| `leg_length_rate_l2` / `leg_angle_rate_l2` | 负 | 腿长/腿角变化平滑 |
| `alive` | 0.5 | 存活 |

终止：超时、`|pitch|` 或 `|roll|` > 60°、base 高度 < 0.03 m、NaN。
DR（`dr_scale` 缩放，play 时关闭）：每 2–5 s 随机推速度；reset 时随机 xy/偏航、关节零位。
物理：`timestep=0.002`、`decimation=5`（100 Hz 控制）、`implicitfast`、椭圆锥。

## 与参考工程（go2）的差异

1. 指令是 `[vx, wz, L0]`（go2 是 `[vx, vy, wz]`），因为轮腿的侧向不可控但腿长可控；
2. 观测量按本机器人 LQR/PID 的结构组织（go2 用 47 维关节/imu 本体感觉）；
3. 动作项、reset（世界系偏航）、`base_lin_vel`（机体系 x=lateral, y=up, z=back 重排为 前进/侧向/竖直）
   都是为本 MJCF 写的；
4. 机器人模型与 `src/lqr` 共用同一份 MJCF，腿的正解常量也来自同一次标定（`kinematics.py`）。
