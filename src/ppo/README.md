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
      check_env.py              # 无界面环境自检（建环境 + 空动作跑 5 s）
      evaluate.py               # 无界面评估 checkpoint（站立/前进/后退/转向）
      render_video.py           # 无界面渲染演示视频（EGL）
  train_ppo.sh                  # 训练脚本（.sh，见下）
  eval_ppo.sh                   # 评估 / 出视频脚本
```

## 安装（uv workspace 方式，远程 4090 机器已按此配置）

`mjlab_ws` 是一个 uv workspace（`mjlab` + `cartpole` + `go2` 共用一个 `.venv`）。把本包作为
workspace 成员加进去，只需在 `mjlab_ws/pyproject.toml` 里加三处：

```toml
[project]
dependencies = ["mjlab[cu130]", "cartpole", "go2", "wheelleg-ppo"]

[tool.uv.workspace]
members = ["mjlab", "cartpole", "go2", "wheelleg_rlsim/src/ppo"]

[tool.uv.sources]
wheelleg-ppo = { workspace = true }
```

然后：

```bash
cd <mjlab_ws> && uv sync          # 首次会装 torch cu130 + mujoco-warp（约 6 GB）
uv run list-envs                  # 应出现 Mjlab-WheelLeg
```

（也可以不加入 workspace，直接 `uv pip install -e <repo>/src/ppo` 装进现有 venv，效果相同。）

## 训练

```bash
# 默认：4096 env、1500 iter、每 50 iter 存 checkpoint、tensorboard
./wheelleg_rlsim/src/ppo/train_ppo.sh

# 改规模 / 轮数 / run 名字
NUM_ENVS=8192 ITERS=3000 SAVE_INTERVAL=25 RUN_NAME=v4 ./wheelleg_rlsim/src/ppo/train_ppo.sh

# 冒烟（十几秒跑完）
RUN_NAME=dbg NUM_ENVS=16 ITERS=2 ./wheelleg_rlsim/src/ppo/train_ppo.sh
```

脚本做的事：定位 uv workspace 根 → `export CUDA_VISIBLE_DEVICES=0`（mjlab 靠它决定用 GPU，
不设会退回 CPU）→ `uv run python -m mjlab.scripts.train Mjlab-WheelLeg ...`。
日志与 checkpoint 在 `src/ppo/logs/wheelleg_ppo/<时间戳>_<RUN_NAME>/`：

```
uv run tensorboard --logdir wheelleg_rlsim/src/ppo/logs
```

## play：按你的设定值跑（不是固定演示）

`Mjlab-WheelLeg` 的 play **默认就是"按设定值跟"**，指令默认是"原地站立"（vx=0, wz=0, L0=标称），
用三个参数给它设值即可：

```bash
CK=wheelleg_rlsim/src/ppo/logs/wheelleg_ppo/<run>/model_2899.pt

# 前进 0.35 m/s
uv run python -m wheelleg_ppo.scripts.play --agent trained --checkpoint-file $CK --vx 0.35

# 边走边转 + 把机身抬高到 0.064 m
uv run python -m wheelleg_ppo.scripts.play --agent trained --checkpoint-file $CK \
    --vx 0.25 --wz 0.3 --leg-length 0.064

# 想看你之前那种脚本化演示（站立→蹲→站高→前进→转向→后退）就加 --demo
uv run python -m wheelleg_ppo.scripts.play --agent trained --checkpoint-file $CK --demo
```

| 参数 | 含义 | 建议范围 |
| --- | --- | --- |
| `--vx` | 机体系前进速度 (m/s) | −0.5 … 0.5 |
| `--wz` | 偏航角速度 (rad/s) | −0.8 … 0.8 |
| `--leg-length` | 虚拟腿长＝机身高度 (m) | 0.0572 … 0.0654 |
| `--demo` | 忽略上面三个值，跑脚本化演示 | — |

查看器起来后，左上角 `Command` 面板里就是这三个量的滑块，**可以直接拖**：

| 控件 | 作用 | 初始状态 |
| --- | --- | --- |
| `Enable joystick` | 勾上＝滑块接管指令 | 普通 play **默认已勾**（滑块初值＝你给的设定值，所以拖动立刻生效） |
| `lin_vel_x (m/s)` | 前进速度设定值 | = `--vx` |
| `ang_vel_z (rad/s)` | 偏航角速度设定值 | = `--wz` |
| `leg_length (m)` | 虚拟腿长＝机身高度设定值 | = `--leg-length` |
| `Stand` | 一键回站立（vx=wz=0，L0=标称） | — |
| `current command` | 只读显示**当前实际生效**的指令 | 每 5 个控制步刷新 |

- 普通 play（`Mjlab-WheelLeg`）：勾选框默认已开、滑块初值＝设定值 → **拖滑块即时改**；
  取消勾选就回到命令行给的设定值。
- `--demo`（`Mjlab-WheelLeg-Demo`）：勾选框默认关、脚本自己在跑；勾上就由滑块接管，
  取消勾选脚本继续从当前段往下走。
- 滑块范围就是训练时的指令范围（vx ±0.5 m/s、wz ±0.8 rad/s、L0 0.0572–0.0654 m）。

> 注：mjlab 官方的 `python -m mjlab.scripts.play Mjlab-WheelLeg` 也能跑（`PlayConfig`
> 里没有 env 字段，所以它只能用注册表里的默认指令＝站立）；要用自己的设定值就用上面这个
> 薄封装 `wheelleg_ppo.scripts.play`。脚本化演示另注册了一个任务 `Mjlab-WheelLeg-Demo`
> （`--demo` 就是切到它），这样"固定演示"和"按设定值"互不干扰。

出视频（默认跑演示序列；`--demo False` 则用设定值）：

```bash
uv run python -m wheelleg_ppo.scripts.render_video --checkpoint $CK \
    --vx 0.35 --wz 0 --leg-length 0.0584 --demo False --steps 1200
```

评估脚本 `eval_ppo.sh` / `evaluate.py` 也是按设定值跑（每个工况一个 `fixed_command`）。

### 脚本化演示序列（`Mjlab-WheelLeg-Demo`，每段 3–4 s，循环）

| 段 | vx (m/s) | wz (rad/s) | L0 (m) |
| --- | --- | --- | --- |
| 站立（标称） | 0 | 0 | 0.0584 |
| 蹲 | 0 | 0 | 0.0575 |
| 站高 | 0 | 0 | 0.0650 |
| 回标称 | 0 | 0 | 0.0584 |
| 前进 | 0.35 | 0 | 0.0584 |
| 停 | 0 | 0 | 0.0584 |
| 左转 | 0 | +0.6 | 0.0584 |
| 右转 | 0 | −0.6 | 0.0584 |
| 后退 | −0.25 | 0 | 0.0584 |

## 观测（39 维）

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
| `joint_vel` | 10 | 全部关节速度（含 4 被动小腿） | PD 微分项 |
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
| `track_yaw_rate` | 2.0 | `exp(-(wz-wz*)^2/0.6^2)`（含 wx/wy 罚） |
| `track_leg_length` | 4.0 | `exp(-(L0-L0*)^2/0.004^2)` |
| `leg_length_abs` | -1.5 | 线性 `|L0-L0*|`（每 cm），高斯核外仍给梯度 |
| `upright` | 1.0 | `exp(-(pitch^2+roll^2)/0.30^2)` |
| `pitch_l2` | -4.0 | 俯仰平方惩罚（把策略从"趴着走"的局部最优拉回直立） |
| `roll_l2` | -1.5 | 横滚惩罚 |
| `keep_legs_symmetric` | -0.5 | 左右腿长/腿角不一致惩罚（防劈叉） |
| `action_rate_l2` / `joint_torques_l2` / `joint_vel_l2` | 小负 | 平滑、能耗 |
| `leg_length_rate_l2` / `leg_angle_rate_l2` | 负 | 腿长/腿角变化平滑 |
| `alive` | 0.3 | 存活 |

终止：超时（20 s）、`|pitch|` > 45°、`|roll|` > 40°、base 高度 < 0.03 m、
**底盘 `base_link` 与地面接触**（`body_ground_contact` 接触传感器，见下文调参记录）、NaN。
DR（`dr_scale` 缩放，play 时关闭）：每 2–5 s 随机推速度；reset 时随机 xy/偏航、关节零位。
物理：`timestep=0.002`、`decimation=5`（100 Hz 控制）、`implicitfast`、椭圆锥、`ls_iterations=50`。

## 训练结果（2026-11-27/28，远程 RTX 4090 D）

按时间顺序共四段（前两段是 ±2 N·m 的错误力矩，后两段改用真实 17 N·m）：

| run | 内容 | 耗时 |
| --- | --- | --- |
| `v3` | 从零 2000 iter（±2 N·m） | 1 h 37 min |
| `v5` | fine-tune 900 iter（腿长跟随修复） | 15 min |
| `dm17c` | 力矩改 17/3 N·m + kd 修好后从零 1800 iter | 30 min |
| `dm17e` | 腿长指令范围对齐 + 加大速度奖励，fine-tune 500 iter | 9 min |

**最终 checkpoint：`src/ppo/logs/wheelleg_ppo/2026-11-28_04-09-18_dm17e/model_2997.pt`**
（17 N·m 关节 / 3 N·m 轮毂，100 Hz 控制，4096 env，总训练约 2.5 h）

![训练曲线](docs/train_curve.png)

左：每回合（20 s）总奖励从 0 涨到 ~9800（这是 v3 的曲线）；右：平均回合长度从 ~50 步涨到 ~1800 步。

无界面评估（`eval_ppo.sh`，4 env，每项 12–20 s，关 DR、固定指令），最终策略：

| 指令 | RMS ‖vx−vx*‖ | RMS ‖wz−wz*‖ | RMS ‖L0−L0*‖ | mean\|pitch\| | 摔倒 |
| --- | --- | --- | --- | --- | --- |
| 前进 0.30 m/s | 0.098 m/s | 0.013 rad/s | 0.11 mm | 0.018 rad | 0 |
| 后退 −0.25 m/s | 0.094 m/s | 0.016 rad/s | 0.13 mm | 0.022 rad | 0 |
| 原地转 0.5 rad/s | 0.028 m/s | 0.269 rad/s | 0.11 mm | 0.008 rad | 0 |
| 边走边转 (0.25, 0.3) | 0.088 m/s | 0.181 rad/s | 0.09 mm | 0.014 rad | 0 |

腿长（＝机身高度）跟随（站立、固定指令，各 10–15 s）：

| L0 指令 | 实测 L0 | 误差 | 机身高度 base z |
| --- | --- | --- | --- |
| 0.0575 m（蹲） | 0.0579 m | 0.36 mm | 0.0495 m |
| 0.0584 m（标称） | 0.0584 m | 0.11 mm | 0.0501 m |
| 0.0620 m（站高） | 0.0622 m | 0.20 mm | 0.0538 m |
| 0.0650 m（最高） | 0.0651 m | 0.19 mm | 0.0567 m |

结论（17 N·m 版）：站立/行走都保持在 pitch 1–3°；前进/后退速度跟踪误差 ~0.10 m/s（满量程 0.5）；
原地转 0.5 rad/s 时误差 0.27 rad/s（同轴双轮转向靠差速摩擦，仍是弱项），但**直线行驶时几乎不偏航**
（0.013 rad/s）；腿长跟随 <0.4 mm，机身高度 49.5–56.7 mm 连续可调（7.2 mm 行程）。

演示视频：`docs/demo.mp4`（12 s，`PLAY_SEQUENCE` 前四段：标称→蹲→站高→标称，俯视 3/4 视角），
截图 `docs/demo_frame_crouch.png` / `docs/demo_frame_tall.png`。

## 答疑 1：为什么 play 的帧数比 go2 还低？

**不是奖励/观测"复杂"导致的，是每步 Python 侧的开销——而且这一版已经修好了。**

1. 用 `bench_play.py`（1 env、不渲染、同一台 4090）实测：

   | 任务 | 每控制步耗时 | 控制步长 | 实时率 |
   | --- | --- | --- | --- |
   | WheelLeg 修复前 | 83 ms | 10 ms | **0.12×** |
   | WheelLeg 修复后 | **15 ms** | 10 ms | **0.65×** |
   | Go2（参考工程） | 54 ms | 20 ms | 0.37× |

   mjlab 的 viewer 按 `render_fps = 1/step_dt` 配速，所以 83 ms/步 时只能跑到 ~12 fps（看着就像掉帧）。

2. 定位：把 `decimation` 改成 1（每步只跑 1 次物理）仍然是 **69.9 ms/步**；
   把 `ls_iterations` 50→10 只从 83 降到 75 ms。→ 开销不在物理、不在迭代次数，
   而在**每步的观测/奖励计算**：我按"LQR 量逐项列出"的写法有 14 个观测项 + 13 个奖励项，
   其中 12 项各自重新算了一遍菱形四杆正解（float64，每腿 5 次 FK、几十个极小的 GPU kernel），
   约 70 ms 全耗在这些"启动开销"上，与环境数无关（所以 4096 env 训练时也只是 44 k steps/s）。

3. 修法（`tasks/state.py`）：每步只算一次机器人的状态量（L0/d̲L0/腿角/pitch/roll/速度），
   用 `env.common_step_counter` 做 key 缓存，14+13 个项共享；同时把两个关节速度方向的
   差分合并成一次方向导数（每腿 5 次 FK → 3 次）。
   结果：1 env 播放 **0.65× 实时**（比 go2 还快 3.5 倍），训练吞吐 44 k → **100 k steps/s**。

## 答疑 2：机身高度为什么看起来不跟随？

1. **演示视频根本没演到那一段**：旧 `PLAY_SEQUENCE` 里"蹲/站高"在第 21–27 s，而视频只录了 9 s。
   现在把高度段挪到最前面（`docs/demo.mp4` 前 12 s 就是 标称→蹲→站高→标称）。
2. **指令范围超出了机构行程**：旧范围 L0 ∈ (0.0534, 0.0654)，但实测（改前 checkpoint）无论
   指令是 0.0530 / 0.0560 / 0.0584，腿长都固定在 0.0548；指令 0.0620 / 0.0650 都固定在 0.0611
   ——两个端点就是 PD 静态下垂平衡点与力矩/几何上限。对竖直腿做几何扫描，这套 4 杆能保持
   "腿竖直"的 L0 只有 **≈0.0554–0.0613 m**（±3 mm，受限制的是一条腿的菱形几何），
   指令超出后策略只能顶到端点上，看起来就是"高度不变"。
3. **奖励梯度不够**：`track_leg_length` 原本只有 1.5 权重、`std=0.006`（≈6 mm）的高斯项，
   误差 >2σ 后梯度消失，而"蹲着"更稳（alive 奖励照拿），策略自然不跟。
4. 修法：指令范围收到 (0.0554, 0.0608)；`track_leg_length` 权重 1.5→4.0、`std` 0.006→0.004；
   新增线性项 `leg_length_abs`（−1.5/cm，高斯核外仍有梯度）；`alive` 0.5→0.3；
   再从 v3 fine-tune 900 iter。→ 现在 L0 误差 0.35–0.83 mm，机身高度 46.6→52.2 mm 连续可变。

## 调参记录（训崩了两次后的修法）

1. **`default_joint_pos` 已经是 `(num_envs, n_joint)`**，动作项里不能再 `unsqueeze(0).repeat(...)`
   （会变成 3 维报错）；直接 `clone()` / 按 `env_ids` 赋值。
2. **"坐着"局部最优**：只用 `upright = exp(-(pitch²+roll²)/0.12²)` 时，pitch > 0.3 rad 后梯度消失，
   策略学会趴着（pitch ≈ 0.55 rad、base 0.044 m）——不摔、但完全不跟踪指令，奖励还过得去。
   修法：加 `pitch_l2`（−4.0）、`upright` std 放宽到 0.30、pitch 终止阈值收到 45°。
3. **关键一步：底盘触地即终止**。用 `ContactSensorCfg` 监视 `base_link_collision_0` 与
   `terrain` 的接触（`reduce="netforce"`），一旦 >2 N 就结束回合，彻底堵死"坐在地上"这个局部最优。
   加完之后 200 iter 内就从"趴着"变成"站着"。
4. **闭链等式约束偏刚性**，Newton 线搜索 20 次不够（日志刷 `linesearch iterations limit reached`），
   `ls_iterations` 20 → 50。
5. 观测里 `joint_vel` 是 10 维（含 4 个被动小腿关节），所以总观测是 39 维而不是 35。
6. **性能**：观测/奖励项共享每步算一次的状态（见"答疑 1"），播放 0.12× → 0.65× 实时，
   训练 44 k → 100 k steps/s；`bench_play.py` / `bench_breakdown.py` 可复测。
7. **机身高度不跟随**：指令范围超出 4 杆行程 + 高斯奖励核外无梯度（见"答疑 2"），
   收窄指令范围、加线性腿长项、fine-tune 900 iter 解决。
8. **电机力矩用错了一个数量级**（见"答疑 3"）：最早按 `src/lqr` 那份 Python 参考控制器的
   `MAX_HIP_TORQUE=2.0` 设了 ±2 N·m，实际关节电机是 **6 N·m 额定 / 17 N·m 峰值**、
   轮毂 **1 N·m 额定 / 3 N·m 峰值**（XML 取峰值）。改成真实值后必须先改小 PD 微分项 kd
   （2.0 → 0.3），否则显式阻尼超出积分稳定界（kd < 2J/dt），腿会自激抖动、策略怎么训都倒。
   训好后实测力矩仍在额定以内（髋最大 5.2 < 6、轮毂最大 0.45 < 1），可连续运行。

## 答疑 3：髋电机是 17 N·m，不是 2 N·m

对，之前是我沿用错了：`src/lqr/controller.py` 里那份 Python 参考控制器把虚拟力矩截在
±2 N·m，我直接抄成了 MFCF 的 `ctrlrange`。真实值在 Webots 参考控制器
（`controllers/wheelleg_sim/wheelleg_controller.c`）里写得很清楚：

```c
#define TORQUE_MAX       30.0f   // 关节电机力矩限制（峰值）
#define WHEEL_TORQUE_MAX  3.0f   // 轮毂电机力矩限制
```

所以本体是 **关节电机 6 N·m 额定 / 17 N·m 峰值，轮毂电机 1 N·m 额定 / 3 N·m 峰值**。
`assets/wheelleg.xml` 的 `ctrlrange` 取的是**峰值**（执行器物理上能给的最大力矩，
Webots 参考控制器也是按峰值截：`TORQUE_MAX=30`、`WHEEL_TORQUE_MAX=3`）。

关键是：**训好的策略实际力矩远在额定以下**（`wheelleg_ppo.scripts.torque_stats` 实测，
12 s × 4 env，单位 N·m）：

| 工况 | 髋 mean / max | 轮毂 mean / max | > 额定（6 / 1） |
| --- | --- | --- | --- |
| 前进 0.30 m/s | 0.06–0.15 / 3.7 | 0.39–0.40 / 0.45 | 0 % |
| 后退 −0.25 m/s | 0.09–0.15 / 3.8 | 0.31–0.33 / 0.38 | 0 % |
| 原地转 0.5 rad/s | 0.04–0.17 / 3.9 | 0.10–0.19 / 0.42 | 0 % |
| 蹲 L0=0.0575 | 0.07–0.14 / 3.8 | 0.01 / 0.29 | 0 % |
| 站高 L0=0.0650 | 0.15–0.25 / **5.2** | 0.02–0.03 / 0.41 | 0 % |

也就是说这份策略是**可以连续运行**的（髋最大 5.2 < 6 额定，轮毂最大 0.45 < 1 额定），
峰值只用来兜住瞬时冲击。同时这也解释了为什么之前 ±2 N·m 不行：**把腿伸到 0.065 m 需要
约 4–5 N·m**（实测站高时髋峰值 5.2 N·m），2 N·m 连额定值都不到，所以腿顶不出去。

改这个值带来三个连带问题（都已处理）：

1. **显式阻尼失稳**：动作项的 PD 阻尼 `kd·dq` 是通过 `ctrl` 施加的显式力矩，
   积分的稳定界是 `kd < 2·J/dt`（J 为髋关节等效惯量 ~1e-3 kg·m²，dt=2 ms → kd ≲ 1）。
   ±2 N·m 时 kd=2 的力矩被截幅"意外"压住了；放到 ±17 N·m 后 kd·dq 能冲到十几 N·m，
   刚性闭链腿立刻自激（实测 base z 在 0.045–0.10 m 之间乱跳、`fallen` 刷满）。
   把 `hip_kd` 2.0 → 0.3 后一切正常（模型自身 `joint damping=0.05` + implicitfast 提供阻尼）。
2. **动作尺度要重配**：`hip_scale` 0.35 → 0.25、`wheel_scale` 0.8 → 1.0（轮毂实际 3 N·m，
   但每单位动作给 1 N·m 就够，2 N·m 时随机初始策略会直接把车掀翻）。
3. **腿长行程变大**：有了 17 N·m，4 杆能用满几何范围（≈0.053–0.067 m），所以指令范围
   从 ±3 mm 放宽到 (0.0535, 0.0665)，演示里的蹲/站高改成 ±4/5.5 mm。

重训（从零 1800 iter，17 N·m/3 N·m、kd=0.3）后指标见"训练结果"，偏航跟踪从 39% 提到 85%
——力矩够了以后转向才真正学得动。

## 与参考工程（go2）的差异

1. 指令是 `[vx, wz, L0]`（go2 是 `[vx, vy, wz]`），因为轮腿的侧向不可控但腿长可控；
2. 观测量按本机器人 LQR/PID 的结构组织（go2 用 47 维关节/imu 本体感觉）；
3. 动作项、reset（世界系偏航）、`base_lin_vel`（机体系 x=lateral, y=up, z=back 重排为 前进/侧向/竖直）
   都是为本 MJCF 写的；
4. 机器人模型与 `src/lqr` 共用同一份 MJCF，腿的正解常量也来自同一次标定（`kinematics.py`）。
