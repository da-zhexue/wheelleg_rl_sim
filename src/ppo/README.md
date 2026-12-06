# Wheel-leg PPO on mjlab（`src/ppo`）

参考 `E:\PY\robotics\mjlab_ws\go2`（mjlab + rsl_rl 的 PPO 工程骨架）把本仓库的轮腿机器人
（`urdf/MuJoCo/robot/robot.xml`）接进 mjlab 强化学习。

- **两个任务族**：平地任务（速度/偏航/腿长跟踪）与**复杂地形任务**
  `Mjlab-WheelLeg-Parkour`（上斜坡、飞坡、跳跃、前进间跳跃、从高处落下保持稳定）。
- **观测（42 维，两个任务完全一致）**：复刻 `src/lqr` 传统控制器闭环用到的量（LQR 的腿倾角/角速度、
  x/v、pitch/pitch 角速度，腿长 PID 的 L0/ḋL0），加 **roll** 与 **Δroll**，再加
  **跳跃相位** 与 **两轮是否离地**。全部是 `wheelleg_lqr` 固件能测到的量，
  **没有地形扫描、没有离地高度**。
- **动作**：4 个髋关节位置 PD + 2 个轮毂力矩，共 6 维。
- **指令**：机体系 `[前进速度 vx, 偏航角速度 wz, 虚拟腿长 L0]`；L0 的训练范围是
  **0.06–0.10 m**、默认 **0.070 m**（见下面的变更摘要）。

---

## 0. 2026-12 变更摘要（必读）

### 0.1 腿长：从 ±5 mm 放宽到 0.06–0.10 m

之前 `tasks/kinematics.py` 里写的 `LEG_LENGTH_RANGE = (0.052, 0.070)` 是 **`src/lqr` 那套 LQR/PID
控制器"腿尽量竖直、接近标称"的工作区间**，不是机构范围。用 CPU MuJoCo 实测（解析 4 杆正解与
编译后的 MJCF 闭环一致到 **0.19 µm**，工具 `tools/check_leg_geometry.py`）：

| 量 | 值 |
| --- | --- |
| 虚拟腿长 `L0` 几何可达 | **0.0548 – 0.2079 m**（菱形四杆完全展开时轮心在髋下约 0.208 m） |
| 对称（腿竖直）分支 | **0.0590 – 0.2070 m** |
| 站立时机身原点高度 | `base_z ≈ L0 − 0.00816 m`（L0=0.070 → **0.0620 m**） |
| 总质量 / 静态保持力矩 | 3.276 kg（32.1 N）/ 0.29–1.15 N·m（L0=0.06–0.16，单腿半重） |

于是训练/部署统一采用：

```python
DEFAULT_LEG_LENGTH   = 0.070          # 默认腿长 = 设计站姿
LEG_LENGTH_CMD_RANGE = (0.060, 0.100) # 指令范围（= 你要求的 0.6~1.0 dm）
LEG_STROKE           = 0.040          # 可用蹬伸行程：跳跃能力的能量预算
BASE_HEIGHT          = 0.061963       # L0=0.070 站姿的机身原点高度（实测）
```

**连带改动**（都已在代码里）：

| 位置 | 旧 | 新 | 原因 |
| --- | --- | --- | --- |
| 站姿（`robot.py`） | 全零关节角（L0=0.0584） | L0=0.070 的关节角（髋 ±0.30/+0.47、膝 ±0.21/~0.29，MuJoCo 闭环残差 0.00 µm） | 默认腿长变了 |
| 机身初始高度 | 0.0514 m | **0.061963 m** | 同上 |
| `hip_scale` | 0.35 rad | **0.55 rad** | 0.06→0.10 需要 ±0.426 rad 的髋角行程 |
| `hip_kp` / `hip_kd` | 40 / 0.3 | **120 / 0.4** | kp=40 时同样的跟踪误差只能挤出 ~3 N·m，推不动 40 mm 蹬伸；kp=120 才够跳到 0.1–0.2 m |
| `track_leg_length` 高斯 | `std=0.004` | `std=0.008` | 指令范围 ×4 |
| 演示序列 | ±4 / 5.5 mm | −8 / +20 mm | 新行程 |

**旧 checkpoint 怎么办**：`logs/wheelleg_ppo/2026-11-28_04-09-18_dm17e/model_2997.pt` 是在旧站姿
（0.0584 m，±5 mm）下训的，在新配置里属于分布外。为此保留了一个 **`Mjlab-WheelLeg-Legacy`** 任务，
它精确复现旧配置（站姿/指令范围/PD 增益全为旧值），播放旧模型就用它：

```bash
uv run python -m wheelleg_ppo.scripts.play --agent trained --task legacy \
    --checkpoint-file src/ppo/logs/wheelleg_ppo/2026-11-28_04-09-18_dm17e/model_2997.pt
```

> `src/ppo/logs/` 里的训练产物**不要删**（里面有训好的模型）。

### 0.2 四个任务

| task id | 用途 | 腿长 | 地形 | 说明 |
| --- | --- | --- | --- | --- |
| `Mjlab-WheelLeg` | 平地训练/播放 | 0.06–0.10，默认 0.07 | 平面 | **需要重训**（旧 ckpt 用 legacy） |
| `Mjlab-WheelLeg-Legacy` | 跑旧 checkpoint | 0.0572–0.0654 | 平面 | 只用于播放，不要拿它训练 |
| `Mjlab-WheelLeg-Demo` | 脚本化演示视频 | 0.06–0.10 | 平面 | 站立→蹲→站高→前进→转向→后退 |
| `Mjlab-WheelLeg-Parkour` | **复杂地形训练** | 0.06–0.10 | 6 列 × 8 难度 | 见 §3 |

---

### 0.3 2026-12-06：观测与 `wheelleg_lqr` 固件对齐 + 三阶段跳跃状态机

按要求做了三件事（契约见 `docs/obs_jump_contract.md`）：

1. **删掉地形扫描和离地高度**（`height_scan` 121 维、`base_height` 1 维）——固件测不到这两样，
   留着就是训练/部署不一致。观测从 163 维回到 **42 维**：
   **原 39 维不动** + `jump_phase`(1) + `airborne`(2)。
2. **新增"是否离地"**：`airborne` 两维，语义照抄固件 `ground_detection()`
   （`wheelleg_lqr/BSP/algorithm/vmc.c:85-108`：支撑力 `FN < 3 N` 判为离地，4 点滑动平均）。
   仿真里用轮-地接触力的竖直分量 + 3 N 阈值复刻同一判据；真机由固件算好通过状态帧发上来。
3. **跳跃改成三阶段状态机**（参考 `wheelleg_lqr/APP/chassis_task.c:302-409`）：
   压缩 → 伸展 → 恢复，双阈值 + 连续计数 + 双腿同时满足才切换，跳时放宽关节力矩限幅；
   操作手（RT / viser 的 Jump 按钮 / `--jump-period`）只需要"请求一次"，
   状态机把当前阶段的参考腿长写进指令，策略只负责跟踪 —— 与固件的分工一致。

> 代价（必须知道）：**没有地形前瞻后，坡/沟/台阶只能靠本体感觉 + 操作手触发的跳跃**。
> 这是"只用固件测得到的量"的必然结果，也是本轮明确的选择。

## 1. 目录

```
src/ppo/
  pyproject.toml                # 包 wheelleg-ppo，注册 mjlab.tasks 入口点
  train_ppo.sh / train_parkour.sh   # 训练脚本（平地 / 复杂地形）
  eval_ppo.sh                   # 评估 / 出视频脚本
  README.md
  docs/
    parkour_design.md           # 复杂地形任务的实现契约（接口/尺度/权重）
    obs_jump_contract.md        # 观测(42维)/跳跃状态机/部署端同步的契约（最新）
    fudan_rl_wheel_leg_review.md # 参考工程研读：它怎么选观测、怎么做跳跃（对照用）
    mjlab_terrain_api.md        # mjlab 1.6.0 地形/课程 API 侦察（带 文件:行号）
    mjlab_mdp_api.md            # mjlab 1.6.0 MDP/传感器 API 侦察（带 文件:行号）
    terrain_preview/            # 地形几何预览 PNG（tools/preview_terrains.py 生成）
  tests/
    test_jump_state_machine.py  # 三阶段跳跃状态机单测（纯 torch，本机可跑）
  tools/
    check_leg_geometry.py       # 腿长范围/站姿闭环验证（CPU MuJoCo）
    verify_parkour.py           # 静态校验：mjlab API/字段/签名/参数（本机可跑）
    preview_terrains.py         # 纯 muJoCo 渲染 6 类地形 × 3 难度
    expand_checkpoint.py        # 39→42 维 obs 的 checkpoint 扩维（微调用）
  wheelleg_ppo/
    assets/wheelleg.xml         # include 机器人的 MJCF + 6 个 motor 执行器
    tasks/
      __init__.py               # 注册 4 个任务
      env_cfg.py                # 平地任务（legacy=True 复现旧配置）
      env_cfg_parkour.py        # 复杂地形任务（组装）
      terrains.py               # 5 个自定义 SubTerrainCfg（坡/飞坡/沟/高台/台阶）
      terrains_cfg.py           # 地形网格（6 列 × 8 难度）+ 课程常量
      parkour_mdp.py            # 复杂地形的观测/奖励/终止/事件/课程
      rl_cfg.py                 # PPO（rsl_rl）超参（平地 / 复杂地形两套）
      robot.py                  # EntityCfg（站姿/高度/geom group）
      kinematics.py             # 菱形四杆正解 + 实测腿长常量 + 站姿
      state.py                  # 观测/奖励共用的每步状态缓存
      observations.py / rewards.py / terminations.py / events.py  # 平地任务 MDP
      actions.py                # 自定义动作项（髋 PD + 轮力矩）
      commands.py               # 指令项（含跳跃状态机、play 演示序列与 GUI）
      jump.py                   # 三阶段跳跃状态机（参考固件 chassis_jump()）
    scripts/
      train.py / check_env.py / play.py / evaluate.py / render_video.py / torque_stats.py
```

## 2. 安装（uv workspace 方式，远程 4090 机器已按此配置）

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
uv run list-envs                  # 应出现 Mjlab-WheelLeg / -Legacy / -Demo / -Parkour
```

（也可以不加入 workspace，直接 `uv pip install -e <repo>/src/ppo` 装进现有 venv，效果相同。）

**训练前先跑冒烟**（几秒钟就能暴露配置/传感器/地形错误，比训 10 分钟才发现便宜得多）：

```bash
uv run python -m wheelleg_ppo.scripts.check_env --task parkour --steps 200
uv run python -m wheelleg_ppo.scripts.check_env --task flat    --steps 200
```

---

## 3. 复杂地形任务 `Mjlab-WheelLeg-Parkour`

### 3.1 五个技能 ↔ 地形列

地形是 mjlab 的 procedural grid：**列 = 地形类型（技能），行 = 难度（1→8 档）**，
patch 尺寸 `(宽 1.2 m, 跑道长 2.4 m)`，跑道沿 **+y**（机器人 yaw=0 时朝 +y），出生点在 patch 中心
（前方 1.2 m 可用）。列按 `proportion` 分配到各 env（每列至少 1 个）。

| 列 | 地形类 | 技能 | 难度 0 → 1（线性插值） |
| --- | --- | --- | --- |
| `flat` | `BoxFlatTerrainCfg` | 基准 / 站立起步 | 平面 |
| `slope` | `SlopeRunTerrainCfg` | **上斜坡** | 坡角 5° → 22°，坡长 ~0.55 m，坡顶平台 0.25 m |
| `kicker` | `KickerTerrainCfg` | **飞坡**（冲坡起飞） | 起跳唇口 0.02 → 0.12 m，落地平台比唇口低 0.04 → 0.10 m |
| `gap` | `GapTerrainCfg` | **前进间跳跃**（跨沟） | 沟宽 0.02 → 0.30 m，沟深 0.30 → 0.55 m（掉进去必摔，直接终止） |
| `drop` | `DropPlatformTerrainCfg` | **从高处落下保持稳定** | 高台 0.03 → 0.20 m，跑出边缘落下 |
| `ledge` | `LedgeTerrainCfg` | **跳跃 / 跳上台阶** | 台阶 0.03 → 0.15 m（>1 轮径，滚不上去，只能跳） |

另外 `reset_parkour_base` 有 **25% 概率把机器人抬高 0.10–0.30 m 出生**，这是"从一定高度落下"
的第二种来源（在任意地形上都可能发生）。

### 3.2 课程

- **地形课程**：`terrain_levels_distance` —— 沿 +y 走够 `0.6 × 1.2 m` 就升 1 档，走不到 `0.2 × 1.2 m`
  就降 1 档；初始只在前 3 档（`max_init_terrain_level=2`）。
- **指令课程**（按 `common_step_counter` 分阶段放宽）：

| 阶段（控制步） | vx (m/s) | wz (rad/s) | L0 (m) |
| --- | --- | --- | --- |
| 0 | 0.0 – 0.40 | ±0.30 | 0.065 – 0.085 |
| 48 000 | 0.0 – 0.60 | ±0.50 | 0.062 – 0.095 |
| 144 000 | −0.20 – 0.80 | ±0.80 | **0.060 – 0.100** |
| 288 000 | −0.30 – 1.00 | ±1.00 | 同上 |

### 3.3 观测（42 维，与平地任务完全一致）

**没有地形前瞻观测**。42 维全部是固件能测到的量（IMU + 4 个髋编码器 + 轮速 + 轮-地接触），
逐项对应关系见 §6。相对 2026-12 之前的版本：

| 变化 | 项 | 维数 | 说明 |
| --- | --- | --- | --- |
| 删除 | `height_scan` | −121 | 地形高度图：固件测不到 |
| 删除 | `base_height` | −1 | 机身离地高度：固件测不到 |
| **新增** | `jump_phase` | +1 | 状态机相位 / 3（0 空闲、1/3 压缩、2/3 伸展、1 恢复） |
| **新增** | `airborne` | +2 | 左右轮"是否离地"（`FN < 3 N`，同固件 `ground_detection()`） |

critic 额外拿 `leg_length_unscaled`（2 维，未缩放的 L0）作为特权信息。

传感器：`body_ground_contact`（底盘触地 → 摔倒终止）、`wheel_contact`
（两轮-地接触，`fields=("found","force")` + `track_air_time`，供 `airborne`、`flight_bonus`、
`landing_impact`、`wheel_slip` 使用）。

### 3.4 动作（6 维，`[-1, 1]`）

- 髋：`target = default + 0.55 * a`，`tau = 120·(target − q) − 0.4·dq`（再被 `ctrlrange` 限幅到 ±17 N·m）
- 轮：`tau = 1.0 * a`（N·m，XML 里限幅 ±3 N·m）

### 3.5 奖励 / 终止 / 事件

平地项全部沿用（权重见 §6），复杂地形任务的差异：

| 项 | 权重 | 说明 |
| --- | --- | --- |
| `leg_length_rate_l2` | **−0.05**（平地 −0.2） | 放松，否则压制蹬伸 |
| `leg_length_abs` | **−1.0**（平地 −1.5） | 40 mm 行程下不要过强 |
| `push_off_speed` | +0.4 | 正 `dL0` 之和（每腿截 1.5 m/s）：教"快速伸腿"，跳跃的能量来源 |
| `flight_bonus` | +0.6 | 两轮离地且 `\|vx*\|>0.15` 时给 `min(air_time,0.30)/0.30`（防原地乱蹦） |
| `landing_impact` | −0.3 | 触地那一步 `max(\|vz\|−0.6, 0)`：落地要缓冲 |
| `track_leg_length`（继承） | +4.0 | 跳跃期间跟踪的是**状态机当前阶段的参考腿长**，所以落地高度自动回弹 |
| `wheel_slip` | −0.2 | 触地时 `max(\|r·ω̄\|−\|v_fwd\|, 0)`：上坡别打转 |

终止项：`time_out`、`fallen`（pitch 45°/roll 40°）、`chassis_contact`（底盘触地 >2 N）、
`out_of_terrain_bounds`（出界，`time_out=True`）、**`terrain_traversed`**（跑完 0.85×1.2 m = 成功，
`time_out=True`）、`nan`。
原来的 `low_base` / `low_base_relative`（机身高度）都已删除：固件没有高度传感器，
"掉下去/压到底"由 `chassis_contact` + `fallen` 兜住，沟里掉下去也一定会触发这两个之一。

事件：`reset_parkour_base`（yaw 限 ±0.12 rad、z ±4 mm、25% 概率抬高 0.10–0.30 m）、
`reset_joints`、`push_robot`（每 2–5 s 随机推速度）。

物理：`timestep=2 ms`、`decimation=5`（100 Hz）、`nconmax=128`、`njmax=512`、`contact_sensor_maxmatch=128`，
`episode_length_s=15`。

### 3.6 训练

```bash
# 从零（4096 env，8000 iter，32 步 rollout）——4090 上预计 2–4 h
./wheelleg_rlsim/src/ppo/train_parkour.sh

# 冒烟（十几秒）
RUN_NAME=dbg NUM_ENVS=16 ITERS=2 ./wheelleg_rlsim/src/ppo/train_parkour.sh

# 从旧 checkpoint 微调：先扩维（39→42，新增维权重置 0 = 初始等价于原策略）
python src/ppo/tools/expand_checkpoint.py \
    --checkpoint src/ppo/logs/wheelleg_ppo/<run>/model_2997.pt --to-obs-dim 42 --dry-run
python src/ppo/tools/expand_checkpoint.py \
    --checkpoint src/ppo/logs/wheelleg_ppo/<run>/model_2997.pt --to-obs-dim 42
./wheelleg_rlsim/src/ppo/train_parkour.sh \
    --agent.resume --agent.load-run <run_dir> --agent.load-checkpoint <expanded .pt>
```

训练曲线：`uv run tensorboard --logdir wheelleg_rlsim/src/ppo/logs`，关注
`Curriculum/terrain_levels/mean`（应缓慢上升）、`Episode_Reward/flight_bonus`、各 `termination` 计数。
**判断地形课程是否真的在推进**：`terrain_levels/mean` 卡在 2 以下说明坡/沟参数超出能力，先用
`--env.scene.terrain.max-init-terrain-level 0` 验证低难度能过。

### 3.7 跳跃：三阶段状态机（训练侧 `tasks/jump.py`）

结构照抄固件 `chassis_jump()`（`wheelleg_lqr/APP/chassis_task.c:302-409`），数值按本机实测
腿长范围重标定（固件那三个目标 `0.0730/0.0770/0.0740` 是实机在 0.0704 站姿上用 VMC 力加载实现的
~8 mm 浅跳，几何上不是下蹲）：

| 阶段 | 参考腿长（相对当前指令 `L0*`） | 完成判据（双腿同时满足） | 连续计数 | 安全超时 |
| --- | --- | --- | --- | --- |
| 压缩 | `L0* − 0.010` | 双腿 `L0 < L0* − 0.006` | 10 ms（= 1 控制步） | 0.15 s |
| 伸展 | `L0* + 0.022` | 双腿 `L0 > L0* + 0.016` | 2 ms | 0.15 s |
| 恢复 | `L0* + 0.002` | 双腿 `L0 < L0* + 0.006` | 3 ms | 0.30 s |
| 空闲 | `L0*` | — | — | 冷却 0.40 s |

- **触发**：训练时每次重采样有 `jump_prob=0.25` 的比例被要求跳一次；play 时由手柄 RT /
  viser 面板的 **Jump** 按钮 / `--jump-period`（每 N 秒自动跳一次，出视频用）触发。
- **分工与固件一致**：操作手只请求一次，状态机产生参考轨迹，策略跟踪（`track_leg_length`），
  落地后参考回到 `L0*` 自动回弹。
- **相位观测**：`jump_phase/3` 让策略知道"现在处在脉冲的哪一段"。
- 参数都能改：`WheelLegCommandCfg(jump=JumpCfg(...))`。
- 单测（纯 torch，本机可跑）：`python -m pytest src/ppo/tests/test_jump_state_machine.py -q`
  → 11 项（相位推进/双腿同时满足/超时回退/冷却/分腿异常/多环境独立/相对任意指令）。

### 3.8 部署端同步（`src/ctrl` + `wheelleg_rl` 固件）

| 位置 | 改动 |
| --- | --- |
| `wheelleg_rl` 固件 | 每个控制周期调用 `ground_detection(&vmc_l/r, acc_z)`（函数本来就在 `BSP/algorithm/vmc.c:85`），把左右离地标志写进 USB VCP 状态帧 `status` 的 bit7/bit8 |
| `src/ctrl/protocol.py` | `STATUS_LEFT_AIRBORNE = 1 << 7`、`STATUS_RIGHT_AIRBORNE = 1 << 8`（128 字节 payload 不变，旧固件不发这两位时读到 0） |
| `src/ctrl/wheelleg_ctrl.py` | `OBS_DIM 42`、`OBS_LAYOUT` 追加三项；`HIP_SCALE=0.55`、`kp/kd=120/0.4`、`LEG_LENGTH_RANGE=(0.060,0.100)`、默认 `0.070`；三阶段跳跃状态机（同 §3.7 逻辑，numpy 版），RT 只发"请求" |
| `src/ctrl/joystick.py` | `JumpProfile`（固定腿长脉冲）改为只产生跳跃请求 |
| `src/ctrl/tests/*` | 观测维数/腿长范围/跳脉冲断言更新 + 状态机单元测试 |
| `src/ctrl/README.md` | 观测表 39→42、跳跃说明重写 |

> 部署端与训练端的观测必须**逐位一致**：前 36 维是本体状态，36:39 是速度/腿长指令，
> 39 是跳跃相位，40:42 是离地标志。改任意一侧都要同步另一侧（契约 `docs/obs_jump_contract.md` §2）。
>
> **左右命名要小心**：仿真的 `LEGS[0]`/“L” 腿（`thigh_joint_1`、`wheel_link_1`，机体系 +x）
> 在物理上是**右腿**（前向 +y、上 +z 时，右手方向 = forward × up = +x）。所以
> `obs[40]`（仿真 L）取固件 `status` 的 **bit8（物理右）**、`obs[41]` 取 bit7（物理左）。
> 这一层镜像关系在 `src/ctrl/wheelleg_ctrl.py` 与 `src/ctrl/README.md` 里都有注明，改哪边都要一起改。
>
> **固件侧的已知限制**：`wheelleg_rl` 没有跑 VMC 力控环（不调用 `VMC_calc_2`），
> `F0`/`Tp` 恒为 0，于是 `ground_detection()` 的 `FN` 只剩 0.6×加速度项，**3 N 阈值的语义与
> `wheelleg_lqr` 不同，bit7/8 上车前需要实测标定**；更稳的做法是用实际髋力矩经 VMC 雅可比反投影
> 得到 `F0`/`Tp` 再算 `FN`（固件里已有 `vmc.c` 的雅可比，成本只有几个 sin/cos）。

---

## 4. 平地任务（`Mjlab-WheelLeg`）

```bash
# 默认：4096 env、3000 iter、每 100 iter 存 checkpoint
./wheelleg_rlsim/src/ppo/train_ppo.sh
NUM_ENVS=8192 ITERS=4000 RUN_NAME=v8 ./wheelleg_rlsim/src/ppo/train_ppo.sh
```

play（按你的设定值，不是固定演示）：

```bash
CK=src/ppo/logs/wheelleg_ppo/<run>/model_<it>.pt
uv run python -m wheelleg_ppo.scripts.play --agent trained --checkpoint-file $CK --vx 0.35
uv run python -m wheelleg_ppo.scripts.play --agent trained --checkpoint-file $CK \
    --vx 0.25 --wz 0.3 --leg-length 0.085          # 边走边转 + 抬高到 0.085 m
uv run python -m wheelleg_ppo.scripts.play --agent trained --checkpoint-file $CK --demo   # 脚本化演示
uv run python -m wheelleg_ppo.scripts.play --agent trained --checkpoint-file $CK --task parkour
```

| 参数 | 含义 | 建议范围 |
| --- | --- | --- |
| `--vx` | 机体系前进速度 (m/s) | −0.5 … 0.5（parkour 训练到 1.0） |
| `--wz` | 偏航角速度 (rad/s) | −0.8 … 0.8 |
| `--leg-length` | 虚拟腿长 = 机身高度 (m) | **0.060 … 0.100**（默认 0.070） |
| `--task` | `flat` / `parkour` / `demo` | 播放旧模型用 `--task legacy` |
| `--demo` | 忽略上面三个值，跑脚本化演示 | — |

查看器里 `Command` 面板的滑块范围就是训练指令范围（现在 L0 是 0.06–0.10 m）。

出视频：`render_video.py --checkpoint $CK --vx 0.35 --leg-length 0.07 --demo False --steps 1200`
（加 `--parkour` 出复杂地形的视频）。

---

## 5. 本机验证（无 GPU / 未装 mjlab 也能跑）

| 工具 | 作用 | 期望 |
| --- | --- | --- |
| `python src/ppo/tools/verify_parkour.py` | 静态校验：mjlab 1.6.0 的符号/字段/replace 关键字/`params` 与函数签名是否一致、包内导入、地形类与 MDP 接口齐全、parkour 覆盖的奖励/终止键存在、全部文件可编译 | `OK: all N checks passed` |
| `python src/ppo/tools/check_leg_geometry.py` | CPU MuJoCo 测腿长范围、各 L0 的髋/膝角、站立高度、静态力矩，并验证解析正解与 MJCF 闭环（0.19 µm） | 见 §0.1 |
| `python src/ppo/tools/preview_terrains.py` | 纯 muJoCo 渲染 6 类地形 × 3 难度到 `docs/terrain_preview/*.png` | 人眼复核坡/沟/落差 |
| `python -m pytest src/ppo/tests/test_jump_state_machine.py -q` | 跳跃状态机 11 项单测（相位/双腿/超时/冷却/多环境） | `11 passed` |
| `python src/ppo/tools/expand_checkpoint.py --dry-run ...` | 只打印 checkpoint 扩维改动（不写文件） | 见 §3.6 |

**运行期**验证只能在 GPU 机器上做：`check_env.py`（建环境 + 空动作跑 200 步）。

---

## 6. 观测（42 维）/ 奖励 / 终止 / DR（平地任务；复杂地形任务共用同一套观测）

| 观测项 | 维数 | 含义 | 对应传统控制 |
| --- | --- | --- | --- |
| `leg_angle` | 2 | 世界系虚拟腿倾角（左/右） | LQR 状态 `theta` |
| `leg_angle_rate` | 2 | 腿倾角速度 | LQR 状态 `dtheta` |
| `leg_length` | 2 | `L0 − L0_nominal`（m） | 腿长 PID 反馈 |
| `leg_length_rate` | 2 | `dL0`（m/s） | 腿长 PID 微分项 |
| `pitch` / `pitch_rate` | 1 + 1 | 机体俯仰角/角速度 | LQR 状态 |
| `roll` | 1 | 机体横滚角 | 横滚 PID 反馈 |
| `roll_delta` | 1 | 横滚角速度（**Δroll**） | 横滚 PID 微分项 |
| `yaw_rate` | 1 | 偏航角速度 | 转向 PID 反馈 |
| `base_lin_vel` | 3 | 机体系（前进/侧向/竖直）速度 | LQR 的 `v` |
| `joint_pos` | 4 | 4 髋相对默认位（轮转角无界，不喂） | PD 目标跟踪 |
| `joint_vel` | 10 | 全部关节速度（含 4 被动小腿） | PD 微分项 |
| `actions` | 6 | 上一步动作 | — |
| `command` | 3 | `[2*vx, 1.5*wz, 100*(L0−L0_nom)]` | 指令（跳跃期间 L0 是状态机参考） |
| `jump_phase` | 1 | 跳跃相位 / 3 | 固件 `chassis_jump()` 的 `jump_flag` 状态 |
| `airborne` | 2 | 左/右轮是否离地（`FN < 3 N`） | 固件 `ground_detection()`（`left_flag/right_flag`） |

> `leg_length` 的偏移量仍然是 `NOMINAL_LEG_LENGTH = 0.058435 m`（**没有**跟着默认腿长改成 0.07）：
> 部署端 `src/ctrl/model.py` 依赖这个口径，改了会让真机的观测和训练不一致。
>
> **每一条都能在真机上量到**：`pitch/roll/yaw_rate`（IMU）、`leg_*`（4 个髋编码器 + 同一套四杆正解）、
> `base_lin_vel`（轮速 + 腿运动学合成后 Kalman 滤波，固件 `observe_task.c:61-68`）、
> `joint_vel`（编码器差分）、`airborne`（固件 `ground_detection()`）。
> `jump_phase` 是控制器自己产生的量，不需要传感器。**没有**地形扫描、没有离地高度。

奖励（平地，`scale_rewards_by_dt=False`，权重即"每控制步"增益）：

| 项 | 权重 | 说明 |
| --- | --- | --- |
| `track_forward_velocity` | 2.0 | `exp(−(vx−vx*)²/0.35²)`（含 vy/vz 罚） |
| `track_yaw_rate` | 2.0 | `exp(−(wz−wz*)²/0.6²)`（含 wx/wy 罚） |
| `track_leg_length` | 4.0 | `exp(−(L0−L0*)²/0.008²)` |
| `leg_length_abs` | −1.5 | 线性 `|L0−L0*|`（每 cm） |
| `upright` | 1.0 | `exp(−(pitch²+roll²)/0.30²)` |
| `pitch_l2` / `roll_l2` | −4.0 / −1.5 | 姿态平方惩罚 |
| `keep_legs_symmetric` | −0.5 | 左右腿长/腿角不一致惩罚 |
| `action_rate_l2` / `joint_torques_l2` / `joint_vel_l2` | 小负 | 平滑、能耗 |
| `leg_length_rate_l2` / `leg_angle_rate_l2` | 负 | 腿长/腿角变化平滑 |
| `alive` | 0.3 | 存活 |

终止（平地）：超时 20 s、`|pitch|`>45°、`|roll|`>40°、base 高度 < 0.03 m、底盘触地（>2 N）、NaN。
DR（`dr_scale` 缩放，play 时关闭）：每 2–5 s 随机推速度；reset 时随机 xy/偏航、关节零位。

---

## 7. 历史训练结果（legacy：0.0584 m 腿长、±5 mm 指令）

> ⚠️ 这一节的模型是在**旧腿长配置**（站姿 0.0584 m、指令 ±5 mm、hip_scale 0.35 / kp 40）下训的。
> 代码已经切到 0.06–0.10 m / 0.070 m 默认站姿，所以这些数字只作为**方法学参考**，不能直接对比新训练；
> 要复现/播放请用 `Mjlab-WheelLeg-Legacy`。

按时间顺序共四段（前两段是 ±2 N·m 的错误力矩，后两段改用真实 17 N·m）：

| run | 内容 | 耗时 |
| --- | --- | --- |
| `v3` | 从零 2000 iter（±2 N·m） | 1 h 37 min |
| `v5` | fine-tune 900 iter（腿长跟随修复） | 15 min |
| `dm17c` | 力矩改 17/3 N·m + kd 修好后从零 1800 iter | 30 min |
| `dm17e` | 腿长指令范围对齐 + 加大速度奖励，fine-tune 500 iter | 9 min |

**旧 checkpoint：`src/ppo/logs/wheelleg_ppo/2026-11-28_04-09-18_dm17e/model_2997.pt`**
（17 N·m 关节 / 3 N·m 轮毂，100 Hz 控制，4096 env，总训练约 2.5 h）。

![训练曲线](docs/train_curve.png)

无界面评估（`evaluate.py --task legacy`，4 env，每项 12–20 s，关 DR、固定指令），旧策略：

| 指令 | RMS ‖vx−vx*‖ | RMS ‖wz−wz*‖ | RMS ‖L0−L0*‖ | mean\|pitch\| | 摔倒 |
| --- | --- | --- | --- | --- | --- |
| 前进 0.30 m/s | 0.098 m/s | 0.013 rad/s | 0.11 mm | 0.018 rad | 0 |
| 后退 −0.25 m/s | 0.094 m/s | 0.016 rad/s | 0.13 mm | 0.022 rad | 0 |
| 原地转 0.5 rad/s | 0.028 m/s | 0.269 rad/s | 0.11 mm | 0.008 rad | 0 |
| 边走边转 (0.25, 0.3) | 0.088 m/s | 0.181 rad/s | 0.09 mm | 0.014 rad | 0 |

结论（旧配置）：站立/行走都保持在 pitch 1–3°；前进/后退速度跟踪误差 ~0.10 m/s（满量程 0.5）；
原地转 0.5 rad/s 时误差 0.27 rad/s（同轴双轮转向靠差速摩擦，仍是弱项），但**直线行驶时几乎不偏航**
（0.013 rad/s）；腿长跟随 <0.4 mm。

演示视频：`docs/demo.mp4`（旧配置的 12 s 演示），截图 `docs/demo_frame_crouch.png` / `docs/demo_frame_tall.png`。

---

## 8. 答疑（历史记录，仍然有效）

### 8.1 为什么 play 的帧数比 go2 还低？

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
   而在**每步的观测/奖励计算**：14 个观测项 + 13 个奖励项里，12 项各自重新算了一遍菱形四杆正解
   （float64，每腿 5 次 FK、几十个极小的 GPU kernel）。

3. 修法（`tasks/state.py`）：每步只算一次机器人的状态量（L0/d̲L0/腿角/pitch/roll/速度），
   用 `env.common_step_counter` 做 key 缓存，14+13 个项共享；同时把两个关节速度方向的
   差分合并成一次方向导数（每腿 5 次 FK → 3 次）。
   结果：1 env 播放 **0.65× 实时**（比 go2 还快 3.5 倍），训练吞吐 44 k → **100 k steps/s**。

> 现在**没有**地形射线传感器了（固件测不到），所以这一步的开销只剩每步一次的 FK + 两个接触传感器，
> 比之前的 121 条射线还便宜。

### 8.2 机身高度为什么看起来不跟随？（旧配置的经验，新配置已按同样思路处理）

1. **指令范围超出机构行程**：旧范围 L0 ∈ (0.0534, 0.0654)，但当时量出来的"腿竖直"区间只有
   ≈0.0554–0.0613 m，超出后策略只能顶到端点上。
2. **奖励梯度不够**：`track_leg_length` 原本只有 1.5 权重、`std=0.006`，误差 >2σ 后梯度消失。
3. 修法：指令范围按实测收窄/放宽；`track_leg_length` 权重 1.5→4.0、`std` 配到指令范围的 8–10%；
   新增线性项 `leg_length_abs`（高斯核外仍有梯度）；`alive` 0.5→0.3。

新的 0.06–0.10 m 范围是按**实测机构范围**（0.0548–0.2079 m）选的，不会再撞端点；
`track_leg_length` 的 `std` 已随之改成 0.008。

### 8.3 髋电机是 17 N·m，不是 2 N·m

真实值：关节电机 **6 N·m 额定 / 17 N·m 峰值**，轮毂 **1 N·m 额定 / 3 N·m 峰值**
（Webots 参考控制器 `TORQUE_MAX=30`、`WHEEL_TORQUE_MAX=3`；`assets/wheelleg.xml` 的 `ctrlrange` 取峰值）。
旧策略实测力矩仍在额定以内（髋最大 5.2 < 6、轮毂最大 0.45 < 1），可连续运行。

改这个值带来三个连带问题（都已处理）：
1. **显式阻尼失稳**：`kd·dq` 通过 `ctrl` 施加，稳定界 `kd < 2J/dt`（J≈1e-3、dt=2 ms → kd ≲ 1）。
   旧版把 `hip_kd` 2.0 → 0.3；新版取 0.4（配合 kp=120，阻尼比 ~0.58）。
2. **动作尺度要重配**：`hip_scale` 0.35 → **0.55**（新腿长范围需要 ±0.426 rad）；
   `wheel_scale` 1.0。
3. **腿长行程变大**：有了 17 N·m，4 杆能用到 0.06–0.10 m（蹬伸 40 mm），跳跃才成为可能。

---

## 9. 与参考工程（go2）的差异

1. 指令是 `[vx, wz, L0]`（go2 是 `[vx, vy, wz]`），因为轮腿的侧向不可控但腿长可控；
2. 观测按本机器人 LQR/PID 的结构组织（go2 用 47 维关节/imu 本体感觉），复杂地形任务再叠 121 维高度图；
3. 动作项、reset（世界系偏航）、`base_lin_vel`（机体系 x=lateral, y=up, z=back 重排为 前进/侧向/竖直）
   都是为本 MJCF 写的；
4. 机器人模型与 `src/lqr` 共用同一份 MJCF，腿的正解常量也来自同一次标定（`kinematics.py`）；
5. 地形是自定义的**定向跑道**（mjlab 内置地形都是各向同性/环形），课程函数也是自己写的
   （官方的 `terrain_levels_vel` 依赖 `UniformVelocityCommand` 的字段，本工程没有）。
