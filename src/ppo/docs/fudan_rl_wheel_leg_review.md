# 参考工程研读：`fudan_rl_wheel_leg`（复旦轮腿 RL）

> 目的：搞清这份公开工程**怎么选观测量**、**怎么实现跳跃**，作为本工程（`wheelleg_rlsim`）的设计参照。
> 本文只做事实梳理与评价，**不修改本工程任何代码**；所有结论都给了文件:行号，可逐条复核。
> 研读对象：`E:\Download\rl\wheelleg_rlsim\fudan_rl_wheel_leg`（`jump/`、`plane/`、`mujoco/`）。

---

## 0. 结论速览（先看这 6 条）

1. **观测是"能测到的就测、测不到的用历史估计"**：actor 只有 **25 维**纯本体感受（角速度、重力投影、3 条指令、4 个髋关节角、6 个关节速度、上一步动作），
   `base_lin_vel` 被**故意注释掉**；机体系线速度改由 **5 帧历史 → encoder → 3 维 latent** 估计，而这个 latent 是**用特权观测里的 `base_lin_vel` 做回归监督**训出来的（RMA/teacher-student 的简化版）。
2. **非对称 actor-critic**：critic 用 **141 维特权观测**（含 11×7 高度图、线速度、质量、质心、摩擦、恢复系数、`dof_acc`、力矩、默认角偏差），actor 用 25 维。
3. **跳跃是"纯奖励涌现的行为"，不是"被触发的动作"**：全工程没有跳跃命令、没有状态机、没有相位输入，只有 6 个塑形奖励（滞空时间、离地高度、上升速度、空中收腿、触地蹬伸）。
4. 因此其最优策略必然是**持续/周期性弹跳**，无法做"按需跳一次"；且**只在平地上训练**（`mesh_type="plane"`），坡/沟/台阶不在其覆盖范围。
5. 命令里的第三条 `height∈[0.12,0.15]` 是**死通道**：只进观测，没有任何奖励/终止引用它。
6. 部署端（ONNX + MuJoCo）与训练端观测**逐项一致**（`obs` 25 维 + `history` 125 维双输入），可作 sim2sim 的对照参考。

---

## 1. 代码定位（先确认"哪份代码是权威的"）

| 目录/文件 | 说明 |
| --- | --- |
| `jump/wheel_legged_gym/envs/base/legged_robot.py` | 环境主体，1817 行；含 `check_jump()`、跳跃奖励、观测组装 |
| `jump/wheel_legged_gym/envs/base/legged_robot_config.py` | 超参：观测维数/尺度/噪声、命令、奖励权重、PPO |
| `jump/wheel_legged_gym/envs/wheel_legged/wheel_legged_config.py` | 机器人本体：URDF、PD 增益、动作尺度 |
| `jump/wheel_legged_gym/rsl_rl/modules/actor_critic_sequence.py` | `ActorCriticSequence`：encoder + actor + critic |
| `jump/wheel_legged_gym/rsl_rl/algorithms/ppo.py` | PPO；含**编码器的辅助回归损失** |
| `jump/logs/wheel_legged/p60.50.2目前测试下来最好的/` | 作者标注"目前测试下来最好的"的代码快照（**只有 3 个 .py，没有 checkpoint**） |
| `mujoco/python_tools/onnx_mj_{chuanlian,binglian}.py` | 部署端：ONNX 推理 + MuJoCo（串联/并联构型） |
| `plane/` | 平地运动任务；相对 `jump/` 仅少了 `check_jump()` 与 5 个跳跃奖励 |

**权威性核对**（可复现）：最佳快照的 `legged_robot.py` 与 `jump/.../base/legged_robot.py` **逐字节相同**（同为 1817 行、哈希 `436051EB5611`）；
最佳快照的 `legged_robot_config.py` 与线上同名文件同为 12373 字节；`wheel_legged_config.py` 只有被注释掉的旧 URDF 路径不同。
→ 所以下文引用的源码就是产生其最佳结果的那份代码。

注意：仓库里**没有训练好的模型文件**（`logs/` 下只有 3 个 .py）。

---

## 2. 本体、动作与控制

| 项 | 值 | 位置 |
| --- | --- | --- |
| 机器人 | `infantry_V4/urdf/infantry_V4_increase.urdf` | `wheel_legged_config.py:74` |
| 构型 | 每侧 2 连杆**串联**腿 + 轮，共 6 关节（`lf0/lf1/l_wheel/rf0/rf1/r_wheel`） | 同上 `:49-55` |
| 连杆长 | `l1=0.175 m`、`l2=0.208 m`（虚拟腿长最大值≈0.383 m） | `legged_robot_config.py:136-137` |
| 初始/站立 | `pos=[0,0,0.2]`，默认关节角 `(0.2, 0.4, 0, -0.2, -0.4, 0)` | `wheel_legged_config.py:48-55` |
| 关节PD | `kp: f0=f1=6.0, wheel=0.0`；`kd: 0.5, 0.5, 0.2` | `wheel_legged_config.py:62-63` |
| 动作（6维） | 髋：`action×0.5 rad` 作**位置**目标；轮：`action×10 rad/s` 作**速度**目标 | `legged_robot_config.py:59-60`，`legged_robot.py:748-770` |
| 力矩合成 | `τ = kp·(pos_ref + default − q) + kd·(vel_ref − q̇)`，再按 URDF 力矩上限裁剪 | `legged_robot.py:765-770` |
| 频率 | 仿真 `dt=0.005`，`decimation=2` → **策略 100 Hz** | `legged_robot_config.py:123, 255` |
| 虚拟腿状态 | `L0 = ‖leg_end‖`、`theta0 = atan2(...) − π/2`，由 4 个髋角解析算出（每步算） | `legged_robot.py:135-217` |

> 注意 `kp=6 N·m/rad` 非常软（本工程是 120），髋是"位置伺服 + 大误差跟随"，跳跃的爆发力主要靠**整机动力学 + 腿长变化**而不是大 kp。

---

## 3. 观测量怎么选

### 3.1 actor：25 维，全部可由真机传感器得到

`compute_proprioception_observations()`（`legged_robot.py:388-406`）+ `LeggedRobotCfg.env.num_observations=25`（`legged_robot_config.py:37`）：

| # | 段 | 维 | 缩放 | 内容 / 说明 |
| --- | --- | --- | --- | --- |
| 1 | `base_ang_vel` | 3 | ×0.25 | 机体系角速度 |
| 2 | `projected_gravity` | 3 | ×1.0 | 重力在机体系投影（等价姿态） |
| 3 | `commands[:3]` | 3 | ×[3.0, 0.25, 5.0] | **vx / yaw 角速度 / height** |
| 4 | `dof_pos[[0,1,3,4]] − default` | 4 | ×1.0 | **只取 4 个髋关节**，跳过 2 个轮关节 |
| 5 | `dof_vel` | 6 | ×0.05 | 全部 6 关节（含轮） |
| 6 | `actions` | 6 | ×1.0 | 上一步原始动作 |
| | **合计** | **25** | | |

**刻意不给 actor 的量**（这是"怎么选"的核心）：

| 不观测 | 证据 | 替代方式 |
| --- | --- | --- |
| `base_lin_vel` | 该行被注释：`# self.base_lin_vel * self.obs_scales.lin_vel`（`:392`） | 5 帧历史 + encoder 估计（见 3.3） |
| `L0` / `theta0` | 不进 `obs_buf` | 由 4 个髋角唯一决定，让策略自己推 |
| 轮-地接触 / 是否离地 | 只在奖励里用（`was_in_flight`） | — |
| 地形高度图 | 只进 critic（`:413-420`） | — |

### 3.2 critic：141 维特权观测（非对称训练）

`compute_observations()`（`legged_robot.py:408-437`），维数由 `num_privileged_obs = 25 + 7*11 + 3 + 6*5 + 3 + 3`（`legged_robot_config.py:38-40`）给出，实际拼装为：

```
base_lin_vel×3.0                      (3)    ← 训练时可得、真机不可得
obs_buf(上面的 25 维)                  (25)
last_actions[t-1], last_actions[t-2]  (12)
dof_acc×0.0025                        (6)
heights（11×7=77 点高度图 ×5.0）        (77)
torques×0.05                          (6)
base_mass − mean                      (1)
base_com                              (3)
default_dof_pos − raw_default_dof_pos (6)
friction_coef                         (1)
restitution_coef                      (1)
--------------------------------------------
合计                                  141
```

### 3.3 关键机制：5 帧历史 + **有监督**的 3 维 latent（RMA 简化版）

- 缓存：`obs_history` 为 `(num_envs, 5×25=125)` 的扁平缓冲，每个控制步左移一格、末尾追加当前 obs（`base_task.py:75`、`legged_robot.py:445-452`）；episode 开始时用首帧 obs 复制 5 份（`:322-324`）。
- 网络：`ActorCriticSequence`（`actor_critic_sequence.py:39-137`）
  `history(125) → encoder [128,64] → latent(3)`，`actor` 输入 = `current obs(25) + latent(3) = 28`，隐层 `[128,64,32]`，elu。
- **latent 不是自由学的**：`ppo.py:254-283` 里有一个独立的 `extra_optimizer`，只优化 encoder，损失为
  ```
  vel_est_loss = (latent[:, :3] − critic_obs[:, :3])² .mean()
  ```
  而 `critic_obs[:, :3]` 正是**特权观测的前 3 维 = `base_lin_vel × lin_vel_scale(3.0)`**。
  → 即"用 critic 才有的真实机体速度**监督** encoder 去重建速度"，`latent_dim>3` 时再多回归重力分量（`obs_denoise_loss`，当前 `latent_dim=3` 未启用）。
- actor 侧对 latent 做了 `.detach()`（`actor_critic_sequence.py:183`），所以**actor 的梯度不回传 encoder**，encoder 只由上述辅助损失驱动；critic 的输入是 `privileged(141) + latent(3) = 144`（`ppo.py:107-108`）。

> 效果上等于：**策略仍然"看得到"机体速度，只是这个速度来自历史估计而不是直接测量** —— 这是他们 sim2real 的关键一手。

### 3.4 命令集与一个死通道

`commands`（`legged_robot.py:708-741`、`legged_robot_config.py:95-103`）：`vx∈[-2.1,2.1]`、`yaw rate∈[-2,2]`、`height∈[0.12,0.15]`，20 s 重采样，`heading_command=False`。

- `commands[:,0]`：跟踪奖励用（`_reward_tracking_lin_vel*`）。
- `commands[:,1]`：跟踪奖励用（`_reward_tracking_ang_vel`）。
- `commands[:,2]`（height）：**只出现在观测里**。全文件仅 3 处引用：赋值（`:730`）、观测（`:395`）、一行被注释的 `logical_and(jump_filter, self.commands[:,2]>0)`（`:250`）。
  → 没有任何奖励/终止去跟踪它，是一条**僵尸指令**（原本大概是"跳跃开关"或"机身高度"，改造后没清理）。

### 3.5 噪声、裁剪

`obs_scales`：`lin_vel 3.0 / ang_vel 0.25 / dof_pos 1.0 / dof_vel 0.05 / dof_acc 0.0025 / height 5.0 / torque 0.05`；
噪声（`noise_scales`）：`dof_pos 0.02 / dof_vel 1.5 / lin_vel 0.1 / ang_vel 0.2 / gravity 0.05 / height 0.1`，`noise_level=1.0`；
`clip_observations=100`（`legged_robot_config.py:223-246`）。没有观测归一化层（老式 rsl_rl）。

### 3.6 部署端一致性（可作 sim2sim 对照）

`mujoco/python_tools/onnx_mj_binglian.py` 用**两个 ONNX 输入**复现同一套观测：

| 常量 | 值 | 行号 |
| --- | --- | --- |
| `OBS_DOF_POS_IDXS` | `[0,1,3,4]` | `:46` |
| `OBS_SCALE_ANG_VEL / DOF_POS / DOF_VEL` | `0.25 / 1.0 / 0.05` | `:88-90` |
| `CLIP_OBSERVATIONS` | `100.0` | `:95` |
| `HISTORY_LEN` | `5`（历史用首帧复制填充） | `:96, 639-641` |
| 观测拼装 | `cat(ang_vel, projected_g, commands, q[[0,1,3,4]]−default, qd, last_action)` | `:615-637` |

---

## 4. 跳跃怎么实现

### 4.1 一句话

**没有状态机、没有跳跃指令、没有相位输入**：`check_jump()` 只负责算出"这一帧是否在腾空"，其余全靠 6 个奖励项把"蹬地 → 腾空 → 收腿 → 落地"这个行为"塑"出来。

### 4.2 离地判定 `check_jump()`（`legged_robot.py:239-252`）

```python
contact      = contact_forces[:, feet, 2] > 1.0            # 两轮竖直接触力阈值 1 N
contact_filt = contact | last_contacts                    # 与上一帧 OR（2 步滤波，防抖）
jump_filter  = all(~contact_filt, dim=1)                  # 两轮都没接触 = 腾空
was_in_flight[jump_filter] = True                         # 每步先清零，仅当帧有效
```
（对比本工程固件：`ground_detection()` 用 VMC 估计支撑力 `<3 N`；这里是接触力 `<1 N` 的二值化。）

### 4.3 六个跳跃塑形奖励（`legged_robot.py:1729-1793` + 权重 `legged_robot_config.py:190-196`）

| 奖励 | 权重 | 公式/常数 | 意图 |
| --- | --- | --- | --- |
| `flight` | 0.15 | `was_in_flight` | 只要在空中，每步就给分 |
| `encourage_jump` | 1.0 | `base_air_time += dt·clip(z,0,0.5)`；落地首帧结算 `(air_time−5e-5)·0.15`；另加每步 `0.15·max(0,vz)` | 高度加权滞空时间 + 上升速度 |
| `base_height_flight` | 6.0 | 空中 `exp(−|z−0.65|·6)` | 离地越高越好（0.65 m 为软上界） |
| `leg_tuck` | 1.7 | 空中 `exp(−4·Σ‖L0−0.16‖)` | 空中收腿到 `L0≈0.16 m`（越障/准备落地） |
| `takeoff_extend` | 0.5 | 触地且 `vz>0.15` 时 `exp(−4·Σ‖L0−0.31‖)` | 蹬伸阶段把腿伸到 `L0≈0.31 m` |
| `line_z` | 6.0 | 空中 `(vz>0)·vz` | 上升段越快越好 |

配套（防止"为了跳而崩"）：`orientation −25`、`ang_vel_xy −0.1`、`pen_theta_no0 −2.0`（腿要在身体正下方）、
`nominal_state −1.0`（左右腿 `theta0`、`L0` 对称）、`action_rate −0.04`、`torques −5e-5`、`collision −1.0`；
速度/偏航跟踪各 `1.0`。**单项每步裁剪 ±2.5·dt**（`legged_robot.py:373-377`），`only_positive_rewards=False`。

### 4.4 终止（`legged_robot.py:256-283`）

- `base/lf/rf` 接触力 `> 10 N` → 失败；
- `projected_gravity[:,2] > −0.1`（约倾斜 >84°）→ 失败；
- 上述失败需**连续 1 s**（`fail_to_terminal_time_s=1`）才真正 reset（去抖，避免单帧误杀）；
- `episode_length_s = 20 s` 超时。

### 4.5 训练配置（`legged_robot_config.py:276-326` + `wheel_legged_config.py:82-86`）

`4096 envs`、`num_steps_per_env=48`、`5 epochs × 4 minibatches`、`lr 1e-3`（adaptive，`desired_kl=0.005`）、
`gamma 0.99 / lam 0.95 / clip 0.2 / entropy 0.01`、`init_noise_std=0.5`、`max_iterations=50000`；
encoder 辅助损失 lr `1e-3`。
域随机化：摩擦 `[0.1,2.0]`、恢复系数 `[0.5,1.0]`、额外质量 `[−2,3] kg`、惯量 ±20%、质心 ±0.05 m、
每 5 s 推 1.5 m/s、`Kp/Kd ±10%`、电机力矩 ±10%、默认关节角 ±0.05；**动作延迟未启用**。

### 4.6 这套做法带来的三个必然结果（读代码得出，不是推测）

1. **没有"要不要跳"的判断**：奖励对"在空中"本身给分（`flight` + `line_z` + `base_height_flight`），最优解就是**持续弹跳**，而不是"听指令跳一次"。所以他们既不需要、也无法做"按需触发"的跳跃。
2. **没有时序约束**：压缩/蹬伸/收腿的先后由 `takeoff_extend`（触地且 `vz>0.15`）与 `leg_tuck`（空中）两个 `exp` 型奖励**分头**塑形，没有固件那种"阶段阈值 + 连续计数 + 双腿同时满足"的状态机，因此也没有"跳一半卡住"的相位概念。
3. **只在平地训练**（`mesh_type="plane"`，`legged_robot_config.py:52`）：高度图只喂 critic，actor 看不到地形。坡/沟/台阶不在其覆盖范围 —— 这套方法并没有回答"地形适应"的问题。

---

## 5. 遗留问题与"别照抄"的数值

| 问题 | 证据 | 影响 |
| --- | --- | --- |
| `height` 指令是死通道 | 见 3.4 | 该通道无奖励，纯占位；照抄会得到一个"没人跟踪"的指令维 |
| `base_height_flight` 目标 0.65 m 与本机不匹配 | 本机初始 z=0.2、`base_height_target=0.18`（`legged_robot_config.py:220`） | 0.65 m 大概率是别的机器人/旧构型遗留；实际退化成"越高越好"的软塑形，**不能当"跳 65 cm"来读** |
| 未启用的死代码 | `_reward_air_time`、`_reward_L0_flight`（目标 `L0=0.40`）、`_reward_feet_contact_forces` 都不在权重表里 | 读代码时容易误以为它们生效 |
| `latent` 的物理量纲 | 监督目标是 `base_lin_vel × 3.0` | latent 不是 m/s，别直接当速度用 |
| 无 checkpoint | `logs/` 只有 3 个 .py | 无法直接复现其最佳策略，只能复现方法 |
| `export_encoder_jit.py` 注释写 `num_observations=27` | `scripts/export_encoder_jit.py:16` | 旧版本观测曾为 27 维（25 之外多了 2 维），说明这套观测改过多轮，跨版本对比要当心 |

---

## 6. 与本工程（`wheelleg_rlsim` / `wheelleg_ppo`）的对照

| 维度 | `fudan_rl_wheel_leg` | 本工程 |
| --- | --- | --- |
| 仿真器 | Isaac Gym Preview 4 | MuJoCo-Warp（mjlab） |
| 观测维数 | actor **25** / critic **141** | actor **42**（含跳跃相位 + 双轮离地）/ critic 42+2 |
| 速度 | **不直接观测**，5 帧历史 → encoder → 3 维 latent（**有监督**回归真实速度） | 直接观测滤波后的机体系速度（`base_lin_vel` 3 维） |
| 腿长/腿角 | 不观测（由 4 个髋角隐式决定） | 显式观测 `L0`、`dL0`、`theta`、`dtheta`（与固件 `wheelleg_lqr` 一致） |
| 是否离地 | 只在奖励里用 | **作为观测**（`airborne` 2 维，对齐固件 `ground_detection()`） |
| 跳跃 | **纯奖励涌现**，无指令/无状态机 | **操作手触发 + 三阶段状态机**（压缩→伸展→恢复，对齐固件 `chassis_jump()`），参考腿长进指令 |
| 地形 | 平地（高度图只进 critic） | 6 列程序化地形 + 沿跑道距离课程（目前无前瞻观测） |
| 动作 | 髋位置（±0.5 rad，kp=6）+ 轮速度（±10 rad/s） | 髋位置（0.55 rad，kp=120）+ 轮力矩 |
| 部署 | ONNX（`obs`+`history` 双输入）+ MuJoCo | `src/ctrl` + USB VCP 自定义协议（42 维，两档 profile） |

---

## 7. 可借鉴 / 不建议照搬

**值得借鉴**

1. **"测不到的速度用历史估计"**：如果以后要减少对 `base_lin_vel` 的依赖（真机滤波速度有延迟/漂移），可加一个 5 帧历史 encoder + 对仿真真值速度的辅助回归；部署端只是多一个 125 维输入，实现成本低。
2. **非对称 actor-critic**：critic 用特权信息（地形、质量、摩擦）已被本工程的 parkour 任务部分采用（`leg_length_unscaled`）；如需进一步提难度，可把高度/接触等只给 critic。
3. **滞空时间奖励的写法**：`air_time` × 落地首帧结算是个干净的经验回报（本工程 `flight_bonus` 同一思路，可直接对照数值）。
4. **单步奖励裁剪** `±2.5·dt` + `only_positive_rewards=False`：抑制个别奖励项独占，值得对照本工程的权重设置。

**不建议照搬**

1. **"跳跃=总有理由腾空"的奖励结构**：与本工程"操作手按需跳/跨沟跳"的需求冲突，会让策略变成永动弹跳。
2. **`height` 指令死通道、0.65 m 目标高度、`L0=0.40` 等遗留常数**：与本机（腿长 0.06–0.10 m 指令、机身 ~0.06 m）完全不同，照抄会得到不可用目标。
3. **软 kp（6 N·m/rad）+ 轮速度控制**：本工程用 120 N·m/rad 位置跟踪 + 轮力矩直出，才能做出 40 mm 级蹬伸；直接换软 kp 会让跳跃高度掉一个量级（本工程已用 `hip_kp=120` 验证过这一点）。
4. **平地训练**：其方法不覆盖坡/沟/台阶；本工程的地形课程与 `terrain_traversed` 终止是它没有的。

---

## 8. 附录：复核命令

```powershell
cd E:\Download\rl\wheelleg_rlsim\fudan_rl_wheel_leg

# 1) 确认"最佳快照 = 线上源码"
(Get-FileHash "jump\wheel_legged_gym\envs\base\legged_robot.py").Hash
(Get-FileHash "jump\logs\wheel_legged\p60.50.2目前测试下来最好的\legged_robot.py").Hash

# 2) 观测拼装 / 跳跃判据 / 跳跃奖励
Select-String -Path "jump\wheel_legged_gym\envs\base\legged_robot.py" -Pattern "def compute_proprioception_observations|def check_jump|def _reward_(flight|encourage_jump|leg_tuck|takeoff_extend|base_height_flight|line_z)"

# 3) 编码器的监督损失
Select-String -Path "jump\wheel_legged_gym\rsl_rl\algorithms\ppo.py" -Pattern "vel_est_loss|extra_optimizer"

# 4) 部署端观测一致性
Select-String -Path "mujoco\python_tools\onnx_mj_binglian.py" -Pattern "OBS_DOF_POS_IDXS|OBS_SCALE|HISTORY_LEN|def build_obs|def update_history"
```

**关键常量速查**

| 常量 | 值 |
| --- | --- |
| `num_observations` / `num_privileged_obs` | 25 / 141 |
| `obs_history_length` / `latent_dim` | 5（125 dims）/ 3 |
| actor / critic / encoder 隐层 | `[128,64,32]` / `[256,128,64]` / `[128,64]` |
| 控制频率 | 100 Hz（dt 0.005 × decimation 2） |
| 离地判据 | 两轮竖直接触力 `< 1 N`（与上帧 OR） |
| 跳跃奖励权重 | flight 0.15 / encourage_jump 1.0 / base_height_flight 6.0 / leg_tuck 1.7 / takeoff_extend 0.5 / line_z 6.0 |
| 跳跃腿长目标 | 空中 `L0≈0.16 m`、蹬伸 `L0≈0.31 m` |
| 终止 | 接触力 >10 N 或倾斜 >84°，持续 1 s；episode 20 s |
