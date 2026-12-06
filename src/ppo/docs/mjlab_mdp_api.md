# mjlab MDP / 传感器 API 侦察报告

> 目标：为 `Mjlab-WheelLeg` 扩展「复杂地形 / 极限动作」任务（上斜坡、冲坡飞坡、原地跳、跨沟、高处落地）
> 提供一份可照抄的 API 说明 + 候选 MDP 设计。
>
> 版本与路径约定（下文的行号都相对这两个根目录，**均为只读源码**）：
>
> | 简写 | 绝对路径 |
> | --- | --- |
> | `MJ/` | `E:\Download\rl\sm_ws\mjlab_research\src\mjlab`（mjlab 1.6.0 源码） |
> | `WL/` | `E:\Download\rl\wheelleg_rlsim\src\ppo\wheelleg_ppo`（本仓库现有任务） |
>
> 关键行号引用格式：`MJ/envs/mdp/observations.py:125-162`。
> 本报告**没有** import mjlab、没有安装任何依赖、没有跑训练；所有结论来自静态阅读。

---

## 目录

0. [读前须知：本机 & 这个机器人的量级](#0-读前须知)
1. [配置类字段清单与语义](#1-配置类字段清单与语义)
2. [mjlab.envs.mdp 现成函数清单](#2-mjlabenvsmdp-现成函数清单)
3. [传感器](#3-传感器)
4. [现有 wheelleg 任务代码结构梳理](#4-现有-wheelleg-任务代码结构梳理)
5. [5 个技能的候选 MDP 设计清单](#5-5-个技能的候选-mdp-设计清单)
6. [官方 velocity 任务可复用实现 + 轮式替代](#6-官方-velocity-任务可复用实现--轮式替代)
7. [最关键结论 & 风险清单](#7-最关键结论--风险清单)

---

## 0. 读前须知

### 0.1 时间尺度（先记住这三个数）

| 量 | 值 | 依据 |
| --- | --- | --- |
| 物理步长 `physics_dt` | **0.002 s**（500 Hz） | `WL/tasks/env_cfg.py:315` |
| `decimation` | **5** | `WL/tasks/env_cfg.py:325` |
| 控制步长 `env.step_dt` | **0.01 s**（100 Hz） | `= 0.002 * 5`，定义见 `MJ/envs/manager_based_rl_env.py:268-271` |

`env.step_dt` 是整个奖励设计里最重要的刻度：
* 奖励默认乘 `dt`（`scale_rewards_by_dt=True`，`MJ/envs/manager_based_rl_env.py:157`）；
* 但本仓库显式设了 **`scale_rewards_by_dt=False`**（`WL/tasks/env_cfg.py:327`），
  所以现有 `weight` 是 **「每控制步」** 的增益，不是「每秒」。
  `weight_per_second = weight / 0.01 = weight × 100`。
  例：`alive` 的 `weight=0.3`（`WL/tasks/env_cfg.py:261`）= +30 /s。
  **新增奖励必须沿用这套刻度**，否则和既有 14 项奖励的比例会全错。

### 0.2 机器人尺度（决定地形/传感器参数）

| 量 | 值 | 依据 |
| --- | --- | --- |
| 站立时基座高度 | 0.0514 m | `WL/tasks/robot.py:19`，`urdf/MuJoCo/robot/robot.xml:31` |
| 虚拟腿长 L0 标称 | 0.05843 m | `WL/tasks/kinematics.py:105`（两条腿均值） |
| L0 机构可达范围 | **0.052 – 0.070 m**（行程仅 18 mm） | `WL/tasks/kinematics.py:102` |
| 轮半径 | ≈ 0.03 m | 任务说明；步态上等价于 `L0 ≈ 0.058` 时离地 3 cm |
| 髋电机 | 17 N·m peak（ctrlrange ±17） | `WL/assets/wheelleg.xml:19-22` |
| 轮毂电机 | 3 N·m peak | `WL/assets/wheelleg.xml:23-24` |
| 关节自由度 | 6（4 髋 + 2 轮），髋为 PD 位置、轮为力矩 | `WL/tasks/actions.py:26-45` |
| 指令维度 | 3 = `[vx, wz, L0]` | `WL/tasks/commands.py:2` |

> **物理现实检查（重要）**：腿只有 18 mm 行程，跳跃高度 h 完全由「离地瞬间腿的伸展速度」决定：
> `v_up ≈ ΔL / T`，`h = v_up² / (2g)`。
> * `T = 50 ms`、`ΔL = 11 mm` → `v_up ≈ 0.22 m/s` → `h ≈ 2.4 mm`，滞空 ≈ 45 ms（4~5 个控制步）
> * `T = 20 ms`、`ΔL = 11 mm` → `v_up ≈ 0.55 m/s` → `h ≈ 15 mm`，滞空 ≈ 110 ms（11 个控制步）
>
> 所以：**「跳多高」这个奖励在策略学会「快蹬」之前几乎是平的**（信号 ≈ 0），必须配一个
> **直接奖励 dL0 / 蹬伸功率** 的项（见 §5.3）。同理，"飞坡"的滞空时间以 100–300 ms 为目标，
> 不要照抄四足任务的 `feet_air_time` 阈值（那是 0.05–0.5 s 的走路步态）。

### 0.3 几何/命名速查（写 sensor / SceneEntityCfg 时会用到）

来自 `urdf/MuJoCo/robot/robot.xml`（`WL/assets/wheelleg.xml` 用 `<include>` 引它）：

| 类型 | 名字 | 备注 |
| --- | --- | --- |
| body | `base_link` | 根，free joint |
| body | `thigh_link_1..4`, `calf_link_1..4` | 菱形四杆 |
| body | `wheel_motor_fixed_1/2`, `wheel_link_1/2` | 轮 |
| **碰撞 geom** | `base_link_collision_0`、`thigh_link_{1..4}_collision_0`、`calf_link_{1..4}_collision_0`、`wheel_link_{1,2}_collision_0` | 全部 **`group=3`** |
| 视觉 geom | `*_visual_0` | `group=2`, `contype=0` |
| site | 只有 `loop_*_center_*` / `loop_*_axis_*`（闭合约束用） | **没有足端/轮心 site** |
| 关节 | `thigh_joint_1..4`（髋）、`calf_joint_1..4`（被动膝）、`wheel_joint_1/2` | |
| 执行器 | `hip_1..4`、`wheel_1/2` | |

**这带来两个直接后果**（后面反复用到）：
1. **所有 `site_*` 相关的官方奖励（`feet_clearance` / `feet_slip` / `feet_swing_height`）在这里
   没有 site 可用**，必须换用 `body_link_pos_w` / `joint_vel` / 接触力；
2. **地形与机器人的 geom group 天然分离**：地形 geom 在 group **0**（plane 的 `terrain`
   与 generator 生成的地形都用默认 group，见 `MJ/terrains/terrain_entity.py:_import_ground_plane`、
   `MJ/terrains/terrain_generator.py` 的 `compile()`），机器人碰撞体在 group **3**。
   因此 `include_geom_groups=(0,)` 的 raycast 只会打到地形，绝不会打到机器人自己。

---

## 1. 配置类字段清单与语义

### 1.1 公共基类 `ManagerTermBaseCfg`

`MJ/managers/manager_base.py:17-61`

| 字段 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `func` | `Any` | 必填 | 计算该项的可调用对象；**既可以是函数也可以是类**。类是「带状态的项」：会被自动以 `func(cfg=term_cfg, env=env)` 实例化（`manager_base.py:146-147`），之后调用时走 `__call__(env, **params)`，并可选实现 `reset(env_ids)`。 |
| `params` | `dict[str, Any]` | `{}` | 透传给 `func` 的关键字参数。其中值为 `SceneEntityCfg` 的会在 `_resolve_common_term_cfg` 里自动 `resolve(env.scene)`（`manager_base.py:141-145`），所以 term 里拿到的 `asset_cfg.joint_ids` 已经是解析好的 list 或 `slice(None)`。 |

`func` 的调用点（**签名必须匹配**）：

| Manager | 调用 | 位置 |
| --- | --- | --- |
| Observation | `func(self._env, **params)` | `MJ/managers/observation_manager.py:347`（构造期还会为空跑一次做 shape 推断：`:470`） |
| Reward | `func(self._env, **params)` | `MJ/managers/reward_manager.py:132` |
| Termination | `func(self._env, **params)` | `MJ/managers/termination_manager.py:104` |
| Event | `func(self._env, env_ids, **params)` | `MJ/managers/event_manager.py:320,332,335,350,367,370` |
| Curriculum | `func(self._env, env_ids, **params)` | `MJ/managers/curriculum_manager.py:116` |
| Metrics | `func(self._env, **params)` | `MJ/managers/metrics_manager.py:219` |

返回值 shape 约束：
* Reward / Termination / Metrics：**必须严格等于 `(num_envs,)`**，否则 `_check_term_shape` 抛错
  （`MJ/managers/manager_base.py:124-130`）。Termination 必须是 bool。
* Observation：`(num_envs, ...)`，其余维度随意；组内按 `concatenate_dim` 拼接
  （`observation_manager.py:401-404`）。
* Event：返回 `None`（写 sim）。
* Curriculum：返回 `dict[str, torch.Tensor | float]`，只用于日志（`curriculum_manager.py:112-117`
  + 日志键 `Curriculum/<term>/<key>`，`:95-110`）。

---

### 1.2 `ObservationTermCfg` / `ObservationGroupCfg`

#### `ObservationTermCfg` — `MJ/managers/observation_manager.py:17-65`

| 字段 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `func` | `Any` | 必填 | 见 §1.1。第一个参数是 `env`。 |
| `params` | `dict` | `{}` | 透传。 |
| `noise` | `NoiseCfg \| NoiseModelCfg \| None` | `None` | 噪声模型。`UniformNoiseCfg(n_min=, n_max=)`、`GaussianNoiseCfg`、`ConstantNoiseCfg`，共同字段 `operation ∈ {"add","scale","abs"}`（`MJ/utils/noise/noise_cfg.py:17-113`）。**仅当 group 的 `enable_corruption=True` 时才生效**（`observation_manager.py:460-461` 会把 noise 置 None）。 |
| `clip` | `tuple[float,float] \| None` | `None` | `(min,max)` 裁剪，在 noise 之后、scale 之前（`:352-353`）。 |
| `scale` | `tuple \| float \| Tensor \| None` | `None` | 乘性缩放，构造期被转成 tensor（`:472-475`），运行时 `obs.mul_(scale)`（`:354-357`）。**注意是逐元素乘**（不是减偏移）。 |
| `delay_min_lag` / `delay_max_lag` | `int` | 0 / 0 | 传感器延迟（单位：控制步）。`lag ∈ [min,max]`，转毫秒：`lag*(1000/control_hz)`。`max_lag>0` 才建 `DelayBuffer`（`:489-499`）。 |
| `delay_per_env` | `bool` | `True` | 每个 env 独立采样 lag。 |
| `delay_hold_prob` | `float` | 0.0 | 复用上一 lag 的概率（时间相关延迟）。 |
| `delay_update_period` | `int` | 0 | 每 N 步重采一次 lag；0 = 每步。 |
| `delay_per_env_phase` | `bool` | `True` | `update_period>0` 时错开各 env 的重采时刻。 |
| `history_length` | `int` | 0 | 历史长度（帧）。0 = 关闭；>0 时建 `CircularBuffer`（`:501-511`），obs 维度插入一维。 |
| `flatten_history_dim` | `bool` | `True` | 历史是否摊平进最后一维（term-major 顺序）。 |

**处理顺序**（docstring `:21`，代码 `:346-386`）：
`compute → noise → clip → scale → delay → history → (group) concatenate`。

#### `ObservationGroupCfg` — `MJ/managers/observation_manager.py:68-112`

| 字段 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `terms` | `dict[str, ObservationTermCfg]` | 必填 | 项名字 → 配置。 |
| `concatenate_terms` | `bool` | `True` | True 拼成一个张量；False 返回 `dict[name] -> tensor`（这时 gym space 也是嵌套 Dict，`:550-579`）。 |
| `concatenate_dim` | `int` | `-1` | 拼接维（内部 +1 处理 batch 维，`:443-447`）。 |
| `enable_corruption` | `bool` | `False` | 训练=True，play/eval=False（官方 velocity 的 actor 组为 True，critic 为 False：`MJ/tasks/velocity/velocity_env_cfg.py:140-151`）。 |
| `history_length` | `int \| None` | `None` | 非 None 时**覆盖组内所有项**的 `history_length`（`:462-464`）。 |
| `flatten_history_dim` | `bool` | `True` | 同上，组级覆盖。 |
| `nan_policy` | `"disabled"\|"warn"\|"sanitize"\|"error"` | `"disabled"` | NaN/Inf 策略；`"error"` 在开发期最有用。 |
| `nan_check_per_term` | `bool` | `True` | 逐项检查（能定位到具体 term），False 只查拼接结果。 |

> ⚠️ 构造期会调用每个 `func` 一次来推断维度（`:470`）。那一刻还没有任何 `sim.step()`，
> 传感器数据全是 0（raycast 的 buffer 在 `initialize()` 里预分配好了，所以 shape 是对的）。
> 因此 **term 必须能在「全零状态」下被调用**（不要在里面 `assert` 物理量非零）。

---

### 1.3 `RewardTermCfg` 与 dt 缩放链路

`MJ/managers/reward_manager.py:19-27`

| 字段 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `func` | `Any` | 必填 | 第一个参数 `env`，返回 `(num_envs,)`。 |
| `params` | `dict` | `{}` | 透传。 |
| `weight` | `float` | **必填**（无默认） | 权重。`weight == 0.0` 时该项**被跳过、不算也不 log**（`:129-131`）——这是「暂时关掉某项」的官方做法（velocity 里 `air_time` 默认 0.0 再由各机器人覆写，`MJ/tasks/velocity/velocity_env_cfg.py:322-332`）。 |

**dt 缩放到底在哪一层生效**（这是本报告被问得最细的一点）：

```text
compute(dt):                                   # MJ/managers/reward_manager.py:122-140
    scale = dt if self._scale_by_dt else 1.0   # :124   ← 只在这里
    value = func(env, **params)                # :132   原始项值（不乘 dt、不乘 weight）
    value = value * weight * scale             # :134   ← reward_buf 用这个
    reward_buf += value                        # :137
    episode_sums[name] += value                # :138   ←  episodic 累计也是缩放后的
    _step_reward[:, i] = value / scale         # :139   ←  日志用「未乘 dt」的 rate
```

* `scale_by_dt` 由 `cfg.scale_rewards_by_dt` 传入（`MJ/envs/manager_based_rl_env.py:332-334`），
  调用点是 `self.reward_manager.compute(dt=self.step_dt)`（`:457`）。
* 因此 **`func` 内部绝对不要再乘 dt**；`func` 返回的是「每步的原始量」。
* `env.reward_manager.term_rewards`（`:99-102`）= `_step_reward * scale` = 与 `reward_buf` 同刻度，
  `get_term(name)` 也走这条（`:167-171`），可以在一个 term 里读另一个 term 的值。
* NaN/Inf 会被 `torch.nan_to_num` 静默清零（`:136`），所以「项算错成 NaN」不会报错，只会变成 0
  ——调试时建议临时开 `nan_policy="error"` 的观测组或自己 assert。

> **本仓库是 `scale_rewards_by_dt=False`**（`WL/tasks/env_cfg.py:327`），
> 即 `reward_buf = Σ value*weight`，`weight` 直接就是「每控制步」的增益。
> 新增项请保持同一约定（否则会与既有 14 项权重比例错开 100 倍）。

---

### 1.4 `TerminationTermCfg`

`MJ/managers/termination_manager.py:18-24`

| 字段 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `func` / `params` | | | 返回 `(num_envs,)` 的 **bool**。 |
| `time_out` | `bool` | `False` | **True → 归入 truncated（时间截断），False → terminated（真失败）。** |

聚合逻辑（`:100-111`）：
```python
if term_cfg.time_out: self._truncated_buf |= value
else:                 self._terminated_buf |= value
```
下游影响：
* `env.step()` 返回 `(obs, rew, reset_terminated, reset_time_outs, extras)`（`MJ/envs/manager_based_rl_env.py:501-507`）。
* `RslRlVecEnvWrapper` 把 `terminated|truncated` 变成 `dones`，并在 `is_finite_horizon=False` 时
  把 `truncated` 塞进 `extras["time_outs"]`（`MJ/rl/vecenv_wrapper.py:86-98`）→ rsl_rl 做 bootstrap。
* 所以：**「成功/到边」应该用 `time_out=True`**（官方 `out_of_terrain_bounds` 就是这么用的，
  `MJ/tasks/velocity/velocity_env_cfg.py:386-389`；`terrain_edge_reached` 同理，
  `MJ/tasks/velocity/mdp/terminations.py:71-101`），否则会被当作失败惩罚。
* 单个 term 的当前值可读 `env.termination_manager.terminated` / `.time_outs` / `get_term(name)`
  （`:74-84`, `:113-114`）——奖励里做「活着」「别摔」判断就用它（`mdp.is_alive` /
  `mdp.is_terminated`，`MJ/envs/mdp/rewards.py:22-29`）。

---

### 1.5 `EventTermCfg`（四种 mode 的调用约定）

`MJ/managers/event_manager.py:141-183`；`EventMode = Literal["startup","reset","interval","step"]`（`:24`）

| 字段 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `func` / `params` | | | 签名固定为 `func(env, env_ids, **params)`，返回 `None`。 |
| `mode` | `EventMode` | 必填 | 触发时机，见下表。 |
| `interval_range_s` | `tuple[float,float] \| None` | `None` | 仅 `mode="interval"`：下次触发的间隔从 `[min,max]` 均匀采样（`:270-278`, `:325-331`）。**`interval` 模式下缺失会直接抛错**（`:406-410`）。 |
| `is_global_time` | `bool` | `False` | 仅 interval：True 时所有 env 共用同一个计时器，同时触发（`:314-321`）。 |
| `min_step_count_between_reset` | `int` | `0` | 仅 reset：两次触发之间至少间隔多少个 env step（`:344-367`）。0 = 每次 reset 都触发。 |

四种 mode 的 `env_ids` 实参（**最容易踩的点**）：

| mode | 何时 | 传给 func 的 `env_ids` | 代码 |
| --- | --- | --- | --- |
| `startup` | `load_managers()` 末尾一次 | `None`（表示全部） | `MJ/envs/manager_based_rl_env.py:356-357` → `event_manager.py:369-371` |
| `reset` | 每次 `_reset_idx(env_ids)` | **一定是具体 tensor**（上游已解析 None） | `manager_based_rl_env.py:586-590` → `event_manager.py:337-368` |
| `interval` | 每个 env step，按各自计时 | 到期的 `valid_env_ids`（tensor，可空） | `manager_based_rl_env.py:465-466` → `event_manager.py:322-333` |
| `step` | 每 env step，全部 env | `None` | `manager_based_rl_env.py:463-464` → `event_manager.py:334-336` |

> 因此自定义事件函数**第一行必须** `env_ids = resolve_env_ids(env, env_ids)`
> （`MJ/envs/mdp/events.py:44-55`）。`mode="reset"` 有硬断言 `env_ids is not None`
> （`event_manager.py:343`），而 `startup`/`step` 会传 `None`——两者都要兼容。

事件写 sim 的窗口期（`manager_based_rl_env.py:413-426` 的 docstring 说得很清楚）：
reset 事件在 `forward()` **之前**执行，随后统一 `sim.forward()`，所以事件写入的状态会被刷新并出现在
本步观测里；但**不要在同一个函数里「写状态」又「读派生量」**（`xpos/cvel/site_xpos` 还是旧的）。

---

### 1.6 `CurriculumTermCfg`

`MJ/managers/curriculum_manager.py:18-26` —— **只有 `func` / `params`，没有额外字段**。

调用约定（`:112-117`）：
```python
def compute(self, env_ids):
    for name, term_cfg in ...:
        state = term_cfg.func(self._env, env_ids, **term_cfg.params)   # env_ids 可为 slice(None)
        self._curriculum_state[name] = state                            # 只用于日志
```
* 调用时机非常早：`_reset_idx()` 的**第一行** `self.curriculum_manager.compute(env_ids=env_ids)`
  （`MJ/envs/manager_based_rl_env.py:582`），即**在 `sim.reset()` / reset 事件之前**。
  所以课程项能改「下一次 spawn 用的参数」（地形等级、指令范围），但改不了本步状态。
* 返回 dict 会被 log 成 `Curriculum/<term>/<key>`（`:95-110`），标量/0 维 tensor 均可。
* 没有 curriculum 时用 `NullCurriculumManager`（`:132-155`），所以代码里可以无脑调 `.compute()`。

---

### 1.7 `MetricsTermCfg`

`MJ/managers/metrics_manager.py:20-43`

| 字段 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `func` / `params` | | | 返回 `(num_envs,)`。 |
| `per_substep` | `bool` | `False` | True → 在 decimation 物理子步里每次都算（`compute_substep`，`:159-169`），报每控制步均值。**只有积分量（qpos/qvel/act）是新的，派生量（xpos/xforce/contact）是旧的**（docstring `:25-29`）。用来抓「一个控制步内发生的瞬时碰撞」非常有用（配合 `ContactSensorCfg.history_length`）。 |
| `reduce` | `"last"\|"max"\|"mean"\|"sum"` | `"mean"` | 回合聚合方式：`mean`=sum/step_count；`last`=最后一步（二值成功率）；`max`=回合峰值（比如最大落地冲击）；`sum`=累计。 |

* **metric 没有 weight、不乘 dt、不除以 episode 长度以外的东西**（docstring `:47-53`）。
* 日志键：`Episode_Metrics/<name>`（`:131-146`）。
* 加 metric 是「零风险」的：它不影响训练信号，只多一次前向。**强烈建议给每个新技能都加几个
  metric（腾空时间、峰值冲击力、跳跃高度）来验证奖励是否真的在起作用。**

---

### 1.8 `SceneEntityCfg`

`MJ/managers/scene_entity_config.py:61-265`

| 字段 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `name` | `str` | 必填 | `env.scene` 里的实体名（本仓库就叫 `"robot"`）。 |
| `{joint,body,geom,site,actuator,tendon,camera,light,material,texture,pair}_names` | `str \| tuple[str,...] \| None` | `None` | 名字或**正则**（如 `r".*hip.*"`）。 |
| `..._ids` | `list[int] \| slice` | `slice(None)` | id 列表或 `slice(None)`。 |
| `preserve_order` | `bool` | `False` | True 时按 `names` 给出的顺序排（**动作映射必须 True**，见 `WL/tasks/actions.py:53-59`）。 |

解析规则（`resolve()`，`:142-161`）：names 和 ids 二选一/都给（都给会校验一致性）；
只给 names 时由 `entity.find_joints(...)` 算出 ids，**若选中全部且顺序一致会被优化成 `slice(None)`**
（`:254-258`）。这带来一个陷阱：`asset_cfg.body_ids` 可能是 `slice(None)`，
`asset.data.body_link_pos_w[:, ids, :]` 就会返回**所有 body**——官方 `upright` 里专门为此写了判断
（`MJ/tasks/velocity/mdp/rewards.py:151-157`）：
```python
ids = asset_cfg.body_ids
if ids == [] or (asset_cfg.body_names is None and ids == slice(None)):
    return asset.data.root_link_quat_w          # 用根体
return asset.data.body_link_quat_w[:, ids, :].squeeze(1)
```
**照抄这个范式**，否则你的 `body_link_pos_w[:, ids]` 会莫名其妙变成 `(B, nbody, 3)`。

---

### 1.9 `CommandTermCfg` / `CommandTerm`

`MJ/managers/command_manager.py`

`CommandTermCfg`（`:23-45`，抽象基类，**不继承** `ManagerTermBaseCfg`）：

| 字段 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `resampling_time_range` | `tuple[float,float]` | 必填 | 每回合指令保持时长从 `[min,max]` 采样；`(1e9,1e9)` = 永不重采（play 用，见 `WL/tasks/env_cfg.py:178`）。 |
| `debug_vis` | `bool` | `False` | 是否画指令箭头。 |
| `build(env)` | 抽象方法 | — | 返回一个 `CommandTerm` 实例。 |

`CommandTerm` 提供的现成机制（`:48-176`）：
* `time_left`, `command_counter`, `metrics` 三个成员（`:56-59`）；
* `reset(env_ids)`：log 并清零 metrics → `_resample`（`:101-109`）；
* `compute(dt, env_ids=None)`：先 `_update_metrics()`，再扣计时器、到期者 `_resample`，
  最后 `_update_command(env_ids)`（`:111-134`）；
* 抽象方法三个：`_update_metrics` / `_resample_command(env_ids)` / `_update_command(env_ids)`；
* GUI 钩子：`create_gui(...)`（`:69-84`）、`apply_gui_reset(env_ids)`（`:89-94`）、
  `on_viewer_pause(paused)`（`:86-87`）。
* `command` 抽象属性返回 `(num_envs, cmd_dim)`（`:96-99`），reward 里用
  `env.command_manager.get_command(name)` 读（`MJ/envs/mdp/observations.py:91-94`）。
* `CommandTerm.reset` 里有硬断言 `assert isinstance(env_ids, torch.Tensor)`（`:102`），
  所以它拿到的永远是具体索引（`_reset_idx` 已经解析过 `None`）；自定义 `_resample_command`
  不要假设 `env_ids` 是 `slice`。

---

### 1.10 一个 `env.step()` 里的执行顺序（决定「谁能看见什么」）

`MJ/envs/manager_based_rl_env.py:387-507`：

```text
process_action                                              # :436
for _ in range(decimation):                                 # :438
    action_manager.apply_action(); scene.write_data_to_sim(); sim.step()
    scene.update(dt=physics_dt)      # ← 所有 sensor.update(physics_dt)，接触/滞空计时在这里累加  :443
    metrics_manager.compute_substep()
episode_length_buf += 1; common_step_counter += 1           # :447-448  ← state 缓存的 key 在这里变
termination_manager.compute()                               # :453
reward_manager.compute(dt=step_dt)                          # :457  ← 奖励在这里算
metrics_manager.compute()                                   # :458
event_manager.apply("step")  /  apply("interval")           # :463-466
_reset_idx(reset_env_ids)   # curriculum→sim.reset→scene.reset→reset事件→各 manager.reset   :469-473, :581-619
sim.forward()                                               # :479
command_manager.compute(dt=step_dt)                         # :483-489
sim.sense()                                                 # :491  ← **raycast / camera 只在这里刷新**
observation_manager.compute(update_history=True)            # :492
```

由此得到三条硬结论：
1. **奖励里读 raycast（`height_scan` / `TerrainHeightSensor`）永远是上一步的数据**（`sense()` 在
   `:491`，晚于奖励 `:457`）。一个控制步 = 10 ms 的滞后，通常可接受，但**reset 后第一步会是旧位置的数据**；
   要求实时性就把这类项放到 observation（观测在 `sense()` 之后算）。
2. **接触传感器（`ContactSensor`）的滞空/接触计时是 500 Hz 更新的**（`scene.update` 在子步里，`:443`），
   而 `found`/`force` 读的是当前 `sensordata`，因此在奖励里用接触量是**当步**的（只差一个物理子步）。
3. `_reset_idx` 里 curriculum 最先跑（`:582`），reset 事件在其后（`:586-590`），
   所以课程项影响的是「本次 reset 已经来不及了、下一次 reset 才生效」的参数（地形等级/指令范围）——
   与官方用法一致（`terrain_levels_vel` 直接改 `terrain.env_origins`，在下一次 spawn 生效）。

---

### 1.11 `EnvCfg` 顶层字段（本仓库相关的）

`MJ/envs/manager_based_rl_env.py:51-163`

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `decimation` | 必填 | 物理步/控制步比。 |
| `scene` | 必填 | `SceneCfg`（num_envs/spacing/terrain/entities/sensors/extent/spec_fn）。 |
| `observations` / `actions` / `rewards` / `terminations` / `commands` / `curriculum` / `metrics` / `recorders` | `{}` | 各 manager 的 term 字典。 |
| `events` | 含一条 `reset_scene_to_default` | **注意**：显式给 `events` 会**整体替换**默认值，所以要么自己包含 reset 项，要么依赖自己的 reset 事件（本仓库就是后者：`WL/tasks/env_cfg.py:205-235`）。 |
| `episode_length_s` | 0.0 | `max_episode_length = ceil(episode_length_s/step_dt)`（`:284-286`）。play 时常用 `1e9`。 |
| `is_finite_horizon` | `False` | True 时 time_out 不再 bootstrap（`MJ/rl/vecenv_wrapper.py:91-92`）。 |
| `auto_reset` | `True` | 默认原地重置。 |
| `scale_rewards_by_dt` | `True` | 见 §1.3。**本仓库为 False**。 |

---

## 2. `mjlab.envs.mdp` 现成函数清单

`MJ/envs/mdp/__init__.py:1-8` 把 `observations/rewards/terminations/events/curriculums/metrics/actions`
全部 `*` 导出，另外 `dr` 是子模块（要写 `mdp.dr.geom_friction`）。
`from mjlab.envs import mdp` 即可。

> **注意**：`mjlab.tasks.velocity.mdp` 又在其上 `from mjlab.envs.mdp import *`
> （`MJ/tasks/velocity/mdp/__init__.py:1`），所以在 velocity 任务里 `mdp.xxx` 能拿到两边的东西。
> 本仓库应该沿用 `from mjlab.envs import mdp` 的写法（`WL/tasks/rewards.py:12` 已经是这样）。

### 2.1 观测 `MJ/envs/mdp/observations.py`

| 函数 | 签名 | 返回 shape / 语义 | 复用性 |
| --- | --- | --- | --- |
| `base_lin_vel` | `(env, asset_cfg=SceneEntityCfg("robot"))` `:24-28` | `(B,3)` 根体线速度**机体系** | ⚠️ 本机器人 body 系是 x=横、y=上、z=后（`WL/tasks/state.py:126-131`），直接读会拿到错轴的量；用现有的 `obs.base_lin_vel`（`WL/tasks/observations.py:73-74`） |
| `base_ang_vel` | `(env, asset_cfg=...)` `:31-35` | `(B,3)` 机体系角速度 | 同上，本项目用 `state.attitude` |
| `projected_gravity` | `(env, asset_cfg=...)` `:38-43` | `(B,3)` 重力在机体系 | ⚠️ **本机器人不可直接用于「是否竖直」判断**，见 §4.6 的坑 |
| `joint_pos_rel` | `(env, biased=False, asset_cfg=...)` `:51-61` | `(B,n)` `q - q_default` | ✅ 直接用（可用 `biased=True` 加编码器偏置，配合 `dr.encoder_bias`） |
| `joint_vel_rel` | `(env, asset_cfg=...)` `:64-72` | `(B,n)` `dq - dq_default` | ✅ 直接用（现有 `WL/tasks/observations.py:85`） |
| `last_action` | `(env, action_name=None)` `:80-83` | `None`→`action_manager.action`；给名字→该项的 `raw_action` | ✅ 直接用 |
| `generated_commands` | `(env, command_name: str)` `:91-94` | `(B, cmd_dim)` | ✅ 直接用 |
| `builtin_sensor` | `(env, sensor_name)` `:102-106` | 内建传感器的 `data` | ✅（velocity 用它读 IMU：`MJ/tasks/velocity/velocity_env_cfg.py:77-86`） |
| `projected_gravity_from_sensor` | `(env, sensor_name)` `:109-122` | `-sensor.data`，需 `framezaxis` 型 sensor | 本仓库没有该 sensor，不用 |
| **`height_scan`** | `(env, sensor_name, offset=0.0, miss_value=None)` `:125-162` | `(B, F*N)` | ✅ 核心，详见 §3.3 |

`height_scan` 的实现（**逐行**，`:147-162`）：

```python
sensor: RayCastSensor = env.scene[sensor_name]
if miss_value is None: miss_value = sensor.cfg.max_distance
data = sensor.data
F, N = sensor.num_frames, sensor.num_rays_per_frame
B = data.distances.shape[0]
frame_z = data.frame_pos_w[:, :, 2:3]            # [B,F,1]  帧（body/site/geom）的世界 Z
hit_z   = data.hit_pos_w[..., 2].view(B, F, N)   # [B,F,N]
heights = (frame_z - hit_z - offset).view(B, F * N)         # ← 高度差 = 帧世界Z - 命中点世界Z - offset
miss_mask = data.distances < 0
return torch.where(miss_mask, torch.full_like(heights, miss_value), heights)
```

要点：
* 坐标系 = **世界 Z 方向的竖直净空**（不是沿射线方向的距离，也不是法向距离）。
* **不减去 base 高度**：它是「帧自身 Z − 地面 Z」，所以本身就已经是相对净空；
  帧选 `base_link` 时 ≈ 基座离地高度（随地形起伏变化）。平地上 ≈ 0.05。
* **不做归一化**：要归一化就在 `ObservationTermCfg.scale` 里乘 `1/max_distance`
  （官方就是这么干的：`MJ/tasks/velocity/velocity_env_cfg.py:105-110`）。
* 未命中（`distances<0`）填 `+max_distance`（正数），所以策略看到的是「很远/悬空」而不是 0。
* 多帧 sensor（F>1）按 **frame-major** 排列：`[f0_ray0 ... f0_rayN-1, f1_ray0 ...]`。

### 2.2 奖励 `MJ/envs/mdp/rewards.py`

| 函数 | 签名 | 语义 / 公式 | 复用性 |
| --- | --- | --- | --- |
| `is_alive` | `(env)` `:22-24` | `(~terminated).float()` | ✅ 已在用（`WL/tasks/rewards.py:98`） |
| `is_terminated` | `(env)` `:27-29` | `terminated.float()` | ✅ |
| `joint_torques_l2` | `(env, asset_cfg)` `:32-39` | `Σ actuator_force²` | ✅ |
| `joint_vel_l2` | `(env, asset_cfg)` `:42-47` | `Σ joint_vel²` | ✅ |
| `joint_acc_l2` | `(env, asset_cfg)` `:50-55` | `Σ joint_acc²` | ✅ |
| `action_rate_l2` | `(env)` `:58-65` | `Σ (a_t - a_{t-1})²`（**原始策略输出**） | ✅ |
| `action_acc_l2` | `(env)` `:68-78` | `Σ (a_t - 2a_{t-1} + a_{t-2})²` | ✅ |
| `joint_pos_limits` | `(env, asset_cfg)` `:81-96` | 软限位越界量（线性） | ✅（本机器人髋 `limited=false`，但 `soft_joint_pos_limits` 仍可用） |
| `posture`（类） | `__init__(cfg,env)` + `__call__(env, std, asset_cfg)` `:99-131` | `exp(-mean((q-q_def)²/std²))`，`std` 是 `{正则: 值}` 字典，构造期解析成 tensor | ✅ 想要「回默认站姿」就用它 |
| `electrical_power_cost`（类） | `:134-151` | `Σ max(τ·ω, 0)`（不惩罚回馈） | ✅ 可用来省电/抑制发热 |
| `flat_orientation_l2` | `(env, asset_cfg)` `:154-160` | `Σ projected_gravity_b[:, :2]²` | ⚠️ 同上，对本机器人轴系不成立 |

### 2.3 终止 `MJ/envs/mdp/terminations.py`

| 函数 | 签名 | 语义 | 复用性 |
| --- | --- | --- | --- |
| `time_out` | `(env)` `:19-21` | `episode_length_buf >= max_episode_length` | ✅ 必用，`time_out=True` |
| `bad_orientation` | `(env, limit_angle, asset_cfg)` `:24-34` | `acos(clamp(-pg_b[:,2])) > limit` | ❌ **本机器人不可用**（机体 y 才是世界 up，`pg_b[:,2]≈0` → 恒判死）。用现有的 `WL/tasks/terminations.py:14-21`（pitch/roll） |
| `root_height_below_minimum` | `(env, minimum_height, asset_cfg)` `:37-44` | `root_link_pos_w[:,2] < min` | ✅ 现有 `low_base` 就是它（`WL/tasks/terminations.py:24-26`） |
| `nan_detection` | `(env)` `:47-49` | 物理状态 NaN | ✅ 已在用 |

> **关于 `out_of_terrain_bounds`**：它**不在** `mjlab.envs.mdp` 里，而在
> `mjlab.tasks.velocity.mdp.terminations`（`MJ/tasks/velocity/mdp/terminations.py:32-68`），
> 使用时要显式
> `from mjlab.tasks.velocity.mdp.terminations import out_of_terrain_bounds`。
> 它对 `terrain_type="plane"` 直接返回全 False，所以可以无脑挂到任何任务上；
> 同模块还有 `terrain_edge_reached`（`:71-101`，「跑出子地形」= 成功，配 `time_out=True`）
> 和 `illegal_contact`（`:17-29`）。详见 §6.2。

### 2.4 事件 `MJ/envs/mdp/events.py`

| 函数 | 签名 | 语义 | 复用性 |
| --- | --- | --- | --- |
| `resolve_env_ids` | `(env, env_ids)` `:44-55` | `None → arange(num_envs)` | ✅ **自定义事件的必备第一行** |
| `randomize_terrain` | `(env, env_ids)` `:58-68` | reset 时随机换 (row,col) 子地形 → `terrain.randomize_env_origins` | ✅ play/eval 用（g1 就这么干：`MJ/tasks/velocity/config/g1/env_cfgs.py:172-176`） |
| `reset_scene_to_default` | `(env, env_ids)` `:71-108` | 所有实体回默认（含 env_origins 偏移） | ✅ 可以当「兜底 reset」 |
| `reset_root_state_uniform` | `(env, env_ids, pose_range, velocity_range=None, asset_cfg)` `:111-190` | 采样 `{x,y,z,roll,pitch,yaw}` 偏移 + `env_origins` 偏移，写根状态 | ✅ **高处落地的 spawn 就用它**（`pose_range={"z":(0.15,0.35)}`） |
| `reset_root_state_from_flat_patches` | `(env, env_ids, patch_name="spawn", pose_range=None, velocity_range=None, asset_cfg)` `:193-276` | 在地形的平坦 patch 上随机落点 | ✅ 生成地形时避免「spawn 在斜坡上」 |
| `reset_joints_by_offset` | `(env, env_ids, position_range, velocity_range, asset_cfg)` `:279-313` | 关节位置/速度加噪（自动 clip 到软限位） | ✅ |
| `push_by_setting_velocity` | `(env, env_ids, velocity_range, asset_cfg)` `:316-337` | 直接给根速度加采样增量（interval 扰动） | ✅ 现有 `push` 包了一层（`WL/tasks/events.py:63-66`） |
| `apply_external_force_torque` | `(env, env_ids, force_range, torque_range, asset_cfg)` `:340-383` | 写常量 wrench（**永不过期**，reset 模式） | ✅ 需要时用 |
| `apply_body_impulse`（类） | `__call__(env, env_ids, force_range, torque_range, duration_s, cooldown_s, asset_cfg, body_point_offset=None)` `:386-605` | 带 cooldown/sustain/expire 的瞬时冲量（`mode="step"`） | ✅ 进阶扰动 |

### 2.5 课程 `MJ/envs/mdp/curriculums.py`

| 函数 | 签名 | 语义 |
| --- | --- | --- |
| `reward_curriculum`（类） | `params={"reward_name":str, "stages":[{"step":int, "weight"?:float, "params"?:dict}]}` `:110-148` | 按 `env.common_step_counter` 分阶段改某个 **reward term 的 weight/params**（直接 mutate 解析后的 term_cfg，`:136`；下一条生效于下一次 `reward_manager.compute`）。stage 里除 `step`/`params` 外的键必须是 `RewardTermCfg` 的字段（`:55-59` 会校验） |
| `termination_curriculum`（类） | `params={"termination_name":str, "stages":[{"step":int,"params"?,"time_out"?}]}` `:151-187` | 同上，改终止项参数（例如逐步收紧能量阈值） |

> 这两个是「**改奖励/终止参数**」的通用工具，**不要**用它来改地形或指令——那要写专用课程项
> （§5.7）。

### 2.6 指标 `MJ/envs/mdp/metrics.py`

只有一个：`mean_action_acc(env) -> (B,)`（`:11-25`），`mean |a_t - 2a_{t-1} + a_{t-2}|`。
其余指标自己写（签名 `(env, **params) -> (B,)`）。

### 2.7 域随机化 `mdp.dr.*`（全部带 `@requires_model_fields(...)`）

`MJ/envs/mdp/dr/__init__.py:1-95` 导出清单（`Operation ∈ {"abs","scale","add",...}`，
`Distribution ∈ {uniform, log_uniform, gaussian, ...}`，见 `MJ/envs/mdp/dr/_types.py`）：

| 分组 | 函数 |
| --- | --- |
| geom | `geom_friction`, `geom_matid`, `geom_pos`, `geom_quat`, `geom_rgba`, `geom_size` |
| body | `body_com_offset`, `body_ipos`, `body_mass`, `body_pos`, `body_quat`, `pseudo_inertia` |
| joint/dof | `dof_armature`, `dof_damping`, `dof_frictionloss`, `encoder_bias`, `jnt_range`, `jnt_stiffness`, `joint_armature`, `joint_damping`, `joint_default_pos`, `joint_friction`, `joint_limits`, `joint_stiffness`, `qpos0` |
| site | `site_pos`, `site_quat` |
| tendon | `tendon_armature/damping/friction/frictionloss/stiffness` |
| camera/light/material/pair | `cam_*`, `light_*`, `mat_*`, `pair_friction` |
| actuator | `effort_limits`, `pd_gains` |

**通用参数约定**（以 `geom_friction` 为例，`MJ/tasks/velocity/velocity_env_cfg.py:241-250`）：
```python
EventTermCfg(
  mode="startup",                      # 大多数 dr 用 startup（每 env 固定一次）
  func=dr.geom_friction,
  params={
    "asset_cfg": SceneEntityCfg("robot", geom_names=()),   # 选中要随机的 geom
    "operation": "abs",                # abs=直接赋值；scale=乘；add=加
    "ranges": (0.3, 1.2),
    "shared_random": True,             # 同一 asset 内共享一个随机数
  },
)
```
`@requires_model_fields` 的作用：告诉 EventManager 需要 `sim.expand_model_fields(...)` 为这些字段
分配 per-world 内存，并在事件后重算派生常量（`MJ/managers/event_manager.py:116-138, 373-378, 427-434`）。
**自己写 dr 时如果改了 `mj_model` 的字段，必须加这个装饰器**，否则所有 env 会共享 world 0 的值。

对本机器人最值得加（现在完全没有 dr）：`dr.geom_friction`（轮-地摩擦）、`dr.body_mass`（机身/轮质量）、
`dr.body_com_offset`（机体重心）、`dr.dof_damping`、`dr.encoder_bias`、`dr.effort_limits`。

---

## 3. 传感器

### 3.1 通用基类

`MJ/sensor/sensor.py:21-34`：`SensorCfg` 只有 `name: str`（`prefixed_name` 默认同名）。
`Sensor.data` 是**带缓存的属性**（`:95-113`）：`reset()` / `update()` / sim 数据变更
（`scene.invalidate_sensor_caches` 挂在 `sim.add_data_listener` 上，`MJ/envs/manager_based_rl_env.py:212`）
都会使缓存失效。

取传感器实例有**两种等价写法**（`MJ/scene/scene.py:157-165` 的 `__getitem__` 同时查 sensors 和 entities）：
```python
sensor = env.scene["terrain_scan"]              # 推荐：和 mdp.height_scan 内部一致
sensor = env.scene.sensors["terrain_scan"]      # dict 形式，同样可以
```

### 3.2 `RayCastSensorCfg` + `GridPatternCfg` 全字段

`RayCastSensorCfg` — `MJ/sensor/raycast_sensor.py:360-435`

| 字段 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `name` | `str` | 必填 | 场景内唯一名。 |
| `frame` | `ObjRef \| tuple[ObjRef, ...]` | 必填 | 射线原点挂载的 body/site/geom；给 tuple 就是多帧（F>1）。`ObjRef(type=, name=, entity=)`，见 `MJ/sensor/builtin_sensor.py`。 |
| `pattern` | `GridPatternCfg \| PinholeCameraPatternCfg \| RingPatternCfg` | `GridPatternCfg()` | 射线图案。 |
| `ray_alignment` | `"base" \| "yaw" \| "world"` | `"base"` | **只影响方向**（原点永远是 frame 的真实位置，`:406-414`）：`base`=完全随机体转；`yaw`=只跟 yaw（忽略俯仰/横滚，高度图必选）；`world`=固定世界方向。 |
| `max_distance` | `float` | `10.0` | 超过则报 `-1`（`:796` 里 `masked_fill_(dist>max_distance, -1)`）。 |
| `exclude_parent_body` | `bool` | `True` | 排除帧所在 body（每帧独立，`:548-555`）。 |
| `include_geom_groups` | `tuple[int,...] \| None` | `(0,1,2)` | 只测这些 geom group；`None`=全部 6 组。内部转成 `vec6`，`-1`=包含、`0`=排除（`:38-52`）。**本机器人碰撞体在 group 3，所以 `(0,)` 或默认 `(0,1,2)` 都只打地形。** |
| `debug_vis` | `bool` | `False` | 是否画射线/命中点。 |
| `viz` | `VizCfg` | `VizCfg()` | `hit_color/miss_color/hit_sphere_color/hit_sphere_radius/show_rays/show_normals/normal_color/normal_length`（`:367-393`）。 |

`GridPatternCfg` — `MJ/sensor/raycast_sensor.py:55-109`

| 字段 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `size` | `(float,float)` | `(1.0,1.0)` | 网格 (x 长, y 宽)，米。 |
| `resolution` | `float \| (float,float)` | `0.1` | 射线间距（米），可 x/y 不同。 |
| `offset` | `(float,float)` | `(0,0)` | 网格中心在帧局部 XY 的偏移（会被 `ray_alignment` 旋转）。 |
| `direction` | `(float,float,float)` | `(0,0,-1)` | 帧局部射线方向（单位化后使用）。 |

**射线条数**（`:91-99`）：
```python
x = torch.arange(-size_x/2, size_x/2 + res_x*0.5, res_x)
y = torch.arange(-size_y/2, size_y/2 + res_y*0.5, res_y)
N = len(x) * len(y)      # 例如 size=(0.4,0.4), res=0.04 → 11×11 = 121
```
> 注意 `+res*0.5`：`size/res` 为偶数时正好 `n+1` 条，为奇数时 `n` 条。**配置前先手算一遍 N**，
> 因为观测维度会直接乘上去。

其余两种 pattern（备用）：
* `RingPatternCfg`（`:228-320`）：`rings=(Ring(radius,num_samples),...)`、`include_center`、`direction`；
  类方法 `RingPatternCfg.single_ring(radius=0.1, num_samples=8, include_center=True, direction=...)`
  （`:255-278`）——官方 `foot_height_scan` 就用它（`MJ/tasks/velocity/config/g1/env_cfgs.py:54`）。
  **对轮式机器人非常合适：每轮一个 frame + 单环 6~8 条射线 → 2×7=14 维就够算轮子离地高度。**
* `PinholeCameraPatternCfg`（`:112-225`）：`width/height/fovy`，或 `from_mujoco_camera(name)` /
  `from_intrinsic_matrix(m, w, h)`（深度相机式稠密采样），本任务不需要。

### 3.3 `RayCastData` 与数据读取

`MJ/sensor/raycast_sensor.py:326-357`（`TerrainHeightData` 在此基础上多一个 `heights`）：

| 字段 | shape | 含义 |
| --- | --- | --- |
| `distances` | `[B, N]`（`N = F * num_rays_per_frame`） | 沿射线距离；**`-1` = 未命中**。 |
| `normals_w` | `[B, N, 3]` | 命中点世界法向；未命中为 0。 |
| `hit_pos_w` | `[B, N, 3]` | 命中点世界坐标；未命中 = 射线原点。 |
| `pos_w` / `quat_w` | `[B,3]` / `[B,4]` | **第一个**帧的世界位姿（向后兼容用）。 |
| `frame_pos_w` / `frame_quat_w` | `[B,F,3]` / `[B,F,4]` | 所有帧的世界位姿（`height_scan` 用的是这个）。 |

实例属性：`num_frames`（`:606-609`）、`num_rays_per_frame`（`:611-614`）、`num_rays`（`:601-604`）。
预分配发生在 `initialize()`（`:559-568`），所以**构造期就能拿到正确 shape**。

> ⚠️ 数据只在 `sim.sense()` 时刷新（`MJ/sim/sim.py:534-553`）。见 §1.10 第 1 条。

### 3.4 `height_scan` 怎么配（本机器人的具体建议）

官方 velocity 是「1.6×1.0 m、0.1 m 分辨率、max_distance=5 m」（`MJ/tasks/velocity/velocity_env_cfg.py:46-55`）
——对 5.8 cm 腿长 + 3 cm 轮子的机器人，**这个尺度大了一个数量级**。建议：

```python
terrain_scan = RayCastSensorCfg(
    name="terrain_scan",
    frame=ObjRef(type="body", name="base_link", entity="robot"),
    ray_alignment="yaw",                 # 高度图必须 yaw（否则机器人一低头整张图就翻）
    pattern=GridPatternCfg(size=(0.40, 0.40), resolution=0.04),   # 11×11 = 121 条
    max_distance=1.0,                    # 本机器人 5 cm 高，1 m 足够；见下
    exclude_parent_body=True,
    include_geom_groups=(0,),            # 只打地形（机器人碰撞体是 group 3）
    debug_vis=False,
)

# 观测项：
"height_scan": ObservationTermCfg(
    func=mdp.height_scan,                # from mjlab.envs import mdp
    params={"sensor_name": "terrain_scan"},
    noise=Unoise(n_min=-0.01, n_max=0.01),   # ±1 cm（≈ 轮半径的 1/3）
    scale=1.0 / 1.0,                          # 1/max_distance
    clip=(-1.0, 1.0),
)
```

选择依据：
* **窗口 0.40 m ≈ 1.4 个机身长**：够看到前方一级台阶/坡面，又不至于把远处无关地形塞进观测。
* **分辨率 0.04 m**：比 5 mm 的台阶高一点，能分辨 2 cm 的台阶；121 维对 256-128-64 的 MLP 可接受。
  想更细就 `0.4/0.05`(9×9=81) 或 `0.4/0.025`(17×17=289，偏大)。
* `max_distance=1.0`：`height_scan` 会把「未命中」填成 `max_distance`，取太大会让"悬空"这一特征
  失去区分度（比如 5 m vs 真实 5 cm 净空——若 scale 用 1/5，所有高度都被压到 0.01 量级，等于没信息）。
* 想同时要「坡面法向」，直接用官方工具 `terrain_normal_from_sensors(env, ("terrain_scan",))`
  （`MJ/tasks/velocity/mdp/terrain_utils.py:86-123`，内部 `fit_terrain_normal` 做协方差特征分解，
  `:15-68`；点数自动降采样到 `max_points=32`），返回 `[B,3]` 世界法向。

### 3.5 `TerrainHeightSensorCfg`

`MJ/sensor/terrain_height_sensor.py:26-41`，继承 `RayCastSensorCfg`，只多一个字段：

| 字段 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `reduction` | `"min"\|"max"\|"mean"\|"none"` | `"min"` | 每帧内多条射线如何汇总成 1 个净空值。 |

数据：`sensor.data.heights`
* `reduction != "none"` → `[B, F]`（每帧一个标量）
* `reduction == "none"` → `[B, F, N]`

语义（`_compute_data`，`:58-95`）：
```python
heights = frame_z[...,None] - hit_z          # 世界 Z 净空
heights = where(backface, 0, heights)        # 射线打到 geom 背面（原点在地形内部）→ 0
heights = where(miss, (all_miss ? clamp(frame_z,0,max_distance) : max_distance), heights)
```
即「**该帧离地多少米**」。对轮式机器人，这是「轮子离地高度」的**首选**传感器：

```python
wheel_height = TerrainHeightSensorCfg(
    name="wheel_height_scan",
    frame=(ObjRef(type="body", name="wheel_link_1", entity="robot"),
           ObjRef(type="body", name="wheel_link_2", entity="robot")),
    ray_alignment="world",                       # 轮子自己会转（body 系会跟着滚），必须 world
    pattern=RingPatternCfg.single_ring(radius=0.03, num_samples=1, include_center=True),
    max_distance=0.3,
    exclude_parent_body=True,
    include_geom_groups=(0,),
    reduction="min",
)
# → sensor.data.heights: [B, 2]，单位 m，≈ 轮心离地高度（平地 ≈ 0.03）
```
> `ray_alignment="world"` 是关键：`wheel_link_*` 是滚动体，`base`/`yaw` 对齐会让射线方向随轮子转动；
> 轮心在轮轴上，射线向下打时要 `exclude_parent_body=True`。`reduction="min"` 取最近的地形点，
> 平地时 `heights ≈ 轮心离地高度`（不是轮底净空，差一个轮半径）。

### 3.6 `ContactSensorCfg` + `ContactMatch`（推荐用于「离地/触地」判断）

`ContactMatch` — `MJ/sensor/contact_sensor.py:68-87`

| 字段 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `mode` | `"geom"\|"body"\|"subtree"` | 必填 | 匹配的 MuJoCo 元素类型。`subtree` 匹配 body 及其所有后代。 |
| `pattern` | `str \| tuple[str,...]` | 必填 | 正则（`entity` 给定时在实体内展开）；`entity=None` 时当**字面 MuJoCo 名字**用。 |
| `entity` | `str \| None` | `None` | 限定在哪个实体里展开。 |
| `exclude` | `tuple[str,...]` | `()` | 排除名单（含正则元字符的按正则处理，`:536-548`）。 |

`ContactSensorCfg` — `MJ/sensor/contact_sensor.py:90-161`

| 字段 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `name` | `str` | 必填 | 场景名。 |
| `primary` | `ContactMatch` | 必填 | 被测量的元素（可展开成 P 个）。 |
| `secondary` | `ContactMatch \| None` | `None` | 只统计与它的接触；`None` = 任何接触都算。 |
| `fields` | `tuple[str,...]` | `("found","force")` | 取哪些量：`found/force/torque/dist/pos/normal/tangent`。只算请求的字段（省显存）。 |
| `reduce` | `"none"\|"mindist"\|"maxforce"\|"netforce"` | `"maxforce"` | 同一 primary 的多个同时接触如何压到 `num_slots` 个代表：`maxforce`=取最强；`netforce`=**合成一个净 wrench（恒为 1 槽）**。 |
| `num_slots` | `int` | `1` | 每个 primary 保留几个接触。**99% 的场景填 1**。 |
| `secondary_policy` | `"first"\|"any"\|"error"` | `"first"` | secondary 解析到多个名字时的策略（`any`=放弃过滤）。 |
| `track_air_time` | `bool` | `False` | 分配滞空/接触时长累加器（**需要 `fields` 里含 `"found"`**）。 |
| `global_frame` | `bool` | `False` | 把 `force/torque` 从接触系旋到世界系（需要 `fields` 含 `normal`+`tangent`，`:232-237`）。`netforce` 时隐含。 |
| `history_length` | `int` | `0` | 保留最近 H 个**物理子步**的 `force/torque/dist`（H 设成 `decimation` 正好覆盖一个控制步，用来抓瞬时碰撞）。 |
| `debug` | `bool` | `False` | 打印每个生成的 MuJoCo sensor（排查 pattern 展开）。 |

`ContactData` 字段（`:184-222`）——`P`=primary 数，`N = P * num_slots`（primary-major）：

| 字段 | shape | 含义 |
| --- | --- | --- |
| `found` | `[B, N]` | 0=无接触；>0=匹配到的接触数（**最便宜的触地判据**） |
| `force` / `torque` | `[B, N, 3]` | 接触系（`netforce`/`global_frame` 时是世界系） |
| `dist` | `[B, N]` | 穿透深度 |
| `pos` / `normal` / `tangent` | `[B, N, 3]` | 世界系；`normal` 由 primary 指向 secondary |
| `current_air_time` / `last_air_time` / `current_contact_time` / `last_contact_time` | `[B, P]` | 仅 `track_air_time=True`；**单位 s** |
| `force_history` / `torque_history` / `dist_history` | `[B,N,H,3]` / `[B,N,H,3]` / `[B,N,H]` | `history_length>0` 时；index 0 = 最新 |

时间与事件工具（**做跳跃的必备**）：
* `sensor.compute_first_contact(dt=env.step_dt)` → `[B,P]` bool，**本步内刚落地**（`:374-383`）
* `sensor.compute_first_air(dt=env.step_dt)` → `[B,P]` bool，**本步内刚离地**（`:385-394`）
* 计时更新逻辑（`:441-485`）：**每物理子步累加 `dt`**（`scene.update(physics_dt)`，500 Hz），
  「任一 slot 接触即算该 primary 接触」（`:456-459`）。

### 3.7 「两个轮子是否离地 / 是否触地」的推荐做法

**方案 A（首选，最省事）**：`ContactSensor` + `track_air_time`，primary 用两个轮的碰撞 geom。

```python
wheel_contact = ContactSensorCfg(
    name="wheel_ground_contact",
    primary=ContactMatch(
        mode="geom",
        pattern=("wheel_link_1_collision_0", "wheel_link_2_collision_0"),
        entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),   # 地形 body 名固定为 "terrain"
    fields=("found", "force"),
    reduce="netforce",          # 每轮一个净接触力，[B,2,3]，世界系
    num_slots=1,
    track_air_time=True,        # ← 关键：拿 current_air_time / compute_first_contact
)

# 在 reward/termination 里：
sensor = env.scene["wheel_ground_contact"]
d = sensor.data
contact = d.found > 0                                   # [B,2] bool（等于 >0 即触地）
airborne = ~contact.any(dim=1)                           # [B]   两轮都离地 = 腾空
air_time = d.current_air_time                            # [B,2] 秒
landed = sensor.compute_first_contact(dt=env.step_dt)    # [B,2] 本步刚落地
takeoff = sensor.compute_first_air(dt=env.step_dt)       # [B,2] 本步刚离地
impact = torch.linalg.vector_norm(d.force, dim=-1)       # [B,2] 牛顿（netforce）
```
注意：
* `secondary=ContactMatch(mode="body", pattern="terrain")` 在 **plane 和 generator 两种地形下都成立**
  ——因为两种地形的 body 都叫 `terrain`（`MJ/terrains/terrain_entity.py` 的 `_import_ground_plane`
  与 `MJ/terrains/terrain_generator.py` 的 `compile()`）；官方 g1 也是这么写的
  （`MJ/tasks/velocity/config/g1/env_cfgs.py:56-68`）。
* 用 `mode="geom"` 精确点名两个轮子，比 `mode="body"` 稳（`wheel_link_*` body 下还有 `wheel_motor_fixed`）。
* `reduce="netforce"` 给的是**世界系净力**，`|F|` 直接可当落地冲击用；不要再用 contact 系的 `force`
  做「竖直分量」之类的推断。
* `num_slots=1` 就够；`found` 的形状是 `[B, P*num_slots] = [B,2]`。

**方案 B（备用/交叉验证）**：`TerrainHeightSensor` 的轮心净空（§3.5）
`airborne = (heights[:, i] > wheel_radius + eps).all(dim=1)`。优点是连续、可微、不受接触求解器抖动
影响；缺点是 `sense()` 之后才刷新（奖励里滞后一步），且轮心不在轮子最低点（近似）。

**方案 C（最便宜，无传感器）**：`env.scene["robot"].data.root_link_pos_w[:, 2]` 与
「地形高度」比较。地形高度可以取 `height_scan` 的中心射线，或干脆用 `env.scene.env_origins[:,2]`
（生成地形时是 patch 原点高度，平坦区域内近似成立）。只建议做「跌落」终止，不建议做滞空奖励。

**方案 D**：`sensor.data.dist`（穿透深度）> 0 → 接触；`found` 与它基本等价但更快。

### 3.8 多 env 的 shape 约定汇总

| 数据 | shape | 备注 |
| --- | --- | --- |
| 任意 sensor 的输出 | 第一维恒为 `B = num_envs` | `initialize()` 时按 `data.nworld` 分配（`raycast_sensor.py:504,540-568`；`contact_sensor.py:288-335`） |
| `RayCastData.*` | `[B, F*N, ...]` | 见 §3.3 |
| `TerrainHeightData.heights` | `[B, F]` 或 `[B,F,N]` | §3.5 |
| `ContactData.found/dist` | `[B, N]`，`N=P*num_slots` | §3.6 |
| `ContactData.force/torque/pos/normal/tangent` | `[B, N, 3]` | |
| `ContactData.*_air_time/*_contact_time` | `[B, P]` | |
| `ContactData.*_history` | `[B, N, H, ...]` | |
| `mdp.height_scan(...)` | `[B, F*N]` | frame-major |
| reward/termination/metric 返回 | **必须 `(B,)`** | `MJ/managers/manager_base.py:124-130` |
| observation term 返回 | `[B, ...]` | 拼接后 `[B, Σdims]` |
| action | `[B, 6]` | `WL/tasks/env_cfg.py:165-173` |
| command | `[B, 3]` | `WL/tasks/commands.py:70` |

---

## 4. 现有 wheelleg 任务代码结构梳理

### 4.1 `state.py`：每步一次 FK 的共享缓存（**性能关键，新增项必须复用**）

`WL/tasks/state.py`

| 元素 | 位置 | 说明 |
| --- | --- | --- |
| `_CACHE_ATTR = "_wheelleg_state_cache"` | `:17` | 缓存挂在 **env 对象**上（不是全局），值是一个元组 `(key, dict)`。 |
| `invalidate(env)` | `:20-23` | `delattr` 掉缓存。**任何「瞬移机器人」的事件之后都必须调用**（现有 `reset_base` / `reset_joints` 就调了：`WL/tasks/events.py:48,60`）。 |
| `leg_joint_ids(env)` | `:26-39` | 4 个髋关节 id，顺序 `(A_L, E_L, A_R, E_R)`，带顺序校验；结果缓存在 `env._wheelleg_leg_ids`。 |
| `wheel_joint_ids(env)` | `:42-54` | 2 个轮关节 id，同上。 |
| `_compute(env)` | `:57-89` | **真正算的地方**（每控制步一次）。 |
| `_state(env)` | `:92-99` | `key = env.common_step_counter`；同 key 直接返回缓存。 |
| `legs_state(env)` | `:102-111` | 返回 `{L0, leg_angle, dL0, dleg_angle, pitch}`，全部 `(N,2)`（pitch 是 `(N,)`）。 |
| `attitude(env)` | `:114-122` | `{pitch, roll, pitch_rate, roll_rate, yaw_rate}`，全部 `(N,)`。 |
| `lin_vel_robot_frame(env)` | `:125-131` | `(N,3)`，重排成 `(forward, lateral, up)`。 |

`_compute` 缓存了 **10 个量**：
* `L0 (N,2)`、`leg_angle (N,2)`（= 腿局部角 + pitch，即 LQR 的 θ）、`dL0 (N,2)`、`dleg_angle (N,2)`
  —— 来自 `kinematics.leg_state`（`WL/tasks/kinematics.py:160-182`，用中心差分算 dL0/dangle，
  只需 3 次 FK 共 6 次 `leg_fk` 调用，而不是 2×2 Jacobian）；
* `pitch, roll, pitch_rate, roll_rate, yaw_rate (N,)` —— 来自 `kinematics.root_attitude`
  （`WL/tasks/kinematics.py:193-212`，注意本机器人 body 系 x=横/y=上/z=后，pitch=前向轴仰角）；
* `lin_vel (N,3)` —— `(-v_b.z, v_b.x, v_b.y)`。

**复用成本**：任何新 term 只要调 `legs_state() / attitude() / lin_vel_robot_frame()`，就**零额外计算**
（同一步内共享一个 dict）。门限是 `env.common_step_counter`，它只在 `step()` 里 +1
（`MJ/envs/manager_based_rl_env.py:448`），而 `reset()` 路径不会改它 —— 这就是为什么 reset 事件必须
`invalidate()`。

### 4.2 四个 MDP 模块的函数签名与实现要点

#### `observations.py`（14 项 / 35 维；docstring `WL/tasks/observations.py:1-24`）

| 函数 | 签名 → shape | 实现要点 |
| --- | --- | --- |
| `leg_angle` | `(env) → (N,2)` | `legs_state(env)["leg_angle"]` |
| `leg_angle_rate` | `(env) → (N,2)` | `...["dleg_angle"]` |
| `leg_length` | `(env) → (N,2)` | `L0 - NOMINAL_LEG_LENGTH`（米，cfg 里 `scale=100` → 厘米） |
| `leg_length_rate` | `(env) → (N,2)` | `...["dL0"]`（m/s） |
| `pitch` / `pitch_rate` / `roll` / `roll_delta` / `yaw_rate` | `(env) → (N,1)` | `attitude(env)[...].unsqueeze(-1)`；`roll_delta` 就是 `roll_rate` |
| `base_lin_vel` | `(env) → (N,3)` | `lin_vel_robot_frame`，顺序 `(forward, lateral, up)` |
| `joint_pos` | `(env) → (N,4)` | 4 个**髋**关节 `q - q_default`（轮角无界，故意排除） |
| `joint_vel` | `(env) → (N,6)` | `mdp.joint_vel_rel(env)`（6 个关节全给） |
| `last_action` | `(env) → (N,6)` | `mdp.last_action(env)` |
| `command` | `(env) → (N,3)` | `[2·vx, 1.5·wz, 100·(L0-l0_nom)]` —— **term 内部已经缩放**，所以 cfg 里不再给 `scale`（`WL/tasks/env_cfg.py:140-141`） |

#### `rewards.py`（14 项；`WL/tasks/rewards.py`）

| 函数 | 签名 → shape | 公式 / 要点 |
| --- | --- | --- |
| `track_forward_velocity` | `(env, std=0.35) → (N,)` `:20-25` | `exp(-[(vx-cmd)² + vy² + vz²]/std²)`；`std=0.35` |
| `track_yaw_rate` | `(env, std=0.5) → (N,)` `:28-37` | `exp(-[(wz-cmd)² + wp² + wr²]/std²)` |
| `track_leg_length` | `(env, std=0.006) → (N,)` `:40-44` | `exp(-(mean(L0)-cmd)²/std²)`；6 mm 的 std 对应 ±2σ≈12 mm |
| `leg_length_abs` | `(env) → (N,)` `:47-51` | `|mean(L0)-cmd|·100`，**线性项**：高斯在 2σ 外几乎平，靠它把策略拉回来 |
| `upright` | `(env, std=0.12) → (N,)` `:54-58` | `exp(-(pitch²+roll²)/std²)` |
| `roll_l2` / `pitch_l2` | `(env) → (N,)` `:61-73` | 平方惩罚（pitch 权重 -4.0，防"wheelie 平衡点"） |
| `leg_length_rate_l2` / `leg_angle_rate_l2` | `(env) → (N,)` `:76-83` | `Σ dL0²` / `Σ dangle²` |
| `joint_vel_l2` / `joint_torques_l2` / `action_rate_l2` / `alive` | `(env) → (N,)` | 直接转调 `mdp.*` |
| `keep_legs_symmetric` | `(env) → (N,)` `:102-107` | `(ΔL0)²·1e4 + (Δangle)²` —— **两条腿的差**，防"劈叉" |
| `nominal_leg_length` | `(env) → (N,)` `:110-111` | 常量项（调试用） |

#### `terminations.py`

| 函数 | 签名 → `(N,)` bool | 要点 |
| --- | --- | --- |
| `fallen` | `(env, limit_pitch=60°, limit_roll=60°)` `:14-21` | 用 `attitude`，**不是** `projected_gravity` |
| `low_base` | `(env, minimum_height=0.03)` `:24-26` | 转调 `mdp.root_height_below_minimum`（基座 z < 3 cm ≈ 趴地） |
| `chassis_contact` | `(env, sensor_name="body_ground_contact", min_force=2.0)` `:29-42` | 底盘 geom 与地形的净接触力 > 2 N → 摔 |
| `nan` | `(env)` `:45-46` | `mdp.nan_detection` |

#### `events.py`

| 函数 | 签名 | 要点 |
| --- | --- | --- |
| `reset_base` | `(env, env_ids, pose_range, asset_cfg)` `:23-48` | **不用** `reset_root_state_uniform`：因为它在 default body 系里施加 yaw（本机器人 body 系转了 90°，会变成 roll）；这里在世界系 yaw → `quat_mul(quat_yaw, default_quat)`，位置加 `env_origins`，速度清零，最后 `invalidate(env)` |
| `reset_joints` | `(env, env_ids)` `:51-60` | 髋/膝/轮全部回 `default_joint_pos`，速度 0，`invalidate` |
| `push` | `(env, env_ids, velocity_range)` `:63-66` | 包 `mdp.push_by_setting_velocity`，interval 扰动 |

### 4.3 `actions.py`：`WheelLegActionCfg` 的动作映射

`WL/tasks/actions.py:25-45`（Cfg） / `:48-133`（Term）

| 字段 | 默认 | 含义 |
| --- | --- | --- |
| `hip_names` | `(thigh_joint_1, thigh_joint_2, thigh_joint_4, thigh_joint_3)` | 顺序 = `LEGS` 的 `(A_L,E_L,A_R,E_R)` |
| `wheel_names` | `(wheel_joint_1, wheel_joint_2)` | |
| `actuator_names` | `hip_1,hip_2,hip_4,hip_3,wheel_1,wheel_2` | 顺序必须与 `hip_names+wheel_names` 对齐，构造函数里会校验（`：53-84`） |
| `hip_scale` | 0.35 | 满动作对应 `±0.35 rad` 的髋位置偏置 |
| `hip_kp` / `hip_kd` | 40.0 / 0.3 | **显式 PD**（通过 ctrl 力矩），kd 不能大（注释 `:36-39`：`kd < 2J/dt` 否则闭链颤振） |
| `wheel_scale` | 1.0 | 满动作 = 1 N·m 轮力矩（hub 峰値 3 N·m） |
| `joint_margin` | 0.02 | 髋目标被 clamp 到 `[lo+margin, hi-margin]` |

动作映射（`process_actions` `:108-115` / `apply_actions` `:117-127`）：
```text
a ∈ R^6，先 clamp 到 [-1,1]
髋：q_target = clamp(q_default + hip_scale * a[:4], q_lo, q_hi)
    tau_hip  = hip_kp*(q_target - q) - hip_kd*dq          (float64 计算)
轮：tau_wheel = wheel_scale * a[4:]
tau = clamp([tau_hip, tau_wheel], actuator_ctrlrange)      # 力矩限幅来自 XML ctrlrange
entity.set_joint_effort_target(tau, joint_ids)
```
> **跳跃设计的含义**：动作空间本身已经能产生 ±17 N·m 的髋力矩，**但它是位置 PD 跟踪**，
> 所以「蹬伸速度」主要受 `hip_scale`（每步目标偏移）和 PD 增益限制。想跳得更高，
> 要么在 cfg 里放大 `hip_scale`，要么在观测里给出足够快的相位信息（`dL0` 已有）。
> 这也意味着 `dL0` 是动作的**直接**函数（好优化），而不是像四足那样要靠足端力间接学。

### 4.4 `commands.py`：`WheelLegCommandCfg`

`WL/tasks/commands.py:34-62`（Cfg） / `:65-228`（Term）

| 字段 | 默认 | 含义 |
| --- | --- | --- |
| `entity_name` | `"robot"` | |
| `ranges.lin_vel_x` | `(-0.5, 0.5)` | m/s |
| `ranges.ang_vel_z` | `(-0.8, 0.8)` | rad/s |
| `ranges.leg_length` | `LEG_LENGTH_RANGE = (0.052, 0.070)` | m |
| `rel_standing_envs` | 0.2 | 该比例 env 被强制成「站立」（vx=wz=0, L0=标称） |
| `play_sequence` | `None` | `((duration_s, (vx,wz,L0)), ...)` 脚本化演示，**优先于 fixed_command** |
| `fixed_command` | `None` | play 固定设定点 |

三套机制：
1. **采样**（`_resample_command` `:92-112`）：均匀采样 3 维 + standing 覆盖。
2. **演示序列**（`_advance_sequence` `:134-144`）：所有 env 共用一个时钟，按 `env.step_dt` 推进，
   循环播放（`PLAY_SEQUENCE` 定义在 `WL/tasks/env_cfg.py:44-54`）。
3. **GUI**（`create_gui` `:158-213` + `compute` 覆写 `:215-228`）：Viser 里 3 个滑条 +
   "Enable joystick" 复选框 + "Stand" 按钮 + 只读回显；启用后**直接覆写 `_command[idx, i]`**。
   `compute()` 还顺手把 `_update_metrics` 之前的状态做了节流回显（每 5 步）。

`_update_metrics`（`:146-154`）把 3 个绝对误差累加到 `metrics` dict，回合结束时由
`CommandManager.reset` 报成 `Metrics/<term>/<key>`（`MJ/managers/command_manager.py:279-285`）。

### 4.5 `env_cfg.py` 的组装方式

`WL/tasks/env_cfg.py:57-337`，一个函数 `wheelleg_env_cfg(*, play, num_envs, dr_scale, demo)`：

```text
noise = (not play) and dr_scale > 0          # :74  一个开关控制所有观测噪声
actor_terms(14 项)  ──┐
critic_terms = actor + 无噪声 leg_length     # :150-158
actions      = {"wheelleg": WheelLegActionCfg(...)}          # :165-173
commands     = {"command": WheelLegCommandCfg(...)}          # :176-202
events       = reset_base / reset_joints (+ push_robot)      # :205-235
rewards      = 14 项                                          # :238-262
terminations = time_out/fallen/chassis_contact/low_base/nan   # :265-278
scene        = SceneCfg(num_envs, env_spacing=1.0, extent=2.0,
                        terrain=TerrainEntityCfg(terrain_type="plane"),
                        entities={"robot": ...},
                        sensors=(body_ground,))               # :293-300
sim          = nconmax=64, njmax=256, contact_sensor_maxmatch=64,
               timestep=0.002, integrator="implicitfast",
               cone="elliptic", impratio=10, iterations=20, ls_iterations=50  # :310-324
decimation=5, episode_length_s=20(play:1e9), scale_rewards_by_dt=False       # :325-327
```

`chassis_contact` 用的接触传感器（`:282-291`）：
```python
ContactSensorCfg(
  name="body_ground_contact",
  primary=ContactMatch(mode="geom", pattern=("base_link_collision_0",), entity="robot"),
  secondary=ContactMatch(mode="body", pattern="terrain"),
  fields=("force",), reduce="netforce", num_slots=1,
)
```

任务注册：`WL/tasks/__init__.py:27-41`，`Mjlab-WheelLeg` 与 `Mjlab-WheelLeg-Demo` 共用同一个
`wheelleg_env_cfg` 工厂，只是 `play/demo` 参数不同；新任务按同样方式 `register_mjlab_task(...)`
（签名见 `MJ/tasks/registry.py:22-40`，注意 **task_id 重复注册会抛错**）。

### 4.6 新增项应该写在哪 / 怎么复用缓存

#### 新增一个观测项

1. 在 `WL/tasks/observations.py` 加函数（签名 `(env, **kwargs) -> (N, k)`）；
2. 在 `env_cfg.py` 的 `actor_terms` / `critic_terms` 里加 `ObservationTermCfg`；
3. 需要传感器就在 `env_cfg.py` 的 `SceneCfg.sensors` 里加 cfg 并在 term 里按名字取；
4. 需要噪声就加 `noise=Unoise(...) if noise else None`（沿用现有开关）。

#### 新增一个奖励项

1. 在 `WL/tasks/rewards.py` 加函数（`(env, **params) -> (N,)`），**第一行就调 `legs_state/attitude/
   lin_vel_robot_frame`**，不要在函数里重算 FK；
2. `env_cfg.py` 的 `rewards` dict 里加 `RewardTermCfg(func=..., weight=..., params={...})`；
3. 若要跨步状态（如"上次峰值"、"相位机"），写成**类**：
   ```python
   class my_term:                          # 报名用 snake_case，实例化时签名固定
       def __init__(self, cfg, env):       # cfg: 该 term 的 RewardTermCfg
           self._buf = torch.zeros(env.num_envs, device=env.device)
           self.step_dt = env.step_dt
       def __call__(self, env, my_param: float) -> torch.Tensor:
           ...
       def reset(self, env_ids):           # 可选；env_ids 可能是 slice 或 tensor
           self._buf[env_ids] = 0.0
   ```
   参考官方 `MD/…` 里的 `posture`（`MJ/envs/mdp/rewards.py:99-131`）、`feet_swing_height`
   （`MJ/tasks/velocity/mdp/rewards.py:269-327`）、`reward_curriculum`（`MJ/envs/mdp/curriculums.py:110-148`）。

#### 新增一个终止项 / 事件 / 课程项

* 终止：`WL/tasks/terminations.py` + `TerminationTermCfg(func=..., params=..., time_out=?)`；
* 事件：`WL/tasks/events.py`，**第一行 `env_ids = resolve_env_ids(env, env_ids)`**，
  写完状态**必须 `invalidate(env)`**；
* 课程：新文件 `WL/tasks/curriculums.py`，签名 `(env, env_ids, **params) -> dict`，
  参考 §5.7 的写法。

#### 缓存扩展的两种正确姿势

**(a) 派生量 → 直接调用已有四个访问器**（推荐，零成本）：
```python
from .state import attitude, legs_state, lin_vel_robot_frame

def base_height(env) -> torch.Tensor:
    return env.scene["robot"].data.root_link_pos_w[:, 2:3]      # 不在缓存里，但只是一次索引

def leg_power(env) -> torch.Tensor:
    st = legs_state(env)
    return st["dL0"] * st["L0"]        # 复用缓存
```

**(b) 真需要新算的量 → 加进 `state._compute` 的返回 dict**：
```python
# WL/tasks/state.py 的 _compute() 末尾，返回 dict 里加：
"base_z": robot.data.root_link_pos_w[:, 2].float(),
"base_z_rate": robot.data.root_link_lin_vel_w[:, 2].float(),
"wheel_omega": robot.data.joint_vel[:, list(wheel_joint_ids(env))].float(),
```
这样 14+N 个项共享同一次计算。**注意**：
* 一旦加进 `_compute`，它的时间戳就是"本步第一次有人读缓存的那一刻"；
* 若在 `reset` 之后不 `invalidate`，你会拿到**上一个回合的数据**（这是本项目最容易埋的 bug）；
* `common_step_counter` 在 `step()` 中 +1（`MJ/envs/manager_based_rl_env.py:448`），
  在 `reset()` 里不变 —— 所以任何 reset 事件都必须 `invalidate`。

#### 一个必须知道的坑：本机器人的 `projected_gravity` 不能用

`root_link_quat_w = (0.7071, 0.7071, 0, 0)`（绕 x 转 90°，`WL/tasks/robot.py:18`），
所以机体系的 **y 轴**才是世界 up。于是：
* `asset.data.projected_gravity_b ≈ (0, -1, 0)`（平地）；
* `mdp.bad_orientation` 判 `acos(-pg_b[:,2])`，`-pg_b[:,2] ≈ 0` → `acos(0)=90°` → **恒判死**；
* `mdp.flat_orientation_l2` 判 `pg_b[:,:2]²`，会把 y 分量（真实的重力方向）漏掉。

**结论：竖直度/倾角一律走 `state.attitude()`（pitch/roll），不要用 `projected_gravity`。**
同理 `mdp.base_lin_vel` 返回的轴序也是错的，用 `obs.base_lin_vel`。

---

## 5. 5 个技能的候选 MDP 设计清单

> **权重刻度**：全部按本仓库的 `scale_rewards_by_dt=False`（每控制步），并与现有 14 项
> 保持同一量级（现有正向项 +0.3 ~ +4.0/步，惩罚项 -1e-3 ~ -5/步）。
> 每条都标注**必须先加的 metric**——先量出来再定权重，比拍脑袋稳。

### 5.0 公共准备（所有新技能共用）

#### 5.0.1 新增三个传感器（写进 `env_cfg.py` 的 `scene.sensors`）

```python
# WL/tasks/env_cfg.py（新增 import）
from mjlab.sensor import (
    ContactMatch, ContactSensorCfg, GridPatternCfg, ObjRef,
    RayCastSensorCfg, RingPatternCfg, TerrainHeightSensorCfg,
)

terrain_scan = RayCastSensorCfg(
    name="terrain_scan",
    frame=ObjRef(type="body", name="base_link", entity="robot"),
    ray_alignment="yaw",
    pattern=GridPatternCfg(size=(0.40, 0.40), resolution=0.04),   # 11x11 = 121 条
    max_distance=1.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),        # 机器人碰撞体在 group 3，只会打到地形
    debug_vis=False,
)

wheel_ground_contact = ContactSensorCfg(
    name="wheel_ground_contact",
    primary=ContactMatch(
        mode="geom",
        pattern=("wheel_link_1_collision_0", "wheel_link_2_collision_0"),
        entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),   # plane/generator 都叫 "terrain"
    fields=("found", "force"),
    reduce="netforce",      # 每轮 1 个净力，[B,2,3]，世界系
    num_slots=1,
    track_air_time=True,    # 腾空计时 + compute_first_contact/first_air
    history_length=5,       # = decimation，抓一个控制步内的冲击峰值
)

wheel_height_scan = TerrainHeightSensorCfg(     # 可选：连续的轮心净空
    name="wheel_height_scan",
    frame=(ObjRef(type="body", name="wheel_link_1", entity="robot"),
           ObjRef(type="body", name="wheel_link_2", entity="robot")),
    ray_alignment="world",                       # 轮子是滚动体，必须 world
    pattern=RingPatternCfg(rings=(), include_center=True),   # 只要 1 条中心射线
    max_distance=0.3,
    exclude_parent_body=True,
    include_geom_groups=(0,),
    reduction="min",
)
# scene = SceneCfg(..., sensors=(body_ground, terrain_scan, wheel_ground_contact))
```

> 每个 env 新增 121 条射线 × 32 env = 3872 条/步，对 BVH raycast 是小量；
> 但**别把 121 维直接塞进 actor 观测**——见 §5.8 的维度预算。

#### 5.0.2 建议加进 `state._compute()` 的三个量

```python
# WL/tasks/state.py::_compute() 的返回 dict 里追加（只加真正被多处用到的）
robot_vel_w = robot.data.root_link_lin_vel_w.to(torch.float64)
wheel_ids = list(wheel_joint_ids(env))
wheel_omega = robot.data.joint_vel[:, wheel_ids].to(torch.float64)
return {
    ...,
    "base_z": robot.data.root_link_pos_w[:, 2].float(),
    "base_vz": robot_vel_w[:, 2].float(),
    # 轮缘线速度（m/s），正方向需实测校准（见 §5.1 的 wheel_slip）
    "wheel_speed": (wheel_omega * 0.03).float(),
}
```

#### 5.0.3 通用工具（新文件 `WL/tasks/terrain_obs.py` 或直接放进 `state.py`）

```python
"""地形/腾空相关的共享量（全部复用 state 缓存，不重复算 FK）。"""
from __future__ import annotations

import torch

from .state import legs_state


def terrain_normal_w(env, sensor_names: tuple[str, ...] = ("terrain_scan",)) -> torch.Tensor:
    """世界系地形法向 [B,3]。注意：raycast 数据在 sense() 后才刷新，奖励里滞后 1 步。"""
    from mjlab.tasks.velocity.mdp.terrain_utils import terrain_normal_from_sensors
    return terrain_normal_from_sensors(env, sensor_names)      # [B,3] 单位向量，朝上


def airborne(env, sensor_name: str = "wheel_ground_contact") -> torch.Tensor:
    """两轮都离地 → [B] bool。"""
    found = env.scene[sensor_name].data.found        # [B, P*num_slots] = [B,2]
    return (found == 0).all(dim=1)


def air_time(env, sensor_name: str = "wheel_ground_contact") -> torch.Tensor:
    """[B] 腾空时长（两轮中最短的那条，保守），单位 s。"""
    t = env.scene[sensor_name].data.current_air_time  # [B,2]
    return t.min(dim=1).values


def leg_extension_speed(env) -> torch.Tensor:
    """[B] 双腿平均伸展速度 dL0（>0 = 伸长），复用 state 缓存。"""
    return legs_state(env)["dL0"].mean(dim=1)
```

---

### 5.1 技能 A：上斜坡（slope climbing）

**地形**：`terrain_type="generator"` + `hf_pyramid_slope`（金字塔坡，4 面都能上），
`curriculum=True`，`num_rows` 做难度。坡度用 `slope_range`（rise/run）：
`0.2 → 11°`、`0.5 → 27°`、`0.7 → 35°`。

```python
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.config import ROUGH_TERRAINS_CFG
from dataclasses import replace

def _slope_terrains():
    from mjlab.terrains import terrain_gen          # 需要 BoxFlat/HfPyramidSloped 的 cfg 类
    return TerrainGeneratorCfg(
        size=(2.0, 2.0),            # 子地形 patch 尺寸（本机器人 2 m 足够跑）
        border_width=2.0,
        num_rows=8,                 # 8 个难度等级
        curriculum=True,            # 每类地形一列，难度沿行递增
        sub_terrains={
            "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.2),
            "slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=0.8, slope_range=(0.15, 0.55),
                platform_width=1.0, border_width=0.25),
        },
        add_lights=True,
    )
```

| # | 项名 | func 签名草案 | 公式 | 建议 weight | 依赖 | 要点/坑 |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | `terrain_upright` | `terrain_upright(env, std: float = 0.15, sensor_names=("terrain_scan",)) -> (N,)` | `n_b = R(q)⁻¹·n_w`；`err = n_b[:,0]² + n_b[:,2]²`；`exp(-err/std²)` | **+1.0** | raycast 法向 + `root_link_quat_w` | **机体系 y 才是 up**，所以取 x、z 两个分量（不是 `[:, :2]`）。`sensor_names` 留成可配置（多传感器时 `fit_terrain_normal` 会合并点云）。平地时 n_b=(0,1,0) → err=0 ✅ |
| A2 | `slope_climb_rate` | `slope_climb_rate(env, v_ref=0.3, sensor_names=("terrain_scan",)) -> (N,)` | `grad = -n_xy/max(n_z,0.2)`（世界高度梯度）；`rate = v_w_xy·grad`；`clamp(rate,0)/v_ref` | **+0.5** | 法向 + `root_link_lin_vel_w` | `n_z` 下限 0.2（对应约 78°）防除零爆炸；只在「已经在爬」时给正号，不奖励倒着下坡 |
| A3 | `wheel_slip` | `wheel_slip(env, r=0.03, sensor_name="wheel_ground_contact") -> (N,)` | `slip_i = s_i·r·ω_i - v_fwd`；`Σ contact_i · slip_i²` | **-1.0** | 轮关节速度 + 接触 + `lin_vel_robot_frame` | 符号 `s_i = ±1` 必须实测（轮关节轴在 XML 里是负向，`urdf/.../robot.xml:54,92`）；建议先用 metric 打印 `r·ω` 与 `v_fwd` 的相关系数。`contact_i = (found_i > 0)` |
| A4 | `slope_speed_bonus` | `slope_speed_bonus(env, v_ref=0.4) -> (N,)` | `clamp(v_fwd, 0, v_ref)/v_ref · uphill`（`uphill = grad·v_w > 0`） | +0.3（可选） | 同 A2 | 与现有 `track_forward_velocity`（+2.0）重叠，**二选一即可**；重复加权会让策略为了奖励冲坡而放弃高度跟踪 |
| A5 | `foot_contact_ratio` | （metric，不是 reward）`(env, sensor_name) -> (N,)` | `(found>0).float().mean(dim=1)` | — | 接触 | 用来确认「上坡时是不是只有一个轮子着地」 |

**终止**：`time_out`、`fallen`（现有）、`low_base`、`chassis_contact`、
`out_of_terrain_bounds`（`time_out=True`，官方实现要求 generator 地形、plane 自动全 False：
`MJ/tasks/velocity/mdp/terminations.py:32-68`）、`terrain_edge_reached`（`time_out=True`，成功登顶：
`MJ/tasks/velocity/mdp/terminations.py:71-101`）。

**课程**：`terrain_levels`（§5.7-A）+ `command_vel`（vx 上限从 0.3 升到 0.5）。
**必加 metric**：`climb_rate`(mean)、`slope_deg`、`slip_mean`、`wheel_contact_ratio`(mean)。

---

### 5.2 技能 B：冲坡起飞（飞坡 / ramp launch）

**地形**：`hf_pyramid_slope`，坡度 `(0.3, 0.6)`，`platform_width` 调小（0.4）让坡顶更「尖」，
机器人以 0.3–0.5 m/s 冲上坡顶自然会腾空。也可以用 `hf_pyramid_slope_inv`（凹坑）做"先落再爬"。

| # | 项名 | func 签名草案 | 公式 | 建议 weight | 依赖 | 要点/坑 |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | `flight_bonus` | `flight_bonus(env, sensor_name="wheel_ground_contact", v_min=0.15, t_ref=0.20) -> (N,)` | `airborne · clamp(t_air/t_ref, 0, 1) · 1[v_fwd > v_min]` | **+1.0** | 接触(air_time) + 前向速度 | 不加 `v_min` 门控 → 策略学会原地蹦（机器人在平地也能弹 2-3 下）。`t_ref` 取 0.2 s（见 §0.2 的物理估计） |
| B2 | `takeoff_extension`（类） | `__call__(env, sensor_name, dL0_ref=0.8) -> (N,)` | 在**离地那一步**取过去 `k=3` 步的最大 `dL0`，`clamp(max/ dL0_ref, 0, 1)` | **+2.0** | `compute_first_air` + `legs_state` | 直接用「离地当步」的 `dL0` 会漏（那一步腿可能已在回缩）→ 必须缓存最近 3 步的 `dL0`。这是**唯一能真正教会机器人"蹬"的项** |
| B3 | `landing_impact` | `landing_impact(env, sensor_name="wheel_ground_contact", f_ref=12.0, cap=4.0) -> (N,)` | `clamp(Σ_i \|F_i\|·first_contact_i / f_ref, max=cap)` | **-0.5** | `force` + `compute_first_contact` | `f_ref` 先用 metric 量（`Episode_Metrics/impact_peak` 的 max）；太大会让策略不敢落地，太小无效。`cap` 防炸梯度 |
| B4 | `flight_level` | `flight_level(env, std=0.12) -> (N,)` | `airborne · exp(-(pitch²+roll²)/std²)` | **+0.5** | `attitude` | 只在空中生效，避免与地面 `upright` 重复；空中姿态用 pitch/roll 就够 |
| B5 | `wheel_spin_air` | `wheel_spin_air(env, w_ref=40.0) -> (N,)` | `airborne · mean((ω_wheel/w_ref)²)` | **-0.2** | `wheel_ids`+`joint_vel` | 空中轮子空转既浪费能量又说明策略在"找地";`w_ref` 取 40 rad/s（≈ 轮缘 1.2 m/s） |
| B6 | `landing_bounce`（类） | `__call__(env, sensor_name, window_s=0.25) -> (N,)` | 落地后 `window_s` 内**再次** `compute_first_air` → 1，否则 0 | **-1.0** | 接触 | 抑制"落地又弹"，与 B1 的滞空奖励天然对抗 |
| B7 | `touchdown_align` | `touchdown_align(env, std=0.25) -> (N,)` | `first_contact · exp(-(pitch²+roll²)/std²)` | +0.5（可选） | 接触 + `attitude` | 让机器人「以接近水平的姿态落地」；std 要放宽（落地瞬间 pitch 抖） |

**终止**：`fallen`、`low_base`（**阈值降到 0.02**，落地压缩会短暂压低基座）、
`chassis_contact`（保留，趴地=失败）、`out_of_terrain_bounds`。
**必加 metric**：`air_time`(max)、`impact_peak`(max)、`takeoff_dL0`(max)、`flight_count`(sum)。

---

### 5.3 技能 C：原地跳跃（hop in place）

**指令扩展**：把 `WheelLegCommandCfg.Ranges` 加一维 `hop_height`，`_command` 变成 `(N,4)`。
```python
@dataclass
class Ranges:
    lin_vel_x: tuple[float, float] = (-0.5, 0.5)
    ang_vel_z: tuple[float, float] = (-0.8, 0.8)
    leg_length: tuple[float, float] = LEG_LENGTH_RANGE
    hop_height: tuple[float, float] = (0.0, 0.020)      # 新增：目标跳跃高度 (m)

# —— WheelLegCommandCfg 的字段（与 Ranges 同级）——
rel_hop_envs: float = 0.3      # 30% 的 env 被要求起跳，其余 hop_h=0
```
> 同步要改的地方：`_resample_command`（多采样一维 + standing 时 hop=0）、
> `obs.command`（`WL/tasks/observations.py:92-98` 的 `torch.stack([...])` 加一项，
> 建议 `1000*(hop_h)` 的尺度）、GUI 的 `axes` 列表、`_update_metrics`。
> **模型输入维度会变，旧 checkpoint 不兼容。**

| # | 项名 | func 签名草案 | 公式 | 建议 weight | 依赖 | 要点/坑 |
| --- | --- | --- | --- | --- | --- | --- |
| C1 | `hop_apex`（类） | `__call__(env, command_name="command", h_std=0.006) -> (N,)` | 记录腾空期 `h = max(base_z) - base_z_takeoff`，在落地那步：`exp(-((h - h_cmd)/h_std)²)`（`h_cmd=0` 时乘 0） | **+2.0** | `base_z` + 接触 + command[:,3] | 只在落地时给一次稀疏奖励，**信号极稀**；必须与 C2/C3 一起用。`h_std` 取 6 mm（目标 2 cm 的 1/3） |
| C2 | `hop_phase`（类，核心） | `__call__(env, command_name="command") -> (N,)` | 见下方状态机 | **+1.5**（合计） | `legs_state` + 接触 + command | **必须写成类**（跨步状态）。相位超时要强制回 IDLE，否则会卡死在一个相位里 |
| C3 | `leg_extension_impulse` | `leg_extension_impulse(env, dL0_ref=0.8) -> (N,)` | `clamp(dL0_mean, 0, dL0_ref)/dL0_ref · grounded · hop_cmd>0` | **+1.0** | `legs_state` | 与 C2 的 EXTEND 相位重叠；如果 C2 已经写好，这一项可以省 |
| C4 | `air_posture` | 同 B4 `flight_level` | `airborne · exp(-(pitch²+roll²)/std²)` | +0.5 | `attitude` | 空中不要用 `upright`（地面项）重复 |
| C5 | `leg_stroke_use` | `leg_stroke_use(env, contact_window=0.15) -> (N,)` | 落地后 `window` 内：`clamp((L0_nom - mean(L0))/stroke_ref, 0, 1)`，`stroke_ref=0.008` | **+1.5** | 接触 + `legs_state` | 教「用腿的行程缓冲」，而不是靠轮子硬砸。`stroke_ref` 取实际可用行程的一半 |
| C6 | `landing_settle`（类） | `__call__(env, window_s=0.5, v_std=0.15, a_std=0.1) -> (N,)` | 落地后 `window_s` 内每步：`exp(-(vxy²+vz²)/v_std²)·exp(-(pitch²+roll²)/a_std²)` | **+1.0** | 接触 + `attitude` + `lin_vel` | 「落地后 0.5 s 稳定」，见 §5.5 的同一个 helper（可共用） |
| C7 | `double_bounce` | 同 B6 | 窗口内再次离地 → 1 | -1.0 | 接触 | |
| C8 | `leg_length_rate_l2`（现有） | | `Σ dL0²` | **从 -0.2 改到 -0.05** | | 现在的 -0.2 会**直接压制蹬伸速度**（dL0=0.8 时惩罚 -0.2*0.64*2 ≈ -0.26/步，而 C3 只给 +1.0），跳跃任务必须放松 |

`hop_phase` 状态机（**可直接改用**）：

```python
class hop_phase:
    """下蹲蓄力 → 蹬伸 → 腾空 → 落地 的分阶段塑形。

    相位机只在 hop_cmd > 0 的 env 上运转；其余 env 恒为 IDLE，奖励 0。
    """
    IDLE, CROUCH, EXTEND, AIR, LAND = 0, 1, 2, 3, 4

    def __init__(self, cfg, env):
        n = env.num_envs
        self._phase = torch.full((n,), self.IDLE, dtype=torch.long, device=env.device)
        self._t = torch.zeros(n, device=env.device)          # 相位内计时（秒）
        self.step_dt = env.step_dt
        self._nominal = 0.05843                              # kinematics.NOMINAL_LEG_LENGTH
        self._crouch_timeout = 0.35
        self._extend_timeout = 0.15
        self._air_timeout = 0.60
        self._land_timeout = 0.40

    def __call__(self, env, command_name: str = "command",
                 w_crouch: float = 0.6, w_extend: float = 0.9) -> torch.Tensor:
        from .state import legs_state
        from .terrain_obs import airborne           # §5.0.3

        cmd = env.command_manager.get_command(command_name)
        want_hop = cmd[:, 3] > 0.002
        st = legs_state(env)
        L0 = st["L0"].mean(dim=1)                   # [B]
        dL0 = st["dL0"].mean(dim=1)                 # [B]
        air = airborne(env)                         # [B] bool

        reward = torch.zeros(env.num_envs, device=env.device)
        self._t += self.step_dt

        # --- IDLE → CROUCH
        idle = (self._phase == self.IDLE) & want_hop
        self._phase = torch.where(idle, torch.full_like(self._phase, self.CROUCH), self._phase)
        self._t = torch.where(idle, torch.zeros_like(self._t), self._t)

        # --- CROUCH：奖励下蹲深度（蹲到标称 - 6 mm 满分）
        crouch = self._phase == self.CROUCH
        depth = torch.clamp((self._nominal - L0) / 0.006, 0.0, 1.0)
        reward += crouch.float() * w_crouch * depth
        to_extend = crouch & (depth > 0.8)
        to_extend |= crouch & (self._t > self._crouch_timeout)     # 超时也进下一相
        self._phase = torch.where(to_extend, torch.full_like(self._phase, self.EXTEND), self._phase)
        self._t = torch.where(to_extend, torch.zeros_like(self._t), self._t)

        # --- EXTEND：奖励伸展速度（0.8 m/s 满分）
        extend = self._phase == self.EXTEND
        reward += extend.float() * w_extend * torch.clamp(dL0 / 0.8, 0.0, 1.0)
        to_air = extend & (air | (self._t > self._extend_timeout))
        self._phase = torch.where(to_air, torch.full_like(self._phase, self.AIR), self._phase)
        self._t = torch.where(to_air, torch.zeros_like(self._t), self._t)

        # --- AIR → LAND（落地这一相由 C1/C5/C6 负责给分，这里只推进相位）
        in_air = self._phase == self.AIR
        to_land = in_air & (~air | (self._t > self._air_timeout))
        self._phase = torch.where(to_land, torch.full_like(self._phase, self.LAND), self._phase)
        self._t = torch.where(to_land, torch.zeros_like(self._t), self._t)

        # --- LAND → IDLE
        land = self._phase == self.LAND
        to_idle = land & ((~want_hop) | (self._t > self._land_timeout))
        self._phase = torch.where(to_idle, torch.full_like(self._phase, self.IDLE), self._phase)
        self._t = torch.where(to_idle, torch.zeros_like(self._t), self._t)

        return reward

    def reset(self, env_ids):
        self._phase[env_ids] = self.IDLE
        self._t[env_ids] = 0.0
```
坑：
* `reset(env_ids)` 的 `env_ids` 可能是 `slice(None)` 或 tensor，两种都要能索引（`MD` 里的类都是这么写的，
  见 `MJ/tasks/velocity/mdp/rewards.py:324-327`）。
* 相位机的 reward 与 C1/C5/C6 会叠加，**总权重不要超过 +5/步**，否则会盖过 `track_*`。
* 一定要配 metric 看每个相位的停留步数，否则相位机悄悄卡死你也不知道。

---

### 5.4 技能 D：前进中跳跃（跨沟 / gap crossing）

**地形**：需要「一条沟」。现成的 `BoxSteppingStonesTerrainCfg`（`MJ/terrains/primitive_terrains.py:1164`）
和 `BoxNarrowBeamsTerrainCfg`（`:1357`）尺度都不合适（默认石块 0.4–0.8 m）。两个方案：

**方案 1（推荐，最省事）**：把 stepping stones 缩小到本机器人尺度
```python
"gaps": terrain_gen.BoxSteppingStonesTerrainCfg(
    proportion=1.0,
    size=(2.0, 2.0),
    stone_size_range=(0.12, 0.20),      # 石块 12-20 cm，比机身(≈28cm)略小
    stone_distance_range=(0.02, 0.06),  # 名义间距（gap 随难度增大，见该类 docstring）
    stone_height=0.02,
    stone_height_variation=0.0,
    stone_size_variation=0.0,
    displacement_range=0.0,
    floor_depth=0.30,                   # 掉下去的深度，配合 fell_into_gap 终止
    platform_width=0.5,
    border_width=0.2,
),
```

**方案 2（精确控制沟宽）**：自己写 `SubTerrainCfg` 子类，直接往 `spec.body("terrain")` 加 box
（照抄 `MJ/terrains/primitive_terrains.py` 里 `BoxFlatTerrainCfg:41` 的写法），
在 patch 中间留一条宽 `gap_w` 的槽。**推荐方案 2**，因为「沟宽」是这个技能唯一的难度轴，
必须能被课程线性调制（`difficulty: float` 参数就是行号归一化值，见 `SubTerrainCfg.function`）。

| # | 项名 | func 签名草案 | 公式 | 建议 weight | 依赖 | 要点/坑 |
| --- | --- | --- | --- | --- | --- | --- |
| D1 | `airborne_track_vel` | `airborne_track_vel(env, command_name="command", std=0.25) -> (N,)` | `airborne · exp(-((v_fwd - vx_cmd)² + v_lat²)/std²)` | **+1.5** | 接触 + `lin_vel_robot_frame` + command | 只在空中加重速度跟踪；与地面 `track_forward_velocity`（+2.0）叠加后总权重别超 +4 |
| D2 | `gap_progress`（类） | `__call__(env, v_ref=0.3) -> (N,)` | `clamp(Δs/v_ref·dt, 0, 1)`，`Δs = (pos_xy - spawn_xy)·fwd0_w` | **+1.0** | spawn 时记录的 `fwd0_w` | 方向必须在 `reset(env_ids)` 里用**当时**的 yaw 采样一次（**不要**用 `data.heading_w`，本机器人 `forward_vec_b=(1,0,0)` 是横轴，`MJ/entity/entity.py:834`）。世界系前进方向用 `quat_rotate(quat, (0,0,-1))`（`WL/tasks/kinematics.py:200` 的 `root_attitude` 就是这么定义的） |
| D3 | `landing_continue`（类） | `__call__(env, window_s=0.20, std=0.3) -> (N,)` | 落地后 `window` 内 `exp(-(v_fwd - vx_cmd)²/std²)` | +0.5 | 接触 + command | 「落地后继续跑」，不是「落地即停」 |
| D4 | `wheel_brake_air` | 同 B5 `wheel_spin_air` | `airborne·mean((ω/w_ref)²)` | -0.2 | 轮速 | 空中不要靠轮子减速（物理上也做不到，只会浪费） |
| D5 | `gap_success`（类） | `__call__(env, gap_len=0.10, tol=0.05) -> (N,)` | 首次跨过 `spawn + gap_len` → 一次性 +1，然后锁存 | +1.0（一次性） | spawn 位置 | 一次性奖励用「锁存 flag + `reset` 清零」实现；否则会被反复刷 |
| D6 | `fell_into_gap`（终止） | `(env, min_z=-0.10, asset_cfg=...) -> (N,)` | `root_link_pos_w[:,2] - env_origins[:,2] < min_z` | `time_out=False` | env_origins | 用**相对 env_origins 的高度**，否则生成地形（patch 原点 z 各不相同）会误判 |

**终止**：`fell_into_gap`（失败）、`fallen`、`out_of_terrain_bounds`（time_out=True）、`time_out`。
**必加 metric**：`gap_crossed`(last)、`air_time_at_gap`(max)、`vx_at_landing`(mean)。

---

### 5.5 技能 E：高处落地保持稳定（drop landing）

**spawn 高度用 reset 事件写**。不要用 `reset_root_state_uniform` 的 `roll/pitch`
（它把欧拉角施加在 **default body 系**，本机器人 body 转了 90°，见 `WL/tasks/events.py:1-7` 的注释）。
在现有 `reset_base` 上加一个 `z_range` 与可选速度：

```python
# WL/tasks/events.py  （新增，不改既有函数）
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

def reset_base_drop(
    env,
    env_ids: torch.Tensor | None,
    pose_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """世界系 yaw + 指定下落高度；其余姿态保持竖直（避免 body 系欧拉角把机器人放倒）。"""
    from mjlab.envs.mdp.events import resolve_env_ids
    from .state import invalidate

    env_ids = resolve_env_ids(env, env_ids)
    asset = env.scene[asset_cfg.name]
    n = len(env_ids)
    default = asset.data.default_root_state[env_ids].clone()

    def sample(key: str) -> torch.Tensor:
        lo, hi = pose_range[key]
        return torch.empty(n, device=env.device).uniform_(lo, hi)

    yaw = sample("yaw")
    quat_yaw = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
    quat = quat_mul(quat_yaw, default[:, 3:7])
    pos = default[:, 0:3] + torch.stack([sample("x"), sample("y"), sample("z")], dim=-1)
    pos = pos + env.scene.env_origins[env_ids]          # pose_range["z"] 是"离地额外高度"
    root_state = torch.cat([pos, quat, torch.zeros(n, 6, device=env.device)], dim=-1)
    asset.write_root_state_to_sim(root_state.to(torch.float32), env_ids=env_ids)
    invalidate(env)                                     # ← 必须
```

```python
# env_cfg.py
"reset_base": EventTermCfg(
    func=reset_base_drop,
    mode="reset",
    params={"pose_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02),
                           "z": (0.15, 0.35), "yaw": (-math.pi, math.pi)}},
),
```

> 落地高度 0.15–0.35 m 对 5 cm 高的机器人 ≈ 3–7 个身长，自由落体 `t = sqrt(2h/g)` ≈ 0.17–0.27 s，
> 冲击速度 `v = sqrt(2gh)` ≈ 1.7–2.6 m/s。**这个速度远超轮子正常工况**，所以必须靠腿的行程
> （18 mm）+ PD 柔顺吸收；`hip_kp=40` 对应的等效刚度偏硬，可能需要在 drop 任务里下调。

| # | 项名 | func 签名草案 | 公式 | 建议 weight | 依赖 | 要点/坑 |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | `impact_peak` | `impact_peak(env, sensor_name="wheel_ground_contact", f_ref=15.0, cap=5.0) -> (N,)` | `peak_i = max_H ‖F_i(t-H:t)‖`；`clamp(Σ_i peak_i · first_contact_i / f_ref, max=cap)` | **-0.5** | `force_history` + `compute_first_contact` | 用 `force_history`（`history_length=decimation`）在 H 维上取最大值，否则会漏掉 2 ms 的冲击尖峰。`f_ref` 先由 metric `impact_peak` 标定 |
| E2 | `landing_compression` | `landing_compression(env, window_s=0.10, stroke_ref=0.008) -> (N,)` | 落地后 `window` 内 `clamp((L0_nom - L0_mean)/stroke_ref, 0, 1)` | **+1.5** | 接触 + `legs_state` | 「用腿缓冲」，与 E3 一起把"硬砸"和"腿不用"都排除 |
| E3 | `post_landing_settle`（类） | `__call__(env, window_s=0.50, v_std=0.12, a_std=0.10) -> (N,)` | 落地后 50 步内每步：`exp(-(vxy²+vz²)/v_std²)·exp(-(pitch²+roll²)/a_std²)` | **+1.5** | 接触 + `attitude` + `lin_vel` | 这是「0.5 s 稳定窗口」的主体；窗口用 `_t[env] += step_dt` 实现，`reset` 清零；**vz 的 std 要比 vxy 大**（竖直方向天然在抖） |
| E4 | `no_bounce` | 同 B6 | 窗口内再次离地 → 1 | -1.0 | 接触 | |
| E5 | `touchdown_attitude` | `touchdown_attitude(env, std=0.30) -> (N,)` | `first_contact · (pitch²+roll²)` | -0.5 | 接触 + `attitude` | 触地瞬间别歪。std 放宽到 0.3（17°）再平方，避免对正常抖动过敏 |
| E6 | `leg_overload` | `leg_overload(env, tau_ref=6.0) -> (N,)` | `clamp(max \|τ_hip\|/tau_ref - 1, 0)` 或用 `mdp.joint_torques_l2` | -0.1 ~ -5e-4 | `actuator_force` | 保护电机（额定 6 N·m，峰値 17）；现有 `joint_torques_l2`（-5e-4）已够 |

**终止**：`fallen`（**放宽**：落地瞬间 pitch 可能到 30–40°，建议 `limit_pitch=70°`）、
`chassis_contact`（必须保留：底盘砸地=失败）、`low_base`（**删掉或降到 0.02**：
落地压缩时基座会短暂 < 3 cm，现有 0.03 会误杀）、`nan`、`time_out`。
**必加 metric**：`impact_peak`(max)、`air_time`(max)、`settle_ok`(last)、`L0_min_at_landing`(max 的负值)。

**课程**：把 `pose_range["z"]` 从 (0.05,0.10) 分阶段升到 (0.25,0.45)——用 `reward_curriculum`
不行（它只改 reward/termination），需要写一个 `event_curriculum` 类课程项，或者（更简单）
让 **reset 事件自己读 `env.common_step_counter`** 决定高度区间：
```python
def reset_base_drop(env, env_ids, pose_range, asset_cfg=_DEFAULT_ASSET_CFG):
    k = env.common_step_counter
    lo, hi = (0.05, 0.10) if k < 20000 else ((0.10, 0.20) if k < 60000 else (0.20, 0.35))
    ...
```
这是 mjlab 里最常见的「隐式课程」写法（官方 `terrain_levels_vel` 之外都这么干）。

---

### 5.6 终止项汇总（5 个技能通用）

```python
# WL/tasks/terminations.py 追加
import torch

def fell_into_gap(env, min_z: float = -0.10, asset_cfg=SceneEntityCfg("robot")) -> torch.Tensor:
    """相对 env_origins 的高度低于 min_z → 掉进沟里（失败）。"""
    asset = env.scene[asset_cfg.name]
    rel_z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return rel_z < min_z


def long_air(env, sensor_name: str = "wheel_ground_contact", max_air_s: float = 1.0) -> torch.Tensor:
    """长时间下坠（腾空超过 max_air_s）→ 认为已经飞出地形。"""
    t = env.scene[sensor_name].data.current_air_time       # [B,P]
    return (t > max_air_s).all(dim=1)


def flipped(env, limit_pitch=math.radians(80.0), limit_roll=math.radians(80.0)):
    """比现有 fallen 更宽的翻转判据（落地瞬间用）。"""
    att = attitude(env)
    return (torch.abs(att["pitch"]) > limit_pitch) | (torch.abs(att["roll"]) > limit_roll)
```

配置示例（drop 任务）：
```python
# 注意：out_of_terrain_bounds / terrain_edge_reached 在 velocity 任务里，不在 mjlab.envs.mdp
from mjlab.tasks.velocity.mdp.terminations import out_of_terrain_bounds

terminations = {
    "time_out":      TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
    "flipped":       TerminationTermCfg(func=term.flipped),
    "low_base":      TerminationTermCfg(func=term.low_base, params={"minimum_height": 0.02}),
    "chassis_hit":   TerminationTermCfg(func=term.chassis_contact, params={"min_force": 2.0}),
    "nan":           TerminationTermCfg(func=term.nan),
    "out_of_bounds": TerminationTermCfg(func=out_of_terrain_bounds, time_out=True),
}
```
> `out_of_terrain_bounds` 只对 `terrain_type="generator"` 有效，plane 地形直接返回全 False
> （`MJ/tasks/velocity/mdp/terminations.py:41-47`），可以无脑挂上。
> 边界的计算包含 `border_width`（`:62-66`），所以课程升级到边界时不会误杀。

---

### 5.7 课程（`CurriculumTermCfg` 写法草案）

#### A. 地形等级课程（照搬官方思路，但要改「进度」的度量）

官方 `terrain_levels_vel`（`MJ/tasks/velocity/mdp/curriculums.py:25-103`）的骨架：
```python
distance = ||root_link_pos_w[env_ids,:2] - command_term.episode_start_pos_w[env_ids]||
time_left = max_episode_length_s - episode_length_buf*step_dt
commanded = ||command_term.commanded_displacement_w|| + ||command[env_ids,:2]||*clamp(time_left,0)
move_up   = distance > clamp(commanded*0.8, max=patch_size/2)  & commanded >= min_commanded_distance
move_down = distance < commanded*0.5  & ~move_up
if env.common_step_counter == 0: move_up[:] = move_down[:] = False     # 首次 reset 冻结
terrain.update_env_origins(env_ids, move_up, move_down)
return {"mean": mean(levels), "max": max(levels), <每种地形名>: mean(levels[mask])}
```
它依赖 `UniformVelocityCommand.episode_start_pos_w` / `commanded_displacement_w`
（`MJ/tasks/velocity/mdp/velocity_command.py:50-51, 108-118, 120-141`），
**本仓库的 `WheelLegCommand` 没有**。两个选择：

**(a) 给 `WheelLegCommand` 补两个字段 / 逻辑（推荐，能直接复用官方函数）**
```python
# commands.py::__init__
self.commanded_displacement_w = torch.zeros(self.num_envs, 2, device=self.device)
self.episode_start_pos_w = torch.zeros(self.num_envs, 2, device=self.device)

# commands.py::reset  （在 super().reset(env_ids) 之后）
self.commanded_displacement_w[env_ids] = 0.0

# commands.py::compute（在 super().compute 之前/之后）
self.commanded_displacement_w += <世界系指令速度> * dt
fresh = (self._env.episode_length_buf == 0).unsqueeze(-1)
self.episode_start_pos_w = torch.where(
    fresh, robot.data.root_link_pos_w[:, :2], self.episode_start_pos_w)
```
其中世界系指令速度用 `heading` 旋转（照抄 `velocity_command.py:111-118`）。

**(b) 写一个更简单的专用课程（不依赖命令项）**
```python
# WL/tasks/curriculums.py
from __future__ import annotations

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

_DEFAULT = SceneEntityCfg("robot")


def terrain_levels_wheelleg(
    env,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT,
    promotion_fraction: float = 0.8,
    min_distance: float = 0.30,          # 本机器人尺度：0.3 m 才值得升级
) -> dict[str, torch.Tensor]:
    """按「移动距离 / 期望距离」升级或降级子地形。"""
    asset = env.scene[asset_cfg.name]
    terrain = env.scene.terrain
    assert terrain is not None and terrain.terrain_origins is not None

    # 用「世界系位移」而不是命令积分：对 6 维小机器人足够，且不需要改 CommandTerm。
    disp = asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2]
    distance = torch.norm(disp, dim=1)

    # 期望距离 = 指令速度 × 已走时间（下限 1 步避免除 0）
    cmd = env.command_manager.get_command("command")[env_ids, 0].abs()
    elapsed = (env.episode_length_buf[env_ids] + 1).float() * env.step_dt
    commanded = (cmd * elapsed).clamp(min=min_distance)

    move_up = (distance > commanded * promotion_fraction) & (distance > min_distance)
    move_down = distance < commanded * 0.5
    move_down &= ~move_up
    if env.common_step_counter == 0:                 # 首次 reset 冻结（官方同款）
        move_up = torch.zeros_like(move_up)
        move_down = torch.zeros_like(move_down)

    terrain.update_env_origins(env_ids, move_up, move_down)

    levels = terrain.terrain_levels.float()
    return {"mean": levels.mean(), "max": levels.max()}
```
配置：
```python
curriculum = {
    "terrain_levels": CurriculumTermCfg(
        func=curriculums.terrain_levels_wheelleg,
        params={"promotion_fraction": 0.8, "min_distance": 0.30},
    ),
    ...
}
```
> 前提：`TerrainEntityCfg(terrain_type="generator", terrain_generator=<cfg with curriculum=True>,
> max_init_terrain_level=1)`；`update_env_origins` 需要 `terrain_origins` 非 None
> （`MJ/terrains/terrain_entity.py:216-233`），否则直接 return。
> `terrain_levels` 到顶会**随机重置到某一级**（`:224-229`），不是钳在顶。

#### B. 指令课程（腿长 / 速度 / 坡度）

官方 `commands_vel`（`MJ/tasks/velocity/mdp/curriculums.py:106-131`）的做法是**直接 mutate
`command_term.cfg.ranges`**：
```python
cfg = command_term.cfg                     # WheelLegCommandCfg
for stage in stages:
    if env.common_step_counter >= stage["step"]:
        if stage.get("lin_vel_x") is not None: cfg.ranges.lin_vel_x = stage["lin_vel_x"]
        ...
return {"lin_vel_x_min": tensor(cfg.ranges.lin_vel_x[0]), ...}    # 只用于日志
```

本仓库版本（新增 `hop_height`、`leg_length`、`slope`）：
```python
# WL/tasks/curriculums.py
def commands_wheelleg(
    env,
    env_ids: torch.Tensor,
    command_name: str = "command",
    stages: list[dict] | None = None,
) -> dict[str, torch.Tensor]:
    del env_ids
    term = env.command_manager.get_term(command_name)
    cfg = term.cfg
    for stage in stages or ():
        if env.common_step_counter < stage["step"]:
            continue
        for key in ("lin_vel_x", "ang_vel_z", "leg_length", "hop_height"):
            if stage.get(key) is not None:
                setattr(cfg.ranges, key, stage[key])
    return {
        "lin_vel_x_max": torch.tensor(cfg.ranges.lin_vel_x[1]),
        "leg_length_min": torch.tensor(cfg.ranges.leg_length[0]),
        "leg_length_max": torch.tensor(cfg.ranges.leg_length[1]),
        "hop_height_max": torch.tensor(cfg.ranges.hop_height[1]),
    }
```
```python
curriculum = {
    "command_ranges": CurriculumTermCfg(
        func=curriculums.commands_wheelleg,
        params={"command_name": "command", "stages": [
            {"step": 0,        "lin_vel_x": (-0.3, 0.3), "leg_length": (0.0555, 0.0615),
                                "hop_height": (0.0, 0.010)},
            {"step": 60_000,   "lin_vel_x": (-0.5, 0.5), "leg_length": (0.0530, 0.0640),
                                "hop_height": (0.0, 0.015)},
            {"step": 150_000,  "lin_vel_x": (-0.6, 0.8), "leg_length": (0.0520, 0.0680),
                                "hop_height": (0.0, 0.020)},
        ]},
    ),
}
```
> `env.common_step_counter` 是**控制步**计数，100 Hz 训练时 60 000 步 ≈ 10 min 的仿真时间
> × 并行 env 数（注意：它是全局计数器，不是 env-step 的采样数）。
> 官方 velocity 用 `5000 * 24`（= num_steps_per_env × iteration）作刻度，本仓库
> `num_steps_per_env=24`（`WL/tasks/rl_cfg.py:52`），可用同样倍数。

#### C. 奖励/终止参数课程（内置，零工作量）

```python
"leg_length_rate_relax": CurriculumTermCfg(
    func=mdp.reward_curriculum,
    params={"reward_name": "leg_length_rate_l2", "stages": [
        {"step": 0,      "weight": -0.20},
        {"step": 40_000, "weight": -0.05},      # 跳跃任务放开速度惩罚
    ]},
),
"termination_relax": CurriculumTermCfg(
    func=mdp.termination_curriculum,
    params={"termination_name": "flipped", "stages": [
        {"step": 0,      "params": {"limit_pitch": math.radians(60.0)}},
        {"step": 40_000, "params": {"limit_pitch": math.radians(80.0)}},
    ]},
),
```
（`MJ/envs/mdp/curriculums.py:110-187`；stage 里除 `step`/`params` 的键必须是 term cfg 的真实
字段，否则构造期抛 `AttributeError`，`:54-59`。）

---

### 5.8 观测扩展与维度预算

现状 35 维（`WL/tasks/observations.py:1-24` 的清单，逐项相加 = 35）。

| 新增观测项 | 维度 | 建议 scale | noise | 备注 |
| --- | --- | --- | --- | --- |
| `height_scan` | 121（11×11） | `1/max_distance` | ±0.01 m | 核心地形感知 |
| `wheel_contact` | 2 | 1 | — | `(found>0).float()`，二值 |
| `wheel_air_time` | 2 | 5.0（0.2 s → 1.0） | — | 腾空计时，让策略"知道自己在空中" |
| `base_height` | 1 | 10.0（10 cm → 1.0） | ±0.005 | `root_link_pos_w[:,2]` |
| `terrain_normal_b` | 3 | 1 | ±0.02 | `quat_apply_inverse(q, n_w)`；**注意 y 是 up** |
| `hop_phase`（one-hot 或标量） | 1–2 | 1 | — | 只在有相位机的任务里加 |
| **合计** | **35 + 130 ≈ 165** | | | 对 `(256,128,64)` 的 MLP 完全可接受（约 5.9 万参数） |

> **actor / critic 分离**（现有 `env_cfg.py:144-159` 已有这个结构）：
> 把 `height_scan`、`terrain_normal_b`、`wheel_air_time` 只给 critic（特权信息），
> actor 只留 `wheel_contact` + `base_height`，是「真机上没有高度图」时的标准做法。
> 但本仓库是仿真任务，actor 直接吃 height_scan 也行（官方 velocity 就是这么干的）。

### 5.9 任务注册（5 个技能 → 5 个 task_id）

```python
# WL/tasks/__init__.py 追加
from mjlab.tasks.registry import register_mjlab_task
from .env_cfg import wheelleg_env_cfg, wheelleg_terrain_env_cfg   # 新的工厂

for task_id, kwargs in [
    ("Mjlab-WheelLeg-Slope",    dict(terrain="slope")),
    ("Mjlab-WheelLeg-FlyOff",   dict(terrain="flyoff")),
    ("Mjlab-WheelLeg-Hop",      dict(terrain="plane", hop=True)),
    ("Mjlab-WheelLeg-Gap",      dict(terrain="gap")),
    ("Mjlab-WheelLeg-Drop",     dict(terrain="plane", drop=True)),
]:
    register_mjlab_task(
        task_id=task_id,
        env_cfg=wheelleg_terrain_env_cfg(play=False, **kwargs),
        play_env_cfg=wheelleg_terrain_env_cfg(play=True, **kwargs),
        rl_cfg=wheelleg_ppo_runner_cfg(experiment_name=task_id.lower()),
        runner_cls=MjlabOnPolicyRunner,
    )
```
> `register_mjlab_task` 的签名见 `MJ/tasks/registry.py:22-40`；**task_id 重复会抛错**（`:38-39`）。
> 建议新工厂函数放在**新文件**里（如 `WL/tasks/env_terrain_cfg.py`），
> 用 `replace()`/dict-copy 复用现有 `wheelleg_env_cfg()` 的产物，而不是复制 `env_cfg.py`：
> ```python
> def wheelleg_terrain_env_cfg(play=False, terrain="slope", hop=False, drop=False):
>     cfg = wheelleg_env_cfg(play=play, num_envs=1 if play else 96)
>     cfg.scene.terrain = _make_terrain(terrain)          # 换地形
>     cfg.scene.sensors = (*cfg.scene.sensors, terrain_scan, wheel_ground_contact)
>     cfg.observations["actor"].terms.update({...})        # 加观测项
>     cfg.rewards.update({...})                            # 加奖励项
>     cfg.terminations.update({...})
>     cfg.curriculum = {...}
>     cfg.events["reset_base"] = EventTermCfg(func=reset_base_drop, mode="reset", params={...})
>     return cfg
> ```

---

## 6. 官方 velocity 任务可复用实现 + 轮式替代

`MJ/tasks/velocity/mdp/`（6 个模块）+ `MJ/tasks/velocity/velocity_env_cfg.py`。
**注意**：`mjlab.tasks.velocity.mdp` 已经 `from mjlab.envs.mdp import *`
（`MJ/tasks/velocity/mdp/__init__.py:1`），所以下面这些函数和 `mdp.time_out` 等在同一个命名空间。

### 6.1 `rewards.py` 关键函数（可照抄的公式）

| 函数 | 签名 | 公式 / 实现 | 对本机器人 |
| --- | --- | --- | --- |
| `track_linear_velocity` | `(env, std, command_name, asset_cfg)` `:27-44` | `xy_err = Σ(cmd[:2]-v_b[:2])²`；`z_err = v_b[2]²`；`exp(-(xy+z)/std²)` | ⚠️ 轴系不对（`v_b` 是 x=横/y=上/z=后）。已有等价 `WL/tasks/rewards.py:20-25`，**不要用官方的** |
| `track_angular_velocity` | `(env, std, command_name, asset_cfg)` `:47-64` | `(cmd[2]-w_z)² + Σw_xy²` → `exp(-/std²)` | 同上；现有 `track_yaw_rate` 用 `attitude` 更准 |
| `upright`（类） | `__call__(env, std, asset_cfg, terrain_sensor_names=None)` `:67-105` | 有地形：`n_b = R(q)⁻¹·n_w`，`xy² = n_b[:,0]²+n_b[:,1]²`；否则用 `projected_gravity` | ⚠️ 法向分支的切片对「y 是 up」的机体坐标**也是错的**（它会取 x、y 两个分量，而 y 才是 up）。改写方法见 §5.1 的 A1 |
| `self_collision_cost` | `(env, sensor_name, force_threshold=10.0)` `:160-179` | 有 `force_history`：统计「任何接触 > 阈值」的子步数；否则 `found.sum()` | ✅ 可用（菱形四杆的自碰撞是真问题） |
| `body_angular_velocity_penalty` | `(env, asset_cfg)` `:182-191` | `Σ(w_body[:2]²)`（不罚 z） | ✅ 把 `body_names=("base_link",)` |
| `angular_momentum_penalty` | `(env, sensor_name)` `:194-204` | `‖L‖²`，需要 `robot/root_angmom` 内建传感器 | 可选 |
| `feet_air_time` | `(env, sensor_name, threshold_min=0.05, threshold_max=0.5, command_name=None, command_threshold=0.5)` `:207-236` | 在区间内的**脚数**；可按指令门控 | ✅ 逻辑可以照抄，改成「两轮」：见 §6.3 |
| `feet_clearance` | `(env, target_height, height_sensor_name, command_name=None, command_threshold=0.01, asset_cfg)` `:239-266` | `Σ \|h_foot - target\| · ‖v_foot_xy‖` | ❌ 需要 `site_ids`（本机无 site）。轮式替代：轮心净空 + 轮缘速度 |
| `feet_swing_height`（类） | `__call__(env, sensor_name, height_sensor_name, target_height, command_name, command_threshold)` `:269-327` | 腾空期记录峰值高度，**落地时刻**罚 `(peak/target-1)²` | ⚠️ 没有摆动相，但**「腾空峰值高度」这个范式可以照抄**给跳跃（§5.3 的 C1 就是它的变体） |
| `feet_slip` | `(env, sensor_name, command_name, command_threshold=0.01, asset_cfg)` `:330-357` | `Σ ‖v_foot_xy‖² · contact` | ❌ site 依赖。**轮式替代 `wheel_slip` 见 §5.1 A3**（更准：用轮速与机身速度之差） |
| `soft_landing` | `(env, sensor_name, command_name=None, command_threshold=0.05)` `:360-386` | `Σ ‖F‖ · first_contact` | ✅ **范式直接可用**，见 §5.2 B3 / §5.5 E1 |
| `variable_posture`（类） | `__call__(env, std_standing, std_walking, std_running, asset_cfg, command_name, walking_threshold=0.5, running_threshold=1.5)` `:389-473` | 按指令速度分三档 `std`，`exp(-mean(err²/std²))` | ✅ 可用（只作用于髋关节；把 `std` 字典填成 4 个髋的名字） |

### 6.2 `terminations.py`

| 函数 | 签名 | 实现 | 复用 |
| --- | --- | --- | --- |
| `illegal_contact` | `(env, sensor_name, force_threshold=10.0)` `:17-29` | 有 history 用 `force_history`，否则 `found.any()` | ✅ 用于「膝/大腿触地」等（需要新接触传感器） |
| `out_of_terrain_bounds` | `(env, margin=0.3, asset_cfg)` `:32-68` | plane → 全 False；否则用 `terrain_origins.shape` × `size` + `border_width` 算半宽，`abs(x) > lim` | ✅ **直接挂上，`time_out=True`** |
| `terrain_edge_reached` | `(env, threshold_fraction=0.95, asset_cfg)` `:71-101` | `|pos_xy - env_origins_xy| > size/2·0.95`，且 `episode_length_buf>2` | ✅ 「越过子地形」→ 成功，`time_out=True` |

### 6.3 `curriculums.py`（详见 §5.7）

| 函数 | 签名 | 关键点 |
| --- | --- | --- |
| `terrain_levels_vel` | `(env, env_ids, command_name, asset_cfg, promotion_fraction=0.8, min_commanded_distance=1.0)` `:25-103` | 依赖 `UniformVelocityCommand.episode_start_pos_w/commanded_displacement_w`；`common_step_counter==0` 时冻结；`terrain.update_env_origins`；返回每种地形的平均等级 |
| `commands_vel` | `(env, env_ids, command_name, velocity_stages: list[VelocityStage])` `:106-131` | 直接改 `cfg.ranges`；`VelocityStage = {step, lin_vel_x?, lin_vel_y?, ang_vel_z?}`（`:18-23`） |

### 6.4 `observations.py`（4 个，全部可照抄）

| 函数 | 签名 | 公式 | 轮式用法 |
| --- | --- | --- | --- |
| `foot_height` | `(env, sensor_name) -> [B,F]` `:14-24` | `TerrainHeightSensor.data.heights` | 当「轮心净空」用 |
| `foot_air_time` | `(env, sensor_name) -> [B,P]` `:27-32` | `ContactSensor.data.current_air_time` | 当「轮子腾空计时」用（**跳跃任务的关键观测**） |
| `foot_contact` | `(env, sensor_name) -> [B,P]` `:35-39` | `(found>0).float()` | 当「触地」用 |
| `foot_contact_forces` | `(env, sensor_name) -> [B,N*3]` `:42-47` | `sign(f)·log1p(abs(f))`（压缩到对数刻度） | 当「轮地接触力」用；**这个 log1p 压缩值得抄**，否则接触力动态范围太大 |

### 6.5 `velocity_command.py`（写自定义 CommandTerm 的最佳模板）

| 类/字段 | 位置 | 要点 |
| --- | --- | --- |
| `UniformVelocityCommand` | `:25-320` | 3 维指令 + heading/world/forward/standing 四种特殊 env |
| `_resample_command` | `:79-106` | 均匀采样 + `rel_standing_envs` + `rel_forward_envs`（强制 vx>0.3 且 vy=wz=0） |
| `_resolve_command` | `:148-171` | heading 控制 + 世界系指令旋转回机体系 |
| `_integrate_command` | `:108-118` | `commanded_displacement_w += R(heading)·v_b·dt` |
| `compute` 覆写 | `:233-248` | 先积分、再记录 `episode_start_pos_w`（用 `episode_length_buf==0` 判定新回合）、再 `super().compute()`、最后 GUI 覆写 |
| `create_gui` | `:175-231` | 每个轴一个滑条 + Max 滑条 + Zero 按钮；`_joystick_enabled` 控制是否覆写 |
| `_debug_vis_impl` | `:252-319` | 画指令/实际速度箭头 |
| `UniformVelocityCommandCfg` | `:322-365` | `entity_name` / `heading_command` / `heading_control_stiffness` / `rel_*` / `init_velocity_prob` / `ranges` / `viz` |

> 本仓库的 `WheelLegCommand`（`WL/tasks/commands.py`）已经是这个模板的简化版（采样 + 演示序列 +
> GUI），**缺的正是 `_integrate_command` / `commanded_displacement_w` / `episode_start_pos_w`**
> —— 补上就能直接复用官方的 `terrain_levels_vel`（§5.7A）。

### 6.6 `terrain_utils.py`（地形法向，强烈推荐）

| 函数 | 签名 | 说明 |
| --- | --- | --- |
| `fit_terrain_normal` | `(points: [B,N,3], valid_mask: [B,N]) -> [B,3]` `:15-68` | 协方差 + `torch.linalg.eigh` 取最小特征值向量；朝上归一；**退化时回落 (0,0,1)**（点数<3 / 共线 / 非有限值），实现相当稳健 |
| `terrain_normal_from_sensors` | `(env, sensor_names: tuple[str,...], max_points=32) -> [B,3]` `:86-123` | 汇总多个 raycast 的 `hit_pos_w`，按 `distances>=0` 过滤，等间隔降采样到 32 点/传感器 |

> 注意它 `raise TypeError` 如果 sensor 不是 `RayCastSensor`（`:104-107`）——
> `TerrainHeightSensor` 是它的子类，所以也能传。

### 6.7 轮式替代对照表（**不要引入脚步类奖励**）

| 四足项 | 为什么不能用 | 轮式替代 |
| --- | --- | --- |
| `feet_air_time`（步态滞空） | 轮子没有交替步态，两轮同时离地=跳跃 | `flight_bonus`（§5.2 B1）：只奖励**有意**腾空，并用前向速度门控 |
| `feet_clearance` / `feet_swing_height` | 需要 `site_ids`，且没有摆动相 | 跳跃用 `hop_apex`（§5.3 C1）；爬坡用 `height_scan` 的净空统计 |
| `feet_slip` | 需要足端 site 速度 | **`wheel_slip`**（§5.1 A3）：`r·ω_wheel - v_forward`，物理上更本质 |
| `soft_landing` | 逻辑可复用（只依赖接触力） | `landing_impact`（§5.2 B3） |
| `posture` / `variable_posture` | 可用 | 直接用于 4 个髋关节（`asset_cfg.joint_names=hip_joint_names()`） |
| `self_collision_cost` | 可用 | 菱形四杆的连杆互撞是真问题；但**父子连杆默认被 MuJoCo 过滤**，真正要抓的是「对侧大腿/小腿/轮」 |
| `illegal_contact` | 可用 | 抓「小腿/膝/轮毂触地」；底盘已有 `chassis_contact` |
| `upright` / `flat_orientation_l2` | 轴系假设错误 | 用 `attitude()` 的 pitch/roll，或 §5.1 A1 的地形法向版 |
| `track_linear/angular_velocity` | 轴系假设错误 | 已有 `track_forward_velocity` / `track_yaw_rate` |
| `body_angular_velocity_penalty` | 可用 | `body_names=("base_link",)`；注意它取 `[:, :2]`（x/y），对本机器人是「横滚/偏航」而不是「俯仰/横滚」——想罚俯仰角速度请自己写 |

轮式机器人的**专属**奖励（官方没有，但很值）：

| 名字 | 公式 | 用途 |
| --- | --- | --- |
| `wheel_slip_l2` | `Σ_i contact_i·(s_i·r·ω_i - v_fwd)²` | 打滑（上坡/冰面） |
| `wheel_force_balance` | `(‖F_left‖ - ‖F_right‖)² / (‖F_left‖+‖F_right‖+ε)²` | 左右轮受力均衡（防单轮撑地） |
| `wheel_traction_use` | `min(‖F_left‖+‖F_right‖, μmg)/(μmg)` | 摩擦圆利用率（配合 `dr.geom_friction` 做「极限动作」课程） |
| `wheel_spin_air` | `airborne·mean((ω/w_ref)²)` | 空中空转浪费 |
| `body_pitch_rate_l2` | `pitch_rate²`（已有 `attitude`） | 抑制俯仰振荡（wheel-leg 的典型不稳定模态） |

---

## 7. 最关键结论 & 风险清单

### 7.1 十条结论（按重要性排序）

1. **奖励的 dt 缩放只有一处**：`RewardManager.compute` 里 `value*weight*scale`，
   `scale = dt if cfg.scale_rewards_by_dt else 1.0`（`MJ/managers/reward_manager.py:124,134`）。
   本仓库 `scale_rewards_by_dt=False`（`WL/tasks/env_cfg.py:327`），所以 **weight 是「每步」增益，
   `func` 内不要再乘 dt**；换成「每秒」的直觉要 ×100。
2. **`time_out=True` 是 truncated（会 bootstrap），False 是 terminated**（`MJ/managers/termination_manager.py:106-110`
   → `MJ/rl/vecenv_wrapper.py:91-92`）。「越界/成功」用 True，「摔倒/掉坑」用 False。
3. **`func` 签名按 manager 不同**：obs/reward/termination/metrics 是 `func(env, **params)`；
   event 是 `func(env, env_ids, **params)`；curriculum 是 `func(env, env_ids, **params)`；
   reward/termination/metrics 的返回值**必须严格是 `(num_envs,)`**（`MJ/managers/manager_base.py:124-130`）。
4. **`EventTermCfg.mode` 的 4 种语义**：`startup` 一次（`env_ids=None`）、`reset` 每回合
   （`env_ids` 一定是 tensor）、`interval` 按 `interval_range_s` 各自计时、`step` 每步全 env。
   自定义事件**第一行必须 `resolve_env_ids`**（`MJ/envs/mdp/events.py:44-55`）。
5. **`height_scan` = 帧世界 Z − 命中点世界 Z（−offset）**，是**竖直净空**、**不减 base 高度**、
   **不归一化**、未命中填 `+max_distance`（`MJ/envs/mdp/observations.py:147-162`）。
   归一化靠 `ObservationTermCfg.scale=1/max_distance`。
   本机器人尺度：`size=(0.4,0.4)`, `resolution=0.04`（121 维）, `max_distance=1.0`,
   `ray_alignment="yaw"`, `include_geom_groups=(0,)`（机器人碰撞体在 group 3）。
6. **腾空/落地检测用 `ContactSensor` + `track_air_time=True`**：
   `found>0`=触地、`current_air_time`=已腾空多久（500 Hz 累加）、
   `compute_first_contact(dt=env.step_dt)`=本步刚落地、`compute_first_air(...)`=本步刚离地、
   `force`（`reduce="netforce"`）=世界系净力（可当落地冲击）。
   primary 用 `wheel_link_1/2_collision_0`，secondary 用 `body "terrain"`（plane/generator 都叫这个名字）。
7. **raycast 数据只在 `sim.sense()` 后刷新，而 `sense()` 在 `reward_manager.compute()` 之后**
   （`MJ/envs/manager_based_rl_env.py:457` vs `:491`）→ 奖励里读 `height_scan`/地形法向**滞后一个控制步**；
   观测里读是当步的。要求实时的地形量请放进 observation 或 `mode="step"` 的事件里先缓存。
8. **`state.py` 的缓存以 `env.common_step_counter` 为 key**（`WL/tasks/state.py:92-99`），
   每控制步只算一次 FK，被 14 个观测 + 14 个奖励共享。新增项**只能调
   `legs_state/attitude/lin_vel_robot_frame`**，或在 `_compute()` 里加字段；
   **任何瞬移机器人的事件之后必须 `invalidate(env)`**（现有 `WL/tasks/events.py:48,60` 已如此），
   否则新回合会读到旧回合的腿长/姿态。
9. **本机器人不能用 `projected_gravity_b` / `mdp.bad_orientation` / `mdp.flat_orientation_l2` /
   `heading_w`**：body 系是 x=横、y=上、z=后（基座 quat 绕 x 转 90°，
   `WL/tasks/robot.py:18`），`projected_gravity_b ≈ (0,-1,0)`，
   `bad_orientation` 会恒判 90° → 每步终止；`forward_vec_b=(1,0,0)` 也是横轴
   （`MJ/entity/entity.py:834`）。一律改用 `state.attitude()`（pitch/roll）与
   `quat_rotate(quat, (0,0,-1))`（前进方向）。
10. **跳跃的物理尺度决定了奖励设计**：腿行程 18 mm（`0.052–0.070`），跳高 ≈ `(ΔL/T)²/2g`，
    50 ms 伸展只有 2.4 mm、20 ms 有 15 mm。**「跳多高」的奖励在策略学会快蹬之前几乎恒为 0**，
    必须配 `dL0`（伸腿速度）项；滞空时间以 0.1–0.3 s 为目标，不要抄四足的 0.05–0.5 s 步态阈值。

### 7.2 风险 / 待验证清单

| # | 风险 | 影响 | 缓解 |
| --- | --- | --- | --- |
| R1 | `secondary=ContactMatch(mode="body", pattern="terrain")` 依赖 MuJoCo 里地形 body 的名字（plane 与 generator 都叫 `terrain`，已核实；注意这不是 `env.scene` 的 key，地形要用 `env.scene.terrain` 取） | 名字对不上 → 接触永远 0，滞空判断反转 | 用 `ContactSensorCfg(debug=True)` 打印展开结果；或临时断言 `sensor.data.found.sum() > 0` |
| R2 | 轮关节速度符号（XML 里 `wheel_joint_1` 轴是 `-y` 方向，`urdf/.../robot.xml:54`） | `wheel_slip`/`wheel_spin_air` 符号反了 → 奖励反向优化 | 先加 metric 打印 `corr(r·ω, v_fwd)`，确认后再定符号 |
| R3 | 落地瞬间 `hip_kp=40`（`WL/tasks/actions.py:53-55`）对应的刚度偏硬 | 冲击全走接触，腿行程没用上 → E2 永远 0 | drop 任务里把 `hip_kp` 降到 20–30、或把 `hip_kd` 提到 0.5–1.0（注意 §4.3 的显式阻尼稳定性上界） |
| R4 | `low_base`（0.03 m）在落地压缩/跳跃下蹲时会误杀 | 回合数暴涨、学不到东西 | drop/hop 任务降到 0.02 或删除，改用 `chassis_contact` |
| R5 | 新增观测项改变观测维度 | 旧 checkpoint 无法加载、`rl_cfg` 的 `obs_normalization` 统计失效 | 新任务用新 `experiment_name`；旧任务保持不变 |
| R6 | `TerrainGeneratorCfg.size` 默认 (10,10)、`border_width` 默认 20（`MJ/terrains/config.py:283-302` 的 ROUGH 预设） | 本机器人 1 个 patch 就够跑很久，但 env 之间会挤在同一 patch | 新地形 cfg 用 `size=(2.0,2.0)`、`border_width=2.0`、`num_envs≤96` |
| R7 | 课程项 mutate `cfg.ranges` / `reward weight` 是**永久副作用**（改了注册表里的 deepcopy 副本，`load_env_cfg` 返回 deepcopy，`MJ/tasks/registry.py:48-55`） | 同一进程里换任务可能串味 | 每次训练一个进程；`play` 时 `cfg.curriculum={}`（官方 g1 就这么做，`g1/env_cfgs.py:171`） |
| R8 | `height_scan` 的 `miss_value=max_distance` 与地形边缘 | 在悬崖/沟边整片填 1.0，策略会把「沟」看成「高墙」 | 用 `clip` 限幅；或改用 `TerrainHeightSensor`（miss 时用 `clamp(frame_z)`，语义更合理，`terrain_height_sensor.py:76-81`） |
| R9 | `ContactSensor` 的 `history_length` 与 `reduce="none"` 组合会放大维度 | 显存/带宽 | `num_slots=1`；history 只在需要抓冲击时开（≤ decimation） |
| R10 | 本机无 mjlab/warp，无法本地验证 | 语法/API 错误只能在 GPU 机器上暴露 | 交付前用 `python -m py_compile` 级别的静态检查（不需要 import mjlab 的模块可以先 `ast.parse`）；并在报告里保留 `文件:行号` 以便逐条核对 |

### 7.3 落地顺序建议（低成本 → 高成本）

1. **只加观测 + 课程**（`height_scan` + 地形等级课程 + `hf_pyramid_slope`）：验证地形感知链路
   （sensor → sense → obs → 训练不崩），不动奖励。
2. **上斜坡**：加 A1/A2/A3 与 `out_of_terrain_bounds`/`terrain_edge_reached`。
3. **高处落地**：只改 reset 事件 + E1/E2/E3 + 放宽终止条件——它是「跳跃」所有技能里最容易收敛的
   （初始状态就有 0.2 s 的自由落体，不需要策略先学会蹬腿）。
4. **原地跳 / 跨沟 / 飞坡**：需要扩展 command（第 4 维）与相位机，最后做。

---

## 附录 A：行号索引（按模块）

| 主题 | 位置 |
| --- | --- |
| `ManagerTermBaseCfg`（func/params） | `MJ/managers/manager_base.py:17-61`；类实例化 `:141-147` |
| shape 校验 `(num_envs,)` | `MJ/managers/manager_base.py:124-130` |
| `ObservationTermCfg` / 处理管线 | `MJ/managers/observation_manager.py:17-65`；`:346-386`；scale→tensor `:470-475`；noise 关闭 `:460-461` |
| `ObservationGroupCfg` | `MJ/managers/observation_manager.py:68-112` |
| `RewardTermCfg` / dt 缩放 | `MJ/managers/reward_manager.py:19-27`；`:122-140` |
| `TerminationTermCfg` / truncated vs terminated | `MJ/managers/termination_manager.py:18-24`；`:100-111` |
| `EventTermCfg` / 四模式派发 | `MJ/managers/event_manager.py:141-183`；`:258-378` |
| `CurriculumTermCfg` / 调用 | `MJ/managers/curriculum_manager.py:18-26`；`:112-117` |
| `MetricsTermCfg` / reduce | `MJ/managers/metrics_manager.py:20-43`；`:122-189` |
| `SceneEntityCfg` | `MJ/managers/scene_entity_config.py:61-265` |
| `CommandTermCfg` / `CommandTerm` | `MJ/managers/command_manager.py:23-45`；`:48-176` |
| `ManagerBasedRlEnvCfg` 全字段 | `MJ/envs/manager_based_rl_env.py:51-163` |
| `step()` 执行顺序 | `MJ/envs/manager_based_rl_env.py:387-507` |
| `_reset_idx` 顺序 | `MJ/envs/manager_based_rl_env.py:581-619` |
| `time_outs` 语义 | `MJ/rl/vecenv_wrapper.py:86-98` |
| `height_scan` | `MJ/envs/mdp/observations.py:125-162` |
| `bad_orientation` | `MJ/envs/mdp/terminations.py:24-34` |
| `reset_root_state_uniform` | `MJ/envs/mdp/events.py:111-190` |
| `reset_root_state_from_flat_patches` | `MJ/envs/mdp/events.py:193-276` |
| `reset_joints_by_offset` / `push_by_setting_velocity` | `MJ/envs/mdp/events.py:279-337` |
| `reward_curriculum` / `termination_curriculum` | `MJ/envs/mdp/curriculums.py:110-187` |
| `RayCastSensorCfg` / `GridPatternCfg` | `MJ/sensor/raycast_sensor.py:360-435`；`:55-109` |
| `RayCastData` | `MJ/sensor/raycast_sensor.py:326-357` |
| raycast 预分配 / 后处理 | `MJ/sensor/raycast_sensor.py:559-568`；`:783-820` |
| `TerrainHeightSensorCfg` / `heights` | `MJ/sensor/terrain_height_sensor.py:26-41`；`:58-95` |
| `ContactMatch` / `ContactSensorCfg` / `ContactData` | `MJ/sensor/contact_sensor.py:68-87`；`:90-161`；`:184-222` |
| `compute_first_contact` / `compute_first_air` / air-time 更新 | `MJ/sensor/contact_sensor.py:374-394`；`:441-485` |
| `Scene` 取 sensor / `env_origins` | `MJ/scene/scene.py:157-165`；`:115-121` |
| `TerrainEntityCfg` / `update_env_origins` | `MJ/terrains/terrain_entity.py:83-140`；`:216-248` |
| `TerrainGeneratorCfg`（curriculum/size/rows/cols） | `MJ/terrains/terrain_generator.py:88-120` |
| `ROUGH_TERRAINS_CFG` / `STAIRS_TERRAINS_CFG` | `MJ/terrains/config.py:283-333` |
| `HfPyramidSlopedTerrainCfg` | `MJ/terrains/heightfield_terrains.py:216-232` |
| `BoxSteppingStonesTerrainCfg` | `MJ/terrains/primitive_terrains.py:1164-1178` |
| 官方 velocity 奖励全集 | `MJ/tasks/velocity/mdp/rewards.py:27-473` |
| 官方 velocity 终止 | `MJ/tasks/velocity/mdp/terminations.py:17-101` |
| 官方 velocity 课程 | `MJ/tasks/velocity/mdp/curriculums.py:25-131` |
| 官方 velocity 观测 | `MJ/tasks/velocity/mdp/observations.py:14-47` |
| 地形法向 | `MJ/tasks/velocity/mdp/terrain_utils.py:15-123` |
| `UniformVelocityCommand` | `MJ/tasks/velocity/mdp/velocity_command.py:25-365` |
| velocity 基础 cfg（可当模板） | `MJ/tasks/velocity/velocity_env_cfg.py:39-456` |
| wheelleg state 缓存 | `WL/tasks/state.py:17-131` |
| wheelleg 观测/奖励/终止/事件 | `WL/tasks/observations.py:36-98`；`rewards.py:20-111`；`terminations.py:14-46`；`events.py:23-66` |
| wheelleg 动作/指令 | `WL/tasks/actions.py:25-133`；`commands.py:34-228` |
| wheelleg env 组装 | `WL/tasks/env_cfg.py:57-337`（`scale_rewards_by_dt=False` 在 `:327`） |
| wheelleg 运动学常量 | `WL/tasks/kinematics.py:46-105`（`LEG_LENGTH_RANGE` 在 `:102`） |
| 机器人常量 | `WL/tasks/robot.py:14-19`（`BASE_HEIGHT=0.0514`，`BASE_QUAT` 绕 x 90°） |
| 任务注册 | `WL/tasks/__init__.py:27-41`；`MJ/tasks/registry.py:22-40` |

---

*本报告只做只读研究；未修改 `src/ppo/wheelleg_ppo` 下任何文件，未安装依赖，未运行训练。*

