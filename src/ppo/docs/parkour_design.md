# `Mjlab-WheelLeg-Parkour` 设计契约（实现依据，Lead 维护）

> ⚠️ **2026-12-06 更新**：用户要求"不加地形扫描/离地高度、观测与 `wheelleg_lqr` 固件对齐、
> 跳跃参考固件状态机"。§2.3 里 `height_scan` / `base_height` / `low_base_relative` /
> `stance_height_error` 已**删除**，观测从 163 维回到 **42 维**，跳跃改成三阶段状态机。
> 以 **`obs_jump_contract.md`** 为准；本文件其余部分（地形尺度、地形类、课程）仍然有效。

> 本文件是"复杂地形 / 极限动作"新任务的**实现契约**：所有模块的接口、常量、地形尺度、
> 传感器名、奖励权重都在这里定死，实现者按此对齐。数值全部来自本机 CPU MuJoCo 实测
> （`src/ppo/tools/check_leg_geometry.py`）与 mjlab 1.6.0 源码（`E:\Download\rl\sm_ws\mjlab_research\src\mjlab`）。

## 1. 机构事实（已实测，不要再猜）

| 量 | 值 | 来源 |
| --- | --- | --- |
| 轮胎半径 | 28.3 / 28.6 mm（左/右） | MJCF 网格顶点 |
| 虚拟腿长 `L0` 几何可达 | **0.0548 – 0.2079 m**（全机构） | 解析 4 杆 + MuJoCo 校验（0.19 µm） |
| `L0` 对称（腿竖直）分支 | **0.0590 – 0.2070 m** | 同上 |
| 站立时机身原点高度 | `base_z ≈ L0 − 0.00816 m` | 同上 |
| 总质量 | 3.2758 kg（重 32.14 N） | `body_subtreemass` |
| 静态保持力矩（单腿半重） | 0.29–1.15 N·m（L0=0.06–0.16） | 虚功 |

**本任务采用**：

```python
DEFAULT_LEG_LENGTH   = 0.070      # 默认腿长 / 设计站姿
LEG_LENGTH_CMD_RANGE = (0.060, 0.100)   # 训练指令范围（= 0.6~1.0 dm，用户确认）
LEG_LENGTH_RANGE     = (0.0590, 0.1800) # 机构安全范围（对称分支，留余量）
BASE_HEIGHT          = 0.061963   # L0=0.070 站立时的机身原点高度（实测）
LEG_STROKE           = 0.040      # 0.06→0.10 的可用蹬伸行程（做跳跃的能量预算）
```

L0=0.070 站姿的关节角（MuJoCo 闭环残差 0.00 µm）：

```python
STANCE_JOINTS_AT_DEFAULT = {
    "thigh_joint_1": -0.297149, "thigh_joint_2": +0.317141,
    "calf_joint_1":  -0.212423, "calf_joint_2":  +0.220229,
    "thigh_joint_4": +0.467619, "thigh_joint_3": -0.280129,
    "calf_joint_4":  -0.292669, "calf_joint_3":  -0.218036,
}
```

L0=0.058434746（旧标称 / 旧 checkpoint 用）的站姿就是**全零**。

指令 0.06→0.10 需要的髋角行程（相对 0.070 站姿）≈ **±0.426 rad** → `hip_scale` 取 0.55。
静态力矩只有 1 N·m 量级，但**蹬伸需要力矩带宽**：`hip_kp` 40 → 120（跳跃任务），否则腿行程用不上
（`src/ppo/docs/mjlab_terrain_api.md` §8.2 的推导，按 40 mm 行程重算：kp=120 时 `h_air ≈ 0.2 m`，
kp=40 时 `≈ 0.05 m`）。

## 2. 模块分工与接口（必须逐字对齐）

```
src/ppo/wheelleg_ppo/tasks/
  kinematics.py      [Lead]  常量 + 站姿 + 现有 FK（只加不改语义）
  robot.py           [Lead]  get_wheelleg_robot_cfg(leg_length=...) 站姿 + BASE_HEIGHT
  commands.py        [Lead]  指令范围 0.06–0.10、默认 0.07、演示序列
  env_cfg.py         [Lead]  平地任务（新腿长参数化）
  env_cfg_parkour.py [Lead]  复杂地形任务（组装）
  parkour_mdp.py     [mdp-scout]   观测/奖励/终止/事件/课程 函数
  terrains.py        [terrain-scout] 自定义 SubTerrainCfg 子类
  terrains_cfg.py    [terrain-scout] WHEELLEG_PARKOUR_TERRAINS_CFG
  __init__.py        [Lead]  注册 4 个 task id
  rl_cfg.py          [Lead]  parkour 的 PPO 超参
src/ppo/tools/
  check_leg_geometry.py       [Lead]（已完成）
  preview_terrains.py         [terrain-scout] 纯 mujoco(CPU) 渲染地形 PNG
  verify_parkour.py           [Lead] 静态 API/一致性校验
src/ppo/docs/
  mjlab_terrain_api.md / mjlab_mdp_api.md  [已完成]
  parkour_design.md（本文件）→ 最终并入 README
```

### 2.1 `terrains.py` 必须导出的名字

```python
from mjlab.terrains import SubTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput

@dataclass(kw_only=True)
class SlopeRunTerrainCfg(SubTerrainCfg)      # 上坡跑道：平地助跑 + 上坡
@dataclass(kw_only=True)
class KickerTerrainCfg(SubTerrainCfg)        # 飞坡：助跑 + 上坡 + 起跳唇口 + 更低落地平台
@dataclass(kw_only=True)
class GapTerrainCfg(SubTerrainCfg)           # 跨沟：助跑 + 沟槽 + 等高等长落地平台
@dataclass(kw_only=True)
class DropPlatformTerrainCfg(SubTerrainCfg)  # 高台：抬高的平台，从边缘落下
@dataclass(kw_only=True)
class LedgeTerrainCfg(SubTerrainCfg)         # 跳上台阶：低平台 -> 高台阶（原地/短距跳跃）

def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput
```

**坐标硬约定**（`mjlab_terrain_api.md` §3.4）：局部原点 = patch 角点；patch 占
`[0, size[0]] × [0, size[1]]`，z 向上；geom 一律挂 `spec.body("terrain")`；
`TerrainOutput.origin` 的 **z 必须是"出生落脚面"的高度**（机器人会 spawn 在该高度上）。

**跑道方向 = patch 的 +y**（机器人 yaw=0 时朝世界 +y，见 `robot.py` 的 `BASE_QUAT`），
所以 `size = (width_y? )` —— 注意 `size` 是 `(x, y)`：**课程方向的长度放在 `size[1]`（y）**，
横向宽度在 `size[0]`（x）。所有地形 `origin = (size[0]/2, size[1]/2, spawn_surface_z)`。

### 2.2 `terrains_cfg.py` 必须导出的名字

```python
WHEELLEG_PARKOUR_TERRAINS_CFG: TerrainGeneratorCfg
SUB_TERRAIN_NAMES: tuple[str, ...]   # 与 sub_terrains 的 key 顺序一致，供课程日志用
COURSE_LENGTH: float                 # patch 的 size[1]（沿跑道方向的长度），课程函数要用
```

列（= 技能）与比例建议：

| key | 类 | proportion | 技能 |
| --- | --- | --- | --- |
| `flat` | `BoxFlatTerrainCfg` | 0.15 | 基准 / 起步稳 |
| `slope` | `SlopeRunTerrainCfg` | 0.20 | 上斜坡 |
| `kicker` | `KickerTerrainCfg` | 0.20 | 飞坡 |
| `gap` | `GapTerrainCfg` | 0.20 | 前进间跳跃（跨沟） |
| `drop` | `DropPlatformTerrainCfg` | 0.15 | 从一定高度落下后保持稳定 |
| `ledge` | `LedgeTerrainCfg` | 0.10 | 跳上台阶（原地/短距跳跃） |

行 = 难度：`num_rows=8`，`curriculum=True`，`max_init_terrain_level=2`，
`size=(1.2, 2.4)`，`border_width=6.0`，`add_lights=True`，`seed=0`。

### 2.3 `parkour_mdp.py` 必须导出的名字（签名逐字对齐）

```python
# ---- observations：返回 (N, k) 或 (N,)，与 ObservationTermCfg 搭配
def height_scan(env, sensor_name: str = "terrain_scan") -> torch.Tensor        # (N, NRAYS)
def base_height(env, sensor_name: str = "base_height") -> torch.Tensor         # (N, 1)
def wheel_contact(env, sensor_name: str = "wheel_contact") -> torch.Tensor     # (N, 2) 0/1
def leg_length_unscaled(env) -> torch.Tensor                                   # (N, 2) 给 critic

# ---- rewards：严格返回 (N,)
def flight_bonus(env, sensor_name: str = "wheel_contact", command_name: str = "command") -> torch.Tensor
    """腾空奖励：|vx_cmd| > 0.15 时给 min(air_time, 0.30)/0.30 的归一化奖励（促"行进间跳跃"）。"""
def landing_impact(env, sensor_name: str = "wheel_contact") -> torch.Tensor
    """落地冲击惩罚：刚触地时 |vz| 超过 0.6 m/s 的部分（线性）。"""
def wheel_slip(env, sensor_name: str = "wheel_contact", command_name: str = "command") -> torch.Tensor
    """轮子打滑惩罚：触地且 |轮角速度| 大而前进速度小的部分（上坡防打转）。"""
def push_off_speed(env) -> torch.Tensor
    """蹬伸速度奖励：正 dL0 之和（教会"快速伸腿"，跳跃的能量来源）。"""
def stance_height_error(env, command_name: str = "command") -> torch.Tensor
    """机身高度跟踪：base_height 相对指令 L0 的误差（落地压缩后要回弹到指令高度）。"""

# ---- terminations：严格返回 (N,) bool
def low_base_relative(env, sensor_name: str = "base_height", fraction: float = 0.55,
                      command_name: str = "command") -> torch.Tensor
    """机身高度 < fraction * 指令 L0 即判"压到底/翻倒"（绝对阈值在地形上不可用）。"""
def out_of_terrain_bounds(env, margin: float = 0.25) -> torch.Tensor
    """抄 velocity/mdp/terminations.py:32 的非 generator 安全版（time_out=True）。"""
def terrain_traversed(env, threshold_fraction: float = 0.85) -> torch.Tensor
    """到达 patch 远端 = 成功穿越（time_out=True）。沿 +y 判定。"""

# ---- events：func(env, env_ids, **params)
def reset_parkour_base(env, env_ids, pose_range, drop_prob: float = 0.0,
                       drop_height_range: tuple[float, float] = (0.10, 0.30),
                       asset_cfg = SceneEntityCfg("robot")) -> None
    """在 reset_base 的基础上加"按概率抬高出生高度"（高处落地技能），yaw 用 pose_range["yaw"]。"""

# ---- curriculum：func(env, env_ids, **params)
def terrain_levels_distance(env, env_ids, command_name: str = "command",
                            promotion_fraction: float = 0.6,
                            demotion_fraction: float = 0.2,
                            course_length: float = 2.4) -> dict[str, torch.Tensor]
    """按"沿 +y 走了多远"升降地形等级；不依赖 UniformVelocityCommand。"""
def command_curriculum(env, env_ids, command_name: str = "command",
                       stages: list[dict] | None = None) -> dict[str, torch.Tensor]
    """按 env.common_step_counter 分阶段放宽 vx / wz / leg_length 指令范围（就地改 cfg.ranges）。"""
```

**实现约束**
- 所有 `torch` 运算用 `env.device`；返回前不要 `.float()` 之外的类型转换。
- 复用 `state.py` 的缓存：只能通过 `from .state import legs_state, attitude, lin_vel_robot_frame` 取量；
  真的要新状态就加到 `state._compute()`（**由 Lead 改，你先只用现有量**）。
- 奖励不要自己乘 `dt`（`scale_rewards_by_dt=False`，weight 就是每步增益，见 `mjlab_mdp_api.md` §1）。
- 传感器数据：`env.scene[name].data`；接触用 `data.found`/`data.force`/`data.current_air_time`。
- 触地/离地用 `ContactSensorCfg(track_air_time=True)` 的 `current_air_time`，**不要**自己维护计数器。
- 地形量（`TerrainHeightSensor.data.heights`）在奖励里比观测滞后 1 步，可以接受。
- 代码风格：`from __future__ import annotations`，2 空格缩进，英文 docstring（Google Args），
  中文注释可，函数必须有类型注解。
- **禁止**修改 `kinematics.py / robot.py / commands.py / env_cfg.py / env_cfg_parkour.py / __init__.py`。

### 2.4 传感器（由 Lead 在 `env_cfg_parkour.py` 建，`parkour_mdp.py` 只用名字）

```python
terrain_scan = RayCastSensorCfg(name="terrain_scan",
    frame=ObjRef(type="body", name="base_link", entity="robot"),
    ray_alignment="yaw", pattern=GridPatternCfg(size=(0.5, 0.5), resolution=0.05),
    max_distance=1.0, exclude_parent_body=True, include_geom_groups=(0,))

base_height = TerrainHeightSensorCfg(name="base_height",
    frame=ObjRef(type="body", name="base_link", entity="robot"),
    ray_alignment="yaw", max_distance=1.0, exclude_parent_body=True,
    include_geom_groups=(0,))

wheel_contact = ContactSensorCfg(name="wheel_contact",
    primary=ContactMatch(mode="geom",
        pattern=("wheel_link_1_collision_0", "wheel_link_2_collision_0"), entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("force",), reduce="netforce", num_slots=2, track_air_time=True)
```

> `include_geom_groups=(0,)` 要求机器人 geom 不在 group 0：`robot.py` 里用
> `EntityCfg.geoms=(spec_cfg.GeomCfg(geom_names_expr=(".*",), group=2),)` 把机器人 geom 全部挪到 2。

## 3. 奖励权重（parkour，全部为"每控制步"增益）

沿用平地项（`track_forward_velocity 2.0 / track_yaw_rate 2.0 / track_leg_length 4.0 /
leg_length_abs -1.5 / upright 1.0 / pitch_l2 -4.0 / roll_l2 -1.5 / keep_legs_symmetric -0.5 /
action_rate_l2 -0.05 / joint_torques_l2 -5e-4 / joint_vel_l2 -1e-3 / alive 0.3`），
**改动与新增**：

| 项 | 权重 | 说明 |
| --- | --- | --- |
| `leg_length_rate_l2` | -0.05（原 -0.2） | 放松，否则压制蹬伸 |
| `stance_height_error` | 1.5 | 落地后回弹到指令高度 |
| `push_off_speed` | 0.4 | 促快速伸腿 |
| `flight_bonus` | 0.6 | 行进中腾空 |
| `landing_impact` | -0.3 | 缓冲落地 |
| `wheel_slip` | -0.2 | 上坡防打转 |
| `leg_length_abs` | -1.0 | 40 mm 行程下不要过强 |

## 4. 终止 / 事件 / 课程

- 终止：`time_out`；`fallen`(pitch 45°/roll 40°)；`chassis_contact`(2 N)；`low_base_relative`(0.55)；
  `out_of_terrain_bounds`(margin 0.25, `time_out=True`)；`terrain_traversed`(0.85, `time_out=True`)；`nan`。
- 事件：`reset_base` → `reset_parkour_base`（yaw 限 `(-0.12, 0.12)`，z `(0, 0.004)`，
  `drop_prob=0.25`、`drop_height_range=(0.10, 0.30)`）；`reset_joints`；`push_robot`（2–5 s）。
- 课程：
  - `terrain_levels` → `terrain_levels_distance`（`curriculum=True` 的地形行数 8，`max_init_terrain_level=2`）
  - `commands` → `command_curriculum`，阶段（`step` 以 `common_step_counter` 计）：
    `0: vx(0.0,0.4) wz(±0.3) L0(0.065,0.085)`；
    `2000×24: vx(0.0,0.6) wz(±0.5) L0(0.062,0.095)`；
    `6000×24: vx(-0.2,0.8) wz(±0.8) L0(0.060,0.100)`；
    `12000×24: vx(-0.3,1.0) wz(±1.0)`。
- `episode_length_s = 15`，`scale_rewards_by_dt=False`，物理同平地（`njmax` 提到 512）。

## 5. 本机验证（无 GPU / 未装 mjlab）

1. `python -m py_compile` 全部新文件；
2. `tools/verify_parkour.py`：AST 校验（导入的 mjlab 名字/字段是否存在于 1.6.0 源码）、
   地形几何断言（geom 在 patch 内、`origin.z` 与几何一致、无退化 size）、奖励/终止返回 shape 静态检查；
3. `tools/preview_terrains.py`：**只用 mujoco(CPU)** 把 6 个地形在 difficulty=0/0.5/1.0 下建成
   MjSpec 并渲染 PNG，人眼复核坡角/沟宽/落差/相对尺度；
4. `tools/check_leg_geometry.py`：机构腿长/站姿/闭环残差。
