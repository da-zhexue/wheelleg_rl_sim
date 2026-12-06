# mjlab 地形 / 课程 API 侦察报告（面向轮腿机器人复杂地形任务）

> 侦察对象：mjlab **1.6.0** 只读源码 `E:\Download\rl\sm_ws\mjlab_research\src\mjlab`
> 目标工程：`E:\Download\rl\wheelleg_rlsim`（当前只有 `TerrainEntityCfg(terrain_type="plane")`）
> 本文所有结论均来自逐行读源码，引用格式 `文件:行号`；**未运行任何 mjlab 代码**（本机未安装 mjlab/warp，也不应安装）。
> 本文不含任何对 `src/ppo/wheelleg_ppo/**` 的修改，只有第 5、6、9 节的**建议骨架**（未落地）。

---

## 0. 速览：12 条最关键的结论

| # | 结论 | 依据 |
|---|---|---|
| 1 | 地形只有两种 `terrain_type`：`"plane"` 和 `"generator"`。生成式地形才是复杂地形任务的入口。 | `terrains/terrain_entity.py:69-74`、`:136-162` |
| 2 | 子地形**不是** Isaac Lab 的 `mesh_terrain` 体系，而是「继承 `SubTerrainCfg` 并实现 `function(difficulty, spec, rng) -> TerrainOutput`，直接往 MuJoCo `MjSpec` 里塞 geom」。 | `terrains/terrain_generator.py:60-85` |
| 3 | **行 = 难度等级，列 = 地形类型**（仅 `curriculum=True`）。`curriculum=True` 时 `num_cols` 被**忽略**，列数恒等于 `len(sub_terrains)`。 | `terrains/terrain_generator.py:95-101`、`:157-161`、`:250-268` |
| 4 | 行沿 **X** 轴排布、列沿 **Y** 轴排布，整张网格以世界原点为中心；子地形内部坐标系的原点 = **patch 的角点**（不是中心），z 恒为 0。 | `terrains/terrain_generator.py:270-284` |
| 5 | 生成式地形下 **`env_spacing` 完全被忽略**；每个 env 的出生点由 `terrain_origins[level, type]` 决定，多个 env 可以落在同一 patch。 | `terrains/terrain_entity.py:192-214`、`:325-365`、`:109-125` |
| 6 | 课程函数**每次 env 重置时**被调用一次（不是每 N 步）：`_reset_idx` 首行 `curriculum_manager.compute(env_ids)`，早于 `sim.reset`/reset events，所以重置时 env_origins 已更新。 | `envs/manager_based_rl_env.py:581-590` |
| 7 | 官方 `terrain_levels_vel` 里 `assert isinstance(command_term, UniformVelocityCommand)`，本工程的 `WheelLegCommand` 直接继承 `CommandTerm`，**不能直接 import 复用，必须自己抄一份**（约 40 行）。 | `tasks/velocity/mdp/curriculums.py:45-46`；`tasks/commands.py:65` |
| 8 | 地形 geom 一律是 MuJoCo **group 0**（生成时没有任何 `group=` 参数）；官方 velocity 任务用 `include_geom_groups=(0,)` 表示"只看地形"。但**本工程的机器人 XML 也没有任何 `group=`**，所以加射线高度传感器前必须先给机器人 geom 分组。 | `tasks/velocity/velocity_env_cfg.py:46-70`；`assets/wheelleg.xml`（0 处 `group=`）；`asset_zoo/robots/unitree_go1/xmls/go1.xml:7,10` |
| 9 | `SceneCfg.extent` 只写 `mjModel.stat.extent`（可视化包围盒/相机尺度），与物理无关；大网格地形必须相应放大或留 `None`。 | `scene/scene.py:48-50`、`:68-69` |
| 10 | `TerrainEntityCfg.num_envs` / `env_spacing` 会被 `SceneCfg` **强制覆盖**，在别处设置无效。 | `scene/scene.py:265-270` |
| 11 | `HfRandomUniformTerrainCfg.scale_with_difficulty` 默认 `False` → **难度参数被忽略**，课程模式下整列同一粗糙度。斜坡 `slope_range` 的单位是**梯度（rise/run）不是角度**。 | `terrains/heightfield_terrains.py:406-410`、`:216-218` |
| 12 | 本机机器人：单轴两轮（左右各一，轴距≈0），腿长可用行程 18 mm，底盘离地仅 51.4 mm。→ **任何宽度 > 1 个轮径（0.06 m）的沟都必须靠跳跃**，且台阶/落差受 51 mm 离地间隙硬约束。 | `tasks/kinematics.py:46-105`、`tasks/robot.py:19` |

---

## 1. `TerrainEntityCfg` 全字段

### 1.1 字段表

`TerrainEntityCfg` 定义在 `terrains/terrain_entity.py:65-100`，继承 `EntityCfg`（`entity/entity.py:85-117`）。

| 字段 | 类型 | 默认 | 语义 | 行号 |
|---|---|---|---|---|
| `terrain_type` | `Literal["generator","plane"]` | `"plane"` | `"plane"`=无限大平面（其实是有限 box 平面）；`"generator"`=程序化网格地形 | `:69-71` |
| `terrain_generator` | `TerrainGeneratorCfg \| None` | `None` | `terrain_type="generator"` 时**必填**，否则 `_build_spec` 抛 `ValueError` | `:72-74`、`:136-140` |
| `env_spacing` | `float \| None` | `2.0` | **仅在 `plane`（以及 origins 为 None）时用于网格摆放**；generator 模式下被忽略 | `:75-77`、`:206-214` |
| `max_init_terrain_level` | `int \| None` | `None` | 初始难度行上限：`None` → `num_rows-1`（全难度随机）；否则 `min(值, num_rows-1)` | `:78-80`、`:341-348` |
| `num_envs` | `int` | `1` | **会被 `SceneCfg.num_envs` 覆盖**，别在这里设 | `:81-83`、`scene/scene.py:268` |
| `textures` | `tuple[TextureCfg,...]` | 1 个 checker 贴图 | 地面贴图；`()` 可关闭（例如改用 `dr.geom_rgba`） | `:84-88`、`:43-53` |
| `materials` | `tuple[MaterialCfg,...]` | 1 个 `groundplane` 材质 | 地面材质，`geom_names_expr=("terrain$",)` | `:89-93`、`:55-62` |
| `lights` | `tuple[LightCfg,...]` | 1 个 sun | 场景灯光，默认 `directional`，`pos=(0,0,1.5)` | `:94-97`、`:39-41` |
| `debug_vis` | `bool` | `False` | 为 env_origins / terrain_origins / flat_patches 加可视 site（group 4/5/3） | `:98-100`、`:164-167`、`:262-323` |
| *(继承)* `init_state` | `InitialStateCfg` | — | 地形无关节，实际不用 | `entity/entity.py:99` |
| *(继承)* `spec_fn` | `Callable[[], MjSpec]` | 抛错 | `TerrainEntity` 自己重写 `_build_spec`，**不用 `spec_fn`** | `entity/entity.py:100-102`、`terrain_entity.py:133-162` |
| *(继承)* `articulation` | `None` | — | 地形无关节 | `entity/entity.py:103` |
| *(继承)* `geoms` / `collisions` | `tuple[...]` | `()` | 可用于给地形 geom 改 group/friction/contype 等 | `entity/entity.py:116-117`、`:205-219` |

> `TerrainEntityCfg.build()` 被显式禁用（`terrain_entity.py:102-106`）——必须用 `TerrainEntity(cfg, device=...)`。

### 1.2 `num_envs` 与 `SceneCfg` 的关系

`Scene._add_terrain()`（`scene/scene.py:265-282`）做了两件事，顺序很关键：

```python
self._cfg.terrain.num_envs = self._cfg.num_envs     # scene.py:268
self._cfg.terrain.env_spacing = self._cfg.env_spacing  # scene.py:269
terrain = TerrainEntity(self._cfg.terrain, device=self._device)  # scene.py:270
```

也就是说：
- **env 数量只有一个真值源：`SceneCfg.num_envs`。** `TerrainEntityCfg.num_envs` 只是传参通道。
- `env_spacing` 同样被覆盖。但 generator 模式下 `_configure_env_origins(origins, proportions)` 走的是 `_compute_env_origins_curriculum`（`terrain_entity.py:197-205`），**该函数根本不读 `env_spacing`**，只有 `plane` 才走 `_compute_env_origins_grid(num_envs, env_spacing)`（`:212-214`、`:367-381`）。
- 结论：**generator 模式下 `env_spacing` 是死参数**（第 7 节还会再提）。

### 1.3 `textures` / `materials` / `lights` 的真实作用范围（易踩坑）

`textures/materials/lights` 是从 `EntityCfg` 继承来的，由 `Entity._apply_spec_editors()`（`entity/entity.py:169`、`:205-219`）在地形 spec **构建完成之后**按 `geom_names_expr` 正则施加。

- 默认材质 `geom_names_expr=("terrain$",)`（`terrain_entity.py:61`）只能匹配名字**以 `terrain` 结尾**的 geom → 只有 `plane` 模式的平面 geom（`_import_ground_plane` 里 `name="terrain"`，`terrain_entity.py:255-260`）会命中。
- 生成式地形的 geom 被统一命名为 `terrain_0, terrain_1, ...`（`terrain_generator.py:204-213`），**不匹配 `terrain$`**。想给生成地形加棋盘纹理，必须自己写 `geom_names_expr=("terrain_.*",)`（或 `"terrain.*"`）。
- 颜色分支有个前置条件：`_create_terrain_geom` 里所有上色逻辑都包在 `if terrain_geom.geom.material is not None:` 里面（`terrain_generator.py:309-319`）。也就是说 **`color_scheme` 只对"生成时就带 material 的 geom"生效**——实践中就是 heightfield 地形（它们自己 `add_geom(..., material=color_by_height(...))`，`heightfield_terrains.py:364`、`:535`、`:668`、`:836-845`、`:968-977`）。纯 box 地形（`primitive_terrains.py` 全部）在生成时没有 material，`color_scheme` 对它们基本无效。想让 box 地形有颜色：自己 `geom.rgba = ...` 赋初值，或在 `function()` 里直接 `add_geom(..., rgba=...)` / 自建 material。
- `lights` 与 `TerrainGeneratorCfg.add_lights` 是两套机制：前者在 `worldbody` 加 `LightCfg`，后者在地形 body 顶部加一盏 `mjLIGHT_DIRECTIONAL`（`terrain_generator.py:362-373`）。两者可并存。

### 1.4 `debug_vis` 会加什么（调试神技）

`terrain_entity.py:164-167` → `_add_env_origin_sites`（绿色球，group 4，半径 0.3）/ `_add_terrain_origin_sites`（蓝色球，group 5，半径 0.5）/ `_add_flat_patch_sites`（橙色扁盒，group 3，厚度 0.02）。注意这些是 **site**（无碰撞），可以长期开着看分布。

---

## 2. `TerrainGeneratorCfg` 全字段与「行=难度、列=类型」

### 2.1 字段表

定义在 `terrains/terrain_generator.py:88-126`（`@dataclass(kw_only=True)`）。

| 字段 | 类型 | 默认 | 语义 | 行号 |
|---|---|---|---|---|
| `seed` | `int \| None` | `None` | 地形生成随机种子；`None` → `np.random.randint(0,10000)` | `:90-91`、`:166-170` |
| `curriculum` | `bool` | `False` | 见 2.2/2.3，**决定"列"和"难度"的含义** | `:92-102` |
| `size` | `tuple[float,float]` | **必填** | 每个 patch 的 (x 长, y 长)，单位 m。会**回写**到每个 `SubTerrainCfg.size` | `:103-104`、`:163-164` |
| `border_width` | `float` | `0.0` | 整张网格外围的平坦裙边宽度（m） | `:105-106` |
| `border_height` | `float` | `1.0` | 裙边"高度"，实为向下延伸的厚度；顶面与 z=0 齐平（见 2.5） | `:107-108`、`:348-355` |
| `num_rows` | `int` | `1` | 行数 = 难度等级数（课程模式）。注意 env 是**随机**分配行的，多个 env 可共用同一 patch | `:109-113` |
| `num_cols` | `int` | `1` | 列数。**课程模式下被忽略**（用 `len(sub_terrains)`）；随机模式下按此值 | `:114-117`、`:157-161` |
| `color_scheme` | `Literal["height","random","none"]` | `"height"` | 上色策略（受 1.3 的限制） | `:118-120`、`:312-319` |
| `sub_terrains` | `dict[str, SubTerrainCfg]` | `{}` | 命名子地形；空 dict 直接 `ValueError` | `:121-122`、`:151-152` |
| `difficulty_range` | `tuple[float,float]` | `(0.0, 1.0)` | 难度取值区间：课程模式按行线性插值，随机模式均匀采样 | `:123-124`、`:232`、`:254-258` |
| `add_lights` | `bool` | `False` | 网格顶部加一盏平行光（`z = max(总宽,总高)*0.6`） | `:125-126`、`:362-373` |

### 2.2 两种模式：`curriculum=True/False` 的精确差别

| | `curriculum=False`（随机模式） | `curriculum=True`（课程模式） |
|---|---|---|
| 列数 | `cfg.num_cols` | **`len(cfg.sub_terrains)`（`num_cols` 被忽略）** `:157-161` |
| 每个 patch 的类型 | 按 `proportion` 归一化成概率随机抽 `:217-220,231` | 列号 `= sub_terrains 的插入序号` `:252,264` |
| 每个 patch 的难度 | `rng.uniform(*difficulty_range)` `:232` | `t = row/(num_rows-1)`；`difficulty = lo + (hi-lo)*t` `:254-258` |
| 行是否单调 | 否（行无意义） | **是：行号↑ ⇒ 难度↑** |
| `proportion` 的作用 | 抽样概率 `:217-220` | **只影响 env 出生分布**（见 2.4），不影响几何 |
| `num_rows=1` 特例 | — | `t = 0/(max(0,1)) = 0` ⇒ 所有行都是 `difficulty=lo` `:257` |

### 2.3 网格几何与 `terrain_origins` 的分配

```python
def _get_sub_terrain_position(self, row, col):      # terrain_generator.py:270-284
  rel_x = row * self.cfg.size[0]                    # 行 → +X
  rel_y = col * self.cfg.size[1]                    # 列 → +Y
  grid_offset_x = -self.cfg.num_rows * self.cfg.size[0] * 0.5
  grid_offset_y = -self._num_cols * self.cfg.size[1] * 0.5
  return np.array([grid_offset_x + rel_x, grid_offset_y + rel_y, 0.0])
```

要点：
- 返回值是 patch 的**角点**（docstring 明说 "position of the sub-terrain's corner (not center)"，`:271-275`），也是该 patch 内部坐标系的**原点**。
- 行 → X，列 → Y。因此 **机器人沿 Y 方向跑才是"跨行"**；但生成器本身不关心行进方向（见第 8 节的朝向问题）。
- 整个网格以世界原点为中心。`terrain_origins[row, col]` 存的是"世界坐标下的出生点"= 子地形返回的局部 origin + 角点位置（`_create_terrain_geom` 的 `spawn_origin = output.origin + world_position`，`:322`）。
- `world_position[2]` 恒为 `0.0`（`:284`）⇒ **出生点的 z 完全由子地形的 `origin[2]` 决定**，与整体网格无关。

### 2.4 `env_origins` 的分配（谁在什么时候算）

`TerrainEntity._compute_env_origins_curriculum(num_envs, origins, proportions)`（`terrain_entity.py:325-365`）：

```python
max_init_level = num_rows-1 if cfg.max_init_terrain_level is None \
                 else min(cfg.max_init_terrain_level, num_rows-1)   # :341-344
self.max_terrain_level = num_rows                                   # :345
self.terrain_levels = randint(0, max_init_level+1, (num_envs,))     # :346-348  ← 行：随机
# 列：按 proportion 分配（最大余数法，每个类型至少 1 个）
counts = _proportional_counts(num_envs, proportions)                # :15-36, :351
self.terrain_types = repeat_interleave(arange(num_cols), counts)    # :352-355
env_origins = origins[terrain_levels, terrain_types]                # :363-364
```

- `terrain_levels`（行/难度）**随机初始化**，范围 `[0, max_init_level]`；`terrain_types`（列/类型）**按 proportion 确定性分配**（不是随机）。
- `proportions` 来自 `[s.proportion for s in sub_terrains.values()]` 归一化（`terrain_entity.py:146-148`）。
- `proportion` 全相等时就是均匀分配；`num_envs < num_cols` 时按最大余数法分（保证不全 0 给某一类型，但**某些类型会分不到 env**，`_proportional_counts` 注释 `:15-20`）。
- docstring 里明确写了注意事项（`terrain_entity.py:116-125`）：**多个 env 可能落在同一个 (row,col) patch，即使 `num_envs > num_patches`；也一定有 patch 空着。**

### 2.5 边框（border）的真实形状

`_add_terrain_border`（`terrain_generator.py:335-360`）：

```python
border_size = (num_rows*size[0] + 2*bw, _num_cols*size[1] + 2*bw)
inner_size  = (num_rows*size[0],        _num_cols*size[1])
border_center = (0, 0, -border_height/2)
make_border(body, border_size, inner_size, height=abs(border_height), position=border_center)
```

`make_border` 用 4 个 box 拼一个"回"字形（`terrains/utils.py:139-211`），`position.z = -h/2` ⇒ box 占据 `z ∈ [-h, 0]`，**顶面与 z=0 齐平**。

> ⚠️ 这不是"围栏"，而是**一圈与地面齐平的裙边/地板**（向下延伸 20 m 也看不见）。机器人可以走到裙边上，此时它已经离开 patch 了 —— 所以官方用 `out_of_terrain_bounds`（把 `border_width` 也算进边界，`tasks/velocity/mdp/terminations.py:60-68`）来截断。

### 2.6 完整调用链（谁在什么时候调用）

构建期（一次性，`Scene.__init__` 内）：

```
SceneCfg                                                      scene/scene.py:29-54
└─ Scene.__init__                                             scene/scene.py:58-74
   ├─ (可选) spec.stat.extent = cfg.extent                     scene/scene.py:68-69
   └─ _add_terrain()                                          scene/scene.py:265-282
      ├─ terrain.num_envs/env_spacing ← SceneCfg              scene/scene.py:268-269
      └─ TerrainEntity.__init__ → Entity.__init__             entity/entity.py:163-171
         ├─ _build_spec()                                     terrains/terrain_entity.py:133-162
         │  ├─ TerrainGenerator(cfg, device)                  terrain_generator.py:150-191
         │  │    ├─ _num_cols = len(sub_terrains) if curriculum   :157-161
         │  │    ├─ 回写 sub_cfg.size = cfg.size                :163-164
         │  │    └─ 预分配 terrain_origins/num_rows/num_cols/3  :172
         │  │       与 flat_patches/num_rows/num_cols/N/3        :174-191
         │  ├─ TerrainGenerator.compile(spec)                 terrain_generator.py:193-213
         │  │    ├─ spec.worldbody.add_body(name="terrain")    :194
         │  │    ├─ _generate_curriculum_terrains / _random    :196-199
         │  │    │   └─ 逐个 patch: _create_terrain_geom      :286-333
         │  │    │       ├─ cfg.function(difficulty,spec,rng) :308
         │  │    │       ├─ geom.pos += world_position        :311
         │  │    │       ├─ 按 color_scheme 上色（有条件）     :312-319
         │  │    │       └─ 记录 flat_patches(+world_position):321-331
         │  │    ├─ _add_terrain_border                       :335-360
         │  │    ├─ _add_grid_lights                          :362-373
         │  │    └─ 命名 terrain_i 且 geom.mass = 0            :204-213
         │  ├─ _configure_env_origins(terrain_origins, props)  terrain_entity.py:148
         │  │    └─ _compute_env_origins_curriculum            :325-365
         │  │       └─ 写 terrain_levels/terrain_types/max_terrain_level/env_origins
         │  └─ (debug_vis) 加 site                              :164-167
         └─ _apply_spec_editors(): textures/materials/lights     entity/entity.py:169,205-219
```

运行期（每次 env 重置）：

```
ManagerBasedRlEnv._reset_idx(env_ids)                          envs/manager_based_rl_env.py:581-619
├─ 1. curriculum_manager.compute(env_ids)                      :582
│     └─ 每个 term: func(env, env_ids, **params)               managers/curriculum_manager.py:112-117
│        └─ terrain_levels_vel(...)                            tasks/velocity/mdp/curriculums.py:25-103
│           └─ terrain.update_env_origins(env_ids,up,down)     terrains/terrain_entity.py:216-234
│              ├─ terrain_levels += up - down                  :226
│              ├─ levels>=max_terrain_level → 随机重掷          :227-231
│              └─ env_origins[ids] = terrain_origins[levels,types]  :232-234
├─ 2. sim.reset(env_ids)                                       :583
├─ 3. scene.reset(env_ids)                                     :584
├─ 4. event_manager.apply(mode="reset")                        :586-590   ← 这里才真正把机器人放到 env_origins
│     └─ reset_base/reset_root_state_uniform                   envs/mdp/events.py:111-175（+env_origins：:157）
├─ 5. obs/action/reward/metrics reset                          :594-604
├─ 6. curriculum_manager.reset(env_ids) → 打日志               :606  →  managers/curriculum_manager.py:95-110
└─ 7. command/event/termination reset; episode_length_buf=0     :609-618
```

**关键顺序结论：课程先算出新 `env_origins`，再跑 reset events 把机器人放上去。** 顺序若反过来（先 reset 再算课程）就会把机器人放到"下一关"以外的位置。这是 mjlab 已经处理好的，自定义课程函数**不需要**关心顺序。

`randomize_env_origins`（`terrain_entity.py:236-251`）是**另一个独立入口**，只由 `envs/mdp/events.py:58-68` 的 `randomize_terrain` 事件调用（官方只在 play 模式挂，见 `tasks/velocity/config/go1/env_cfgs.py:245-249`）：它把 `terrain_levels` 和 `terrain_types` 都**重新均匀随机**，用于评估时覆盖全部地形。

---

## 3. `SubTerrainCfg` / `TerrainGenerator` 方法签名与坐标约定

### 3.1 `SubTerrainCfg`（抽象基类，`terrain_generator.py:60-85`）

```python
@dataclass
class SubTerrainCfg(abc.ABC):
  proportion: float = 1.0
  # 课程模式：控制该列分配多少 env（每类型恒定占 1 列）；
  # 随机模式：控制该 patch 的抽样概率。
  size: tuple[float, float] = (10.0, 10.0)
  # patch 的 (x, y) 尺寸；会被 TerrainGeneratorCfg.size 覆盖（:163-164），
  # 所以「子地形单独设置 size」是无效的。
  flat_patch_sampling: dict[str, FlatPatchSamplingCfg] | None = None

  @abc.abstractmethod
  def function(self, difficulty: float, spec: mujoco.MjSpec,
               rng: np.random.Generator) -> TerrainOutput: ...
```

**必须实现 `function`**，返回 `TerrainOutput`。`difficulty ∈ [difficulty_range]`（默认 0~1），由生成器算好后传入；`rng` 是整个 generator 共享的 numpy RNG（可复现）。

### 3.2 数据结构

```python
@dataclass
class TerrainGeometry:            # terrain_generator.py:40-47
  geom: mujoco.MjsGeom | None     # 必须属于 body "terrain"
  hfield: mujoco.MjsHField | None # 只有高度场地形填
  color: tuple[float,float,float,float] | None   # 仅 color_scheme="height" 时用

@dataclass
class TerrainOutput:              # terrain_generator.py:50-57
  origin: np.ndarray              # (3,) 出生点 [x,y,z]，子地形局部坐标
  geometries: list[TerrainGeometry]
  flat_patches: dict[str, np.ndarray] | None  # 每个 (N,3)，局部坐标

@dataclass
class FlatPatchSamplingCfg:       # terrain_generator.py:16-37
  num_patches: int = 10
  patch_radius: float = 0.5       # 检测平坦度的圆形足迹半径（m）；0=单像素
  max_height_diff: float = 0.05   # 足迹内允许的最大高差（m）
  x_range / y_range / z_range: tuple[float,float]  # 局部 x/y 与"世界高度"限制
  grid_resolution: float | None = None  # 检测网格分辨率，None=用 horizontal_scale
```

### 3.3 `TerrainGenerator` 关键方法

| 方法 | 签名 | 说明 | 行号 |
|---|---|---|---|
| `__init__` | `(self, cfg: TerrainGeneratorCfg, device: str = "cpu") -> None` | 空 `sub_terrains` 抛错；确定 `_num_cols`；回写 `size`；建 RNG；预分配 `terrain_origins(num_rows,_num_cols,3)` 与 `flat_patches[name](num_rows,_num_cols,max_N,3)` | `:150-191` |
| `compile` | `(self, spec: mujoco.MjSpec) -> None` | 往 spec 里加 body `"terrain"`、全部 patch、边框、灯；随后统一命名 `terrain_i` 并把 `geom.mass` 置 0 | `:193-213` |
| `_generate_random_terrains` | `(self, spec) -> None` | 随机模式 | `:215-248` |
| `_generate_curriculum_terrains` | `(self, spec) -> None` | 课程模式（列=类型、行=难度） | `:250-268` |
| `_get_sub_terrain_position` | `(self, row:int, col:int) -> np.ndarray` | patch **角点**的世界位置，z=0 | `:270-284` |
| `_create_terrain_geom` | `(self, spec, world_position, difficulty, cfg, sub_row, sub_col) -> np.ndarray` | 调 `cfg.function`、平移 geom、上色、收集 flat patch，返回世界系 spawn origin | `:286-333` |

### 3.4 坐标约定（**最重要的一节，写自定义地形前必读**）

1. **局部坐标系原点 = patch 角点**，patch 占据局部 `x ∈ [0, size[0]]`、`y ∈ [0, size[1]]`。绝大多数内置地形的中心是 `(size[0]/2, size[1]/2)`（例如 `primitive_terrains.py:115`、`:291`）。
2. **局部 → 世界只做平移**：`geom.pos = np.array(geom.pos) + world_position`（`terrain_generator.py:311`）。不动 `geom.quat`，不动 mesh 顶点。
   - 推论 A：想让 mesh 跟随平移，就**把 mesh 顶点写成局部坐标、geom 放在局部 `(0,0,0)`**（官方 `BoxTiltedGridTerrainCfg` 正是这么做的：顶点用局部坐标 `:1559-1585`，`geom pos=(0,0,0)` `:1595-1599`）。
   - 推论 B：`geom.pos` 是**原地修改**的，返回的 `MjsGeom` 对象不能再复用；每次 `function()` 都要新建 geom。
3. **`world_position.z ≡ 0`**（`:284`）。所以世界系 `env_origin.z == output.origin[2]`：
   - `BoxFlatTerrainCfg` → `0.0`（`primitive_terrains.py:47`）
   - `BoxPyramidStairsTerrainCfg` → `(num_steps+1)*step_height`（正，站在台顶，`:233-235`）
   - `BoxInvertedPyramidStairsTerrainCfg` → `-(num_steps+1)*step_height`（**负**，站在坑底，`:410-412`）
   - `HfPyramidSlopedTerrainCfg` → `max_physical_height`（坡顶，`heightfield_terrains.py:367-372`）
   - `HfDiscreteObstaclesTerrainCfg` → `origin_z_offset`（默认 0，`:847-849`）
   
   ⇒ **"origin 的 z 是否为 0" 没有统一答案：它是子地形自己声明的"落脚面高度"，必须与几何自洽，否则机器人会刷在半空或地面以下。**
4. **flat patch 也是局部坐标**，生成器统一 `+ world_position` 后存进 `(num_rows, num_cols, N, 3)`（`:321-331`）；某个 patch 没产出 patch 时，用该 patch 的 `spawn_origin` 填满（`:327-331`，保证 `reset_root_state_from_flat_patches` 永远拿到合法值）。
5. **geom 必须挂在 `spec.body("terrain")` 下**。`compile()` 先建好这个 body（`:194`），所有内置地形第一行都是 `body = spec.body("terrain")`。自己 `add_body` 会绕过"统一命名 + mass=0 + 调试选中"的收尾逻辑。
6. 高度场特例：MuJoCo 的 hfield **行沿 y、列沿 x**，所以所有 hfield 地形最后都做 `noise = np.ascontiguousarray(noise.T)`（`heightfield_terrains.py:318-319`、`:499-500`、`:630`、`:795-796`、`:938-939`），并且 `test_terrains.py:194-210` 专门测了这件事。写自定义 hfield 一定要转置。

---

## 4. 内置地形字段清单与几何含义

> 单位统一：长度 m、角度 deg（除 `slope_range` 是梯度）。`difficulty` 一律指 `TerrainGenerator` 算出的 `[lo,hi]` 归一化难度。
> `size`、`proportion`、`flat_patch_sampling` 是所有子地形共有字段，下表不再重复。

### 4.1 `BoxFlatTerrainCfg`（`primitive_terrains.py:40-51`）
无额外字段。局部中心 `(size/2,size/2)` 放一个顶面在 z=0 的 box（`make_plane`，厚 1.0 m，`terrains/utils.py:114-136`）。`origin=(size/2,size/2,0)`。
**用途：课程里的 "flat" 列 / 基准列。**

### 4.2 `BoxPyramidStairsTerrainCfg`（`:54-242`）
| 字段 | 类型/默认 | 含义 |
|---|---|---|
| `border_width` | `float=0.0` | 四周平坦边框宽（m）；`holes=True` 时忽略 |
| `step_height_range` | `(lo,hi)` **必填** | 每级台阶高（m），按难度线性插值：`h = lo + d*(hi-lo)`（`:79-81`） |
| `step_width` | `float` **必填** | 每级台阶的踏面进深（m），固定不随难度变 |
| `platform_width` | `float=1.0` | 顶部平台边长（m） |
| `holes` | `bool=False` | True 时台阶变"十字形"，四角挖空 |

几何：四级金字塔（top/bottom/left/right），`num_steps = min(int((size-2*bw-pw)/(2*step_width)), ...)`（`:84-92`）；第 k 级的 box 高 `(k+2)*step_height`、中心 `k*step_height/2`（`:134-136`）。`origin.z=(num_steps+1)*step_height`（台顶）。
**用途：上台阶 / 台阶冲击。本机器人可用的 `step_height_range` 上限约 0.02–0.06 m（见 §8）。**

### 4.3 `BoxInvertedPyramidStairsTerrainCfg`（`:245-419`）
**继承 4.2 的全部字段**，几何整体翻转为下沉阶梯（碗形）。`origin.z = -(num_steps+1)*step_height`（`:410-412`）。
**用途：下台阶 / "从高处落下"的反向形态；注意整块地形在 z=0 以下，`border_width>0` 时边框顶面仍在 z=0。**

### 4.4 `BoxOpenStairsTerrainCfg`（`:836-1008`）
| 字段 | 默认 | 含义 |
|---|---|---|
| `step_height_range` | `(0.1,0.2)` | 台阶高（m），难度↑⇒高 |
| `step_width_range` | `(0.4,0.8)` | 踏面进深（m），**难度↑⇒窄**（`:855-857`，反向插值） |
| `platform_width` | `1.0` | 中心平台边长 |
| `border_width` | `0.25` | 边框宽 |
| `step_thickness` | `0.05` | 悬空台阶板厚（m） |
| `inverted` | `True` | True=碗形（向外升高）；False=金字塔（中心高） |

特点：台阶是**悬空薄板**（只有 `step_thickness` 厚），下方是空的 —— 轮子踩空会掉下去，适合练"落点精度"。
**注意 `config.py` 的 `open_stairs` preset 默认 `inverted=False`（`terrains/config.py:192`），与类默认相反。**

### 4.5 `BoxRandomStairsTerrainCfg`（`:1011-1160`）
| 字段 | 默认 | 含义 |
|---|---|---|
| `step_width` | `0.8` | 踏面进深（m），固定 |
| `step_height_range` | `(0.1,0.3)` | 每级台阶高的采样区间（m） |
| `platform_width` | `1.0` | 顶部平台边长 |
| `border_width` | `0.25` | 边框宽 |

关键细节：每级高度是 **`rng.uniform(lo,hi) * (0.5 + 0.5*difficulty)`**（`:1061`）——难度 0 时仍有 50% 高度，**不会退化成平面**；且逐级累积（高随机）。
**用途：不规则台阶 / 抗扰动。`origin.z = 累积高度`（`:1159`）。**

### 4.6 `BoxRandomSpreadTerrainCfg`（`:725-833`）
| 字段 | 默认 | 含义 |
|---|---|---|
| `num_boxes` | `60` | 方块数量基准；实际 = `int(num_boxes*(0.5+0.5*d))`（`:743`） |
| `box_width_range` | `(0.3,1.0)` | 方块 x 边长（m） |
| `box_length_range` | `(0.3,1.0)` | 方块 y 边长（m） |
| `box_height_range` | `(0.05,1.0)` | 方块高（m）；实际高 = `h*(0.2+0.8*d)`（`:796`） |
| `box_yaw_range` | `(0.0,360.0)` | 方块绕 z 随机转角（**度**） |
| `add_floor` | `True` | 是否铺一层 z=0 地板 |
| `platform_width` | `1.0` | 中心平台边长（`add_floor=True` 时不额外加平台块，`:772-782`） |
| `border_width` | `0.25` | 边框宽 |

`origin=(size/2,size/2,0)`。**用途：随机障碍丛 / 密集落脚点。这是最容易"改造成沟槽场"的模板（把 box 变成负高度的槽，或直接不要 floor）。**

### 4.7 `BoxSteppingStonesTerrainCfg`（`:1163-1353`）
| 字段 | 默认 | 含义 |
|---|---|---|
| `stone_size_range` | `(0.4,0.8)` | 石头边长（m）；**难度↑⇒缩小**（`avg = smax - d*(smax-smin)`，`:1194-1195`） |
| `stone_distance_range` | `(0.2,0.5)` | 名义间距（m）；**只用 `[0]`（最紧）确定网格密度**，间隙随石头缩小而自动变大（`:1197-1213`，`[1]` 实际未被直接使用） |
| `stone_height` | `0.2` | 石头顶面相对 z=0 的高度（m） |
| `stone_height_variation` | `0.1` | 高度扰动（m），按难度缩放（`:1189,1332-1336`） |
| `stone_size_variation` | `0.1` | 尺寸扰动（m），按难度缩放 |
| `displacement_range` | `0.1` | 位置抖动（m），按难度缩放 |
| `floor_depth` | `2.0` | 坑深（m）；坑底在 `-floor_depth`（`:1258-1265`） |
| `platform_width` | `1.0` | 中心平台边长（会被网格对齐放大，`:1215-1240`） |
| `border_width` | `0.25` | 边框宽 |

`origin.z = stone_height`（`:1352`）。**用途：踩石头 / 落点选择；坑深 2 m 意味着踩空必死，是很强的学习信号。**

### 4.8 `BoxNestedRingsTerrainCfg`（`:1606-1760`）
| 字段 | 默认 | 含义 |
|---|---|---|
| `num_rings` | `5` | 同心环数 |
| `ring_width_range` | `(0.3,0.6)` | 环宽（m）；**难度↑⇒变窄**（`:1628-1629`） |
| `gap_range` | `(0.0,0.2)` | 环间沟宽（m）；**难度↑⇒变宽**（`:1672-1673`） |
| `height_range` | `(0.1,0.4)` | 环高区间（m）；**取中点固定，不随难度变**（`:1631`，注释 `:1612-1613`） |
| `platform_width` | `1.0` | 中心平台最小边长 |
| `border_width` | `0.25` | 边框宽（高度与环高一致，`:1637-1639`） |
| `floor_depth` | `2.0` | 环外坑深（m） |

`origin.z = ring_height = (h_lo+h_hi)/2`（`:1759`）。**用途：跨沟/绕环；"沟宽"是本任务"跨沟跳跃"最直接的内置载体。**

### 4.9 `BoxTiltedGridTerrainCfg`（`:1472-1603`）
| 字段 | 默认 | 含义 |
|---|---|---|
| `grid_width` | `1.0` | 每块方砖边长（m） |
| `tilt_range_deg` | `15.0` | 最大倾角（**度**）；实际 `max_tilt = deg2rad(tilt_range_deg * difficulty)`（`:1488`） |
| `height_range` | `0.1` | 砖块高度随机幅值（m）；实际 `height_range*difficulty`（`:1489`） |
| `platform_width` | `1.0` | 中心平台边长 |
| `border_width` | `0.25` | 边框宽 |
| `floor_depth` | `2.0` | 坑深（m） |

每块砖是一个独立的倾斜 mesh（8 顶点 / 12 三角面，`:1557-1585`），基准高 `base_h=0.2`（`:1499`）。`origin.z=base_h`。
**用途：倾斜落脚面 / 抗滑。对本机器人（单轴两轮）翻滚风险很高，是"高级"档素材。**

### 4.10 `HfPyramidSlopedTerrainCfg`（`heightfield_terrains.py:215-384`）
| 字段 | 默认 | 含义 |
|---|---|---|
| `slope_range` | **必填** `(lo,hi)` | 坡度**梯度 = rise/run**（不是角度！），按难度线性插值（`:238-245`）。梯度 0.7 ≈ 35° |
| `platform_width` | `1.0` | 中心平坦台边长（m），会被 `horizontal_scale` 取整 |
| `inverted` | `False` | True 时坡度取负（中心低四面高） |
| `border_width` | `0.0` | 平坦边框宽（m），**非 0 时必须 ≥ `horizontal_scale`**（`:247-251`） |
| `horizontal_scale` | `0.1` | 高度场网格分辨率（m/格） |
| `vertical_scale` | `0.005` | 高度量化步长（m/单位） |
| `base_thickness_ratio` | `1.0` | 高度场基座厚度 / 最大起伏 |

几何：2.5D 金字塔（x、y 两个方向都是 `xx*yy` 双线性），坡顶高度 `slope*size/2`（`:293`），中心有平台；`origin.z = max_physical_height`（`:367-372`，坡顶）。**注意 `config.py` 的 preset `slope_range=(0.0,0.7)`、`platform_width=2.0`（`terrains/config.py:76-80`）。**

> 用这个做"斜坡"要注意：它是**四面都升高的金字塔**，不是单向坡道。做单向"上坡跑道"必须自定义（见 §5）。

### 4.11 `HfRandomUniformTerrainCfg`（`:387-552`）
| 字段 | 默认 | 含义 |
|---|---|---|
| `noise_range` | **必填** `(lo,hi)` | 高度噪声幅值（m） |
| `noise_step` | `0.005` | 高度量化步长（m） |
| `downsampled_scale` | `None` | 采样点间距（m）；`None`=用 `horizontal_scale`；必须 ≥ `horizontal_scale`（`:430-438`） |
| `horizontal_scale` | `0.1` | 网格分辨率（m/格） |
| `vertical_scale` | `0.005` | 高度分辨率 |
| `base_thickness_ratio` | `1.0` | 基座厚度比 |
| `border_width` | `0.0` | 平坦边框宽（≥ `horizontal_scale`） |
| `scale_with_difficulty` | **`False`** | **默认关闭 ⇒ 难度被忽略，整列粗糙度一样**；True 时 `噪声幅值 *= difficulty`（`:406-410`、`:420-422`） |

`origin.z = (noise_lo+noise_hi)/2`（`:539`）。**课程模式下如果用这个，务必显式设 `scale_with_difficulty=True`，否则行间无难度差。**

### 4.12 `HfDiscreteObstaclesTerrainCfg`（`:688-861`）
| 字段 | 默认 | 含义 |
|---|---|---|
| `obstacle_height_mode` | `"choice"` | `"choice"`：每个障碍从 `[-h,-h/2,h/2,h]` 抽（**坑与凸包混合**）；`"fixed"`：全部 `+h`（`:690-692`、`:758-761`） |
| `obstacle_width_range` | **必填** `(lo,hi)` | 障碍宽度（m）；量化成 `horizontal_scale` 的整数倍，且步进 4 格采样（`:753`） |
| `obstacle_height_range` | **必填** `(lo,hi)` | 障碍高度（m），按难度插值（`:731-733`） |
| `num_obstacles` | **必填** `int` | 障碍个数 |
| `platform_width` | `1.0` | 中心无障碍平台边长（m），最后被清零（`:777-785`） |
| `horizontal_scale` | `0.1` | 网格分辨率 |
| `vertical_scale` | `0.005` | 高度分辨率 |
| `base_thickness_ratio` | `1.0` | 基座厚度比 |
| `border_width` | `0.0` | 边框宽 |
| `square_obstacles` | `False` | True 时 x/y 同宽 |
| `origin_z_offset` | `0.0` | **出生点额外抬高量（m）**，防止脚穿地（`:713-718`） |

`origin.z = origin_z_offset`（`:847-849`；`"choice"` 模式下几何整体下移使平台对齐 z=0，`:827-830`）。**用途：离散坑洞/凸包 —— 天然的"沟"与"坎"混合场。**

### 4.13 其余内置地形（速查）
| 类 | 字段（默认） | 位置 |
|---|---|---|
| `BoxRandomGridTerrainCfg` | `grid_width`, `grid_height_range`, `platform_width=1.0`, `holes=False`, `merge_similar_heights=False`, `height_merge_threshold=0.05`, `max_merge_distance=3`, `border_width=0.25`；**要求 size 为正方形** | `primitive_terrains.py:422-722` |
| `BoxNarrowBeamsTerrainCfg` | `num_beams=16`, `beam_width_range=(0.2,0.4)`, `beam_height=0.2`, `spacing=0.8`（**声明但未使用**）, `platform_width=1.0`, `border_width=0.25`, `floor_depth=2.0` | `:1356-1469` |
| `HfWaveTerrainCfg` | `amplitude_range`（必填）, `num_waves=1`, `horizontal_scale=0.1`, `vertical_scale=0.005`, `base_thickness_ratio=0.25`, `border_width=0.0` | `heightfield_terrains.py:555-685` |
| `HfPerlinNoiseTerrainCfg` | `height_range`（必填）, `octaves=4`, `persistence=0.5`, `lacunarity=2.0`, `scale=10.0`, `horizontal_scale=0.1`, `resolution=0.05`, `base_thickness_ratio=1.0`, `border_width=0.0` | `:864-993` |

### 4.14 现成 preset（`terrains/config.py`）
`ALL_TERRAIN_PRESETS` 注册了 `flat / pyramid_stairs / pyramid_stairs_inv / hf_pyramid_slope / hf_pyramid_slope_inv / random_rough / wave_terrain / discrete_obstacles / perlin_noise / box_random_grid / random_spread_boxes / open_stairs / random_stairs / stepping_stones / narrow_beams / nested_rings / tilted_grid`（`config.py:41-278`），并有 3 个组合：`ROUGH_TERRAINS_CFG`（10×20, 无课程）、`STAIRS_TERRAINS_CFG`（10×4, `curriculum=True`，**是最接近本项目需求的官方范例**）、`ALL_TERRAINS_CFG`（`config.py:283-342`）。

> `STAIRS_TERRAINS_CFG`（`config.py:304-333`）值得直接抄结构：`curriculum=True` + 4 个 `sub_terrains`（flat / easy / moderate / challenging），靠 preset 的 `step_height_range` 分档，而不是靠难度插值。**这种"多列=多技能、行=难度插值"的混合写法是官方推荐姿势。**

---

## 5. 自定义地形：可行性、骨架与坑

### 5.1 结论：完全可行，且这是唯一正确的路

mjlab 的地形系统就是为"用户自己写 `SubTerrainCfg` 子类"设计的：
- 抽象基类只要求实现 `function()`（`terrain_generator.py:76-85`）；
- 测试里就有一个 20 行的自定义地形范例 `_BoxesTerrainCfg`（`tests/test_terrains.py:141-161`），配套断言"自定义 geom 名保留、匿名 geom 回退成 `terrain_i`"（`:164-181`）；
- 不存在 Isaac Lab 那样的 trimesh/origin/`difficulty_sampler` 协议；**你返回什么 geom，场景里就是什么**。

所以"上坡跑道 + 坡顶起跳台 + 落地平台"、"高台落差"、"沟槽"这三类都可以用 box 拼出来（**不需要 mesh、不需要 hfield**），推荐用 box 而不是 hfield，原因：
1. box 的碰撞是精确解析形状，hfield 是离散采样且有 0.1 m 级分辨率 → 对 0.058 m 的腿长来说 hfield 网格太粗（`horizontal_scale=0.1` 就已经比轮子大 3 倍）；
2. box 边缘锐利，落地/擦碰行为可预期；hfield 边缘会被插值抹圆；
3. box 不需要 `flat_patch_sampling` 讨论（可以自己直接给出出生点）。

### 5.2 必须实现/返回什么

| 要求 | 细节 |
|---|---|
| 继承 `SubTerrainCfg` | `@dataclass(kw_only=True)` 装饰，字段带类型注解（生成器会用 `dataclasses.fields` 反射，`visualize_terrain.py:239-257`） |
| 实现 `function(self, difficulty, spec, rng) -> TerrainOutput` | 只读 `difficulty`；`rng` 用于随机 |
| geom 挂到 `spec.body("terrain")` | 否则不参与统一平移/命名/mass=0 |
| 所有坐标写**局部**坐标 | 原点=patch 角点，patch 占 `[0,size[0]]×[0,size[1]]` |
| 返回 `origin`（局部，含 z） | z = 落脚面高度；`x,y` 一般是 `size/2` |
| 可选返回 `flat_patches` | `dict[str,(N,3)]`，局部坐标；不给就 `None`（生成器会用 spawn_origin 兜底） |
| memset 稳定退化 | `size=0`、`num_steps=0` 时不能产生退化 geom（MuJoCo 会拒绝非正 size）。官方统一用 `np.maximum(1e-6, ...)` 包住每个 half-size（如 `primitive_terrains.py:140-144`） |

### 5.3 最小可用骨架（**建议放在 `src/ppo/wheelleg_ppo/tasks/terrains.py`，本报告不落地**）

```python
"""wheel-leg 自定义地形（mjlab 1.6.0 SubTerrainCfg 协议）。

局部坐标系：原点 = patch 角点，patch 占 [0, size[0]] x [0, size[1]]，z 向上。
所有 geom 必须加到 spec.body("terrain") 上，生成器负责整体平移到世界坐标。
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains import SubTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput

_MIN = 1e-6


def _add_box(body, center, half, rgba, yaw: float = 0.0):
  """加一个 box（center/half 用局部坐标），返回 MjsGeom。"""
  geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=tuple(max(_MIN, h) for h in half),
      pos=tuple(center),
  )
  geom.rgba = rgba
  if yaw:
    # MuJoCo 四元数是 (w, x, y, z)
    geom.quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
  return geom


@dataclass(kw_only=True)
class RampLaunchTerrainCfg(SubTerrainCfg):
  """上坡跑道 + 坡顶起跳台 + 更低的落地平台。

  布局沿 patch 局部 **+x**：平地助跑 -> 斜坡 -> 起跳台 -> (空中) -> 落地平台。

  ⚠️ 朝向：generator 里"行"也沿 x（`terrain_generator.py:277`），但本机器人
  在世界系里 yaw=0 时朝 **+y**（`BASE_QUAT` 绕 x 转 90°，见 `tasks/robot.py:18`）。
  所以用这个地形时，reset 事件的 yaw 必须固定为 **-π/2** 让机器人朝 +x；
  或者把整套几何绕 z 转 90° 改成沿 +y 铺（然后 yaw 固定为 0）。
  """

  # 几何参数（米）
  approach: float = 0.30
  """起跳前的平地助跑段长度，m（出生点在这段上）。"""
  ramp_angle_deg: float = 10.0
  """跑道倾角，deg。"""
  ramp_length: float = 0.80
  """跑道沿 x 的长度（水平投影），m。"""
  lip_length: float = 0.10
  """起跳台（lip）长度，m；台面高度 = 坡顶抬高 rise。"""
  landing_drop: float = 0.03
  """落地平台相对起跳台顶的高度差，m（正=更低/向下跳）。"""
  landing_length: float = 0.80
  """落地平台长度，m。"""
  runway_width: float = 0.80
  """跑道宽度（y 方向），m；两侧用护栏 box 封住，避免掉出边界。"""
  border_width: float = 0.05
  """四周实体边框宽，m。"""
  color: tuple[float, float, float, float] = (0.55, 0.55, 0.58, 1.0)

  def function(self, difficulty, spec, rng):
    del rng  # 本地形是确定性的

    body = spec.body("terrain")
    geometries: list[TerrainGeometry] = []
    slab_t = 0.50                       # 坡体/平台厚度，m（向下延伸，保证实心）

    # 难度插值：只放大倾角（也可改成全部随难度缩放）。
    angle = np.deg2rad(self.ramp_angle_deg) * (0.5 + 0.5 * difficulty)
    rise = self.ramp_length * np.tan(angle)

    x0 = self.border_width
    y0 = self.size[1] / 2.0             # 跑道中线
    half_w = self.runway_width / 2.0

    # --- 1) 平地助跑段（top = 0）---------------------------------------
    g = _add_box(
        body,
        center=(x0 + self.approach / 2.0, y0, -slab_t / 2.0),
        half=(self.approach / 2.0, half_w, slab_t / 2.0),
        rgba=self.color,
    )
    geometries.append(TerrainGeometry(geom=g))

    # --- 2) 跑道：一块倾斜 box -----------------------------------------
    #  box 绕自身中心旋转，所以中心要放在"坡面中点沿法向向下 slab_t/2"，
    #  这样顶面才严格过 (x1, 0) -> (x1+ramp_length, rise) 这条线。
    x1 = x0 + self.approach
    run_len = float(np.hypot(self.ramp_length, rise))
    mid = np.array([x1 + self.ramp_length / 2.0, y0, rise / 2.0])
    normal = np.array([-np.sin(angle), 0.0, np.cos(angle)])   # 坡面法向（朝上）
    center = mid - normal * (slab_t / 2.0)
    g = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(run_len / 2.0, half_w, slab_t / 2.0),
        pos=tuple(center),
    )
    # 绕 y 轴转 -angle 才能把 +x 抬向 +z（R_y(-θ)·(1,0,0) = (cosθ, 0, sinθ)）。
    # MuJoCo 四元数是 (w, x, y, z)。
    g.quat = np.array([np.cos(-angle / 2), 0.0, np.sin(-angle / 2), 0.0])
    g.rgba = self.color
    geometries.append(TerrainGeometry(geom=g, color=self.color))

    # --- 3) 起跳台：水平小平台，顶面 = rise ------------------------------
    lip_x0 = x1 + self.ramp_length
    g = _add_box(
        body,
        center=(lip_x0 + self.lip_length / 2.0, y0, (rise - slab_t) / 2.0),
        half=(self.lip_length / 2.0, half_w, (rise + slab_t) / 2.0),
        rgba=(0.85, 0.55, 0.25, 1.0),
    )
    geometries.append(TerrainGeometry(geom=g))

    # --- 4) 落地平台：顶面 = rise - landing_drop -------------------------
    land_top = rise - self.landing_drop
    land_x0 = lip_x0 + self.lip_length
    g = _add_box(
        body,
        center=(land_x0 + self.landing_length / 2.0, y0, (land_top - slab_t) / 2.0),
        half=(self.landing_length / 2.0, half_w, (land_top + slab_t) / 2.0),
        rgba=self.color,
    )
    geometries.append(TerrainGeometry(geom=g))

    # --- 5) 两侧护栏（防止横向掉出跑道）---------------------------------
    for sign in (-1.0, 1.0):
      g = _add_box(
          body,
          center=(self.size[0] / 2.0, y0 + sign * (half_w + 0.02), 0.10),
          half=(self.size[0] / 2.0 - self.border_width, 0.02, 0.10),
          rgba=(0.30, 0.30, 0.32, 1.0),
      )
      geometries.append(TerrainGeometry(geom=g))

    # --- 6) 出生点：助跑段中部、贴地 ------------------------------------
    origin = np.array([x0 + 0.10, y0, 0.0])
    return TerrainOutput(origin=origin, geometries=geometries)


@dataclass(kw_only=True)
class TrenchTerrainCfg(SubTerrainCfg):
  """平台 -- 沟槽 -- 平台：练"跨沟跳跃"，或直接掉进沟里（沟底可设浅）。"""

  approach: float = 0.6
  """起跳前平台长度，m。"""
  gap_width: float = 0.10
  """沟宽，m（决定是否需要起跳）。"""
  landing: float = 0.6
  """落地平台长度，m。"""
  drop: float = 0.20
  """沟底相对平台面的深度，m（浅=可爬出，深=必死）。"""
  platform_width: float = 0.8
  border_width: float = 0.05

  def function(self, difficulty, spec, rng):
    del rng
    body = spec.body("terrain")
    geometries: list[TerrainGeometry] = []

    gap = self.gap_width * (0.5 + 0.5 * difficulty)   # 难度↑ => 更宽
    half_w = self.platform_width / 2.0
    y0 = self.size[1] / 2.0
    h = 0.10                                        # 平台板厚，m

    # 出发平台：x ∈ [border, border+approach]
    x0 = self.border_width
    g = _add_box(
        body,
        center=(x0 + self.approach / 2.0, y0, -h / 2.0),
        half=(self.approach / 2.0, half_w, h / 2.0),
        rgba=(0.55, 0.55, 0.58, 1.0),
    )
    geometries.append(TerrainGeometry(geom=g))

    # 落地平台：隔开一个 gap
    x1 = x0 + self.approach + gap
    g = _add_box(
        body,
        center=(x1 + self.landing / 2.0, y0, -h / 2.0),
        half=(self.landing / 2.0, half_w, h / 2.0),
        rgba=(0.55, 0.55, 0.58, 1.0),
    )
    geometries.append(TerrainGeometry(geom=g))

    # 沟底：顶面放在 -drop（**不能**放在 z=0，否则沟被填平了）
    t = 0.05
    g = _add_box(
        body,
        center=(self.size[0] / 2.0, y0, -self.drop - t / 2.0),
        half=(self.size[0] / 2.0, half_w, t / 2.0),
        rgba=(0.12, 0.12, 0.12, 1.0),
    )
    geometries.append(TerrainGeometry(geom=g))

    origin = np.array([self.border_width + 0.10, y0, 0.0])
    return TerrainOutput(origin=origin, geometries=geometries)
```

> 骨架里这 4 处细节是**故意**这么写的，正好演示坑：
> - 倾斜 box 用 `quat` 旋转，且**中心放在坡面中点沿法向下方 `slab_t/2`**——只有这样才能让旋转后的顶面严格落在坡线两端点上（直接放中点会偏 `t/2·(1-cosθ)`）。
> - 几何实体向下延伸 `slab_t`，保证坡体是实心而不是一张纸（MuJoCo 薄板会让轮子穿模）。
> - 所有 half-size 都经过 `max(_MIN, ...)`，退化难度（`difficulty=0`、`gap=0`）时不会产生非正尺寸。
> - 沟底顶面必须放在 `-drop`，**不能**放在 z=0（否则沟被自己填平，白做）。

### 5.4 必踩的 8 个坑

| # | 坑 | 怎么避 | 证据 |
|---|---|---|---|
| 1 | **坐标用了世界系或以为原点是 patch 中心** → 地形全部偏移/重叠 | 一律用局部坐标，原点=角点；想要"以中心为原点"就自己 `+ size/2` | `terrain_generator.py:270-284,311` |
| 2 | **`origin[2]` 与几何不自洽** → 机器人刷在半空/地下，第一步就砸下去，学不到东西 | 把 origin 当作"落脚面 y 值"显式算出来；`box` 的顶面 = `center.z + half.z` | `primitive_terrains.py:233-235`、`:410-412` |
| 3 | **geom 加错 body / 自己 `add_body`** → 不参与平移、不参与 `mass=0`、`debug_vis` 选不中 | 只用 `spec.body("terrain")` | `terrain_generator.py:194,204-213` |
| 4 | **退化 geom 让 `spec.compile()` 抛错**（`size parameter is not positive`） | 所有 half-size 用 `np.maximum(1e-6, ...)`；高度场用 `_MIN_HFIELD_HEIGHT` | `primitive_terrains.py:140-144`；`heightfield_terrains.py:30,944-947` |
| 5 | **纯 box 地形没有颜色、`color_scheme` 不生效** | 在 `add_geom` 里自己给 `rgba`，或提供匹配 `terrain_.*` 的 material | `terrain_generator.py:309-319`；`terrain_entity.py:61`；§1.3 |
| 6 | **`size` 想按子地形单独设** → 被覆盖 | 只用 `TerrainGeneratorCfg.size` | `terrain_generator.py:163-164` |
| 7 | **碰撞组（group）**：想让"地形专用射线"只打地形，纯 box 地形和机器人都在 group 0 | 在 `TerrainEntityCfg.geoms` 里给地块改 group，或在机器人 XML 里给 geom 加 `group="2"/"3"`（官方 asset 就这么干） | §7.4、`asset_zoo/.../go1.xml:7,10` |
| 8 | **纹理**：`texuniform/texrepeat` 只对带 material 的 geom 有效，且 `geom_names_expr` 是**正则**不是 glob | 用 `("terrain_.*",)`；高度场自带 `hf_material_<uuid>` | `spec_config.py:203-222`、`terrain_entity.py:55-62` |

### 5.5 一个"能不能用内置搞定"的对照

| 需求 | 内置能否 | 建议 |
|---|---|---|
| 上坡（单向跑道） | ✗（`HfPyramidSloped` 是四向金字塔） | 自定义（见骨架）或退而求其次用 `HfPyramidSloped` + `inverted` |
| 坡顶起跳台 | ✗ | 自定义（跑道 + lip 两块 box） |
| 沟槽（平台-沟-平台） | △（`nested_rings` 是环形沟，`discrete_obstacles` 是随机坑） | 自定义最省心 |
| 高台落差（落地区） | △（`pyramid_stairs_inv` / `open_stairs(inverted=True)` 是阶梯下降） | 自定义一块平台 + 一块低地即可 |
| 原地跳跃/落地缓冲 | ✓ | `BoxFlatTerrainCfg` + `flat_patch_sampling` 即可（甚至 flat 就够） |
| 台阶/不规则台阶 | ✓ | `pyramid_stairs` / `random_stairs` |
| 踩石头/落点 | ✓ | `stepping_stones` |

---

## 6. 课程学习

### 6.1 `CurriculumTermCfg` 与 `CurriculumManager`

```python
@dataclass(kw_only=True)
class CurriculumTermCfg(ManagerTermBaseCfg):   # managers/curriculum_manager.py:18-26
  pass
```
继承来的字段只有两个（`managers/manager_base.py:17-61`）：

| 字段 | 类型 | 语义 |
|---|---|---|
| `func` | `Any` | 可调用对象；**也可以是类**，会被自动实例化成 `func(cfg=term_cfg, env=env)`（`manager_base.py:146-147`） |
| `params` | `dict[str, Any]` | 以 `**kwargs` 传给 `func`；**其中的 `SceneEntityCfg` 会被自动 `resolve`**（`manager_base.py:143-145`） |

调用时机与参数（`curriculum_manager.py:112-117`）：

```python
def compute(self, env_ids=None):
  if env_ids is None: env_ids = slice(None)
  for name, term_cfg in zip(...):
    state = term_cfg.func(self._env, env_ids, **term_cfg.params)
    self._curriculum_state[name] = state
```

- **唯一调用点**：`ManagerBasedRlEnv._reset_idx`（`envs/manager_based_rl_env.py:582`）—— 即**每次有 env 重置时**，`env_ids` 就是这批重置的 env。不是"每 N 步"，也不是全量 env（除非全部重置）。
- 返回值 `state`（可 `dict[str, Tensor]`）会被缓存，并在 `curriculum_manager.reset(env_ids)`（`:606`）里转成 `extras["log"]["Curriculum/<term>/<key>"]`（`curriculum_manager.py:95-110`），最终进 TensorBoard/wandb。
- 若 `cfg.curriculum` 为空 dict，环境用 `NullCurriculumManager`（`envs/manager_based_rl_env.py:337-339`、`curriculum_manager.py:132-155`），所有调用 no-op。**play 模式就靠这个关课程。**

### 6.2 `terrain_levels_vel` 的完整逻辑（`tasks/velocity/mdp/curriculums.py:25-103`）

签名：

```python
terrain_levels_vel(env, env_ids, command_name, asset_cfg=SceneEntityCfg("robot"),
                   promotion_fraction=0.8, min_commanded_distance=1.0) -> dict[str, Tensor]
```

逐步：

1. **取地形**：`terrain = env.scene.terrain`，`terrain_generator = terrain.cfg.terrain_generator`（`:40-43`）。
2. **取命令项并强类型断言**：`command_term = env.command_manager.get_term(command_name)`，`assert isinstance(command_term, UniformVelocityCommand)`（`:45-46`）← **复用的最大障碍**。
3. **实际走了多远**：`distance = ||root_link_pos_w[ids,:2] - episode_start_pos_w[ids]||`（`:49-52`）。两者都是**世界系 xy**（`velocity_command.py:49-51,240-242`），所以 env_origins 的平移自动抵消。
4. **"欠了多远"**：`time_left = max_episode_length_s - episode_length_buf[ids]*step_dt`；`commanded_distance = ||commanded_displacement_w[:2]|| + ||command[:2]||*time_left`（`:56-59`）。`commanded_displacement_w` 是命令速度对时间的积分（`velocity_command.py:108-118`）——**提前摔倒不会减少要求**（避免"摔倒逃课"）。
5. **升级判定**：
   ```python
   move_up = distance > clamp(commanded_distance * 0.8, max=size[0]/2)   # :62-64
   move_up &= commanded_distance >= min_commanded_distance               # :65
   ```
   - 上限 `size[0]/2`：patch 只有这么大，不可能要求走完整个 patch。
   - `min_commanded_distance=1.0`：**命令太小的 env 永不升级**，防止"站着不动被漂移带飞"。
6. **降级判定**：
   ```python
   move_down = distance < commanded_distance * 0.5     # :69
   move_down &= ~move_up                               # :70
   ```
7. **首次重置保护**：`if env.common_step_counter == 0: move_up/move_down = False`（`:76-78`）。否则初始重置时"出生点到自身"的距离计算会误判，把所有 env 从 0 级顶到 1 级，绕过 `max_init_terrain_level`。**（`tests/test_velocity_terrain_curriculum.py:71-113` 有 4 个用例覆盖这些分支，可直接当行为规范读。）**
8. **落盘**：`terrain.update_env_origins(env_ids, move_up, move_down)`（`:81`）→ 见 2.6 的公式：`levels += up-down`；`levels >= max_terrain_level(=num_rows)` 时**随机重掷**（不是夹到顶）；`levels < 0` 夹到 0；`env_origins = terrain_origins[levels, types]`（`terrain_entity.py:226-234`）。
9. **日志**：返回 `{"mean":..., "max":...}`；课程模式下（`num_cols == len(sub_terrains)`）再按地形类型逐个给 `mean`（`:84-101`）。

### 6.3 非官方任务如何复用（**本工程的具体结论**）

实测本仓库：

| 官方函数 | 能否直接 import | 原因 |
|---|---|---|
| `terrain_levels_vel` | **不能** | 第 46 行 `assert isinstance(command_term, UniformVelocityCommand)`；`WheelLegCommand` 直接继承 `CommandTerm`（`tasks/commands.py:65`），会 `AssertionError` |
| `commands_vel` | **不能** | 返回 dict 里无条件读 `cfg.ranges.lin_vel_y / lin_vel_z`（`curriculums.py:120-130`），而 `WheelLegCommandCfg.Ranges` 只有 `lin_vel_x / ang_vel_z / leg_length`（`tasks/commands.py:40-46`）→ `AttributeError` |

三条可选路线，推荐度从高到低：

1. **抄一份到 `tasks/curriculums.py`（强烈推荐）**。`terrain_levels_vel` 只有 ~40 行有效逻辑，且它依赖的三件事都很容易在本工程满足：
   - `env.scene.terrain` / `terrain.cfg.terrain_generator`：已有；
   - `asset.data.root_link_pos_w`：已有；
   - 「命令欠账」：不需要 `UniformVelocityCommand`，用 `WheelLegCommand` 自己的量即可（例如"积分 |vx|·dt" 与"期望位移"）。
   
   额外好处：可以把升级判据换成**"跳跃/落地类指标"**（存活时长、落地冲击、坡上停留时间），比"走了多远"更贴合本任务。
2. **给 `WheelLegCommand` 加三个属性**（`episode_start_pos_w`、`commanded_displacement_w`、`command[:, :2]` 语义），并让它**继承 `UniformVelocityCommand`**（去掉自己的 `_command` 语义会牵动观测/奖励，风险中等）。做完后官方函数可直接用，但 `commands_vel` 仍不能用（缺 `lin_vel_y`）。
3. **子类化：`class TerrainCurriculum(UniformVelocityCommand)` 假继承**——不推荐，会污染类型检查。

> 无论哪条路，**都不要去改 `mjlab` 源码**（`E:\Download\rl\sm_ws\mjlab_research` 是只读研究副本，线上还跑着 pip 装的另一份）。

### 6.4 课程推进的实际节奏（经验数字）

- 课程只在**重置时**推进一次，所以"推进速度 ≈ 每 episode 一次"。
- 一个 env 想从 0 级升到 num_rows-1 级，需要**连续 num_rows-1 个 episode 都达标**；降级条件宽松（走不到一半就降），所以等级会来回震荡——这是设计意图，不必"修好"。
- 到达顶级后会被**随机重掷**（`terrain_entity.py:227-231`），所以你在日志里会看到 `mean` 长期低于 `max`。
- 想让课程更快：`num_rows` 小一点（6–8）、`promotion_fraction` 调小（0.6）、`min_commanded_distance` 调小（0.2–0.3，因为本机器人速度只有 0.5 m/s）。

---

## 7. 场景 / 物理注意点

### 7.1 多 env 时 terrain patch 会不会互相遮挡？

**不会。** patch 之间是**严格平铺**：patch 尺寸 `size`、行列间距就是 `size`（`terrain_generator.py:277-278`），邻接 patch 在 x/y 上首尾相接，不会重叠。唯一的交叠来自"子地形自己画出边界"——例如很多 box 地形有 `border_width` 边框（画在 patch 内），`make_border` 的外框尺寸恰好等于 `size`（`primitive_terrains.py:104-110`），所以也不会越界。**自定义地形必须自己保证不越出 `[0,size[0]]×[0,size[1]]`，生成器不做裁剪。**

> 注意 patch 相接处的**高度跳变**：相邻两列地形高度不同（一个 `pyramid_stairs` 顶面 0.1 m，一个 `nested_rings` 顶面 0.25 m），接缝是一条陡坎。机器人跑出 patch 边界时可能撞上/掉下这条坎。官方靠 `out_of_terrain_bounds` 截断（`tasks/velocity/mdp/terminations.py:32-68`）/ `terrain_edge_reached`（`:71-101`）缓解。

### 7.2 `SceneCfg.extent` 与地形大小

```python
extent: float | None = None           # scene/scene.py:48-50
"""Override for mjModel.stat.extent. If None, MuJoCo computes it automatically."""
...
if self._cfg.extent is not None:
  self._spec.stat.extent = self._cfg.extent   # scene/scene.py:68-69
```

`stat.extent` 是 MuJoCo 的**可视化包围盒半尺寸**（影响默认相机距离、渲染裁剪、力箭头缩放等），**不影响物理**。本仓库现在是 `extent=2.0`（`tasks/env_cfg.py:296`），配 `plane` 正好。切成大网格地形后：
- 若保留 2.0，视角/阴影会只覆盖一小块，且 `viewer.distance=0.9`（`env_cfg.py:332`）配大网格会非常难受；
- 建议 `extent=None`（让 MuJoCo 自己算），或显式给 `≈ 网格半宽`（例如 `num_rows*size[0]/2`）。

另外 `TerrainGenerator` 里 `geom.mass = 0`（`terrain_generator.py:204-213`）是有原因的：几千个 geom 会让 terrain body 有几百万 kg，污染 `stat.meanmass`。**自定义地形不需要也不能自己设 mass。**

### 7.3 `env_spacing` 在 generator 模式下是否被忽略

**是，完全忽略。** 证据链：
- `Scene._add_terrain` 把 `env_spacing` 塞进 `TerrainEntityCfg`（`scene.py:269`）；
- `_configure_env_origins(origins=terrain_origins, ...)`（`terrain_entity.py:148`）走 `if origins is not None` 分支（`:197-205`）；
- 该分支只调 `_compute_env_origins_curriculum`（`:203`），其内部**根本不读 `cfg.env_spacing`**（`:325-365`）；
- 只有 `plane`（origins=None）才走 `_compute_env_origins_grid(num_envs, env_spacing)`（`:206-214`、`:367-381`）。

> 后果：generator 模式下 `env_spacing` 设成什么都不影响行为，**不要指望它把机器人拉开**；拉开靠 `size`。

### 7.4 地形 geom 的 group 与"只打地形"的射线

- 生成的地形 geom **没有显式 group** ⇒ 全部是 MuJoCo 默认 **group 0**（`terrain_generator.py` 全文没有 `group=`；唯一带 group 的是 `terrain_entity.py:278/300/322` 的**调试 site**，group 4/5/3）。
- 官方 velocity 任务的注释写得很直白：`include_geom_groups=(0,),  # Terrain only`（`tasks/velocity/velocity_env_cfg.py:53`、`:63`）。这能成立的前提是**机器人 geom 不在 group 0**——官方 asset 就是这么做的（`asset_zoo/robots/unitree_go1/xmls/go1.xml:7` 视觉 geom `group="2"`、`:10` 碰撞 geom `group="3"`；site 是 `group="5"`）。
- **本仓库的 `assets/wheelleg.xml` 一个 `group=` 都没有** ⇒ 机器人所有 geom 也在 group 0。若直接抄 `include_geom_groups=(0,)` 的 `terrain_scan`，射线会打到自己的腿上（`exclude_parent_body=True` 只排除射线源那一根 body，`sensor/raycast_sensor.py:419-420,549-555`）。
- 两条解法（都要改，但都在自己仓里）：
  1. 给机器人 XML 的视觉/碰撞 geom 加 `group="2"/"3"`（官方做法，最干净）；
  2. 用 `TerrainEntityCfg.geoms=(GeomCfg(geom_names_expr=("terrain_.*",), group=0),)` 把地形钉在 0（本来就是），并给机器人 geoms 设 group=2 —— 用 `EntityCfg.geoms` 同样可以做到，不必手改 XML。

### 7.5 其它容易踩的工程细节

| 事项 | 说明 | 依据 |
|---|---|---|
| **所有地形 geom 在同一个 body `"terrain"`** | 所以现有的 `ContactMatch(mode="body", pattern="terrain")`（`tasks/env_cfg.py:287`）在两种 `terrain_type` 下都成立（`plane` 也建了同名 body，`terrain_entity.py:255-260`） | `terrain_generator.py:194` |
| **接触匹配上限** | 地块数量上升后，`contact_sensor_maxmatch=64`（`env_cfg.py:313`）可能需要调大 | `env_cfg.py:314` |
| **`nconmax` / `njmax`** | 地形只是静态几何，不增加约束，但**落地瞬间**接触数会上升；`njmax=256` 在小地形上够用，复杂地形建议 ≥ 512 | `env_cfg.py:311-322` |
| **地形 body 的 geom 命名** | 匿名 geom 会被改名 `terrain_i`，**自定义名字保留** | `terrain_generator.py:205-207`；`tests/test_terrains.py:164-181` |
| **随机性可复现** | 地形用 `TerrainGeneratorCfg.seed`（`terrain_generator.py:166-170`）；env 用的 `env.cfg.seed` 是另一套 | 同上 |
| **`play` 模式必须关课程 + 换随机地形** | 官方 recipe：`cfg.curriculum = {}`、`cfg.events["randomize_terrain"]`、`terrain_generator.curriculum = False`、缩小 `num_rows/num_cols`、加大 `border_width` | `tasks/velocity/config/go1/env_cfgs.py:237-257` |
| **地形生成发生在 `Scene.__init__`** | 之后改 `cfg.terrain.terrain_generator` 无效（要重建 Scene）。这就是为什么官方 play 分支在 `env_cfg` 工厂里改，而不是运行时改 | `scene/scene.py:70`；`go1/env_cfgs.py:251-256` |

---

## 8. 本机器人的地形尺度建议

### 8.1 已知量与假设（全部显式列出）

| 量 | 值 | 来源 |
|---|---|---|
| 虚拟腿长 `L0` 名义 | `0.05843 m` | `tasks/kinematics.py:84,98,105`（`NOMINAL_LEG_LENGTH = 0.5*(0.0590567+0.0578128)`） |
| `L0` 机构范围 | `0.052 – 0.070 m`（行程 `S = 0.018 m`） | `tasks/kinematics.py:102-103` |
| 轮半径 `r_w` | `≈ 0.030 m` | 需求给定（总高 51 mm 与轮径量级一致） |
| 底盘原点离地 | `0.0514 m` | `tasks/robot.py:19` |
| 总质量 `m` | `≈ 3 kg`（`mg ≈ 29.4 N`） | 需求给定 |
| 髋电机 | 额定 `6 N·m` / 峰值 `17 N·m`（每腿 2 个，共 4 个） | 需求给定（vs. `env_cfg.py:43` 注释里的 17/30，以需求为准） |
| 轮毂电机 | `3 N·m`/轮 | 需求给定（`env_cfg.py:163-164` 注释同值） |
| 当前髋 PD | `kp=40, kd=0.3, hip_scale=0.35` | `tasks/env_cfg.py:165-172` |
| 控制频率 | 100 Hz（`timestep=0.002`, `decimation=5`） | `tasks/env_cfg.py:314,325` |

### 8.2 跳跃能力推算（蹬伸能量法）

记：
- `s` = 一次蹬伸的**可用**行程（不是整个 18 mm；留出 PD 跟踪余量）
- `ρ = dL0/dq_hip` = 虚拟腿对髋角的力臂（把髋力矩换成沿腿的推力 `F = 2τ/ρ`，每条腿 2 个髋并联）
- 恒定加速度近似：`a = (F - mg)/m`，`v_takeoff = √(2as)`，`h_air = v²/(2g)`

| 情景 | `s` | `ρ` | `τ_avg`/髋 | `F` | `a` | `v_takeoff` | `h_air` |
|---|---|---|---|---|---|---|---|
| **现状（kp=40 的 PD 只能挤出 ~2–3 N·m）** | 0.012 m | 0.060 m | 2.5 N·m | 83 N | 17.9 m/s² | 0.66 m/s | **0.022 m** |
| 提高 kp 到 ≥100（或加力矩前馈） | 0.012 m | 0.060 m | 6 N·m | 200 N | 56.9 m/s² | 1.17 m/s | **0.070 m** |
| 峰值力矩短窗（理想） | 0.012 m | 0.060 m | 17 N·m | 567 N | 179 m/s² | 2.07 m/s | **0.219 m** |

结论：
- **现实包线：空中抬升 2–7 cm，加冲刺/连续蹭跳可到 10–15 cm。** 与需求给的 0.05–0.15 m 量级一致。
- **腿部一次性抬升上限**：`(0.070-0.052) + h_air ≈ 0.018 + 0.07 ≈ 0.09 m`（相对站立姿态的质心总抬升）。
- 关键约束不是力矩而是**PD 带宽**：`kp=40 N·m/rad` 要出 6 N·m 需 0.15 rad 位置误差，而整段行程只有 ≈0.3 rad。**做跳跃/飞坡任务前，几乎一定要把 `hip_kp` 提到 100–200，或给髋加一条力矩/前馈通道。**
- 空中无姿态控制手段（只有腿+轮）；轮子的反作用力矩可用于**空中俯仰微调**，是很值得显式作为技能/奖励项的动作。

水平能力（用于"跨沟"）：
- 飞行时间（同高落地）`t_f = 2 v_z/g`；落点更低 `Δh` 时 `t_f = (v_z + √(v_z² + 2gΔh))/g`。
- 取 `v_z = 0.66–1.17 m/s`、`v_x = 0.5–1.5 m/s`：`t_f ≈ 0.13–0.24 s` ⇒ **水平跨距 ≈ 0.07–0.36 m**（即 1.2–6.2 L0）。
- 冲坡加成：沿 θ 坡以速度 v 离台，额外竖直速度 `v·sinθ`；`v=1.5 m/s, θ=15°` ⇒ `v_z += 0.39 m/s` ⇒ 额外 ≈ 7.7 mm 高度、飞行时间 +0.08 s。**坡的主要价值是"给一个固定朝向的起跳位"，而不是靠角度白送高度。**

沟宽阈值（单轴两轮的关键结论）：
- 两个轮子**在同一根轴上（左右）**，所以不存在"两轮跨沟"的桥接效应；
- 轮子要滚过宽 w 的缝，落入深度 `δ ≈ r - √(r² - (w/2)²)`：`w = 0.03 m` ⇒ `δ ≈ 4 mm`（可接受）；`w ≥ 2r = 0.06 m` ⇒ **整轮掉入**。
- ⇒ **`w ≲ 0.06 m（≈1 L0）` 是"颠一下"，`w > 0.06 m` 必须靠跳。** 这条线直接决定"跨沟"档位的起点。

落地冲击（用于"高台落下"）：
- 吸收行程 `δ ≈ 0.018 m`（腿行程，轮子近似刚体），等减速近似 `F_peak ≈ 2 m g h / δ`：
  - `h = 0.03 m` ⇒ `F ≈ 98 N`（3.3 倍体重），髋力矩 `Fρ/2 ≈ 2.9 N·m` → 额定内，安全
  - `h = 0.06 m` ⇒ `F ≈ 196 N`（6.7 倍体重），髋 `≈ 5.9 N·m` → 正好在额定边缘，需要好时机
  - `h = 0.12 m` ⇒ `F ≈ 392 N`（13.3 倍体重），髋 `≈ 11.8 N·m` → 逼近峰值，大概率压到底再靠轮子吸能
- 反解峰值力矩上限：`τ=17 N·m ⇒ F=2τ/ρ=567 N ⇒ h = Fδ/(2mg) ≈ 0.17 m`。**即"不压到底"的理论落差上限约 0.17 m**，与 T3 的 0.15 m 上限一致。
- 还有一条硬线：**底盘离地 51.4 mm** ⇒ 任何"从下方穿过底盘"的几何都不可行；台阶/落差 > 0.05 m 时靠轮子直接滚上去会把底盘磕地。

上坡能力：
- 轮子牵引力矩上限 `2 × 3 / 0.03 = 200 N` ≫ `mg sinθ`（θ=25° 时 12.4 N）⇒ **不是力矩限制**；
- 也不该是摩擦限制（MuJoCo 默认滑动摩擦 1.0 ⇒ `atan(1.0) = 45°`）；
- 真限制是**单轴倒立摆的俯仰平衡**与**腿长调节带宽** ⇒ 建议从 5° 起步，按 3–5° 一档往上。

### 8.3 四档难度表（`L0 = 0.0584 m`，米与 L0 双单位）

> 每档的建议对应技能写在"技能"列；"几何形态"列可以直接喂给 §5 的自定义骨架。
> `≈n L0` 是给你按比例缩放用的（换机器人时按 L0 重算）。

| 档位 | 技能 | 斜坡角（梯度） | 坡长 / 跑道长 | 台阶高 | 沟宽 | 起跳台高 / 倾角 | 落地平台高差 |
|---|---|---|---|---|---|---|---|
| **T0 入门**<br>(先跑通) | 上缓坡、过小坎 | **5–8°**（rise/run 0.09–0.14） | 0.5–1.0 m<br>(8.5–17 L0) | 0.02–0.03 m<br>(0.35–0.5 L0) | ≤ 0.03 m<br>(≤0.5 L0，无需跳) | 0.02–0.03 m / 5°<br>(0.35–0.5 L0) | 0.02–0.03 m<br>(0.35–0.5 L0) |
| **T1 进阶** | 原地跳跃、落地缓冲、缓坡冲刺 | **10–12°**（0.18–0.21） | 1.0–1.5 m<br>(17–26 L0) | 0.04–0.05 m<br>(0.7–0.85 L0) | 0.04–0.06 m<br>(0.7–1.0 L0) | 0.04–0.05 m / 8–10°<br>(0.7–0.85 L0) | 0.04–0.06 m<br>(0.7–1.0 L0) |
| **T2 困难** | 冲坡起跳（飞坡）、跨沟、上台 | **15°**（0.27） | 1.8–2.5 m<br>(31–43 L0) | 0.06–0.08 m<br>(1.0–1.4 L0) | 0.08–0.12 m<br>(1.4–2.1 L0) | 0.06–0.08 m / 12–15°<br>(1.0–1.4 L0) | 0.08–0.10 m<br>(1.4–1.7 L0) |
| **T3 极限** | 高速飞坡、长距离跨沟、高处落下后稳定 | **18–22°**（0.32–0.40） | 2.5–3.5 m<br>(43–60 L0) | 0.10–0.12 m<br>(1.7–2.1 L0) | 0.14–0.20 m<br>(2.4–3.4 L0) | 0.10–0.12 m / 15–20°<br>(1.7–2.1 L0) | 0.12–0.15 m<br>(2.1–2.6 L0) |

**数值是怎么来的（每条可回溯）：**

| 推荐值 | 推导 | 校验 |
|---|---|---|
| 斜坡 5–8 / 10–12 / 15 / 18–22° | 牵引力矩允许到 45°，真正瓶颈是俯仰平衡；每档 +5° | `mg sin25° = 12.4 N` ≪ `200 N` 轮推力 |
| 台阶 0.02 → 0.12 m | 轮子爬 h 台阶需 `τ ≈ mg·h/2`（两轮分担）：`h=0.1 m ⇒ 1.5 N·m/轮`，仍在 3 N·m 内；真正的坎是 51 mm 离地间隙 ⇒ 0.05 m 以下可"滚过"，以上必须"抬腿跨" | `τ_wheel = mg·h/2 = 29.4*0.12/2 = 1.76 N·m < 3` |
| 沟宽 0.03 / 0.06 / 0.12 / 0.20 m | 0.06 m = 1 个轮径是"滚过/掉下去"的分界；再往上只能靠跳，跨距 = `v_x·t_f`，`v_x=1.5, t_f=0.24 ⇒ 0.36 m` 上限 | §8.2 水平跨距 0.07–0.36 m |
| 起跳台高 0.02 → 0.12 m | 直接对应"空中抬升"包线：现状 0.02 m、提 kp 后 0.05–0.07 m、峰值 0.10–0.15 m；台高 + 蹬伸 ≈ 目标抬升 | §8.2 三档 `h_air` |
| 落地高差 0.02 → 0.15 m | 冲击力 `F = 2mgh/δ`，`h=0.03` 时髋 3.5 N·m（额定内），`h=0.06` 时 7.1 N·m（略超），`h=0.12` 时 14 N·m（近峰值） | §8.2 落地冲击 |
| 坡长/跑道长 0.5 → 3.5 m | 加速距离 `s = v²/2a`；按 `a ≈ 0.8 m/s²` 到 1.5 m/s 需 1.4 m，到 2.0 m/s 需 2.5 m；T0 只需克服坡度不需冲刺 | `v²/(2a)` |
| 以 L0 计 | `1 L0 = 0.05843 m`；`0.03 m = 0.51 L0`，`0.06 m = 1.03 L0`，`0.12 m = 2.05 L0`，`0.20 m = 3.42 L0` | — |

### 8.4 与当前动作空间的耦合（**不是地形问题，但会决定地形难度能不能达成**）

1. **`hip_scale=0.35`**：动作是"相对默认姿态的位置偏置 × 0.35 rad"（`env_cfg.py:168-172`）。0.35 rad ≈ 整个可用行程（≈0.3 rad）⇒ **单步就够蹬到底**，这点是好的；但 PD 的 `kp=40` 让力矩出不来（见 §8.2）。建议给跳跃任务单独一档 `hip_kp∈[100,200]`，或加一条力矩/前馈动作项。
2. **`leg_length` 指令范围**只有 `L0* - 0.0049 … L0* + 0.0061`（`env_cfg.py:188,199`），即 **±5 mm**，远小于机构 18 mm。**要做跳跃，指令空间必须放开到接近 `[0.052, 0.070]`**，否则策略连"蹲-蹬"的幅度都不够。
3. **`reset_base` 的 yaw 是 `(-π, π)` 均匀**（`env_cfg.py:214`）。方向性地形（跑道/沟）必须**固定朝向**（如 `yaw=(0,0)`），否则一半的 env 是横着冲坡的。这是"上坡/飞坡"类地形能不能训出来的前置条件。
4. **`episode_length_s=20`、`lin_vel_x=(-0.5,0.5)`**（`env_cfg.py:326,197`）⇒ 一个 episode 最多跑 10 m。若 patch 只有 2 m，机器人 4 s 就跑出去了 ⇒ 要么缩短 episode，要么把 patch 做到 ≥ 4 m，要么用"到达边缘=成功并截断"（`time_out=True`，参考 `tasks/velocity/mdp/terminations.py:71-101` 的 `terrain_edge_reached`）。

---

## 9. 落地建议（给实现者的清单，**本次未改任何源码**）

### 9.1 地形配置骨架（建议放 `tasks/terrains_cfg.py`）

```python
from mjlab.terrains import TerrainGeneratorCfg
from mjlab.terrains.config import (           # 复用官方 preset 的默认值
    flat, pyramid_stairs, pyramid_stairs_inv,
)
from .terrains import RampLaunchTerrainCfg, TrenchTerrainCfg   # §5 的两个自定义地形

L0 = 0.05843  # NOMINAL_LEG_LENGTH

WHEELLEG_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=0,
    size=(4.0, 4.0),        # patch 4 m x 4 m：>= 2 个 episode 的行程
    border_width=10.0,      # 外圈平坦裙边，摔出去不会掉进虚空
    num_rows=8,             # 8 档难度（行）
    num_cols=5,             # curriculum=True 时此值被忽略(= len(sub_terrains))
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        # 列 = 技能；行 = 难度
        "flat":          flat(proportion=1.0),
        "ramp":          RampLaunchTerrainCfg(proportion=1.0, size=(4.0, 4.0)),      # §5 骨架
        "trench":        TrenchTerrainCfg(proportion=1.0, size=(4.0, 4.0)),          # §5 骨架
        "stairs":        pyramid_stairs(proportion=1.0,
                                        step_height_range=(0.02, 0.10),
                                        step_width=0.20,
                                        platform_width=1.0,
                                        border_width=0.5),
        "drop":          pyramid_stairs_inv(proportion=1.0,   # 下台阶 = 高台落差
                                            step_height_range=(0.02, 0.10),
                                            step_width=0.20,
                                            platform_width=1.0,
                                            border_width=0.5),
    },
    add_lights=True,
)
```

> `pyramid_stairs_inv` 是 `terrains/config.py:58-69` 的官方 preset（返回 `BoxInvertedPyramidStairsTerrainCfg`），
> 整块地形在 z=0 以下，出生点在坑底（`primitive_terrains.py:410-412`）——正好是"从平台上往下走"的反向形态。
> 若要做"从高处落到低处"（单向落差），用 §5 的 box 骨架拼两块平台更直接。

配套（在 `env_cfg.py` 里，**只列要点**）：

```python
scene = SceneCfg(
    num_envs=num_envs,
    env_spacing=1.0,        # generator 模式下无效（§7.3），留着给 plane 用
    extent=None,            # 让 MuJoCo 自己算（§7.2）
    terrain=TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=WHEELLEG_TERRAINS_CFG,
        max_init_terrain_level=2,   # 前几个等级先稳住
        debug_vis=False,
    ),
    entities={"robot": get_wheelleg_robot_cfg()},
    sensors=(body_ground,),
)
# 终止项：加"出界"截断（关键，否则跑到 patch 外会掉进虚空）
terminations["out_of_terrain_bounds"] = TerminationTermCfg(
    func=envs_mdp.out_of_terrain_bounds,   # tasks/velocity/mdp/terminations.py:32
    time_out=True,
)
# 课程项：自己写的 terrain_levels（§6.3 路线 1）
curriculum = {"terrain_levels": CurriculumTermCfg(
    func=terrain_levels_wheelleg, params={"command_name": "command"})}
```

### 9.2 建议的落地顺序（每步都能独立验证）

1. **只换地形，不动其它**：`terrain_type="generator"` + `sub_terrains` 里只有 `flat` 列 → 行为应与现在完全一致（验证接线正确）。用 `debug_vis=True` 看蓝球/橙盒位置。
2. 加 `pyramid_stairs`（`step_height_range=(0.01,0.03)`，远低于能力上限）→ 先让策略能站住、能走。
3. 加自定义 `ramp`（T0 参数）→ 验证朝向修正后的上坡。
4. 加 `trench`（`gap_width` 从 0.02 起）→ 验证跨沟。
5. 最后才上 `curriculum=True` + `max_init_terrain_level` 放开，并接课程函数。

### 9.3 上线前的静态自检（不装依赖也能做一半）

| 检查 | 怎么做 |
|---|---|
| 语法/风格 | `python -m py_compile tasks/terrains.py`；仓库若无 lint，至少 `ruff check` |
| `dataclass` 字段可反射 | 自定义 cfg 必须能 `dataclasses.fields(cls)`，否则 `visualize_terrain.py:239-257` 会崩（等于放弃了地形预览工具） |
| 几何越界 | 写一个纯 numpy 断言：所有 geom 的 `pos ± size` 落在 `[0,size]`（不需要 mujoco） |
| 退化难度 | `difficulty=0` 与 `1` 各遍历一遍，确认没有 `size<=0`、没有 `nan` |
| 真机验证（等有 mjlab 的环境） | `python -m mjlab.scripts.visualize_terrain`（`scripts/visualize_terrain.py`，可交互调参 + 合并 mesh 预览）；或直接 `TerrainGeneratorCfg` + `TerrainGenerator(...).compile(spec)` + `spec.compile()`（`terrains/config.py:344-355` 的 `__main__` 就是最小示例） |

---

## 附录 A：文件索引（本文引用的全部源码）

根：`E:\Download\rl\sm_ws\mjlab_research\src\mjlab\`

| 简称 | 路径 | 行数 |
|---|---|---|
| — | `terrains/terrain_generator.py` | 374 |
| — | `terrains/terrain_entity.py` | 381 |
| — | `terrains/primitive_terrains.py` | 1760 |
| — | `terrains/heightfield_terrains.py` | 993 |
| — | `terrains/utils.py` | 211 |
| — | `terrains/config.py` | 355 |
| — | `terrains/__init__.py` | 52 |
| — | `scene/scene.py` | 292 |
| — | `envs/manager_based_rl_env.py` | 619 |
| — | `envs/mdp/events.py` | 605 |
| — | `envs/mdp/curriculums.py` | 187 |
| — | `managers/curriculum_manager.py` | 155 |
| — | `managers/manager_base.py` | 147 |
| — | `entity/entity.py` | 1349 |
| — | `sensor/raycast_sensor.py` | 887 |
| — | `tasks/velocity/velocity_env_cfg.py` | 456 |
| — | `tasks/velocity/mdp/curriculums.py` | 131 |
| — | `tasks/velocity/mdp/terminations.py` | 102 |
| — | `tasks/velocity/mdp/velocity_command.py` | 365 |
| — | `tasks/velocity/config/go1/env_cfgs.py` | 311 |
| — | `scripts/visualize_terrain.py` | 535 |
| — | `tests/test_terrains.py` | 210 |
| — | `tests/test_velocity_terrain_curriculum.py` | 114 |

本仓库（只读引用，未修改）：`src/ppo/wheelleg_ppo/tasks/{env_cfg,robot,kinematics,commands,events}.py`、`assets/wheelleg.xml`。

## 附录 B：一页速查（Cheat Sheet）

```python
# 最小可用生成式地形
from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg
from mjlab.terrains.config import flat, pyramid_stairs

gen = TerrainGeneratorCfg(
    size=(4.0, 4.0),          # 每个 patch 的 (x, y)，m
    num_rows=8,               # 行 = 难度
    num_cols=2,               # curriculum=True 时忽略
    curriculum=True,          # 一行一难度；列 = 地形类型
    sub_terrains={            # 顺序 = 列序
        "flat":   flat(proportion=0.2),
        "stairs": pyramid_stairs(proportion=0.8,
                                 step_height_range=(0.02, 0.10),
                                 step_width=0.2,
                                 platform_width=1.0,
                                 border_width=0.5),
    },
    border_width=10.0,        # 外圈平坦裙边（不是围栏！）
    add_lights=True,
)
terrain = TerrainEntityCfg(terrain_type="generator",
                           terrain_generator=gen,
                           max_init_terrain_level=2,
                           debug_vis=True)
```

要点回顾：原地形**行列都沿世界轴**（行→X、列→Y）；patch 局部原点在**角点**；`origin.z` 是**自报落脚面高度**，不是 0；`env_spacing` 在 generator 模式下无效；课程函数**在每次重置时**被调；官方课程函数**因 `isinstance` 断言不能直接复用到本工程**。
