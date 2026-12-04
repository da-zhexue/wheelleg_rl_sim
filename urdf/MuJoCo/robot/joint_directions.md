# 轮腿 MJCF：每个电机「正转」是顺时针还是逆时针

检查对象：`urdf/MuJoCo/robot/robot.xml`（本体，无执行器）＋ 两个带电机的 scene：
`src/ppo/wheelleg_ppo/assets/wheelleg.xml`（RL，髋 ±17 N·m / 轮 ±3 N·m）和
`src/lqr/scene.xml`（LQR，髋 ±2 / 轮 ±0.8）。两份 scene 都 `include` 同一个 `robot.xml`，
所以关节轴向完全一样；`robot.open_tree.*.xml` 是中间导出件，轴向也逐条相同。

## 一句话结论

**6 个电机的转轴实际都落在 ±X（轮轴／横滚轴）方向**，正转都发生在 Y–Z 侧视平面内。
按右手定则：**每个电机从它自己那一侧（外侧）看都是顺时针（CW），从对面看就是逆时针（CCW）**。

> 「正转」= 关节坐标 `q` 增大 = `ctrl` 为正时力矩的方向（所有执行器 `gear=1`、`motor` 直接力矩，没有反向齿轮）。

## 先说清楚观察基准（否则顺/逆时针没有意义）

工程里统一约定（`src/lqr/controller.py`、`src/ppo/wheelleg_ppo/tasks/kinematics.py`、`src/ppo/README.md`）：

* **前进 = +Y**，**上 = +Z** → 由右手定则，**机器人右侧 = +X，左侧 = −X**。
* 站立体位（`qpos0`）= `pos(0, 0, 0.0514)`、`quat(0.7071, 0.7071, 0, 0)`；此时 `base_link` 的机体轴是
  `x=横向, y=上, z=后`（这也是代码里 `x=lateral, y=up, z=backward` 注释的由来）。

所以「从 +X 侧看」= 站在机器人**右侧**看它（画面里 +Y 朝右）；「从 −X 侧看」= 站在**左侧**看（镜像，+Y 朝左）。

## 结论表

| # | 电机 (actuator) | 关节 joint | 所在侧 | XML 里的 `axis`（子体坐标系） | 站立位姿下的世界轴 | 从**本侧**看 | 从**对侧**看 | 正转的实际效果 |
| - | - | - | - | - | - | - | - | - |
| 1 | `hip_1` | `thigh_joint_1` | +X（右） | `(3.17e-6, 1, 1.85e-6)`≈(0,1,0) | **−X** | **顺时针** | 逆时针 | 该腿末端（轮心）向后、向下摆：ΔY −0.059 / ΔZ −0.040（m/rad）；**腿变长**（+0.035 m/rad） |
| 2 | `hip_2` | `thigh_joint_2` | +X（右） | `(0, 1, 0)` | **−X** | **顺时针** | 逆时针 | 轮心向后上摆：ΔY −0.059 / ΔZ +0.039；**腿变短**（−0.035 m/rad） |
| 3 | `hip_3` | `thigh_joint_3` | −X（左） | `(0, 1, 0)` | **+X** | **顺时针** | 逆时针 | 轮心向前下摆：ΔY +0.058 / ΔZ −0.041；**腿变长**（+0.035 m/rad） |
| 4 | `hip_4` | `thigh_joint_4` | −X（左） | `(0, 1, 0)` | **+X** | **顺时针** | 逆时针 | 轮心向前上摆：ΔY +0.058 / ΔZ +0.038；**腿变短**（−0.035 m/rad） |
| 5 | `wheel_1` | `wheel_joint_1` | +X（右） | `(−2.51e-6, −1, −2.68e-6)`≈(0,−1,0) | **−X** | **顺时针** | 逆时针 | 轮子**向前滚（+Y）**，即正力矩 → 前进 |
| 6 | `wheel_2` | `wheel_joint_2` | −X（左） | `(0, −1, 0)` | **+X** | **顺时针** | 逆时针 | 轮子**向后滚（−Y）**，即正力矩 → 后退 |

同样的信息按「从右侧看 / 从左侧看」重排（很多人只看一侧）：

| 从 +X（右侧）看 | hip_1 | hip_2 | hip_3 | hip_4 | wheel_1 | wheel_2 |
| - | - | - | - | - | - | - |
| 正转看起来 | 顺时针 | 顺时针 | 逆时针 | 逆时针 | 顺时针 | 逆时针 |

| 从 −X（左侧）看 | hip_1 | hip_2 | hip_3 | hip_4 | wheel_1 | wheel_2 |
| - | - | - | - | - | - | - |
| 正转看起来 | 逆时针 | 逆时针 | 顺时针 | 顺时针 | 逆时针 | 顺时针 |

![每侧外视下的正转方向](joint_directions.png)

![正转后的实际姿态](joint_directions_motion.png)

## 为什么 XML 里写的是 `(0,1,0)`，实际却是 ±X？

MJCF 的 `axis` 是**子体坐标系**下的轴。这 4 条 thigh / 2 个 wheel 的 link 坐标系各自被旋转过约 90°
（并且左右镜像），所以同一个局部 `y` 轴穿过 base → thigh → calf → wheel 的旋转链后，落到 ±X：

```
世界轴 = (R_base · R_thigh · R_calf · R_wheel) · local_axis

thigh_joint_1 : (0, 1, 0)   →  (−1, 0, 0)
calf_joint_1  : (−1, 0, 0)  →  (+1, 0, 0)      # 父链含 thigh_link_1
wheel_joint_1 : (0, −1, 0)  →  (−1, 0, 0)      # 父链含 thigh_link_1, calf_link_1
```

**结论：不能直接读 XML 的 `axis` 判断正转方向**，必须乘上父链的旋转；上面表格是 MuJoCo 编译后
`mjData.xaxis` 的实测值（见文末复现脚本）。

## 两个必须记住的「镜像」关系

1. **两个轮子互为镜像。** `wheel_1` 世界轴 −X、`wheel_2` 世界轴 +X，所以
   「两个轮都往前滚」需要 `ctrl(wheel_1) > 0` 且 `ctrl(wheel_2) < 0`。
   `src/lqr/controller.py` 里的 `WHEEL_TORQUE_SIGN = -1.0` 配合 `leg.sW`（由 `xaxis·lateral` 实测的 ±1）
   就是在做这件事；`src/ppo` 侧没有再做归一化，正负号是被策略学出来的（观测里也给了 `joint_vel`）。

2. **同一侧的两个髋轴同号、但装在菱形四杆的两端。** +X 侧 `hip_1`/`hip_2` 都是 −X，
   −X 侧 `hip_3`/`hip_4` 都是 +X；因此同侧两个髋「正转的旋转方向相同、对腿长的作用相反」：
   `hip_1`/`hip_3` 正转 → 腿伸长，`hip_2`/`hip_4` 正转 → 腿缩短（±0.035 m/rad）。
   这也是 `kinematics.py` 里 `sA/sE/sW` 与 `controller.py` 里 `tauA/tauE` 由 Jacobian 分配的原因。

## 被动膝关节（不是电机）

`calf_joint_1..4` 没有执行器（`limited="false"`，靠 `<equality><connect>` 闭链），站立位姿下的世界轴：

| 关节 | 世界轴 | 说明 |
| - | - | - |
| `calf_joint_1` | +X | 右后腿，被动 |
| `calf_joint_2` | +X | 右前腿，被动 |
| `calf_joint_3` | −X | 左前腿，被动 |
| `calf_joint_4` | +X | 左后腿，被动 |

它们只影响 `joint_vel` 观测（10 维）的符号，不影响机构运动（闭链约束说了算）。

## 复现方法

```python
import numpy as np, mujoco
m = mujoco.MjModel.from_xml_path("src/lqr/scene.xml")   # 或 assets/wheelleg.xml
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
for j in range(m.njnt):
    if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
        continue
    print(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j), d.xaxis[j])  # 世界轴
```

`d.xaxis[j]` 就是关节世界轴；正转 = 绕该轴右手螺旋。

另外做了两个动态校验（同一脚本）：

```
ctrl wheel_1 = +0.6 N·m (0.2 s) → base v = (+0.003, +0.032, −0.028) m/s，wheel_1 转 +2.07 rad   # 前进 +Y
ctrl wheel_2 = +0.6 N·m (0.2 s) → base v = (−0.005, −0.030, −0.037) m/s，wheel_2 转 +2.08 rad   # 后退 −Y
```

即：两个轮子「同样的正 `ctrl`」会往相反方向滚，和上面的轴向表一致。

## 顺带说明

* 代码里 `LEGS` 把 `thigh_joint_1/2` 一侧叫 `L`、`thigh_joint_3/4` 一侧叫 `R`；按上面的
  `forward=+Y` 约定，+X 侧几何上是**右侧**。这只是一个标签约定，控制上各处都用同一套
  `sA/sE/sW` 归一化，不影响结果 —— 但如果要按「左右腿」和实机一一对应，建议核对一次。
* 轮毂即轮子本体（N5065，直径 57 mm、半径 0.0285 m，轮心高度 0.0288 m），
  所以「正转 → 往哪滚」与轮面接触点速度互为反向，这一点已在上面表格里折算成「前进/后退」。
