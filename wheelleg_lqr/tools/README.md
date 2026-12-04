# tools —— 真机参数 / LQR 设计脚本

这两个脚本把「仿真里的控制器设计」和「STM32 里的实现」绑在一起，改参数时只需要改这里再回填 C 代码。

运行方式（MATLAB R2025b，需要 Symbolic Math Toolbox + Control System Toolbox）：

```matlab
cd E:\Download\RM\wheelleg_lqr
run('tools/lqr_design_real.m')   % 重新求解 LQR，打印可直接粘贴的 C 数组
run('tools/verify_sync.m')       % 校验 STM32 的 VMC 几何与仿真 FK 是否逐点一致
```

## lqr_design_real.m

用整机 CAD（`wheelleg_rlsim/urdf/MuJoCo/robot/robot.xml`）导出的真实参数做平面三体
（轮 + 虚拟腿 + 机体）拉格朗日建模、直立点线性化、连续域 LQR，然后：

1. 复现仿真 `src/lqr/controller.py` 里的 `K`（校验误差 < 1e-6）；
2. 按本工程的符号约定生成 `APP/chassis_task.c` 的 `LQR_K[12]`；
3. 顺带打印离散域 `dlqr(Ts=2ms)` 版本，供以后把 LQR 放进严格 2 ms 定时器时使用。

关键参数（与仿真一致）：

| 参数 | 值 | 来源 |
| --- | --- | --- |
| 单轮质量 / 半径 / 转动惯量 | 0.02024 kg / 0.02848 m / 1.205e-5 kg·m² | MJCF |
| 单腿等效质量 / 惯量 / 质心距 | 0.52364 kg / 6.3129e-4 kg·m² / 0.00582 m | MJCF |
| 机体质量 / 惯量 / 质心高度 | 2.18806 kg / 0.0131198 kg·m² / -0.00205 m | MJCF |
| 整机质量 / 单腿承重 | 3.27582 kg / 16.07 N | MJCF |
| 大腿 / 小腿 / 双髋间距 | 0.0725 / 0.1400 / 0.0790 m | MJCF 四杆 |
| 虚拟腿长行程 / 站立位 | 0.052 ~ 0.070 m / 0.0584 m | MJCF FK 扫描 |
| Q / R | diag(500,1,1,100,0.01,0.01) / diag(0.25,1) | `lqr_design.m` |

## verify_sync.m

把 `BSP/algorithm/vmc.c` 的 `VMC_calc_1`（含 C 点取圆交点的支路、`l5`、`alpha`）
与仿真 FK 逐点对比：

- 腿长 `L0` 与仿真 FK 完全一致（机器精度）；
- 腿摆角 `alpha` 与仿真 `leg_angle` 一致；
- `VMC_calc_2` 的 `j11..j22` 等于 FK 雅可比的转置（`tau = J^T [F0; Tp]`）。

输出全部 PASS 才说明 STM32 侧的 VMC 几何/状态定义和仿真同源。

## 上车前的方向自检（重要）

LQR 的符号链里有三处和实车接线/安装有关，改动后务必离地自检：

1. **俯仰方向**：把车头向下压（低头），`ins.Roll` 应随之变化；若我们的
   `IMU_PITCH_SIGN` 方向反了，改 `APP/chassis_task.h` 里的 `IMU_PITCH_SIGN` 为 `+1.0f`。
2. **轮端扭矩方向**：架空前轮，给一个正的小扭矩（或把车头向下压），轮子应向前转
   （修正低头）。反了就把 `LQR_K` 第一行 6 个数同时取反。
3. **髋关节扭矩方向**：左右腿各给一个正的小 `Tp`，小腿应向后收（与仿真同向）。
   反了就把 `LQR_K` 第二行 6 个数同时取反。

腿长方向可以单独检查：按 R2 或给 `DEFAULT_LEG_LEN ± 3 mm` 的目标，
`L0` 应朝目标方向变化，否则说明 VMC 支路/几何有误（`verify_sync.m` 先跑一遍）。
