# 轮腿控制代码  

## 参数与 LQR 的来源
本工程的控制参数、四杆腿几何和 LQR 反馈矩阵都取自整机 CAD 导出的 MuJoCo 模型
（`wheelleg_rlsim/urdf/MuJoCo/robot/robot.xml`）与仿真控制器
（`wheelleg_rlsim/src/lqr/controller.py`、`lqr_design.m`）。

- `APP/chassis_task.h`：整机真实参数（腿长 0.0725/0.1400/0.079 m、轮半径 0.02848 m、
  整机质量 3.27582 kg、腿长行程 0.052~0.070 m、扭矩/电流限幅、PID 增益）
- `APP/chassis_task.c`：`LQR_K[12]`（= -K_sim，轮端 + 髋关节两行）
- `BSP/algorithm/vmc.c`：四杆腿 FK（含双髋间距 l5、轮心取下方交点）与 LQR 状态 theta
- `tools/`：重新求解 LQR、校验 VMC 几何的 MATLAB 脚本，以及上车前的方向自检清单

## 基于Clion的CMake工程编译 
先创建build/Debug文件夹，再在终端输入:  
`cmake --preset Debug`   
再编译、选择OpenOCD、加载H7的面板配置文件、重置选择停止、最后烧录。