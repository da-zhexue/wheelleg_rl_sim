"""``src/core`` —— 手柄 / 策略 / 机器人 的胶水层。

和 ``src/ctrl`` 的分工
----------------------
``src/ctrl`` 是**库**：通信协议（``protocol``）、状态估计/四杆正解（``model``）、
策略推理（``policy``）、串口控制器（``wheelleg_ctrl``）、手柄读取（``joystick``）、
真机→仿真状态映射（``real_to_sim``）。它不知道自己被谁调用，也不知道对面是仿真还是真机。

``src/core`` 是**应用**：决定“谁当被控对象、谁产生指令”。

======================  ====================================================
模块                    作用
======================  ====================================================
:mod:`core.sim`         MuJoCo 里跑训练好的策略，用手柄遥控
                        （``python -m core.sim``）
:mod:`core.teleop_real` 手柄 + 策略遥控真机，可选把真机状态镜像到 MuJoCo 窗口
                        （``python -m core.teleop_real --port COM3 --mirror``）
======================  ====================================================

两个入口共用同一套手柄语义（``ctrl.joystick.JoystickTeleop``：A 启动 / B 停机 /
RT 跳跃 / 左摇杆速度 / 右摇杆腿长 / 掉线 0.5 s 自动停机），所以仿真里调好的手感
上车后完全一致。

依赖
----
``pip install -r src/ctrl/requirements.txt``（numpy/torch/pyserial/pygame）
再加 ``pip install mujoco``（只有 :mod:`core.sim` 和 ``--mirror`` 需要）。
"""

from __future__ import annotations

__all__ = ["sim", "teleop_real"]
__version__ = "0.1.0"
