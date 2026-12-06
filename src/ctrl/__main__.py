"""``python -m ctrl`` — Xbox 手柄遥控入口（等价于 ``python -m ctrl.joystick``）。

在 ``<repo>/src`` 目录下运行（或 ``PYTHONPATH=<repo>/src``）::

    python -m ctrl                       # 只读手柄，打印读数与映射，核对轴号用
    python -m ctrl --describe            # 打印一次手柄信息后退出
    python -m ctrl --port COM3           # 遥控：A 启动 / B 停机 / RT 跳跃 / Ctrl-C 退出
    python -m ctrl --port /dev/ttyACM0 --vx-max 0.25 --deadzone 0.15

之所以单独放一个 ``__main__.py`` 而不是直接 ``python -m ctrl.joystick``：包的
``__init__.py`` 已经 import 了 ``ctrl.joystick``，用 ``-m ctrl.joystick`` 会触发
runpy 的 “found in sys.modules before execution” 警告。
"""

from __future__ import annotations

from .joystick import main

if __name__ == "__main__":
    raise SystemExit(main())
