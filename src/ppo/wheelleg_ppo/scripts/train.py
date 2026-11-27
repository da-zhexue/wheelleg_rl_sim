"""Train PPO on the wheel-leg task (GPU machine only — this machine has none).

Same CLI as mjlab's train script, e.g.:

    uv run python -m wheelleg_ppo.scripts.train Mjlab-WheelLeg \
        --agent.max-iterations 3000 --log-root logs/wheelleg_ppo
"""

from __future__ import annotations

import wheelleg_ppo.tasks  # noqa: F401  (registers the tasks)
from mjlab.scripts.train import main

if __name__ == "__main__":
  main()
