"""Task registration for mjlab.

Importing this module registers the wheel-leg tasks in mjlab's registry; the
``mjlab.tasks`` entry point in ``pyproject.toml`` makes mjlab import it
automatically, so ``uv run list-envs`` shows them after an editable install.
"""

from __future__ import annotations

from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import wheelleg_env_cfg
from .rl_cfg import wheelleg_ppo_runner_cfg

TASK_ID = "Mjlab-WheelLeg"

register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=wheelleg_env_cfg(play=False, num_envs=32),
    play_env_cfg=wheelleg_env_cfg(play=True),
    rl_cfg=wheelleg_ppo_runner_cfg(),
    runner_cls=MjlabOnPolicyRunner,
)


def configure_play_command(
    forward_velocity: float | None = None,
    yaw_rate: float | None = None,
    leg_length: float | None = None,
) -> None:
  """Override the play-mode demo command script (used by ``scripts/play.py``)."""
  from mjlab.tasks.registry import _REGISTRY  # private but stable within mjlab

  cfg = _REGISTRY[TASK_ID].play_env_cfg
  command_cfg = cfg.commands["command"]
  sequence = command_cfg.play_sequence
  if sequence is None:
    return
  _, (vx, wz, l0) = sequence[0]
  vx = vx if forward_velocity is None else forward_velocity
  wz = wz if yaw_rate is None else yaw_rate
  l0 = l0 if leg_length is None else leg_length
  command_cfg.play_sequence = ((1.0e9, (vx, wz, l0)),)
