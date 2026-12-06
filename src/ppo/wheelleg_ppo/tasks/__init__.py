"""Task registration for mjlab.

Importing this module registers the wheel-leg tasks in mjlab's registry; the
``mjlab.tasks`` entry point in ``pyproject.toml`` makes mjlab import it
automatically, so ``uv run list-envs`` shows them after an editable install.

Tasks
-----
``Mjlab-WheelLeg``          train + play on flat ground, with the new leg-length
                            range (0.06-0.10 m, default 0.07 m, 40 mm stroke).
                            Play follows a *fixed* command setpoint
                            (``--env.commands.command.fixed-command vx wz L0`` or
                            the ``--vx/--wz/--leg-length`` flags of
                            ``scripts/play.py``).
``Mjlab-WheelLeg-Legacy``   the pre-2026-12 setup (L0 = 0.058435 m, leg-length
                            command +-5 mm, hip_scale 0.35 / kp 40 / kd 0.3) so
                            the checkpoint
                            ``logs/wheelleg_ppo/2026-11-28_04-09-18_dm17e``
                            still runs; do not train on it.
``Mjlab-WheelLeg-Demo``     play only, scripted ``PLAY_SEQUENCE`` demo
                            (stand -> crouch -> tall -> drive -> turn -> reverse).
``Mjlab-WheelLeg-Parkour``  complex terrain: slope climbing, ramp launching
                            (飞坡), jumping, gap crossing and drop landings, with
                            a terrain-level curriculum; see ``env_cfg_parkour.py``.
"""

from __future__ import annotations

from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import wheelleg_env_cfg
from .env_cfg_parkour import wheelleg_parkour_env_cfg
from .kinematics import DEFAULT_LEG_LENGTH
from .rl_cfg import wheelleg_parkour_ppo_runner_cfg, wheelleg_ppo_runner_cfg

TASK_ID = "Mjlab-WheelLeg"
LEGACY_TASK_ID = "Mjlab-WheelLeg-Legacy"
DEMO_TASK_ID = "Mjlab-WheelLeg-Demo"
PARKOUR_TASK_ID = "Mjlab-WheelLeg-Parkour"

register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=wheelleg_env_cfg(play=False, num_envs=32),
    play_env_cfg=wheelleg_env_cfg(play=True),
    rl_cfg=wheelleg_ppo_runner_cfg(),
    runner_cls=MjlabOnPolicyRunner,
)

register_mjlab_task(
    task_id=LEGACY_TASK_ID,
    env_cfg=wheelleg_env_cfg(play=False, num_envs=32, legacy=True),
    play_env_cfg=wheelleg_env_cfg(play=True, legacy=True),
    rl_cfg=wheelleg_ppo_runner_cfg(experiment_name="wheelleg_ppo_legacy"),
    runner_cls=MjlabOnPolicyRunner,
)

register_mjlab_task(
    task_id=DEMO_TASK_ID,
    env_cfg=wheelleg_env_cfg(play=False, num_envs=32),
    play_env_cfg=wheelleg_env_cfg(play=True, demo=True),
    rl_cfg=wheelleg_ppo_runner_cfg(experiment_name="wheelleg_ppo"),
    runner_cls=MjlabOnPolicyRunner,
)

register_mjlab_task(
    task_id=PARKOUR_TASK_ID,
    env_cfg=wheelleg_parkour_env_cfg(play=False, num_envs=32),
    play_env_cfg=wheelleg_parkour_env_cfg(play=True),
    rl_cfg=wheelleg_parkour_ppo_runner_cfg(),
    runner_cls=MjlabOnPolicyRunner,
)


def configure_play_command(
    forward_velocity: float | None = None,
    yaw_rate: float | None = None,
    leg_length: float | None = None,
    task_id: str = TASK_ID,
) -> None:
  """Set the play-mode setpoint of ``task_id`` (used by ``scripts/play.py``)."""
  from mjlab.tasks.registry import _REGISTRY  # private but stable within mjlab

  command_cfg = _REGISTRY[task_id].play_env_cfg.commands["command"]
  current = command_cfg.fixed_command or (0.0, 0.0, DEFAULT_LEG_LENGTH)
  vx = current[0] if forward_velocity is None else forward_velocity
  wz = current[1] if yaw_rate is None else yaw_rate
  l0 = current[2] if leg_length is None else leg_length
  # A demo task keeps its scripted sequence; there the flags re-time it to a
  # single constant setpoint instead.
  command_cfg.play_sequence = None
  command_cfg.fixed_command = (vx, wz, l0)
