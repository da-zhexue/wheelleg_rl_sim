"""Torque statistics of a trained wheel-leg policy (are we within the rated envelope?).

Runs the play environment with a fixed command and reports, per actuator, the
mean / RMS / peak |torque| and how often it exceeds the *rated* (continuous)
motor torque.  Peak limits in the asset XML are 17 N*m (hip) / 3 N*m (wheel),
rated values are 6 N*m / 1 N*m.

    uv run python -m wheelleg_ppo.scripts.torque_stats --checkpoint ... --vx 0.3
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import mjlab
import torch
import tyro

import wheelleg_ppo.tasks  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from wheelleg_ppo.tasks import PARKOUR_TASK_ID, TASK_ID
from wheelleg_ppo.tasks.kinematics import DEFAULT_LEG_LENGTH
from wheelleg_ppo.tasks.state import leg_joint_ids, wheel_joint_ids

HIP_RATED = 6.0
WHEEL_RATED = 1.0
HIP_PEAK = 17.0
WHEEL_PEAK = 3.0


@dataclass
class StatsConfig:
  checkpoint: str
  steps: int = 2000
  num_envs: int = 4
  device: str = "cuda:0"
  vx: float = 0.30
  wz: float = 0.0
  leg_length: float | None = None
  parkour: bool = False
  """Sample the complex-terrain task instead of the flat one."""


def main() -> None:
  cfg = tyro.cli(StatsConfig, config=mjlab.TYRO_FLAGS)

  task_id = PARKOUR_TASK_ID if cfg.parkour else TASK_ID
  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = cfg.num_envs
  cmd_cfg = env_cfg.commands["command"]
  base_cmd = cmd_cfg.fixed_command or (0.0, 0.0, DEFAULT_LEG_LENGTH)
  cmd_cfg.play_sequence = None
  cmd_cfg.fixed_command = (
      cfg.vx,
      cfg.wz,
      base_cmd[2] if cfg.leg_length is None else cfg.leg_length,
  )
  agent_cfg = load_rl_cfg(task_id)
  env = ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=cfg.device)
  runner.load(
      str(Path(cfg.checkpoint)),
      load_cfg={"actor": True},
      strict=True,
      map_location=cfg.device,
  )
  policy = runner.get_inference_policy(device=cfg.device)

  base = env.unwrapped
  robot = base.scene["robot"]
  hips = list(leg_joint_ids(base))
  wheels = list(wheel_joint_ids(base))
  hip_names = [robot.joint_names[i] for i in hips]
  wheel_names = [robot.joint_names[i] for i in wheels]

  obs, _ = env.reset()
  acc = {k: [] for k in hips + wheels}
  for _ in range(cfg.steps):
    with torch.no_grad():
      actions = policy(obs)
    obs, _, _, _ = env.step(actions)
    tau = robot.data.joint_effort_target
    for i in hips + wheels:
      acc[i].append(tau[:, i].abs().clone())

  print(f"steps {cfg.steps} ({cfg.steps * base.step_dt:.1f} s), envs {cfg.num_envs}, "
        f"cmd vx={cfg.vx} wz={cfg.wz}")
  print(f"{'joint':16} {'mean|tau|':>10} {'rms|tau|':>9} {'max|tau|':>9} "
        f"{'>rated':>8} {'>peak':>7}")
  for i, name in zip(hips + wheels, hip_names + wheel_names):
    t = torch.stack(acc[i]).flatten()
    rated = HIP_RATED if i in hips else WHEEL_RATED
    peak = HIP_PEAK if i in hips else WHEEL_PEAK
    print(
        f"{name:16} {t.mean().item():10.2f} {t.pow(2).mean().sqrt().item():9.2f} "
        f"{t.max().item():9.2f} {100.0 * (t > rated).float().mean().item():7.1f}% "
        f"{100.0 * (t > peak).float().mean().item():6.1f}%"
    )


if __name__ == "__main__":
  main()
