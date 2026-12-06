"""Headless evaluation of a trained wheel-leg PPO checkpoint.

Runs the play-mode environment (scripted command sequence) with the trained
actor and reports command-tracking errors, attitude statistics and fall count.
No viewer / display required.

    uv run python -m wheelleg_ppo.scripts.evaluate \
        --checkpoint /path/to/model_1499.pt --steps 3000 --num-envs 4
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


@dataclass
class EvalConfig:
  checkpoint: str
  steps: int = 3000
  num_envs: int = 4
  device: str = "cuda:0"
  csv: str | None = None
  vx: float | None = None
  """Fixed forward velocity command (m/s); None keeps the demo script."""
  wz: float | None = None
  """Fixed yaw-rate command (rad/s); None keeps the demo script."""
  leg_length: float | None = None
  """Fixed virtual leg length command (m); None keeps the demo script."""
  parkour: bool = False
  """Evaluate the complex-terrain task instead of the flat one."""


def main() -> None:
  cfg = tyro.cli(EvalConfig, config=mjlab.TYRO_FLAGS)

  task_id = PARKOUR_TASK_ID if cfg.parkour else TASK_ID
  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = cfg.num_envs
  cmd_cfg = env_cfg.commands["command"]
  base_cmd = cmd_cfg.fixed_command or (0.0, 0.0, DEFAULT_LEG_LENGTH)
  cmd_cfg.play_sequence = None
  cmd_cfg.fixed_command = (
      base_cmd[0] if cfg.vx is None else cfg.vx,
      base_cmd[1] if cfg.wz is None else cfg.wz,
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
  obs, _ = env.reset()

  from wheelleg_ppo.tasks.state import attitude, legs_state, lin_vel_robot_frame

  err_vx, err_wz, pitch_abs, roll_abs = [], [], [], []
  err_l0, l0_mean, base_z_mean = [], [], []
  falls, rows = 0, []
  per_env_falls = torch.zeros(cfg.num_envs, dtype=torch.long, device=cfg.device)
  for step in range(cfg.steps):
    with torch.no_grad():
      actions = policy(obs)
    obs, _, dones, extras = env.step(actions)
    time_outs = extras.get("time_outs")
    if time_outs is not None:
      fell = dones.bool() & ~time_outs.bool()
    else:
      fell = dones.bool()
    falls += int(fell.sum())
    per_env_falls += fell.long()

    cmd = base.command_manager.get_command("command")
    vel = lin_vel_robot_frame(base)
    att = attitude(base)
    L0 = legs_state(base)["L0"].mean(dim=-1)
    base_z = robot.data.root_link_pos_w[:, 2]
    err_vx.append((vel[:, 0] - cmd[:, 0]).abs().mean().item())
    err_wz.append((att["yaw_rate"] - cmd[:, 1]).abs().mean().item())
    err_l0.append((L0 - cmd[:, 2]).abs().mean().item())
    l0_mean.append(L0.mean().item())
    base_z_mean.append(base_z.mean().item())
    pitch_abs.append(att["pitch"].abs().mean().item())
    roll_abs.append(att["roll"].abs().mean().item())
    if step % 10 == 0 and cfg.csv:
      rows.append(
          [
              step * base.step_dt,
              cmd[0, 0].item(),
              vel[0, 0].item(),
              cmd[0, 1].item(),
              att["yaw_rate"][0].item(),
              att["pitch"][0].item(),
              att["roll"][0].item(),
              robot.data.root_link_pos_w[0, 2].item(),
          ]
      )

  def rms(values: list[float]) -> float:
    return float(torch.tensor(values).pow(2).mean().sqrt())

  print(f"steps: {cfg.steps} ({cfg.steps * base.step_dt:.1f} s), envs: {cfg.num_envs}")
  print(f"  RMS |vx - vx*|      : {rms(err_vx):.3f} m/s")
  print(f"  RMS |wz - wz*|      : {rms(err_wz):.3f} rad/s")
  print(f"  RMS |L0 - L0*|      : {rms(err_l0) * 1e3:.2f} mm"
        f"   (L0 cmd {base.command_manager.get_command('command')[0, 2].item():.4f} m,"
        f" actual {sum(l0_mean) / len(l0_mean):.4f} m)")
  print(f"  mean base height    : {sum(base_z_mean) / len(base_z_mean):.4f} m")
  print(f"  mean |pitch|        : {sum(pitch_abs) / len(pitch_abs):.3f} rad")
  print(f"  mean |roll|         : {sum(roll_abs) / len(roll_abs):.3f} rad")
  print(f"  terminations        : {falls}  (per env: {per_env_falls.tolist()})")
  if falls:
    print(f"  mean episode length : {(cfg.num_envs * cfg.steps) / max(falls, 1) * base.step_dt:.1f} s")

  if cfg.csv and rows:
    out = Path(cfg.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
      fh.write("t,vx_cmd,vx,wz_cmd,wz,pitch,roll,base_z\n")
      for row in rows:
        fh.write(",".join(f"{v:.5f}" for v in row) + "\n")
    print(f"  trace written to {out}")


if __name__ == "__main__":
  main()
