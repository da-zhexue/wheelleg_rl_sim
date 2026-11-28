"""Action term: hip position PD + wheel torque.

The wheel-leg is actuated like the classic controller of ``src/lqr``:
the four hip joints track a position target through a PD law (they are the
diamond 4-bar motors) and the two wheels get a direct torque (the LQR's wheel
torque, here produced by the policy).

Action layout (6): ``[hip_1, hip_2, hip_4, hip_3, wheel_1, wheel_2]``
(raw policy output in [-1, 1]):
    hip  : target = default + hip_scale * a, torque = kp * (target - q) - kd * dq
    wheel: torque = wheel_scale * a
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from .kinematics import hip_actuator_names, hip_joint_names, wheel_joint_names, wheel_actuator_names


@dataclass(kw_only=True)
class WheelLegActionCfg(ActionTermCfg):
  """Configuration for the wheel-leg action term."""

  hip_names: tuple[str, ...] = hip_joint_names()
  wheel_names: tuple[str, ...] = wheel_joint_names()
  actuator_names: tuple[str, ...] = hip_actuator_names() + wheel_actuator_names()
  hip_scale: float = 0.35
  """Position offset (rad) added to the default stance for a full action."""
  hip_kp: float = 40.0
  # NB: the PD damping torque is applied through ctrl, i.e. it is an *explicit*
  # damping term: with 17 N*m motors a large kd (2.0) exceeds the explicit
  # stability bound (kd < 2*J/dt) and makes the closed-chain legs chatter, so it
  # stays small; the model's joint damping does the rest.
  hip_kd: float = 0.3
  wheel_scale: float = 1.0
  """Wheel torque (N*m) for a full action (the hub motor itself can do 3 N*m)."""
  joint_margin: float = 0.02

  def build(self, env) -> "WheelLegAction":
    return WheelLegAction(self, env)


class WheelLegAction(ActionTerm):
  cfg: WheelLegActionCfg

  def __init__(self, cfg: WheelLegActionCfg, env):
    super().__init__(cfg, env)
    self._hip_ids, hip_names = self._entity.find_joints(
        list(cfg.hip_names), preserve_order=True
    )
    if tuple(hip_names) != tuple(cfg.hip_names):
      raise RuntimeError(
          f"hip joint order mismatch: requested={cfg.hip_names}, got={tuple(hip_names)}"
      )
    self._wheel_ids, wheel_names = self._entity.find_joints(
        list(cfg.wheel_names), preserve_order=True
    )
    if tuple(wheel_names) != tuple(cfg.wheel_names):
      raise RuntimeError(
          f"wheel joint order mismatch: requested={cfg.wheel_names}, "
          f"got={tuple(wheel_names)}"
      )
    self._joint_ids = list(self._hip_ids) + list(self._wheel_ids)

    limits = self._entity.data.joint_pos_limits[0][self._hip_ids].to(torch.float64)
    self._q_lo = limits[:, 0] + cfg.joint_margin
    self._q_hi = limits[:, 1] - cfg.joint_margin
    default = self._entity.data.default_joint_pos[:, self._hip_ids].to(torch.float64)
    self._q_default = torch.clamp(default, self._q_lo, self._q_hi)

    # Torque limits come from the XML actuator ctrlrange.
    act_ids, act_names = self._entity.find_actuators(
        list(cfg.actuator_names), preserve_order=True
    )
    if tuple(act_names) != tuple(cfg.actuator_names):
      raise RuntimeError(
          f"actuator order mismatch: requested={cfg.actuator_names}, "
          f"got={tuple(act_names)}"
      )
    global_ctrl_ids = self._entity.indexing.ctrl_ids[
        torch.tensor(act_ids, dtype=torch.long, device=self.device)
    ]
    ctrlrange = env.sim.mj_model.actuator_ctrlrange[global_ctrl_ids.cpu().numpy()]
    self._tau_lo = torch.as_tensor(
        ctrlrange[:, 0], dtype=torch.float64, device=self.device
    )
    self._tau_hi = torch.as_tensor(
        ctrlrange[:, 1], dtype=torch.float64, device=self.device
    )

    self._raw_actions = torch.zeros(self.num_envs, self.action_dim, device=self.device)
    # default_joint_pos is already per-environment: (num_envs, n_hip).
    self._hip_target = self._q_default.clone()

  @property
  def action_dim(self) -> int:
    return len(self._joint_ids)

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw_actions

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions[:] = torch.clamp(actions, -1.0, 1.0)
    n_hip = len(self._hip_ids)
    self._hip_target = torch.clamp(
        self._q_default + self.cfg.hip_scale * self._raw_actions[:, :n_hip],
        min=self._q_lo,
        max=self._q_hi,
    )

  def apply_actions(self) -> None:
    n_hip = len(self._hip_ids)
    q = self._entity.data.joint_pos[:, self._hip_ids].to(torch.float64)
    dq = self._entity.data.joint_vel[:, self._hip_ids].to(torch.float64)
    tau_hip = self.cfg.hip_kp * (self._hip_target - q) - self.cfg.hip_kd * dq
    tau_wheel = self.cfg.wheel_scale * self._raw_actions[:, n_hip:].to(torch.float64)
    tau = torch.cat([tau_hip, tau_wheel], dim=-1)
    tau = torch.clamp(tau, min=self._tau_lo, max=self._tau_hi)
    self._entity.set_joint_effort_target(
        tau.to(torch.float32), joint_ids=self._joint_ids
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._raw_actions[env_ids] = 0.0
    self._hip_target[env_ids] = self._q_default[env_ids]
