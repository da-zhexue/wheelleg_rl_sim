"""Command term: body-frame velocity + virtual leg length.

Command layout (3): ``[lin_vel_x (m/s), ang_vel_z (rad/s), leg_length (m)]``.

Training follows the SuperMimic velocity-task convention: body-frame velocity
commands sampled uniformly from the configured ranges at every episode start
(and periodically), with a fraction of environments commanded to "stand"
(zero velocity, nominal leg length).

For the play demo (``play_sequence`` set) the command is not sampled: it walks a
scripted list of ``(duration_s, command)`` entries, so a trained policy can be
shown standing -> driving -> turning -> changing leg length.  The Viser viewer
additionally offers a joystick (sliders) that overrides the script when enabled.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from .kinematics import LEG_LENGTH_RANGE, NOMINAL_LEG_LENGTH

if TYPE_CHECKING:
  import viser

  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class WheelLegCommandCfg(CommandTermCfg):
  """Configuration for the wheel-leg command term."""

  entity_name: str = "robot"

  @dataclass
  class Ranges:
    lin_vel_x: tuple[float, float] = (-0.5, 0.5)
    ang_vel_z: tuple[float, float] = (-0.8, 0.8)
    leg_length: tuple[float, float] = LEG_LENGTH_RANGE

  ranges: Ranges = field(default_factory=Ranges)

  rel_standing_envs: float = 0.2
  """Fraction of environments that get a standing command (zero velocity)."""

  play_sequence: tuple[tuple[float, tuple[float, float, float]], ...] | None = None
  """Scripted demo commands ``(duration_s, (vx, wz, L0))`` used in play mode.

  Only for the demo task (``Mjlab-WheelLeg-Demo``); it takes precedence over
  ``fixed_command``.
  """

  fixed_command: tuple[float, float, float] | None = None
  """Constant play command ``(vx, wz, L0)``; set by ``--vx/--wz/--leg-length``."""

  def build(self, env: ManagerBasedRlEnv) -> "WheelLegCommand":
    return WheelLegCommand(self, env)


class WheelLegCommand(CommandTerm):
  cfg: WheelLegCommandCfg

  def __init__(self, cfg: WheelLegCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._command = torch.zeros(self.num_envs, 3, device=self.device)
    self._command[:, 2] = NOMINAL_LEG_LENGTH
    self.metrics["error_lin_vel_x"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_ang_vel_z"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_leg_length"] = torch.zeros(self.num_envs, device=self.device)

    # Play-mode script state.
    self._sequence = tuple(cfg.play_sequence or ())
    self._sequence_time = 0.0
    self._sequence_idx = 0

    # Viser joystick handles (set by create_gui).
    self._joystick_enabled: viser.GuiCheckboxHandle | None = None
    self._joystick_sliders: list[viser.GuiSliderHandle] = []
    self._joystick_get_env_idx: Callable[[], int] | None = None

  @property
  def command(self) -> torch.Tensor:
    return self._command

  # ------------------------------------------------------------------ commands

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    # Playback drives the command (fixed setpoint or scripted sequence).
    if self._sequence:
      return
    if self.cfg.fixed_command is not None:
      self._apply_fixed_command(env_ids)
      return
    r = torch.empty(len(env_ids), device=self.device)
    lo, hi = self.cfg.ranges.lin_vel_x
    self._command[env_ids, 0] = r.uniform_(lo, hi)
    lo, hi = self.cfg.ranges.ang_vel_z
    self._command[env_ids, 1] = r.uniform_(lo, hi)
    lo, hi = self.cfg.ranges.leg_length
    self._command[env_ids, 2] = r.uniform_(lo, hi)

    standing = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs
    if bool(standing.any()):
      ids = env_ids[standing]
      self._command[ids, 0] = 0.0
      self._command[ids, 1] = 0.0
      self._command[ids, 2] = NOMINAL_LEG_LENGTH

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    del env_ids
    if self._sequence:
      self._advance_sequence()
    elif self.cfg.fixed_command is not None:
      self._apply_fixed_command(None)

  def _apply_fixed_command(self, env_ids: torch.Tensor | None) -> None:
    """Hold the user-provided ``(vx, wz, L0)`` setpoint."""
    assert self.cfg.fixed_command is not None
    vx, wz, l0 = self.cfg.fixed_command
    if env_ids is None:
      self._command[:, 0] = vx
      self._command[:, 1] = wz
      self._command[:, 2] = l0
    else:
      self._command[env_ids, 0] = vx
      self._command[env_ids, 1] = wz
      self._command[env_ids, 2] = l0

  def _advance_sequence(self) -> None:
    """Walk the scripted play commands (all environments share one clock)."""
    duration, cmd = self._sequence[self._sequence_idx]
    self._sequence_time += self._env.step_dt
    if self._sequence_time >= duration:
      self._sequence_time = 0.0
      self._sequence_idx = (self._sequence_idx + 1) % len(self._sequence)
      duration, cmd = self._sequence[self._sequence_idx]
    self._command[:, 0] = cmd[0]
    self._command[:, 1] = cmd[1]
    self._command[:, 2] = cmd[2]

  def _update_metrics(self) -> None:
    from .state import attitude, legs_state, lin_vel_robot_frame

    vel = lin_vel_robot_frame(self._env)
    att = attitude(self._env)
    L0 = legs_state(self._env)["L0"].mean(dim=-1)
    self.metrics["error_lin_vel_x"] += torch.abs(self._command[:, 0] - vel[:, 0])
    self.metrics["error_ang_vel_z"] += torch.abs(self._command[:, 1] - att["yaw_rate"])
    self.metrics["error_leg_length"] += torch.abs(self._command[:, 2] - L0)

  # --------------------------------------------------------------------- GUI

  def create_gui(
      self,
      name: str,
      server: "viser.ViserServer",
      get_env_idx: Callable[[], int],
      on_change: Callable[[], None] | None = None,
      request_action: Callable[[str, Any], None] | None = None,
  ) -> None:
    """Setpoint sliders for play: forward velocity / yaw rate / leg length.

    The sliders start at the configured setpoint, and the joystick starts
    *enabled* whenever play holds a fixed setpoint (so moving a slider takes
    effect immediately).  With ``--demo`` (scripted sequence) it starts disabled
    and moving the sliders only takes over once the box is ticked.
    """
    del on_change, request_action
    from viser import Icon

    ranges = self.cfg.ranges
    current = self.cfg.fixed_command or (
        0.0,
        0.0,
        NOMINAL_LEG_LENGTH,
    )
    axes = [
        ("lin_vel_x (m/s)", ranges.lin_vel_x[0], ranges.lin_vel_x[1], 0.05, current[0]),
        ("ang_vel_z (rad/s)", ranges.ang_vel_z[0], ranges.ang_vel_z[1], 0.1, current[1]),
        ("leg_length (m)", ranges.leg_length[0], ranges.leg_length[1], 0.001, current[2]),
    ]
    sliders = []
    with server.gui.add_folder(name.capitalize()):
      enabled = server.gui.add_checkbox(
          "Enable joystick", initial_value=self.cfg.fixed_command is not None
      )
      for label, lo, hi, step, value in axes:
        sliders.append(
            server.gui.add_slider(
                label, min=lo, max=hi, step=step, initial_value=value
            )
        )
      zero = server.gui.add_button("Stand", icon=Icon.SQUARE_X)
      readout = server.gui.add_text(
          "current command", initial_value="--", disabled=True
      )

      @zero.on_click
      def _(_) -> None:
        sliders[0].value = 0.0
        sliders[1].value = 0.0
        sliders[2].value = NOMINAL_LEG_LENGTH

    self._joystick_enabled = enabled
    self._joystick_sliders = sliders
    self._joystick_get_env_idx = get_env_idx
    self._joystick_readout = readout
    self._joystick_readout_counter = 0

  def compute(self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
    super().compute(dt, env_ids)
    if self._joystick_enabled is not None and self._joystick_enabled.value:
      assert self._joystick_get_env_idx is not None
      idx = self._joystick_get_env_idx()
      for i, slider in enumerate(self._joystick_sliders):
        self._command[idx, i] = slider.value
    # Show the command that is actually in effect (throttled to ~20 Hz).
    readout = getattr(self, "_joystick_readout", None)
    if readout is not None:
      self._joystick_readout_counter = getattr(self, "_joystick_readout_counter", 0) + 1
      if self._joystick_readout_counter % 5 == 0:
        vx, wz, l0 = self._command[0].tolist()
        readout.value = f"vx {vx:+.2f} m/s | wz {wz:+.2f} rad/s | L0 {l0:.4f} m"
