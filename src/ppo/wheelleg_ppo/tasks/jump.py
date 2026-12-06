"""Three-phase jump state machine (mirrors the firmware's ``chassis_jump()``).

Why this exists
---------------
The firmware in ``wheelleg_lqr`` jumps with a small state machine rather than a
constant action (``APP/chassis_task.c:302-409``): a trigger moves both legs to a
*compress* setpoint, a leg-length hysteresis with a consecutive-cycle counter
advances to *extend*, and a third *recover* phase returns to the normal setpoint.
The operator only ever presses RT once (``chassis_task.c:226-230``); everything
else is feedback driven.

This module is the training-side (vectorised, torch) implementation of that
machine.  The deployment host carries an equivalent copy in
``src/ctrl/wheelleg_ctrl.py`` (same phases, same parameters, numpy) — the two are
kept in sync through ``docs/obs_jump_contract.md`` section 3.

Fidelity notes (deliberate deviations, also listed in the contract)
------------------------------------------------------------------
* The firmware's setpoints (``JUMP_*_LEG_LEN`` = 0.0730/0.0770/0.0740 around a
  0.0704 default) are an 8 mm pulse *above* the stance realised through VMC force
  loading, not a geometric crouch.  This robot's leg reaches 0.059-0.207 m, so
  the pulse here is a real crouch/extend around the commanded leg length.
* The firmware has no phase timeout; leaving a phase to feedback alone can hang
  an RL env forever, so every phase has a timeout that falls through to the next.
* "Both legs satisfied" is checked per leg (as in the firmware, which keeps one
  counter per leg and requires both), not on the mean.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

IDLE = 0
COMPRESS = 1
EXTEND = 2
RECOVER = 3

NUM_PHASES = 4

PHASE_NAMES: tuple[str, ...] = ("idle", "compress", "extend", "recover")


@dataclass
class JumpCfg:
  """Parameters of the three-phase jump pulse, relative to the commanded L0.

  Every leg-length entry is an *offset* from the leg-length command in effect
  when the jump was triggered, so a jump works at any commanded height in the
  0.06-0.10 m range.
  """

  compress_delta: float = -0.010
  """Setpoint offset of the crouch phase (m)."""
  compress_done_bound: float = -0.006
  """Both legs below ``L0_cmd + bound`` means the crouch finished (m)."""
  compress_hold_s: float = 0.010
  """Consecutive time both legs must satisfy the bound (s): 10 cycles @1 kHz."""

  extend_delta: float = 0.022
  """Setpoint offset of the push-off phase (m)."""
  extend_done_bound: float = 0.016
  """Both legs above ``L0_cmd + bound`` means the push-off finished (m)."""
  extend_hold_s: float = 0.002
  """Consecutive time above the bound (s): 2 cycles @1 kHz."""

  recover_delta: float = 0.002
  """Setpoint offset of the landing/recovery phase (m)."""
  recover_done_bound: float = 0.006
  """Both legs below ``L0_cmd + bound`` means recovery finished (m)."""
  recover_hold_s: float = 0.003
  """Consecutive time below the bound (s): 3 cycles @1 kHz."""

  compress_timeout_s: float = 0.15
  """Safety fall-through to ``EXTEND`` if the crouch never completes (s)."""
  extend_timeout_s: float = 0.15
  """Safety fall-through to ``RECOVER`` if the push-off never completes (s)."""
  recover_timeout_s: float = 0.30
  """Safety fall-through to ``IDLE`` if the landing never completes (s)."""

  cooldown_s: float = 0.40
  """Minimum time between two jumps (s)."""

  max_leg_gap: float = 0.020
  """Largest left/right leg-length difference still considered "both legs" (m).

  The firmware tracks a counter per leg and advances only when both counters pass
  their threshold, i.e. both legs must physically reach the bound.  Here the same
  check runs per leg; this field only guards against a pathological split (one
  leg stuck) keeping a phase alive until the timeout.
  """


@dataclass
class JumpState:
  """Per-environment state machine state (tensors of shape ``(num_envs,)``)."""

  phase: torch.Tensor
  hold_s: torch.Tensor
  phase_s: torch.Tensor
  cooldown_s: torch.Tensor
  base_leg_length: torch.Tensor
  jump_count: torch.Tensor = field(default=None)  # type: ignore[assignment]

  def __post_init__(self) -> None:
    if self.jump_count is None:
      self.jump_count = torch.zeros_like(self.phase)


class JumpStateMachine:
  """Vectorised three-phase jump machine (one instance per command term).

  Args:
      cfg: pulse parameters.
      num_envs: number of environments.
      device: torch device of the episode buffers.
      seed: unused, kept so the signature mirrors the other managers' terms.
  """

  def __init__(
      self,
      cfg: JumpCfg,
      num_envs: int,
      device: str | torch.device,
      seed: int | None = None,
  ) -> None:
    del seed
    self.cfg = cfg
    self.num_envs = num_envs
    self.device = device
    zeros = torch.zeros(num_envs, device=device)
    self.state = JumpState(
      phase=torch.zeros(num_envs, dtype=torch.long, device=device),
      hold_s=zeros.clone(),
      phase_s=zeros.clone(),
      cooldown_s=zeros.clone(),
      base_leg_length=zeros.clone(),
      jump_count=zeros.clone(),
    )

  # ------------------------------------------------------------------ helpers
  def _ids(
      self, env_ids: torch.Tensor | slice | None
  ) -> torch.Tensor | slice:
    if env_ids is None:
      return slice(None)
    return env_ids

  def phase(self) -> torch.Tensor:
    """Current phase index per env, ``(num_envs,)`` long."""
    return self.state.phase

  def jumping(self) -> torch.Tensor:
    """``(num_envs,)`` bool: not in ``IDLE``."""
    return self.state.phase != IDLE

  def jump_count(self) -> torch.Tensor:
    """Number of jumps started per env since construction (diagnostics)."""
    return self.state.jump_count

  # ------------------------------------------------------------------- events
  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Clear the machine for ``env_ids`` (an episode ended)."""
    ids = self._ids(env_ids)
    self.state.phase[ids] = IDLE
    self.state.hold_s[ids] = 0.0
    self.state.phase_s[ids] = 0.0
    self.state.cooldown_s[ids] = 0.0
    self.state.base_leg_length[ids] = 0.0

  def request(
      self, env_ids: torch.Tensor | None, leg_length_cmd: torch.Tensor
  ) -> torch.Tensor:
    """Ask for one jump on ``env_ids``; returns the mask actually accepted.

    Only idle environments that are not cooling down start a jump, mirroring the
    firmware, which ignores RT while ``jump_flag`` is non-zero.
    """
    ids = self._ids(env_ids)
    eligible = (
        (self.state.phase[ids] == IDLE) & (self.state.cooldown_s[ids] <= 0.0)
    )
    target = self.state.phase[ids]
    target = torch.where(eligible, torch.full_like(target, COMPRESS), target)
    self.state.phase[ids] = target
    self.state.base_leg_length[ids] = torch.where(
        eligible, leg_length_cmd[ids], self.state.base_leg_length[ids]
    )
    self.state.hold_s[ids] = torch.where(eligible, torch.zeros_like(target, dtype=torch.float), self.state.hold_s[ids])
    self.state.phase_s[ids] = torch.where(eligible, torch.zeros_like(target, dtype=torch.float), self.state.phase_s[ids])
    self.state.jump_count[ids] += eligible.to(self.state.jump_count.dtype)
    return eligible

  # -------------------------------------------------------------------- update
  def update(
      self,
      leg_length: torch.Tensor,
      leg_length_cmd: torch.Tensor,
      dt: float,
  ) -> torch.Tensor:
    """Advance the machine one control step.

    Args:
        leg_length: measured ``L0`` per leg, ``(num_envs, 2)``, metres.
        leg_length_cmd: the *unmodulated* leg-length command, ``(num_envs,)``.
        dt: control period (s).

    Returns:
        The leg-length reference for *this* step, ``(num_envs,)``: the setpoint of
        the phase the environment was in at the start of the step (so a phase
        transition takes effect from the next step, like the firmware), else
        ``leg_length_cmd``.
    """
    cfg = self.cfg
    st = self.state
    lo = leg_length[:, 0]
    hi = leg_length[:, 1]
    leg_lo = torch.minimum(lo, hi)
    leg_hi = torch.maximum(lo, hi)
    both_sane = (leg_hi - leg_lo) <= cfg.max_leg_gap

    base = st.base_leg_length

    # 1) The reference in effect during this step is the one of the phase the env
    #    is in *at the start* of the step (the firmware advances its flags on the
    #    cycle a counter passes, so the new setpoint applies from the next cycle).
    ref = torch.where(
        st.phase == COMPRESS,
        base + cfg.compress_delta,
        torch.where(
            st.phase == EXTEND,
            base + cfg.extend_delta,
            torch.where(st.phase == RECOVER, base + cfg.recover_delta, leg_length_cmd),
        ),
    )

    st.cooldown_s = torch.clamp(st.cooldown_s - dt, min=0.0)
    st.phase_s = st.phase_s + dt

    def advance(mask: torch.Tensor, done: torch.Tensor, next_phase: int) -> None:
      """Move ``mask & done`` envs to ``next_phase`` and reset their counters."""
      ids = mask & done
      if not bool(ids.any()):
        return
      st.phase = torch.where(ids, torch.full_like(st.phase, next_phase), st.phase)
      st.hold_s = torch.where(ids, torch.zeros_like(st.hold_s), st.hold_s)
      st.phase_s = torch.where(ids, torch.zeros_like(st.phase_s), st.phase_s)

    # 2) compress -> extend (both legs below the crouch bound, or timeout)
    m = st.phase == COMPRESS
    if bool(m.any()):
      ok = m & both_sane & (leg_hi < base + cfg.compress_done_bound)
      st.hold_s = torch.where(ok, st.hold_s + dt, torch.where(m, 0.0, st.hold_s))
      advance(
          m,
          (st.hold_s >= cfg.compress_hold_s) | (st.phase_s >= cfg.compress_timeout_s),
          EXTEND,
      )

    # 3) extend -> recover (both legs above the push-off bound, or timeout)
    m = st.phase == EXTEND
    if bool(m.any()):
      ok = m & both_sane & (leg_lo > base + cfg.extend_done_bound)
      st.hold_s = torch.where(ok, st.hold_s + dt, torch.where(m, 0.0, st.hold_s))
      advance(
          m,
          (st.hold_s >= cfg.extend_hold_s) | (st.phase_s >= cfg.extend_timeout_s),
          RECOVER,
      )

    # 4) recover -> idle (landed below the recover bound, or timeout) + cooldown
    m = st.phase == RECOVER
    if bool(m.any()):
      ok = m & both_sane & (leg_lo < base + cfg.recover_done_bound)
      st.hold_s = torch.where(ok, st.hold_s + dt, torch.where(m, 0.0, st.hold_s))
      done = (st.hold_s >= cfg.recover_hold_s) | (st.phase_s >= cfg.recover_timeout_s)
      ids = m & done
      if bool(ids.any()):
        advance(m, done, IDLE)
        st.cooldown_s = torch.where(
            ids, torch.full_like(st.cooldown_s, cfg.cooldown_s), st.cooldown_s
        )

    return ref
