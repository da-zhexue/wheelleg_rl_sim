"""Unit tests for the three-phase jump state machine (``tasks/jump.py``).

``jump.py`` only depends on torch, so it is loaded directly from its path here —
importing ``wheelleg_ppo.tasks`` would pull mjlab, which is not installed on this
machine.  Run with::

    python -m pytest src/ppo/tests/test_jump_state_machine.py -q
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest
import torch

JUMP_PATH = (
    pathlib.Path(__file__).resolve().parents[1]
    / "wheelleg_ppo"
    / "tasks"
    / "jump.py"
)


def _load_jump():
  spec = importlib.util.spec_from_file_location("wheelleg_jump", JUMP_PATH)
  module = importlib.util.module_from_spec(spec)
  sys.modules["wheelleg_jump"] = module
  assert spec.loader is not None
  spec.loader.exec_module(module)
  return module


jump = _load_jump()
IDLE, COMPRESS, EXTEND, RECOVER = jump.IDLE, jump.COMPRESS, jump.EXTEND, jump.RECOVER
DT = 0.01  # 100 Hz control rate


def _machine(n: int = 1, **cfg_overrides):
  cfg = jump.JumpCfg(**cfg_overrides)
  return jump.JumpStateMachine(cfg, n, "cpu")


def _l0(n: int, left: float, right: float | None = None) -> torch.Tensor:
  right = left if right is None else right
  return torch.tensor([[left, right]] * n, dtype=torch.float32)


def _cmd(n: int, value: float) -> torch.Tensor:
  return torch.full((n,), value, dtype=torch.float32)


def test_idle_publishes_the_command():
  sm = _machine()
  cmd = _cmd(1, 0.070)
  for _ in range(5):
    ref = sm.update(_l0(1, 0.070), cmd, DT)
  assert sm.phase().tolist() == [IDLE]
  assert torch.allclose(ref, cmd)


def test_request_starts_the_compression_phase():
  sm = _machine()
  cmd = _cmd(1, 0.070)
  started = sm.request(None, cmd)
  assert started.tolist() == [True]
  ref = sm.update(_l0(1, 0.070), cmd, DT)
  assert sm.phase().tolist() == [COMPRESS]
  assert torch.allclose(ref, cmd + sm.cfg.compress_delta, atol=1e-6)
  assert sm.jump_count().item() == 1


def test_full_sequence_idle_compress_extend_recover_idle():
  """Phase order and the reference published on every step.

  The reference of a step belongs to the phase the env was in at the *start* of
  that step, so a transition (decided on this step) takes effect on the next one
  -- the same convention as the firmware, which flips its flags on the cycle a
  counter passes.
  """
  sm = _machine()
  cmd = _cmd(1, 0.070)

  # 0) idle publishes the command
  assert torch.allclose(sm.update(_l0(1, 0.070), cmd, DT), cmd)

  # 1) compress: the crouch setpoint is tracked until both legs cross the bound
  sm.request(None, cmd)
  for _ in range(3):
    ref = sm.update(_l0(1, 0.070), cmd, DT)
    assert sm.phase().tolist() == [COMPRESS]
    assert torch.allclose(ref, cmd + sm.cfg.compress_delta, atol=1e-6)

  # crossing below the bound decides the transition, but this step still tracks
  # the crouch setpoint (10 ms hold == one control step at 100 Hz)
  ref = sm.update(_l0(1, 0.062), cmd, DT)
  assert sm.phase().tolist() == [EXTEND]
  assert torch.allclose(ref, cmd + sm.cfg.compress_delta, atol=1e-6)

  # 2) extend: the push-off setpoint is published while the leg is still below
  ref = sm.update(_l0(1, 0.085), cmd, DT)
  assert sm.phase().tolist() == [EXTEND]
  assert torch.allclose(ref, cmd + sm.cfg.extend_delta, atol=1e-6)
  # ... crossing the upper bound switches to RECOVER on the next step
  ref = sm.update(_l0(1, 0.090), cmd, DT)
  assert sm.phase().tolist() == [RECOVER]
  assert torch.allclose(ref, cmd + sm.cfg.extend_delta, atol=1e-6)

  # 3) recover: the landing setpoint is tracked for the step that decides the
  #    transition (one control step is longer than the 3 ms recover hold), then
  #    the machine is idle with a cooldown and publishes the plain command again.
  ref = sm.update(_l0(1, 0.072), cmd, DT)
  assert sm.phase().tolist() == [IDLE]
  assert torch.allclose(ref, cmd + sm.cfg.recover_delta, atol=1e-6)
  ref = sm.update(_l0(1, 0.072), cmd, DT)
  assert sm.phase().tolist() == [IDLE]
  assert torch.allclose(ref, cmd, atol=1e-6)
  assert sm.state.cooldown_s.item() > 0.0

  # A new request is ignored while cooling down.
  assert sm.request(None, cmd).tolist() == [False]


def test_both_legs_must_satisfy_the_bound():
  sm = _machine()
  cmd = _cmd(1, 0.070)
  sm.request(None, cmd)
  # Right leg stays long: compression never completes, the timeout takes over.
  for _ in range(3):
    sm.update(_l0(1, 0.062, 0.070), cmd, DT)
    assert sm.phase().tolist() == [COMPRESS]
  assert sm.phase().tolist() == [COMPRESS]


def test_phase_timeout_falls_through():
  sm = _machine(compress_timeout_s=0.05)
  cmd = _cmd(1, 0.070)
  sm.request(None, cmd)
  steps = int(round(0.05 / DT)) + 2
  for _ in range(steps):
    sm.update(_l0(1, 0.070), cmd, DT)  # never reaches the bound
  assert sm.phase().tolist() == [EXTEND]


def test_split_legs_do_not_advance():
  sm = _machine(max_leg_gap=0.010)
  cmd = _cmd(1, 0.070)
  sm.request(None, cmd)
  # Mean is small enough but the legs are 40 mm apart: treat as unusable.
  for _ in range(5):
    sm.update(_l0(1, 0.040, 0.082), cmd, DT)
  assert sm.phase().tolist() == [COMPRESS]


def test_independent_environments():
  sm = _machine(2)
  cmd = _cmd(2, 0.070)
  sm.request(torch.tensor([0]), cmd)
  assert sm.phase().tolist() == [COMPRESS, IDLE]
  sm.update(_l0(2, 0.070), cmd, DT)
  assert sm.phase().tolist() == [COMPRESS, IDLE]
  ref = sm.update(_l0(2, 0.070), cmd, DT)
  # Env 1 keeps tracking the plain command, env 0 is crouching.
  assert torch.allclose(ref[1], cmd[1], atol=1e-6)
  assert torch.allclose(ref[0], cmd[0] + sm.cfg.compress_delta, atol=1e-6)


def test_reset_clears_the_phase():
  sm = _machine()
  cmd = _cmd(1, 0.070)
  sm.request(None, cmd)
  sm.update(_l0(1, 0.070), cmd, DT)
  assert sm.phase().tolist() == [COMPRESS]
  sm.reset(None)
  assert sm.phase().tolist() == [IDLE]
  assert sm.state.cooldown_s.item() == pytest.approx(0.0)


@pytest.mark.parametrize("cmd_value", [0.060, 0.070, 0.100])
def test_pulse_is_relative_to_any_command(cmd_value):
  sm = _machine()
  cmd = _cmd(1, cmd_value)
  sm.request(None, cmd)
  ref = sm.update(_l0(1, cmd_value), cmd, DT)
  assert torch.allclose(ref, torch.tensor([cmd_value + sm.cfg.compress_delta]), atol=1e-6)
