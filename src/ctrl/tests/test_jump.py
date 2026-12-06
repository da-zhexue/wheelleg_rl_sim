"""Unit tests for the three-phase jump state machine (no hardware, no torch).

``ctrl.wheelleg_ctrl.JumpStateMachine`` is the deployment twin of the training
task's ``src/ppo/wheelleg_ppo/tasks/jump.py``.  These tests pin

* the advance rules of the contract (``docs/obs_jump_contract.md`` section 3):
  per-phase setpoint, hysteresis bound, consecutive-hold time, timeout,
  cooldown, and the per-leg "both legs" rule,
* the *parity* with the training constants, which is checked by parsing the
  training module with :mod:`ast` so no ``torch``/``mjlab`` import is needed,
* the exact tick at which the reported phase changes (the reference of a tick is
  computed from the phase *before* the update, the phase reported is the one
  *after*, exactly like the training pipeline: command term first, observation
  afterwards).

Run from the repository root::

    python -m pytest src/ctrl/tests/test_jump.py -q
"""

from __future__ import annotations

import ast
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from ctrl.wheelleg_ctrl import (
    DEFAULT_LEG_LENGTH,
    JUMP_COMPRESS,
    JUMP_EXTEND,
    JUMP_IDLE,
    JUMP_PHASES,
    JUMP_PHASE_NAMES,
    JUMP_RECOVER,
    JumpCfg,
    JumpReference,
    JumpStateMachine,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
TRAINING_JUMP = REPO_ROOT / "src" / "ppo" / "wheelleg_ppo" / "tasks" / "jump.py"

#: Control period used throughout (the deployment tick; the training env uses 5 ms).
DT = 0.01

#: Leg lengths the tests feed in (metres).
L_LO = 0.0584  # nominal-ish stance, below L0_cmd - 6 mm for L0_cmd = 0.070
L_HI = 0.0920  # above L0_cmd + 16 mm for L0_cmd = 0.070


# =============================================================================
# helpers
# =============================================================================


def machine(**overrides) -> JumpStateMachine:
    """State machine with (optionally overridden) default parameters."""
    cfg = JumpCfg(**overrides) if overrides else JumpCfg()
    return JumpStateMachine(cfg)


def run(m: JumpStateMachine, l0, seconds: float, cmd: float = DEFAULT_LEG_LENGTH):
    """Feed ``l0`` for ``seconds`` and return the last :class:`JumpReference`."""
    reference = m.update(l0, cmd, DT)
    for _ in range(max(0, int(round(seconds / DT)) - 1)):
        reference = m.update(l0, cmd, DT)
    return reference


def advance_until(m: JumpStateMachine, phase: int, l0, cmd=DEFAULT_LEG_LENGTH,
                  limit: int = 200):
    """Step with ``l0`` until ``m.phase`` becomes ``phase`` (fails on a timeout)."""
    for _ in range(limit):
        reference = m.update(l0, cmd, DT)
        if m.phase == phase:
            return reference
    raise AssertionError(f"phase {phase} not reached within {limit} ticks")


# =============================================================================
# parity with the training task
# =============================================================================


def _literal(node: ast.AST) -> float | None:
    """Numeric literal of an ``ast`` node (handles ``-0.010`` as UnaryOp)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
    ):
        return -float(node.operand.value)
    return None


def _training_jump_cfg_defaults() -> dict[str, float]:
    """``JumpCfg`` field defaults of ``src/ppo/.../tasks/jump.py``, read with ast."""
    tree = ast.parse(TRAINING_JUMP.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "JumpCfg":
            defaults: dict[str, float] = {}
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    value = _literal(item.value)
                    if value is None:
                        raise AssertionError(
                            f"unexpected default for JumpCfg.{item.target.id}: "
                            f"{ast.dump(item.value)[:80]}"
                        )
                    defaults[item.target.id] = value
            return defaults
    raise AssertionError(f"no JumpCfg class in {TRAINING_JUMP}")


def test_defaults_match_the_training_task():
    """Train and deploy must publish the same pulse, or sim2real drifts."""
    if not TRAINING_JUMP.is_file():  # pragma: no cover - repo layout guard
        pytest.skip(f"training module not found: {TRAINING_JUMP}")
    training = _training_jump_cfg_defaults()
    deploy = {f.name: getattr(JumpCfg(), f.name) for f in fields(JumpCfg)}
    assert set(training) == set(deploy), "JumpCfg fields diverged from the training task"
    for name, value in training.items():
        assert deploy[name] == pytest.approx(value), name


def test_phase_constants_match_the_training_task():
    """IDLE/COMPRESS/EXTEND/RECOVER are 0/1/2/3 on both sides (obs scaling)."""
    assert (JUMP_IDLE, JUMP_COMPRESS, JUMP_EXTEND, JUMP_RECOVER) == (0, 1, 2, 3)
    assert JUMP_PHASES == 4
    assert JUMP_PHASE_NAMES == ("idle", "compress", "extend", "recover")


# =============================================================================
# idle / request
# =============================================================================


def test_idle_passes_the_commanded_leg_length_through():
    m = machine()
    reference = m.update((L_LO, L_LO), 0.073, DT)
    assert reference == JumpReference(JUMP_IDLE, 0.073)
    assert reference.jumping is False
    assert m.jumping is False and m.jumps == 0


def test_request_starts_the_crouch_at_the_current_command():
    m = machine()
    assert m.request(0.072) is True
    assert m.phase == JUMP_COMPRESS
    assert m.base_leg_length == pytest.approx(0.072)
    assert m.jumps == 1
    # already jumping -> ignored (the firmware ignores RT the same way)
    assert m.request(0.072) is False


def test_compress_reference_is_relative_to_the_requested_length():
    for cmd in (0.060, 0.070, 0.100):
        m = machine()
        assert m.request(cmd) is True
        reference = m.update((cmd, cmd), cmd, DT)
        assert reference.reference_leg_length == pytest.approx(cmd - 0.010)


# =============================================================================
# phase advance (feedback driven)
# =============================================================================


def test_compress_advances_after_the_hold_time():
    m = machine()
    m.request(DEFAULT_LEG_LENGTH)
    # L0 below the crouch bound: the hold counter reaches 10 ms on the first tick
    reference = m.update((L_LO, L_LO), DEFAULT_LEG_LENGTH, DT)
    assert m.phase == JUMP_EXTEND
    # ... but the reference of that tick is still the crouch setpoint
    assert reference.reference_leg_length == pytest.approx(
        DEFAULT_LEG_LENGTH + m.cfg.compress_delta
    )
    assert reference.phase == JUMP_EXTEND  # phase reported after the update


def test_compress_needs_the_full_hold_time():
    # hold = 50 ms so a single 10 ms tick is not enough
    m = machine(compress_hold_s=0.05)
    m.request(DEFAULT_LEG_LENGTH)
    for tick in range(4):  # 4 ticks = 40 ms < 50 ms
        m.update((L_LO, L_LO), DEFAULT_LEG_LENGTH, DT)
        assert m.phase == JUMP_COMPRESS, tick
    m.update((L_LO, L_LO), DEFAULT_LEG_LENGTH, DT)  # 50 ms
    assert m.phase == JUMP_EXTEND


def test_hold_counter_resets_when_the_leg_leaves_the_band():
    m = machine(compress_hold_s=0.03)
    m.request(DEFAULT_LEG_LENGTH)
    m.update((L_LO, L_LO), DEFAULT_LEG_LENGTH, DT)  # 10 ms
    m.update((0.070, 0.070), DEFAULT_LEG_LENGTH, DT)  # 20 ms: out of band -> reset
    assert m.phase == JUMP_COMPRESS
    m.update((L_LO, L_LO), DEFAULT_LEG_LENGTH, DT)  # 10 ms again
    assert m.phase == JUMP_COMPRESS
    m.update((L_LO, L_LO), DEFAULT_LEG_LENGTH, DT)  # 20 ms
    m.update((L_LO, L_LO), DEFAULT_LEG_LENGTH, DT)  # 30 ms
    assert m.phase == JUMP_EXTEND


def test_extend_requires_both_legs_above_the_bound():
    m = machine(extend_hold_s=0.02)
    m.request(DEFAULT_LEG_LENGTH)
    advance_until(m, JUMP_EXTEND, L_LO)  # one tick in compress
    assert m.update((L_HI, L_LO), DEFAULT_LEG_LENGTH, DT).reference_leg_length == (
        pytest.approx(DEFAULT_LEG_LENGTH + m.cfg.extend_delta)
    )
    # left leg above, right leg below the bound -> the hold never accumulates
    for _ in range(5):
        m.update((L_HI, L_LO), DEFAULT_LEG_LENGTH, DT)
    assert m.phase == JUMP_EXTEND
    # both legs above the bound -> advances after extend_hold_s
    m.update((L_HI, L_HI), DEFAULT_LEG_LENGTH, DT)
    m.update((L_HI, L_HI), DEFAULT_LEG_LENGTH, DT)
    assert m.phase == JUMP_RECOVER


def test_recover_returns_to_idle_and_starts_the_cooldown():
    m = machine()
    m.request(DEFAULT_LEG_LENGTH)
    advance_until(m, JUMP_RECOVER, L_HI)  # compress tick, then extend hold
    assert m.phase == JUMP_RECOVER
    reference = m.update((L_LO, L_LO), DEFAULT_LEG_LENGTH, DT)
    assert m.phase == JUMP_IDLE
    assert m.cooldown == pytest.approx(m.cfg.cooldown_s)
    assert reference.reference_leg_length == pytest.approx(
        DEFAULT_LEG_LENGTH + m.cfg.recover_delta
    )
    # back to passing the command through on the next tick
    assert m.update((L_LO, L_LO), 0.081, DT) == JumpReference(JUMP_IDLE, 0.081)


# =============================================================================
# timeouts (safety fall-through; the firmware has none)
# =============================================================================


def test_compress_timeout_falls_through_to_extend():
    m = machine()
    m.request(DEFAULT_LEG_LENGTH)
    # far above the crouch bound: feedback never finishes the phase
    reference = run(m, 0.095, m.cfg.compress_timeout_s)
    assert m.phase == JUMP_EXTEND
    assert reference.reference_leg_length == pytest.approx(
        DEFAULT_LEG_LENGTH + m.cfg.compress_delta
    )


def test_extend_timeout_falls_through_to_recover():
    m = machine()
    m.request(DEFAULT_LEG_LENGTH)
    advance_until(m, JUMP_EXTEND, L_LO)
    run(m, L_LO, m.cfg.extend_timeout_s)  # never reaches the upper bound
    assert m.phase == JUMP_RECOVER


def test_recover_timeout_returns_to_idle():
    m = machine()
    m.request(DEFAULT_LEG_LENGTH)
    advance_until(m, JUMP_RECOVER, L_HI)
    run(m, L_HI, m.cfg.recover_timeout_s)  # stays high: recovery never completes
    assert m.phase == JUMP_IDLE
    assert m.cooldown == pytest.approx(m.cfg.cooldown_s)


def test_timeouts_are_a_lower_bound_on_the_phase_duration():
    """A blocked jump must not hang: total time is bounded by the timeouts."""
    m = machine()
    m.request(DEFAULT_LEG_LENGTH)
    total = m.cfg.compress_timeout_s + m.cfg.extend_timeout_s + m.cfg.recover_timeout_s
    ticks = int(round(total / DT)) + 5
    for _ in range(ticks):
        m.update((0.070, 0.070), DEFAULT_LEG_LENGTH, DT)  # between all bounds
    assert m.phase == JUMP_IDLE
    assert m.jumps == 1


# =============================================================================
# cooldown
# =============================================================================


def test_cooldown_blocks_and_then_expires():
    m = machine()
    m.request(DEFAULT_LEG_LENGTH)
    for _ in range(50):  # run the pulse until it returns to idle
        m.update((L_LO, L_LO), DEFAULT_LEG_LENGTH, DT)
        if m.phase == JUMP_IDLE:
            break
    assert m.phase == JUMP_IDLE
    assert m.cooldown > 0.0
    assert m.request(DEFAULT_LEG_LENGTH) is False

    run(m, L_LO, m.cfg.cooldown_s)
    assert m.cooldown == pytest.approx(0.0)
    assert m.request(DEFAULT_LEG_LENGTH) is True
    assert m.jumps == 2


def test_reset_clears_phase_and_cooldown():
    m = machine()
    m.request(DEFAULT_LEG_LENGTH)
    m.update((L_LO, L_LO), DEFAULT_LEG_LENGTH, DT)
    m.reset()
    assert m.phase == JUMP_IDLE
    assert m.cooldown == 0.0
    assert m.jumping is False
    assert m.request(DEFAULT_LEG_LENGTH) is True


# =============================================================================
# two-leg tolerance / input handling
# =============================================================================


def test_a_split_leg_pair_stalls_the_hold_until_the_timeout():
    """One stuck leg must not keep a phase alive forever (``max_leg_gap``)."""
    m = machine()
    m.request(DEFAULT_LEG_LENGTH)
    split = (L_LO, L_LO + m.cfg.max_leg_gap + 0.005)  # > 20 mm apart
    run(m, split, m.cfg.compress_timeout_s)
    assert m.phase == JUMP_EXTEND  # only the timeout advanced it


def test_scalar_leg_length_is_the_mean_of_two_equal_legs():
    a, b = machine(), machine()
    a.request(DEFAULT_LEG_LENGTH)
    b.request(DEFAULT_LEG_LENGTH)
    for _ in range(20):
        ref_a = a.update(0.070, DEFAULT_LEG_LENGTH, DT)
        ref_b = b.update((0.070, 0.070), DEFAULT_LEG_LENGTH, DT)
        assert ref_a == ref_b
        assert a.phase == b.phase


def test_zero_dt_does_not_advance_anything():
    m = machine()
    m.request(DEFAULT_LEG_LENGTH)
    for _ in range(100):
        m.update((L_LO, L_LO), DEFAULT_LEG_LENGTH, 0.0)
    assert m.phase == JUMP_COMPRESS
    assert m.time_in_phase == pytest.approx(0.0)


@pytest.mark.parametrize("dt", [-0.01, float("nan"), float("inf")])
def test_invalid_dt_is_rejected(dt):
    m = machine()
    with pytest.raises(ValueError, match="dt"):
        m.update((0.070, 0.070), DEFAULT_LEG_LENGTH, dt)


@pytest.mark.parametrize("bad", [float("nan"), (0.070, float("inf")), (0.07, 0.07, 0.07)])
def test_invalid_leg_length_is_rejected(bad):
    m = machine()
    with pytest.raises(ValueError, match="leg_length"):
        m.update(bad, DEFAULT_LEG_LENGTH, DT)


def test_request_rejects_a_non_finite_command():
    with pytest.raises(ValueError, match="leg_length_cmd"):
        machine().request(float("nan"))


def test_numpy_array_input_works():
    m = machine()
    m.request(DEFAULT_LEG_LENGTH)
    reference = m.update(np.array([L_LO, L_LO], dtype=np.float32), DEFAULT_LEG_LENGTH, DT)
    assert isinstance(reference, JumpReference)
    assert reference.phase == JUMP_EXTEND
