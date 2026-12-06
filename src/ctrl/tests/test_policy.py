"""Policy tests against the real checkpoint and against synthetic ones.

Two observation layouts are deployable, and the loader must accept both:

* ``current`` -- 42 dims (39 base terms + ``jump_phase`` + the two airborne
  flags), built by the synthetic-state-dict tests;
* ``legacy``  -- 39 dims, the layout of the checkpoint that already runs on the
  robot (``model_2997.pt``); ``profile_for_obs_dim`` maps one to the other.

Anything else is refused (:func:`ActorPolicy` will not run on a misaligned
observation).

The most important test here is
:func:`test_hips_are_not_saturated_at_the_nominal_stance`: the published folder
also contains a ``best.pt`` export whose hips are stuck at -1 for every
observation, so a policy that saturates while standing still is a checkpoint
problem, not a control problem.
"""

from __future__ import annotations

import numpy as np
import pytest

from ctrl.policy import (
    ACTION_DIM,
    KNOWN_OBS_DIMS,
    OBS_DIM,
    OBS_DIM_LEGACY,
    ActorPolicy,
)
from ctrl.protocol import RobotState
from ctrl.wheelleg_ctrl import (
    PROFILE_CURRENT,
    PROFILE_LEGACY,
    Command,
    build_observation,
    profile_for_obs_dim,
)

torch = pytest.importorskip("torch", reason="torch is needed to read .pt files")


# =============================================================================
# Helpers
# =============================================================================


def nominal_obs(
    vx: float = 0.0, wz: float = 0.0, profile=PROFILE_CURRENT
) -> np.ndarray:
    """Observation of the robot standing still, in ``profile``'s own layout."""
    return build_observation(
        RobotState(), np.zeros(ACTION_DIM, dtype=np.float32),
        Command(vx=vx, wz=wz, leg_length=profile.default_leg_length),
        profile=profile,
    )


def synthetic_state_dict(obs_dim: int = OBS_DIM, action_dim: int = ACTION_DIM,
                         seed: int = 0) -> dict:
    """A tiny deterministic actor state dict in the rsl_rl naming scheme."""
    rng = np.random.default_rng(seed)
    return {
        "obs_normalizer._mean": torch.zeros(1, obs_dim),
        "obs_normalizer._var": torch.ones(1, obs_dim),
        "obs_normalizer._std": torch.ones(1, obs_dim),
        "distribution.std_param": torch.zeros(action_dim),
        "mlp.0.weight": torch.as_tensor(rng.normal(size=(16, obs_dim)) * 0.1,
                                        dtype=torch.float32),
        "mlp.0.bias": torch.zeros(16),
        "mlp.2.weight": torch.as_tensor(rng.normal(size=(action_dim, 16)) * 0.1,
                                        dtype=torch.float32),
        "mlp.2.bias": torch.zeros(action_dim),
    }


def forward_torch(state: dict, obs: np.ndarray) -> np.ndarray:
    """Reference forward pass with torch tensors (independent code path)."""
    x = torch.as_tensor(np.asarray(obs, np.float32).reshape(1, -1))
    mean = state["obs_normalizer._mean"].to(torch.float32)
    std = state["obs_normalizer._std"].to(torch.float32)
    y = (x - mean) / std
    indices = sorted(
        int(key.split(".")[1])
        for key in state
        if key.startswith("mlp.") and key.endswith(".weight")
    )
    for n, index in enumerate(indices):
        y = y @ state[f"mlp.{index}.weight"].to(torch.float32).T
        y = y + state[f"mlp.{index}.bias"].to(torch.float32)
        if n != len(indices) - 1:
            y = torch.nn.functional.elu(y)
    return torch.clamp(y, -1.0, 1.0).numpy().reshape(-1)


# =============================================================================
# Synthetic checkpoints (always run)
# =============================================================================


def test_synthetic_policy_round_trips():
    state = synthetic_state_dict()
    policy = ActorPolicy.from_state_dict(state)
    assert policy.obs_dim == OBS_DIM
    assert policy.action_dim == ACTION_DIM
    assert policy.clip_actions == 1.0
    obs = nominal_obs()
    got = policy(obs)
    np.testing.assert_allclose(got, forward_torch(state, obs), atol=1e-6)


def test_synthetic_policy_accepts_batched_input():
    policy = ActorPolicy.from_state_dict(synthetic_state_dict())
    obs = nominal_obs()
    np.testing.assert_allclose(policy(obs), policy(obs.reshape(1, -1)))


def test_current_layout_is_42_dims():
    """The current profile's observation must have one entry per layout row."""
    state = synthetic_state_dict()
    policy = ActorPolicy.from_state_dict(state)
    assert policy.obs_dim == OBS_DIM == 42
    assert "layers=[42, 16, 6]" in repr(policy)
    assert nominal_obs().shape == (OBS_DIM,)
    assert nominal_obs(profile=PROFILE_CURRENT).shape == (42,)
    assert nominal_obs(profile=PROFILE_LEGACY).shape == (OBS_DIM_LEGACY,)


def test_synthetic_42_dim_checkpoint_selects_the_current_profile(tmp_path):
    """A retrained 42-column checkpoint is accepted and maps to ``current``."""
    policy = ActorPolicy.from_state_dict(synthetic_state_dict(obs_dim=42))
    assert policy.obs_dim == 42
    assert profile_for_obs_dim(policy.obs_dim) is PROFILE_CURRENT

    # ... and the same through a real .pt file, which is how it is deployed
    path = tmp_path / "fake42.pt"
    torch.save({"actor_state_dict": synthetic_state_dict(obs_dim=42)}, path)
    loaded = ActorPolicy.from_checkpoint(path)
    assert loaded.obs_dim == 42
    assert profile_for_obs_dim(loaded.obs_dim).name == "current"


def test_unknown_obs_dim_mentions_both_layouts():
    """Neither 39 nor 42: say what is supported, do not guess."""
    state = synthetic_state_dict(obs_dim=35)
    with pytest.raises(ValueError) as info:
        ActorPolicy.from_state_dict(state)
    message = str(info.value)
    assert str(OBS_DIM_LEGACY) in message and str(OBS_DIM) in message
    assert "expand_checkpoint" in message
    assert set(KNOWN_OBS_DIMS) == {39, 42}


def test_wrong_obs_dim_checkpoint_file_is_rejected(tmp_path):
    path = tmp_path / "broken.pt"
    torch.save({"actor_state_dict": synthetic_state_dict(obs_dim=35)}, path)
    with pytest.raises(ValueError, match="42"):
        ActorPolicy.from_checkpoint(path)


def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ActorPolicy.from_checkpoint(tmp_path / "nope.pt")


def test_bare_state_dict_checkpoint_file_is_accepted(tmp_path):
    path = tmp_path / "bare.pt"
    torch.save(synthetic_state_dict(), path)
    policy = ActorPolicy.from_checkpoint(path)
    assert policy.obs_dim == OBS_DIM


def test_policy_rejects_wrong_length_and_non_finite_obs():
    policy = ActorPolicy.from_state_dict(synthetic_state_dict())
    with pytest.raises(ValueError, match="observations"):
        policy(np.zeros(OBS_DIM - 1, np.float32))
    bad = nominal_obs()
    bad[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        policy(bad)


def test_normaliser_is_applied():
    """A policy with zero weights still shifts the output through the normaliser."""
    state = synthetic_state_dict()
    state["obs_normalizer._mean"] = torch.full((1, OBS_DIM), 1.0)
    state["obs_normalizer._std"] = torch.full((1, OBS_DIM), 2.0)
    policy = ActorPolicy.from_state_dict(state)
    np.testing.assert_allclose(policy(nominal_obs()), forward_torch(state, nominal_obs()),
                               atol=1e-6)


def test_layers_must_chain():
    state = synthetic_state_dict()
    state["mlp.2.weight"] = torch.zeros(ACTION_DIM, 99)
    with pytest.raises(ValueError, match="do not match|input"):
        ActorPolicy.from_state_dict(state)


def test_state_dict_without_mlp_is_rejected():
    with pytest.raises(ValueError, match="mlp"):
        ActorPolicy.from_state_dict({"obs_normalizer._mean": torch.zeros(1, OBS_DIM)})


# =============================================================================
# The published checkpoint
# =============================================================================


@pytest.fixture(scope="module")
def policy(checkpoint) -> ActorPolicy:
    """The published checkpoint; it is the legacy 39-column layout."""
    return ActorPolicy.from_checkpoint(checkpoint)


def obs_for(policy: ActorPolicy, vx: float = 0.0, wz: float = 0.0) -> np.ndarray:
    """A nominal observation in the *policy's own* layout."""
    profile = profile_for_obs_dim(policy.obs_dim)
    return nominal_obs(vx, wz, profile=profile)


def test_published_checkpoint_is_the_legacy_layout(policy):
    """``model_2997.pt`` still loads: 39 dims, and it must not be refused."""
    assert policy.obs_dim == OBS_DIM_LEGACY == 39
    assert policy.action_dim == ACTION_DIM == 6
    assert "layers=[39, 256, 128, 64, 6]" in repr(policy)
    assert profile_for_obs_dim(policy.obs_dim) is PROFILE_LEGACY
    assert obs_for(policy).shape == (OBS_DIM_LEGACY,)


def test_output_is_deterministic(policy):
    obs = obs_for(policy)
    first = policy(obs)
    for _ in range(3):
        np.testing.assert_array_equal(policy(obs), first)


def test_output_shape_dtype_and_range(policy):
    rng = np.random.default_rng(3)
    for _ in range(8):
        obs = rng.normal(scale=1.5, size=policy.obs_dim).astype(np.float32)
        action = policy(obs)
        assert action.shape == (ACTION_DIM,)
        assert action.dtype == np.float32
        assert np.all(np.isfinite(action))
        assert np.all(np.abs(action) <= 1.0)


def test_hips_are_not_saturated_at_the_nominal_stance(policy):
    """Regression for the broken ``best.pt`` export (all four hips at -1)."""
    action = policy(obs_for(policy))
    assert np.all(np.abs(action[:4]) < 0.99), (
        f"hips saturate while standing still ({np.round(action[:4], 3).tolist()}): "
        f"the checkpoint looks like the broken best.pt export"
    )
    # ... and the whole action is a plausible standing command
    assert np.all(np.abs(action) < 1.0)


def test_wheel_torque_responds_to_the_velocity_command(policy):
    """Driving forward and backward must not produce the same wheel torque."""
    forward = policy(obs_for(policy, vx=0.3))
    backward = policy(obs_for(policy, vx=-0.3))
    assert np.sign(forward[4]) != np.sign(backward[4])
    assert abs(forward[4] - backward[4]) > 0.02


def test_matches_the_torch_reference(policy, checkpoint):
    """The numpy forward pass equals a torch forward pass of the same actor."""
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)[
        "actor_state_dict"
    ]
    obs = obs_for(policy, vx=0.25, wz=-0.3)
    np.testing.assert_allclose(policy(obs), forward_torch(state, obs), atol=1e-6)


def test_actor_state_is_a_clipped_mean(policy, checkpoint):
    """|action| < 1 for a smooth input means no clipping is masking a huge value."""
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)[
        "actor_state_dict"
    ]
    obs = obs_for(policy)
    reference = forward_torch(state, obs)
    np.testing.assert_allclose(policy(obs), reference, atol=1e-6)
    assert np.all(np.abs(reference) < 1.0)
