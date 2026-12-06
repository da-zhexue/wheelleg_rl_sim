"""Deterministic actor inference for the trained wheel-leg PPO policy.

The checkpoint written by ``src/ppo`` is an ``rsl_rl`` actor-critic state dict.
Only the actor is needed on the robot::

    actor_state_dict
        obs_normalizer._mean   (1, 42)
        obs_normalizer._std    (1, 42)
        mlp.0.weight (256, 42) / mlp.0.bias (256)
        mlp.2.weight (128, 256) / mlp.2.bias (128)
        mlp.4.weight  (64, 128) / mlp.4.bias  (64)
        mlp.6.weight   (6, 64) / mlp.6.bias   (6)
        distribution.std_param (6,)          # not used at deployment
        critic_state_dict / optimizer_state_dict / iter / infos

Inference is deterministic (the PPO action distribution's mean):

    y = (obs - mean) / std
    y = ELU(W0 y + b0) -> ELU(W2 y + b2) -> ELU(W4 y + b4) -> W6 y + b6
    a = clip(y, -1, 1)                     # ``clip_actions = 1.0``

The layers, activation and clipping are hard-coded because ``rsl_rl`` does not
store the activation in the checkpoint (ELU is its ``ActorCritic`` default and
what this task was trained with).  Nothing here imports mjlab or rsl_rl -- only
``torch`` (lazily, to read the ``.pt`` file) and ``numpy`` for the arithmetic,
so the module works on the upper computer without the training stack.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

__all__ = [
    "OBS_DIM",
    "OBS_DIM_LEGACY",
    "KNOWN_OBS_DIMS",
    "ACTION_DIM",
    "CLIP_ACTIONS",
    "ActorPolicy",
]

OBS_DIM = 42
"""Observation dimension of the *current* deployed layout (see ``wheelleg_ctrl``).

The 39 base dimensions plus ``jump_phase``, ``airborne_left`` and
``airborne_right`` appended at the end (``docs/obs_jump_contract.md`` section 2).

The legacy layout (39 dims, no jump/airborne terms) is still deployable -- the
already-trained ``model_2997.pt`` is a 39-column policy -- so both dimensions are
accepted here and ``wheelleg_ctrl`` selects the matching deployment profile from
``obs_dim``.  Anything else is rejected instead of being run on a misaligned
observation.
"""

OBS_DIM_LEGACY = 39
"""Observation dimension of the legacy layout (the published ``model_2997.pt``):
the same 39 base terms, without ``jump_phase`` / ``airborne_*``."""

KNOWN_OBS_DIMS: tuple[int, ...] = (OBS_DIM_LEGACY, OBS_DIM)
"""Observation dimensions this deployment knows how to run (39 and 42)."""

ACTION_DIM = 6
"""``[hip_L_A, hip_L_E, hip_R_A, hip_R_E, wheel_L, wheel_R]``."""

CLIP_ACTIONS = 1.0
"""``clip_actions`` of the training config: target range of the raw action."""

_STD_FLOOR = 1e-8
"""Guard against a zero normaliser entry (never fires for the trained run)."""


def _elu(x: np.ndarray) -> np.ndarray:
    """Exponential linear unit, ``x if x > 0 else exp(x) - 1``."""
    return np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))


class ActorPolicy:
    """The deterministic part of the trained actor, as a numpy MLP.

    Args:
        weights: dense layer weights, ``(out, in)`` each, input layer first.
        biases: dense layer biases, ``(out,)`` each.
        obs_mean: observation normaliser mean, shape ``(obs_dim,)``.
        obs_std: observation normaliser standard deviation, shape ``(obs_dim,)``.
        clip_actions: symmetric output clip (``1.0`` in training).

    Raises:
        ValueError: if the layer chain, the normaliser or the observation
            dimension does not match a supported deployment layout (39 or 42).
    """

    def __init__(
        self,
        weights: Sequence[np.ndarray],
        biases: Sequence[np.ndarray],
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
        *,
        clip_actions: float = CLIP_ACTIONS,
    ) -> None:
        if len(weights) != len(biases) or not weights:
            raise ValueError("weights and biases must be non-empty and equally long")
        self._weights = [np.ascontiguousarray(w, dtype=np.float32) for w in weights]
        self._biases = [np.ascontiguousarray(b, dtype=np.float32) for b in biases]
        self._mean = np.asarray(obs_mean, dtype=np.float32).reshape(-1)
        self._std = np.ascontiguousarray(
            np.maximum(np.asarray(obs_std, dtype=np.float32).reshape(-1), _STD_FLOOR)
        )
        self._clip = float(clip_actions)

        obs_dim = int(self._weights[0].shape[1])
        if obs_dim != self._mean.size or obs_dim != self._std.size:
            raise ValueError(
                f"normaliser has {self._mean.size}/{self._std.size} entries but the "
                f"first layer expects {obs_dim} observations"
            )
        for i, (w, b) in enumerate(zip(self._weights, self._biases, strict=True)):
            if w.ndim != 2 or b.shape != (w.shape[0],):
                raise ValueError(
                    f"layer {i}: weight {w.shape} and bias {b.shape} do not match"
                )
            if i and w.shape[1] != self._weights[i - 1].shape[0]:
                raise ValueError(
                    f"layer {i}: input {w.shape[1]} != previous output "
                    f"{self._weights[i - 1].shape[0]}"
                )
        if obs_dim not in KNOWN_OBS_DIMS:
            raise ValueError(
                f"checkpoint expects a {obs_dim}-dim observation, but this deployment "
                f"only supports {KNOWN_OBS_DIMS} ({OBS_DIM_LEGACY} = legacy "
                f"model_2997.pt, {OBS_DIM} = current jump/airborne layout) -- retrain "
                f"the policy with the deployed layout, or pad the checkpoint with "
                f"src/ppo/tools/expand_checkpoint.py (the first 39 columns are kept "
                f"as they are)"
            )

    # -- construction --------------------------------------------------------
    @classmethod
    def from_checkpoint(
        cls, path: str | Path, device: str = "cpu"
    ) -> "ActorPolicy":
        """Load the actor from an ``rsl_rl`` checkpoint (``.pt``).

        Args:
            path: checkpoint file.  Use the published run's final iteration
                (``2026-11-28_04-09-18_dm17e/model_2997.pt``, the default in
                :mod:`wheelleg_ctrl`); ``best.pt`` in the same folder is a broken
                export (its hips are saturated at -1 for every observation, see
                ``wheelleg_ctrl.DEFAULT_CHECKPOINT``).
            device: torch device used for the load; the result is numpy anyway.

        Raises:
            FileNotFoundError: if ``path`` does not exist.
            ValueError: if the checkpoint has no actor MLP / wrong obs dim.
        """
        file = Path(path)
        if not file.is_file():
            raise FileNotFoundError(
                f"policy checkpoint not found: {file} (set checkpoint= or train first)"
            )
        import torch  # local import: only needed to read the .pt container

        checkpoint = torch.load(
            str(file), map_location=device, weights_only=False
        )
        if isinstance(checkpoint, dict) and "actor_state_dict" in checkpoint:
            state = checkpoint["actor_state_dict"]
        elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict):
            state = checkpoint  # a bare state dict
        else:
            raise ValueError(f"{file}: unsupported checkpoint type {type(checkpoint)}")
        return cls.from_state_dict(state)

    @classmethod
    def from_state_dict(cls, state: dict) -> "ActorPolicy":
        """Build the policy from an ``actor_state_dict``-style mapping."""
        weights, biases = [], []
        for index in cls._layer_indices(state):
            weights.append(cls._to_numpy(state[f"mlp.{index}.weight"]))
            biases.append(cls._to_numpy(state[f"mlp.{index}.bias"]))
        mean = cls._to_numpy(state["obs_normalizer._mean"])
        std = cls._to_numpy(state["obs_normalizer._std"])
        return cls(weights, biases, mean, std)

    @staticmethod
    def _layer_indices(state: dict) -> list[int]:
        """Sorted indices of the ``mlp.{i}.weight`` keys (0, 2, 4, 6)."""
        indices = []
        for key in state:
            if key.startswith("mlp.") and key.endswith(".weight"):
                middle = key[len("mlp."):-len(".weight")]
                if middle.isdigit():
                    indices.append(int(middle))
        if not indices:
            raise ValueError(
                "no 'mlp.<i>.weight' layers in the checkpoint -- not an rsl_rl "
                "actor state dict?"
            )
        indices.sort()
        if indices != list(range(indices[0], indices[0] + 2 * len(indices), 2)):
            raise ValueError(f"unexpected actor layer indices: {indices}")
        return indices

    @staticmethod
    def _to_numpy(value) -> np.ndarray:
        """``torch.Tensor``/ndarray -> float32 numpy array."""
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=np.float32)

    # -- properties ----------------------------------------------------------
    @property
    def obs_dim(self) -> int:
        """Number of observations the policy consumes (39 legacy or 42 current)."""
        return int(self._weights[0].shape[1])

    @property
    def action_dim(self) -> int:
        """Number of raw actions it produces (6)."""
        return int(self._weights[-1].shape[0])

    @property
    def clip_actions(self) -> float:
        """Symmetric action clip applied to the output."""
        return self._clip

    # -- inference -----------------------------------------------------------
    def __call__(self, obs) -> np.ndarray:
        """Deterministic forward pass.

        Args:
            obs: observation vector, ``(obs_dim,)`` or ``(1, obs_dim)``.

        Returns:
            ``(6,)`` float32 action, clipped to ``[-clip_actions, clip_actions]``.

        Raises:
            ValueError: on a wrong observation length or a non-finite value.
        """
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        if x.size != self.obs_dim:
            raise ValueError(f"expected {self.obs_dim} observations, got {x.size}")
        if not np.all(np.isfinite(x)):
            bad = np.flatnonzero(~np.isfinite(x))
            raise ValueError(
                f"non-finite observation at indices {bad.tolist()}: refusing to "
                f"run the policy on an invalid state"
            )
        y = (x - self._mean) / self._std
        last = len(self._weights) - 1
        for i, (weight, bias) in enumerate(zip(self._weights, self._biases, strict=True)):
            y = weight @ y + bias
            if i != last:
                y = _elu(y)
        return np.clip(y, -self._clip, self._clip).astype(np.float32)

    def __repr__(self) -> str:
        sizes = [self.obs_dim] + [w.shape[0] for w in self._weights]
        return f"ActorPolicy(layers={sizes}, clip={self._clip:g})"
