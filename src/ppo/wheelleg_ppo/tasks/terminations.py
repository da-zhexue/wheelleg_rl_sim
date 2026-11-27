"""Termination terms for the wheel-leg task."""

from __future__ import annotations

import math

import torch

from mjlab.envs import mdp

from .state import attitude


def fallen(
    env,
    limit_pitch: float = math.radians(60.0),
    limit_roll: float = math.radians(60.0),
) -> torch.Tensor:
  """Terminate when the body has tipped over in pitch or roll."""
  att = attitude(env)
  return (torch.abs(att["pitch"]) > limit_pitch) | (torch.abs(att["roll"]) > limit_roll)


def low_base(env, minimum_height: float = 0.03) -> torch.Tensor:
  """Terminate when the base is (nearly) on the ground."""
  return mdp.root_height_below_minimum(env, minimum_height)


def nan(env) -> torch.Tensor:
  return mdp.nan_detection(env)
