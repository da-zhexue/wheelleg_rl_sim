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


def chassis_contact(
    env, sensor_name: str = "body_ground_contact", min_force: float = 2.0
) -> torch.Tensor:
  """Terminate when the chassis (base_link) touches the terrain.

  Without this the policy learns to "sit" on the ground: a leaned, low posture
  still collects the alive / leg-length rewards and never trips the angle limit.
  """
  sensor = env.scene[sensor_name]
  force = sensor.data.force
  if force is None:
    raise RuntimeError(f"{sensor_name} must provide `force`")
  net = torch.linalg.vector_norm(force.float(), dim=-1).sum(dim=-1)
  return net > min_force


def nan(env) -> torch.Tensor:
  return mdp.nan_detection(env)
