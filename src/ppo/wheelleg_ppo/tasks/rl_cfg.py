"""PPO (rsl_rl) configuration for the wheel-leg task.

Mirrors the tuning of the reference Go2/mjlab project: small MLP, adaptive KL
learning rate, GAE, clip 0.2 — sized down for a 6-DoF robot.  This machine has
no GPU, so the numbers are only a starting point: run ``train`` on the GPU
machine.

Two presets:

* ``wheelleg_ppo_runner_cfg`` — flat-ground task (``Mjlab-WheelLeg``);
* ``wheelleg_parkour_ppo_runner_cfg`` — complex-terrain task
  (``Mjlab-WheelLeg-Parkour``): more iterations, shorter save interval, slightly
  larger rollouts and exploration because the terrain curriculum needs tens of
  thousands of control steps per level.
"""

from __future__ import annotations

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def _runner_cfg(
    *,
    experiment_name: str,
    max_iterations: int,
    num_steps_per_env: int,
    save_interval: int,
    init_std: float,
    entropy_coef: float,
    hidden_dims: tuple[int, ...],
) -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
      actor=RslRlModelCfg(
          hidden_dims=hidden_dims,
          activation="elu",
          obs_normalization=True,
          distribution_cfg={
              "class_name": "GaussianDistribution",
              # Gentler initial exploration: with the real (17 N*m) joint motors a
              # 0.5 std action throws the robot over within a few steps.
              "init_std": init_std,
              "std_type": "scalar",
          },
      ),
      critic=RslRlModelCfg(
          hidden_dims=hidden_dims,
          activation="elu",
          obs_normalization=True,
      ),
      algorithm=RslRlPpoAlgorithmCfg(
          value_loss_coef=0.5,
          use_clipped_value_loss=True,
          clip_param=0.2,
          entropy_coef=entropy_coef,
          num_learning_epochs=5,
          num_mini_batches=4,
          learning_rate=1.0e-3,
          schedule="adaptive",
          gamma=0.99,
          lam=0.95,
          desired_kl=0.01,
          max_grad_norm=1.0,
      ),
      experiment_name=experiment_name,
      logger="tensorboard",
      save_interval=save_interval,
      num_steps_per_env=num_steps_per_env,
      max_iterations=max_iterations,
      clip_actions=1.0,
  )


def wheelleg_ppo_runner_cfg(
    experiment_name: str = "wheelleg_ppo", max_iterations: int = 3000
) -> RslRlOnPolicyRunnerCfg:
  """Runner config of the flat-ground task (unchanged topology / hyper-params)."""
  return _runner_cfg(
      experiment_name=experiment_name,
      max_iterations=max_iterations,
      num_steps_per_env=24,
      save_interval=100,
      init_std=0.3,
      entropy_coef=0.005,
      hidden_dims=(256, 128, 64),
  )


def wheelleg_parkour_ppo_runner_cfg(
    experiment_name: str = "wheelleg_parkour", max_iterations: int = 8000
) -> RslRlOnPolicyRunnerCfg:
  """Runner config of the complex-terrain task.

  The observation is 42-dimensional, exactly the flat task's (39 proprioceptive
  terms + jump phase + two airborne flags), so a flat-task policy transfers
  directly; ``tools/expand_checkpoint.py`` zero-pads a legacy 39-dim checkpoint
  into the 42-dim layout for fine-tuning.
  """
  return _runner_cfg(
      experiment_name=experiment_name,
      max_iterations=max_iterations,
      num_steps_per_env=32,
      save_interval=50,
      init_std=0.35,
      entropy_coef=0.008,
      hidden_dims=(256, 128, 64),
  )
