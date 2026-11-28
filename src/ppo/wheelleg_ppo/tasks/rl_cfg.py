"""PPO (rsl_rl) configuration for the wheel-leg task.

Mirrors the tuning of the reference Go2/mjlab project: small MLP, adaptive KL
learning rate, GAE, clip 0.2 — sized down for a 6-DoF robot and 24-step
rollouts.  This machine has no GPU, so the numbers are only a starting point:
run ``train`` on the GPU machine.
"""

from __future__ import annotations

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def wheelleg_ppo_runner_cfg(
    experiment_name: str = "wheelleg_ppo", max_iterations: int = 3000
) -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
      actor=RslRlModelCfg(
          hidden_dims=(256, 128, 64),
          activation="elu",
          obs_normalization=True,
          distribution_cfg={
              "class_name": "GaussianDistribution",
              # Gentler initial exploration: with the real (17 N*m) joint motors a
              # 0.5 std action throws the robot over within a few steps.
              "init_std": 0.3,
              "std_type": "scalar",
          },
      ),
      critic=RslRlModelCfg(
          hidden_dims=(256, 128, 64),
          activation="elu",
          obs_normalization=True,
      ),
      algorithm=RslRlPpoAlgorithmCfg(
          value_loss_coef=0.5,
          use_clipped_value_loss=True,
          clip_param=0.2,
          entropy_coef=0.005,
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
      save_interval=100,
      num_steps_per_env=24,
      max_iterations=max_iterations,
      clip_actions=1.0,
  )
