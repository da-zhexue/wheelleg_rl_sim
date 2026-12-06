#!/usr/bin/env bash
# 轮腿机器人 PPO 训练（复杂地形 / 极限动作任务 Mjlab-WheelLeg-Parkour）
#
# 用法（在 mjlab_ws 的 uv workspace 里）：
#   ./wheelleg_rlsim/src/ppo/train_parkour.sh                          # 4096 env、8000 iter
#   NUM_ENVS=8192 ./wheelleg_rlsim/src/ppo/train_parkour.sh
#   RUN_NAME=dbg NUM_ENVS=16 ITERS=2 ./wheelleg_rlsim/src/ppo/train_parkour.sh   # 冒烟
#
# 从平地 checkpoint 微调（先把 39 维 obs 扩到 163 维，见 tools/expand_checkpoint.py）：
#   ./wheelleg_rlsim/src/ppo/train_parkour.sh \
#     --agent.resume --agent.load-run <run_dir> --agent.load-checkpoint <model.pt>
#
# 日志：<repo>/src/ppo/logs/wheelleg_parkour/<时间戳>_<RUN_NAME>/
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(cd "$HERE/../../.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

TASK="${TASK:-Mjlab-WheelLeg-Parkour}"
EXP="${EXP:-wheelleg_parkour}"
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-8000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-50}"
RUN_NAME="${RUN_NAME:-$(date +%m%d_%H%M)}"
LOG_ROOT="${LOG_ROOT:-$HERE/logs}"
NUM_STEPS="${NUM_STEPS:-32}"

cd "$WS"

echo "[train] workspace : $WS"
echo "[train] task      : $TASK"
echo "[train] envs      : $NUM_ENVS"
echo "[train] iterations: $ITERS (save every $SAVE_INTERVAL)"
echo "[train] logs      : $LOG_ROOT/$EXP/*_$RUN_NAME"
echo "[train] cuda      : $CUDA_VISIBLE_DEVICES  ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1))"

uv run python -m mjlab.scripts.train "$TASK" \
  --log-root "$LOG_ROOT" \
  --agent.experiment-name "$EXP" \
  --agent.run-name "$RUN_NAME" \
  --agent.max-iterations "$ITERS" \
  --agent.num-steps-per-env "$NUM_STEPS" \
  --agent.save-interval "$SAVE_INTERVAL" \
  --agent.logger tensorboard \
  --env.scene.num-envs "$NUM_ENVS" \
  "$@"
