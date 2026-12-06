#!/usr/bin/env bash
# 轮腿机器人 PPO 训练（mjlab + rsl_rl + MuJoCo-Warp，单卡 RTX 4090）
#
# 用法（在 mjlab_ws 的 uv workspace 里）：
#   ./wheelleg_rlsim/src/ppo/train_ppo.sh                # 默认 4096 env、1500 iter
#   NUM_ENVS=8192 ITERS=2000 ./wheelleg_rlsim/src/ppo/train_ppo.sh
#   RUN_NAME=dbg NUM_ENVS=16 ITERS=2 ./wheelleg_rlsim/src/ppo/train_ppo.sh   # 冒烟
#
# 日志：<repo>/src/ppo/logs/wheelleg_ppo/<时间戳>_<RUN_NAME>/
#   - 训练曲线：tensorboard --logdir <repo>/src/ppo/logs
#   - checkpoint：model_<iter>.pt，最后一个是 model_<ITERS-1>.pt
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"     # .../wheelleg_rlsim/src/ppo
WS="$(cd "$HERE/../../.." && pwd)"                        # .../mjlab_ws（uv workspace 根）
REPO="$(cd "$HERE/../.." && pwd)"                         # .../wheelleg_rlsim

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"  # mjlab 靠它决定用 GPU，缺省会退回 CPU
export MUJOCO_GL="${MUJOCO_GL:-egl}"

TASK="${TASK:-Mjlab-WheelLeg}"
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-3000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-50}"
RUN_NAME="${RUN_NAME:-$(date +%m%d_%H%M)}"
LOG_ROOT="${LOG_ROOT:-$HERE/logs}"
NUM_STEPS="${NUM_STEPS:-24}"

cd "$WS"

echo "[train] workspace : $WS"
echo "[train] repo      : $REPO"
echo "[train] task      : $TASK"
echo "[train] envs      : $NUM_ENVS"
echo "[train] iterations: $ITERS (save every $SAVE_INTERVAL)"
echo "[train] logs      : $LOG_ROOT/wheelleg_ppo/*_$RUN_NAME"
echo "[train] cuda      : $CUDA_VISIBLE_DEVICES  ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1))"

uv run python -m mjlab.scripts.train "$TASK" \
  --log-root "$LOG_ROOT" \
  --agent.experiment-name "${EXP:-wheelleg_ppo}" \
  --agent.run-name "$RUN_NAME" \
  --agent.max-iterations "$ITERS" \
  --agent.num-steps-per-env "$NUM_STEPS" \
  --agent.save-interval "$SAVE_INTERVAL" \
  --agent.logger tensorboard \
  --env.scene.num-envs "$NUM_ENVS" \
  "$@"
