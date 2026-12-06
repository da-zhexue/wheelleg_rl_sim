#!/usr/bin/env bash
# 评估训练好的轮腿 PPO 策略（无界面）：站立 / 前进 / 后退 / 转向 / 边走边转，
# 另外可选渲染一段演示视频。
#
#   ./eval_ppo.sh                                   # 用该 run 里最新的 checkpoint
#   ./eval_ppo.sh /path/to/model_1500.pt            # 指定 checkpoint
#   VIDEO=1 ./eval_ppo.sh                           # 额外渲染 videos/wheelleg-step-0.mp4
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(cd "$HERE/../../.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

CKPT="${1:-}"
if [ -z "$CKPT" ]; then
  CKPT="$(ls -t "$HERE"/logs/wheelleg_*/*/*.pt 2>/dev/null | head -1)"
fi
if [ -z "$CKPT" ] || [ ! -f "$CKPT" ]; then
  echo "checkpoint not found: $CKPT" >&2
  exit 1
fi

cd "$WS"
echo "checkpoint: $CKPT"

run() {
  echo "--- $* ---"
  uv run python -m wheelleg_ppo.scripts.evaluate --checkpoint "$CKPT" --num-envs 4 "$@" 2>&1 \
    | grep -E "RMS|mean \||terminations|episode length" || true
}

# TASK=legacy  -> 旧 checkpoint 的配置（0.0584 m 站姿、+-5 mm 指令）
# TASK=parkour -> 复杂地形任务（自动切换到 Mjlab-WheelLeg-Parkour 的 play 配置）
TASK="${TASK:-flat}"
TASK_FLAG=""
[ "$TASK" = "parkour" ] && TASK_FLAG="--parkour"

run --steps 3000 --vx 0.0 --wz 0.0 $TASK_FLAG
run --steps 2000 --vx 0.30 --wz 0.0 $TASK_FLAG
run --steps 2000 --vx -0.25 --wz 0.0 $TASK_FLAG
run --steps 2000 --vx 0.0 --wz 0.5 $TASK_FLAG
run --steps 2000 --vx 0.25 --wz 0.3 $TASK_FLAG

if [ "$TASK" = "parkour" ]; then
  # 复杂地形：更高的速度指令 + 三个腿长，检查坡/沟/落地
  run --steps 3000 --vx 0.60 --wz 0.0 --leg-length 0.070
  run --steps 3000 --vx 0.60 --wz 0.0 --leg-length 0.085
  run --steps 3000 --vx 0.60 --wz 0.0 --leg-length 0.060
fi

if [ "${VIDEO:-0}" = "1" ]; then
  echo "--- rendering demo video ---"
  uv run python -m wheelleg_ppo.scripts.render_video --checkpoint "$CKPT" --steps 900 \
    --distance 0.6 --elevation -25 --azimuth 135
fi
