#!/bin/bash
#SBATCH --account=shenlong --partition=shenlong2 --gres=gpu:1 --cpus-per-task=4 --mem=64G --time=10:00:00
#SBATCH --output=/scratch/ma169/belief_robustness/ablation3/logs/%x_%j.log
# One arm of the loss-weight grid: stance weight 1, reading W_READ, open W_OPEN; the released recipe otherwise (seed 0, 644 updates).
# Usage: sbatch -J a3_r3_o3 --export=ALL,W_READ=3,W_OPEN=3 ablation3/slurm/train_arm.sbatch [extra trainer args]
set -euo pipefail
source /scratch/ma169/belief_robustness/ablation3/env.sh; cd $BR
RUN=${RUN:-a3_r${W_READ}_o${W_OPEN}_s0}
echo "host $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader) commit $(git rev-parse --short HEAD) run $RUN"
$PY -u scripts/direction_stage.py direction/scripts/train_direction.py --run "$RUN" --seed 0 --bs 1 --accum 16 --epochs 2 --lr 5e-4 \
  --max_len 1400 --w_read "$W_READ" --w_open "$W_OPEN" --quick_n 40 --check_every 100 --save_every 1 --keep_read_rows "$@"
