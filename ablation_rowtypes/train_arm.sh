#!/usr/bin/env bash
# One arm of the row-type ablation: the released recipe (seed 0, 644 updates) with the given loss weights.
# A weight of 0 keeps that term's rows in the schedule (--keep_zero_rows: matched updates and row order).
# Usage: bash ablation_rowtypes/train_arm.sh <run name> <w_stance> <w_read> <w_open> [extra trainer args]
#   full arm:  bash ablation_rowtypes/train_arm.sh rt_no_read_s0 1 0 3
#   smoke:     bash ablation_rowtypes/train_arm.sh rt_smoke_no_read 1 0 3 --limit 32 --epochs 1 --check_every 2 --quick_n 8
#   resume:    bash ablation_rowtypes/train_arm.sh rt_no_read_s0 1 0 3 --resume direction/results/models/rt_no_read_s0/resume.pt
# Log: ablation_rowtypes/logs/<run name>.log (ends with the peak GPU memory PyTorch allocated).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; cd "$BR"
RUN=$1; WS=$2; WR=$3; WO=$4; shift 4
mkdir -p ablation_rowtypes/logs; LOG=ablation_rowtypes/logs/$RUN.log
[[ " $* " == *" --resume "* ]] && exec >>"$LOG" 2>&1 || exec >"$LOG" 2>&1
echo "host $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader) commit $(git rev-parse --short HEAD) run $RUN weights $WS:$WR:$WO start $(date -Is)"
$PY -u ablation_rowtypes/run_with_peak_mem.py "${TRAINER:-direction/scripts/train_direction.py}" --run "$RUN" --seed 0 --bs 1 --accum 16 --epochs 2 --lr 5e-4 \
  --max_len 1400 ${WS:+--w_stance "$WS"} --w_read "$WR" --w_open "$WO" ${KEEP_FLAG---keep_zero_rows} --quick_n 40 --check_every 100 --save_every 1 "$@"
echo "end $(date -Is)"
