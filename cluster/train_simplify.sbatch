#!/bin/bash
# Train the direction of the simplified recipe (2026-11-05) for one cell on one Expanse H100, from the rows that cluster/rows_simplify.sbatch
# built in the same folder: a 64-row training smoke first (the job stops if it fails), then the full training (direction/scripts/02_train.sh,
# 644 steps; 45-56 min on a local A100 for the old rows of the same size).
# Output: direction/results/models/direction_<MODEL>-<PROMPT_FMT>-simple/ (vectors.pt, config.json, train_log.jsonl), logs/train_*.log.
# Submit: cd $W && sbatch --export=ALL,MODEL=llama31,PROMPT_FMT=inline cluster/train_simplify.sbatch
#SBATCH --partition=nairr-gpu-shared
#SBATCH --account=ddp477
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --time=01:30:00
#SBATCH --mem=60G
#SBATCH --job-name=train_simplify
#SBATCH --output=/expanse/lustre/scratch/dcheung2/temp_project/belief_robustness_simplify/logs/train_simplify_%j.out
set -eo pipefail
source /expanse/lustre/scratch/dcheung2/temp_project/sep/cluster/sbatch/common.sh
W=/expanse/lustre/scratch/dcheung2/temp_project/belief_robustness_simplify; cd $W; mkdir -p logs
export MODEL=${MODEL:-llama31} PROMPT_FMT=${PROMPT_FMT:-inline} PY=python RUN_NAME=${MODEL}-${PROMPT_FMT}-simple
source env.sh
nvidia-smi --query-gpu=name --format=csv,noheader; echo "commit $(cat COMMIT)"
wc -l $DIRECTION_DIR/data/train/{stance,reading,open}_rows$TAG.jsonl
echo "== training smoke $(date -u +%H:%M:%S)"
$PY -u $DIRECTION_DIR/scripts/train_direction.py --run smoke_simple --limit 64 --epochs 1 --check_every 2 --quick_n 8 > $LOGS/train_smoke_simple.log 2>&1 \
  || { echo "SMOKE_FAILED"; tail -n 30 $LOGS/train_smoke_simple.log; exit 1; }
grep -E "^rows|^marked|^untrained|^saved" $LOGS/train_smoke_simple.log | cut -c1-300
echo "== full training $(date -u +%H:%M:%S)"
bash $DIRECTION_DIR/scripts/02_train.sh || { echo "TRAIN_FAILED"; tail -n 30 $LOGS/train_$DIR_RUN.log; exit 1; }
grep -E "^rows|^marked|^untrained|^saved" $LOGS/train_$DIR_RUN.log | cut -c1-300
tail -n 1 $DIRECTION_DIR/results/models/$DIR_RUN/train_log.jsonl | cut -c1-400
echo "TRAIN_SIMPLIFY_DONE $(date -u +%H:%M:%S)"
