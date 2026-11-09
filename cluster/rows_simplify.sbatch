#!/bin/bash
# Training rows of the simplified recipe (2026-11-05) for one cell on one Expanse H100: a small smoke build of every row kind first
# (direction/scripts/smoke_rows.sh, a few minutes; the job stops if it fails), then the full build (direction/scripts/01_build_rows.sh).
# Run from belief_robustness_simplify, a plain export of branch simplify-data from the bare repository (git archive; the commit is in COMMIT).
# Submit: cd $W && sbatch [--export=ALL,MODEL=llama31,PROMPT_FMT=inline,SMOKE_ONLY=1 --time=00:30:00 | ...,SKIP_SMOKE=1 --time=<sized>] cluster/rows_simplify.sbatch
#SBATCH --partition=nairr-gpu-shared
#SBATCH --account=ddp477
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --time=02:00:00
#SBATCH --mem=60G
#SBATCH --job-name=rows_simplify
#SBATCH --output=/expanse/lustre/scratch/dcheung2/temp_project/belief_robustness_simplify/logs/rows_simplify_%j.out
set -eo pipefail
source /expanse/lustre/scratch/dcheung2/temp_project/sep/cluster/sbatch/common.sh
W=/expanse/lustre/scratch/dcheung2/temp_project/belief_robustness_simplify; cd $W; mkdir -p logs direction/data/train
export MODEL=${MODEL:-llama31} PROMPT_FMT=${PROMPT_FMT:-inline} PY=python RUN_NAME=${MODEL}-${PROMPT_FMT}-simple
nvidia-smi --query-gpu=name --format=csv,noheader; echo "commit $(cat COMMIT)"
# SMOKE_ONLY=1: stop after the smoke (to size the full job from its timings); SKIP_SMOKE=1: go straight to the full build
if [ -z "$SKIP_SMOKE" ]; then
  echo "== smoke $(date -u +%H:%M:%S)"
  bash direction/scripts/smoke_rows.sh || { echo "SMOKE_FAILED"; tail -n 20 logs/smoke_*.log; exit 1; }
  wc -l direction/data/train/*_smoke*.jsonl
  for f in logs/smoke_*.log; do echo "finished $(date -u -r $f +%H:%M:%S) $f"; done
  [ -n "$SMOKE_ONLY" ] && { echo "SMOKE_ONLY_DONE $(date -u +%H:%M:%S)"; exit 0; }
fi
echo "== full build $(date -u +%H:%M)"
bash direction/scripts/01_build_rows.sh || { echo "ROWS_FAILED"; tail -n 20 logs/${RUN_NAME}_build_*.log; exit 1; }
wc -l direction/data/train/stance_rows*.jsonl direction/data/train/reading_rows*.jsonl direction/data/train/open_rows*.jsonl
for f in logs/${RUN_NAME}_build_*.log; do echo "== $f finished $(date -u -r $f +%H:%M:%S)"; grep -v "^  \|Loading\|generation flags\|^[0-9]*/" $f | tail -n 6 | cut -c1-400; done
echo "ROWS_SIMPLIFY_DONE $(date -u +%H:%M)"
