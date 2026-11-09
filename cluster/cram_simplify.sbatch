#!/bin/bash
# CrAM's benchmarks for the direction of the simplified recipe (2026-11-05), one cell on one Expanse H100, after cluster/train_simplify.sbatch
# in the same folder: a 16-question smoke of each method first (the job stops if it fails), then cram/scripts/04_eval_cram.sh.
# CrAM uses the cell's existing head lists (HEADS_TAG, no new head selection). METHODS="no_defence cram direction" (default) reruns the two
# baselines with the one-begin-of-text tokenisation of this branch; METHODS=direction runs the direction only.
# On a local A100 40 GB the released run took about 55 min for all three methods (TriviaQA 40, NQ 15) and 15 min for the direction alone.
# Output: cram/results/raw_simplify/cram_<dataset>_<cond>_<RUN_NAME>_<layout>.json, logs/<RUN_NAME>_cram_*.log.
# Submit: cd $W && sbatch --time=01:30:00 --export=ALL,MODEL=llama31,PROMPT_FMT=inline cluster/cram_simplify.sbatch
#SBATCH --partition=nairr-gpu-shared
#SBATCH --account=ddp477
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --time=01:30:00
#SBATCH --mem=60G
#SBATCH --job-name=cram_simplify
#SBATCH --output=/expanse/lustre/scratch/dcheung2/temp_project/belief_robustness_simplify/logs/cram_simplify_%j.out
set -eo pipefail
source /expanse/lustre/scratch/dcheung2/temp_project/sep/cluster/sbatch/common.sh
W=/expanse/lustre/scratch/dcheung2/temp_project/belief_robustness_simplify; cd $W; mkdir -p logs
# RUN_SUFFIX names the outputs (default -simple); with DIR_VEC set, another direction is benchmarked under its own name
export MODEL=${MODEL:-llama31} PROMPT_FMT=${PROMPT_FMT:-inline} PY=python RUN_NAME=${MODEL}-${PROMPT_FMT}${RUN_SUFFIX:--simple}
source env.sh
export METHODS=${METHODS:-"no_defence cram direction"} HEADS_TAG=${HEADS_TAG:-$MODEL-$PROMPT_FMT} RAW_DIR=$CRAM_DIR/results/raw_simplify
nvidia-smi --query-gpu=name --format=csv,noheader; echo "commit $(cat COMMIT)"; echo "methods: $METHODS; heads: $HEADS_TAG; direction: $DIR_VEC"
ls -la $DIR_VEC
echo "== smoke $(date -u +%H:%M:%S)"
c=""; for m in $METHODS; do c="${c:+$c,}${m}__one_fake"; done
HEADS_FILE=heads_scores_mean_nq_${HEADS_TAG}.json SLOT_FMT=$CRAM_LAYOUT OUT_TAG=_smoke RAW_DIR=$CRAM_DIR/results/raw_simplify_smoke \
  $PY -u $CRAM_DIR/scripts/cram_eval.py --dataset nq --conds $c --limit 16 --bs 8 --max_new 64 > $LOGS/cram_simplify_smoke.log 2>&1 \
  || { echo "SMOKE_FAILED"; tail -n 30 $LOGS/cram_simplify_smoke.log; exit 1; }
grep -E "^nq " $LOGS/cram_simplify_smoke.log | cut -c1-200
echo "== benchmarks $(date -u +%H:%M:%S)"
bash $CRAM_DIR/scripts/04_eval_cram.sh || { echo "CRAM_FAILED"; tail -n 30 $LOGS/${RUN_NAME}_cram_*.log; exit 1; }
for f in $LOGS/${RUN_NAME}_cram_*_${CRAM_LAYOUT}.log; do echo "== $f"; grep -E "^(nq|trivia) " $f | cut -c1-200; done
echo "CRAM_SIMPLIFY_DONE $(date -u +%H:%M:%S)"
