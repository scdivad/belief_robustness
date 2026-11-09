#!/bin/bash
# One row-swap ablation of the simplified recipe on one Expanse H100: train a direction on a mix of new and released row files, then
# run CrAM's benchmarks for it (direction only). Which rows: STANCE_FILE / READ_FILE / OPEN_FILE (names under direction/data/train; the
# released reading and open-question rows are staged there as *_released_l31i_inline.jsonl, the open rows relabelled kind "open").
# RUN_SUFFIX names the run: direction_<MODEL>-<PROMPT_FMT><RUN_SUFFIX>, benchmark files cram_*_<MODEL>-<PROMPT_FMT><RUN_SUFFIX>_<layout>.json.
# Measured on this branch: training 25 min, benchmark 7 min on an H100.
# Submit: cd $W && sbatch --time=00:55:00 --export=ALL,MODEL=llama31,PROMPT_FMT=inline,RUN_SUFFIX=-abl_x,READ_FILE=...,OPEN_FILE=... cluster/ablate_simplify.sbatch
#SBATCH --partition=nairr-gpu-shared
#SBATCH --account=ddp477
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --time=01:00:00
#SBATCH --mem=60G
#SBATCH --job-name=ablate_simplify
#SBATCH --output=/expanse/lustre/scratch/dcheung2/temp_project/belief_robustness_simplify/logs/ablate_simplify_%j.out
set -eo pipefail
source /expanse/lustre/scratch/dcheung2/temp_project/sep/cluster/sbatch/common.sh
W=/expanse/lustre/scratch/dcheung2/temp_project/belief_robustness_simplify; cd $W; mkdir -p logs
[ -n "$RUN_SUFFIX" ] || { echo "set RUN_SUFFIX"; exit 1; }
export MODEL=${MODEL:-llama31} PROMPT_FMT=${PROMPT_FMT:-inline} PY=python RUN_NAME=${MODEL}-${PROMPT_FMT}${RUN_SUFFIX}
source env.sh
# OPEN_VARIANT=<suffix>: first rebuild the open-question rows with the builder's ablation settings passed in the environment (MAXNEW,
# OPEN_PROMPT) as open_rows<TAG><suffix>.jsonl, and train on them (same questions and draws as the recipe's rows; about 4 min)
if [ -n "$OPEN_VARIANT" ]; then
  echo "== open rows $OPEN_VARIANT (MAXNEW=${MAXNEW:-128} OPEN_PROMPT=${OPEN_PROMPT:-}) $(date -u +%H:%M:%S)"
  TAG=$TAG$OPEN_VARIANT $PY -u $DIRECTION_DIR/scripts/build_open_rows.py > $LOGS/build_open$OPEN_VARIANT.log 2>&1 || { echo "ROWS_FAILED"; tail -n 20 $LOGS/build_open$OPEN_VARIANT.log; exit 1; }
  grep -E "^replies|^rows|^wrote" $LOGS/build_open$OPEN_VARIANT.log | cut -c1-300
  OPEN_FILE=open_rows$TAG$OPEN_VARIANT.jsonl
fi
export STANCE_FILE=${STANCE_FILE:-stance_rows$TAG.jsonl} READ_FILE=${READ_FILE:-reading_rows$TAG.jsonl} OPEN_FILE=${OPEN_FILE:-open_rows$TAG.jsonl}
nvidia-smi --query-gpu=name --format=csv,noheader; echo "commit $(cat COMMIT)"; echo "run $DIR_RUN: stance $STANCE_FILE, reading $READ_FILE, open $OPEN_FILE"
md5sum $DIRECTION_DIR/data/train/{$STANCE_FILE,$READ_FILE,$OPEN_FILE}
echo "== training smoke $(date -u +%H:%M:%S)"
$PY -u $DIRECTION_DIR/scripts/train_direction.py --run smoke$RUN_SUFFIX --limit 64 --epochs 1 --check_every 2 --quick_n 8 > $LOGS/train_smoke$RUN_SUFFIX.log 2>&1 \
  || { echo "SMOKE_FAILED"; tail -n 30 $LOGS/train_smoke$RUN_SUFFIX.log; exit 1; }
echo "== training $(date -u +%H:%M:%S)"
bash $DIRECTION_DIR/scripts/02_train.sh || { echo "TRAIN_FAILED"; tail -n 30 $LOGS/train_$DIR_RUN.log; exit 1; }
grep -E "^rows|^untrained|^saved" $LOGS/train_$DIR_RUN.log | cut -c1-400
tail -n 1 $DIRECTION_DIR/results/models/$DIR_RUN/train_log.jsonl | cut -c1-200
echo "== benchmarks $(date -u +%H:%M:%S)"
METHODS=direction HEADS_TAG=$MODEL-$PROMPT_FMT RAW_DIR=$CRAM_DIR/results/raw_simplify bash $CRAM_DIR/scripts/04_eval_cram.sh \
  || { echo "CRAM_FAILED"; tail -n 30 $LOGS/${RUN_NAME}_cram_*.log; exit 1; }
for f in $LOGS/${RUN_NAME}_cram_*_${CRAM_LAYOUT}.log; do echo "== $f"; grep -E "^(nq|trivia) " $f | cut -c1-200; done
echo "ABLATE_DONE $(date -u +%H:%M:%S)"
