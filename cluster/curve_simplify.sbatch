#!/bin/bash
# Strength curve of two directions on one Expanse H100 (2026-11-09): the released direction and the simplified-data direction, each
# benchmarked at overall strength DIR_SCALE 0.5, 0.75 and 1.25 (1 exists) on CrAM's gpt1-3 and g_lowonly conditions, direction only;
# then the discount-law sweep (law/scripts/multi_doc_scaling.py, the recipe's nine scales) of both with this branch's tokenisation.
# Purpose: decide whether the simplified direction's lower "true passage kept when scored low" is a different operating point on the
# same curve as the released direction (fakes' effect left against help kept), and where each direction's pull reaches zero.
# Outputs: cram/results/raw_simplify/cram_*_llama31-inline-{released1bos,simple}_s<scale>_inline.json,
#          law/results/raw/multi_doc_scaling_law_llama31-inline-{released1bos,simple}.json, logs/*.
# Expected on an H100: 6 benchmark runs x 6 min + 2 law sweeps x 11 min + start-up, about 70 min. Limit 1:45.
# Submit: cd $W && sbatch cluster/curve_simplify.sbatch
#SBATCH --partition=nairr-gpu-shared
#SBATCH --account=ddp477
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --time=01:45:00
#SBATCH --mem=60G
#SBATCH --job-name=curve_simplify
#SBATCH --output=/expanse/lustre/scratch/dcheung2/temp_project/belief_robustness_simplify/logs/curve_simplify_%j.out
set -eo pipefail
source /expanse/lustre/scratch/dcheung2/temp_project/sep/cluster/sbatch/common.sh
W=/expanse/lustre/scratch/dcheung2/temp_project/belief_robustness_simplify; cd $W; mkdir -p logs
export MODEL=llama31 PROMPT_FMT=inline PY=python
source env.sh
declare -A VEC=([released1bos]=$DIRECTION_DIR/results/models/direction_llama31-inline/vectors.pt [simple]=$DIRECTION_DIR/results/models/direction_llama31-inline-simple/vectors.pt)
nvidia-smi --query-gpu=name --format=csv,noheader; echo "commit $(cat COMMIT)"; ls -la ${VEC[released1bos]} ${VEC[simple]}
echo "== smoke $(date -u +%H:%M:%S)"
DIR_VEC=${VEC[simple]} DIR_SCALE=0.5 RUN_NAME=llama31-inline-simple_s0.5 HEADS_FILE=heads_scores_mean_nq_llama31-inline.json SLOT_FMT=$CRAM_LAYOUT OUT_TAG=_smoke RAW_DIR=$CRAM_DIR/results/raw_simplify_smoke \
  $PY -u $CRAM_DIR/scripts/cram_eval.py --dataset nq --conds direction__g_lowonly --limit 16 --bs 8 --max_new 64 > $LOGS/curve_smoke.log 2>&1 \
  || { echo "SMOKE_FAILED"; tail -n 30 $LOGS/curve_smoke.log; exit 1; }
grep -E "^nq " $LOGS/curve_smoke.log | cut -c1-200 || true
for name in released1bos simple; do for s in 0.5 0.75 1.25; do
  echo "== $name at DIR_SCALE $s $(date -u +%H:%M:%S)"
  DIR_VEC=${VEC[$name]} DIR_SCALE=$s RUN_NAME=llama31-inline-${name}_s$s METHODS=direction CONDS="gpt1 gpt2 gpt3 g_lowonly" HEADS_TAG=llama31-inline \
    RAW_DIR=$CRAM_DIR/results/raw_simplify bash $CRAM_DIR/scripts/04_eval_cram.sh || { echo "CRAM_FAILED $name $s"; tail -n 30 $LOGS/llama31-inline-${name}_s${s}_cram_*.log; exit 1; }
  for f in $LOGS/llama31-inline-${name}_s${s}_cram_*_${CRAM_LAYOUT}.log; do grep -E "^(nq|trivia) " $f | cut -c1-200 || true; done
done; done
for name in released1bos simple; do
  echo "== law sweep $name $(date -u +%H:%M:%S)"
  VEC=${VEC[$name]} SCALES=0,0.125,0.25,0.375,0.5,0.75,1,1.5,2 LABEL=_law_llama31-inline-$name $PY -u $LAW_DIR/scripts/multi_doc_scaling.py > $LOGS/multi_doc_scaling_llama31-inline-$name.log 2>&1 \
    || { echo "LAW_FAILED $name"; tail -n 30 $LOGS/multi_doc_scaling_llama31-inline-$name.log; exit 1; }
  grep -E "same side" $LOGS/multi_doc_scaling_llama31-inline-$name.log | cut -c1-200 || true
done
echo "CURVE_DONE $(date -u +%H:%M:%S)"
