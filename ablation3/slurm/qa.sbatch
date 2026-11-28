#!/bin/bash
#SBATCH --account=shenlong --partition=shenlong2 --gres=gpu:1 --cpus-per-task=4 --mem=48G --time=08:00:00
#SBATCH --output=/scratch/ma169/belief_robustness/ablation3/logs/%x_%j.log
# CrAM NQ/TriviaQA benchmark for ablation 3. SPLIT=dev: rows 900-999 of both files (unused by the test protocol);
# SPLIT=test: NQ 0-299 and TriviaQA 0-899 (handoff protocol). ARMS: space-separated run names under direction/results/models,
# or "ref" for the direction-independent controls (no defence, deletion, true passages only).
set -euo pipefail
source /scratch/ma169/belief_robustness/ablation3/env.sh; cd $BR
export CRAM_MODEL=$BASE_PATH MODEL_KIND=hf RUN_NAME=llama31-inline DIR_SCALE=${DIR_SCALE:-1}
DIRC=direction__one_fake,direction__gpt1,direction__gpt2,direction__gpt3,direction__g_lowonly
REFC=no_defence__one_fake,no_defence__gpt1,no_defence__gpt2,no_defence__gpt3,no_defence__g_lowonly,no_defence__g_lowonly_removed,true_docs_only
for ds in nq trivia; do
  if [ "$SPLIT" = dev ]; then SEL="--ids $($PY -c "import json;print(','.join(str(x['id']) for x in json.load(open('cram/data/${ds}_1000_bge.json'))[900:1000]))")"
  else SEL="--limit $([ $ds = nq ] && echo 300 || echo 900)"; fi
  for arm in $ARMS; do
    if [ "$arm" = ref ]; then unset DIR_VEC; C=$REFC; else export DIR_VEC=$BR/direction/results/models/$arm/vectors.pt; C=$DIRC; fi
    export RAW_DIR=$BR/ablation3/qa/$SPLIT${SUFFIX:-}/$arm
    echo "== $SPLIT $ds $arm $(date)"
    $PY -u scripts/direction_stage.py cram/scripts/cram_eval.py --dataset $ds $SEL --bs 8 --max_new 64 --skip_done --conds $C
  done
done
echo QA_DONE
