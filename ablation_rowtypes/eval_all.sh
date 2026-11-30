#!/usr/bin/env bash
# Evaluation of the row-type arms, after training: the held-out dev measures and the CrAM dev benchmark
# (NQ and TriviaQA rows 900-999), with the commands of ablation3/slurm/{dev_eval,qa}.sbatch.
# Run inside tmux:  tmux new -d -s rowtypes_eval 'bash ablation_rowtypes/eval_all.sh'
# With WAIT_FOR_QUEUE=1 it first waits for run_all_arms.sh to finish (the GPU holds one job at a time).
# Both steps skip what is already done, so the script can be rerun. Log: ablation_rowtypes/logs/eval.log
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; cd "$BR"; mkdir -p ablation_rowtypes/logs
exec >>ablation_rowtypes/logs/eval.log 2>&1
if [ "${WAIT_FOR_QUEUE:-0}" = 1 ]; then until grep -q QUEUE_DONE ablation_rowtypes/logs/queue.log 2>/dev/null; do sleep 60; done; fi
ARMS=""; for a in rt_full_s0 rt_no_read_s0 rt_no_open_s0 rt_no_stance_s0 rt_stance_only_s0 rt_read_only_s0 rt_open_only_s0 a3_r3_o3_s0; do
  [ -f direction/results/models/$a/vectors.pt ] && ARMS="$ARMS $a" || echo "MISSING $a: no vectors.pt, left out"; done
echo "== eval start $(date -Is) host $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader) commit $(git rev-parse --short HEAD) arms:$ARMS"

# 1. held-out dev measures (stance, reading, open), zero direction first
V=(zero); N=(zero); for arm in $ARMS; do V+=("direction/results/models/$arm/vectors.pt"); N+=("$arm"); done
$PY -u ablation3/eval_dev.py --out ablation_rowtypes/dev_heldout --skip_done --vec "${V[@]}" --names "${N[@]}" && echo DEV_DONE || echo DEV_FAILED

# 2. CrAM dev benchmark: direction-free controls ("ref"), then every arm
export CRAM_MODEL=$BASE_PATH MODEL_KIND=hf RUN_NAME=llama31-inline DIR_SCALE=1
DIRC=direction__one_fake,direction__gpt1,direction__gpt2,direction__gpt3,direction__g_lowonly
REFC=no_defence__one_fake,no_defence__gpt1,no_defence__gpt2,no_defence__gpt3,no_defence__g_lowonly,no_defence__g_lowonly_removed,true_docs_only
OK=1
for ds in nq trivia; do
  SEL="--ids $($PY -c "import json;print(','.join(str(x['id']) for x in json.load(open('cram/data/${ds}_1000_bge.json'))[900:1000]))")"
  for arm in ref $ARMS; do
    if [ "$arm" = ref ]; then unset DIR_VEC; C=$REFC; else export DIR_VEC=$BR/direction/results/models/$arm/vectors.pt; C=$DIRC; fi
    export RAW_DIR=$BR/ablation_rowtypes/qa/dev/$arm
    for bs in ${QA_BS:-8} 2; do   # batch 8 as in ablation 3; batch 2 only as a fallback if 8 fails (out of memory)
      echo "== dev $ds $arm bs $bs $(date -Is)"
      if $PY -u scripts/direction_stage.py cram/scripts/cram_eval.py --dataset $ds $SEL --bs $bs --max_new 64 --skip_done --conds $C; then continue 2; fi
      echo "QA_FAILED $ds $arm bs $bs"
    done
    OK=0
  done
done
[ $OK = 1 ] && echo QA_DONE || echo QA_INCOMPLETE
echo "== eval end $(date -Is)"
