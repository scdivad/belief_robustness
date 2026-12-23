#!/bin/bash
# The direction's credibility-to-strength mapping and scale, chosen on CrAM's calibration questions, then tested once (RUN_DIR_TUNING.md).
#   1. grid: DIR_MAP in {relative, absolute, threshold:5} x DIR_SCALE in {0.75, 1, 1.25, 1.5, 2}; questions 900-999 of NQ and TriviaQA;
#      conditions gpt1 gpt2 gpt3 one_fake g_lowonly; direction only. 15 settings x 2 models, spread over the GPUs.
#   2. choice per model (cram/scripts/select_dir_tuning.py; the rule is fixed there).
#   3. test: the chosen setting on NQ 0-299 and TriviaQA 0-999, same five conditions, direction only; output named <RUN_NAME>-tuned.
# LLAMA_PATH = meta-llama/Llama-3.1-8B-Instruct (rev 0e9e39f2...), QWEN_PATH = Qwen/Qwen3-8B (rev b968826d...); GPUS = ids (default "0 1 2 3").
# Every file that exists is skipped (rerun to resume). Status: logs/dir_tuning.status, ends DIR_TUNING_DONE.
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd $ROOT; mkdir -p logs cram/results/raw_tuning
: "${LLAMA_PATH:?}"; : "${QWEN_PATH:?}"; read -r -a G <<< "${GPUS:-0 1 2 3}"; PY=${PY:-python}; S=logs/dir_tuning.status
say() { echo "$1 $(date -u +%H:%M) UTC" | tee -a $S; }
CONDS=direction__gpt1,direction__gpt2,direction__gpt3,direction__one_fake,direction__g_lowonly
cell() {   # model -> "run_name base_path heads_tag"
  case $1 in llama31) echo "llama31-inline-simple3 $LLAMA_PATH llama31-inline" ;; qwen3_8b) echo "qwen3_8b-inline-simple3 $QWEN_PATH qwen3_8b-inline" ;; esac
}
ev() {   # gpu model map scale raw_dir out_tag start limit_nq limit_trivia
  read -r RUN BP HT <<< "$(cell $2)"
  for ds in nq trivia; do lim=$8; [ $ds = trivia ] && lim=$9
    CUDA_VISIBLE_DEVICES=$1 HIP_VISIBLE_DEVICES=$1 CRAM_MODEL=$BP MODEL_KIND=hf PROMPT_FMT=inline SLOT_FMT=inline CHAT_THINK=0 \
      DIR_VEC=$ROOT/direction/results/models/direction_$RUN/vectors.pt DIR_MAP=$3 DIR_SCALE=$4 RAW_DIR=$5 OUT_TAG=$6 HEADS_FILE=heads_scores_mean_${ds}_$HT.json \
      $PY -u cram/scripts/cram_eval.py --dataset $ds --conds $CONDS --start $7 --limit $lim --bs 8 --max_new 64 --skip_done >> logs/dir_tuning_$2_$(echo $3 | tr -d :)_k$4.log 2>&1 || return 1
  done
}
say "start: GPUs ${G[*]}, commit $(git rev-parse --short HEAD)"
# 1. grid
jobs=(); for M in llama31 qwen3_8b; do for mp in relative absolute threshold:5; do for k in 0.75 1 1.25 1.5 2; do jobs+=("$M $mp $k"); done; done; done
i=0; pids=()
for j in "${jobs[@]}"; do read -r M mp k <<< "$j"; read -r RUN _ _ <<< "$(cell $M)"
  ( ev ${G[$((i % ${#G[@]}))]} $M $mp $k $ROOT/cram/results/raw_tuning _${RUN}_tune_$(echo $mp | tr -d :)_k${k}_inline 900 100 100 || echo "FAILED: grid $j" >> $S ) & pids+=($!); i=$((i + 1))
  if [ ${#pids[@]} -ge ${#G[@]} ]; then wait "${pids[@]}"; pids=(); fi
done
wait; grep -q FAILED $S && { say "stopped: a grid job failed"; exit 1; }
say "grid done"
# 2. choice, 3. test
i=0; for M in llama31 qwen3_8b; do read -r RUN _ _ <<< "$(cell $M)"
  $PY cram/scripts/select_dir_tuning.py $RUN > logs/dir_tuning_choice_$M.log 2>&1 || { say "FAILED: choice $M"; exit 1; }
  read -r MP K <<< "$(grep ^CHOICE logs/dir_tuning_choice_$M.log | sed 's/.*DIR_MAP=\([^ ]*\) DIR_SCALE=\(.*\)/\1 \2/')"; say "choice $M: DIR_MAP=$MP DIR_SCALE=$K"
  ( ev ${G[$i]} $M $MP $K $ROOT/cram/results/raw_simplify _${RUN}-tuned_inline 0 300 1000 || echo "FAILED: test $M" >> $S ) & i=$((i + 1))
done
wait; grep -q "FAILED: test" $S && { say "stopped: a test run failed"; exit 1; }
say "DIR_TUNING_DONE"
