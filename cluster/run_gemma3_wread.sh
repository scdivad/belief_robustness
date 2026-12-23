#!/bin/bash
# Gemma-3-4B: the direction's reading weight chosen on validation data only (RUN_GEMMA3_WREAD.md; rule in cram/scripts/select_gemma_wread.py).
#   1. train w_read 6 and 12 (otherwise the recipe of direction_gemma3_4b-inline-simple3: RESID_REF=10 RESID_DROP=5), one GPU each; meanwhile
#      the QA validation grid for the existing w_read-3 direction
#   2. per new candidate, on its GPU: the QA validation grid (CrAM's calibration questions 900-999, mapping x scale), the Follow-up B sweep
#      and the strict readability tests (only their dev people are used for the choice)
#   3. the choice (validation only), then the CrAM test runs of the chosen candidate with its chosen mapping and scale
# GEMMA_SRC / GEMMA_TEXT as in run_gemma3.sh; GPUS = four ids (default "0 1 2 3"). Steps resume. Status: logs/gemma3_wread.status (WREAD_DONE).
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd $ROOT; mkdir -p logs cram/results/raw_tuning
read -r G0 G1 G2 G3 <<< "${GPUS:-0 1 2 3}"; PY=${PY:-python}; S=$ROOT/logs/gemma3_wread.status
export GEMMA_TEXT=${GEMMA_TEXT:-$HOME/models/gemma-3-4b-it-text}
say() { echo "$1 $(date -u +%H:%M) UTC" | tee -a $S; }
on() { CUDA_VISIBLE_DEVICES=$1 HIP_VISIBLE_DEVICES=$1 "${@:2}"; }
say "start: GPUs $G0 $G1 $G2 $G3, commit $(git rev-parse --short HEAD)"
if [ ! -f $GEMMA_TEXT/config.json ]; then
  on $G0 $PY cluster/make_gemma3_text.py ${GEMMA_SRC:-google/gemma-3-4b-it} $GEMMA_TEXT > logs/gemma3_text_wread.log 2>&1
  grep -q GEMMA3_TEXT_DONE logs/gemma3_text_wread.log || { say "FAILED: text-only checkpoint"; exit 1; }
fi
export MODEL=gemma3_4b PROMPT_FMT=inline BASE_PATH=$GEMMA_TEXT BASE_KIND=vanilla_sft TAG=_simple3_g3_4b_inline RUN_NAME=gemma3_4b-inline-simple3 CHAT_THINK=0 RESID_REF=10 RESID_DROP=5
D=$ROOT/direction/results/models; BETAS=0.25,0.5,0.75,1,1.25,1.5,1.6,1.7,1.8,1.9,2,2.1,2.2,2.3,2.4,2.5,2.6,2.7,2.8,3,3.25,3.5,3.75,4,4.25,4.5,4.75,5
GRID=$(for mp in relative absolute threshold:5; do for k in 0.75 1 1.25 1.5 2; do printf "%s@%s," $mp $k; done; done | sed 's/,$//')
COND5=direction__gpt1,direction__gpt2,direction__gpt3,direction__one_fake,direction__g_lowonly
qa() {   # gpu tag: the validation grid for direction_gemma3_4b-inline-simple3<tag>, both datasets, then its choice
  local R=gemma3_4b-inline-simple3$2
  for ds in nq trivia; do
    on $1 env CRAM_MODEL=$GEMMA_TEXT MODEL_KIND=hf SLOT_FMT=inline DIR_VEC=$D/direction_$R/vectors.pt DIR_GRID=$GRID RAW_DIR=$ROOT/cram/results/raw_tuning \
      OUT_TAG="_${R}_tune_{grid}_inline" HEADS_FILE=heads_scores_mean_${ds}_gemma3_4b-inline.json \
      $PY -u cram/scripts/cram_eval.py --dataset $ds --conds $COND5 --start 900 --limit 100 --bs 32 --max_new 32 --skip_done >> logs/gemma3_wread_qa$2_$ds.log 2>&1 || return 1
  done
  $PY cram/scripts/select_dir_tuning.py $R > logs/gemma3_wread_qa$2_choice.log 2>&1 || return 1
  say "QA validation done ($R): $(grep ^CHOICE logs/gemma3_wread_qa$2_choice.log)"
}
cand() {   # gpu w_read: train, then QA validation, Follow-up B sweep and strict tests
  local W=$2 T=-wr$2 R=direction_gemma3_4b-inline-simple3-wr$2
  if [ ! -f $D/$R/vectors.pt ]; then
    on $1 env RUN=$R W_READ=$W bash direction/scripts/02_train.sh > logs/gemma3_wread_train$T.out 2>&1
    [ -f $D/$R/vectors.pt ] || { say "FAILED: training w_read $W (logs/train_$R.log)"; return 1; }
  fi
  say "trained w_read $W: $(grep '"check"' $D/$R/train_log.jsonl | tail -1 | cut -c1-110)"
  qa $1 $T || { say "FAILED: QA validation w_read $W"; return 1; }
  ( cd extras/pii/main
    [ -f recall/results/raw/exp_pii_recall3_gemma3_4b-simple3-wB$T.json ] || on $1 env VEC=$D/$R/vectors.pt WORDING=$PWD/recall/results/recall_wordings_gemma3_4b.json BETAS=$BETAS \
      DIRNAME=gemma3_4b-simple3-wB$T $PY -u recall/scripts/exp_pii_recall3.py > $ROOT/logs/gemma3_wread_sweep$T.log 2>&1 || exit 1
    [ -f attn/results/raw/exp_pii_read_strict_gemma3_4b-direction$T.json ] || on $1 env VEC=$D/$R/vectors.pt METHOD=direction DIR_TAG=$T \
      $PY -u attn/scripts/exp_pii_read_strict.py > $ROOT/logs/gemma3_wread_strict$T.log 2>&1 || exit 1 ) || { say "FAILED: recall validation w_read $W"; return 1; }
  say "recall validation done (w_read $W)"
}
( cand $G0 6 ) & p6=$!; ( cand $G1 12 ) & p12=$!
( [ -f cram/results/dir_tuning_gemma3_4b-inline-simple3.json ] || qa $G2 "" || say "FAILED: QA validation w_read 3" ) & p3=$!
ok=1; for p in $p6 $p12 $p3; do wait $p || ok=0; done
grep -q FAILED $S && { say "stopped: a step failed"; exit 1; }
$PY cram/scripts/select_gemma_wread.py > logs/gemma3_wread_choice.log 2>&1 || { say "FAILED: choice"; exit 1; }
cat logs/gemma3_wread_choice.log >> $S
read -r CT MP K <<< "$(grep ^CHOICE logs/gemma3_wread_choice.log | sed 's/CHOICE \([^ ]*\) DIR_MAP=\([^ ]*\) DIR_SCALE=\(.*\)/\1 \2 \3/')"; [ "$CT" = base ] && CT=""
R=gemma3_4b-inline-simple3$CT; say "chosen: $R with $MP x$K; test runs"
for ds in nq trivia; do lim=300; [ $ds = trivia ] && lim=1000; g=$G0; [ $ds = trivia ] && g=$G1
  ( on $g env CRAM_MODEL=$GEMMA_TEXT MODEL_KIND=hf SLOT_FMT=inline DIR_VEC=$D/direction_$R/vectors.pt DIR_MAP=$MP DIR_SCALE=$K RAW_DIR=$ROOT/cram/results/raw_simplify \
      OUT_TAG=_${R}-tuned_inline HEADS_FILE=heads_scores_mean_${ds}_gemma3_4b-inline.json \
      $PY -u cram/scripts/cram_eval.py --dataset $ds --conds $COND5 --limit $lim --bs 32 --max_new 64 --skip_done > logs/gemma3_wread_test_$ds.log 2>&1 || echo "FAILED: test $ds" >> $S ) &
done; wait
grep -q "FAILED: test" $S && { say "stopped: a test run failed"; exit 1; }
say "WREAD_DONE"
