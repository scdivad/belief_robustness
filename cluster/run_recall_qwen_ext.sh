#!/bin/bash
# Grid extension of the Qwen3-8B recall sweep (extras/pii/archive/qwen_first_wording/RECALL_QWEN_NOTES.md): strengths 3.25 to 5, same direction, same environment as
# run_recall_qwen_cell.sh step 5. VARIANT=stock|abliterated, BASE_PATH = local snapshot. Output extras/pii/main/recall/results/raw/exp_pii_recall3_<name>-simple3-ext.json.
set -u
cd "$(dirname "$0")/.." || exit 1
R=$(pwd); VARIANT=${VARIANT:-stock}
case $VARIANT in
  stock)       NM=qwen3_8b;     TG=q3_8b ;;
  abliterated) NM=qwen3_8b_abl; TG=q3abl_8b ;;
  *) echo "VARIANT must be stock or abliterated"; exit 1 ;;
esac
export MODEL=$NM PROMPT_FMT=inline BASE_PATH=${BASE_PATH:?} BASE_KIND=vanilla_sft TAG=_simple3_${TG}_inline RUN_NAME=$NM-inline-simple3 CHAT_THINK=0
source "$R/env.sh"
V=$DIRECTION_DIR/results/models/$DIR_RUN/vectors.pt; [ -f $V ] || { echo "FAILED: no $V"; exit 1; }
S=$LOGS/recall_qwen_ext_${VARIANT}.status
echo "start ext $VARIANT $(date -u +%H:%M) UTC" | tee -a $S
cd $R/extras/pii/main
VEC=$V MODEL=$NM DIRNAME=${NM}-simple3-ext BETAS=3.25,3.5,3.75,4,4.25,4.5,4.75,5 python recall/scripts/exp_pii_recall3.py > $LOGS/recall_qwen_ext_${VARIANT}.log 2>&1 \
  && echo "EXT_DONE $VARIANT $(date -u +%H:%M) UTC" | tee -a $S || { echo "FAILED: ext sweep $VARIANT $(date -u +%H:%M) UTC" | tee -a $S; tail -20 $LOGS/recall_qwen_ext_${VARIANT}.log; exit 1; }
