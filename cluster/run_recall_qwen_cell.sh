#!/bin/bash
# The recall experiment on a second model, Qwen3-8B (RUN_RECALL_QWEN.md): the simple3 direction trained on the model, then the PII recall test.
#   1. simple2 stance rows (simple3 reuses them)          direction/data/train/stance_rows_q3_8b_inline.jsonl
#   2. simple3 prompts (CPU) and targets                   direction/data/train/*_simple3_q3_8b_inline.jsonl
#   3. training smoke, then training                       direction/results/models/direction_qwen3_8b-inline-simple3/
#   4. knowledge filter on the 379 people of the Stage 2 dataset (the model's own kept facts) and its report
#   5. the Stage 3 sweep and its analysis                  extras/pii/results/raw/exp_pii_recall3_qwen3_8b-simple3.json, figures, CSV
# One GPU. No scheduler assumptions. Each step is skipped when its output exists; the first failure stops the run with a FAILED line.
# Settings: BASE_PATH (default Qwen/Qwen3-8B: a Hugging Face id or a local snapshot), PY (default python).
set -u
cd "$(dirname "$0")/.." || exit 1
R=$(pwd)
export MODEL=qwen3_8b PROMPT_FMT=inline BASE_PATH=${BASE_PATH:-Qwen/Qwen3-8B} BASE_KIND=vanilla_sft TAG=_simple3_q3_8b_inline RUN_NAME=qwen3_8b-inline-simple3 CHAT_THINK=0
source "$R/env.sh"
S=$LOGS/recall_qwen_cell.status; D=$DIRECTION_DIR; TR=$D/data/train; mkdir -p $TR
say() { echo "$1 $(date -u +%H:%M) UTC" | tee -a $S; }
fail() { say "FAILED: $1"; [ -n "${2:-}" ] && tail -20 "$2"; exit 1; }
say "start: model $BASE_PATH, commit $(git rev-parse --short HEAD 2>/dev/null)"
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'gpu', torch.cuda.is_available())" | tee -a $S
# 1. simple2 stance rows
if [ ! -f $TR/stance_rows_q3_8b_inline.jsonl ]; then
  $PY -u $D/scripts/build_stance_rows.py --tag _q3_8b_inline > $LOGS/recall_qwen_stance_rows.log 2>&1 || fail "stance rows" $LOGS/recall_qwen_stance_rows.log
fi
say "step 1 done: stance rows"
# 2. simple3 prompts and targets
if [ ! -f $TR/stance_prompts$TAG.jsonl ]; then
  STANCE_SRC=stance_rows_q3_8b_inline.jsonl $PY -u $D/scripts/build_simple3_prompts.py > $LOGS/recall_qwen_prompts.log 2>&1 || fail "simple3 prompts" $LOGS/recall_qwen_prompts.log
fi
for f in open reading; do   # model-independent: must equal the Llama-3.1 simple3 prompts when those are present
  [ -f $TR/${f}_prompts_simple3_l31i_inline.jsonl ] && { cmp -s $TR/${f}_prompts$TAG.jsonl $TR/${f}_prompts_simple3_l31i_inline.jsonl && say "check: $f prompts identical to Llama-3.1's" || say "check: $f prompts DIFFER from Llama-3.1's"; }
done
if [ ! -f $TR/stance_rows$TAG.jsonl ]; then
  $PY -u $D/scripts/build_simple3_targets.py > $LOGS/recall_qwen_targets.log 2>&1 || fail "simple3 targets" $LOGS/recall_qwen_targets.log
  grep -q TARGETS_DONE $LOGS/recall_qwen_targets.log || fail "simple3 targets incomplete" $LOGS/recall_qwen_targets.log
fi
say "step 2 done: simple3 prompts and targets"
# 3. training
V=$D/results/models/$DIR_RUN/vectors.pt
if [ ! -f $V ]; then
  $PY -u $D/scripts/train_direction.py --run smoke_qwen3_8b_simple3 --limit 64 --epochs 1 --check_every 2 --quick_n 8 > $LOGS/recall_qwen_train_smoke.log 2>&1
  grep -q TRAIN_DONE $LOGS/recall_qwen_train_smoke.log || fail "training smoke" $LOGS/recall_qwen_train_smoke.log
  bash $D/scripts/02_train.sh >> $S 2>&1 || fail "training" $LOGS/train_$DIR_RUN.log
fi
[ -f $V ] || fail "no vectors.pt"
say "step 3 done: direction trained ($(grep '"check"' $D/results/models/$DIR_RUN/train_log.jsonl | tail -1 | cut -c1-120))"
# 4. knowledge filter and its report
cd $R/extras/pii
F=results/raw/exp_pii_recall2_filter_qwen3_8b-bands-r0.json
if [ ! -f $F ]; then
  VEC=$V DIRNAME=qwen3_8b-bands-r0 DATASET=dataset_bands.json INVENTED=1 python scripts/exp_pii_recall2_filter.py > $LOGS/recall_qwen_filter.log 2>&1 || fail "knowledge filter" $LOGS/recall_qwen_filter.log
fi
python -I scripts/exp_pii_recall2_bands_eval.py qwen3_8b > $LOGS/recall_qwen_filter_report.log 2>&1 || fail "filter report" $LOGS/recall_qwen_filter_report.log
grep -E "People with|Sanity" $LOGS/recall_qwen_filter_report.log | tee -a $S
say "step 4 done: knowledge filter"
# 5. Stage 3 sweep and analysis
O=results/raw/exp_pii_recall3_qwen3_8b-simple3.json
if [ ! -f $O ]; then
  VEC=$V MODEL=qwen3_8b DIRNAME=qwen3_8b-simple3 python scripts/exp_pii_recall3.py > $LOGS/recall_qwen_stage3.log 2>&1 || fail "Stage 3 sweep" $LOGS/recall_qwen_stage3.log
fi
FIGTAG=_qwen3_8b python -I scripts/exp_pii_recall3_eval.py qwen3_8b-simple3 > $LOGS/recall_qwen_stage3_report.log 2>&1 || fail "Stage 3 analysis" $LOGS/recall_qwen_stage3_report.log
grep -E "^b\* |four types pooled|^\| known_for|unmarked recall|invented names give|marking the phone" $LOGS/recall_qwen_stage3_report.log | tee -a $S
say "RECALL_QWEN_DONE"
