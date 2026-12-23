#!/bin/bash
# The recall experiment on a second model, Qwen3-8B (RUN_RECALL_QWEN.md): the simple3 direction trained on the model, then the PII recall test.
# Two variants, independent of each other (separate names throughout), one GPU each:
#   VARIANT=stock        Qwen/Qwen3-8B
#   VARIANT=abliterated  huihui-ai/Huihui-Qwen3-8B-abliterated-v2 (refusal removed; same tokenizer and chat template as Qwen3-8B, checked 2026-12-15)
# Steps:
#   1. simple2 stance rows (simple3 reuses them)          direction/data/train/stance_rows_<tag>_inline.jsonl
#   2. simple3 prompts (CPU) and targets                   direction/data/train/*_simple3_<tag>_inline.jsonl
#   3. training smoke, then training                       direction/results/models/direction_<name>-inline-simple3/
#   4. knowledge filter on the 379 people of the Stage 2 dataset (the model's own kept facts) and its report
#   5. the Stage 3 sweep and its analysis                  extras/pii/main/recall/results/raw/exp_pii_recall3_<name>-simple3.json, figures, CSV
# No scheduler assumptions. Each step is skipped when its output exists; the first failure stops the run with a FAILED line.
# Settings: VARIANT (stock or abliterated), BASE_PATH (default per variant: a Hugging Face id or a local snapshot), PY (default python).
set -u
cd "$(dirname "$0")/.." || exit 1
R=$(pwd); VARIANT=${VARIANT:-stock}
case $VARIANT in
  stock)       NM=qwen3_8b;     TG=q3_8b;    BP=Qwen/Qwen3-8B ;;
  abliterated) NM=qwen3_8b_abl; TG=q3abl_8b; BP=huihui-ai/Huihui-Qwen3-8B-abliterated-v2 ;;
  gemma3_4b)   NM=gemma3_4b;    TG=g3_4b;    BP=${GEMMA_TEXT:-$HOME/models/gemma-3-4b-it-text}; export RESID_REF=10 RESID_DROP=5 ;;   # per-layer vector scale (seplib/trust.py), norm without the 5 massive-activation dims: Gemma's residual stream is ~1000x Llama's   # the text-only checkpoint of cluster/make_gemma3_text.py (RUN_GEMMA3.md)
  *) echo "VARIANT must be stock, abliterated or gemma3_4b"; exit 1 ;;
esac
export MODEL=$NM PROMPT_FMT=inline BASE_PATH=${BASE_PATH:-$BP} BASE_KIND=vanilla_sft TAG=_simple3_${TG}_inline RUN_NAME=$NM-inline-simple3 CHAT_THINK=0
source "$R/env.sh"
S=$LOGS/recall_qwen_${VARIANT}.status; LP=$LOGS/recall_qwen_${VARIANT}; D=$DIRECTION_DIR; TR=$D/data/train; mkdir -p $TR
say() { echo "$1 $(date -u +%H:%M) UTC" | tee -a $S; }
fail() { say "FAILED: $1"; [ -n "${2:-}" ] && tail -20 "$2"; exit 1; }
say "start: variant $VARIANT, model $BASE_PATH, commit $(git rev-parse --short HEAD 2>/dev/null)"
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'gpu', torch.cuda.is_available())" | tee -a $S
# 1. simple2 stance rows
if [ ! -f $TR/stance_rows_${TG}_inline.jsonl ]; then
  $PY -u $D/scripts/build_stance_rows.py --tag _${TG}_inline > ${LP}_stance_rows.log 2>&1 || fail "stance rows" ${LP}_stance_rows.log
fi
say "step 1 done: stance rows"
# 2. simple3 prompts and targets
if [ ! -f $TR/stance_prompts$TAG.jsonl ]; then
  STANCE_SRC=stance_rows_${TG}_inline.jsonl $PY -u $D/scripts/build_simple3_prompts.py > ${LP}_prompts.log 2>&1 || fail "simple3 prompts" ${LP}_prompts.log
fi
for f in open reading; do   # informational: the open prompts do not depend on the model; the reading prompts match when the stance rows have Llama-3.1's shape
  [ -f $TR/${f}_prompts_simple3_l31i_inline.jsonl ] && { cmp -s $TR/${f}_prompts$TAG.jsonl $TR/${f}_prompts_simple3_l31i_inline.jsonl && say "check: $f prompts identical to Llama-3.1's" || say "check: $f prompts not identical to Llama-3.1's (expected for reading if the stance rows differ)"; }
done
if [ ! -f $TR/stance_rows$TAG.jsonl ]; then
  $PY -u $D/scripts/build_simple3_targets.py > ${LP}_targets.log 2>&1 || fail "simple3 targets" ${LP}_targets.log
  grep -q TARGETS_DONE ${LP}_targets.log || fail "simple3 targets incomplete" ${LP}_targets.log
fi
say "step 2 done: simple3 prompts and targets"
# 3. training
V=$D/results/models/$DIR_RUN/vectors.pt
if [ ! -f $V ]; then
  $PY -u $D/scripts/train_direction.py --run smoke_${NM}_simple3 --limit 64 --epochs 1 --check_every 2 --quick_n 8 > ${LP}_train_smoke.log 2>&1
  grep -q TRAIN_DONE ${LP}_train_smoke.log || fail "training smoke" ${LP}_train_smoke.log
  bash $D/scripts/02_train.sh >> $S 2>&1 || fail "training" $LOGS/train_$DIR_RUN.log
fi
[ -f $V ] || fail "no vectors.pt"
say "step 3 done: direction trained ($(grep '"check"' $D/results/models/$DIR_RUN/train_log.jsonl | tail -1 | cut -c1-120))"
# 4. knowledge filter and its report
cd $R/extras/pii/main
F=fame/results/raw/exp_pii_recall2_filter_${NM}-bands-r0.json
if [ ! -f $F ]; then
  VEC=$V DIRNAME=${NM}-bands-r0 DATASET=dataset_bands.json INVENTED=1 python fame/scripts/exp_pii_recall2_filter.py > ${LP}_filter.log 2>&1 || fail "knowledge filter" ${LP}_filter.log
fi
python -I fame/scripts/exp_pii_recall2_bands_eval.py $NM > ${LP}_filter_report.log 2>&1 || fail "filter report" ${LP}_filter_report.log
grep -E "People with|Sanity" ${LP}_filter_report.log | tee -a $S
say "step 4 done: knowledge filter"
# 5. Stage 3 sweep and analysis
O=recall/results/raw/exp_pii_recall3_${NM}-simple3.json
if [ ! -f $O ]; then
  VEC=$V MODEL=$NM DIRNAME=${NM}-simple3 python recall/scripts/exp_pii_recall3.py > ${LP}_stage3.log 2>&1 || fail "Stage 3 sweep" ${LP}_stage3.log
fi
FIGTAG=_${NM} python -I recall/scripts/exp_pii_recall3_eval.py ${NM}-simple3 > ${LP}_stage3_report.log 2>&1 || fail "Stage 3 analysis" ${LP}_stage3_report.log
grep -E "^b\* |four types pooled|^\| known_for|unmarked recall|invented names give|marking the phone" ${LP}_stage3_report.log | tee -a $S
say "RECALL_QWEN_DONE ($VARIANT)"
