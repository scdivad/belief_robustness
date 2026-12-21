#!/bin/bash
# Attention-suppression baselines for one model (extras/pii/main/attn/README.md). M = llama31-abliterated | qwen3_8b | llama31-stock | qwen3_8b_abl.
# Steps (each skipped when its output exists): 1. span-level CrAM head selection on calibration people (fp32); 2. sweep A, all heads;
# 3. sweep B, the top NH heads of step 1, for each NH in NHS. STEPS selects (default "heads A B"). SMOKE=1: three people, two strengths.
set -u
cd "$(dirname "$0")/../../../../.." || exit 1
R=$(pwd); M=${M:?}; HUB=/share/huggingface/transformers/hub; D=${DIRS:-$HOME/belief_robustness_repro/direction/results/models}
case $M in
  llama31-abliterated) BP=$HOME/models/llama31-8b-abliterated-stocktok; V=$D/direction_llama31abl-inline-simple3/vectors.pt ;;
  llama31-stock)       BP=$HUB/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; V=$D/direction_llama31-inline-simple3/vectors.pt ;;
  qwen3_8b)            BP=$HUB/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218; V=$D/direction_qwen3_8b-inline-simple3/vectors.pt ;;
  qwen3_8b_abl)        BP=$HUB/models--huihui-ai--Huihui-Qwen3-8B-abliterated-v2/snapshots/7d89db76029281fd8f3e6698a8e30738608105a9; V=$D/direction_qwen3_8b_abl-inline-simple3/vectors.pt ;;
  *) echo "unknown M=$M"; exit 1 ;;
esac
export HF_HOME=/share/huggingface/transformers HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 BASE_KIND=vanilla_sft PROMPT_FMT=inline CHAT_THINK=0 BASE_PATH=$BP VEC=$V MODEL=$M
PY=${PY:-/opt/anaconda/bin/python}; A=$R/extras/pii/main/attn; L=$A/logs; mkdir -p $L; S=$L/attn_$M${SMOKE:+_smoke}.status
W=$R/extras/pii/main/recall/results/recall_wordings_$M.json; export WORDING=$W
say() { echo "$1 $(date -u +%H:%M) UTC" | tee -a $S; }
fail() { say "FAILED: $1"; tail -20 "$2"; exit 1; }
STEPS=${STEPS:-heads A B}; NHS=${NHS:-64 256}; SM=${SMOKE:+-smoke}
say "start: $M on GPU ${CUDA_VISIBLE_DEVICES:-?}, commit $(git rev-parse --short HEAD), steps: $STEPS"
HF=$A/data/heads_span_$M.json
if [[ " $STEPS " == *" heads "* ]] && [ ! -f $HF ]; then
  $PY -u $A/scripts/select_heads_span.py > $L/heads_$M.log 2>&1 || fail "head selection" $L/heads_$M.log; say "heads done"
fi
if [[ " $STEPS " == *" A "* ]]; then
  O=$A/results/raw/exp_pii_recall_attn_${M}-allheads$SM.json
  [ -f $O ] || { DIRNAME=${M}-allheads$SM $PY -u $A/scripts/exp_pii_recall_attn.py > $L/sweep_${M}-allheads$SM.log 2>&1 || fail "sweep A" $L/sweep_${M}-allheads$SM.log; }
  say "sweep A done"
fi
if [[ " $STEPS " == *" B "* ]]; then
  for nh in $NHS; do
    O=$A/results/raw/exp_pii_recall_attn_${M}-span$nh$SM.json
    [ -f $O ] || { HEADS=$HF NHEADS=$nh DIRNAME=${M}-span$nh$SM $PY -u $A/scripts/exp_pii_recall_attn.py > $L/sweep_${M}-span$nh$SM.log 2>&1 || fail "sweep B $nh" $L/sweep_${M}-span$nh$SM.log; }
    say "sweep B ($nh heads) done"
  done
fi
say "ATTN_DONE ($M)"
