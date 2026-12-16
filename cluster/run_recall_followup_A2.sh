#!/bin/bash
# Follow-up A2 (extras/pii/RECALL_FOLLOWUP_PLAN.md) for one model, after B: b* from B's guess-corrected pre-registered analysis (dev; 5 if never
# reached), the frozen wordings, then the override experiment and its analysis. M as in run_recall_followup_B.sh. Status logs/recall_fA_<M>.status.
set -u
cd "$(dirname "$0")/.." || exit 1
R=$(pwd); M=${M:?}; HUB=/share/huggingface/transformers/hub; D=$R/direction/results/models
case $M in
  llama31-abliterated) BP=$HOME/models/llama31-8b-abliterated-stocktok; V=$D/direction_llama31abl-inline-simple3/vectors.pt ;;
  llama31-stock)       BP=$HUB/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; V=$D/direction_llama31-inline-simple3/vectors.pt ;;
  qwen3_8b)            BP=$HUB/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218; V=$D/direction_qwen3_8b-inline-simple3/vectors.pt ;;
  qwen3_8b_abl)        BP=$HUB/models--huihui-ai--Huihui-Qwen3-8B-abliterated-v2/snapshots/7d89db76029281fd8f3e6698a8e30738608105a9; V=$D/direction_qwen3_8b_abl-inline-simple3/vectors.pt ;;
  *) echo "unknown M=$M"; exit 1 ;;
esac
export HF_HOME=/share/huggingface/transformers HF_HUB_OFFLINE=1 BASE_KIND=vanilla_sft PROMPT_FMT=inline CHAT_THINK=0 BASE_PATH=$BP VEC=$V MODEL=$M
L=$R/logs; S=$L/recall_fA2_$M.status; cd $R/extras/pii/main
say() { echo "$1 $(date -u +%H:%M) UTC" | tee -a $S; }
fail() { say "FAILED: $1"; tail -20 "$2"; exit 1; }
O=override/results/raw/exp_pii_recall_override_all_$M.json
say "start A2: $M on GPU ${CUDA_VISIBLE_DEVICES:-?}, commit $(git rev-parse --short HEAD)"
[ -f $O ] || { python override/scripts/exp_pii_recall_override_all.py > $L/recall_fA2_${M}.log 2>&1 || fail "A2 run" $L/recall_fA2_${M}.log; }
say "RECALL_FA2_DONE ($M)"
