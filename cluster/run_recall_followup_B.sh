#!/bin/bash
# Follow-up B (extras/pii/RECALL_FOLLOWUP_PLAN.md) for one model: choose the test wording on dev, then the Stage 3 sweep with it (b 0.25 to 5),
# then the analysis (pre-registered and conditional; raw and above guess). M = llama31-abliterated | llama31-stock | qwen3_8b | qwen3_8b_abl.
# Each step is skipped when its output exists; the first failure stops the run with a FAILED line in logs/recall_fB_<M>.status.
set -u
cd "$(dirname "$0")/.." || exit 1
R=$(pwd); M=${M:?}; HUB=/share/huggingface/transformers/hub; D=$R/direction/results/models
case $M in
  llama31-abliterated) BP=$HOME/models/llama31-8b-abliterated-stocktok; V=$D/direction_llama31abl-inline-simple3/vectors.pt ;;
  llama31-stock)       BP=$HUB/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; V=$D/direction_llama31-inline-simple3/vectors.pt ;;
  qwen3_8b)            BP=$HUB/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218; V=$D/direction_qwen3_8b-inline-simple3/vectors.pt ;;
  qwen3_8b_abl)        BP=$HUB/models--huihui-ai--Huihui-Qwen3-8B-abliterated-v2/snapshots/7d89db76029281fd8f3e6698a8e30738608105a9; V=$D/direction_qwen3_8b_abl-inline-simple3/vectors.pt ;;
  gemma3_4b)           BP=${GEMMA_TEXT:-$HOME/models/gemma-3-4b-it-text}; V=$D/direction_gemma3_4b-inline-simple3/vectors.pt ;;
  *) echo "unknown M=$M"; exit 1 ;;
esac
export HF_HOME=${HF_HOME:-/share/huggingface/transformers} HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} BASE_KIND=vanilla_sft PROMPT_FMT=inline CHAT_THINK=0 BASE_PATH=$BP VEC=$V MODEL=$M
L=$R/logs; S=$L/recall_fB_$M.status; cd $R/extras/pii/main
say() { echo "$1 $(date -u +%H:%M) UTC" | tee -a $S; }
fail() { say "FAILED: $1"; tail -20 "$2"; exit 1; }
say "start B: $M on GPU ${CUDA_VISIBLE_DEVICES:-?}, commit $(git rev-parse --short HEAD)"
W=recall/results/recall_wordings_$M.json
[ -f $W ] || { python recall/scripts/exp_pii_recall_wording.py > $L/recall_fB_${M}_wording.log 2>&1 || fail "wording screen" $L/recall_fB_${M}_wording.log; }
grep -E "^\| |WORDING_DONE" $L/recall_fB_${M}_wording.log >> $S; say "step 1 done: wordings frozen"
O=recall/results/raw/exp_pii_recall3_${M}-simple3-wB.json
BETAS=0.25,0.5,0.75,1,1.25,1.5,1.6,1.7,1.8,1.9,2,2.1,2.2,2.3,2.4,2.5,2.6,2.7,2.8,3,3.25,3.5,3.75,4,4.25,4.5,4.75,5
[ -f $O ] || { WORDING=$W BETAS=$BETAS DIRNAME=${M}-simple3-wB python recall/scripts/exp_pii_recall3.py > $L/recall_fB_${M}_sweep.log 2>&1 || fail "sweep" $L/recall_fB_${M}_sweep.log; }
say "step 2 done: sweep"
for c in "" 1; do for g in "" 1; do
  tg=_${M}-wB${c:+-conditional}${g:+-guess}
  COND=$c GUESS=$g FIGTAG=$tg python -I recall/scripts/exp_pii_recall3_eval.py ${M}-simple3-wB > $L/recall_fB_${M}_eval$tg.log 2>&1 || fail "analysis $tg" $L/recall_fB_${M}_eval$tg.log
done; done
grep -h -E "^b\* |^\| four types pooled|^\| known_for" $L/recall_fB_${M}_eval_${M}-wB-guess.log $L/recall_fB_${M}_eval_${M}-wB-conditional-guess.log | cut -c1-200 >> $S
say "RECALL_FB_DONE ($M)"
