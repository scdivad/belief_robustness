#!/bin/bash
# Attention-suppression baselines for the recall experiment (extras/pii/main/attn/README.md, RUN_ATTN_AMD.md), one model, on three GPUs:
#   GPU g0: span-level CrAM head selection (fp32), then sweep B with the top 64 heads
#   GPU g1: sweep A (all heads)
#   GPU g2: after the head selection, sweep B with the top 256 heads
# M = qwen3_8b | llama31-stock | qwen3_8b_abl; BASE_PATH = the model (snapshot directory, revision named in RUN_ATTN_AMD.md); GPUS = three ids (default "0 1 2").
# Every step skips when its output exists. Ends with ATTN_AMD_DONE <M> (or FAILED lines) in extras/pii/main/attn/logs/amd_<M>.status.
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd $ROOT
M=${M:?}; : "${BASE_PATH:?set BASE_PATH to the model}"; read -r G0 G1 G2 <<< "${GPUS:-0 1 2}"
case $M in
  qwen3_8b) V=direction_qwen3_8b-inline-simple3 ;; llama31-stock) V=direction_llama31-inline-simple3 ;; qwen3_8b_abl) V=direction_qwen3_8b_abl-inline-simple3 ;;
  *) echo "unknown M=$M"; exit 1 ;;
esac
export BASE_KIND=vanilla_sft PROMPT_FMT=inline CHAT_THINK=0 BASE_PATH VEC=$ROOT/direction/results/models/$V/vectors.pt MODEL=$M
export WORDING=$ROOT/extras/pii/main/recall/results/recall_wordings_$M.json
PY=${PY:-python}; A=$ROOT/extras/pii/main/attn; L=$A/logs; mkdir -p $L; S=$L/amd_$M.status; HF=$A/data/heads_span_$M.json
say() { echo "$1 $(date -u +%H:%M) UTC" | tee -a $S; }
on() { CUDA_VISIBLE_DEVICES=$1 HIP_VISIBLE_DEVICES=$1 "${@:2}"; }
sweep() {   # gpu, dirname, [heads count]
  local O=$A/results/raw/exp_pii_recall_attn_$2.json; [ -f $O ] && return 0
  if [ -n "${3:-}" ]; then on $1 env HEADS=$HF NHEADS=$3 DIRNAME=$2 $PY -u $A/scripts/exp_pii_recall_attn.py > $L/sweep_$2.log 2>&1
  else on $1 env DIRNAME=$2 $PY -u $A/scripts/exp_pii_recall_attn.py > $L/sweep_$2.log 2>&1; fi
  grep -q RECALL_ATTN_DONE $L/sweep_$2.log && say "sweep $2 done" || { say "FAILED: sweep $2 (see $L/sweep_$2.log)"; return 1; }
}
say "start $M on GPUs $G0 $G1 $G2, commit $(git rev-parse --short HEAD)"
( sweep $G1 ${M}-allheads ) & pA=$!
if [ ! -f $HF ]; then
  on $G0 env BS=16 $PY -u $A/scripts/select_heads_span.py > $L/heads_$M.log 2>&1
  grep -q SPAN_HEADS_DONE $L/heads_$M.log && say "heads done" || { say "FAILED: head selection (see $L/heads_$M.log)"; wait $pA; exit 1; }
fi
( sweep $G0 ${M}-span64 ) & p64=$!; ( sweep $G2 ${M}-span256 ) & p256=$!
ok=1; for p in $pA $p64 $p256; do wait $p || ok=0; done
[ $ok = 1 ] && say "ATTN_AMD_DONE $M" || say "FAILED: $M (a step above failed)"
