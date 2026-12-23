#!/bin/bash
# Gemma-3-4B-it, every experiment (RUN_GEMMA3.md), on four GPUs. Chains the existing runners:
#   0. the text-only checkpoint (cluster/make_gemma3_text.py; checked against the full model, logits identical in fp32)      CPU or g0
#   g0: 1. the simple3 direction, knowledge filter and Stage 3 sweep (cluster/run_recall_qwen_cell.sh, VARIANT=gemma3_4b)
#       2. Follow-up B: test wordings on dev, the sweep with them (cluster/run_recall_followup_B.sh, M=gemma3_4b)
#   g1, g2: CrAM's head selection for Gemma (NQ, TriviaQA; fp32), in parallel with 1; then, once the direction exists, the CrAM benchmark
#       (cluster/run_cram_qwen.sh, M=gemma3_4b: no defence, CrAM, direction on NQ and TriviaQA; CrAM's head counts as shares of 272 heads)
#   after 2 and the head lists: 3. the attention baselines with the strict readability tests (cluster/run_attn_amd.sh, M=gemma3_4b) on g0 g3 g3
# GEMMA_SRC = google/gemma-3-4b-it (id or snapshot); GEMMA_TEXT = where the text-only checkpoint goes (default $HOME/models/gemma-3-4b-it-text);
# GPUS = four ids (default "0 1 2 3"). Every step resumes. Status: logs/gemma3.status (ends GEMMA3_DONE), plus each runner's own status file.
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd $ROOT; mkdir -p logs
read -r G0 G1 G2 G3 <<< "${GPUS:-0 1 2 3}"; PY=${PY:-python}
export GEMMA_TEXT=${GEMMA_TEXT:-$HOME/models/gemma-3-4b-it-text}; S=$ROOT/logs/gemma3.status
say() { echo "$1 $(date -u +%H:%M) UTC" | tee -a $S; }
on() { CUDA_VISIBLE_DEVICES=$1 HIP_VISIBLE_DEVICES=$1 "${@:2}"; }
say "start: Gemma-3-4B-it on GPUs $G0 $G1 $G2 $G3, commit $(git rev-parse --short HEAD)"
if [ ! -f $GEMMA_TEXT/config.json ]; then
  on $G0 $PY cluster/make_gemma3_text.py ${GEMMA_SRC:-google/gemma-3-4b-it} $GEMMA_TEXT > logs/gemma3_text.log 2>&1
  grep -q GEMMA3_TEXT_DONE logs/gemma3_text.log || { say "FAILED: text-only checkpoint (see logs/gemma3_text.log)"; exit 1; }
fi
grep -E "^T=" logs/gemma3_text.log 2>/dev/null | tee -a $S; say "step 0 done: text-only checkpoint at $GEMMA_TEXT"
export BASE_PATH=$GEMMA_TEXT
( on $G0 env VARIANT=gemma3_4b bash cluster/run_recall_qwen_cell.sh > logs/gemma3_cell.out 2>&1
  grep -q "RECALL_QWEN_DONE" logs/recall_qwen_gemma3_4b.status || { say "FAILED: direction / recall cell (see logs/recall_qwen_gemma3_4b.status)"; exit 1; }
  say "step 1 done: direction trained, filter, Stage 3"
  on $G0 env M=gemma3_4b GEMMA_TEXT=$GEMMA_TEXT bash cluster/run_recall_followup_B.sh > logs/gemma3_B.out 2>&1
  grep -q "RECALL_FB_DONE" logs/recall_fB_gemma3_4b.status || { say "FAILED: Follow-up B (see logs/recall_fB_gemma3_4b.status)"; exit 1; }
  say "step 2 done: Follow-up B" ) & pR=$!
( for x in "$G1 nq" "$G2 trivia"; do set -- $x
    F=cram/data/heads/heads_scores_mean_$2_gemma3_4b-inline.json; [ -f $F ] && continue
    ( on $1 env CRAM_MODEL=$GEMMA_TEXT MODEL_KIND=hf CHAT_THINK=0 PROMPT_FMT=inline DATASET=$2 TAG=gemma3_4b-inline N=40 DTYPE=fp32 CHECK=1 \
        $PY -u cram/scripts/find_heads.py > logs/gemma3_4b-inline-simple3_find_heads_$2.log 2>&1 ) & done; wait
  for d in nq trivia; do grep -q HEADS_DONE logs/gemma3_4b-inline-simple3_find_heads_$d.log 2>/dev/null || [ -f cram/data/heads/heads_scores_mean_${d}_gemma3_4b-inline.json ] || { say "FAILED: CrAM heads $d"; exit 1; }; done
  say "CrAM head lists done"
  until [ -f direction/results/models/direction_gemma3_4b-inline-simple3/vectors.pt ]; do kill -0 $pR 2>/dev/null || { say "FAILED: no direction (recall chain ended)"; exit 1; }; sleep 60; done
  GPUS="$G1 $G2" M=gemma3_4b bash cluster/run_cram_qwen.sh > logs/gemma3_cram.out 2>&1
  grep -q "CRAM_gemma3_4b_DONE" logs/cram_gemma3_4b.status || { say "FAILED: CrAM benchmark (see logs/cram_gemma3_4b.status)"; exit 1; }
  say "CrAM benchmark done" ) & pC=$!
wait $pR || { say "FAILED: recall chain"; wait $pC; exit 1; }
until ls cram/data/heads/heads_scores_mean_trivia_gemma3_4b-inline.json cram/data/heads/heads_scores_mean_nq_gemma3_4b-inline.json > /dev/null 2>&1; do kill -0 $pC 2>/dev/null || break; sleep 60; done
GPUS="$G0 $G3 $G3" M=gemma3_4b bash cluster/run_attn_amd.sh > logs/gemma3_attn.out 2>&1
grep -q "ATTN_AMD_DONE gemma3_4b" extras/pii/main/attn/logs/amd_gemma3_4b.status && say "step 3 done: attention baselines" || say "FAILED: attention baselines (see extras/pii/main/attn/logs/amd_gemma3_4b.status)"
wait $pC; ok=$?
# only this run's lines (the status file keeps earlier runs' lines)
tail -n +$(grep -n "^start:" $S | tail -1 | cut -d: -f1) $S | grep -q "FAILED" && say "finished with failures (above)" || say "GEMMA3_DONE"
