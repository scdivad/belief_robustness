#!/bin/bash
# Attention-suppression baselines for the recall experiment (extras/pii/main/attn/README.md, RUN_ATTN_AMD.md, RUN_GEMMA3.md), one model, on three GPUs:
#   GPU g0: span-level CrAM head selection (fp32), then sweep B with the first count of NHS
#   GPU g1: sweep A (all heads), then sweep C with CrAM's QA head lists (NQ, TriviaQA) when the model's lists exist (cram/data/heads)
#   GPU g2: after the head selection, sweep B with the second count of NHS
# then the stricter readability tests (exp_pii_read_strict.py) for the direction and for every sweep, spread over the three GPUs.
# M = qwen3_8b | llama31-stock | qwen3_8b_abl | gemma3_4b; BASE_PATH = the model; GPUS = three ids (default "0 1 2").
# NHS: the two span head counts (default "64 256"; for Gemma-3-4B, 272 heads, "17 68": the same shares of the model's heads).
# C uses CrAM's counts (894 NQ, 506 TriviaQA), as shares of the model's heads when it has fewer than 1,024 (Gemma: 237, 134).
# Every step skips when its output exists. Ends with ATTN_AMD_DONE <M> (or FAILED lines) in extras/pii/main/attn/logs/amd_<M>.status.
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd $ROOT
M=${M:?}; : "${BASE_PATH:?set BASE_PATH to the model}"; read -r G0 G1 G2 <<< "${GPUS:-0 1 2}"
case $M in
  qwen3_8b) V=direction_qwen3_8b-inline-simple3; CH=qwen3_8b-inline ;; llama31-stock) V=direction_llama31-inline-simple3; CH=llama31-inline ;;
  qwen3_8b_abl) V=direction_qwen3_8b_abl-inline-simple3; CH="" ;; gemma3_4b) V=direction_gemma3_4b-inline-simple3; CH=gemma3_4b-inline ;;
  *) echo "unknown M=$M"; exit 1 ;;
esac
[ $M = gemma3_4b ] && NHS=${NHS:-"17 68"} || NHS=${NHS:-"64 256"}; read -r N1 N2 <<< "$NHS"
export BASE_KIND=vanilla_sft PROMPT_FMT=inline CHAT_THINK=0 BASE_PATH VEC=$ROOT/direction/results/models/$V/vectors.pt MODEL=$M
export WORDING=$ROOT/extras/pii/main/recall/results/recall_wordings_$M.json
PY=${PY:-python}; A=$ROOT/extras/pii/main/attn; L=$A/logs; mkdir -p $L; S=$L/amd_$M.status; HF=$A/data/heads_span_$M.json
say() { echo "$1 $(date -u +%H:%M) UTC" | tee -a $S; }
on() { CUDA_VISIBLE_DEVICES=$1 HIP_VISIBLE_DEVICES=$1 "${@:2}"; }
sweep() {   # gpu, dirname, [heads file, count]
  local O=$A/results/raw/exp_pii_recall_attn_$2.json; [ -f $O ] && return 0
  if [ -n "${3:-}" ]; then on $1 env HEADS=$3 NHEADS=$4 DIRNAME=$2 $PY -u $A/scripts/exp_pii_recall_attn.py > $L/sweep_$2.log 2>&1
  else on $1 env DIRNAME=$2 $PY -u $A/scripts/exp_pii_recall_attn.py > $L/sweep_$2.log 2>&1; fi
  grep -q RECALL_ATTN_DONE $L/sweep_$2.log && say "sweep $2 done" || { say "FAILED: sweep $2 (see $L/sweep_$2.log)"; return 1; }
}
strict() {  # gpu, method (direction | the sweep's suffix)
  local O=$A/results/raw/exp_pii_read_strict_$M-$2.json; [ -f $O ] && return 0
  on $1 env METHOD=$2 $PY -u $A/scripts/exp_pii_read_strict.py > $L/read_strict_$M-$2.log 2>&1
  grep -q READ_STRICT_DONE $L/read_strict_$M-$2.log && say "strict $2 done" || { say "FAILED: strict $2 (see $L/read_strict_$M-$2.log)"; return 1; }
}
nh_of() { $PY -c "import json; n = len(json.load(open('$1'))); print(round($2 * n / 1024) if n < 1024 else $2)"; }
say "start $M on GPUs $G0 $G1 $G2, commit $(git rev-parse --short HEAD), span head counts $N1 $N2"
(
  sweep $G1 ${M}-allheads || exit 1
  for x in "nq 894" "trivia 506"; do set -- $x; F=$ROOT/cram/data/heads/heads_scores_mean_$1_$CH.json
    if [ -n "$CH" ] && [ -f $F ]; then n=$(nh_of $F $2); sweep $G1 ${M}-cram$1$n $F $n || exit 1; else say "no CrAM $1 head list for $M: sweep C ($1) skipped"; fi
  done
) & pA=$!
if [ ! -f $HF ]; then
  on $G0 env BS=16 $PY -u $A/scripts/select_heads_span.py > $L/heads_$M.log 2>&1
  grep -q SPAN_HEADS_DONE $L/heads_$M.log && say "heads done" || { say "FAILED: head selection (see $L/heads_$M.log)"; wait $pA; exit 1; }
fi
( sweep $G0 ${M}-span$N1 $HF $N1 && strict $G0 direction ) & p1=$!; ( sweep $G2 ${M}-span$N2 $HF $N2 ) & p2=$!
ok=1; for p in $pA $p1 $p2; do wait $p || ok=0; done
[ $ok = 1 ] || { say "FAILED: $M (a sweep above failed)"; exit 1; }
meths=(allheads span$N1 span$N2); for f in $A/results/raw/exp_pii_recall_attn_${M}-cram*.json; do [ -f $f ] && [[ $f != *-fine.json ]] && meths+=($(basename $f .json | sed "s/^exp_pii_recall_attn_${M}-//")); done
G=($G0 $G1 $G2); pids=()
for i in "${!meths[@]}"; do ( strict ${G[$((i % 3))]} ${meths[$i]} ) & pids+=($!); [ $(( (i + 1) % 3 )) = 0 ] && { for p in "${pids[@]}"; do wait $p || ok=0; done; pids=(); }; done
for p in "${pids[@]}"; do wait $p || ok=0; done
[ $ok = 1 ] && say "ATTN_AMD_DONE $M" || say "FAILED: $M (a step above failed)"
