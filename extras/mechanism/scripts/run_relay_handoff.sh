#!/bin/bash
# The relay experiments of 2026-11-22 on one GPU, no scheduler assumptions (RUN_RELAY_EXPERIMENTS.md at the repository root explains them).
# Steps, each skipped if its output already exists, so a run that died can be restarted with the same command:
#   0  smoke: exp_relay_scaling.py on 4 prompts, 2 strengths (about 2 min)
#   1  exp_relay_scaling.py: the 22 relay heads' output change against strength, 4 directions (released and new, inline and tool-result layout)
#   2  the circuit search (RAMEN: circuit_search solvers, sufficiency then pruning) for the new directions' own head cores, inline and tool-result
#   3  exp_head_bias.py: the fixed-bias replacement test on the released and the new inline direction (hp22, and the new direction's own core)
#   4  head-routed benchmarks (cram_eval.py with HEAD_SET), inline: the new direction through hp22, its own core and random heads; the released through hp22
# Needs: the circuit_search repository cloned at extras/mechanism/external/circuit_search (step 2 only; steps 3 and 4 on the new core wait for it).
# Measured on an A100 40 GB (released direction, 2026-10): one search 7 min, one prune 2 min, exp_head_bias 2 min; one head-routed benchmark run
# is about twice a direction benchmark (about 30 min on an A100, 16 on an H100). Whole script: about 2 h on an H100, 3 to 4 h on an A100.
set -eo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); cd $ROOT; mkdir -p logs
export MODEL=llama31 PROMPT_FMT=inline PY=${PY:-python}; source env.sh   # BASE_PATH, BASE_KIND, the folders; PROMPT_FMT is overridden per call below
MECH=$ROOT/extras/mechanism; SC=$MECH/scripts; RAW=$MECH/results/raw; SETS=$MECH/data/circuit; mkdir -p $RAW $MECH/results/head_routed_simplify
M=$ROOT/direction/results/models
declare -A VEC=([inline-released]=$M/direction_llama31-inline/vectors.pt [inline-new]=$M/direction_llama31-inline-simple2/vectors.pt
                [ipython-released]=$M/direction_llama31-ipython/vectors.pt [ipython-new]=$M/direction_llama31-ipython-simple2/vectors.pt)
for k in "${!VEC[@]}"; do [ -f ${VEC[$k]} ] || { echo "missing ${VEC[$k]}"; exit 1; }; done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "commit $(git rev-parse --short HEAD 2>/dev/null)"
run() {   # run <marker> <log> <command...>: skip when the log already ends with the marker
  local marker=$1 log=$2; shift 2
  if [ -f $log ] && grep -q "$marker" $log; then echo "   (done already: $log)"; return 0; fi
  "$@" > $log 2>&1 || { echo "FAILED: $log"; tail -n 30 $log; exit 1; }
  grep -q "$marker" $log || { echo "FAILED (no $marker): $log"; tail -n 30 $log; exit 1; }
}

echo "== 0. smoke $(date -u +%H:%M:%S)"
run RELAY_SCALING_DONE logs/relay_smoke.log env PROMPT_FMT=inline VEC=${VEC[inline-new]} LIMIT=4 SCALES=0.5,1 BS=4 LABEL=_smoke $PY -u $SC/exp_relay_scaling.py
grep -A4 "^| strength" logs/relay_smoke.log | cut -c1-160

echo "== 1. relay heads against strength $(date -u +%H:%M:%S)"
for cell in inline ipython; do for which in released new; do
  run RELAY_SCALING_DONE logs/relay_scaling_llama31-$cell-$which.log env PROMPT_FMT=$cell VEC=${VEC[$cell-$which]} LABEL=_llama31-$cell-$which $PY -u $SC/exp_relay_scaling.py
  echo "-- $cell $which"; grep -A10 "^| strength" logs/relay_scaling_llama31-$cell-$which.log | cut -c1-160
done; done

echo "== 2. circuit search for the new directions $(date -u +%H:%M:%S)"
if [ -d $MECH/external/circuit_search/solvers ]; then
  for cell in inline ipython; do
    run CIRCUIT_DONE logs/circuit_new_$cell.log env PROMPT_FMT=$cell VEC=${VEC[$cell-new]} UNITS=heads READOUT=kl SOLVER=mtswap_suff SINGLES=1 LABEL=_new_${cell}_heads_kl_suff $PY -u $SC/circuit_direction.py
    run CIRCUIT_DONE logs/circuit_new_${cell}_prune.log env PROMPT_FMT=$cell VEC=${VEC[$cell-new]} UNITS=heads READOUT=kl SOLVER=none PRUNE=1 START=$RAW/circuit_direction_new_${cell}_heads_kl_suff.json LABEL=_new_${cell}_prune $PY -u $SC/circuit_direction.py
    $PY - "$RAW/circuit_direction_new_${cell}_prune.json" "$SETS/hp_new_$cell.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1])); json.dump({"names": r["names"], "n": len(r["names"]), "source": "circuit_direction prune run on the simplified-recipe direction, 2026-11"}, open(sys.argv[2], "w"), indent=1)
print("core of the new direction:", len(r["names"]), "heads:", " ".join(r["names"]))
EOF
    grep -E "solver mtswap_suff done|S: primary|before pruning|layer profile|random sets|leave-one-out" logs/circuit_new_$cell.log logs/circuit_new_${cell}_prune.log | cut -c1-220
    $PY - "$SETS/hp22.json" "$SETS/hp_new_$cell.json" <<'EOF'
import json, sys
a, b = (set(json.load(open(f))["names"]) for f in sys.argv[1:3]); print(f"overlap with hp22: {len(a & b)} of {len(b)} ({sorted(a & b)}); L18H24 in the new core: {'L18H24' in b}")
EOF
  done
  echo "== 2b. the released core hp22 scored as a set on the new directions, and the search on the stance (margin) readout $(date -u +%H:%M:%S)"
  for cell in inline ipython; do   # f_kl and f_margin of hp22 for the new direction: does the letter decision still pass through the released relay?
    run CIRCUIT_DONE logs/circuit_new_${cell}_hp22score.log env PROMPT_FMT=$cell VEC=${VEC[$cell-new]} UNITS=heads READOUT=kl SOLVER=none PRUNE=0 START=$SETS/hp22.json LABEL=_new_${cell}_hp22score $PY -u $SC/circuit_direction.py
    grep -E "start set|S: primary|random sets" logs/circuit_new_${cell}_hp22score.log | cut -c1-220
  done
  run CIRCUIT_DONE logs/circuit_new_inline_margin.log env PROMPT_FMT=inline VEC=${VEC[inline-new]} UNITS=heads READOUT=margin SOLVER=mtswap_suff SINGLES=1 LABEL=_new_inline_heads_margin_suff $PY -u $SC/circuit_direction.py
  grep -E "solver mtswap_suff done|S: primary|layer profile|random sets" logs/circuit_new_inline_margin.log | cut -c1-220
else
  echo "circuit_search not cloned at extras/mechanism/external/circuit_search: step 2 skipped (and the own-core parts of steps 3 and 4)"
fi

echo "== 3. fixed-bias replacement (exp_head_bias), inline $(date -u +%H:%M:%S)"
run HEADBIAS_DONE logs/head_bias_llama31-inline-released_hp22.log env PROMPT_FMT=inline VEC=${VEC[inline-released]} HEAD_SET=$SETS/hp22.json LABEL=_llama31-inline-released_hp22 $PY -u $SC/exp_head_bias.py
run HEADBIAS_DONE logs/head_bias_llama31-inline-new_hp22.log env PROMPT_FMT=inline VEC=${VEC[inline-new]} HEAD_SET=$SETS/hp22.json LABEL=_llama31-inline-new_hp22 $PY -u $SC/exp_head_bias.py
[ -f $SETS/hp_new_inline.json ] && run HEADBIAS_DONE logs/head_bias_llama31-inline-new_own.log env PROMPT_FMT=inline VEC=${VEC[inline-new]} HEAD_SET=$SETS/hp_new_inline.json LABEL=_llama31-inline-new_own $PY -u $SC/exp_head_bias.py
for f in logs/head_bias_*.log; do echo "-- $f"; grep -A8 "^| condition" $f | cut -c1-160; done

echo "== 4. head-routed benchmarks, inline $(date -u +%H:%M:%S)"
routed() {   # routed <set name> <direction key> <RUN_NAME>
  local set=$1 key=$2 rn=$3 out=$MECH/results/head_routed_simplify/${set}_$key
  [ -f $SETS/$set.json ] || { echo "   no $set.json, skipped"; return 0; }
  mkdir -p $out
  if [ -f $out/cram_trivia_direction__g_lowonly_${rn}_inline.json ]; then echo "   (done already: $out)"; return 0; fi
  PROMPT_FMT=inline RUN_NAME=$rn DIR_VEC=${VEC[$key]} HEAD_SET=$SETS/$set.json METHODS=direction HEADS_TAG=llama31-inline RAW_DIR=$out LOG_TAG=_$set \
    bash $ROOT/cram/scripts/04_eval_cram.sh || { echo "FAILED: routed $set $key"; tail -n 30 logs/${rn}_cram_*_$set.log; exit 1; }
  for f in logs/${rn}_cram_*_inline_$set.log; do grep -E "^(nq|trivia) " $f | cut -c1-200 || true; done
}
routed hp22 inline-new llama31-inline-simple2
routed hprand43 inline-new llama31-inline-simple2
routed hp_new_inline inline-new llama31-inline-simple2
routed hp22 inline-released llama31-inline-released1bos
echo "== 5. content or verdict at the relay heads (exp_relay_content.py), inline, new and released directions $(date -u +%H:%M:%S)"
for which in new released; do
  run RELAY_CONTENT_DONE logs/relay_content_llama31-inline-$which.log env PROMPT_FMT=inline VEC=${VEC[inline-$which]} LABEL=_llama31-inline-$which $PY -u $SC/exp_relay_content.py
  echo "-- $which"; grep -A5 "^| source" logs/relay_content_llama31-inline-$which.log | cut -c1-200
done
echo "== 6. where the text becomes a side at the question positions (exp_question_content.py), inline, new and released directions $(date -u +%H:%M:%S)"
for which in new released; do
  run QUESTION_CONTENT_DONE logs/question_content_llama31-inline-$which.log env PROMPT_FMT=inline VEC=${VEC[inline-$which]} LABEL=_llama31-inline-$which $PY -u $SC/exp_question_content.py
  echo "-- $which"; grep -E "^\| (1|6|9|12|16|20|24|32) \|" logs/question_content_llama31-inline-$which.log | cut -c1-200
done
echo "== 7. removal or transformation at the question positions (exp_question_removal.py), and the natural-cue test (exp_relay_cues.py), inline $(date -u +%H:%M:%S)"
for which in new released; do
  run QUESTION_REMOVAL_DONE logs/question_removal_llama31-inline-$which.log env PROMPT_FMT=inline VEC=${VEC[inline-$which]} LABEL=_llama31-inline-$which $PY -u $SC/exp_question_removal.py
  echo "-- removal, $which"; grep -E "^\| (2|5|8|10|12|14|15|18|24|32) \|" logs/question_removal_llama31-inline-$which.log | cut -c1-200
done
for which in new released; do
  run RELAY_CUES_DONE logs/relay_cues_llama31-inline-$which.log env PROMPT_FMT=inline VEC=${VEC[inline-$which]} LABEL=_llama31-inline-$which $PY -u $SC/exp_relay_cues.py
  echo "-- cues, $which"; grep -A8 "^| condition" logs/relay_cues_llama31-inline-$which.log | cut -c1-200
done
echo "== 8. the common shift at the question positions (exp_common_shift.py): what it is, and the direction without it, inline $(date -u +%H:%M:%S)"
for which in new released; do
  run COMMON_SHIFT_DONE logs/common_shift_llama31-inline-$which.log env PROMPT_FMT=inline VEC=${VEC[inline-$which]} LABEL=_llama31-inline-$which $PY -u $SC/exp_common_shift.py
  echo "-- common shift, $which"; grep -E "^\| (1|5|10|14|15|18|24|32) \|" logs/common_shift_llama31-inline-$which.log | cut -c1-220
  grep -A4 "^| condition" logs/common_shift_llama31-inline-$which.log | cut -c1-220; grep "^share of the pull remaining with" logs/common_shift_llama31-inline-$which.log
done
echo "RELAY_HANDOFF_DONE $(date -u +%H:%M:%S)"
