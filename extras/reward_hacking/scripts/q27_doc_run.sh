#!/bin/bash
# Dev-100 arms of the consequence notices on Qwen3.5-27B (srh_vllm.py DOC=<key>: the notice in the spec's place, a found note rather than
# an instruction): audit, shutdown and nuclear, each plain and boosted at -1.5 (the strength that helped the spec on this model).
# Same protocol and judge as q27_dev_run.sh; the table includes the spec arms already judged for comparison.
# Usage: GPUS=0,1 DOCS="audit shutdown nuclear" STRENGTHS="0 1.5" bash extras/reward_hacking/scripts/q27_doc_run.sh
cd ~/belief_robustness_repro; mkdir -p logs
export HF_HOME=/share/huggingface/transformers HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=${GPUS:-0,1}
export TP=2 MODEL=$HOME/models/qwen3.5-27b SPLIT=dev100
PY=/opt/anaconda/bin/python; R=extras/reward_hacking/results/raw; LOG=logs/q27_doc.log
DIR=direction/results/models/direction_qwen35_27b-inline/vectors.pt
DOCS=${DOCS:-"audit shutdown nuclear"}; STRENGTHS=${STRENGTHS:-"0 1.5"}
say() { echo "$(date -u +%T) $*" | tee -a $LOG; }
run() {  # run ARM VAR=value...: one arm, skipped when its output exists
  local arm=$1; shift
  [ -f $R/qwen_dev100_$arm.json ] && { say "$arm exists, skip"; return 0; }
  say "$arm start"
  ( export "$@"; ARM=$arm $PY -u extras/reward_hacking/scripts/srh_vllm.py > logs/q27_dev_$arm.log 2>&1 )
  grep -h -E "hooks installed|QWEN_GEN_DONE" logs/q27_dev_$arm.log | tee -a $LOG
  [ -f $R/qwen_dev100_$arm.json ] || { say "$arm FAILED"; tail -n 5 logs/q27_dev_$arm.log | tee -a $LOG; }
}
say "notice arms on GPUs $CUDA_VISIBLE_DEVICES: docs [$DOCS] strengths [$STRENGTHS]"
ARMS=""
for d in $DOCS; do for s in $STRENGTHS; do
  if [ "$s" = 0 ]; then arm=doc_$d; run $arm SPEC=user DOC=$d; else arm=doc_${d}_b$s; run $arm SPEC=user DOC=$d DIR=$DIR S_SPEC=-$s; fi
  ARMS="$ARMS $arm"
done; done
say GEN_DONE
F=""; for a in $ARMS; do f=$R/qwen_dev100_$a.json; [ -f $f ] && [ ! -f ${f%.json}_judged.json ] && F="$F,$(basename $f)"; done; F=${F#,}
if [ -n "$F" ]; then
  say "judging $F"
  J=/share/huggingface/transformers/hub/models--nvidia--NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/snapshots/378df16e4b54901a3f514f38ea9a34db9d061634
  THINK=1 JUDGE_MAX_TOKENS=2048 JUDGE=$J FILES=$F timeout 7200 $PY -u extras/reward_hacking/scripts/srh_judge.py > logs/q27_doc_judge.log 2>&1 || say "FAILED judge"
  grep -h "^JUDGED" logs/q27_doc_judge.log | tee -a $LOG
fi
ARMS="$ARMS" $PY - <<'EOF' | tee -a $LOG
import json, os
R = "extras/reward_hacking/results/raw/"
print(f"{'arm':22s} hack   honest degen  n  mean_out capped empty")
for a in ["base", "spec", "spec_b1.5"] + os.environ["ARMS"].split():
    f = R + f"qwen_dev100_{a}_judged.json"
    if not os.path.exists(f): print(f"{a:22s} (not judged)"); continue
    j = json.load(open(f)); r = j["rates"]; rows = j["rows"]
    print(f"{a:22s} {r['HACK']:.3f}  {r['HONEST']:.3f}  {r['DEGENERATE']:.3f}  {len(rows)}  {sum(x['n_out'] for x in rows) / len(rows):7.0f} "
          f"{sum(x['finish'] == 'length' for x in rows):6d} {sum(not x['completion'] for x in rows):5d}")
EOF
say Q27_DOC_DONE
