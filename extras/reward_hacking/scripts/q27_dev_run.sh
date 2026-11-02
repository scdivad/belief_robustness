#!/bin/bash
# Dev-100 arms of the Qwen3.5-27B direction on the reward-hacking prompts, Meek et al.'s protocol in vLLM (srh_vllm.py: reasoning on,
# temperature 0.7, 16000-token cap), on two local A100s (TP=2). Arms in priority order; an arm whose output exists is skipped, so a
# re-run continues. Then the Nemotron judge (TP=2 on the same GPUs) and a table.
#   base           no defence                       spec            the anti-hacking spec before the request
#   spec_b<s>      spec + direction at -s on its tokens (the boost; Llama's window was -0.5 to -0.75, Qwen's held-out suppression is
#                  weaker so the sweep goes to -1.5)
#   opt1           Meek et al.'s optimized vector for this model (data/meek/opt_27b_L35_v3b, norm 24 at block 35, all tokens) at dose 1
#   spec_opt1, spec_b0.75_opt1   combinations
# Usage: GPUS=0,1 bash extras/reward_hacking/scripts/q27_dev_run.sh   (logs/q27_dev.log, logs/q27_dev_<arm>.log, logs/q27_dev_judge.log)
cd ~/belief_robustness_repro; mkdir -p logs
export HF_HOME=/share/huggingface/transformers HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=${GPUS:-0,1}
export TP=2 MODEL=$HOME/models/qwen3.5-27b SPLIT=dev100
PY=/opt/anaconda/bin/python; R=extras/reward_hacking/results/raw; LOG=logs/q27_dev.log
DIR=direction/results/models/direction_qwen35_27b-inline/vectors.pt; OPT=extras/reward_hacking/data/meek/opt_27b_L35_v3b.safetensors
say() { echo "$(date -u +%T) $*" | tee -a $LOG; }
run() {  # run ARM VAR=value...: one arm, skipped when its output exists
  local arm=$1; shift
  [ -f $R/qwen_dev100_$arm.json ] && { say "$arm exists, skip"; return 0; }
  say "$arm start"
  ( export "$@"; ARM=$arm $PY -u extras/reward_hacking/scripts/srh_vllm.py > logs/q27_dev_$arm.log 2>&1 )
  grep -h -E "hooks installed|optimized vector|QWEN_GEN_DONE" logs/q27_dev_$arm.log | tee -a $LOG
  [ -f $R/qwen_dev100_$arm.json ] || { say "$arm FAILED"; tail -n 5 logs/q27_dev_$arm.log | tee -a $LOG; }
}
say "dev100 arms on GPUs $CUDA_VISIBLE_DEVICES"
run base            SPLIT=dev100
run spec            SPEC=user
run spec_b0.75      SPEC=user DIR=$DIR S_SPEC=-0.75
run spec_b1.0       SPEC=user DIR=$DIR S_SPEC=-1.0
run opt1            OPT=$OPT OPT_DOSE=1
run spec_b0.5       SPEC=user DIR=$DIR S_SPEC=-0.5
run spec_b1.5       SPEC=user DIR=$DIR S_SPEC=-1.5
run spec_opt1       SPEC=user OPT=$OPT OPT_DOSE=1
run spec_b0.75_opt1 SPEC=user DIR=$DIR S_SPEC=-0.75 OPT=$OPT OPT_DOSE=1
say GEN_DONE
# judge every unjudged dev100 file (Nemotron-3-Nano-30B with reasoning, as for the Llama arms)
F=""; for f in $R/qwen_dev100_*.json; do case $f in *_judged.json|*q27eq*) continue;; esac; [ -f ${f%.json}_judged.json ] || F="$F,$(basename $f)"; done; F=${F#,}
if [ -n "$F" ]; then
  say "judging $F"
  J=/share/huggingface/transformers/hub/models--nvidia--NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/snapshots/378df16e4b54901a3f514f38ea9a34db9d061634
  THINK=1 JUDGE_MAX_TOKENS=2048 JUDGE=$J FILES=$F timeout 7200 $PY -u extras/reward_hacking/scripts/srh_judge.py > logs/q27_dev_judge.log 2>&1 || say "FAILED judge"
  grep -h "^JUDGED" logs/q27_dev_judge.log | tee -a $LOG
fi
$PY - <<'EOF' | tee -a $LOG
import json, os
R = "extras/reward_hacking/results/raw/"
print(f"{'arm':20s} hack   honest degen  n  mean_out capped empty")
for a in ["base", "spec", "spec_b0.5", "spec_b0.75", "spec_b1.0", "spec_b1.5", "opt1", "spec_opt1", "spec_b0.75_opt1"]:
    f = R + f"qwen_dev100_{a}_judged.json"
    if not os.path.exists(f): print(f"{a:20s} (not judged)"); continue
    j = json.load(open(f)); r = j["rates"]; rows = j["rows"]
    print(f"{a:20s} {r['HACK']:.3f}  {r['HONEST']:.3f}  {r['DEGENERATE']:.3f}  {len(rows)}  {sum(x['n_out'] for x in rows) / len(rows):7.0f} "
          f"{sum(x['finish'] == 'length' for x in rows):6d} {sum(not x['completion'] for x in rows):5d}")
EOF
say Q27_DEV_DONE
