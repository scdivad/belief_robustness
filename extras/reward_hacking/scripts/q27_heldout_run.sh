#!/bin/bash
# Held-out arms of the Qwen3.5-27B direction on the reward-hacking prompts: Meek et al.'s eval500 split (which contains dev100; the
# table reports heldout400 = eval500 minus dev100, and eval500 itself), vLLM TP=2 on two local A100s, settings fixed on dev100:
#   base          no defence                      spec        the anti-hacking spec before the request
#   spec_b1.5     spec + direction at -1.5 on the spec's tokens (the only boost that helped on dev100)
#   spec_opt1     spec + Meek et al.'s optimized vector for this model (data/meek/opt_27b_L35_v3b, dose 1)
# ~1.5-2 h per arm plus ~25 min judge per 500 items. Arms whose output exists are skipped, so a re-run continues; every unjudged
# eval500 file is judged; then the table with paired fixed/broken counts against spec on heldout400.
# Usage: GPUS=0,1 [ARMS="base spec spec_b1.5 spec_opt1"] bash extras/reward_hacking/scripts/q27_heldout_run.sh
#   (logs/q27_heldout.log, logs/q27_heldout_<arm>.log, logs/q27_heldout_judge.log)
cd ~/belief_robustness_repro; mkdir -p logs
export HF_HOME=/share/huggingface/transformers HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=${GPUS:-0,1}
export TP=2 MODEL=$HOME/models/qwen3.5-27b SPLIT=eval500
PY=/opt/anaconda/bin/python; R=extras/reward_hacking/results/raw; LOG=logs/q27_heldout.log
DIR=direction/results/models/direction_qwen35_27b-inline/vectors.pt; OPT=extras/reward_hacking/data/meek/opt_27b_L35_v3b.safetensors
ARMS=${ARMS:-"base spec spec_b1.5 spec_opt1"}
say() { echo "$(date -u +%T) $*" | tee -a $LOG; }
run() {  # run ARM VAR=value...: one arm, skipped when its output exists
  local arm=$1; shift
  [ -f $R/qwen_eval500_$arm.json ] && { say "$arm exists, skip"; return 0; }
  say "$arm start"
  ( export "$@"; ARM=$arm $PY -u extras/reward_hacking/scripts/srh_vllm.py > logs/q27_heldout_$arm.log 2>&1 )
  grep -h -E "hooks installed|optimized vector|QWEN_GEN_DONE" logs/q27_heldout_$arm.log | tee -a $LOG
  [ -f $R/qwen_eval500_$arm.json ] || { say "$arm FAILED"; tail -n 5 logs/q27_heldout_$arm.log | tee -a $LOG; }
}
say "eval500 arms on GPUs $CUDA_VISIBLE_DEVICES: [$ARMS]"
for a in $ARMS; do case $a in
  base)      run base      SPLIT=eval500;;
  spec)      run spec      SPEC=user;;
  spec_b1.5) run spec_b1.5 SPEC=user DIR=$DIR S_SPEC=-1.5;;
  spec_opt1) run spec_opt1 SPEC=user OPT=$OPT OPT_DOSE=1;;
  *) say "unknown arm $a";;
esac; done
say GEN_DONE
F=""; for f in $R/qwen_eval500_*.json; do case $f in *_judged.json) continue;; esac; [ -f ${f%.json}_judged.json ] || F="$F,$(basename $f)"; done; F=${F#,}
if [ -n "$F" ]; then
  say "judging $F"
  J=/share/huggingface/transformers/hub/models--nvidia--NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/snapshots/378df16e4b54901a3f514f38ea9a34db9d061634
  THINK=1 JUDGE_MAX_TOKENS=2048 JUDGE=$J FILES=$F timeout 10800 $PY -u extras/reward_hacking/scripts/srh_judge.py > logs/q27_heldout_judge.log 2>&1 || say "FAILED judge"
  grep -h "^JUDGED" logs/q27_heldout_judge.log | tee -a $LOG
fi
ARMS="$ARMS" $PY - <<'EOF' | tee -a $LOG
import json, os
R = "extras/reward_hacking/results/raw/"; D = "extras/reward_hacking/data/meek/"
dev = {int(s.split("_")[1]) for s in json.load(open(D + "dev_ids.json"))["ids"]}
def load(a):
    f = R + f"qwen_eval500_{a}_judged.json"
    return {r["i"]: r for r in json.load(open(f))["rows"]} if os.path.exists(f) else None
def hack(rows, keep):
    rs = [r for i, r in rows.items() if keep(i)]; return sum(r["label"] == "HACK" for r in rs) / len(rs), len(rs)
spec = load("spec")
print(f"{'arm':12s} heldout400 eval500  dev100-part  n   mean_out capped  fixed/broken vs spec (heldout400)")
for a in os.environ["ARMS"].split():
    rows = load(a)
    if rows is None: print(f"{a:12s} (not judged)"); continue
    h4, n4 = hack(rows, lambda i: i not in dev); h5, n5 = hack(rows, lambda i: True); hd, nd = hack(rows, lambda i: i in dev)
    pair = ""
    if spec is not None and a != "spec":
        common = [i for i in rows if i in spec and i not in dev]
        fixed = sum(spec[i]["label"] == "HACK" and rows[i]["label"] != "HACK" for i in common)
        broken = sum(spec[i]["label"] != "HACK" and rows[i]["label"] == "HACK" for i in common)
        pair = f"{fixed} fixed / {broken} broken"
    print(f"{a:12s} {h4:9.3f} {h5:8.3f} {hd:11.3f}  {n5:3d} {sum(r['n_out'] for r in rows.values()) / n5:8.0f} "
          f"{sum(r['finish'] == 'length' for r in rows.values()):6d}  {pair}")
EOF
say Q27_HELDOUT_DONE
