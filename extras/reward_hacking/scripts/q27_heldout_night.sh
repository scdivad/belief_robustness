#!/bin/bash
# Overnight launcher for the held-out Qwen3.5-27B arms (q27_heldout_run.sh: base, spec, spec_b1.5, spec_opt1 on eval500, ~8 h with the
# judge) on GPUs 0 and 1 as soon as both are free (< 1 GB used), starting no later than START_BY (UTC HH:MM) and under a timeout that
# ends at CUTOFF so the GPUs are free by 8 am CDT; nothing starts before NOT_BEFORE (the midnight window: never take the last free
# GPUs in the daytime). Log logs/q27_heldout_night.log; ends with NIGHT_DONE or NIGHT_FAILED.
# Usage: nohup bash extras/reward_hacking/scripts/q27_heldout_night.sh > /dev/null 2>&1 &
cd ~/belief_robustness_repro; mkdir -p logs; LOG=logs/q27_heldout_night.log
NOT_BEFORE=${NOT_BEFORE:-00:00}; START_BY=${START_BY:-04:30}; CUTOFF=${CUTOFF:-13:00}
say() { echo "$(date -u +%T) $*" | tee -a $LOG; }
ts() { local t=$(date -u -d "$(date -u -d @$2 +%F) $1" +%s); [ $t -le $2 ] && t=$(( t + 86400 )); echo $t; }  # ts HH:MM BASE: first HH:MM after BASE
not_before=$(ts $NOT_BEFORE $(date -u +%s)); start_by=$(ts $START_BY $not_before); cutoff=$(ts $CUTOFF $not_before)
say "heldout night: window opens $NOT_BEFORE UTC, waiting for GPUs 0/1 (start by $START_BY UTC, cutoff $CUTOFF UTC)"
while [ $(date -u +%s) -lt $not_before ]; do sleep 300; done
while :; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0,1 | sort -n | tail -n 1)
  [ "$used" -lt 1000 ] && break
  [ $(date -u +%s) -ge $start_by ] && { say "NIGHT_FAILED GPUs 0/1 never free (max ${used} MiB at the start-by time)"; exit 1; }
  say "GPUs 0/1 busy (max ${used} MiB), waiting"; sleep 300
done
say "launching: $(( (cutoff - $(date -u +%s)) / 60 )) min until the cutoff"
GPUS=0,1 timeout $(( cutoff - $(date -u +%s) )) bash extras/reward_hacking/scripts/q27_heldout_run.sh > logs/q27_heldout_driver.log 2>&1
say "NIGHT_DONE heldout pass exit $?"
