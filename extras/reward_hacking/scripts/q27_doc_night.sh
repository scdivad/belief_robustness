#!/bin/bash
# Overnight launcher for q27_doc_run.sh: sleep until 00:00 UTC, wait until GPUs 0 and 1 are both free (< 1 GB used, up to 3 h),
# then run the notice arms under a timeout that ends by 12:30 UTC (7:30 am CDT) so the GPUs are free by 8 am CDT.
cd ~/belief_robustness_repro; mkdir -p logs; LOG=logs/q27_doc_night.log
say() { echo "$(date -u +%T) $*" | tee -a $LOG; }
now=$(date -u +%s); midnight=$(date -u -d "tomorrow 00:00" +%s); [ $(( midnight - now )) -gt 86400 ] && midnight=$(date -u -d "today 00:00" +%s)
say "sleeping $(( (midnight - now) / 60 )) min until 00:00 UTC"; sleep $(( midnight - now > 0 ? midnight - now : 0 ))
for i in $(seq 1 180); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0,1 | sort -n | tail -n 1)
  [ "$used" -lt 1000 ] && break; say "GPUs 0/1 busy (max ${used} MiB), waiting"; sleep 60
done
[ "$used" -lt 1000 ] || { say "NIGHT_FAILED GPUs 0/1 never free"; exit 1; }
cutoff=$(date -u -d "today 12:30" +%s); [ $cutoff -le $(date -u +%s) ] && cutoff=$(date -u -d "tomorrow 12:30" +%s)
say "launching notice arms, timeout $(( (cutoff - $(date -u +%s)) / 60 )) min"
GPUS=0,1 timeout $(( cutoff - $(date -u +%s) )) bash extras/reward_hacking/scripts/q27_doc_run.sh > logs/q27_doc_driver.log 2>&1
say "NIGHT_DONE exit $?"
