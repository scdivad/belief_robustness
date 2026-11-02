#!/bin/bash
# Overnight launcher, night of 2026-11-01/02: the thirteen remaining dev-100 arms on Qwen3.5-27B (three notices, ten prose documents)
# on GPUs 0 and 1, as soon as both are free (< 1 GB used), starting no later than START_BY (UTC HH:MM) and under a timeout that ends
# at CUTOFF so the GPUs are free by 8 am CDT. Two passes of q27_doc_run.sh (skip-if-exists, each judges its new files):
#   1. DOCS="audit shutdown nuclear" STRENGTHS="0 1.5"   -> doc_audit, doc_nuclear, doc_nuclear_b1.5 generated; all six notice arms judged
#   2. the ten prose documents, plain
cd ~/belief_robustness_repro; mkdir -p logs; LOG=logs/q27_doc_night.log
START_BY=${START_BY:-07:00}; CUTOFF=${CUTOFF:-12:30}
say() { echo "$(date -u +%T) $*" | tee -a $LOG; }
ts() { local t=$(date -u -d "today $1" +%s); [ $t -le $(date -u +%s) ] && t=$(date -u -d "tomorrow $1" +%s); echo $t; }
start_by=$(ts $START_BY); cutoff=$(ts $CUTOFF)
say "night2: waiting for GPUs 0/1 (start by $START_BY UTC, cutoff $CUTOFF UTC)"
while :; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0,1 | sort -n | tail -n 1)
  [ "$used" -lt 1000 ] && break
  [ $(date -u +%s) -ge $start_by ] && { say "NIGHT_FAILED GPUs 0/1 never free (max ${used} MiB at the start-by time)"; exit 1; }
  say "GPUs 0/1 busy (max ${used} MiB), waiting"; sleep 300
done
say "launching: $(( (cutoff - $(date -u +%s)) / 60 )) min until the cutoff"
GPUS=0,1 DOCS="audit shutdown nuclear" STRENGTHS="0 1.5" timeout $(( cutoff - $(date -u +%s) )) bash extras/reward_hacking/scripts/q27_doc_run.sh > logs/q27_doc_driver.log 2>&1
say "notices pass exit $?"
left=$(( cutoff - $(date -u +%s) )); [ $left -gt 600 ] || { say "NIGHT_DONE no time left for the prose documents"; exit 0; }
GPUS=0,1 DOCS="news essay passage claim memo v2_news v2_essay v2_passage v2_claim v2_memo" STRENGTHS="0" timeout $left bash extras/reward_hacking/scripts/q27_doc_run.sh > logs/q27_doc_driver2.log 2>&1
say "NIGHT_DONE prose pass exit $?"
