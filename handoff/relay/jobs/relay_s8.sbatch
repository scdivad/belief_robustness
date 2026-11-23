#!/bin/bash
# Step 8 of RUN_RELAY_EXPERIMENTS.md (same command, env and labels as run_relay_handoff.sh), both directions in one job on an MI210.
# Measured on devel: about 97 s per pair, 28 pairs, so about 45 min per direction: over devel's 30 min, and the script does not resume.
#SBATCH -J relay_s8
#SBATCH -o /home1/scdivad/belief/jobs/relay_s8.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 02:30:00
#SBATCH -p mi2101x
set -o pipefail
source /work1/gsingh/scdivad/venvs/belief/bin/activate
export HF_HOME=/work1/gsingh/scdivad/hf_cache HF_HUB_OFFLINE=1
cd /home1/scdivad/belief/relay && mkdir -p logs
export MODEL=llama31 PROMPT_FMT=inline; source env.sh
M=direction/results/models
for WHICH in new released; do
  case $WHICH in released) v=$M/direction_llama31-inline/vectors.pt;; new) v=$M/direction_llama31-inline-simple2/vectors.pt;; esac
  log=logs/common_shift_llama31-inline-$WHICH.log
  if grep -q COMMON_SHIFT_DONE $log 2>/dev/null; then echo "(done already: $log)"; continue; fi
  echo "-- $WHICH start $(date -u +%H:%M:%S)"
  env PROMPT_FMT=inline VEC=$v LABEL=_llama31-inline-$WHICH python -u extras/mechanism/scripts/exp_common_shift.py > $log 2>&1 || { echo FAILED $log; tail -n 30 $log; exit 1; }
  grep -E "^\| (1|5|10|14|15|18|24|32) \|" $log | cut -c1-220; grep -A4 "^| condition" $log | cut -c1-220; grep "^share of the pull remaining with" $log
  echo "-- end $(date -u +%H:%M:%S)"
done
