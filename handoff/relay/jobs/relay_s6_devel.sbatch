#!/bin/bash
# Step 6 of RUN_RELAY_EXPERIMENTS.md (same commands and outputs as run_relay_handoff.sh): exp_question_content.py, inline, new and released.
# One direction per job: sbatch --export=ALL,WHICH=new relay_s5_devel.sbatch
#SBATCH -J relay_s6d
#SBATCH -o /home1/scdivad/belief/jobs/relay_s6d.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:30:00
#SBATCH -p devel
set -o pipefail
source /work1/gsingh/scdivad/venvs/belief/bin/activate
export HF_HOME=/work1/gsingh/scdivad/hf_cache HF_HUB_OFFLINE=1
cd /home1/scdivad/belief/relay && mkdir -p logs
export MODEL=llama31 PROMPT_FMT=inline; source env.sh
M=direction/results/models
case $WHICH in released) v=$M/direction_llama31-inline/vectors.pt;; new) v=$M/direction_llama31-inline-simple2/vectors.pt;; esac
log=logs/question_content_llama31-inline-$WHICH.log
echo "-- inline $WHICH start $(date -u +%H:%M:%S)"
env PROMPT_FMT=inline VEC=$v LABEL=_llama31-inline-$WHICH python -u extras/mechanism/scripts/exp_question_content.py > $log 2>&1 || { echo FAILED $log; tail -n 30 $log; exit 1; }
tail -n 40 $log | cut -c1-220
echo "-- end $(date -u +%H:%M:%S)"
