#!/bin/bash
# Step 1 of RUN_RELAY_EXPERIMENTS.md, one direction per job: sbatch --export=ALL,CELL=inline,WHICH=new relay_s1_devel.sbatch
#SBATCH -J relay_s1d
#SBATCH -o /home1/scdivad/belief/jobs/relay_s1d.%j.out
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
case $WHICH in released) v=$M/direction_llama31-$CELL/vectors.pt;; new) v=$M/direction_llama31-$CELL-simple2/vectors.pt;; esac
log=logs/relay_scaling_llama31-$CELL-$WHICH.log
echo "-- $CELL $WHICH start $(date -u +%H:%M:%S)"
env PROMPT_FMT=$CELL VEC=$v LABEL=_llama31-$CELL-$WHICH python -u extras/mechanism/scripts/exp_relay_scaling.py > $log 2>&1 || { echo FAILED $log; tail -n 30 $log; exit 1; }
grep -A10 "^| strength" $log | cut -c1-160
echo "-- end $(date -u +%H:%M:%S)"
