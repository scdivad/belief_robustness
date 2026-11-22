#!/bin/bash
# Step 4 of RUN_RELAY_EXPERIMENTS.md, one head-routed benchmark per job (same env as run_relay_handoff.sh's routed()).
# cram_eval.py skips finished condition files, so a job cut off at 30 min is resumed by resubmitting it.
#   sbatch --export=ALL,SET=hp22,KEY=inline-new,RN=llama31-inline-simple2 relay_s4_devel.sbatch
#SBATCH -J relay_s4d
#SBATCH -o /home1/scdivad/belief/jobs/relay_s4d.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:30:00
#SBATCH -p devel
set -o pipefail
source /work1/gsingh/scdivad/venvs/belief/bin/activate
export HF_HOME=/work1/gsingh/scdivad/hf_cache HF_HUB_OFFLINE=1
cd /home1/scdivad/belief/relay && mkdir -p logs
export MODEL=llama31 PROMPT_FMT=inline; source env.sh
M=$PWD/direction/results/models; SETS=$PWD/extras/mechanism/data/circuit
case $KEY in inline-new) v=$M/direction_llama31-inline-simple2/vectors.pt;; inline-released) v=$M/direction_llama31-inline/vectors.pt;; esac
out=$PWD/extras/mechanism/results/head_routed_simplify/${SET}_$KEY; mkdir -p $out
echo "-- $SET $KEY start $(date -u +%H:%M:%S)"
PROMPT_FMT=inline RUN_NAME=$RN DIR_VEC=$v HEAD_SET=$SETS/$SET.json METHODS=direction HEADS_TAG=llama31-inline RAW_DIR=$out LOG_TAG=_$SET \
  bash cram/scripts/04_eval_cram.sh
for f in logs/${RN}_cram_*_inline_$SET.log; do grep -E "^(nq|trivia) " $f | cut -c1-200 || true; done
echo "-- end $(date -u +%H:%M:%S)"
