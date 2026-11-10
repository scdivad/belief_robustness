#!/bin/bash
# No defence and CrAM rerun on this branch (one begin-of-text tokenisation), Llama-3.1 tool-result cell, the cell's released head lists.
# Not part of the handoff; outputs named llama31-ipython-baselines1bos so they stay separate from it.
#SBATCH -J belief_base
#SBATCH -o /home1/scdivad/belief/jobs/baselines300.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 02:00:00
#SBATCH -p mi3001x
set -eo pipefail
source /work1/gsingh/scdivad/venvs/belief/bin/activate
export HF_HOME=/work1/gsingh/scdivad/hf_cache HF_HUB_OFFLINE=1
cd /home1/scdivad/belief/belief_robustness
# DIR_VEC: cram_eval.py loads a vector at start-up even for runs without it; the released one is loaded but unused here
export MODEL=llama31 PROMPT_FMT=ipython RUN_NAME=llama31-ipython-baselines1bos DIR_VEC=/home1/scdivad/belief/belief_robustness/direction/results/models/direction_llama31-ipython/vectors.pt
source env.sh
export HEADS_TAG=llama31-ipython RAW_DIR=$CRAM_DIR/results/raw_simplify METHODS="no_defence cram"
bash cram/scripts/04_eval_cram.sh
for f in logs/${RUN_NAME}_cram_*_label_ipython.log; do echo "== $f"; grep -E "^(nq|trivia) " $f | cut -c1-200; done
