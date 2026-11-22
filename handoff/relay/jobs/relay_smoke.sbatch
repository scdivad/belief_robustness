#!/bin/bash
# Step 0 of RUN_RELAY_EXPERIMENTS.md only (same command as the runner, so the full job will skip it): 4 prompts, 2 strengths.
#SBATCH -J relay_smoke
#SBATCH -o /home1/scdivad/belief/jobs/relay_smoke.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:30:00
#SBATCH -p devel
set -eo pipefail
source /work1/gsingh/scdivad/venvs/belief/bin/activate
export HF_HOME=/work1/gsingh/scdivad/hf_cache HF_HUB_OFFLINE=1
cd /home1/scdivad/belief/relay && mkdir -p logs
export MODEL=llama31 PROMPT_FMT=inline; source env.sh
env PROMPT_FMT=inline VEC=direction/results/models/direction_llama31-inline-simple2/vectors.pt LIMIT=4 SCALES=0.5,1 BS=4 LABEL=_smoke \
  python -u extras/mechanism/scripts/exp_relay_scaling.py > logs/relay_smoke.log 2>&1
tail -n 15 logs/relay_smoke.log
