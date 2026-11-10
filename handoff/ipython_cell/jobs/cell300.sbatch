#!/bin/bash
# The handoff job (RUN_IPYTHON_CELL.md section 1): Llama-3.1 ipython cell, simplified recipe, plus the released direction (RELEASED1BOS=1).
# Doc estimate: ~80 min on H100, ~3 h on A100 40 GB; MI210 limit set with margin. Successful last line: CELL_SIMPLIFY_DONE.
#SBATCH -J belief_cell
#SBATCH -o /home1/scdivad/belief/jobs/cell300.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 04:00:00
#SBATCH -p mi3001x
set -eo pipefail
source /work1/gsingh/scdivad/venvs/belief/bin/activate
export HF_HOME=/work1/gsingh/scdivad/hf_cache HF_HUB_OFFLINE=1
cd /home1/scdivad/belief/belief_robustness && mkdir -p logs
rocm-smi --showproductname || true
MODEL=llama31 PROMPT_FMT=ipython RELEASED1BOS=1 bash cluster/run_cell_simplify.sh > logs/cell_llama31-ipython.out 2>&1
tail -n 3 logs/cell_llama31-ipython.out
